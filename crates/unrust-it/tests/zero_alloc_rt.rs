//! Real-time allocation-freedom verification for 1 kHz control, collision queries,
//! closed-chain constraint Jacobians, and trajectory sampling.

use nalgebra::{Isometry3, Point3, UnitVector3, Vector3};
use parry3d::math::Vector as ParryVec;
use parry3d::shape::{Ball, Cuboid, SharedShape};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::PI;
use unrust_it::{
    AllowedCollisionMatrix, AttachedPayload, CbfSafetyFilter, ClosedChainGraspConstraint,
    CollisionEnvironment, Configuration, CubicSplinePath, GeometryTier, JerkLimitedTrajectory,
    JointLimit, JointType, KinodynamicLimits, LinkGeometry, LookaheadTrajectoryMonitor,
    MultiRobotModel, NullPerception, PipelineGoal, PlanarDrive, ReactiveServoConfig,
    ReactiveServoController, RingCommandSink, RobotId, RrtGlobalPlannerStage, ServoTarget,
    SplitPipeline, SplitPipelineConfig, ToppraParameterizerStage, ToppraTrajectory, WorldScene,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = DEALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING.try_with(|active| {
            if active.get() {
                let _ = ALLOC_COUNT.try_with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn assert_zero_allocs<F: FnMut()>(label: &str, mut f: F) {
    ALLOC_COUNT.with(|n| n.set(0));
    DEALLOC_COUNT.with(|n| n.set(0));
    COUNTING.with(|active| active.set(true));
    f();
    COUNTING.with(|active| active.set(false));
    let allocs = ALLOC_COUNT.with(|n| n.get());
    let deallocs = DEALLOC_COUNT.with(|n| n.get());
    assert_eq!(
        allocs, 0,
        "{label} performed {allocs} unexpected heap allocations (deallocs={deallocs})"
    );
    assert_eq!(
        deallocs, 0,
        "{label} performed {deallocs} unexpected heap deallocations"
    );
}

fn build_workcell() -> (
    MultiRobotModel,
    CollisionEnvironment,
    unrust_it::PlanningGroup,
    unrust_it::PlanningGroup,
) {
    let mut model = MultiRobotModel::new();
    let limit = JointLimit::new(-PI, PI);
    let segs = [
        (
            UnitVector3::new_normalize(Vector3::z()),
            Vector3::new(0.0, 0.0, 0.2),
            limit,
            0.05,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.4),
            limit,
            0.045,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.35),
            limit,
            0.04,
        ),
    ];

    let left = model
        .add_serial_arm(
            RobotId(0),
            "left_arm",
            Isometry3::translation(0.0, 0.36, 0.0),
            &segs,
            Isometry3::translation(0.0, 0.0, 0.28),
        )
        .expect("left arm valid");
    let right = model
        .add_serial_arm(
            RobotId(1),
            "right_arm",
            Isometry3::translation(0.0, -0.36, 0.0),
            &segs,
            Isometry3::translation(0.0, 0.0, 0.28),
        )
        .expect("right arm valid");

    let mut env = CollisionEnvironment::new();
    env.set_acm(AllowedCollisionMatrix::from_model(&model));
    for link in model.links() {
        env.set_link_geometry(
            link.id,
            LinkGeometry::from_capsule(
                Point3::origin(),
                Point3::new(0.0, 0.0, 0.28),
                link.bounding_radius,
            ),
        );
    }

    let obs_box = env.add_obstacle(
        SharedShape::new(Cuboid::new(ParryVec::new(0.06, 0.06, 0.06))),
        Isometry3::translation(0.32, 0.0, 0.45),
    );
    env.add_obstacle(
        SharedShape::new(Ball::new(0.07)),
        Isometry3::translation(0.42, 0.14, 0.62),
    );

    let left_flange = left.active_links.last().copied().unwrap();
    let right_flange = right.active_links.last().copied().unwrap();
    let tool_shape = SharedShape::new(Cuboid::new(ParryVec::new(0.02, 0.03, 0.02)));
    env.attach_payload(
        AttachedPayload::from_shape(
            "left_tool",
            left_flange,
            Isometry3::translation(0.0, 0.0, 0.15),
            tool_shape.clone(),
        )
        .with_touch_links(vec![left_flange])
        .with_safety_margin(0.005)
        .with_activation_distance(0.25),
    );
    env.attach_payload(
        AttachedPayload::from_shape(
            "right_tool",
            right_flange,
            Isometry3::translation(0.0, 0.0, 0.15),
            tool_shape,
        )
        .with_touch_links(vec![right_flange])
        .with_safety_margin(0.005)
        .with_activation_distance(0.25),
    );

    env.set_payload_pair_margin("left_tool", "right_tool", 0.004);
    env.set_payload_pair_activation("left_tool", "right_tool", 0.25);
    env.set_payload_obstacle_margin("left_tool", obs_box, 0.003);
    env.set_payload_obstacle_activation("left_tool", obs_box, 0.25);

    (model, env, left, right)
}

#[test]
fn hot_paths_execute_with_zero_heap_allocations() {
    let (model, env, left, right) = build_workcell();
    let dof = model.dof();

    let q_cur = [0.15, 0.45, 0.4, -0.15, 0.45, 0.4];
    let dq_cur = [0.0; 6];
    let mut dq_cmd = [0.0; 6];

    let mut tb = model.create_transform_buffer();
    model.forward_kinematics(&q_cur, &mut tb).unwrap();
    let p_l = *tb.frame_pose(left.end_effectors[0]);
    let p_r = *tb.frame_pose(right.end_effectors[0]);
    let rel_ab = p_l.inverse() * p_r;
    let closed_chain = ClosedChainGraspConstraint::new_rigid(
        left.end_effectors[0],
        right.end_effectors[0],
        rel_ab,
    );

    let cart_targets = [
        ServoTarget::pose(
            left.end_effectors[0],
            Isometry3::translation(0.32, 0.12, 0.55) * p_l.rotation,
            3.0,
        ),
        ServoTarget::pose(
            right.end_effectors[0],
            Isometry3::translation(0.32, -0.12, 0.55) * p_r.rotation,
            3.0,
        ),
    ];
    let jref_targets = [ServoTarget::joint_reference(
        vec![0.25, 0.5, 0.3, -0.25, 0.5, 0.3],
        vec![0.05; 6],
        4.0,
    )];
    let q_ref = [0.25, 0.5, 0.3, -0.25, 0.5, 0.3];
    let dq_ref = [0.05; 6];

    let mut servo = ReactiveServoController::new(
        &model,
        &env,
        ReactiveServoConfig {
            dt: 0.001,
            safety_margin: 0.04,
            cbf_activation_distance: 0.30,
            cbf_gamma: 6.0,
            tangential_curl_gain: 0.35,
            ..ReactiveServoConfig::default()
        }
        .with_arm_priority(RobotId(0), 2.5),
    );

    // Warmup passes
    for _ in 0..2 {
        servo
            .step(
                &model,
                &env,
                &q_cur,
                &dq_cur,
                &cart_targets,
                None,
                &mut dq_cmd,
            )
            .unwrap();
        servo
            .step(
                &model,
                &env,
                &q_cur,
                &dq_cur,
                &jref_targets,
                Some(&closed_chain),
                &mut dq_cmd,
            )
            .unwrap();
        servo
            .step_joint_reference(
                &model,
                &env,
                &q_cur,
                &dq_cur,
                &q_ref,
                &dq_ref,
                4.0,
                None,
                &mut dq_cmd,
            )
            .unwrap();
    }

    assert_zero_allocs("ReactiveServoController::step (Cartesian)", || {
        for _ in 0..100 {
            servo
                .step(
                    &model,
                    &env,
                    &q_cur,
                    &dq_cur,
                    &cart_targets,
                    None,
                    &mut dq_cmd,
                )
                .unwrap();
        }
    });

    assert_zero_allocs(
        "ReactiveServoController::step (JointReference + ClosedChain)",
        || {
            for _ in 0..50 {
                servo
                    .step(
                        &model,
                        &env,
                        &q_cur,
                        &dq_cur,
                        &jref_targets,
                        Some(&closed_chain),
                        &mut dq_cmd,
                    )
                    .unwrap();
            }
        },
    );

    assert_zero_allocs("ReactiveServoController::step_joint_reference", || {
        for _ in 0..100 {
            servo
                .step_joint_reference(
                    &model,
                    &env,
                    &q_cur,
                    &dq_cur,
                    &q_ref,
                    &dq_ref,
                    4.0,
                    None,
                    &mut dq_cmd,
                )
                .unwrap();
        }
    });

    // Collision query + rule lookups
    let mut ws = env.create_workspace(&model);
    let mut witnesses = Vec::with_capacity(64);
    env.query_signed_distances(
        &model,
        &q_cur,
        0.5,
        GeometryTier::Convex,
        &mut ws,
        &mut witnesses,
    )
    .unwrap();
    assert!(!witnesses.is_empty());

    assert_zero_allocs(
        "CollisionEnvironment::query_signed_distances + rules",
        || {
            for _ in 0..100 {
                env.query_signed_distances(
                    &model,
                    &q_cur,
                    0.5,
                    GeometryTier::Convex,
                    &mut ws,
                    &mut witnesses,
                )
                .unwrap();
                let mut sum = 0.0;
                for w in &witnesses {
                    sum += env.effective_pair_margin(&w.pair, 0.04);
                    sum += env.effective_pair_activation(&w.pair, 0.25);
                }
                assert!(sum >= 0.0);
            }
        },
    );

    // Trajectory zero-alloc sampling
    let spline = CubicSplinePath::from_waypoints(&[
        Configuration::from_slice(&q_cur),
        Configuration::from_slice(&[0.2, 0.6, 0.5, -0.2, 0.6, 0.5]),
        Configuration::from_slice(&q_ref),
    ])
    .unwrap();
    let toppra = ToppraTrajectory::parameterize(spline, model.dof_limits(), 25).unwrap();
    let otg = JerkLimitedTrajectory::generate(
        &q_cur,
        &dq_cur,
        &[0.0; 6],
        &q_ref,
        &[0.0; 6],
        &[0.0; 6],
        model.dof_limits(),
        0.5,
    );

    let mut pos = vec![0.0; dof];
    let mut vel = vec![0.0; dof];
    let mut acc = vec![0.0; dof];
    let mut jerk = vec![0.0; dof];

    toppra.sample_into(0.1, &mut pos, &mut vel, &mut acc);
    otg.sample_into(0.1, &mut pos, &mut vel, &mut acc, &mut jerk);

    assert_zero_allocs("ToppraTrajectory::sample_into", || {
        for i in 0..100 {
            let t = (i as f64) * 0.005;
            toppra.sample_into(t, &mut pos, &mut vel, &mut acc);
        }
    });

    assert_zero_allocs("JerkLimitedTrajectory::sample_into", || {
        for i in 0..100 {
            let t = (i as f64) * 0.004;
            otg.sample_into(t, &mut pos, &mut vel, &mut acc, &mut jerk);
        }
    });
}

#[test]
fn split_pipeline_rt_tick_performs_zero_heap_allocations() {
    let (model, env, _, _) = build_workcell();
    let dof = model.dof();
    let q_start = Configuration::new(vec![0.1, 0.4, 0.3, -0.1, 0.4, 0.3]);
    let q_goal = Configuration::new(vec![0.4, 0.5, 0.4, -0.4, 0.5, 0.4]);

    let scene = WorldScene::new(model.clone(), env.clone());
    let filter = CbfSafetyFilter::new(
        &model,
        &env,
        ReactiveServoConfig {
            safety_margin: 0.01,
            cbf_activation_distance: 0.15,
            ..Default::default()
        },
        6.0,
    );
    let sink = RingCommandSink::with_capacity(256, dof);

    let (mut rt, planner) = SplitPipeline::spawn(
        scene,
        q_start,
        NullPerception,
        LookaheadTrajectoryMonitor::default(),
        RrtGlobalPlannerStage::default(),
        ToppraParameterizerStage::default(),
        filter,
        sink,
        SplitPipelineConfig {
            planner_period: std::time::Duration::from_millis(5),
            integrate_state: true,
            clamp_to_limits: true,
        },
    )
    .expect("spawn SplitPipeline");

    planner
        .set_goal(PipelineGoal::JointTarget(q_goal))
        .expect("set initial goal");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(4);
    while rt.active_plan_id() < 1 {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for plan 1"
        );
        rt.tick(0.001).expect("warmup tick");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    // Warm up one tick after plan 1 settled
    rt.tick(0.001).expect("warmup tick");

    assert_zero_allocs("RtPipelineHandle::tick (steady 1 kHz)", || {
        for _ in 0..50 {
            rt.tick(0.001).expect("steady rt tick");
        }
    });

    // Submit a new goal, wait until background thread publishes plan_id == 2 into TripleBuffer
    // without calling rt.tick(), then assert acquiring & stepping the brand-new packet performs 0 allocs.
    let q_goal_2 = Configuration::new(vec![-0.2, 0.5, 0.35, 0.2, 0.5, 0.35]);
    planner
        .set_goal(PipelineGoal::JointTarget(q_goal_2))
        .expect("set goal 2");
    let deadline2 = std::time::Instant::now() + std::time::Duration::from_secs(4);
    while planner.stats().latest_plan_id < 2 {
        assert!(
            std::time::Instant::now() < deadline2,
            "timed out waiting for plan 2"
        );
        std::thread::sleep(std::time::Duration::from_millis(2));
    }

    let mut acquired_report = None;
    assert_zero_allocs("RtPipelineHandle::tick (acquire new packet + step)", || {
        acquired_report = Some(rt.tick(0.001).expect("acquire rt tick"));
    });
    assert!(
        acquired_report
            .expect("report recorded")
            .acquired_new_packet,
        "expected RT tick to wait-free acquire newly published control packet"
    );

    planner.shutdown();
}

#[test]
fn nq_nv_payload_and_dense_obstacles_perform_zero_heap_allocs_and_deallocs() {
    let mut model = MultiRobotModel::new();
    let (chassis, _, _) = model
        .add_mobile_base(
            RobotId(0),
            "agv",
            Isometry3::translation(0.0, 0.0, 0.15),
            PlanarDrive::DiffDrive,
            JointLimit::new(-6.0, 6.0),
            1.5,
            0.25,
        )
        .unwrap();

    let mut cur_parent = chassis;
    let mut cur_frame = unrust_it::FrameId::WORLD;
    let arm_axes = [
        Vector3::z(),
        Vector3::y(),
        Vector3::y(),
        Vector3::z(),
        Vector3::y(),
        Vector3::z(),
    ];
    for (idx, axis) in arm_axes.into_iter().enumerate() {
        let origin = if idx == 0 {
            Isometry3::translation(0.10, 0.0, 0.12)
        } else {
            Isometry3::translation(0.0, 0.0, 0.18)
        };
        let (lid, _, fid) = model
            .add_link_and_joint(
                RobotId(0),
                format!("link_{idx}"),
                format!("j_{idx}"),
                Some(cur_parent),
                origin,
                JointType::Revolute {
                    axis: UnitVector3::new_normalize(axis),
                },
                Some(KinodynamicLimits::from_position(JointLimit::new(-PI, PI))),
                0.04,
            )
            .unwrap();
        cur_parent = lid;
        cur_frame = fid;
    }
    let ee_frame = model
        .add_fixed_frame("ee_tcp", cur_frame, Isometry3::translation(0.0, 0.0, 0.08))
        .unwrap();
    assert_eq!(model.nq(), 9);
    assert_eq!(model.nv(), 8);

    let mut env = CollisionEnvironment::new();
    for link in model.links() {
        env.set_link_geometry(
            link.id,
            LinkGeometry::from_shape(
                Isometry3::identity(),
                SharedShape::new(Ball::new(link.bounding_radius)),
            ),
        );
    }
    env.set_acm(AllowedCollisionMatrix::from_model(&model));

    // Attach a compound payload (2 convex shapes)
    let tool_geom = LinkGeometry::from_compound(
        vec![
            (
                Isometry3::translation(0.0, 0.04, 0.06),
                SharedShape::new(Cuboid::new(ParryVec::new(0.02, 0.01, 0.04))),
            ),
            (
                Isometry3::translation(0.0, -0.04, 0.06),
                SharedShape::new(Cuboid::new(ParryVec::new(0.02, 0.01, 0.04))),
            ),
        ],
        vec![],
    );
    env.attach_payload(
        AttachedPayload::new(
            "compound_gripper",
            cur_parent,
            Isometry3::identity(),
            tool_geom,
        )
        .with_touch_links(vec![cur_parent]),
    );

    // Populate 72 obstacles (> 64) near the mobile manipulator workspace
    for i in 0..72 {
        let angle = (i as f64) * 0.25;
        let r = 0.55 + ((i % 4) as f64) * 0.20;
        let z = 0.25 + ((i % 5) as f64) * 0.15;
        env.add_obstacle(
            SharedShape::new(Ball::new(0.08)),
            Isometry3::translation(r * angle.cos(), r * angle.sin(), z),
        );
    }

    let q = [0.0, 0.0, 0.2, 0.1, 0.4, -0.5, 0.0, 0.3, 0.0];
    let dq = [0.0; 8];
    let mut ws = env.create_workspace(&model);
    let mut witnesses = Vec::with_capacity(256);

    // Warm up query_signed_distances once, then verify 0 allocs & 0 deallocs across 72 obstacles
    env.query_signed_distances(
        &model,
        &q,
        1.5,
        GeometryTier::Convex,
        &mut ws,
        &mut witnesses,
    )
    .unwrap();
    assert!(
        witnesses.len() > 64,
        "expected > 64 witnesses for dense scene, got {}",
        witnesses.len()
    );
    assert_zero_allocs(
        "query_signed_distances (nq!=nv + payload + 72 obstacles)",
        || {
            env.query_signed_distances(
                &model,
                &q,
                1.5,
                GeometryTier::Convex,
                &mut ws,
                &mut witnesses,
            )
            .unwrap();
        },
    );

    let mut ctrl = ReactiveServoController::new(
        &model,
        &env,
        ReactiveServoConfig {
            safety_margin: 0.02,
            cbf_activation_distance: 0.40,
            ..Default::default()
        },
    );
    let mut dq_cmd = [0.0; 8];
    let targets = [ServoTarget::twist(
        ee_frame,
        nalgebra::SVector::<f64, 6>::new(0.1, 0.05, 0.0, 0.0, 0.0, 0.1),
    )];
    ctrl.step(&model, &env, &q, &dq, &targets, None, &mut dq_cmd)
        .unwrap();
    assert_zero_allocs(
        "ReactiveServoController::step (nq!=nv + payload + 72 obstacles)",
        || {
            ctrl.step(&model, &env, &q, &dq, &targets, None, &mut dq_cmd)
                .unwrap();
        },
    );

    // Full SplitPipeline RT tick on DiffDrive nq=9, nv=8
    let scene = WorldScene::new(model.clone(), env.clone());
    let filter = CbfSafetyFilter::new(&model, &env, ReactiveServoConfig::default(), 6.0);
    let sink = RingCommandSink::with_capacity_nq_nv(64, model.nq(), model.nv());
    let (mut rt, planner) = SplitPipeline::spawn(
        scene,
        Configuration::from_slice(&q),
        NullPerception,
        LookaheadTrajectoryMonitor::default(),
        RrtGlobalPlannerStage::default(),
        ToppraParameterizerStage::default(),
        filter,
        sink,
        SplitPipelineConfig {
            planner_period: std::time::Duration::from_millis(5),
            integrate_state: true,
            clamp_to_limits: true,
        },
    )
    .unwrap();
    rt.tick(0.001).unwrap();
    assert_zero_allocs("SplitPipeline::rt.tick (DiffDrive nq=9, nv=8)", || {
        for _ in 0..20 {
            rt.tick(0.001).unwrap();
        }
    });
    planner.shutdown();
}
