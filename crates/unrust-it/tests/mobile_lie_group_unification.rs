//! Milestone 6B integration tests:
//! - Full `nq` / `nv` separation across `SplitPipeline`, `RingCommandSink`, `LookaheadTrajectoryMonitor`,
//!   `ReactiveServoController`, `ConstraintManifold`, and `TwoStageApproachPlanner`
//! - `PlanarDrive::Ackermann` steering-curvature QP constraints
//! - Priority-weighted nominal DLS IK (`arm_priorities` / `inv_dof_weights`)
//! - `LookaheadTrajectoryMonitor::goal_orientation_tolerance` enforcement
//! - `SE(3)` unit quaternion preservation on `Floating` bases
//! - `SO(2)` shortest-arc geodesic wrapping in `CubicSplinePath` and `JerkLimitedTrajectory`.

use nalgebra::{DMatrix, Isometry3, UnitQuaternion, UnitVector3, Vector3};
use parry3d::shape::{Ball, SharedShape};
use std::f64::consts::PI;
use std::thread;
use std::time::{Duration, Instant};
use unrust_it::control::{ReactiveServoConfig, ReactiveServoController, ServoTarget};
use unrust_it::manifold::{ClosedChainGraspConstraint, ConstraintManifold};
use unrust_it::pipeline::{
    ActiveTrajectory, CbfSafetyFilter, HorizonStatus, LookaheadTrajectoryMonitor, NullPerception,
    PipelineGoal, RingCommandSink, RrtGlobalPlannerStage, SplitPipeline, SplitPipelineConfig,
    ToppraParameterizerStage, TrajectoryMonitor,
};
use unrust_it::planner::{
    ApproachTarget, CoarsePlannerMode, TwoStageApproachPlanner, TwoStagePlanConfig,
};
use unrust_it::robot::{KinodynamicLimits, LinkId};
use unrust_it::trajectory::{CubicSplinePath, JerkLimitedTrajectory};
use unrust_it::{
    AllowedCollisionMatrix, CollisionEnvironment, Configuration, CpuSimdBatchBackend, FrameId,
    GeometryTier, JointLimit, JointType, LinkGeometry, MultiRobotModel, PlanarDrive, RobotId,
    TaskPose, WorldScene,
};

fn attach_6dof_arm(
    model: &mut MultiRobotModel,
    robot: RobotId,
    parent_link: LinkId,
    mount_pose: Isometry3<f64>,
) -> FrameId {
    let joints = [
        (
            UnitVector3::new_normalize(Vector3::z()),
            mount_pose,
            JointLimit::new(-PI, PI),
            0.05,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Isometry3::translation(0.0, 0.0, 0.12),
            JointLimit::new(-2.2, 2.2),
            0.045,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Isometry3::translation(0.0, 0.0, 0.35),
            JointLimit::new(-2.4, 2.4),
            0.04,
        ),
        (
            UnitVector3::new_normalize(Vector3::z()),
            Isometry3::translation(0.0, 0.0, 0.30),
            JointLimit::new(-PI, PI),
            0.035,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Isometry3::translation(0.0, 0.0, 0.10),
            JointLimit::new(-2.2, 2.2),
            0.03,
        ),
        (
            UnitVector3::new_normalize(Vector3::z()),
            Isometry3::translation(0.0, 0.0, 0.10),
            JointLimit::new(-PI, PI),
            0.03,
        ),
    ];

    let mut cur_parent = parent_link;
    let mut last_frame = FrameId::WORLD;
    for (idx, (axis, origin, limit, radius)) in joints.into_iter().enumerate() {
        let (lid, _, fid) = model
            .add_link_and_joint(
                robot,
                format!("arm_link_{idx}"),
                format!("arm_joint_{idx}"),
                Some(cur_parent),
                origin,
                JointType::Revolute { axis },
                Some(KinodynamicLimits::from_position(limit)),
                radius,
            )
            .expect("valid serial arm link");
        cur_parent = lid;
        last_frame = fid;
    }

    model
        .add_fixed_frame("ee_tcp", last_frame, Isometry3::translation(0.0, 0.0, 0.08))
        .expect("tcp frame")
}

fn build_planar_mobile_arm(drive: PlanarDrive) -> (MultiRobotModel, CollisionEnvironment, FrameId) {
    let mut model = MultiRobotModel::new();
    let (chassis_link, _, _) = model
        .add_mobile_base(
            RobotId(0),
            "agv",
            Isometry3::translation(0.0, 0.0, 0.15),
            drive,
            JointLimit::new(-6.0, 6.0),
            1.5,
            0.25,
        )
        .expect("mobile base");

    let ee_tcp = attach_6dof_arm(
        &mut model,
        RobotId(0),
        chassis_link,
        Isometry3::translation(0.10, 0.0, 0.12),
    );

    let mut env = CollisionEnvironment::new();
    for link in model.links() {
        let geom = if link.id == chassis_link {
            LinkGeometry::from_shape(Isometry3::identity(), SharedShape::cuboid(0.24, 0.18, 0.10))
        } else {
            LinkGeometry::from_shape(
                Isometry3::identity(),
                SharedShape::new(Ball::new(link.bounding_radius * 0.7)),
            )
        };
        env.set_link_geometry(link.id, geom);
    }
    env.set_acm(AllowedCollisionMatrix::from_model(&model));
    (model, env, ee_tcp)
}

#[test]
fn diff_drive_split_pipeline_and_orientation_monitor() {
    let (model, env, ee_tcp) = build_planar_mobile_arm(PlanarDrive::DiffDrive);
    assert_eq!(model.nq(), 9);
    assert_eq!(model.nv(), 8);

    let q_start = vec![0.0, 0.0, 0.0, 0.1, 0.4, -0.5, 0.0, 0.3, 0.0];
    let mut buf = model.create_transform_buffer();
    model.forward_kinematics(&q_start, &mut buf).unwrap();
    let pose_ok = *buf.frame_pose(ee_tcp);
    let pose_flipped = Isometry3::from_parts(
        pose_ok.translation,
        pose_ok.rotation * UnitQuaternion::from_axis_angle(&Vector3::z_axis(), PI),
    );

    let scene = WorldScene::new(model.clone(), env.clone());

    let mut monitor = LookaheadTrajectoryMonitor::default();
    monitor.lookahead_s = 1.0;
    monitor.sample_dt = 0.025;
    monitor.min_clearance_margin = 0.002;
    monitor.geometry_tier = GeometryTier::Convex;
    monitor.goal_tolerance = 0.05;
    monitor.goal_orientation_tolerance = 0.05;

    let hold_traj = ActiveTrajectory::hold(1, scene.scene_revision(), 1, 0.0, q_start.clone());

    // Matching position but 180-deg rotated orientation must NOT report GoalReached.
    let flipped_status = monitor
        .check_horizon(
            &scene,
            Some(&hold_traj),
            0.0,
            &q_start,
            Some(&PipelineGoal::TaskTargets(vec![TaskPose::new(
                ee_tcp,
                pose_flipped,
            )])),
        )
        .unwrap();
    assert!(
        !matches!(flipped_status, HorizonStatus::GoalReached),
        "orientation error of 180 deg must not satisfy goal_orientation_tolerance"
    );

    let aligned_status = monitor
        .check_horizon(
            &scene,
            Some(&hold_traj),
            0.0,
            &q_start,
            Some(&PipelineGoal::TaskTargets(vec![TaskPose::new(
                ee_tcp, pose_ok,
            )])),
        )
        .unwrap();
    assert_eq!(aligned_status, HorizonStatus::GoalReached);

    // Run full DiffDrive (nq=9, nv=8) SplitPipeline end-to-end.
    let mut planner = RrtGlobalPlannerStage::default().with_fixed_seed(true);
    planner.step_size = 0.25;
    planner.max_workspace_step = 0.04;
    planner.max_iterations = 2500;
    planner.seed = 0x6B00_0001;

    let servo_cfg = ReactiveServoConfig {
        safety_margin: 0.015,
        cbf_activation_distance: 0.14,
        ..Default::default()
    };
    let filter = CbfSafetyFilter::new(&model, &env, servo_cfg, 8.0);
    let sink = RingCommandSink::with_capacity_nq_nv(4096, model.nq(), model.nv());

    let (mut rt, planner_handle) = SplitPipeline::spawn(
        scene,
        Configuration::new(q_start.clone()),
        NullPerception,
        monitor,
        planner,
        ToppraParameterizerStage::default(),
        filter,
        sink,
        SplitPipelineConfig {
            planner_period: Duration::from_millis(5),
            integrate_state: true,
            clamp_to_limits: true,
        },
    )
    .expect("spawn DiffDrive SplitPipeline");

    assert!(rt.is_worker_alive());

    let q_goal = Configuration::new(vec![0.8, 0.35, 0.5, -0.3, 0.55, -0.35, 0.2, 0.4, -0.2]);
    let init_dist = model.distance(&q_start, q_goal.as_slice());
    planner_handle
        .set_goal(PipelineGoal::JointTarget(q_goal.clone()))
        .expect("set DiffDrive goal");

    let deadline = Instant::now() + Duration::from_secs(5);
    while rt.active_plan_id() < 1 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for DiffDrive plan"
        );
        rt.tick(0.01).expect("rt tick waiting");
        thread::sleep(Duration::from_millis(1));
    }

    for _ in 0..800 {
        rt.tick(0.01).expect("DiffDrive rt tick");
        assert_eq!(rt.q().len(), 9);
        assert_eq!(rt.dq().len(), 8);
        if model.distance(rt.q(), q_goal.as_slice()) < 0.12 {
            break;
        }
    }

    let final_dist = model.distance(rt.q(), q_goal.as_slice());
    assert!(
        final_dist < init_dist * 0.5,
        "DiffDrive SplitPipeline did not progress toward goal (init={init_dist}, final={final_dist})"
    );
    assert!(rt.is_worker_alive());
    for cmd in rt.sink().iter_chronological() {
        assert_eq!(cmd.q.len(), 9);
        assert_eq!(cmd.dq_cmd.len(), 8);
    }

    planner_handle.shutdown();
}

#[test]
fn ackermann_qp_enforces_curvature_bound_around_obstacle() {
    let wheelbase = 0.6_f64;
    let max_steer_rad = 0.45_f64;
    let kappa_max = max_steer_rad.tan() / wheelbase;

    let (model, mut env, ee_tcp) = build_planar_mobile_arm(PlanarDrive::Ackermann {
        wheelbase,
        max_steer_rad,
    });
    assert_eq!(model.nq(), 9);
    assert_eq!(model.nv(), 8);

    env.add_obstacle(
        SharedShape::new(Ball::new(0.22)),
        Isometry3::translation(0.55, 0.10, 0.30),
    );

    let cfg = ReactiveServoConfig {
        dt: 0.02,
        safety_margin: 0.02,
        cbf_activation_distance: 0.25,
        damping: 0.02,
        ..Default::default()
    };
    let mut ctrl = ReactiveServoController::new(&model, &env, cfg);

    let mut q_curr = vec![0.0, 0.0, 0.0, 0.0, 0.3, -0.4, 0.0, 0.4, 0.0];
    let mut q_prev = q_curr.clone();
    let mut dq_curr = vec![0.0; 8];
    let mut dq_cmd = vec![0.0; 8];

    let mut buf = model.create_transform_buffer();
    model.forward_kinematics(&q_curr, &mut buf).unwrap();
    let base_ee = *buf.frame_pose(ee_tcp);
    let target_pose = Isometry3::from_parts(
        (base_ee.translation.vector + Vector3::new(1.4, 0.8, 0.0)).into(),
        base_ee.rotation,
    );
    let targets = [ServoTarget::pose(ee_tcp, target_pose, 4.0)];

    for step in 0..40 {
        ctrl.step(&model, &env, &q_curr, &dq_curr, &targets, None, &mut dq_cmd)
            .expect("Ackermann servo step");
        assert_eq!(dq_cmd.len(), 8);
        assert!(dq_cmd.iter().all(|v| v.is_finite()));
        assert!(
            dq_cmd[1].abs() <= kappa_max * dq_cmd[0].abs() + 1e-4,
            "step {step}: yaw rate |{}| exceeded Ackermann bound {} * |{}| + 1e-4",
            dq_cmd[1],
            kappa_max,
            dq_cmd[0]
        );
        q_prev.copy_from_slice(&q_curr);
        model.integrate_velocity(&q_prev, &dq_cmd, 0.02, &mut q_curr);
        dq_curr.copy_from_slice(&dq_cmd);
    }

    assert!(
        q_curr[0].hypot(q_curr[1]) > 0.05,
        "Ackermann base failed to advance"
    );
}

#[test]
fn priority_weighted_nominal_dls_ik_favors_higher_priority_arm() {
    let mut model = MultiRobotModel::new();
    let (link0, _, _) = model
        .add_link_and_joint(
            RobotId(0),
            "r0_link",
            "r0_j",
            None,
            Isometry3::translation(0.0, 0.0, 0.2),
            JointType::Revolute {
                axis: UnitVector3::new_normalize(Vector3::y()),
            },
            Some(KinodynamicLimits::from_position(JointLimit::new(-PI, PI))),
            0.04,
        )
        .unwrap();
    let (_link1, _, link1_frame) = model
        .add_link_and_joint(
            RobotId(1),
            "r1_link",
            "r1_j",
            Some(link0),
            Isometry3::translation(0.0, 0.0, 0.4),
            JointType::Revolute {
                axis: UnitVector3::new_normalize(Vector3::y()),
            },
            Some(KinodynamicLimits::from_position(JointLimit::new(-PI, PI))),
            0.04,
        )
        .unwrap();
    let tcp = model
        .add_fixed_frame(
            "shared_tcp",
            link1_frame,
            Isometry3::translation(0.0, 0.0, 0.4),
        )
        .unwrap();

    let mut env = CollisionEnvironment::new();
    env.set_acm(AllowedCollisionMatrix::from_model(&model));

    let q = [0.4, 0.8];
    let dq = [0.0, 0.0];
    let targets = [ServoTarget::Cartesian {
        frame: tcp,
        feedforward_twist: nalgebra::SVector::<f64, 6>::new(0.05, 0.0, 0.0, 0.0, 0.0, 0.0),
        desired_pose: None,
        pose_gain: 0.0,
        active_dims: [true, false, false, false, false, false],
    }];

    // High weight on RobotId(0) => smaller W^{-1}[0] => RobotId(0) moves less, RobotId(1) carries more.
    let cfg_a = ReactiveServoConfig {
        dt: 0.02,
        posture_gain: 0.0,
        ..Default::default()
    }
    .with_arm_priority(RobotId(0), 5.0)
    .with_arm_priority(RobotId(1), 1.0);
    let mut ctrl_a = ReactiveServoController::new(&model, &env, cfg_a);
    let mut dq_a = [0.0; 2];
    ctrl_a
        .step(&model, &env, &q, &dq, &targets, None, &mut dq_a)
        .unwrap();
    assert!(
        dq_a[0].abs() < dq_a[1].abs(),
        "expected higher-priority RobotId(0) to move less: dq_a = {dq_a:?}"
    );

    // Swap weights => RobotId(1) now has smaller W^{-1}[1] and moves less than RobotId(0).
    let cfg_b = ReactiveServoConfig {
        dt: 0.02,
        posture_gain: 0.0,
        ..Default::default()
    }
    .with_arm_priority(RobotId(0), 1.0)
    .with_arm_priority(RobotId(1), 5.0);
    let mut ctrl_b = ReactiveServoController::new(&model, &env, cfg_b);
    let mut dq_b = [0.0; 2];
    ctrl_b
        .step(&model, &env, &q, &dq, &targets, None, &mut dq_b)
        .unwrap();
    assert!(
        dq_b[1].abs() < dq_b[0].abs(),
        "expected higher-priority RobotId(1) to move less: dq_b = {dq_b:?}"
    );
}

#[test]
fn floating_manifold_and_two_stage_planner_preserve_unit_quaternion() {
    let mut model = MultiRobotModel::new();
    let (float_link, _, _) = model
        .add_link_and_joint(
            RobotId(0),
            "float_body",
            "float_joint",
            None,
            Isometry3::identity(),
            JointType::Floating,
            None,
            0.18,
        )
        .unwrap();
    let ee_tcp = attach_6dof_arm(
        &mut model,
        RobotId(0),
        float_link,
        Isometry3::translation(0.05, 0.0, 0.10),
    );
    let ref_frame = model
        .add_fixed_frame("world_ref", FrameId::WORLD, Isometry3::identity())
        .unwrap();

    assert_eq!(model.nq(), 13);
    assert_eq!(model.nv(), 12);

    let mut env = CollisionEnvironment::new();
    for link in model.links() {
        let geom = if link.id == float_link {
            LinkGeometry::from_shape(Isometry3::identity(), SharedShape::cuboid(0.18, 0.14, 0.08))
        } else {
            LinkGeometry::from_shape(
                Isometry3::identity(),
                SharedShape::new(Ball::new(link.bounding_radius * 0.7)),
            )
        };
        env.set_link_geometry(link.id, geom);
    }
    env.set_acm(AllowedCollisionMatrix::from_model(&model));

    let rot0 = UnitQuaternion::from_euler_angles(0.05, -0.04, 0.35);
    let q0 = vec![
        0.0,
        0.0,
        0.4,
        rot0.coords.x,
        rot0.coords.y,
        rot0.coords.z,
        rot0.coords.w,
        0.1,
        0.4,
        -0.5,
        0.0,
        0.3,
        0.0,
    ];

    let mut buf = model.create_transform_buffer();
    model.forward_kinematics(&q0, &mut buf).unwrap();
    let desired_rel = buf.relative_pose(ref_frame, ee_tcp);
    let constraint = ClosedChainGraspConstraint::new_rigid(ref_frame, ee_tcp, desired_rel);

    // 1. Verify ClosedChainGraspConstraint Jacobian has nv=12 columns & project keeps unit quaternion.
    let mut q_pert = q0.clone();
    q_pert[0] += 0.025;
    let d_rot = UnitQuaternion::from_euler_angles(0.04, -0.03, 0.05);
    let q_rot_pert = rot0 * d_rot;
    q_pert[3] = q_rot_pert.coords.x;
    q_pert[4] = q_rot_pert.coords.y;
    q_pert[5] = q_rot_pert.coords.z;
    q_pert[6] = q_rot_pert.coords.w;
    q_pert[7] += 0.04;

    model.forward_kinematics(&q_pert, &mut buf).unwrap();
    let mut jac = DMatrix::<f64>::zeros(6, model.nv());
    constraint
        .jacobian(&model, &buf, &mut jac)
        .expect("floating constraint jacobian");
    assert_eq!(jac.nrows(), 6);
    assert_eq!(jac.ncols(), 12);

    constraint
        .project(&model, &mut q_pert, &mut buf, 1e-6, 30)
        .expect("floating manifold projection converges");
    model.forward_kinematics(&q_pert, &mut buf).unwrap();
    let projected_rel = buf.relative_pose(ref_frame, ee_tcp);
    let pos_err = (projected_rel.translation.vector - desired_rel.translation.vector).norm();
    let rot_err = (projected_rel.rotation * desired_rel.rotation.inverse()).angle();
    assert!(
        pos_err < 1e-4 && rot_err < 1e-4,
        "residual after projection too large: pos_err={pos_err}, rot_err={rot_err}"
    );
    let q_norm = (q_pert[3] * q_pert[3]
        + q_pert[4] * q_pert[4]
        + q_pert[5] * q_pert[5]
        + q_pert[6] * q_pert[6])
        .sqrt();
    assert!((q_norm - 1.0).abs() < 1e-9);

    // 2. Verify TwoStageApproachPlanner on Floating (nq=13, nv=12) preserves unit quaternion.
    env.add_obstacle(
        SharedShape::new(Ball::new(0.10)),
        Isometry3::translation(0.3, -0.45, 0.7),
    );
    let rot_goal = UnitQuaternion::from_euler_angles(0.0, 0.0, 0.55);
    let q_goal_ref = vec![
        0.18,
        0.12,
        0.42,
        rot_goal.coords.x,
        rot_goal.coords.y,
        rot_goal.coords.z,
        rot_goal.coords.w,
        0.2,
        0.45,
        -0.45,
        0.0,
        0.25,
        0.0,
    ];
    model.forward_kinematics(&q_goal_ref, &mut buf).unwrap();
    let goal_pose = *buf.frame_pose(ee_tcp);

    let servo_cfg = ReactiveServoConfig {
        safety_margin: 0.015,
        ..Default::default()
    };
    let cfg = TwoStagePlanConfig {
        coarse_mode: CoarsePlannerMode::RrtConnect,
        rrt_step_size: 0.3,
        rrt_max_iterations: 2000,
        servo_config: servo_cfg,
        max_refinement_steps: 180,
        final_position_tolerance: 5e-3,
        final_orientation_tolerance: 0.05,
        ..Default::default()
    };
    let planner = TwoStageApproachPlanner::new(cfg);
    let plan = planner
        .plan(
            &CpuSimdBatchBackend,
            &model,
            &env,
            None,
            Configuration::new(q0),
            &[ApproachTarget::with_standoff(
                TaskPose::new(ee_tcp, goal_pose),
                Vector3::new(0.0, 0.0, -0.05),
            )],
        )
        .expect("TwoStageApproachPlanner succeeds on Floating base");

    assert!(plan.full_path.len() >= 2);
    for (idx, wp) in plan.full_path.iter().enumerate() {
        let s = wp.as_slice();
        assert_eq!(s.len(), 13);
        assert!(s.iter().all(|v| v.is_finite()), "waypoint {idx} non-finite");
        let norm = (s[3] * s[3] + s[4] * s[4] + s[5] * s[5] + s[6] * s[6]).sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-9,
            "waypoint {idx} lost unit quaternion norm ({norm})"
        );
    }
}

#[test]
fn so2_shortest_arc_wrapping_in_spline_and_jerk_limited() {
    let mut model = MultiRobotModel::new();
    model
        .add_link_and_joint(
            RobotId(0),
            "cont_link",
            "cont_joint",
            None,
            Isometry3::identity(),
            JointType::Continuous {
                axis: UnitVector3::new_normalize(Vector3::z()),
            },
            None,
            0.05,
        )
        .unwrap();
    assert_eq!(model.nq(), 1);
    assert_eq!(model.nv(), 1);

    let wps = [
        Configuration::new(vec![3.0]),
        Configuration::new(vec![-3.0]),
    ];
    let spline = CubicSplinePath::from_waypoints_on_model(&model, &wps).expect("continuous spline");
    let mut q_mid = [0.0];
    let mut dq_mid = [0.0];
    let mut ddq_mid = [0.0];
    spline.evaluate_derivatives(
        spline.total_length() * 0.5,
        &mut q_mid,
        &mut dq_mid,
        &mut ddq_mid,
    );
    assert!(
        q_mid[0].cos() < -0.95,
        "CubicSplinePath took long arc through 0 instead of +/-pi: q_mid = {}",
        q_mid[0]
    );

    let jtraj = JerkLimitedTrajectory::from_boundary_on_model(
        &model,
        &[3.0],
        &[0.0],
        &[0.0],
        &[-3.0],
        &[0.0],
        &[0.0],
        0.5,
    );
    let mut q_s = [0.0];
    let mut v_s = [0.0];
    let mut a_s = [0.0];
    let mut j_s = [0.0];
    jtraj.sample_into(
        jtraj.duration() * 0.5,
        &mut q_s,
        &mut v_s,
        &mut a_s,
        &mut j_s,
    );
    assert!(
        q_s[0].cos() < -0.95,
        "JerkLimitedTrajectory took long arc through 0 instead of +/-pi: q_s = {}",
        q_s[0]
    );
}
