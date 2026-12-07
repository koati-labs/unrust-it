use nalgebra::{Isometry3, Point3, UnitVector3, Vector3};
use parry3d::shape::{Ball, SharedShape};
use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};
use unrust_it::{
    AllowedCollisionMatrix, CallbackPerception, CbfSafetyFilter, CollisionEnvironment,
    Configuration, GeometryTier, JointLimit, LinkGeometry, LookaheadTrajectoryMonitor,
    MultiRobotModel, NullPerception, ObstacleOptions, PipelineGoal, ReactiveServoConfig,
    RingCommandSink, RobotId, RrtGlobalPlannerStage, SplitPipeline, SplitPipelineConfig,
    SyncPipeline, SyncPipelineConfig, ToppraParameterizerStage, TripleBuffer, WorldScene,
};

fn build_arm_scene() -> (WorldScene, Configuration, Configuration, Isometry3<f64>) {
    let mut model = MultiRobotModel::new();
    let limit = JointLimit::new(-PI, PI);
    let segs = [
        (
            UnitVector3::new_normalize(Vector3::z()),
            Vector3::new(0.0, 0.0, 0.25),
            limit,
            0.05,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.45),
            limit,
            0.045,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.40),
            limit,
            0.04,
        ),
    ];

    let arm = model
        .add_serial_arm(
            RobotId(0),
            "arm",
            Isometry3::identity(),
            &segs,
            Isometry3::translation(0.0, 0.0, 0.20),
        )
        .expect("arm topology valid");

    let mut env = CollisionEnvironment::new();
    env.set_acm(AllowedCollisionMatrix::from_model(&model));
    for link in model.links() {
        env.set_link_geometry(
            link.id,
            LinkGeometry::from_capsule(
                Point3::origin(),
                Point3::new(0.0, 0.0, 0.20),
                link.bounding_radius,
            ),
        );
    }

    let q_start = Configuration::new(vec![-1.05, 0.65, 0.45]);
    let q_goal = Configuration::new(vec![1.05, 0.65, 0.45]);
    let q_mid = [0.0, 0.65, 0.45];

    let mut buf = model.create_transform_buffer();
    model.forward_kinematics(&q_mid, &mut buf).unwrap();
    let blocking_pose = *buf.frame_pose(arm.end_effectors[0]);

    let scene = WorldScene::new(model, env);
    (scene, q_start, q_goal, blocking_pose)
}

#[test]
fn triple_buffer_wait_free_spsc_never_tears() {
    #[derive(Clone)]
    struct Payload {
        seq: u64,
        checksum: u64,
        data: [u64; 4],
    }

    let (mut prod, mut cons) = TripleBuffer::new(Payload {
        seq: 0,
        checksum: 7,
        data: [0, 1, 2, 3],
    });
    let done = Arc::new(AtomicBool::new(false));
    let done_c = Arc::clone(&done);

    let reader = thread::spawn(move || {
        let mut last_seq = 0_u64;
        let mut reads = 0_u64;
        while !done_c.load(Ordering::Acquire) {
            if cons.try_acquire_latest() {
                let pkt = cons.latest();
                assert!(pkt.seq >= last_seq, "non-monotonic triple buffer read");
                assert_eq!(pkt.checksum, pkt.seq.wrapping_mul(3).wrapping_add(7));
                assert_eq!(pkt.data[0], pkt.seq);
                assert_eq!(pkt.data[1], pkt.seq + 1);
                assert_eq!(pkt.data[2], pkt.seq + 2);
                assert_eq!(pkt.data[3], pkt.seq + 3);
                last_seq = pkt.seq;
                reads += 1;
            }
        }
        (last_seq, reads)
    });

    for seq in 1..=50_000_u64 {
        let slot = prod.write_slot();
        slot.seq = seq;
        slot.checksum = seq.wrapping_mul(3).wrapping_add(7);
        slot.data = [seq, seq + 1, seq + 2, seq + 3];
        prod.publish();
    }
    done.store(true, Ordering::Release);

    let (last_seq, _reads) = reader.join().expect("reader thread joined");
    assert!(last_seq > 0);
}

fn run_sync_scenario(
    blocking_pose: Isometry3<f64>,
) -> (Vec<Vec<f64>>, usize, usize, Vec<f64>, bool) {
    let (scene, q_start, q_goal, _) = build_arm_scene();
    let model = scene.model().clone();
    let dof = model.dof();
    let mut env = scene.env().clone();
    let mut inserted = false;

    let perception = CallbackPerception(move |ws_scene: &mut WorldScene, time_s: f64| {
        if !inserted && time_s >= 0.12 {
            inserted = true;
            ws_scene.add_obstacle_with_options(
                "popup_sphere",
                SharedShape::new(Ball::new(0.16)),
                blocking_pose,
                ObstacleOptions::default(),
            )?;
            return Ok(true);
        }
        Ok(false)
    });

    let mut monitor = LookaheadTrajectoryMonitor::default();
    monitor.lookahead_s = 1.5;
    monitor.sample_dt = 0.025;
    monitor.min_clearance_margin = 0.004;
    monitor.geometry_tier = GeometryTier::Convex;
    monitor.goal_tolerance = 0.05;

    let mut planner = RrtGlobalPlannerStage::default().with_fixed_seed(true);
    planner.step_size = 0.22;
    planner.max_workspace_step = 0.03;
    planner.max_iterations = 2500;
    planner.seed = 0xDEAD_BEEF_CAFE_0001;

    let servo_cfg = ReactiveServoConfig {
        safety_margin: 0.015,
        cbf_activation_distance: 0.14,
        ..Default::default()
    };
    let filter = CbfSafetyFilter::new(&model, &env, servo_cfg, 8.0);
    let sink = RingCommandSink::with_capacity(2048, dof);

    let mut pipeline = SyncPipeline::new(
        scene,
        q_start,
        perception,
        monitor,
        planner,
        ToppraParameterizerStage::default(),
        filter,
        sink,
        SyncPipelineConfig {
            planner_period_s: 0.02,
            integrate_state: true,
            clamp_to_limits: true,
        },
    )
    .expect("create SyncPipeline");

    pipeline.set_goal(PipelineGoal::JointTarget(q_goal.clone()));

    for _ in 0..800 {
        pipeline.tick(0.01).expect("sync tick succeeds");
    }

    // Verify all recorded configurations are collision-free in the post-insertion environment
    env.add_obstacle(SharedShape::new(Ball::new(0.16)), blocking_pose);
    let mut ws = env.create_workspace(&model);
    let all_free = pipeline
        .sink()
        .iter_chronological()
        .skip(13) // after obstacle was added into scene
        .all(|cmd| {
            pipeline
                .scene()
                .env()
                .is_state_collision_free(&model, &cmd.q, GeometryTier::Convex, &mut ws)
                .unwrap_or(false)
        });

    let recorded: Vec<Vec<f64>> = pipeline
        .sink()
        .iter_chronological()
        .map(|c| c.q.clone())
        .collect();
    let stats = pipeline.stats();
    let final_err = model.distance(pipeline.q(), q_goal.as_slice());
    assert!(
        final_err < 0.05,
        "SyncPipeline failed to converge to goal (err = {final_err})"
    );

    (
        recorded,
        stats.replan_count as usize,
        stats.invalidation_count as usize,
        pipeline.q().to_vec(),
        all_free,
    )
}

#[test]
fn sync_pipeline_is_deterministic_and_replans_on_dynamic_obstacle() {
    let (_, _, _, blocking_pose) = build_arm_scene();

    let (traj_a, replan_a, inv_a, q_a, free_a) = run_sync_scenario(blocking_pose);
    let (traj_b, replan_b, inv_b, q_b, free_b) = run_sync_scenario(blocking_pose);

    assert!(
        free_a && free_b,
        "SyncPipeline entered collision after replan"
    );
    assert!(
        inv_a >= 1,
        "expected >= 1 horizon invalidation, got {inv_a}"
    );
    assert!(
        replan_a >= 2,
        "expected >= 2 plans (initial + replan), got {replan_a}"
    );
    assert_eq!(replan_a, replan_b);
    assert_eq!(inv_a, inv_b);
    assert_eq!(q_a, q_b, "SyncPipeline final state was non-deterministic");
    assert_eq!(
        traj_a, traj_b,
        "SyncPipeline trajectories diverged across identical runs"
    );
}

#[test]
fn split_pipeline_dynamic_obstacle_triggers_automatic_background_replan() {
    let (scene, q_start, q_goal, blocking_pose) = build_arm_scene();
    let model = scene.model().clone();
    let env = scene.env().clone();
    let dof = model.dof();

    let mut monitor = LookaheadTrajectoryMonitor::default();
    monitor.lookahead_s = 1.5;
    monitor.sample_dt = 0.025;
    monitor.min_clearance_margin = 0.004;
    monitor.geometry_tier = GeometryTier::Convex;
    monitor.goal_tolerance = 0.05;

    let mut planner = RrtGlobalPlannerStage::default().with_fixed_seed(true);
    planner.step_size = 0.22;
    planner.max_workspace_step = 0.03;
    planner.max_iterations = 2500;
    planner.seed = 0x1234_5678_9ABC_DEF0;
    let servo_cfg = ReactiveServoConfig {
        safety_margin: 0.015,
        cbf_activation_distance: 0.14,
        ..Default::default()
    };
    let filter = CbfSafetyFilter::new(&model, &env, servo_cfg, 8.0);
    let sink = RingCommandSink::with_capacity(4096, dof);

    let (mut rt, planner_handle) = SplitPipeline::spawn(
        scene,
        q_start,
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
    .expect("spawn SplitPipeline");

    planner_handle
        .set_goal(PipelineGoal::JointTarget(q_goal.clone()))
        .expect("set goal");

    // Step RT until the initial background plan (plan_id >= 1) is acquired and arm starts moving.
    let deadline = Instant::now() + Duration::from_secs(5);
    while rt.active_plan_id() < 1 {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for initial plan"
        );
        rt.tick(0.002).expect("rt tick");
        thread::sleep(Duration::from_millis(1));
    }

    // Advance slightly along the initial plan, then insert a blocking obstacle directly in front of the arm.
    for _ in 0..45 {
        rt.tick(0.002).expect("rt tick pre-obstacle");
    }
    let pre_plan_id = rt.active_plan_id();

    planner_handle
        .mutate_scene(move |ws_scene| {
            ws_scene
                .add_obstacle_with_options(
                    "dynamic_blocker",
                    SharedShape::new(Ball::new(0.16)),
                    blocking_pose,
                    ObstacleOptions::default(),
                )
                .expect("insert dynamic blocker");
        })
        .expect("mutate_scene");

    // Continue ticking RT until background planner invalidates initial plan and publishes new detour.
    let replan_deadline = Instant::now() + Duration::from_secs(5);
    while rt.active_plan_id() <= pre_plan_id {
        assert!(
            Instant::now() < replan_deadline,
            "timed out waiting for automatic background replan (stats = {:?})",
            planner_handle.stats()
        );
        rt.tick(0.002).expect("rt tick waiting for replan");
        thread::sleep(Duration::from_millis(2));
    }

    let replanned_id = rt.active_plan_id();
    assert!(replanned_id > pre_plan_id);

    // Finish driving the RT loop cleanly to the goal under the CBF filter.
    for _ in 0..3500 {
        rt.tick(0.002).expect("rt tick post-replan");
        if model.distance(rt.q(), q_goal.as_slice()) < 0.05 {
            break;
        }
    }

    let final_err = model.distance(rt.q(), q_goal.as_slice());
    let stats = planner_handle.stats();
    assert!(
        stats.invalidation_count >= 1,
        "expected >= 1 invalidation in SplitPipeline, got {:?}",
        stats
    );
    assert!(
        stats.replan_count >= 2,
        "expected >= 2 plans in SplitPipeline, got {:?}",
        stats
    );
    assert!(
        final_err < 0.08,
        "SplitPipeline failed to reach goal after replanning (err = {final_err}, stats = {stats:?})"
    );

    // Verify collision freedom of final configuration against scene including dynamic blocker.
    let mut env_check = env;
    env_check.add_obstacle(SharedShape::new(Ball::new(0.16)), blocking_pose);
    let mut ws = env_check.create_workspace(&model);
    assert!(env_check
        .is_state_collision_free(&model, rt.q(), GeometryTier::Convex, &mut ws)
        .unwrap());

    planner_handle.shutdown();
}
