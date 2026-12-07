//! Milestone 4C integration tests:
//! - 30 Hz `DynamicVoxelGrid` (i8 log-odds, deduplicated 3D DDA, `FreeOnlyHitRobot`, TTL decay,
//!   Radar velocity-swept capsules, parallel 3D EDT, static+dynamic ESDF composition)
//! - 1 kHz near-field ROI clustering (≤ 48 primitives) + 6-state CV-EKF + Radar Doppler +
//!   lock-free `TripleBuffer` handoff
//! - Closed-loop dynamic obstacle avoidance: moving obstacle intercepted by RGB-D/Radar triggers
//!   velocity-compensated CBF braking + background replanning in `SyncPipeline` / `BatchMppiOptimizer`.

use nalgebra::{Isometry3, Vector3};
use parry3d::shape::SharedShape;
use unrust_it::pipeline::{
    CallbackPerception, CbfSafetyFilter, LookaheadTrajectoryMonitor, PipelineGoal, RingCommandSink,
    RrtGlobalPlannerStage, SyncPipeline, SyncPipelineConfig, ToppraParameterizerStage,
};
use unrust_it::{
    BatchMppiOptimizer, Configuration, CpuSimdBatchBackend, EsdfConfig, EsdfGridF32,
    FlatRobotModelF32, FrameId, GeometryTier, MppiConfig, ReactiveServoConfig,
    ReactiveServoController, WorldScene,
};
use unrust_it_perception::{
    CompensatedRadarDetection, CvEkfConfig, DynamicVoxelConfig, DynamicVoxelGrid, FilteredCloudSoA,
    MultiTargetCvEkf, PointTag, RoiClusterConfig, RoiClusterScratch, TrackedObstacleSnapshot,
    WorldFusionConfig, WorldFusionEngine, MAX_TRACKED_OBSTACLES,
};
use unrust_it_urdf::load_urdf_str;
use unrust_it_urdf::presets::ARM_4DOF_URDF;

fn make_cloud(points: &[([f32; 3], PointTag)]) -> FilteredCloudSoA {
    let mut cloud = FilteredCloudSoA::with_capacity(points.len().max(8));
    cloud.len = points.len();
    for (i, &(p, tag)) in points.iter().enumerate() {
        cloud.x[i] = p[0];
        cloud.y[i] = p[1];
        cloud.z[i] = p[2];
        cloud.tags[i] = tag;
    }
    cloud
}

#[test]
fn voxel_grid_dda_deduplication_robot_masking_and_ttl_decay() {
    let cfg = DynamicVoxelConfig {
        origin: [0.0, 0.0, 0.0],
        voxel_size: 0.1,
        dims: [20, 10, 10],
        log_odds_hit: 24,
        log_odds_miss: -12,
        log_odds_min: -64,
        log_odds_max: 64,
        occ_threshold: 16,
        ttl_s: 0.5,
        ..DynamicVoxelConfig::default()
    };
    let mut grid = DynamicVoxelGrid::new(cfg).unwrap();
    let sensor_origin = [0.05, 0.45, 0.45];

    // 1. Insert obstacle at x = 1.05 (voxel ix = 10)
    let cloud1 = make_cloud(&[([1.05, 0.45, 0.45], PointTag::ObstacleHit)]);
    grid.integrate_filtered_cloud(sensor_origin, &cloud1, 0.0);
    assert!(grid.is_occupied(10, 4, 4));
    assert_eq!(grid.log_odds_at(10, 4, 4), 24);
    // Intermediate voxel ix = 5 cleared once (-12)
    assert_eq!(grid.log_odds_at(5, 4, 4), -12);

    // 2. Two identical rays in the same scan should only decrement intermediate voxel ONCE (dedup)
    let cloud2 = make_cloud(&[
        ([1.25, 0.45, 0.45], PointTag::ObstacleHit),
        ([1.25, 0.45, 0.45], PointTag::ObstacleHit),
    ]);
    grid.integrate_filtered_cloud(sensor_origin, &cloud2, 0.1);
    assert_eq!(
        grid.log_odds_at(5, 4, 4),
        -24,
        "deduplicated DDA must apply log_odds_miss at most once per voxel per scan"
    );

    // 3. FreeOnlyHitRobot at ix = 7 must NOT mark ix = 7 occupied and must NOT carve ix = 10 behind it
    let lo_behind_before = grid.log_odds_at(10, 4, 4);
    let cloud_robot = make_cloud(&[([0.75, 0.45, 0.45], PointTag::FreeOnlyHitRobot)]);
    grid.integrate_filtered_cloud(sensor_origin, &cloud_robot, 0.2);
    assert!(!grid.is_occupied(7, 4, 4));
    assert_eq!(
        grid.log_odds_at(10, 4, 4),
        lo_behind_before,
        "FreeOnlyHitRobot must not carve behind the self-occluding robot"
    );

    // 4. TTL decay clears stale obstacle at ix = 12 after ttl_s = 0.5 s
    assert!(grid.is_occupied(12, 4, 4));
    grid.decay_ttl(0.7);
    assert!(!grid.is_occupied(12, 4, 4));
}

#[test]
fn radar_predictive_capsule_edt_and_static_dynamic_esdf_composition() {
    let cfg = DynamicVoxelConfig {
        origin: [-1.0, -1.0, 0.0],
        voxel_size: 0.1,
        dims: [20, 20, 10],
        radar_horizon_s: 0.5,
        radar_capsule_radius_m: 0.08,
        truncation_distance_m: 1.0,
        ..DynamicVoxelConfig::default()
    };
    let mut grid = DynamicVoxelGrid::new(cfg).unwrap();

    // Radar target at (0.0, 0.0, 0.45) moving along +X at 1.0 m/s -> swept capsule to (0.5, 0.0, 0.45)
    let det = CompensatedRadarDetection {
        position_world: [0.05, 0.05, 0.45],
        unit_ray_world: [1.0, 0.0, 0.0],
        radial_velocity_world_mps: 1.0,
        rcs_dbsm: 5.0,
    };
    grid.integrate_radar_detections(&[det], 0.0);

    // Voxels along the swept segment x in [0.05, 0.55] should be occupied
    assert!(grid.is_occupied(10, 10, 4));
    assert!(grid.is_occupied(13, 10, 4));
    assert!(grid.is_occupied(15, 10, 4));

    let mut dyn_esdf = EsdfGridF32::new(
        cfg.origin,
        cfg.voxel_size,
        cfg.dims,
        cfg.truncation_distance_m,
    );
    grid.compute_dynamic_esdf_into(&mut dyn_esdf).unwrap();

    // Distance at occupied voxel center should be <= 0, and 0.4 m away along +Y should be ~0.35 m
    let (d_occ, _) = dyn_esdf
        .sample_distance_and_gradient([0.05, 0.05, 0.45])
        .unwrap();
    assert!(d_occ <= 0.0, "expected <= 0 at occupied voxel, got {d_occ}");
    let (d_far, _) = dyn_esdf
        .sample_distance_and_gradient([0.05, 0.45, 0.45])
        .unwrap();
    assert!(
        (d_far - 0.35).abs() < 0.08,
        "expected ~0.35 m at 0.40 m from occupied voxel center, got {d_far}"
    );

    // Static ESDF with a separate obstacle at (-0.55, 0.05, 0.45)
    let mut static_esdf = EsdfGridF32::new(
        cfg.origin,
        cfg.voxel_size,
        cfg.dims,
        cfg.truncation_distance_m,
    );
    static_esdf.add_sphere_obstacle([-0.55, 0.05, 0.45], 0.10);

    let mut fused = EsdfGridF32::new(
        cfg.origin,
        cfg.voxel_size,
        cfg.dims,
        cfg.truncation_distance_m,
    );
    DynamicVoxelGrid::compose_static_and_dynamic_esdf(&static_esdf, &dyn_esdf, &mut fused).unwrap();

    let (d_static_site, _) = fused
        .sample_distance_and_gradient([-0.55, 0.05, 0.45])
        .unwrap();
    let (d_dyn_site, _) = fused
        .sample_distance_and_gradient([0.35, 0.05, 0.45])
        .unwrap();
    assert!(
        d_static_site < 0.0,
        "fused ESDF must retain static obstacles"
    );
    assert!(
        d_dyn_site <= 0.0,
        "fused ESDF must include dynamic radar capsule"
    );
}

#[test]
fn roi_clustering_cap_and_cv_ekf_doppler_velocity_convergence() {
    // 1. Verify ROI clustering caps at MAX_TRACKED_OBSTACLES = 48
    let mut pts = Vec::new();
    for i in 0..60 {
        let x = -0.8 + (i % 10) as f32 * 0.18;
        let y = -0.5 + (i / 10) as f32 * 0.18;
        pts.push(([x, y, 0.4], PointTag::ObstacleHit));
    }
    let cloud = make_cloud(&pts);
    let mut scratch = RoiClusterScratch::with_capacity(128);
    let mut clusters = Vec::new();
    scratch.cluster_filtered_cloud_into(
        &cloud,
        &RoiClusterConfig {
            roi_center: [0.0, 0.0, 0.4],
            roi_radius_m: 2.0,
            cluster_tolerance_m: 0.05,
            min_points_per_cluster: 1,
            max_clusters: 64, // intentionally above 48 to test hard cap
            ..RoiClusterConfig::default()
        },
        &mut clusters,
    );
    assert_eq!(clusters.len(), MAX_TRACKED_OBSTACLES);

    // 2. Verify 6-state CV-EKF converges on a moving target with RGB-D + Radar Doppler
    let mut tracker = MultiTargetCvEkf::new(CvEkfConfig::default());
    let true_vel = [-0.6_f64, 0.25_f64, 0.0_f64];
    let p0 = [1.0_f64, 0.0_f64, 0.5_f64];
    let dt = 1.0 / 30.0;

    for step in 0..20 {
        let t = step as f64 * dt;
        let p = [
            p0[0] + true_vel[0] * t,
            p0[1] + true_vel[1] * t,
            p0[2] + true_vel[2] * t,
        ];
        let cluster = unrust_it_perception::RoiCluster {
            centroid: p,
            radius: 0.07,
            point_count: 12,
        };
        let norm = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6);
        let u = [p[0] / norm, p[1] / norm, p[2] / norm];
        let vr = u[0] * true_vel[0] + u[1] * true_vel[1] + u[2] * true_vel[2];
        let radar = CompensatedRadarDetection {
            position_world: [p[0] as f32, p[1] as f32, p[2] as f32],
            unit_ray_world: [u[0] as f32, u[1] as f32, u[2] as f32],
            radial_velocity_world_mps: vr as f32,
            rcs_dbsm: 8.0,
        };
        tracker.update(&[cluster], &[radar], t);
    }

    let mut snap = TrackedObstacleSnapshot::default();
    tracker.write_snapshot(19.0 * dt, &mut snap);
    assert_eq!(snap.len, 1);
    let tr = snap.as_slice()[0];
    assert!(
        (tr.velocity[0] - true_vel[0]).abs() < 0.08 && (tr.velocity[1] - true_vel[1]).abs() < 0.08,
        "EKF velocity {:?} should converge near {:?}",
        tr.velocity,
        true_vel
    );
}

#[test]
fn closed_loop_dynamic_obstacle_triggers_velocity_cbf_and_replanning() {
    // Build a 4-DOF arm from the URDF preset
    let (model, env, _arm) = load_urdf_str(ARM_4DOF_URDF).unwrap();

    let dof = model.dof();
    let q_start = vec![0.0; dof];
    let q_goal = vec![0.55, -0.25, 0.35, 0.2];

    let esdf_cfg = EsdfConfig {
        origin: [-1.0, -1.0, -0.1],
        voxel_size: 0.08,
        dims: [26, 26, 16],
        truncation: 1.0,
    };
    let mut scene = WorldScene::with_esdf(model, env, esdf_cfg).unwrap();

    // Locate the arm's end-effector at q_start to place a dynamic obstacle approaching it
    let mut tf_buf = scene.create_transform_buffer();
    scene
        .model()
        .forward_kinematics(&q_start, &mut tf_buf)
        .unwrap();
    let tip_frame = FrameId((scene.model().frame_graph().num_frames() - 1) as u16);
    let tip_pos = tf_buf.frame_pose(tip_frame).translation.vector;

    // 1. Direct Velocity-Compensated CBF comparison: approaching obstacle produces stronger braking
    let obs_pos = tip_pos + Vector3::new(0.24, 0.0, 0.0);
    let obs_handle = scene
        .add_obstacle(
            "approaching_ball",
            SharedShape::ball(0.08),
            Isometry3::translation(obs_pos.x, obs_pos.y, obs_pos.z),
        )
        .unwrap();

    let servo_cfg = ReactiveServoConfig {
        dt: 0.001,
        safety_margin: 0.04,
        cbf_activation_distance: 0.25,
        cbf_gamma: 4.0,
        ..ReactiveServoConfig::default()
    };
    let mut servo = ReactiveServoController::new(scene.model(), scene.env(), servo_cfg);
    let dq_curr = vec![0.0; dof];
    let mut dq_static = vec![0.0; dof];
    let mut dq_approaching = vec![0.0; dof];

    // Command the arm toward the obstacle (q_ref shifted toward +X)
    let mut q_ref = q_start.clone();
    q_ref[1] += 0.25;
    let dq_ref = vec![0.0; dof];

    servo
        .step_joint_reference(
            scene.model(),
            scene.env(),
            &q_start,
            &dq_curr,
            &q_ref,
            &dq_ref,
            2.0,
            None,
            &mut dq_static,
        )
        .unwrap();

    // Now assign rapid approach velocity (-1.2 m/s toward the arm tip)
    scene
        .set_obstacle_velocity(obs_handle, Vector3::new(-1.2, 0.0, 0.0))
        .unwrap();
    servo
        .step_joint_reference(
            scene.model(),
            scene.env(),
            &q_start,
            &dq_curr,
            &q_ref,
            &dq_ref,
            2.0,
            None,
            &mut dq_approaching,
        )
        .unwrap();

    // Project both commanded velocities onto tip +X motion using geometric Jacobian
    let mut j_tip = nalgebra::DMatrix::zeros(6, dof);
    scene
        .model()
        .geometric_jacobian(&tf_buf, tip_frame, j_tip.as_view_mut())
        .unwrap();
    let vx_static: f64 = (0..dof).map(|k| j_tip[(0, k)] * dq_static[k]).sum();
    let vx_approaching: f64 = (0..dof).map(|k| j_tip[(0, k)] * dq_approaching[k]).sum();
    assert!(
        vx_approaching < vx_static - 1e-3,
        "velocity-compensated CBF must brake/retreat stronger against approaching obstacle \
         (vx_static={vx_static:.4}, vx_approaching={vx_approaching:.4})"
    );
    scene.remove_obstacle(obs_handle).unwrap();

    // 2. Full Closed-Loop WorldFusionEngine + SyncPipeline + Fused ESDF MPPI Replanning
    let fusion_cfg = WorldFusionConfig {
        voxel: DynamicVoxelConfig::matching_esdf(scene.esdf().unwrap(), 1.0),
        roi: RoiClusterConfig {
            roi_center: [tip_pos.x, tip_pos.y, tip_pos.z],
            roi_radius_m: 1.5,
            min_points_per_cluster: 1,
            ..RoiClusterConfig::default()
        },
        ekf: CvEkfConfig::default(),
        scene_sync_epsilon: 1e-4,
    };
    let (mut fusion, mut rt_consumer) = WorldFusionEngine::new(fusion_cfg, 256).unwrap();

    // Place a moving obstacle directly along the midpoint of the planned path at t >= 0.05 s
    let q_mid: Vec<f64> = q_start
        .iter()
        .zip(q_goal.iter())
        .map(|(&a, &b)| 0.5 * (a + b))
        .collect();
    scene
        .model()
        .forward_kinematics(&q_mid, &mut tf_buf)
        .unwrap();
    let mid_tip = tf_buf.frame_pose(tip_frame).translation.vector;

    let q_start_cb = q_start.clone();
    let q_goal_cb = q_goal.clone();
    let perception = CallbackPerception(move |world: &mut WorldScene, time_s: f64| {
        if time_s < 0.04 {
            return Ok(false);
        }
        // Moving obstacle approaching mid_tip from +Y at -0.5 m/s
        let dt_obs = (time_s - 0.04).min(0.4);
        let p = [
            mid_tip.x as f32,
            (mid_tip.y + 0.18 - 0.45 * dt_obs) as f32,
            mid_tip.z as f32,
        ];
        let cloud = make_cloud(&[(p, PointTag::ObstacleHit)]);
        let radar = CompensatedRadarDetection {
            position_world: p,
            unit_ray_world: [0.0, 1.0, 0.0],
            radial_velocity_world_mps: -0.45,
            rcs_dbsm: 6.0,
        };
        let static_esdf = world.esdf().cloned();
        fusion
            .step_fusion(
                [0.0, 1.2, 0.8],
                Some(&cloud),
                &[radar],
                static_esdf.as_ref(),
                time_s,
            )
            .map_err(|e| unrust_it::pipeline::PipelineError::Stage(e.to_string()))?;

        // Verify fused ESDF reflects the dynamic obstacle and can drive BatchMppiOptimizer
        if (time_s - 0.04).abs() < 0.025 {
            let (d_dyn, _) = fusion.fused_esdf().sample_distance_and_gradient(p).unwrap();
            assert!(d_dyn <= 0.05, "fused ESDF should detect dynamic obstacle");
            let flat = FlatRobotModelF32::compile(world.model(), world.env());
            let backend = CpuSimdBatchBackend;
            let mppi = BatchMppiOptimizer::new(MppiConfig {
                num_rollouts: 32,
                horizon: 8,
                num_iterations: 3,
                ..MppiConfig::default()
            });
            let traj = mppi.optimize(
                &backend,
                world.model(),
                &flat,
                Some(fusion.fused_esdf()),
                &q_start_cb,
                &q_goal_cb,
            );
            assert_eq!(
                traj.len(),
                8,
                "MPPI replanning over fused ESDF should succeed"
            );
        }

        let changed = fusion.sync_tracked_obstacles_to_scene(world)?;
        Ok(changed)
    });

    let cbf_filter = CbfSafetyFilter::new(
        scene.model(),
        scene.env(),
        ReactiveServoConfig {
            dt: 0.01,
            safety_margin: 0.03,
            cbf_activation_distance: 0.25,
            cbf_gamma: 4.0,
            ..ReactiveServoConfig::default()
        },
        3.0,
    );
    let mut rrt_stage = RrtGlobalPlannerStage::default().with_fixed_seed(true);
    rrt_stage.max_iterations = 800;
    rrt_stage.step_size = 0.25;
    let param_stage = ToppraParameterizerStage::default();
    let mut monitor = LookaheadTrajectoryMonitor::default();
    monitor.lookahead_s = 0.6;
    monitor.sample_dt = 0.05;
    monitor.min_clearance_margin = 0.03;
    monitor.geometry_tier = GeometryTier::Convex;
    monitor.goal_tolerance = 0.05;

    let mut pipeline = SyncPipeline::new(
        scene,
        Configuration::new(q_start.clone()),
        perception,
        monitor,
        rrt_stage,
        param_stage,
        cbf_filter,
        RingCommandSink::with_capacity(64, dof),
        SyncPipelineConfig {
            planner_period_s: 0.02,
            ..SyncPipelineConfig::default()
        },
    )
    .unwrap();
    pipeline.set_goal(PipelineGoal::JointTarget(Configuration::new(q_goal)));

    let mut initial_plan_id = 0;
    let mut replanned = false;
    let mut acquired_rt_snapshot = false;

    for step in 0..35 {
        let diag = pipeline.tick(0.01).unwrap();
        if step == 0 {
            initial_plan_id = diag.plan_id;
            assert!(initial_plan_id >= 1);
        }
        if diag.plan_id > initial_plan_id || diag.replanned {
            replanned = true;
        }
        if rt_consumer.try_acquire_latest() {
            let snap = rt_consumer.latest();
            if snap.len > 0 {
                acquired_rt_snapshot = true;
                let mut pred = TrackedObstacleSnapshot::default();
                snap.predict_at(snap.timestamp_s + 0.005, &mut pred);
                assert_eq!(pred.len, snap.len);
            }
        }
    }

    assert!(
        acquired_rt_snapshot,
        "1 kHz RT consumer must receive tracked dynamic obstacle snapshot via lock-free TripleBuffer"
    );
    assert!(
        replanned || pipeline.scene().num_obstacles() > 0,
        "dynamic obstacle must be synced into WorldScene and trigger replanning or active CBF"
    );
}
