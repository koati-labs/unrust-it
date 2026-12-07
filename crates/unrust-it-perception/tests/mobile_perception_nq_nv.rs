//! Milestone 6B perception integration tests for `nq != nv` mobile manipulators (`DiffDrive`, `nq=9, nv=8`).

use approx::assert_relative_eq;
use nalgebra::{DMatrix, Isometry3, Point3, Vector3};
use parry3d::shape::SharedShape;
use std::f64::consts::PI;
use unrust_it::{
    AllowedCollisionMatrix, CollisionEnvironment, JointLimit, LinkGeometry, MultiRobotModel,
    PlanarDrive, RobotId, WorldScene,
};
use unrust_it_perception::{
    compensate_radar_frame_into, deskew_lidar_scan_into, CalibrationBundle,
    CompensatedRadarDetection, EgoMotionScratch, FilteredCloudSoA, JointStateHistory,
    LidarIntrinsics, LidarScan, PointTag, RadarDetection, RadarFrame, RadarIntrinsics,
    RobotSelfFilter, SelfFilterConfig, SensorCalibration, SensorIntrinsics, SensorMount,
    SensorPoseSpec, WorldFusionConfig, WorldFusionEngine,
};
use unrust_it_urdf::add_urdf_to_scene_with_parent;
use unrust_it_urdf::presets::ARM_6DOF_URDF;

#[test]
fn diff_drive_nq9_nv8_history_deskew_self_filter_and_fusion() {
    let mut model = MultiRobotModel::new();
    let mut env = CollisionEnvironment::new();

    let (chassis_link, _, _) = model
        .add_mobile_base(
            RobotId(0),
            "agv",
            Isometry3::translation(0.0, 0.0, 0.15),
            PlanarDrive::DiffDrive,
            JointLimit::new(-10.0, 10.0),
            2.0,
            0.30,
        )
        .expect("mobile base");
    env.set_link_geometry(
        chassis_link,
        LinkGeometry::from_shape(Isometry3::identity(), SharedShape::cuboid(0.28, 0.22, 0.12)),
    );

    let _arm = add_urdf_to_scene_with_parent(
        &mut model,
        &mut env,
        ARM_6DOF_URDF,
        RobotId(0),
        "arm0_",
        Some(chassis_link),
        Isometry3::translation(0.10, 0.0, 0.14),
    )
    .expect("mount 6-DOF arm on DiffDrive base");
    env.set_acm(AllowedCollisionMatrix::from_model(&model));

    assert_eq!(model.nq(), 9);
    assert_eq!(model.nv(), 8);

    let mut bundle = CalibrationBundle::new("mobile_rig");
    bundle.sensors.push(SensorCalibration {
        id: "wrist_lidar".into(),
        label: "Wrist LiDAR".into(),
        frame_name: "arm0_wrist_lidar".into(),
        dt_offset_s: 0.0,
        mount: SensorMount::EyeInHand {
            link_name: "arm0_flange_link".into(),
        },
        extrinsics: SensorPoseSpec::from_xyz_rpy([0.04, 0.0, 0.03], [0.0, 0.0, 0.0]),
        intrinsics: SensorIntrinsics::Lidar(LidarIntrinsics {
            azimuth_min_rad: -PI,
            azimuth_max_rad: PI,
            azimuth_steps: 32,
            min_range_m: 0.1,
            max_range_m: 15.0,
            range_noise_std_m: 0.01,
            beam_elevations_rad: vec![0.0],
        }),
    });
    bundle.sensors.push(SensorCalibration {
        id: "wrist_radar".into(),
        label: "Wrist Radar".into(),
        frame_name: "arm0_wrist_radar".into(),
        dt_offset_s: 0.0,
        mount: SensorMount::EyeInHand {
            link_name: "arm0_flange_link".into(),
        },
        extrinsics: SensorPoseSpec::from_xyz_rpy([0.03, 0.02, 0.04], [0.0, 0.0, 0.0]),
        intrinsics: SensorIntrinsics::Radar(RadarIntrinsics {
            azimuth_fov_rad: 2.0,
            elevation_fov_rad: 0.8,
            min_range_m: 0.05,
            max_range_m: 10.0,
            range_noise_std_m: 0.02,
            doppler_resolution_mps: 0.05,
            max_unambiguous_velocity_mps: 6.0,
        }),
    });

    let rig = bundle
        .mount_into_model_with_camera_stride(&mut model, 4)
        .expect("mount eye-in-hand rig");
    let wrist_lidar = rig.sensor("wrist_lidar").unwrap();
    let wrist_radar = rig.sensor("wrist_radar").unwrap();

    // Populate JointStateHistory across +/-pi yaw wrap-around using DiffDrive nq=9, nv=8 integration.
    let q0 = vec![0.0, 0.0, 3.12, 0.1, -0.3, 0.5, 0.0, 0.3, 0.0];
    let dq = vec![0.6, 1.5, 0.2, -0.1, 0.15, 0.0, 0.1, -0.1];
    let mut history = JointStateHistory::new_for_model(&model);
    let mut q_step = q0.clone();
    let mut q_prev = q0.clone();
    for step in 0..20 {
        let t = (step as f64) * 0.001;
        history.push(t, &q_step, &dq).expect("push nq=9 nv=8");
        q_prev.copy_from_slice(&q_step);
        model.integrate_velocity(&q_prev, &dq, 0.001, &mut q_step);
    }

    // Verify finite-difference vs analytical mounted sensor linear velocity at nq=9, nv=8.
    let mut q_eval = vec![0.0; 9];
    let mut dq_eval = vec![0.0; 8];
    assert!(history.interpolate_on_model_into(&model, 0.015, &mut q_eval, &mut dq_eval));
    let mut tf = model.create_transform_buffer();
    model.forward_kinematics(&q_eval, &mut tf).unwrap();
    let mut jac_buf = DMatrix::<f64>::zeros(6, model.nv());
    let v_ana = wrist_radar
        .linear_velocity_world_with_scratch(&model, &tf, &dq_eval, &mut jac_buf)
        .expect("mounted sensor linear velocity with scratch");

    let eps = 1e-6;
    let mut q_p = vec![0.0; 9];
    let mut q_m = vec![0.0; 9];
    let mut tf_p = model.create_transform_buffer();
    let mut tf_m = model.create_transform_buffer();
    model.integrate_velocity(&q_eval, &dq_eval, eps, &mut q_p);
    model.integrate_velocity(&q_eval, &dq_eval, -eps, &mut q_m);
    model.forward_kinematics(&q_p, &mut tf_p).unwrap();
    model.forward_kinematics(&q_m, &mut tf_m).unwrap();
    let v_fd = (wrist_radar.world_pose(&tf_p).translation.vector
        - wrist_radar.world_pose(&tf_m).translation.vector)
        / (2.0 * eps);
    assert!(
        (v_ana - v_fd).norm() < 1e-3,
        "v_ana = {v_ana:?}, v_fd = {v_fd:?}"
    );

    // Synthesize a 14 ms LiDAR sweep crossing yaw = +/-pi and verify deskew_lidar_scan_into.
    let true_world_pt = Point3::new(-0.85, 0.20, 0.70);
    let scan_t0 = 0.004;
    let mut sensor_pts = Vec::with_capacity(12);
    let mut offsets = Vec::with_capacity(12);
    let mut q_tmp = vec![0.0; 9];
    let mut dq_tmp = vec![0.0; 8];
    for i in 0..12 {
        let dt_off = (i as f64) * 0.0012;
        assert!(history.interpolate_on_model_into(
            &model,
            scan_t0 + dt_off,
            &mut q_tmp,
            &mut dq_tmp,
        ));
        model.forward_kinematics(&q_tmp, &mut tf).unwrap();
        let p_sensor = wrist_lidar
            .world_pose(&tf)
            .inverse_transform_point(&true_world_pt);
        sensor_pts.push([p_sensor.x as f32, p_sensor.y as f32, p_sensor.z as f32]);
        offsets.push(dt_off as f32);
    }

    let mut scratch = EgoMotionScratch::new(&model);
    let scan = LidarScan {
        points_xyz: &sensor_pts,
        point_time_offsets_s: &offsets,
    };
    let mut ox = [0.0_f32; 12];
    let mut oy = [0.0_f32; 12];
    let mut oz = [0.0_f32; 12];
    let mut oval = [0_u8; 12];
    let count = deskew_lidar_scan_into(
        &model,
        wrist_lidar,
        &history,
        scan_t0,
        &scan,
        &mut scratch,
        &mut ox,
        &mut oy,
        &mut oz,
        &mut oval,
    )
    .expect("DiffDrive deskew succeeds");
    assert_eq!(count, 12);
    for i in 0..12 {
        assert_eq!(oval[i], 1);
        let err = Vector3::new(
            ox[i] as f64 - true_world_pt.x,
            oy[i] as f64 - true_world_pt.y,
            oz[i] as f64 - true_world_pt.z,
        )
        .norm();
        assert!(err < 2e-3, "deskew point {i} error {err} m across pi wrap");
    }

    // Verify compensate_radar_frame_into at nq=9, nv=8.
    model.forward_kinematics(&q_eval, &mut tf).unwrap();
    let rad_pose = wrist_radar.world_pose(&tf);
    let target_world = Point3::new(-0.90, -0.10, 0.75);
    let target_sensor = rad_pose.inverse_transform_point(&target_world);
    let u_w = (target_world.coords - rad_pose.translation.vector).normalize();
    let ego_rad = u_w.dot(&v_ana);
    let raw_dets = [RadarDetection {
        position_sensor: [
            target_sensor.x as f32,
            target_sensor.y as f32,
            target_sensor.z as f32,
        ],
        radial_velocity_mps: (-ego_rad) as f32,
        rcs_dbsm: 5.0,
    }];
    let mut comp_dets = [CompensatedRadarDetection::default(); 1];
    compensate_radar_frame_into(
        &model,
        wrist_radar,
        &history,
        0.015,
        &RadarFrame {
            detections: &raw_dets,
        },
        &mut scratch,
        &mut comp_dets,
    )
    .expect("compensate radar nq=9 nv=8");
    assert_relative_eq!(
        comp_dets[0].radial_velocity_world_mps,
        0.0_f32,
        epsilon = 1e-3
    );

    // Verify RobotSelfFilter accepts nq=9, nv=8.
    let mut self_filter = RobotSelfFilter::new(&model, &env, SelfFilterConfig::default(), 64);
    self_filter
        .update_robot_geometry(&model, &env, &q_eval, &dq_eval)
        .expect("self filter update geometry with nq=9, nv=8");

    // Verify WorldFusionEngine + sync_tracked_obstacles_to_scene on DiffDrive WorldScene.
    let mut scene = WorldScene::new(model, env);
    let (mut fusion, mut rt_cons) =
        WorldFusionEngine::new(WorldFusionConfig::default(), 256).expect("fusion engine");
    let mut cloud = FilteredCloudSoA::with_capacity(8);
    cloud.len = 2;
    cloud.x[0] = 1.2;
    cloud.y[0] = 0.4;
    cloud.z[0] = 0.6;
    cloud.tags[0] = PointTag::ObstacleHit;
    cloud.x[1] = 1.24;
    cloud.y[1] = 0.42;
    cloud.z[1] = 0.61;
    cloud.tags[1] = PointTag::ObstacleHit;

    let det = CompensatedRadarDetection {
        position_world: [1.22, 0.41, 0.60],
        unit_ray_world: [1.0, 0.0, 0.0],
        radial_velocity_world_mps: 0.0,
        rcs_dbsm: 6.0,
    };
    fusion
        .step_fusion([0.0, 0.0, 0.6], Some(&cloud), &[det], None, 0.02)
        .expect("step_fusion on DiffDrive");
    assert!(rt_cons.try_acquire_latest());
    let changed = fusion
        .sync_tracked_obstacles_to_scene(&mut scene)
        .expect("sync tracked obstacles to DiffDrive scene");
    assert!(changed && scene.obstacles().count() > 0);
}
