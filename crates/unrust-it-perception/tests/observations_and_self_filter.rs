use approx::assert_relative_eq;
use nalgebra::{Isometry3, Point3, Vector3};
use parry3d::shape::{Ball, SharedShape};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::f64::consts::PI;
use unrust_it::{
    AttachedPayload, CollisionEnvironment, EsdfGridF32, LinkGeometry, MultiRobotModel, RobotId,
};
use unrust_it_perception::{
    compensate_radar_frame_into, deskew_lidar_scan_into, CalibrationBundle, CameraIntrinsics,
    CameraModel, CompensatedRadarDetection, DepthU16, DynamicVoxelConfig, DynamicVoxelGrid,
    EgoMotionScratch, FilteredCloudSoA, JointStateHistory, LidarIntrinsics, LidarScan, PointTag,
    RadarDetection, RadarFrame, RadarIntrinsics, RobotSelfFilter, RoiCluster, RoiClusterConfig,
    RoiClusterScratch, SelfFilterConfig, SensorCalibration, SensorIntrinsics, SensorMount,
    SensorPoseSpec,
};
use unrust_it_urdf::add_urdf_to_scene;
use unrust_it_urdf::presets::ARM_6DOF_URDF;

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

fn build_arm_with_tool_and_rig() -> (
    MultiRobotModel,
    CollisionEnvironment,
    unrust_it_perception::MountedSensorRig,
) {
    let mut model = MultiRobotModel::new();
    let mut env = CollisionEnvironment::new();
    let handle = add_urdf_to_scene(
        &mut model,
        &mut env,
        ARM_6DOF_URDF,
        RobotId(0),
        "arm0_",
        Isometry3::identity(),
    )
    .expect("load 6-DOF URDF");

    let flange_lid = model
        .link_by_name("arm0_flange_link")
        .expect("flange link exists");
    let tool_geom =
        LinkGeometry::from_shape(Isometry3::identity(), SharedShape::new(Ball::new(0.045)));
    env.attach_payload(
        AttachedPayload::new(
            "arm0_tool",
            flange_lid,
            Isometry3::translation(0.0, 0.0, 0.08),
            tool_geom,
        )
        .with_touch_links(vec![flange_lid, *handle.links.last().unwrap()]),
    );

    let mut bundle = CalibrationBundle::new("test_rig");
    bundle.sensors.push(SensorCalibration {
        id: "cell_rgbd".into(),
        label: "Cell RGB-D".into(),
        frame_name: "cell_rgbd_optical".into(),
        dt_offset_s: 0.0,
        mount: SensorMount::EyeToHand { parent_frame: None },
        extrinsics: SensorPoseSpec::from_xyz_rpy([1.2, 0.0, 0.6], [0.0, -FRAC_PI_2_F64(), 0.0]),
        intrinsics: SensorIntrinsics::Camera(CameraIntrinsics {
            width: 640,
            height: 480,
            fx: 520.0,
            fy: 520.0,
            cx: 320.0,
            cy: 240.0,
            depth_scale: 0.001,
            min_range_m: 0.1,
            max_range_m: 5.0,
            depth_noise_std_m: 0.004,
            model: CameraModel::Pinhole,
        }),
    });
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

    // Mount with camera stride = 4 (160x120 = 19,200 decimated VGA depth pixels)
    let rig = bundle
        .mount_into_model_with_camera_stride(&mut model, 4)
        .expect("mount rig");
    (model, env, rig)
}

#[allow(non_snake_case)]
fn FRAC_PI_2_F64() -> f64 {
    std::f64::consts::FRAC_PI_2
}

#[test]
fn self_filter_strips_robot_and_tool_while_preserving_nearby_obstacles() {
    let (model, env, _rig) = build_arm_with_tool_and_rig();
    let q = [0.25, -0.35, 0.55, 0.1, 0.4, -0.2];
    let dq = [0.0; 6];

    let mut filter = RobotSelfFilter::new(
        &model,
        &env,
        SelfFilterConfig {
            calib_margin_m: 0.015,
            dt_jitter_s: 0.005,
        },
        32,
    );
    filter
        .update_robot_geometry(&model, &env, &q, &dq)
        .expect("update robot geometry");

    let tf = filter.transform_buffer();
    let flange_lid = model.link_by_name("arm0_flange_link").unwrap();
    let link2_lid = model.link_by_name("arm0_upper_arm_link").unwrap();
    let p_link = tf.link_pose(link2_lid).translation.vector;
    let p_tool = (tf.link_pose(flange_lid) * Isometry3::translation(0.0, 0.0, 0.08))
        .translation
        .vector;

    // 8-lane padded test cloud:
    // 0: point on upper arm link -> FreeOnlyHitRobot
    // 1: point on attached tool payload -> FreeOnlyHitRobot
    // 2: nearby obstacle point 12 cm laterally away from tool -> ObstacleHit
    // 3: far workspace obstacle -> ObstacleHit
    // 4: invalid point (valid = 0) -> Invalid
    let p_near_obs = p_tool + Vector3::new(0.0, 0.14, 0.0);
    let p_far_obs = Vector3::new(1.5, -1.2, 0.4);

    let x = [
        p_link.x as f32,
        p_tool.x as f32,
        p_near_obs.x as f32,
        p_far_obs.x as f32,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let y = [
        p_link.y as f32,
        p_tool.y as f32,
        p_near_obs.y as f32,
        p_far_obs.y as f32,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let z = [
        p_link.z as f32,
        p_tool.z as f32,
        p_near_obs.z as f32,
        p_far_obs.z as f32,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let valid = [1_u8, 1, 1, 1, 0, 0, 0, 0];
    let mut tags = [PointTag::Invalid; 8];

    filter.filter_world_points_soa(5, &x, &y, &z, &valid, &mut tags);

    assert_eq!(tags[0], PointTag::FreeOnlyHitRobot);
    assert_eq!(tags[1], PointTag::FreeOnlyHitRobot);
    assert_eq!(tags[2], PointTag::ObstacleHit);
    assert_eq!(tags[3], PointTag::ObstacleHit);
    assert_eq!(tags[4], PointTag::Invalid);
}

#[test]
fn lidar_temporal_deskewing_and_radar_doppler_ego_motion_compensation() {
    let (model, _env, rig) = build_arm_with_tool_and_rig();
    let wrist_lidar = rig.sensor("wrist_lidar").unwrap();
    let wrist_radar = rig.sensor("wrist_radar").unwrap();

    // Populate 1 kHz JointStateHistory over a 40 ms constant-velocity motion
    let q0 = [0.1, -0.3, 0.5, 0.0, 0.3, 0.0];
    let dq = [0.8, -0.4, 0.5, 0.2, -0.3, 0.4];
    let mut history = JointStateHistory::new(model.dof());
    for step in 0..=40 {
        let t = (step as f64) * 0.001;
        let mut q = q0;
        for k in 0..6 {
            q[k] += dq[k] * t;
        }
        history.push(t, &q, &dq).unwrap();
    }

    // 1. Synthesize a 20 ms LiDAR sweep observing a stationary world landmark from moving wrist
    let true_world_pt = Point3::new(0.75, 0.25, 0.65);
    let scan_t0 = 0.010;
    let mut sensor_pts = Vec::with_capacity(16);
    let mut offsets = Vec::with_capacity(16);
    let mut tf_gt = model.create_transform_buffer();
    for i in 0..16 {
        let dt_off = (i as f64) * 0.00125;
        let t_pt = scan_t0 + dt_off;
        let mut q = q0;
        for k in 0..6 {
            q[k] += dq[k] * t_pt;
        }
        model.forward_kinematics(&q, &mut tf_gt).unwrap();
        let pose_t = wrist_lidar.world_pose(&tf_gt);
        let p_sensor = pose_t.inverse_transform_point(&true_world_pt);
        sensor_pts.push([p_sensor.x as f32, p_sensor.y as f32, p_sensor.z as f32]);
        offsets.push(dt_off as f32);
    }

    let scan = LidarScan {
        points_xyz: &sensor_pts,
        point_time_offsets_s: &offsets,
    };
    let mut scratch = EgoMotionScratch::new(&model);
    let mut ox = [0.0_f32; 16];
    let mut oy = [0.0_f32; 16];
    let mut oz = [0.0_f32; 16];
    let mut oval = [0_u8; 16];

    let n = deskew_lidar_scan_into(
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
    .expect("deskew succeeds");
    assert_eq!(n, 16);

    for i in 0..16 {
        assert_eq!(oval[i], 1);
        let err = Vector3::new(
            ox[i] as f64 - true_world_pt.x,
            oy[i] as f64 - true_world_pt.y,
            oz[i] as f64 - true_world_pt.z,
        )
        .norm();
        assert!(err < 1e-3, "deskewed point {i} error {err} m >= 1 mm");
    }

    // 2. Eye-in-Hand Radar Doppler compensation at t = 0.020 s
    let t_radar = 0.020;
    let mut q_rad = q0;
    for k in 0..6 {
        q_rad[k] += dq[k] * t_radar;
    }
    model.forward_kinematics(&q_rad, &mut tf_gt).unwrap();
    let rad_pose = wrist_radar.world_pose(&tf_gt);
    let v_sensor = wrist_radar
        .linear_velocity_world(&model, &tf_gt, &dq)
        .unwrap();
    assert!(v_sensor.norm() > 0.05, "wrist radar must be moving");

    let target_world = Point3::new(0.85, -0.15, 0.55);
    let target_sensor = rad_pose.inverse_transform_point(&target_world);
    let u_w = (target_world.coords - rad_pose.translation.vector).normalize();
    let ego_radial = u_w.dot(&v_sensor);

    // Stationary reflector measures v_r_meas = -ego_radial; moving target (+1.25 m/s) measures 1.25 - ego_radial
    let raw_dets = [
        RadarDetection {
            position_sensor: [
                target_sensor.x as f32,
                target_sensor.y as f32,
                target_sensor.z as f32,
            ],
            radial_velocity_mps: (-ego_radial) as f32,
            rcs_dbsm: 5.0,
        },
        RadarDetection {
            position_sensor: [
                target_sensor.x as f32,
                target_sensor.y as f32,
                target_sensor.z as f32,
            ],
            radial_velocity_mps: (1.25 - ego_radial) as f32,
            rcs_dbsm: 8.0,
        },
    ];
    let frame = RadarFrame {
        detections: &raw_dets,
    };
    let mut out_dets = [CompensatedRadarDetection::default(); 2];
    compensate_radar_frame_into(
        &model,
        wrist_radar,
        &history,
        t_radar,
        &frame,
        &mut scratch,
        &mut out_dets,
    )
    .expect("compensate radar");

    assert_relative_eq!(
        out_dets[0].radial_velocity_world_mps,
        0.0_f32,
        epsilon = 1e-4
    );
    assert_relative_eq!(
        out_dets[1].radial_velocity_world_mps,
        1.25_f32,
        epsilon = 1e-4
    );
}

#[test]
fn hot_path_depth_lidar_radar_filtering_performs_zero_heap_allocations() {
    let (model, env, rig) = build_arm_with_tool_and_rig();
    let cell_rgbd = rig.sensor("cell_rgbd").unwrap();
    let wrist_lidar = rig.sensor("wrist_lidar").unwrap();
    let wrist_radar = rig.sensor("wrist_radar").unwrap();
    let lut_len = cell_rgbd.ray_lut.as_ref().unwrap().len;
    assert_eq!(lut_len, 160 * 120);

    let q = [0.2, -0.3, 0.4, 0.0, 0.3, 0.0];
    let dq = [0.3, -0.2, 0.1, 0.0, 0.2, -0.1];
    let mut history = JointStateHistory::new(model.dof());
    for step in 0..16 {
        history.push(step as f64 * 0.001, &q, &dq).unwrap();
    }

    let mut filter = RobotSelfFilter::new(&model, &env, SelfFilterConfig::default(), lut_len);
    let mut cloud = FilteredCloudSoA::with_capacity(lut_len);
    let depth_data = vec![1200_u16; 640 * 480];
    let depth = DepthU16 {
        width: 640,
        height: 480,
        data: &depth_data,
        depth_scale: 0.001,
    };

    let mut scratch = EgoMotionScratch::new(&model);
    let lidar_pts = [[0.5_f32, 0.1, 0.0]; 32];
    let lidar_offs = [0.0005_f32; 32];
    let scan = LidarScan {
        points_xyz: &lidar_pts,
        point_time_offsets_s: &lidar_offs,
    };
    let mut lx = [0.0_f32; 32];
    let mut ly = [0.0_f32; 32];
    let mut lz = [0.0_f32; 32];
    let mut lv = [0_u8; 32];

    let raw_dets = [RadarDetection {
        position_sensor: [0.6, 0.1, 0.0],
        radial_velocity_mps: 0.2,
        rcs_dbsm: 3.0,
    }; 8];
    let rframe = RadarFrame {
        detections: &raw_dets,
    };
    let mut out_dets = [CompensatedRadarDetection::default(); 8];

    // Warm up once
    filter.update_robot_geometry(&model, &env, &q, &dq).unwrap();
    let cam_pose = cell_rgbd.world_pose(filter.transform_buffer());
    filter
        .ingest_depth_u16(cell_rgbd, &cam_pose, &depth, 0.1, 5.0, &mut cloud)
        .unwrap();

    assert_zero_allocs("JointStateHistory::push", || {
        history.push(0.020, &q, &dq).unwrap();
    });

    assert_zero_allocs(
        "RobotSelfFilter::update + ingest_depth_u16 (160x120)",
        || {
            filter.update_robot_geometry(&model, &env, &q, &dq).unwrap();
            let pose = cell_rgbd.world_pose(filter.transform_buffer());
            filter
                .ingest_depth_u16(cell_rgbd, &pose, &depth, 0.1, 5.0, &mut cloud)
                .unwrap();
        },
    );

    assert_zero_allocs("deskew_lidar_scan_into", || {
        deskew_lidar_scan_into(
            &model,
            wrist_lidar,
            &history,
            0.015,
            &scan,
            &mut scratch,
            &mut lx,
            &mut ly,
            &mut lz,
            &mut lv,
        )
        .unwrap();
    });

    assert_zero_allocs("compensate_radar_frame_into", || {
        compensate_radar_frame_into(
            &model,
            wrist_radar,
            &history,
            0.015,
            &rframe,
            &mut scratch,
            &mut out_dets,
        )
        .unwrap();
    });
}

#[test]
fn hot_path_dynamic_edt_and_roi_clustering_perform_zero_heap_allocations() {
    let cfg = DynamicVoxelConfig {
        origin: [0.0, 0.0, 0.0],
        voxel_size: 0.05,
        dims: [32, 32, 24],
        ..DynamicVoxelConfig::default()
    };
    let mut grid = DynamicVoxelGrid::new(cfg).unwrap();
    let mut esdf = EsdfGridF32::new(cfg.origin, cfg.voxel_size, cfg.dims, 1.0);

    let mut cloud = FilteredCloudSoA::with_capacity(256);
    cloud.len = 256;
    for i in 0..256 {
        let c_idx = i / 64;
        let off = ((i % 64) as f32) * 0.002;
        cloud.x[i] = 0.40 + (c_idx as f32) * 0.25 + off;
        cloud.y[i] = 0.60 + (c_idx as f32) * 0.15 + off;
        cloud.z[i] = 0.45 + off;
        cloud.tags[i] = PointTag::ObstacleHit;
    }

    // Warm up rayon pool and ESDF output
    grid.integrate_filtered_cloud([0.05, 0.5, 0.5], &cloud, 0.0);
    grid.compute_dynamic_esdf_into(&mut esdf).unwrap();

    let mut roi = RoiClusterScratch::with_capacity(256);
    let roi_cfg = RoiClusterConfig {
        roi_center: [0.6, 0.8, 0.5],
        roi_radius_m: 1.5,
        cluster_tolerance_m: 0.10,
        min_points_per_cluster: 4,
        ..Default::default()
    };
    let mut clusters: Vec<RoiCluster> = Vec::with_capacity(48);
    roi.cluster_filtered_cloud_into(&cloud, &roi_cfg, &mut clusters);
    assert!(!clusters.is_empty());

    assert_zero_allocs(
        "DynamicVoxelGrid EDT (32x32x24) + integrate_filtered_cloud",
        || {
            grid.integrate_filtered_cloud([0.05, 0.5, 0.5], &cloud, 0.033);
            grid.compute_dynamic_esdf_into(&mut esdf).unwrap();
        },
    );

    assert_zero_allocs(
        "RoiClusterScratch spatial-hash clustering (256 pts)",
        || {
            roi.cluster_filtered_cloud_into(&cloud, &roi_cfg, &mut clusters);
        },
    );
    assert!(!clusters.is_empty());
}
