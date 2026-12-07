use approx::assert_relative_eq;
use nalgebra::{Isometry3, Point3};
use std::f64::consts::PI;
use unrust_it::{CollisionEnvironment, MultiRobotModel, RobotId};
use unrust_it_perception::{
    CalibrationBundle, CameraIntrinsics, CameraModel, LidarIntrinsics, RayLutF32,
    SensorCalibration, SensorIntrinsics, SensorMount, SensorPoseSpec,
};
use unrust_it_urdf::add_urdf_to_scene;
use unrust_it_urdf::presets::ARM_6DOF_URDF;
use wide::f32x8;

#[test]
fn camera_distortion_project_unproject_roundtrip_all_models() {
    let models = [
        CameraModel::Pinhole,
        CameraModel::BrownConrady {
            k1: -0.22,
            k2: 0.065,
            p1: 0.0012,
            p2: -0.0008,
            k3: -0.012,
        },
        CameraModel::KannalaBrandt {
            k1: 0.045,
            k2: -0.012,
            k3: 0.003,
            k4: -0.0005,
        },
    ];

    for model in models {
        let cam = CameraIntrinsics {
            width: 640,
            height: 480,
            fx: 420.0,
            fy: 418.5,
            cx: 321.5,
            cy: 238.0,
            depth_scale: 0.001,
            min_range_m: 0.1,
            max_range_m: 5.0,
            depth_noise_std_m: 0.004,
            model,
        };
        cam.validate().expect("valid camera intrinsics");

        for &u in &[40.0, 160.0, 321.5, 480.0, 600.0] {
            for &v in &[30.0, 120.0, 238.0, 360.0, 450.0] {
                let ray = cam
                    .unproject_ray(u, v)
                    .expect("valid pixel must unproject cleanly");
                assert_relative_eq!(ray.z, 1.0, epsilon = 1e-12);

                let z = 1.75;
                let p_cam = Point3::new(ray.x * z, ray.y * z, ray.z * z);
                let uv_rt = cam.project(&p_cam).expect("reprojection must succeed");
                assert_relative_eq!(uv_rt[0], u, epsilon = 1e-8);
                assert_relative_eq!(uv_rt[1], v, epsilon = 1e-8);
            }
        }
    }
}

#[test]
fn ray_lut_camera_decimated_simd_and_lidar_match_exact() {
    let cam = CameraIntrinsics {
        width: 32,
        height: 24,
        fx: 280.0,
        fy: 280.0,
        cx: 16.0,
        cy: 12.0,
        depth_scale: 0.001,
        min_range_m: 0.1,
        max_range_m: 6.0,
        depth_noise_std_m: 0.005,
        model: CameraModel::BrownConrady {
            k1: -0.18,
            k2: 0.04,
            p1: 0.001,
            p2: -0.001,
            k3: 0.0,
        },
    };

    let lut = RayLutF32::from_camera_decimated(&cam, 2).expect("build decimated camera LUT");
    assert_eq!(lut.width, 16);
    assert_eq!(lut.height, 12);
    assert_eq!(lut.len, 192);
    assert_eq!(lut.padded_len % 8, 0);
    assert!(lut.is_z_depth_ray);

    let depths = f32x8::new([1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75]);
    let (px, py, pz) = lut.project_f32x8(16, depths);
    let px_arr = px.to_array();
    let py_arr = py.to_array();
    let pz_arr = pz.to_array();
    let d_arr = depths.to_array();

    for lane in 0..8 {
        let idx = 16 + lane;
        let row = idx / lut.width;
        let col = idx % lut.width;
        let exact = cam
            .unproject_ray((col * 2) as f64, (row * 2) as f64)
            .expect("exact ray");
        let d = d_arr[lane] as f64;
        assert_relative_eq!(px_arr[lane] as f64, exact.x * d, epsilon = 1e-5);
        assert_relative_eq!(py_arr[lane] as f64, exact.y * d, epsilon = 1e-5);
        assert_relative_eq!(pz_arr[lane] as f64, exact.z * d, epsilon = 1e-5);
    }

    let lidar = LidarIntrinsics {
        azimuth_min_rad: -PI,
        azimuth_max_rad: PI,
        azimuth_steps: 36,
        min_range_m: 0.2,
        max_range_m: 25.0,
        range_noise_std_m: 0.015,
        beam_elevations_rad: vec![-0.25, 0.0, 0.25],
    };
    let lidar_lut = RayLutF32::from_lidar(&lidar).expect("build LiDAR LUT");
    assert_eq!(lidar_lut.width, 36);
    assert_eq!(lidar_lut.height, 3);
    assert!(!lidar_lut.is_z_depth_ray);
    assert_eq!(lidar_lut.padded_len % 8, 0);

    let p = lidar_lut
        .project_scalar(36 + 18, 4.0)
        .expect("mid ring mid azimuth valid");
    let norm = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
    assert_relative_eq!(norm, 4.0_f32, epsilon = 1e-5);
}

#[test]
#[cfg(feature = "io")]
fn calibration_bundle_toml_json_and_opencv_xml_roundtrip() {
    let mut bundle = CalibrationBundle::new("workcell_rig_v1");
    bundle.description = "Eye-to-Hand RGB-D + 3D LiDAR + Eye-in-Hand mmWave Radar".into();
    bundle.sensors.push(SensorCalibration {
        id: "overhead_rgbd".into(),
        label: "Overhead RGB-D".into(),
        frame_name: "overhead_rgbd_optical".into(),
        dt_offset_s: -0.008,
        mount: SensorMount::EyeToHand { parent_frame: None },
        extrinsics: SensorPoseSpec::from_xyz_rpy([0.6, 0.0, 1.35], [0.0, 2.35, 0.0]),
        intrinsics: SensorIntrinsics::Camera(CameraIntrinsics {
            width: 64,
            height: 48,
            fx: 60.0,
            fy: 60.0,
            cx: 32.0,
            cy: 24.0,
            depth_scale: 0.001,
            min_range_m: 0.15,
            max_range_m: 4.5,
            depth_noise_std_m: 0.004,
            model: CameraModel::BrownConrady {
                k1: -0.1,
                k2: 0.02,
                p1: 0.0005,
                p2: -0.0004,
                k3: 0.0,
            },
        }),
    });
    bundle.sensors.push(SensorCalibration {
        id: "wrist_radar".into(),
        label: "Wrist mmWave Radar".into(),
        frame_name: "arm0_wrist_radar".into(),
        dt_offset_s: 0.003,
        mount: SensorMount::EyeInHand {
            link_name: "arm0_flange_link".into(),
        },
        extrinsics: SensorPoseSpec::from_xyz_rpy([0.04, 0.0, 0.02], [0.0, 0.0, 0.0]),
        intrinsics: SensorIntrinsics::Radar(unrust_it_perception::RadarIntrinsics {
            azimuth_fov_rad: 2.0,
            elevation_fov_rad: 0.6,
            min_range_m: 0.05,
            max_range_m: 12.0,
            range_noise_std_m: 0.02,
            doppler_resolution_mps: 0.04,
            max_unambiguous_velocity_mps: 5.0,
        }),
    });

    let toml_text = bundle.to_toml_string().expect("serialize TOML");
    let from_toml = CalibrationBundle::from_toml_str(&toml_text).expect("parse TOML");
    assert_eq!(from_toml, bundle);

    let json_text = bundle.to_json_string_pretty().expect("serialize JSON");
    let from_json = CalibrationBundle::from_json_str(&json_text).expect("parse JSON");
    assert_eq!(from_json, bundle);

    // OpenCV FileStorage XML parsing (Brown-Conrady + 4x4 extrinsics)
    let opencv_xml = r#"<?xml version="1.0"?>
<opencv_storage>
  <image_width>640</image_width>
  <image_height>480</image_height>
  <distortion_model>plumb_bob</distortion_model>
  <camera_matrix type_id="opencv-matrix">
    <rows>3</rows>
    <cols>3</cols>
    <dt>d</dt>
    <data>615.25 0.0 320.5 0.0 614.75 240.25 0.0 0.0 1.0</data>
  </camera_matrix>
  <distortion_coefficients type_id="opencv-matrix">
    <rows>1</rows>
    <cols>5</cols>
    <dt>d</dt>
    <data>-0.14 0.032 0.001 -0.0005 0.004</data>
  </distortion_coefficients>
  <extrinsics_matrix type_id="opencv-matrix">
    <rows>4</rows>
    <cols>4</cols>
    <dt>d</dt>
    <data>
      1.0 0.0 0.0 0.05
      0.0 1.0 0.0 -0.02
      0.0 0.0 1.0 0.08
      0.0 0.0 0.0 1.0
    </data>
  </extrinsics_matrix>
  <depth_scale>0.001</depth_scale>
  <dt_offset_s>-0.004</dt_offset_s>
</opencv_storage>"#;

    let xml_cal = SensorCalibration::from_opencv_xml_str(
        opencv_xml,
        "opencv_wrist_cam",
        SensorMount::EyeInHand {
            link_name: "arm0_flange_link".into(),
        },
    )
    .expect("parse OpenCV XML");

    assert_relative_eq!(xml_cal.dt_offset_s, -0.004, epsilon = 1e-12);
    assert_relative_eq!(xml_cal.extrinsics.xyz[0], 0.05, epsilon = 1e-12);
    assert_relative_eq!(xml_cal.extrinsics.xyz[1], -0.02, epsilon = 1e-12);
    assert_relative_eq!(xml_cal.extrinsics.xyz[2], 0.08, epsilon = 1e-12);
    match xml_cal.intrinsics {
        SensorIntrinsics::Camera(c) => {
            assert_eq!(c.width, 640);
            assert_eq!(c.height, 480);
            assert_relative_eq!(c.fx, 615.25, epsilon = 1e-12);
            assert!(matches!(c.model, CameraModel::BrownConrady { .. }));
        }
        other => panic!("expected Camera intrinsics, got {other:?}"),
    }
}

#[test]
fn eye_to_hand_and_eye_in_hand_fk_and_jacobian_velocity_validation() {
    let mut model = MultiRobotModel::new();
    let mut env = CollisionEnvironment::new();
    let base_pose = Isometry3::translation(0.2, -0.3, 0.0);
    add_urdf_to_scene(
        &mut model,
        &mut env,
        ARM_6DOF_URDF,
        RobotId(0),
        "arm0_",
        base_pose,
    )
    .expect("load 6-DOF URDF");

    let eih_extrinsics = SensorPoseSpec::from_xyz_rpy([0.04, -0.02, 0.07], [0.1, -0.2, 0.3]);
    let eth_extrinsics = SensorPoseSpec::from_xyz_rpy([1.1, 0.4, 1.2], [0.0, 0.8, -2.5]);

    let mut bundle = CalibrationBundle::new("dual_mount_rig");
    bundle.sensors.push(SensorCalibration {
        id: "cell_cam".into(),
        label: "Static Cell Camera".into(),
        frame_name: "cell_cam_optical".into(),
        dt_offset_s: 0.0,
        mount: SensorMount::EyeToHand { parent_frame: None },
        extrinsics: eth_extrinsics,
        intrinsics: SensorIntrinsics::Camera(CameraIntrinsics {
            width: 16,
            height: 12,
            fx: 20.0,
            fy: 20.0,
            cx: 8.0,
            cy: 6.0,
            depth_scale: 0.001,
            min_range_m: 0.1,
            max_range_m: 5.0,
            depth_noise_std_m: 0.005,
            model: CameraModel::Pinhole,
        }),
    });
    bundle.sensors.push(SensorCalibration {
        id: "wrist_cam".into(),
        label: "Wrist Camera".into(),
        frame_name: "arm0_wrist_cam_optical".into(),
        dt_offset_s: -0.005,
        mount: SensorMount::EyeInHand {
            link_name: "arm0_flange_link".into(),
        },
        extrinsics: eih_extrinsics,
        intrinsics: SensorIntrinsics::Camera(CameraIntrinsics {
            width: 16,
            height: 12,
            fx: 20.0,
            fy: 20.0,
            cx: 8.0,
            cy: 6.0,
            depth_scale: 0.001,
            min_range_m: 0.05,
            max_range_m: 3.0,
            depth_noise_std_m: 0.003,
            model: CameraModel::KannalaBrandt {
                k1: 0.02,
                k2: -0.005,
                k3: 0.0,
                k4: 0.0,
            },
        }),
    });

    let rig = bundle
        .mount_into_model(&mut model)
        .expect("mount sensors into MultiRobotModel");
    assert_eq!(rig.eye_to_hand_sensors().count(), 1);
    assert_eq!(rig.eye_in_hand_sensors().count(), 1);

    let cell_cam = rig.sensor("cell_cam").expect("cell_cam mounted");
    let wrist_cam = rig.sensor("wrist_cam").expect("wrist_cam mounted");
    assert!(cell_cam.ray_lut.is_some());
    assert!(wrist_cam.ray_lut.is_some());

    let flange_lid = model
        .link_by_name("arm0_flange_link")
        .expect("flange link exists");

    let q = [0.35, -0.45, 0.60, -0.25, 0.50, -0.30];
    let dq = [0.4, -0.25, 0.35, 0.2, -0.3, 0.5];
    let mut tf_buf = model.create_transform_buffer();
    model.forward_kinematics(&q, &mut tf_buf).expect("fk");

    // 1. Eye-to-Hand sensor matches world extrinsics exactly and has zero linear velocity.
    let eth_pose = cell_cam.world_pose(&tf_buf);
    let expected_eth = eth_extrinsics.to_isometry();
    assert_relative_eq!(
        eth_pose.translation.vector,
        expected_eth.translation.vector,
        epsilon = 1e-12
    );
    let eth_vel = cell_cam
        .linear_velocity_world(&model, &tf_buf, &dq)
        .expect("eth vel");
    assert_relative_eq!(eth_vel.norm(), 0.0, epsilon = 1e-12);

    // 2. Eye-in-Hand sensor tracks `world_T_flange * flange_T_sensor` exactly.
    let eih_pose = wrist_cam.world_pose(&tf_buf);
    let expected_eih = tf_buf.link_pose(flange_lid) * eih_extrinsics.to_isometry();
    assert_relative_eq!(
        eih_pose.translation.vector,
        expected_eih.translation.vector,
        epsilon = 1e-12
    );
    assert_relative_eq!(
        (eih_pose.rotation * expected_eih.rotation.inverse()).angle(),
        0.0,
        epsilon = 1e-12
    );

    // 3. Analytical Eye-in-Hand sensor linear velocity matches central finite differences.
    let v_analytic = wrist_cam
        .linear_velocity_world(&model, &tf_buf, &dq)
        .expect("eih vel");
    let eps = 1e-6;
    let mut q_plus = q;
    let mut q_minus = q;
    for k in 0..q.len() {
        q_plus[k] += eps * dq[k];
        q_minus[k] -= eps * dq[k];
    }
    let mut tf_plus = model.create_transform_buffer();
    let mut tf_minus = model.create_transform_buffer();
    model.forward_kinematics(&q_plus, &mut tf_plus).unwrap();
    model.forward_kinematics(&q_minus, &mut tf_minus).unwrap();
    let v_fd = (wrist_cam.world_pose(&tf_plus).translation.vector
        - wrist_cam.world_pose(&tf_minus).translation.vector)
        / (2.0 * eps);
    assert_relative_eq!(v_analytic, v_fd, epsilon = 1e-6);
}
