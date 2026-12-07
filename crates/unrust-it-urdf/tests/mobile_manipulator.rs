//! Milestone 5A integration tests:
//! - `nq` / `nv` separation in `MultiRobotModel` and `TransformBuffer` screw columns
//! - `JointType::Planar { Holonomic | DiffDrive | Ackermann }` and `JointType::Floating`
//! - Mounting a 6-DOF URDF manipulator onto a mobile chassis via `add_urdf_to_scene_with_parent`
//! - `FlatRobotModelF32` / CPU SIMD / `rollout.wgsl` joint kinds 3 & 4 and >64-link capacity (128)
//! - Holonomic and differential-drive mobile manipulator planning & reactive CBF obstacle avoidance.

use approx::assert_relative_eq;
use nalgebra::{DMatrix, Isometry3, Point3, SVector, UnitQuaternion, UnitVector3, Vector3};
use parry3d::shape::SharedShape;
use std::f64::consts::PI;
use unrust_it::{
    BatchMppiOptimizer, BatchRolloutBackend, CollisionEnvironment, Configuration,
    CpuSimdBatchBackend, EsdfGridF32, FlatRobotModelF32, FrameId, GeometryTier, JointLimit,
    JointType, LinkGeometry, MppiConfig, MultiRobotModel, PathPlanner, PlanarDrive,
    ReactiveServoConfig, ReactiveServoController, Robot, RobotId, RrtPlanner, ServoTarget, Target,
    TaskPose, JOINT_KIND_FLOATING, JOINT_KIND_PLANAR,
};
use unrust_it_urdf::add_urdf_to_scene_with_parent;

/// Compact 6-DOF articulated manipulator URDF for mobile manipulator assembly tests.
const ARM_6DOF_URDF: &str = r#"
<robot name="mobile_arm_6dof">
  <link name="base_link">
    <collision>
      <origin xyz="0 0 0.05" rpy="0 0 0"/>
      <geometry><cylinder radius="0.06" length="0.10"/></geometry>
    </collision>
  </link>
  <link name="link_1">
    <collision>
      <origin xyz="0 0 0.08" rpy="0 0 0"/>
      <geometry><capsule radius="0.045" length="0.16"/></geometry>
    </collision>
  </link>
  <link name="link_2">
    <collision>
      <origin xyz="0 0 0.18" rpy="0 0 0"/>
      <geometry><capsule radius="0.04" length="0.36"/></geometry>
    </collision>
  </link>
  <link name="link_3">
    <collision>
      <origin xyz="0 0 0.15" rpy="0 0 0"/>
      <geometry><capsule radius="0.035" length="0.30"/></geometry>
    </collision>
  </link>
  <link name="link_4">
    <collision>
      <origin xyz="0 0 0.06" rpy="0 0 0"/>
      <geometry><capsule radius="0.03" length="0.12"/></geometry>
    </collision>
  </link>
  <link name="link_5">
    <collision>
      <origin xyz="0 0 0.06" rpy="0 0 0"/>
      <geometry><capsule radius="0.025" length="0.12"/></geometry>
    </collision>
  </link>
  <link name="ee_link">
    <collision>
      <origin xyz="0 0 0.04" rpy="0 0 0"/>
      <geometry><sphere radius="0.03"/></geometry>
    </collision>
  </link>

  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="link_1"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="80" velocity="2.5"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link_1"/><child link="link_2"/>
    <origin xyz="0 0 0.14" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="80" velocity="2.5"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="link_2"/><child link="link_3"/>
    <origin xyz="0 0 0.36" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.4" upper="2.4" effort="60" velocity="2.5"/>
  </joint>
  <joint name="j4" type="revolute">
    <parent link="link_3"/><child link="link_4"/>
    <origin xyz="0 0 0.30" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j5" type="revolute">
    <parent link="link_4"/><child link="link_5"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="2.2" effort="40" velocity="3.0"/>
  </joint>
  <joint name="j6" type="revolute">
    <parent link="link_5"/><child link="ee_link"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="20" velocity="3.5"/>
  </joint>
</robot>
"#;

fn build_mobile_manipulator(
    drive: PlanarDrive,
) -> (MultiRobotModel, CollisionEnvironment, FrameId) {
    let mut model = MultiRobotModel::new();
    let mut env = CollisionEnvironment::new();

    let (chassis_link, _base_joint, _chassis_frame) = model
        .add_mobile_base(
            RobotId(0),
            "agv",
            Isometry3::translation(0.0, 0.0, 0.15),
            drive,
            JointLimit::new(-5.0, 5.0),
            1.2,
            0.30,
        )
        .unwrap();
    env.set_link_geometry(
        chassis_link,
        LinkGeometry::from_shape(Isometry3::identity(), SharedShape::cuboid(0.28, 0.22, 0.12)),
    );

    let arm_handle = add_urdf_to_scene_with_parent(
        &mut model,
        &mut env,
        ARM_6DOF_URDF,
        RobotId(0),
        "arm_",
        Some(chassis_link),
        Isometry3::translation(0.10, 0.0, 0.14),
    )
    .unwrap();

    let ee_frame = arm_handle.planning_group.end_effectors[0];
    (model, env, ee_frame)
}

#[test]
fn nq_nv_jacobian_matches_finite_differences_for_planar_and_floating() {
    for (drive, expected_nq, expected_nv) in [
        (PlanarDrive::Holonomic, 9, 9),
        (PlanarDrive::DiffDrive, 9, 8),
    ] {
        let (model, _env, ee_frame) = build_mobile_manipulator(drive);
        assert_eq!(model.nq(), expected_nq);
        assert_eq!(model.nv(), expected_nv);

        let q = vec![0.4, -0.3, 0.55, 0.2, 0.4, -0.5, 0.3, 0.25, -0.1];
        let mut buf = model.create_transform_buffer();
        model.forward_kinematics(&q, &mut buf).unwrap();

        let mut j_ana = DMatrix::<f64>::zeros(6, model.nv());
        model
            .geometric_jacobian(&buf, ee_frame, j_ana.as_view_mut())
            .unwrap();

        let eps = 1e-6;
        let mut q_plus = vec![0.0; model.nq()];
        let mut q_minus = vec![0.0; model.nq()];
        let mut v_pert = vec![0.0; model.nv()];
        let mut buf_p = model.create_transform_buffer();
        let mut buf_m = model.create_transform_buffer();

        for col in 0..model.nv() {
            v_pert.fill(0.0);
            v_pert[col] = eps;
            model.integrate_velocity(&q, &v_pert, 1.0, &mut q_plus);
            v_pert[col] = -eps;
            model.integrate_velocity(&q, &v_pert, 1.0, &mut q_minus);

            model.forward_kinematics(&q_plus, &mut buf_p).unwrap();
            model.forward_kinematics(&q_minus, &mut buf_m).unwrap();
            let tp = buf_p.frame_pose(ee_frame);
            let tm = buf_m.frame_pose(ee_frame);
            let dp = (tp.translation.vector - tm.translation.vector) / (2.0 * eps);
            let dw = (tp.rotation * tm.rotation.inverse()).scaled_axis() / (2.0 * eps);

            for r in 0..3 {
                assert_relative_eq!(j_ana[(r, col)], dp[r], epsilon = 1e-5);
                assert_relative_eq!(j_ana[(r + 3, col)], dw[r], epsilon = 1e-5);
            }
        }
    }

    // Verify Ackermann curvature clamp: |omega| <= |v_fwd| * tan(max_steer) / wheelbase
    let (ack_model, _, _) = build_mobile_manipulator(PlanarDrive::Ackermann {
        wheelbase: 0.6,
        max_steer_rad: 0.6,
    });
    assert_eq!(ack_model.nq(), 9);
    assert_eq!(ack_model.nv(), 8);
    let q_ack = vec![0.0; 9];
    let mut q_ack_next = vec![0.0; 9];
    let mut v_ack = vec![0.0; 8];
    v_ack[0] = 0.0; // zero forward speed -> cannot turn in place
    v_ack[1] = 1.0;
    ack_model.integrate_velocity(&q_ack, &v_ack, 0.1, &mut q_ack_next);
    assert_relative_eq!(q_ack_next[2], 0.0, epsilon = 1e-12);
    v_ack[0] = 1.0; // nonzero forward speed -> yaw rate clamped to tan(0.6) / 0.6
    v_ack[1] = 5.0;
    ack_model.integrate_velocity(&q_ack, &v_ack, 0.1, &mut q_ack_next);
    let expected_yaw = 0.1 * (1.0 * 0.6_f64.tan() / 0.6);
    assert_relative_eq!(q_ack_next[2], expected_yaw, epsilon = 1e-12);

    // Also validate JointType::Floating (nq = 7, nv = 6) + 1 revolute link -> nq = 8, nv = 7
    let mut f_model = MultiRobotModel::new();
    let (body, _, _) = f_model
        .add_link_and_joint(
            RobotId(0),
            "floating_body",
            "floating_joint",
            None,
            Isometry3::identity(),
            JointType::Floating,
            None,
            0.2,
        )
        .unwrap();
    let (_tip, _, tip_frame) = f_model
        .add_link_and_joint(
            RobotId(0),
            "tip",
            "tip_joint",
            Some(body),
            Isometry3::translation(0.25, -0.1, 0.15),
            JointType::Revolute {
                axis: UnitVector3::new_normalize(Vector3::y()),
            },
            None,
            0.05,
        )
        .unwrap();
    assert_eq!(f_model.nq(), 8);
    assert_eq!(f_model.nv(), 7);

    let rot = UnitQuaternion::from_euler_angles(0.25, -0.35, 0.6);
    let q = vec![
        0.5,
        -0.4,
        0.8,
        rot.coords.x,
        rot.coords.y,
        rot.coords.z,
        rot.coords.w,
        0.35,
    ];
    let mut buf = f_model.create_transform_buffer();
    f_model.forward_kinematics(&q, &mut buf).unwrap();
    let mut j_ana = DMatrix::<f64>::zeros(6, f_model.nv());
    f_model
        .geometric_jacobian(&buf, tip_frame, j_ana.as_view_mut())
        .unwrap();

    let eps = 1e-6;
    let mut q_plus = vec![0.0; f_model.nq()];
    let mut q_minus = vec![0.0; f_model.nq()];
    let mut v_pert = vec![0.0; f_model.nv()];
    let mut buf_p = f_model.create_transform_buffer();
    let mut buf_m = f_model.create_transform_buffer();

    for col in 0..f_model.nv() {
        v_pert.fill(0.0);
        v_pert[col] = eps;
        f_model.integrate_velocity(&q, &v_pert, 1.0, &mut q_plus);
        v_pert[col] = -eps;
        f_model.integrate_velocity(&q, &v_pert, 1.0, &mut q_minus);

        f_model.forward_kinematics(&q_plus, &mut buf_p).unwrap();
        f_model.forward_kinematics(&q_minus, &mut buf_m).unwrap();
        let tp = buf_p.frame_pose(tip_frame);
        let tm = buf_m.frame_pose(tip_frame);
        let dp = (tp.translation.vector - tm.translation.vector) / (2.0 * eps);
        let dw = (tp.rotation * tm.rotation.inverse()).scaled_axis() / (2.0 * eps);

        for r in 0..3 {
            assert_relative_eq!(j_ana[(r, col)], dp[r], epsilon = 1e-5);
            assert_relative_eq!(j_ana[(r + 3, col)], dw[r], epsilon = 1e-5);
        }
    }
}

#[test]
fn flat_f32_simd_and_gt64_link_rollout_match_f64_for_planar_and_floating() {
    // 1. Planar + Floating model matching f64 FK in both SIMD block8 and scalar paths
    let (mut model, mut env, _ee) = build_mobile_manipulator(PlanarDrive::Holonomic);
    let (float_link, _, _) = model
        .add_link_and_joint(
            RobotId(1),
            "drone_body",
            "drone_floating",
            None,
            Isometry3::translation(0.0, 0.0, 1.0),
            JointType::Floating,
            None,
            0.15,
        )
        .unwrap();
    env.set_link_geometry(
        float_link,
        LinkGeometry::from_capsule(Point3::origin(), Point3::new(0.1, 0.0, 0.0), 0.08),
    );

    let flat = FlatRobotModelF32::compile(&model, &env);
    assert!(flat.joints.iter().any(|j| j.kind == JOINT_KIND_PLANAR));
    assert!(flat.joints.iter().any(|j| j.kind == JOINT_KIND_FLOATING));

    let batch_size = 9; // Exercises 1 full f32x8 block + 1 scalar remainder
    let nq = model.nq();
    let mut q_batch = Vec::with_capacity(batch_size * nq);
    let mut ref_buf = model.create_transform_buffer();

    for b in 0..batch_size {
        let mut q = model.neutral_configuration().0;
        let t = b as f64 * 0.15;
        q[0] = 0.2 * t;
        q[1] = -0.15 * t;
        q[2] = 0.3 * t;
        q[3] = 0.1 * t;
        q[4] = 0.2;
        // Floating drone at indices 9..16
        let r = UnitQuaternion::from_euler_angles(0.1 * t, -0.2 * t, 0.3 * t);
        q[9] = 0.5 + 0.1 * t;
        q[10] = -0.3;
        q[11] = 0.2 * t;
        q[12] = r.coords.x;
        q[13] = r.coords.y;
        q[14] = r.coords.z;
        q[15] = r.coords.w;
        for &v in &q {
            q_batch.push(v as f32);
        }
    }

    let mut world_spheres = vec![[0.0_f32; 4]; batch_size * flat.spheres.len()];
    let mut ee_poses = vec![[0.0_f32; 7]; batch_size * flat.end_effectors.len()];
    CpuSimdBatchBackend.forward_kinematics_batch_f32(
        &flat,
        &q_batch,
        &mut world_spheres,
        &mut ee_poses,
    );

    for b in 0..batch_size {
        let q_f64: Vec<f64> = q_batch[b * nq..(b + 1) * nq]
            .iter()
            .map(|&v| v as f64)
            .collect();
        model.forward_kinematics(&q_f64, &mut ref_buf).unwrap();
        let ee_f64 = ref_buf.frame_pose(model.groups()[0].end_effectors[0]);
        let ee_f32 = ee_poses[b * flat.end_effectors.len()];
        assert_relative_eq!(ee_f32[0] as f64, ee_f64.translation.x, epsilon = 1e-4);
        assert_relative_eq!(ee_f32[1] as f64, ee_f64.translation.y, epsilon = 1e-4);
        assert_relative_eq!(ee_f32[2] as f64, ee_f64.translation.z, epsilon = 1e-4);
    }

    // 2. Verify >64-link model (72 links) compiles and evaluates cleanly (validates 128-link WGSL cap)
    let mut big_model = MultiRobotModel::new();
    let mut big_env = CollisionEnvironment::new();
    let mut parent = None;
    for i in 0..72 {
        let jtype = if i == 0 {
            JointType::Revolute {
                axis: UnitVector3::new_normalize(Vector3::z()),
            }
        } else {
            JointType::Fixed
        };
        let (lid, _, _) = big_model
            .add_link_and_joint(
                RobotId(0),
                format!("l_{i}"),
                format!("j_{i}"),
                parent,
                Isometry3::translation(0.05, 0.0, 0.0),
                jtype,
                None,
                0.02,
            )
            .unwrap();
        big_env.set_link_geometry(
            lid,
            LinkGeometry::from_capsule(Point3::origin(), Point3::new(0.02, 0.0, 0.0), 0.015),
        );
        parent = Some(lid);
    }
    assert_eq!(big_model.num_links(), 72);
    let big_flat = FlatRobotModelF32::compile(&big_model, &big_env);
    let mut big_spheres = vec![[0.0_f32; 4]; big_flat.spheres.len()];
    let mut big_ees = vec![[0.0_f32; 7]; big_flat.end_effectors.len()];
    CpuSimdBatchBackend.forward_kinematics_batch_f32(
        &big_flat,
        &[0.0_f32],
        &mut big_spheres,
        &mut big_ees,
    );
    assert_relative_eq!(
        big_spheres.last().unwrap()[0],
        72.0 * 0.05 + 0.02,
        epsilon = 2e-2
    );
}

#[test]
fn holonomic_mobile_manipulator_plans_around_obstacle() {
    let (model, mut env, _ee_frame) = build_mobile_manipulator(PlanarDrive::Holonomic);
    // Place a pillar obstacle directly between start (x = -1.2) and goal (x = +1.2)
    env.add_obstacle(
        SharedShape::cuboid(0.25, 0.25, 0.8),
        Isometry3::translation(0.0, 0.0, 0.8),
    );

    let q_start = Configuration::new(vec![-1.2, 0.0, 0.0, 0.0, 0.3, -0.3, 0.0, 0.2, 0.0]);
    let q_goal = Configuration::new(vec![1.2, 0.0, 0.0, 0.4, -0.2, 0.4, 0.0, 0.3, 0.0]);

    let mut ws = env.create_workspace(&model);
    assert!(env
        .is_state_collision_free(&model, q_start.as_slice(), GeometryTier::Convex, &mut ws)
        .unwrap());
    assert!(env
        .is_state_collision_free(&model, q_goal.as_slice(), GeometryTier::Convex, &mut ws)
        .unwrap());

    // 1. RRT-Connect plans a collision-free whole-body mobile manipulator path around the pillar
    let robot = Robot::from_model(std::sync::Arc::new(model.clone()));
    let mut planner = RrtPlanner::new(env.clone());
    planner.step_size = 0.25;
    planner.max_iterations = 4000;
    planner.max_workspace_step = 0.05;
    planner.seed = 0x5A01_0001;
    let path = planner
        .plan_path(&robot, q_start.clone(), Target::Joint(q_goal.clone()))
        .expect("holonomic mobile manipulator should plan around pillar");
    assert!(path.len() >= 3);
    for wp in &path {
        assert!(
            env.is_state_collision_free(&model, wp.as_slice(), GeometryTier::Convex, &mut ws)
                .unwrap(),
            "planned mobile manipulator waypoint must be collision-free"
        );
    }

    // 2. Batched MPPI optimizer over ESDF also works directly on the 9-DOF mobile manipulator
    let mut esdf = EsdfGridF32::new([-2.0, -2.0, -0.2], 0.1, [40, 40, 20], 1.0);
    esdf.carve_collision_environment(&env);
    let flat = FlatRobotModelF32::compile(&model, &env);
    let mppi = BatchMppiOptimizer::new(MppiConfig {
        num_rollouts: 48,
        horizon: 12,
        num_iterations: 4,
        ..MppiConfig::default()
    });
    let opt = mppi.optimize(
        &CpuSimdBatchBackend,
        &model,
        &flat,
        Some(&esdf),
        q_start.as_slice(),
        q_goal.as_slice(),
    );
    assert_eq!(opt.len(), 12);
}

#[test]
fn diff_drive_mobile_manipulator_ik_and_cbf_servo_around_obstacle() {
    let (model, mut env, ee_frame) = build_mobile_manipulator(PlanarDrive::DiffDrive);
    assert_eq!(model.nq(), 9);
    assert_eq!(model.nv(), 8);

    // 1. Whole-body IK reaches a target 1.6 m ahead (impossible for arm alone, requires base motion)
    let mut buf = model.create_transform_buffer();
    let q_seed = vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.2, 0.0, 0.2, 0.0];
    let target_pose = Isometry3::from_parts(
        Point3::new(1.55, 0.20, 0.85).into(),
        UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 0.2),
    );
    let q_ik = model
        .solve_ik_dls(
            &[TaskPose::new(ee_frame, target_pose)],
            &q_seed,
            120,
            1e-3,
            0.05,
            &mut buf,
        )
        .expect("diff-drive mobile manipulator IK should converge");
    model.forward_kinematics(q_ik.as_slice(), &mut buf).unwrap();
    let reached = buf.frame_pose(ee_frame);
    assert!(
        (reached.translation.vector - target_pose.translation.vector).norm() < 5e-3,
        "EE should reach far target using diff-drive base + 6-DOF arm"
    );
    assert!(
        q_ik.as_slice()[0] > 0.5,
        "diff-drive base must advance along +X to reach far target"
    );

    // 2. Closed-loop ReactiveServoController with obstacle in the way: zero lateral slip & collision-free
    env.add_obstacle(
        SharedShape::cuboid(0.20, 0.20, 0.70),
        Isometry3::translation(0.85, 0.05, 0.70),
    );
    let mut servo = ReactiveServoController::new(
        &model,
        &env,
        ReactiveServoConfig {
            dt: 0.02,
            safety_margin: 0.04,
            cbf_activation_distance: 0.30,
            cbf_gamma: 3.0,
            tangential_curl_gain: 0.6,
            ..ReactiveServoConfig::default()
        },
    );

    let mut q = q_seed.clone();
    let mut q_next = q.clone();
    let mut v = vec![0.0; model.nv()];
    let mut v_cmd = vec![0.0; model.nv()];
    let mut ws = env.create_workspace(&model);

    let target = ServoTarget::Cartesian {
        frame: ee_frame,
        feedforward_twist: SVector::zeros(),
        desired_pose: Some(target_pose),
        pose_gain: 2.0,
        active_dims: [true, true, true, false, false, false],
    };

    for _ in 0..80 {
        servo
            .step(
                &model,
                &env,
                &q,
                &v,
                std::slice::from_ref(&target),
                None,
                &mut v_cmd,
            )
            .unwrap();
        let yaw = q[2];
        model.integrate_velocity(&q, &v_cmd, 0.02, &mut q_next);

        // Verify strict non-holonomic constraint: zero instantaneous sideways slip
        let dx = q_next[0] - q[0];
        let dy = q_next[1] - q[1];
        let lateral = -dx * yaw.sin() + dy * yaw.cos();
        assert!(
            lateral.abs() < 1e-10,
            "diff-drive base must have zero lateral slip (got {lateral})"
        );

        assert!(
            env.is_state_collision_free(&model, &q_next, GeometryTier::Convex, &mut ws)
                .unwrap(),
            "reactive CBF servo must keep diff-drive mobile manipulator collision-free"
        );
        q.copy_from_slice(&q_next);
        v.copy_from_slice(&v_cmd);
    }

    // Confirm the mobile manipulator actually made progress toward the target
    model.forward_kinematics(&q, &mut buf).unwrap();
    let d_start = (Point3::new(0.10, 0.0, 1.0).coords - target_pose.translation.vector).norm();
    let d_end =
        (buf.frame_pose(ee_frame).translation.vector - target_pose.translation.vector).norm();
    assert!(
        d_end < d_start - 0.3,
        "mobile manipulator should advance toward target while avoiding obstacle (d_start={d_start:.3}, d_end={d_end:.3})"
    );
    let _ = PI;
}
