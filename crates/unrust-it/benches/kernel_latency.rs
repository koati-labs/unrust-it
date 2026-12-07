//! Latency regression benchmark suite for `unrust-it` hot paths.
//!
//! Run with:
//! `cargo bench -p unrust-it --bench kernel_latency`

use nalgebra::{DMatrix, Isometry3, Point3, UnitVector3, Vector3};
use parry3d::shape::SharedShape;
use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;
use unrust_it::{
    AllowedCollisionMatrix, BatchRolloutBackend, CollisionEnvironment, CpuSimdBatchBackend,
    EsdfGridF32, FlatRobotModelF32, JointLimit, LinkGeometry, MultiRobotModel, ReactiveServoConfig,
    ReactiveServoController, RobotId,
};

fn build_dual_6dof_cell() -> (MultiRobotModel, CollisionEnvironment, unrust_it::FrameId) {
    let mut model = MultiRobotModel::new();
    let lim = JointLimit::new(-PI, PI);
    let segs = [
        (
            UnitVector3::new_normalize(Vector3::z()),
            Vector3::new(0.0, 0.0, 0.12),
            lim,
            0.05,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.14),
            lim,
            0.045,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.36),
            lim,
            0.04,
        ),
        (
            UnitVector3::new_normalize(Vector3::z()),
            Vector3::new(0.0, 0.0, 0.30),
            lim,
            0.035,
        ),
        (
            UnitVector3::new_normalize(Vector3::y()),
            Vector3::new(0.0, 0.0, 0.10),
            lim,
            0.03,
        ),
        (
            UnitVector3::new_normalize(Vector3::z()),
            Vector3::new(0.0, 0.0, 0.10),
            lim,
            0.025,
        ),
    ];

    let left = model
        .add_serial_arm(
            RobotId(0),
            "left",
            Isometry3::translation(-0.45, 0.0, 0.0),
            &segs,
            Isometry3::translation(0.0, 0.0, 0.08),
        )
        .unwrap();
    let _right = model
        .add_serial_arm(
            RobotId(1),
            "right",
            Isometry3::translation(0.45, 0.0, 0.0),
            &segs,
            Isometry3::translation(0.0, 0.0, 0.08),
        )
        .unwrap();

    let mut env = CollisionEnvironment::new();
    env.set_acm(AllowedCollisionMatrix::from_model(&model));
    for link in model.links() {
        env.set_link_geometry(
            link.id,
            LinkGeometry::from_capsule(
                Point3::origin(),
                Point3::new(0.0, 0.0, 0.18),
                link.bounding_radius,
            ),
        );
    }
    env.add_obstacle(
        SharedShape::ball(0.10),
        Isometry3::translation(0.0, 0.15, 0.55),
    );
    env.add_obstacle(
        SharedShape::cuboid(0.25, 0.25, 0.04),
        Isometry3::translation(0.0, 0.0, 0.30),
    );
    (model, env, left.end_effectors[0])
}

fn bench_us<F: FnMut()>(name: &str, warmup: usize, iters: usize, mut f: F) {
    for _ in 0..warmup {
        f();
    }
    let mut samples_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        samples_ns.push(t0.elapsed().as_nanos() as u64);
    }
    samples_ns.sort_unstable();
    let mean_us = (samples_ns.iter().sum::<u64>() as f64) / (iters as f64 * 1_000.0);
    let p50_us = samples_ns[iters / 2] as f64 / 1_000.0;
    let p95_us = samples_ns[(iters * 95) / 100] as f64 / 1_000.0;
    let p99_us = samples_ns[(iters * 99) / 100] as f64 / 1_000.0;
    println!(
        "{name:<42} | mean={mean_us:8.2} us | p50={p50_us:8.2} us | p95={p95_us:8.2} us | p99={p99_us:8.2} us"
    );
}

fn main() {
    let (model, env, left_ee) = build_dual_6dof_cell();
    let nq = model.nq();
    let nv = model.nv();
    let q = vec![0.25; nq];
    let q_ref = vec![0.35; nq];
    let dq = vec![0.0; nv];
    let mut dq_cmd = vec![0.0; nv];
    let mut tf_buf = model.create_transform_buffer();
    let mut jac = DMatrix::<f64>::zeros(6, nv);

    println!("unrust-it Kernel Latency Baseline (dual 6-DOF = 12 DOF, 2 obstacles)");
    println!("{}", "-".repeat(102));

    bench_us("forward_kinematics (12-DOF f64)", 500, 10_000, || {
        model
            .forward_kinematics(black_box(&q), &mut tf_buf)
            .unwrap();
        black_box(tf_buf.frame_pose(left_ee));
    });

    model.forward_kinematics(&q, &mut tf_buf).unwrap();
    bench_us("geometric_jacobian (6x12 f64)", 500, 10_000, || {
        model
            .geometric_jacobian(&tf_buf, left_ee, jac.as_view_mut())
            .unwrap();
        black_box(jac[(0, 0)]);
    });

    let mut servo = ReactiveServoController::new(&model, &env, ReactiveServoConfig::default());
    bench_us("reactive_cbf_servo_step (1 kHz f64)", 200, 2_000, || {
        servo
            .step_joint_reference(&model, &env, &q, &dq, &q_ref, &dq, 4.0, None, &mut dq_cmd)
            .unwrap();
        black_box(dq_cmd[0]);
    });

    let flat = FlatRobotModelF32::compile(&model, &env);
    let mut esdf = EsdfGridF32::new([-1.0, -1.0, -0.2], 0.08, [26, 26, 18], 1.0);
    esdf.carve_collision_environment(&env);
    let batch_n = 64 * 8; // 512 states
    let q_batch = vec![0.25_f32; batch_n * nq];
    let mut world_spheres = vec![[0.0_f32; 4]; batch_n * flat.spheres.len()];
    let mut ee_poses = vec![[0.0_f32; 7]; batch_n * flat.end_effectors.len()];
    let mut costs = vec![0.0_f32; batch_n];

    bench_us("cpu_simd_batch_rollout (512 states f32)", 10, 100, || {
        CpuSimdBatchBackend.collision_cost_batch_f32(
            &flat,
            Some(&esdf),
            black_box(&q_batch),
            0.15,
            &mut costs,
        );
        black_box(costs[0]);
    });
    let _ = (&mut world_spheres, &mut ee_poses);
}
