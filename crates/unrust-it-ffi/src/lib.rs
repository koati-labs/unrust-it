//! C99 / C++17 ABI and Python `ctypes` bindings for `unrust-it`.
//!
//! Exposes opaque handle [`UnrustContext`] with panic-safe `extern "C"` functions for:
//! - Loading URDF robots (from XML string or file path)
//! - Managing dynamic obstacles (add sphere/box, update pose & velocity, remove)
//! - Evaluating forward kinematics, collision checks, and multi-target DLS IK
//! - Running the zero-allocation 1 kHz reactive QP-CBF safety filter (`unrust_servo_step_joint_ref`)

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion, Vector3};
use parry3d::shape::SharedShape;
use std::collections::HashMap;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use unrust_it::{
    CollisionWorkspace, FrameId, GeometryTier, ObstacleHandle, ReactiveServoConfig,
    ReactiveServoController, TaskPose, TransformBuffer, WorldScene,
};
use unrust_it_urdf::{load_urdf_file, load_urdf_str};

/// FFI status codes returned by `unrust_*` functions.
pub const UNRUST_OK: i32 = 0;
/// Null pointer or invalid argument.
pub const UNRUST_ERR_INVALID_ARG: i32 = -1;
/// Failed to parse URDF XML or load file.
pub const UNRUST_ERR_URDF: i32 = -2;
/// Invalid configuration dimension or out-of-bounds joint value.
pub const UNRUST_ERR_DOF: i32 = -3;
/// Inverse kinematics failed to converge or target is unreachable.
pub const UNRUST_ERR_IK: i32 = -4;
/// Scene / obstacle handle error.
pub const UNRUST_ERR_SCENE: i32 = -5;
/// Reactive servo controller error.
pub const UNRUST_ERR_CONTROL: i32 = -6;
/// Internal Rust panic caught at the FFI boundary.
pub const UNRUST_ERR_PANIC: i32 = -99;

/// Opaque C/C++/Python handle owning a [`WorldScene`], [`TransformBuffer`],
/// [`CollisionWorkspace`], and 1 kHz [`ReactiveServoController`].
pub struct UnrustContext {
    scene: WorldScene,
    tf_buf: TransformBuffer,
    coll_ws: CollisionWorkspace,
    servo: ReactiveServoController,
    ee_frame: FrameId,
    next_obs_token: u32,
    obs_handles: HashMap<u32, ObstacleHandle>,
}

impl UnrustContext {
    fn from_urdf_parts(
        model: unrust_it::MultiRobotModel,
        env: unrust_it::CollisionEnvironment,
        handle: unrust_it_urdf::UrdfRobotHandle,
    ) -> Self {
        let tf_buf = model.create_transform_buffer();
        let coll_ws = env.create_workspace(&model);
        let servo = ReactiveServoController::new(
            &model,
            &env,
            ReactiveServoConfig {
                dt: 0.001,
                safety_margin: 0.02,
                cbf_activation_distance: 0.20,
                cbf_gamma: 4.0,
                ..ReactiveServoConfig::default()
            },
        );
        let ee_frame = handle
            .planning_group
            .end_effectors
            .first()
            .copied()
            .unwrap_or_else(|| FrameId((model.frame_graph().num_frames() - 1) as u16));
        let scene = WorldScene::new(model, env);
        Self {
            scene,
            tf_buf,
            coll_ws,
            servo,
            ee_frame,
            next_obs_token: 1,
            obs_handles: HashMap::new(),
        }
    }
}

fn c_str_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    // SAFETY: caller passes a valid NUL-terminated C string.
    unsafe { CStr::from_ptr(ptr) }.to_str().ok()
}

/// Returns the ABI version (`major * 10000 + minor * 100 + patch`, e.g. `100` for `0.1.0`).
#[no_mangle]
pub extern "C" fn unrust_abi_version() -> u32 {
    100
}

/// Creates an [`UnrustContext`] from a NUL-terminated URDF XML string.
///
/// Returns `NULL` on parse error. Free with [`unrust_context_destroy`].
#[no_mangle]
pub extern "C" fn unrust_context_create_from_urdf_str(
    urdf_xml: *const c_char,
) -> *mut UnrustContext {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let xml = c_str_to_str(urdf_xml)?;
        let (model, env, handle) = load_urdf_str(xml).ok()?;
        Some(Box::into_raw(Box::new(UnrustContext::from_urdf_parts(
            model, env, handle,
        ))))
    }));
    match res {
        Ok(Some(ptr)) => ptr,
        _ => std::ptr::null_mut(),
    }
}

/// Creates an [`UnrustContext`] from a NUL-terminated URDF file path.
///
/// Returns `NULL` on I/O or parse error. Free with [`unrust_context_destroy`].
#[no_mangle]
pub extern "C" fn unrust_context_create_from_urdf_file(
    urdf_path: *const c_char,
) -> *mut UnrustContext {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let path = c_str_to_str(urdf_path)?;
        let (model, env, handle) = load_urdf_file(path).ok()?;
        Some(Box::into_raw(Box::new(UnrustContext::from_urdf_parts(
            model, env, handle,
        ))))
    }));
    match res {
        Ok(Some(ptr)) => ptr,
        _ => std::ptr::null_mut(),
    }
}

/// Frees an [`UnrustContext`] created by `unrust_context_create_*`. Safe to call with `NULL`.
///
/// # Safety
/// `ctx` must be either `NULL` or a live pointer returned by `unrust_context_create_*` that has
/// not yet been destroyed.
#[no_mangle]
pub unsafe extern "C" fn unrust_context_destroy(ctx: *mut UnrustContext) {
    if !ctx.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: caller transfers ownership back to Rust.
            drop(unsafe { Box::from_raw(ctx) });
        }));
    }
}

/// Returns the configuration dimension `nq` of the loaded robot model (`0` if `ctx` is `NULL`).
///
/// # Safety
/// `ctx` must be `NULL` or a valid pointer to [`UnrustContext`].
#[no_mangle]
pub unsafe extern "C" fn unrust_context_nq(ctx: *const UnrustContext) -> usize {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees valid pointer.
    unsafe { &*ctx }.scene.model().nq()
}

/// Returns the velocity/tangent dimension `nv` of the loaded robot model (`0` if `ctx` is `NULL`).
///
/// # Safety
/// `ctx` must be `NULL` or a valid pointer to [`UnrustContext`].
#[no_mangle]
pub unsafe extern "C" fn unrust_context_nv(ctx: *const UnrustContext) -> usize {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees valid pointer.
    unsafe { &*ctx }.scene.model().nv()
}

/// Evaluates forward kinematics for `q` (length `nq`) and writes the primary end-effector world pose
/// `[tx, ty, tz, qx, qy, qz, qw]` into `out_pose_7`.
///
/// # Safety
/// `ctx`, `q` (`nq` elements), and `out_pose_7` (`7` elements) must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn unrust_forward_kinematics_ee(
    ctx: *mut UnrustContext,
    q: *const f64,
    nq: usize,
    out_pose_7: *mut f64,
) -> i32 {
    if ctx.is_null() || q.is_null() || out_pose_7.is_null() {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        if nq != c.scene.model().nq() {
            return UNRUST_ERR_DOF;
        }
        let q_slice = unsafe { std::slice::from_raw_parts(q, nq) };
        if c.scene.model().forward_kinematics(q_slice, &mut c.tf_buf).is_err() {
            return UNRUST_ERR_DOF;
        }
        let iso = c.tf_buf.frame_pose(c.ee_frame);
        let out = unsafe { std::slice::from_raw_parts_mut(out_pose_7, 7) };
        out[0] = iso.translation.x;
        out[1] = iso.translation.y;
        out[2] = iso.translation.z;
        out[3] = iso.rotation.coords.x;
        out[4] = iso.rotation.coords.y;
        out[5] = iso.rotation.coords.z;
        out[6] = iso.rotation.coords.w;
        UNRUST_OK
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

/// Solves 6-DOF Damped Least-Squares IK for the primary end-effector pose
/// `target_pose_7 = [tx, ty, tz, qx, qy, qz, qw]` starting from `q_seed` (`nq` elements),
/// writing the solution into `out_q` (`nq` elements).
///
/// # Safety
/// All pointers must be valid for their documented lengths.
#[no_mangle]
pub unsafe extern "C" fn unrust_solve_ik_ee(
    ctx: *mut UnrustContext,
    target_pose_7: *const f64,
    q_seed: *const f64,
    nq: usize,
    max_iterations: u32,
    tolerance: f64,
    out_q: *mut f64,
) -> i32 {
    if ctx.is_null() || target_pose_7.is_null() || q_seed.is_null() || out_q.is_null() {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        if nq != c.scene.model().nq() {
            return UNRUST_ERR_DOF;
        }
        let p = unsafe { std::slice::from_raw_parts(target_pose_7, 7) };
        let seed = unsafe { std::slice::from_raw_parts(q_seed, nq) };
        if !p.iter().all(|v| v.is_finite())
            || !seed.iter().all(|v| v.is_finite())
            || !tolerance.is_finite()
        {
            return UNRUST_ERR_INVALID_ARG;
        }
        let q_raw = Quaternion::new(p[6], p[3], p[4], p[5]);
        if q_raw.norm_squared() < 1e-12 {
            return UNRUST_ERR_INVALID_ARG;
        }
        let rot = UnitQuaternion::new_normalize(q_raw);
        let iso = Isometry3::from_parts(Translation3::new(p[0], p[1], p[2]), rot);
        match c.scene.model().solve_ik_dls(
            &[TaskPose::new(c.ee_frame, iso)],
            seed,
            max_iterations.max(1) as usize,
            tolerance.max(1e-6),
            0.05,
            &mut c.tf_buf,
        ) {
            Ok(sol) => {
                let out = unsafe { std::slice::from_raw_parts_mut(out_q, nq) };
                out.copy_from_slice(sol.as_slice());
                UNRUST_OK
            }
            Err(_) => UNRUST_ERR_IK,
        }
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

/// Checks whether configuration `q` (`nq` elements) is collision-free at Tier-2 (`GeometryTier::Convex`).
///
/// Writes `1` (collision-free) or `0` (in collision) into `out_is_free`.
///
/// # Safety
/// All pointers must be valid.
#[no_mangle]
pub unsafe extern "C" fn unrust_is_collision_free(
    ctx: *mut UnrustContext,
    q: *const f64,
    nq: usize,
    out_is_free: *mut i32,
) -> i32 {
    if ctx.is_null() || q.is_null() || out_is_free.is_null() {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        if nq != c.scene.model().nq() {
            return UNRUST_ERR_DOF;
        }
        let q_slice = unsafe { std::slice::from_raw_parts(q, nq) };
        match c.scene.env().is_state_collision_free(
            c.scene.model(),
            q_slice,
            GeometryTier::Convex,
            &mut c.coll_ws,
        ) {
            Ok(free) => {
                unsafe { *out_is_free = if free { 1 } else { 0 } };
                UNRUST_OK
            }
            Err(_) => UNRUST_ERR_DOF,
        }
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

/// Adds a spherical obstacle of `radius` at `(x, y, z)` and writes its numeric token (`>= 1`)
/// into `out_token`.
///
/// # Safety
/// `ctx` and `out_token` must be valid non-null pointers.
#[no_mangle]
pub unsafe extern "C" fn unrust_add_sphere_obstacle(
    ctx: *mut UnrustContext,
    x: f64,
    y: f64,
    z: f64,
    radius: f64,
    out_token: *mut u32,
) -> i32 {
    if ctx.is_null()
        || out_token.is_null()
        || !x.is_finite()
        || !y.is_finite()
        || !z.is_finite()
        || !(radius.is_finite() && radius > 0.0)
    {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        let token = c.next_obs_token;
        c.next_obs_token = c.next_obs_token.wrapping_add(1).max(1);
        let name = format!("ffi_sphere_{token}");
        match c.scene.add_obstacle(
            name,
            SharedShape::ball(radius),
            Isometry3::translation(x, y, z),
        ) {
            Ok(handle) => {
                c.obs_handles.insert(token, handle);
                unsafe { *out_token = token };
                UNRUST_OK
            }
            Err(_) => UNRUST_ERR_SCENE,
        }
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

/// Updates an obstacle's position `(x, y, z)` and world-frame linear velocity `(vx, vy, vz)`
/// for velocity-compensated CBF avoidance.
///
/// # Safety
/// `ctx` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn unrust_update_obstacle_kinematics(
    ctx: *mut UnrustContext,
    token: u32,
    x: f64,
    y: f64,
    z: f64,
    vx: f64,
    vy: f64,
    vz: f64,
) -> i32 {
    if ctx.is_null() || ![x, y, z, vx, vy, vz].iter().all(|v| v.is_finite()) {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        let Some(&handle) = c.obs_handles.get(&token) else {
            return UNRUST_ERR_SCENE;
        };
        if c.scene
            .update_obstacle_pose(handle, Isometry3::translation(x, y, z))
            .is_err()
        {
            return UNRUST_ERR_SCENE;
        }
        if c.scene
            .set_obstacle_velocity(handle, Vector3::new(vx, vy, vz))
            .is_err()
        {
            return UNRUST_ERR_SCENE;
        }
        UNRUST_OK
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

/// Removes an obstacle previously added with [`unrust_add_sphere_obstacle`].
///
/// # Safety
/// `ctx` must be a valid non-null pointer.
#[no_mangle]
pub unsafe extern "C" fn unrust_remove_obstacle(ctx: *mut UnrustContext, token: u32) -> i32 {
    if ctx.is_null() {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        let Some(handle) = c.obs_handles.remove(&token) else {
            return UNRUST_ERR_SCENE;
        };
        match c.scene.remove_obstacle(handle) {
            Ok(()) => UNRUST_OK,
            Err(_) => UNRUST_ERR_SCENE,
        }
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

/// Executes one 1 kHz reactive QP-CBF safety filter tick tracking `(q_ref, dq_ref)` with
/// proportional gain `kp`, writing the collision-safe velocity command into `out_dq_cmd` (`nv` elements).
///
/// # Safety
/// All pointers must be valid for their documented lengths (`nq` for positions, `nv` for velocities).
#[no_mangle]
pub unsafe extern "C" fn unrust_servo_step_joint_ref(
    ctx: *mut UnrustContext,
    q_current: *const f64,
    dq_current: *const f64,
    q_ref: *const f64,
    dq_ref: *const f64,
    nq: usize,
    nv: usize,
    kp: f64,
    out_dq_cmd: *mut f64,
) -> i32 {
    if ctx.is_null()
        || q_current.is_null()
        || dq_current.is_null()
        || q_ref.is_null()
        || dq_ref.is_null()
        || out_dq_cmd.is_null()
        || !kp.is_finite()
    {
        return UNRUST_ERR_INVALID_ARG;
    }
    catch_unwind(AssertUnwindSafe(|| {
        let c = unsafe { &mut *ctx };
        if nq != c.scene.model().nq() || nv != c.scene.model().nv() {
            return UNRUST_ERR_DOF;
        }
        let q_c = unsafe { std::slice::from_raw_parts(q_current, nq) };
        let dq_c = unsafe { std::slice::from_raw_parts(dq_current, nv) };
        let q_r = unsafe { std::slice::from_raw_parts(q_ref, nq) };
        let dq_r = unsafe { std::slice::from_raw_parts(dq_ref, nv) };
        if !q_c.iter().all(|v| v.is_finite())
            || !dq_c.iter().all(|v| v.is_finite())
            || !q_r.iter().all(|v| v.is_finite())
            || !dq_r.iter().all(|v| v.is_finite())
        {
            return UNRUST_ERR_INVALID_ARG;
        }
        let out = unsafe { std::slice::from_raw_parts_mut(out_dq_cmd, nv) };
        match c.servo.step_joint_reference(
            c.scene.model(),
            c.scene.env(),
            q_c,
            dq_c,
            q_r,
            dq_r,
            kp,
            None,
            out,
        ) {
            Ok(()) => UNRUST_OK,
            Err(_) => UNRUST_ERR_CONTROL,
        }
    }))
    .unwrap_or(UNRUST_ERR_PANIC)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;
    use unrust_it_urdf::presets::ARM_4DOF_URDF;

    #[test]
    fn c_abi_end_to_end_fk_ik_obstacle_and_cbf_servo() {
        assert_eq!(unrust_abi_version(), 100);
        let c_xml = CString::new(ARM_4DOF_URDF).unwrap();
        let ctx = unrust_context_create_from_urdf_str(c_xml.as_ptr());
        assert!(!ctx.is_null());

        unsafe {
            let nq = unrust_context_nq(ctx);
            let nv = unrust_context_nv(ctx);
            assert_eq!(nq, 4);
            assert_eq!(nv, 4);

            let q_zero = [0.0_f64; 4];
            let mut ee_pose = [0.0_f64; 7];
            assert_eq!(
                unrust_forward_kinematics_ee(ctx, q_zero.as_ptr(), nq, ee_pose.as_mut_ptr()),
                UNRUST_OK
            );
            assert!(ee_pose[2] > 0.3);

            // Add obstacle, check collision-free, update velocity, step 1 kHz CBF servo
            let mut token = 0u32;
            assert_eq!(
                unrust_add_sphere_obstacle(ctx, 0.35, 0.0, ee_pose[2], 0.08, &mut token),
                UNRUST_OK
            );
            assert!(token >= 1);
            assert_eq!(
                unrust_update_obstacle_kinematics(ctx, token, 0.30, 0.0, ee_pose[2], -0.5, 0.0, 0.0),
                UNRUST_OK
            );

            let mut is_free = -1;
            assert_eq!(
                unrust_is_collision_free(ctx, q_zero.as_ptr(), nq, &mut is_free),
                UNRUST_OK
            );
            assert_eq!(is_free, 1);

            let q_ref = [0.1, 0.2, -0.1, 0.0];
            let dq_zero = [0.0; 4];
            let mut dq_cmd = [0.0; 4];
            assert_eq!(
                unrust_servo_step_joint_ref(
                    ctx,
                    q_zero.as_ptr(),
                    dq_zero.as_ptr(),
                    q_ref.as_ptr(),
                    dq_zero.as_ptr(),
                    nq,
                    nv,
                    3.0,
                    dq_cmd.as_mut_ptr()
                ),
                UNRUST_OK
            );
            assert!(dq_cmd.iter().all(|v| v.is_finite()));

            assert_eq!(unrust_remove_obstacle(ctx, token), UNRUST_OK);
            unrust_context_destroy(ctx);
        }
    }

    #[test]
    fn c_abi_rejects_nan_zero_quat_and_non_positive_radius() {
        let c_xml = CString::new(ARM_4DOF_URDF).unwrap();
        let ctx = unrust_context_create_from_urdf_str(c_xml.as_ptr());
        assert!(!ctx.is_null());

        unsafe {
            let nq = unrust_context_nq(ctx);
            let nv = unrust_context_nv(ctx);
            let mut token = 0u32;

            for bad_r in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.1] {
                assert_eq!(
                    unrust_add_sphere_obstacle(ctx, 0.4, 0.0, 0.3, bad_r, &mut token),
                    UNRUST_ERR_INVALID_ARG
                );
            }
            assert_eq!(
                unrust_add_sphere_obstacle(ctx, f64::NAN, 0.0, 0.3, 0.1, &mut token),
                UNRUST_ERR_INVALID_ARG
            );

            assert_eq!(
                unrust_add_sphere_obstacle(ctx, 0.4, 0.0, 0.3, 0.1, &mut token),
                UNRUST_OK
            );
            assert_eq!(
                unrust_update_obstacle_kinematics(ctx, token, 0.4, 0.0, 0.3, f64::NAN, 0.0, 0.0),
                UNRUST_ERR_INVALID_ARG
            );

            let q_seed = [0.0_f64; 4];
            let mut out_q = [0.0_f64; 4];
            let zero_quat_pose = [0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0];
            assert_eq!(
                unrust_solve_ik_ee(
                    ctx,
                    zero_quat_pose.as_ptr(),
                    q_seed.as_ptr(),
                    nq,
                    40,
                    1e-4,
                    out_q.as_mut_ptr()
                ),
                UNRUST_ERR_INVALID_ARG
            );
            let nan_pose = [f64::NAN, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0];
            assert_eq!(
                unrust_solve_ik_ee(
                    ctx,
                    nan_pose.as_ptr(),
                    q_seed.as_ptr(),
                    nq,
                    40,
                    1e-4,
                    out_q.as_mut_ptr()
                ),
                UNRUST_ERR_INVALID_ARG
            );

            let dq_zero = [0.0_f64; 4];
            let mut dq_cmd = [0.0_f64; 4];
            assert_eq!(
                unrust_servo_step_joint_ref(
                    ctx,
                    q_seed.as_ptr(),
                    dq_zero.as_ptr(),
                    q_seed.as_ptr(),
                    dq_zero.as_ptr(),
                    nq,
                    nv,
                    f64::NAN,
                    dq_cmd.as_mut_ptr()
                ),
                UNRUST_ERR_INVALID_ARG
            );
            let nan_dq = [f64::NAN, 0.0, 0.0, 0.0];
            assert_eq!(
                unrust_servo_step_joint_ref(
                    ctx,
                    q_seed.as_ptr(),
                    dq_zero.as_ptr(),
                    q_seed.as_ptr(),
                    nan_dq.as_ptr(),
                    nq,
                    nv,
                    3.0,
                    dq_cmd.as_mut_ptr()
                ),
                UNRUST_ERR_INVALID_ARG
            );

            unrust_context_destroy(ctx);
        }
    }
}
