#ifndef UNRUST_IT_H
#define UNRUST_IT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/** FFI status codes */
#define UNRUST_OK               0
#define UNRUST_ERR_INVALID_ARG -1
#define UNRUST_ERR_URDF        -2
#define UNRUST_ERR_DOF         -3
#define UNRUST_ERR_IK          -4
#define UNRUST_ERR_SCENE       -5
#define UNRUST_ERR_CONTROL     -6
#define UNRUST_ERR_PANIC      -99

/** Opaque handle owning WorldScene, kinematics buffers, and 1 kHz CBF servo. */
typedef struct UnrustContext UnrustContext;

/** Returns ABI version (major * 10000 + minor * 100 + patch). */
uint32_t unrust_abi_version(void);

/** Creates a context from a NUL-terminated URDF XML string. Returns NULL on error. */
UnrustContext* unrust_context_create_from_urdf_str(const char* urdf_xml);

/** Creates a context from a NUL-terminated URDF file path. Returns NULL on error. */
UnrustContext* unrust_context_create_from_urdf_file(const char* urdf_path);

/** Destroys a context (safe with NULL). */
void unrust_context_destroy(UnrustContext* ctx);

/** Returns configuration dimension nq (0 if ctx is NULL). */
size_t unrust_context_nq(const UnrustContext* ctx);

/** Returns velocity/tangent dimension nv (0 if ctx is NULL). */
size_t unrust_context_nv(const UnrustContext* ctx);

/** Evaluates FK and writes [tx, ty, tz, qx, qy, qz, qw] into out_pose_7. */
int32_t unrust_forward_kinematics_ee(
    UnrustContext* ctx,
    const double* q,
    size_t nq,
    double* out_pose_7);

/** Solves 6-DOF DLS IK for target_pose_7 = [tx, ty, tz, qx, qy, qz, qw]. */
int32_t unrust_solve_ik_ee(
    UnrustContext* ctx,
    const double* target_pose_7,
    const double* q_seed,
    size_t nq,
    uint32_t max_iterations,
    double tolerance,
    double* out_q);

/** Checks Tier-2 convex collision clearance (out_is_free = 1 if free, 0 if colliding). */
int32_t unrust_is_collision_free(
    UnrustContext* ctx,
    const double* q,
    size_t nq,
    int32_t* out_is_free);

/** Adds a sphere obstacle and writes its token (>= 1) into out_token. */
int32_t unrust_add_sphere_obstacle(
    UnrustContext* ctx,
    double x,
    double y,
    double z,
    double radius,
    uint32_t* out_token);

/** Updates an obstacle's position and world-frame linear velocity (m/s). */
int32_t unrust_update_obstacle_kinematics(
    UnrustContext* ctx,
    uint32_t token,
    double x,
    double y,
    double z,
    double vx,
    double vy,
    double vz);

/** Removes an obstacle by token. */
int32_t unrust_remove_obstacle(UnrustContext* ctx, uint32_t token);

/** Executes one 1 kHz reactive QP-CBF safety filter tick into out_dq_cmd[nv]. */
int32_t unrust_servo_step_joint_ref(
    UnrustContext* ctx,
    const double* q_current,
    const double* dq_current,
    const double* q_ref,
    const double* dq_ref,
    size_t nq,
    size_t nv,
    double kp,
    double* out_dq_cmd);

#ifdef __cplusplus
}
#endif

#endif /* UNRUST_IT_H */
