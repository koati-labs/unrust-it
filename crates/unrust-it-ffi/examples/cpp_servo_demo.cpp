// End-to-end C++17 FFI example for unrust-it.
// Build & run from repo root:
//   cargo build -p unrust-it-ffi
//   c++ -std=c++17 -Icrates/unrust-it-ffi/include \
//       crates/unrust-it-ffi/examples/cpp_servo_demo.cpp \
//       -Ltarget/debug -lunrust_it_ffi -Wl,-rpath,target/debug -o target/cpp_servo_demo
//   ./target/cpp_servo_demo

#include "unrust_it.h"
#include <array>
#include <cstdio>
#include <cstdlib>

static const char* kSampleUrdf = R"XML(
<robot name="cpp_demo_arm">
  <link name="base_link">
    <collision><geometry><cylinder radius="0.06" length="0.10"/></geometry></collision>
  </link>
  <link name="link_1">
    <collision><origin xyz="0 0 0.15"/><geometry><capsule radius="0.04" length="0.30"/></geometry></collision>
  </link>
  <link name="link_2">
    <collision><origin xyz="0 0 0.12"/><geometry><capsule radius="0.035" length="0.24"/></geometry></collision>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/><child link="link_1"/>
    <origin xyz="0 0 0.10"/><axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="50" velocity="2.5"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="link_1"/><child link="link_2"/>
    <origin xyz="0 0 0.30"/><axis xyz="0 1 0"/>
    <limit lower="-2.0" upper="2.0" effort="50" velocity="2.5"/>
  </joint>
</robot>
)XML";

int main() {
    UnrustContext* ctx = unrust_context_create_from_urdf_str(kSampleUrdf);
    if (!ctx) {
        std::fprintf(stderr, "Failed to create UnrustContext\n");
        return EXIT_FAILURE;
    }

    const size_t nq = unrust_context_nq(ctx);
    const size_t nv = unrust_context_nv(ctx);
    std::array<double, 2> q = {0.0, 0.2};
    std::array<double, 2> dq = {0.0, 0.0};
    std::array<double, 2> q_ref = {0.3, 0.5};
    std::array<double, 2> dq_cmd = {0.0, 0.0};
    std::array<double, 7> ee_pose = {};

    if (unrust_forward_kinematics_ee(ctx, q.data(), nq, ee_pose.data()) != UNRUST_OK) {
        std::fprintf(stderr, "FK failed\n");
        unrust_context_destroy(ctx);
        return EXIT_FAILURE;
    }

    uint32_t obs_tok = 0;
    unrust_add_sphere_obstacle(ctx, 0.35, 0.0, ee_pose[2], 0.06, &obs_tok);
    unrust_update_obstacle_kinematics(ctx, obs_tok, 0.32, 0.0, ee_pose[2], -0.4, 0.0, 0.0);

    int32_t is_free = 0;
    unrust_is_collision_free(ctx, q.data(), nq, &is_free);
    unrust_servo_step_joint_ref(
        ctx, q.data(), dq.data(), q_ref.data(), dq.data(), nq, nv, 3.0, dq_cmd.data());
    unrust_remove_obstacle(ctx, obs_tok);
    unrust_context_destroy(ctx);

    std::printf(
        "C++ FFI OK (abi=%u): nq=%zu nv=%zu free=%d ee_z=%.3f dq_cmd=[%.4f, %.4f]\n",
        unrust_abi_version(),
        nq,
        nv,
        is_free,
        ee_pose[2],
        dq_cmd[0],
        dq_cmd[1]);
    return EXIT_SUCCESS;
}
