"""End-to-end Python FFI example: loads a URDF arm, adds a moving obstacle, and runs CBF servo."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from unrust_it import UnrustContext  # noqa: E402

SAMPLE_URDF = """
<robot name="py_demo_arm">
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
"""


def main() -> None:
    with UnrustContext.from_urdf_str(SAMPLE_URDF) as ctx:
        q = [0.0, 0.2]
        dq = [0.0, 0.0]
        pose = ctx.forward_kinematics_ee(q)
        tok = ctx.add_sphere_obstacle(0.35, 0.0, pose[2], 0.06)
        ctx.update_obstacle_kinematics(tok, 0.32, 0.0, pose[2], -0.4, 0.0, 0.0)
        free = ctx.is_collision_free(q)
        dq_cmd = ctx.servo_step_joint_ref(q, dq, [0.3, 0.5], [0.0, 0.0], kp=3.0)
        ctx.remove_obstacle(tok)
        print(
            f"Python FFI OK: nq={ctx.nq} nv={ctx.nv} free={free} "
            f"ee_z={pose[2]:.3f} dq_cmd={[round(v, 4) for v in dq_cmd]}"
        )


if __name__ == "__main__":
    main()
