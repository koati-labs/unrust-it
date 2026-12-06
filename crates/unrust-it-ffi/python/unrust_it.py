"""Python bindings for unrust-it via the C99 ABI (`libunrust_it_ffi`).

Provides a zero-dependency Pythonic wrapper (`UnrustContext`) suitable for rapid
prototyping, RL/imitation pipelines, and hardware-in-the-loop supervision.
"""

from __future__ import annotations

import ctypes
import os
import platform
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def _default_library_name() -> str:
    sys_name = platform.system()
    if sys_name == "Darwin":
        return "libunrust_it_ffi.dylib"
    if sys_name == "Windows":
        return "unrust_it_ffi.dll"
    return "libunrust_it_ffi.so"


def load_library(lib_path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
    """Loads `libunrust_it_ffi` from `lib_path`, `UNRUST_IT_FFI_LIB`, or `target/{release,debug}`."""
    candidates: List[Path] = []
    if lib_path is not None:
        candidates.append(Path(lib_path))
    env_path = os.environ.get("UNRUST_IT_FFI_LIB")
    if env_path:
        candidates.append(Path(env_path))

    repo_root = Path(__file__).resolve().parents[3]
    lib_name = _default_library_name()
    candidates.append(repo_root / "target" / "release" / lib_name)
    candidates.append(repo_root / "target" / "debug" / lib_name)

    for cand in candidates:
        if cand.exists():
            lib = ctypes.CDLL(str(cand))
            _bind_signatures(lib)
            return lib
    raise FileNotFoundError(
        f"Could not find {lib_name}. Build with `cargo build -p unrust-it-ffi` first."
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_size_t = ctypes.c_size_t
    c_int32 = ctypes.c_int32
    c_uint32 = ctypes.c_uint32
    c_double = ctypes.c_double
    c_double_p = ctypes.POINTER(c_double)

    lib.unrust_abi_version.argtypes = []
    lib.unrust_abi_version.restype = c_uint32

    lib.unrust_context_create_from_urdf_str.argtypes = [c_char_p]
    lib.unrust_context_create_from_urdf_str.restype = c_void_p

    lib.unrust_context_create_from_urdf_file.argtypes = [c_char_p]
    lib.unrust_context_create_from_urdf_file.restype = c_void_p

    lib.unrust_context_destroy.argtypes = [c_void_p]
    lib.unrust_context_destroy.restype = None

    lib.unrust_context_nq.argtypes = [c_void_p]
    lib.unrust_context_nq.restype = c_size_t

    lib.unrust_context_nv.argtypes = [c_void_p]
    lib.unrust_context_nv.restype = c_size_t

    lib.unrust_forward_kinematics_ee.argtypes = [c_void_p, c_double_p, c_size_t, c_double_p]
    lib.unrust_forward_kinematics_ee.restype = c_int32

    lib.unrust_solve_ik_ee.argtypes = [
        c_void_p,
        c_double_p,
        c_double_p,
        c_size_t,
        c_uint32,
        c_double,
        c_double_p,
    ]
    lib.unrust_solve_ik_ee.restype = c_int32

    lib.unrust_is_collision_free.argtypes = [
        c_void_p,
        c_double_p,
        c_size_t,
        ctypes.POINTER(c_int32),
    ]
    lib.unrust_is_collision_free.restype = c_int32

    lib.unrust_add_sphere_obstacle.argtypes = [
        c_void_p,
        c_double,
        c_double,
        c_double,
        c_double,
        ctypes.POINTER(c_uint32),
    ]
    lib.unrust_add_sphere_obstacle.restype = c_int32

    lib.unrust_update_obstacle_kinematics.argtypes = [
        c_void_p,
        c_uint32,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
        c_double,
    ]
    lib.unrust_update_obstacle_kinematics.restype = c_int32

    lib.unrust_remove_obstacle.argtypes = [c_void_p, c_uint32]
    lib.unrust_remove_obstacle.restype = c_int32

    lib.unrust_servo_step_joint_ref.argtypes = [
        c_void_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_double_p,
        c_size_t,
        c_size_t,
        c_double,
        c_double_p,
    ]
    lib.unrust_servo_step_joint_ref.restype = c_int32


class UnrustContext:
    """Context manager wrapping an `unrust-it` robot scene, kinematics engine, and 1 kHz CBF servo."""

    def __init__(self, ptr: int, lib: ctypes.CDLL) -> None:
        if not ptr:
            raise RuntimeError("Failed to create UnrustContext from URDF")
        self._ptr = ptr
        self._lib = lib
        self.nq: int = int(lib.unrust_context_nq(ptr))
        self.nv: int = int(lib.unrust_context_nv(ptr))

    @classmethod
    def from_urdf_str(
        cls, urdf_xml: str, lib_path: Optional[str | os.PathLike[str]] = None
    ) -> "UnrustContext":
        lib = load_library(lib_path)
        ptr = lib.unrust_context_create_from_urdf_str(urdf_xml.encode("utf-8"))
        return cls(ptr, lib)

    @classmethod
    def from_urdf_file(
        cls, urdf_path: str | os.PathLike[str], lib_path: Optional[str | os.PathLike[str]] = None
    ) -> "UnrustContext":
        lib = load_library(lib_path)
        ptr = lib.unrust_context_create_from_urdf_file(str(urdf_path).encode("utf-8"))
        return cls(ptr, lib)

    def close(self) -> None:
        if self._ptr:
            self._lib.unrust_context_destroy(self._ptr)
            self._ptr = 0

    def __enter__(self) -> "UnrustContext":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def forward_kinematics_ee(self, q: Sequence[float]) -> Tuple[float, ...]:
        if len(q) != self.nq:
            raise ValueError(f"q length {len(q)} does not match expected nq={self.nq}")
        arr = (ctypes.c_double * len(q))(*q)
        out = (ctypes.c_double * 7)()
        rc = self._lib.unrust_forward_kinematics_ee(self._ptr, arr, len(q), out)
        if rc != 0:
            raise RuntimeError(f"unrust_forward_kinematics_ee failed with code {rc}")
        return tuple(float(v) for v in out)

    def solve_ik_ee(
        self,
        target_pose_7: Sequence[float],
        q_seed: Sequence[float],
        max_iterations: int = 80,
        tolerance: float = 1e-4,
    ) -> List[float]:
        if len(target_pose_7) != 7:
            raise ValueError(
                f"target_pose_7 must have 7 elements [x,y,z,qx,qy,qz,qw], got {len(target_pose_7)}"
            )
        if len(q_seed) != self.nq:
            raise ValueError(
                f"q_seed length {len(q_seed)} does not match expected nq={self.nq}"
            )
        pose_arr = (ctypes.c_double * 7)(*target_pose_7)
        seed_arr = (ctypes.c_double * self.nq)(*q_seed)
        out = (ctypes.c_double * self.nq)()
        rc = self._lib.unrust_solve_ik_ee(
            self._ptr,
            pose_arr,
            seed_arr,
            self.nq,
            max(1, int(max_iterations)),
            float(tolerance),
            out,
        )
        if rc != 0:
            raise RuntimeError(f"unrust_solve_ik_ee failed with code {rc}")
        return [float(v) for v in out]

    def is_collision_free(self, q: Sequence[float]) -> bool:
        if len(q) != self.nq:
            raise ValueError(f"q length {len(q)} does not match expected nq={self.nq}")
        arr = (ctypes.c_double * len(q))(*q)
        free = ctypes.c_int32(0)
        rc = self._lib.unrust_is_collision_free(self._ptr, arr, len(q), ctypes.byref(free))
        if rc != 0:
            raise RuntimeError(f"unrust_is_collision_free failed with code {rc}")
        return bool(free.value)

    def add_sphere_obstacle(self, x: float, y: float, z: float, radius: float) -> int:
        tok = ctypes.c_uint32(0)
        rc = self._lib.unrust_add_sphere_obstacle(self._ptr, x, y, z, radius, ctypes.byref(tok))
        if rc != 0:
            raise RuntimeError(f"unrust_add_sphere_obstacle failed with code {rc}")
        return int(tok.value)

    def update_obstacle_kinematics(
        self, token: int, x: float, y: float, z: float, vx: float, vy: float, vz: float
    ) -> None:
        rc = self._lib.unrust_update_obstacle_kinematics(self._ptr, token, x, y, z, vx, vy, vz)
        if rc != 0:
            raise RuntimeError(f"unrust_update_obstacle_kinematics failed with code {rc}")

    def remove_obstacle(self, token: int) -> None:
        rc = self._lib.unrust_remove_obstacle(self._ptr, token)
        if rc != 0:
            raise RuntimeError(f"unrust_remove_obstacle failed with code {rc}")

    def servo_step_joint_ref(
        self,
        q_current: Sequence[float],
        dq_current: Sequence[float],
        q_ref: Sequence[float],
        dq_ref: Sequence[float],
        kp: float = 4.0,
    ) -> List[float]:
        if len(q_current) != self.nq:
            raise ValueError(
                f"q_current length {len(q_current)} does not match expected nq={self.nq}"
            )
        if len(q_ref) != self.nq:
            raise ValueError(
                f"q_ref length {len(q_ref)} does not match expected nq={self.nq}"
            )
        if len(dq_current) != self.nv:
            raise ValueError(
                f"dq_current length {len(dq_current)} does not match expected nv={self.nv}"
            )
        if len(dq_ref) != self.nv:
            raise ValueError(
                f"dq_ref length {len(dq_ref)} does not match expected nv={self.nv}"
            )
        qc = (ctypes.c_double * self.nq)(*q_current)
        dqc = (ctypes.c_double * self.nv)(*dq_current)
        qr = (ctypes.c_double * self.nq)(*q_ref)
        dqr = (ctypes.c_double * self.nv)(*dq_ref)
        out = (ctypes.c_double * self.nv)()
        rc = self._lib.unrust_servo_step_joint_ref(
            self._ptr, qc, dqc, qr, dqr, self.nq, self.nv, kp, out
        )
        if rc != 0:
            raise RuntimeError(f"unrust_servo_step_joint_ref failed with code {rc}")
        return [float(v) for v in out]
