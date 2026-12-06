# `unrust-it`

**High-performance open-source Rust path planning, dynamic manipulation, collision avoidance, and interactive 3D studio for N-arm ($K \ge 3$) robotic systems.**

---

## Highlights

- **N-Arm & Mobile Manipulator Architecture (`nq` / `nv` Separation)**: Unified configuration space across $K \ge 1$ fixed arms, `Planar { Holonomic | DiffDrive | Ackermann }` mobile bases, and `Floating` $SE(3)$ bodies, with precomputed ancestor masks, screw-column `TransformBuffer` Jacobians ($6 \times n_v$), and Lipschitz lever-arm bounds.
- **Dual-Precision Compute**:
  - **Exact `f64` Kernel**: Analytical $6 \times n_v$ geometric Jacobians, screw-axis distance projections, `parry3d-f64` GJK/EPA signed distances, closed-chain grasp manifolds, TOPP-RA / jerk-limited trajectories, and 1 kHz priority QP-CBF reactive control with velocity-compensated dynamic obstacle avoidance.
  - **Batched `f32` Rollout Engine**: CuRobo-style $B \times H$ forward kinematics and 3D ESDF evaluation over link sphere trees via `wide::f32x8` + `rayon` (`CpuSimdBatchBackend`) and `wgpu` WGSL compute shaders (`WgpuBatchBackend` + resident `GpuRobotContext`, up to 128 links including planar & floating joints).
- **CAD Mesh Ingestion & Multi-Tier Collision**: STL (binary/ASCII), OBJ, and glTF 2.0 / GLB loaders with automatic convex hull and `parry3d` VHACD decomposition into Tier-1 spheres and Tier-2 `ConvexPolyhedron` shapes, plus compound `AttachedPayload`s, hardware-`CTZ` bitset `AllowedCollisionMatrix`, SRDF `touch_links`, and per-pair custom margins/activations.
- **Real-Time Perception & World Fusion (`unrust-it-perception`)**: TOML/JSON/OpenCV XML `CalibrationBundle`, Eye-to-Hand/Eye-in-Hand mounting, `f32x8` `RayLutF32`, 256-slot `JointStateHistory` LiDAR deskewing, Radar Doppler compensation, SIMD self-filtering, 30 Hz `DynamicVoxelGrid` + parallel 3D EDT, and 1 kHz near-field ROI clustering + 6-state CV-EKF tracking over lock-free triple buffers.
- **Unified World Scene, Dual-Rate Pipeline & Ecosystem**: Synchronized `WorldScene` + `SyncPipeline` / wait-free `SplitPipeline`, `unrust-it-bridge` (ROS 2 / Zenoh transport adapters), `unrust-it-ffi` (C99/C++17 header + Python `ctypes` bindings), and `kernel_latency` benchmarks.
- **Desktop Engineering Studio (`apps/visualizer`)**: Native **`eframe` / `egui 0.37` + zero-copy `wgpu 30` + `egui_plot 0.38`** 3D Studio with native `ConvexPolyhedron` CAD rendering, live perception overlays (sensor cloud, 30 Hz voxels, EKF velocity vectors), 3D raycast picking, frozen-header interactive ACM Matrix, Scene/Tool/Obstacle inspectors, 32-seed `Targets & IK` preview, interactive telemetry plots, and headless CLI HTML/JSON exports.

---

## Workspace Layout

| Crate | Path | Role & Status |
| :--- | :--- | :--- |
| **`unrust-it`** | [`crates/unrust-it`](crates/unrust-it/Cargo.toml) | Pure Rust `nq`/`nv` kinematics, mobile/floating joints, collision, manifolds, trajectories, 1 kHz velocity-compensated CBF control, planners, dual-rate pipeline, and CPU SIMD / `wgpu` 128-link rollouts (**Complete**, GUI/IO-free) |
| **`unrust-it-urdf`** | [`crates/unrust-it-urdf`](crates/unrust-it-urdf/Cargo.toml) | URDF & MoveIt SRDF parser with `parent_link` mobile-base mounting, STL/OBJ/GLTF+GLB CAD mesh ingestion, VHACD convex decomposition, and built-in presets (**Complete**, GUI-free) |
| **`unrust-it-io`** | [`crates/unrust-it-io`](crates/unrust-it-io/Cargo.toml) | `serde`-isolated TOML/JSON `WorldSpec` compiler -> `WorldScene` & per-robot ordered `TrajectorySetSpec` (frames & recursive subframes) (**Complete**) |
| **`unrust-it-perception`** | [`crates/unrust-it-perception`](crates/unrust-it-perception/Cargo.toml) | Calibration (`CalibrationBundle`), Eye-to-Hand/Eye-in-Hand mounting, SIMD `RayLutF32`, LiDAR deskewing, Radar Doppler, SIMD self-filter, 30 Hz `DynamicVoxelGrid` + 3D EDT, and 1 kHz ROI + 6-state CV-EKF `WorldFusionEngine` (**Complete**) |
| **`unrust-it-ffi`** | [`crates/unrust-it-ffi`](crates/unrust-it-ffi/Cargo.toml) | Panic-safe C99/C++17 ABI (`include/unrust_it.h`, `cdylib`/`staticlib`) and zero-dependency Python `ctypes` wrapper + C++17 & Python demos (**Complete**) |
| **`unrust-it-bridge`** | [`crates/unrust-it-bridge`](crates/unrust-it-bridge/Cargo.toml) | Thin ROS 2 & Zenoh transport adapter, standard wire messages, `TopicMap`, `BridgePerceptionIngest`, and `BridgeCommandSink` (**Complete**) |
| **`unrust-it-visualizer`** | [`apps/visualizer`](apps/visualizer/Cargo.toml) | Native `eframe`/`egui 0.37` + zero-copy `wgpu 30` Desktop Engineering Studio with native `ConvexPolyhedron` CAD rendering, perception overlays, offscreen CI renderer, and headless JSON/HTML exporter (**Complete**) |

Core robotics crates (`unrust-it`, `unrust-it-urdf`) intentionally contain **no GUI, windowing, or async-runtime dependencies**.

---

## Documentation

| Document | Scope |
| :--- | :--- |
| **[Architecture](docs/ARCHITECTURE.md)** | Current dual-precision architecture, zero-alloc workspace separation, Phase 2 friction audit, and planned Phase 3–5 world modeling, sensor calibration/fusion, dual-rate pipeline, and mobile manipulator designs |
| **[Roadmap & Milestones](docs/ROADMAP.md)** | Completed Phases 0–3D, planned Phase 4–5 milestones with exit criteria, and CI verification policy |
| **[Code Flow Reference](docs/CODE_FLOW.md)** | Module-by-module inventory and step-by-step data & execution flows from URDF/World/Trajectory parsing through Two-Stage planning, 1 kHz CBF ticks, WGSL rollouts, and the `egui` + `wgpu 30` Studio loop |
| **[World & Trajectory Format](docs/TRAJECTORY_FORMAT.md)** | Schema v1 reference and TOML/JSON examples for `WorldSpec` and per-robot `TrajectorySetSpec` (ordered trajectories, reference frames, recursive subframes, roles, and TCP overrides) |
| **[User & Developer Manual](docs/MANUAL.md)** | Setup, feature flags, core library tutorials, `apps/visualizer` Studio UI guide (including World & Trajectory Import), preset descriptions, performance tuning, and troubleshooting |
| **[Benchmarks & FFI Baseline](docs/BENCHMARKS.md)** | Kernel latency benchmark suite (`kernel_latency`), Apple Silicon baseline numbers, and C++17 / Python FFI build & run instructions |

---

## Quick Start

```bash
# Run all workspace unit, integration, and doc tests
cargo test --workspace
cargo test --workspace --no-default-features

# Run runnable core examples
cargo run -p unrust-it --example simple_reach
cargo run -p unrust-it --example dual_arm_reach

# Launch the interactive Desktop Engineering Studio (eframe/egui 0.37 + wgpu 30)
cargo run --release -p unrust-it-visualizer

# Headless CLI exports / standalone web viewer (no GUI required)
cargo run -p unrust-it-visualizer -- --export-html visualizer.html
cargo run -p unrust-it-visualizer -- --export-json scenarios.json
cargo run -p unrust-it-visualizer -- --serve 127.0.0.1:8080

# Run kernel latency regression benchmarks
cargo bench -p unrust-it --bench kernel_latency

# Build & run C++17 and Python FFI demos
cargo build -p unrust-it-ffi
python3 crates/unrust-it-ffi/examples/python_servo_demo.py

# Build local API Rustdoc
cargo doc --workspace --no-deps --open
```

---

## License

Licensed under the **GNU General Public License v3.0 or later** ([`LICENSE`](LICENSE)).
