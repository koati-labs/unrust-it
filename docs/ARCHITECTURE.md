# `unrust-it` Architecture (Current & Planned)

This document describes the architectural foundations of `unrust-it`, the workspace implementation across Phases 0–5, and the Phase 6 hardening completed through **Milestone 6C** (`nq`/`nv` Lie-group unification, zero-allocation hot paths, fused CPU SIMD, single-encoder GPU rollouts, and visualizer frame-loop caching).

---

## 1. Core Architectural Invariants

1. **Strict Crate Boundary Between Kernel, I/O, Perception, and GUI**
   - `crates/unrust-it` contains pure math, kinematics, collision geometry, constraint manifolds, trajectory parameterization, 1 kHz control, global/local planning, and SIMD/GPU batched rollout kernels. It depends on **no GUI, windowing, file-format, or async-runtime crates**.
   - Parsing, world serialization (`unrust-it-urdf`, planned `unrust-it-io`), sensor/perception ingestion (planned `unrust-it-perception`), and visual tools (`apps/visualizer`) depend *downward* on `unrust-it`.

2. **Dual-Precision Compute Architecture**
   - **`f64` Exact Layer** (`nalgebra 0.34` + `parry3d-f64 0.26` aliased as `parry3d`): Used for exact forward kinematics, $6 \times N_{\text{dof}}$ analytical geometric Jacobians, screw-axis distance projections, GJK/EPA signed distances, Newton-Raphson manifold projections, TOPP-RA time parameterization, and 1 kHz CBF QP reactive control.
   - **`f32` Batched Rollout Layer** (`wide::f32x8` + `rayon` + `wgpu 30` WGSL compute shaders): Evaluates $N = B \times H$ configurations in one branchless dispatch using flattened C-ABI structs (`FlatRobotModelF32`), sphere trees (`FlatLinkSphereF32`), self-pair checks (`FlatSpherePairF32`), and trilinear 3D Euclidean Signed Distance Fields (`EsdfGridF32`).

3. **Zero-Allocation Hot Paths via Immutable Topology vs. Thread Scratchpads**
   - Scene definitions (`MultiRobotModel`, `CollisionEnvironment`) are immutable and `Send + Sync` during planning and control ticks.
   - Mutable scratch memory is segregated per thread or control loop into `TransformBuffer`, `CollisionWorkspace`, and `ReactiveServoController`.

4. **Multi-Tier Geometric Fidelity & Per-Pair Rules**
   - **Tier 1 (`GeometryTier::AnalyticSsv`)**: SoA SIMD sphere/capsule envelopes (`BoundingSphere`, `LinkCapsule`, `WorldSphereSoA`) for high-throughput pruning and GPU/SIMD batching.
   - **Tier 2 (`GeometryTier::Convex`)**: Exact `parry3d-f64` convex primitives attached to links, obstacles, and multi-shape `AttachedPayload`s.
   - **Allowed Collision Matrix (ACM) & Compound Payloads**: Hardware-`CTZ` bitset `AllowedCollisionMatrix` with `CollisionRule::{Enabled, CustomMargin(f64), DisabledAdjacent, DisabledNeverColliding, DisabledDefault, DisabledDynamic}`, plus `PayloadPairRule` supporting asymmetric rules (e.g., 40 mm body margin vs. 3–4 mm tool-to-workpiece approach margin) and per-tool `touch_links` self-collision exemptions.

---

## 2. High-Level System Architecture (Current & Planned)

```mermaid
flowchart TB
    subgraph Apps["Applications & Tools"]
        Studio["apps/visualizer<br/>eframe/egui 0.37 + zero-copy wgpu 30 Studio<br/>WorkcellSpec / OrbitCamera / Headless CLI"]
    end

    subgraph IO_Percep["I/O, Perception & Ecosystem Crates"]
        URDF["crates/unrust-it-urdf<br/>URDF/SRDF + parent_link + STL/OBJ/GLTF + VHACD"]
        IO["crates/unrust-it-io<br/>WorldSpec + TrajectorySetSpec (TOML / JSON)"]
        PER["crates/unrust-it-perception<br/>CalibrationBundle / RayLutF32 / Deskew + Doppler / SIMD Self-Filter / DynamicVoxelGrid + CV-EKF"]
        FFI["crates/unrust-it-ffi<br/>C99/C++17 ABI (unrust_it.h) + Python ctypes"]
        BRG["crates/unrust-it-bridge<br/>ROS 2 / Zenoh Transport + RtBridgeCommandSink SPSC Ring"]
    end

    subgraph Kernel["crates/unrust-it (Core Kernel — Pure Rust, GUI/IO-Free)"]
        K_Model["robot + kinematics<br/>MultiRobotModel (nq/nv), FrameGraph, PlanningGroup<br/>TransformBuffer, GeometricJacobian, DLS IK"]
        K_Coll["collision (f64)<br/>Tier-1 SSV + Tier-2 Convex BVH<br/>Bitset ACM + PayloadPairRule + Zero-Clone Witnesses"]
        K_Man["manifold + trajectory<br/>ClosedChainGraspConstraint (m x nv)<br/>CubicSplinePath, TOPP-RA, JerkLimited (SO(2)/SE(3))"]
        K_Ctrl["control + planner<br/>1 kHz ReactiveServoController (Priority QP-CBF + Ackermann)<br/>RrtPlanner, TwoStageApproachPlanner"]
        K_Batch["batch (f32) + rollout.wgsl<br/>FlatRobotModelF32, EsdfGridF32, Fused SmallVec f32x8<br/>WgpuBatchBackend, GpuRobotContext (Workgroup 128L), MPPI/IK"]
        K_Pipe["pipeline<br/>SyncPipeline & Cache-Padded Wait-Free SplitPipeline (1 kHz RT + BG Planner)"]
    end

    Studio --> URDF
    Studio --> IO
    Studio --> Kernel
    URDF --> K_Model
    URDF --> K_Coll
    IO --> URDF
    IO --> K_Model
    IO --> K_Coll
    PER -->|30 Hz Dynamic ESDF| K_Batch
    PER -->|1 kHz Dynamic BVH + Velocity| K_Coll
    PER --> K_Pipe
    K_Ctrl --> K_Model
    K_Ctrl --> K_Coll
    K_Ctrl --> K_Man
    K_Ctrl --> K_Batch
    K_Pipe --> K_Ctrl
```

---

## 3. Current Workspace Architecture

### 3.1 Core Kernel (`crates/unrust-it`)

| Module | Precision | Key Responsibilities & Components |
| :--- | :---: | :--- |
| [`robot`](../crates/unrust-it/src/robot.rs) | `f64` | Strongly typed IDs (`RobotId`, `LinkId`, `JointId`, `FrameId`, `ObstacleId`, `PayloadId`), `JointType` (`Fixed`, `Revolute`, `Continuous`, `Prismatic`, `Planar { Holonomic \| DiffDrive \| Ackermann }`, `Floating`), `nq`/`nv` separation, `FrameGraph`, `PlanningGroup` (`q_indices` + `v_indices`), `AttachedPayload`, and `MultiRobotModel` with `integrate_velocity`, `configuration_velocity_diff`, `qdot_to_velocity`, `normalize_configuration`, `unwrap_continuous_path`, ancestor masks, and Lipschitz lever-arm bounds $L_{i,k}$. |
| [`kinematics`](../crates/unrust-it/src/kinematics.rs) | `f64` | Single-pass topological FK + per-velocity-DOF world screw columns in `TransformBuffer`, analytical $6 \times n_v$ `geometric_jacobian`, allocation-free screw-axis projection (`accumulate_point_jacobian_projection`), and multi-target DLS IK (`solve_ik_dls_masked`). |
| [`collision`](../crates/unrust-it/src/collision.rs) | `f64` | `CollisionEnvironment` + pre-reserved `CollisionWorkspace`: Tier-1 `f64x4` `WorldSphereSoA` / `LinkCapsule`, Tier-2 `parry3d-f64` convex shapes, hardware-`CTZ` bitset `AllowedCollisionMatrix`, obstacle BVH with dynamic `set_obstacle_pose`, zero-clone obstacle contact queries (`closest_shapes_to_single_witness`), Lipschitz-bounded continuous checking (`is_segment_collision_free` including geometry extents & $2\times$ quaternion rotation sweep), and `SignedDistanceWitness::compute_distance_jacobian`. |
| [`manifold`](../crates/unrust-it/src/manifold.rs) | `f64` | `ConstraintManifold` trait and `ClosedChainGraspConstraint` with $m \times n_v$ constraint Jacobian evaluation and manifold-retracted Newton-Raphson projection (`integrate_velocity`). |
| [`trajectory`](../crates/unrust-it/src/trajectory.rs) | `f64` | $C^2$ `CubicSplinePath` (`from_waypoints_on_model`), time-optimal `ToppraTrajectory`, and online `JerkLimitedTrajectory` (`from_boundary_on_model`) with $SO(2)$ shortest-arc unwrapping and $SE(3)$ quaternion hemisphere alignment. |
| [`control`](../crates/unrust-it/src/control.rs) | `f64` | 1 kHz `ReactiveServoController`: multi-arm priority-weighted differential IK ($J W^{-1} J^T + \lambda^2 I$), closed-chain stabilization, tangential curl deadlock breaking, translational & rotational velocity-damper joint bounds, bounded-capacity CBF witness rows, and Dykstra-projected QP-CBF with hard (`rho = 0`) Ackermann steering-curvature inequalities and coupled post-box curvature clamp. |
| [`planner`](../crates/unrust-it/src/planner.rs) | `f64` / `f32` | `RrtPlanner` (bidirectional flat-arena RRT-Connect with shortcutting and `Target::MultiPose`) and `TwoStageApproachPlanner` (Stage 1 global MPPI/RRT + Stage 2 exact `GeometryTier::Convex` CBF convergence over `nq`/`nv`). |
| [`scene`](../crates/unrust-it/src/scene.rs) | `f64` / `f32` | Unified `WorldScene` owner with generational `ObstacleHandle`s, atomic BVH/rule updates, `batch_update`, and dirty-region `EsdfGridF32` re-carving. |
| [`pipeline`](../crates/unrust-it/src/pipeline.rs) | `f64` | Composable stage traits (`PerceptionIngest`, `TrajectoryMonitor` with orientation tolerances, `GlobalPlannerStage`, `TimeParameterizerStage`, `ReactiveSafetyFilter`, `CommandSink`), cache-padded wait-free SPSC `TripleBuffer`, deterministic `SyncPipeline`, and dual-rate `SplitPipeline` (`RtPipelineHandle` + `PlannerHandle` with worker heartbeat). |
| [`batch`](../crates/unrust-it/src/batch.rs) + [`rollout.wgsl`](../crates/unrust-it/src/rollout.wgsl) | `f32` | Generation-stamped `FlatRobotModelF32` & `EsdfGridF32` (`sample_distance`), fused zero-alloc `SmallVec` + generic `BatchReal` (`f32`/`f32x8`) `CpuSimdBatchBackend`, `WgpuBatchBackend` (`wgpu 30`, <= 8 storage buffers), single-encoder/single-map atomic-unpark `GpuRobotContext` (`var<workgroup> wg_joints`, 128-link limit), `BatchIkSolver`, and `BatchMppiOptimizer`. |

### 3.2 URDF/SRDF Ingestion (`crates/unrust-it-urdf`)

- Parses single- or N-arm URDF descriptions into a shared `MultiRobotModel` + `CollisionEnvironment` with namespace `prefix` and arbitrary 6-DOF base mounting transforms (`load_urdf_str`, `load_urdf_file`, `add_urdf_to_scene`, `add_urdf_file_to_scene`).
- Parses MoveIt SRDF (`apply_srdf_str`, `apply_srdf_file`) to register `<group>`, `<group_state>`, and `<disable_collisions>`.
- Automatically synthesizes Tier-1 sphere trees and capsule approximations alongside Tier-2 `parry3d` convex collision shapes.
- Includes reusable `presets` (`ARM_4DOF_URDF`/`SRDF`, `ARM_6DOF_URDF`/`SRDF`) shared across tests and Studio scenes.

### 3.3 Declarative World & Trajectory I/O (`crates/unrust-it-io`)

- Keeps `serde`, `toml`, and `serde_json` outside `unrust-it` (serialization feature-gating for `unrust-it-urdf` and `unrust-it-perception` is tracked in [`ENGINEERING_AUDIT.md`](ENGINEERING_AUDIT.md) Milestone 6D).
- Compiles **TOML / JSON** `WorldSpec` files (with relative URDF/SRDF path resolution) directly into `CompiledWorld` backed by `WorldScene`, `FlatRobotModelF32`, and `EsdfGridF32`.
- Resolves per-robot `TrajectorySetSpec` hierarchies (primary `frames` + recursive `subframes`, `ReferenceFrame::{World, RobotBase, ModelFrame, Workpiece}`, `SubframeRole`, pre/post `time_offset_s` ordering) into validated world-space waypoint streams ([`docs/TRAJECTORY_FORMAT.md`](TRAJECTORY_FORMAT.md)).

### 3.4 Desktop Engineering Studio (`apps/visualizer`)

- **Declarative Scene Compiler & I/O Bridge (`src/scene/`)**: `WorkcellSpec` compiles deterministically into `BuiltWorkcell`; `io_bridge.rs` converts bidirectionally with `WorldSpec`, resolves `TrajectorySetSpec` into 3D `ImportedFrameMarker`s, and evaluates per-robot paths via masked subgroup `BatchIkSolver` + toggleable `ReactiveServoController::step_joint_reference` QP-CBF filtering.
- **Pure-`wgpu 30` 3D Renderer (`src/render/`)**: GUI-free `SceneRenderer` with `OrbitCamera` (with `screen_ray` picking), instanced `TypedShape` extraction (`extract_render_scene_with_highlights`), `solid.wgsl` / `lines.wgsl` / `esdf_slice.wgsl`, and `OffscreenViewport` for headless CI validation.
- **Native Desktop Shell (`src/gui/`)**: `eframe` / `egui 0.37` + `egui-wgpu 0.37` Studio integrating zero-copy native `Rgba8Unorm` texture presentation (`GpuViewportBridge`), direct-ownership `StudioState`, background `PlannerWorker` with latest-generation coalescing, 4 interactive `egui_plot 0.38` charts (plus pure-Rust RGBA8 charts in `plots.rs`), 3D raycast picking, frozen-header ACM Matrix with live $d(t)$ and filtering, Obstacle/Tool/Touch-Link inspectors, and `Targets & IK` (32-seed `BatchIkSolver` preview).
- **Backend Caching & Frame Loop Reuse**: `PlannerWorker` caches `WgpuBatchBackend` and `ResidentGpuBatchBackend` via `GpuPlannerCache` (`eval.rs::run_planner_sync_cached`, up to `128` links); `StudioState` reuses `FrameSnapshot` (`evaluate_frame_snapshot_into`), `RenderSceneData` (`extract_render_scene_with_highlights_into`), and integer-keyed ACM live distances (`u64, u64`); `extract.rs` caches `ConvexPolyhedron`/`TriMesh` tessellations; `SceneRenderer` dirty-tracks `CameraUniform` and custom mesh geometry hashes.
- **Headless Exports**: `--export-html`, `--export-json`, and `--serve` run without initializing any GUI or windowing backend (also supported under `--no-default-features`).

---

## 4. Historical Phase 2 Engineering Audit (Resolved in Phases 3 & 6)

The five Phase 2 friction points below have all been resolved (`SplitPipeline` + `WorldScene` in Phase 3; zero-alloc hot paths, `GpuPlannerCache`, and `PlanningGroup` `nq`/`nv` masking in Phases 3–6):

1. **Split-Brain Scene Updates** *(Resolved in Milestone 3B)*: `WorldScene` synchronizes BVH, rules, payloads, and dirty-region ESDF re-carving under one owner.
2. **Remaining 1 kHz Heap Allocations** *(Resolved in Milestones 3A & 6C)*: `ReactiveServoController::step()`, `ToppraTrajectory::sample_into()`, `query_signed_distances`, and `BridgeCommandSink::spawn_rt` (`RtBridgeCommandSink`) run with zero heap allocations/deallocations.
3. **Trajectory Safety Filtering** *(Resolved in Milestone 3A)*: `ServoTarget::JointReference` drives the 1 kHz CBF safety filter over trajectories.
4. **Resident GPU Context Wiring** *(Resolved in Milestones 3A, 6A & 6C)*: `ResidentGpuBatchBackend` tracks `FlatRobotModelF32`/`EsdfGridF32` generations, uses single-encoder staging readbacks, and persists in `StudioWorker`.
5. **Subgroup Masked Planning** *(Resolved in Milestones 3A & 6B)*: `PlanningGroup` (`q_indices` + `v_indices`) scopes `RrtPlanner`, `TwoStageApproachPlanner`, and `ReactiveServoController`.

---

## 5. Subsystems & Execution Architecture (Phases 3–6)

### 5.1 Implemented Phase 3 Foundations & Remaining Pipeline Work

- **`WorldScene` Owner (`unrust-it::scene`, Milestone 3B)** & **`WorldSpec` / `TrajectorySetSpec` (`crates/unrust-it-io`, Milestone 3C)** are implemented and integrated into `apps/visualizer` (`File ▾` Open/Save World, `Import Trajectories`, and `IMPORTED TRAJECTORIES` inspector with CBF-filtered execution; schema in [`docs/TRAJECTORY_FORMAT.md`](TRAJECTORY_FORMAT.md)).

### 5.2 Sensors, Calibration & Real-Time Dynamic Fusion (`crates/unrust-it-perception`)

Designed to ingest physical sensor streams with **zero dynamic allocation** in the hot path while respecting both `f32` GPU/SIMD batching and `f64` 1 kHz CBF safety guarantees:

1. **`CalibrationBundle` Ingestion & Frame Mounting**:
   - Parsers for **TOML**, **JSON**, and **OpenCV/ROS XML** (reusing `roxmltree`), plus optional YAML.
   - Intrinsics for Pinhole + Brown-Conrady / Kannala-Brandt distortion, depth scale/noise models, 2D/3D LiDAR beam elevation/azimuth tables, Radar FOV/Doppler resolution, and inter-sensor latency offset `dt_offset_s`.
   - SE(3) extrinsics mounted directly into `MultiRobotModel::frame_graph` as **Eye-to-Hand** (world/fixture frame) or **Eye-in-Hand** (moving robot link frame — automatically transformed via `TransformBuffer::forward_kinematics` and compensated using link velocities from `geometric_jacobian`).
   - Load-time precomputation of SoA `f32x8` undistortion LUTs (`RayLutF32`) so per-pixel projection uses only 2 multiplies per depth sample.

2. **Zero-Copy Observations & Ego-Motion Compensation**:
   - Borrowed `SensorObservation<'a>` views for **RGB-D** (`DepthU16` / `DepthF32` / `OrganizedCloud`), **2D/3D LiDAR** (per-point sweep deskewing interpolated across a 256-slot 1 kHz `JointStateHistory`), and **mmWave Radar** (eye-in-hand ego-motion radial Doppler compensation:
     $$v_{r,\text{world}} = v_{r,\text{meas}} + \hat{\mathbf{u}}_w \cdot J_v(q)\dot{q}$$
     where $\hat{\mathbf{u}}_w$ is the world unit ray and $J_v(q)$ is the sensor frame's translational Jacobian).

3. **Branchless `f32x8` SIMD Self-Filter**:
   - 3-stage filter (Super-AABB -> padded link capsules -> padded compound/payload spheres, inflated by `lever_arm_bound * |dq| * dt_jitter + calib_margin`).
   - Tags points falling on robot bodies as `FreeOnlyHitRobot` so raycasting clears free space up to the arm without carving false free space *behind* self-occluding links.

4. **Dual-Layer Dynamic World Fusion**:
   - **30 Hz `f32` MPPI Layer**: `i8` log-odds `DynamicVoxelGrid` with relative `f64` epoch timestamps, ray-AABB slab-clipped deduplicated 3D DDA free-space clearing, TTL decay, Radar velocity-swept predictive capsules, `dirty`-tracked stack-first parallel Felzenszwalb-Huttenlocher 3D EDT (`edt_y_major` pre-allocated, zero-alloc on `<= 128`-cell axes) -> `min(static_esdf, dyn_esdf)` synced via `ResidentGpuBatchBackend::update_esdf`.
   - **1 kHz `f64` CBF Layer**: Zero-alloc $O(N)$ spatial-hash near-field ROI clustering ($\le 48$ primitives) + Doppler-gated 6-state CV-EKF multi-target tracker published via cache-padded wait-free SPSC `TripleBuffer` and synchronized into `WorldScene::batch_update` honoring `scene_sync_epsilon` (pose-only updates when radius unchanged) for **velocity-compensated CBF avoidance**:
     $$J_{\text{dist}}(q)\,\dot{q} \ge -\gamma\,(d - d_{\min}) + \max\!\bigl(0,\, \mathbf{n}_{\text{world}} \cdot \dot{\mathbf{x}}_{\text{obs}}\bigr) + \sigma_{v,\text{obs}}$$

### 5.3 Composable Dual-Rate Pipeline (`unrust_it::pipeline`, Milestone 3D ✅ Complete)

While direct use of low-level structs (`TransformBuffer`, `CollisionWorkspace`, `ReactiveServoController`) remains first-class, `unrust_it::pipeline` provides trait-based composable execution without external async runtimes:

```text
PerceptionIngest ─▶ WorldScene ─▶ TrajectoryMonitor ─▶ GlobalPlannerStage ─▶ TimeParameterizerStage ─▶ ReactiveSafetyFilter ─▶ CommandSink
```

- **`SyncPipeline::tick(dt)`**: Deterministic single-thread runner for reproducible tests, discrete-time simulation, and replay harnesses.
- **`SplitPipeline` & Middleware Bridge**: Cache-padded wait-free SPSC `TripleBuffer` isolates the **zero-allocation 1 kHz hard-RT handle (`RtPipelineHandle::tick`)** (with worker heartbeat `is_worker_alive()`, `qdot_to_velocity`, and manifold `integrate_velocity`) from the **1–50 Hz background planner (`PlannerHandle`)**. In `crates/unrust-it-bridge`, `BridgeCommandSink::spawn_rt` provides a lock-free SPSC ring sink (`RtBridgeCommandSink`) offloading JSON serialization to a background `BridgePublisherHandle` thread.

### 5.4 Mobile Robots & Mobile Manipulators (`nq` / `nv` Separation)

To support mobile bases and mobile manipulators cleanly within the exact same tree and zero-alloc invariants:

- Decouple **configuration vector size ($n_q$)** from **tangent velocity dimension ($n_v$)** per joint and `PlanningGroup` (`q_indices` + `v_indices`):
  - Fixed-arm joints (`Revolute`, `Continuous`, `Prismatic`): $n_q = 1, n_v = 1$.
  - `JointType::Planar { drive: Holonomic | DiffDrive | Ackermann }`: $n_q = 3$ (`[x, y, yaw]`), with body-frame tangent $n_v = 3$ (`Holonomic`) or $n_v = 2$ (`[v_fwd, wz]` for `DiffDrive` / `Ackermann` — making non-holonomic zero-lateral-slip structurally exact in IK, manifolds, and CBF Jacobians, while `Ackermann` adds two hard (`rho = 0`) linear steering curvature bounds and a post-box curvature clamp in `ReactiveServoController`).
  - `JointType::Floating`: $n_q = 7$ (translation + quaternion), $n_v = 6$ body spatial twist.
- Precompute per-tangent-DOF world screw columns (`v_origin_w`, `v_linear_w`, `v_angular_w`) inside `TransformBuffer` during one FK pass, keeping Jacobian assembly branchless for fixed arms and mobile bases alike.
- In `rollout.wgsl`: `JOINT_KIND_PLANAR_SE2 = 3` and `JOINT_KIND_FLOATING_SE3 = 4` fit within the 64-byte `FlatJointF32` layout, with `wg_joints: array<FlatJoint, 128>` staged cooperatively into workgroup shared memory.
