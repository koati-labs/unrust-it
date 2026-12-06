# `unrust-it` Roadmap, Phases & Milestones

This document tracks all completed engineering phases and commits on `main`, alongside planned milestones for core RT optimization, declarative world modeling, sensor calibration/perception, mobile manipulators, and ecosystem bindings.

---

## 1. Master Phase Matrix

| Phase | Focus Area | Status | Key Commits |
| :---: | :--- | :---: | :--- |
| **0** | Workspace & crate scaffold | **Complete** | `29d0f63` .. `72cf3f9` |
| **1** | Multi-arm kinematics, bitset ACM, `f64` collision, manifolds, TOPP-RA, 1 kHz CBF servo | **Complete** | `8a29e0e`, `e204ff0` |
| **2A/2B** | CuRobo-style `f32` SIMD/WGSL batching, `EsdfGridF32`, `GpuRobotContext`, Batch IK & MPPI, URDF/SRDF | **Complete** | `31eae0d`, `fc4197c`, `d728dfd`, `335efd1` |
| **2C** | Compound tool payloads, per-pair safety margins, priority QP-CBF + curl, Two-Stage planner | **Complete** | `3f475f6` |
| **2D** | Declarative scene engine, pure-`wgpu 30` 3D renderer, `egui 0.37` Studio UI, interactive inspectors | **Complete** | `556a732`, `9f8067a`, `1eff888`, `dbcf530` |
| **3** | Core 1 kHz zero-alloc polish, `WorldScene`, `unrust-it-io` (TOML/JSON), Dual-Rate Pipeline | **Complete** | `5566be0`, `502e854`, `4bba845`, `c61a1cb` |
| **4** | `unrust-it-perception`: Calibration ingestion, RGB-D/LiDAR/Radar self-filtering, dynamic ESDF + CV-EKF | **Complete** | `a80f551`, `89e3712`, `5225acd` |
| **5** | Mobile manipulators (`nq`/`nv`), CAD mesh ingestion (VHACD), ROS 2 / Zenoh / Python / C ABI | **Complete** | `9694d73`, `3530a45`, `e53355a` |
| **6** | Audit remediation: FFI/CCD/GPU/EDT correctness, full `nq`/`nv` Lie-group unification, zero-alloc SIMD/RT overhaul, `WorldSpec` consolidation | **In Progress (6A–6C Complete)** | See [`docs/ENGINEERING_AUDIT.md`](ENGINEERING_AUDIT.md) |

---

## 2. Completed Phases & Milestones

### Phase 0 — Initial Repository & Cargo Workspace
- **Commits**: `29d0f63`, `de64dcf`, `85fcc1b`, `d5d1650`, `c2edd7c`, `72cf3f9`
- Established workspace build layout (`crates/unrust-it`), error types, `Configuration`, `Robot`, initial `RrtPlanner` skeleton, and runnable examples (`simple_reach`, `dual_arm_reach`).

### Phase 1 — `f64` Multi-Arm Robotics Kernel
- **Commit `8a29e0e`**: Multi-robot kinematic forest (`MultiRobotModel`, `FrameGraph`, `PlanningGroup`), analytical $6 \times N_{\text{dof}}$ geometric Jacobians, screw-axis distance projection, multi-target DLS IK, hardware-`CTZ` bitset `AllowedCollisionMatrix`, multi-tier collision checking (`GeometryTier::AnalyticSsv` + `GeometryTier::Convex`), BVH broad-phase, Lipschitz segment checks, and `SignedDistanceWitness::compute_distance_jacobian`.
- **Commit `e204ff0`**: Holonomic `ConstraintManifold` & `ClosedChainGraspConstraint` (Newton-Raphson projection), $C^2$ `CubicSplinePath`, `ToppraTrajectory`, online `JerkLimitedTrajectory`, and 1 kHz `ReactiveServoController` with CBF inequalities and velocity-damper joint bounds.

### Phase 2A / 2B — Batched `f32` SIMD/GPU Engine & URDF/SRDF Loader
- **Commit `31eae0d`**: `FlatRobotModelF32`, `EsdfGridF32`, and `CpuSimdBatchBackend` (`wide::f32x8` + `rayon`) for $B \times H$ kinematics and collision rollouts matching `f64` reference checks.
- **Commit `fc4197c`**: `WgpuBatchBackend` and WGSL compute kernels (`rollout.wgsl`: `fk_main`, `collision_main`) adhering to WebGPU's 8-storage-buffer ceiling.
- **Commit `d728dfd`**: Persistent resident `GpuRobotContext` (`update_esdf`, `forward_kinematics_resident`, `collision_cost_resident`), parallel multi-seed `BatchIkSolver`, `BatchMppiOptimizer`, and the new `crates/unrust-it-urdf` crate (`load_urdf_str`, `add_urdf_to_scene`, `apply_srdf_str`) with automatic multi-tier decomposition.
- **Commit `335efd1`**: Initial `apps/visualizer` binary & headless 3D HTML/JSON exporter.

### Phase 2C — Close-Proximity Tool Manipulation & Two-Stage Planner
- **Commit `3f475f6`**:
  - Compound multi-primitive `AttachedPayload`s (`PayloadId`, `touch_links`, per-tool safety margins & activations) reflected into both `f64` `CollisionEnvironment` and `f32` `FlatRobotModelF32` / `rollout.wgsl` (`SPHERE_FLAG_PAYLOAD`).
  - Per-pair custom margins & activations (`CollisionRule::CustomMargin`, `PayloadPairRule`).
  - Per-arm priority weighting and tangential curl deadlock breaking in `ReactiveServoController`.
  - `TwoStageApproachPlanner` pairing coarse `BatchIkSolver` + `BatchMppiOptimizer` / `RrtPlanner` with Stage 2 exact `GeometryTier::Convex` CBF convergence down to millimeter-scale tool-to-workpiece standoff (verified in `crates/unrust-it-urdf/tests/three_arm_proximity.rs`).

### Phase 2D — Native Desktop Engineering Studio (`apps/visualizer`)
- **Milestone 2D-1 (`556a732`)**: Added GUI-free kernel/URDF enablers (`BatchMppiOptimizer::optimize_with_trace`, `EsdfGridF32::carve_collision_environment`, `CollisionEnvironment::set_obstacle_pose`, file loaders & `presets` in `unrust-it-urdf`), plus the declarative `WorkcellSpec -> BuiltWorkcell` compiler and 5 multi-arm presets.
- **Milestone 2D-2 (`9f8067a`)**: Built the Slint-free pure-`wgpu 30` `SceneRenderer` (`OrbitCamera`, `meshes.rs`, `extract.rs`, `solid.wgsl`, `lines.wgsl`, `esdf_slice.wgsl`) and `OffscreenViewport` headless CI validation across all presets.
- **Milestone 2D-3 (`1eff888`)**: Built the Slint `~1.19` desktop shell (`ui/main.slint`, `state.slint`, panels, widgets), zero-copy `GraphicsAPI::WGPU30` viewport bridge (plus `gui-readback` fallback), latest-generation coalescing `PlannerWorker`, and 4 RGBA8 telemetry plot views (`plots.rs`).
- **Milestone 2D-4 (`dbcf530`)**: Completed 3D raycast picking (`pick_entity_along_ray`), ACM & entity 3D pair/rod highlighting (`SceneHighlights`), Obstacle & Tool/Touch-Link inspectors (`custom_tool_touch_link_names`), frozen-header 2D ACM Matrix with search/active filtering & SRDF reset, `Targets & IK` tab with 32-seed `BatchIkSolver` preview, ESDF X/Y/Z axis & opacity controls, Timeline `Loop` toggle, and live `wgpu 30` frame-time telemetry.
- **Milestone 2D-5**: Migrated the Studio GUI layer from Slint `~1.19` (`unstable-wgpu-30` + `.slint` DSL) to dual-licensed (`MIT OR Apache-2.0`) **`eframe` / `egui 0.37` + `egui-wgpu 0.37` + interactive `egui_plot 0.38`**, unifying on `wgpu 30` with direct Rust `StudioState` ownership and zero `.slint` codegen.

---

## 3. Planned Phases & Milestones

### Phase 3 — Core 1 kHz RT Ergonomics, World Schema & Dual-Rate Pipeline

#### Milestone 3A — Core Hot-Path Polish & Subgroup Planning ✅ Complete
- **Deliverables**:
  - Eliminate remaining per-tick heap allocations inside `ReactiveServoController::step()`, `ToppraTrajectory::sample_into()`, and payload pair lookups (integer-indexed lookup instead of `String` formatting).
  - Add `ServoTarget::JointReference { q_ref, dq_ref, kp }` so `ReactiveServoController` operates directly as a 1 kHz CBF safety filter over any trajectory.
  - Connect `GpuRobotContext` resident buffers directly into `BatchRolloutBackend` for zero-reallocation GPU MPPI/IK iterations.
  - Enable masked subgroup planning over `PlanningGroup` subsets in `RrtPlanner` and `TwoStageApproachPlanner`.
- **Exit Criteria**: Zero heap allocations inside 1 kHz `step()` and trajectory sampling loops (verified with an allocation-counting test); joint-trajectory CBF filter benchmark & tests pass.

#### Milestone 3B — Unified `WorldScene` Owner ✅ Complete
- **Deliverables**:
  - Named obstacle handles (`ObstacleHandle`), add/update/remove APIs, dirty-region `EsdfGridF32` re-carving, and synchronized `CollisionEnvironment` + ESDF state inside one owner.
- **Exit Criteria**: Adding, moving, or removing obstacles updates both Tier-2 BVH queries and `EsdfGridF32` distances atomically without manual caller synchronization.

#### Milestone 3C — `crates/unrust-it-io` (Declarative `WorldSpec` & Per-Robot Trajectory Import) ✅ Complete
- **Deliverables**:
  - New [`crates/unrust-it-io`](../crates/unrust-it-io/Cargo.toml) isolating `serde`, `toml`, and `serde_json` from `unrust-it` and `unrust-it-urdf`.
  - Dual-format **TOML** & **JSON** `WorldSpec` (`robots`, `obstacles`, `esdf`, `collision_rules`, `planner`) with relative URDF/SRDF path resolution -> `WorldSpec::compile() -> CompiledWorld` (backed by `WorldScene`).
  - Documented **Per-Robot Trajectory, Frame & Recursive Subframe Schema** ([`docs/TRAJECTORY_FORMAT.md`](TRAJECTORY_FORMAT.md)): `TrajectorySetSpec`, `ReferenceFrame` (`World`, `RobotBase`, `ModelFrame`, `Workpiece`), `SubframeRole` (`Approach`, `Waypoint`, `Contact`, `Retract`, `ReferenceOnly`), pre/post `time_offset_s` ordering, and `resolve_trajectory_set_with_model`.
  - `apps/visualizer` Studio integration: `scene/io_bridge.rs`, 3D `ImportedFrameMarker` coordinate triads & connectors, **`Import Trajectories`** toolbar button, **`File ▾`** menu (`Open/Save World`, `Export Sample Trajectories`), and the `IMPORTED TRAJECTORIES` panel card with masked subgroup IK + toggleable `ReactiveServoController::step_joint_reference` QP-CBF safety filtering.
- **Exit Criteria**: TOML/JSON round-trip serialization, relative URDF/SRDF file loading, multi-robot frame/subframe hierarchy resolution, masked IK + CBF bridge tests, and full 6-command CI verification pass.

#### Milestone 3D — Composable Dual-Rate Pipeline (`unrust_it::pipeline`) ✅ Complete
- **Deliverables**:
  - New [`crates/unrust-it/src/pipeline.rs`](../crates/unrust-it/src/pipeline.rs) module with modular stage traits (`PerceptionIngest`, `TrajectoryMonitor`, `GlobalPlannerStage`, `TimeParameterizerStage`, `ReactiveSafetyFilter`, `CommandSink`) and built-in adapters (`NullPerception`, `CallbackPerception`, `LookaheadTrajectoryMonitor`, `RrtGlobalPlannerStage`, `TwoStageGlobalPlannerStage`, `ToppraParameterizerStage`, `CbfSafetyFilter`, `NullCommandSink`, `RingCommandSink`).
  - Wait-free SPSC zero-alloc [`TripleBuffer`](../crates/unrust-it/src/pipeline.rs) with pre-allocated control packet and telemetry slots (zero external `tokio`/`arc-swap` dependencies).
  - [`SyncPipeline::tick(dt)`](../crates/unrust-it/src/pipeline.rs) deterministic single-thread runner and [`SplitPipeline::spawn`](../crates/unrust-it/src/pipeline.rs) separating a zero-alloc 1 kHz RT handle (`RtPipelineHandle`) from a 1–50 Hz background planner & perception worker (`PlannerHandle`).
- **Exit Criteria**: Bit-for-bit `SyncPipeline` determinism & dynamic obstacle replanning tests, `SplitPipeline` mid-flight horizon invalidation & automatic background replanning test, and strict 0-heap-allocation `RtPipelineHandle::tick` verification in `zero_alloc_rt.rs`.

---

### Phase 4 — Sensors, Calibration & Dynamic Perception (`crates/unrust-it-perception`)

#### Milestone 4A — Calibration Bundle & Eye-to-Hand / Eye-in-Hand Mounting ✅ Complete
- **Deliverables**:
  - New [`crates/unrust-it-perception`](../crates/unrust-it-perception/Cargo.toml) crate with [`CalibrationBundle`](../crates/unrust-it-perception/src/calibration.rs) parsers/serializers for **TOML**, **JSON**, and **OpenCV/ROS XML** (`<opencv_storage>` via `roxmltree`).
  - Exact `f64` intrinsics in [`intrinsics.rs`](../crates/unrust-it-perception/src/intrinsics.rs): **Pinhole**, **Brown-Conrady** (`k1..k3, p1..p2`), **Kannala-Brandt** fisheye (`k1..k4`), 2D/3D **LiDAR** beam tables, **mmWave Radar** FOV/Doppler, and per-sensor `dt_offset_s`.
  - Automatic `CalibrationBundle::mount_into_model` into `MultiRobotModel::frame_graph` for **Eye-to-Hand** (world/fixture) and **Eye-in-Hand** (moving link with analytical Jacobian linear velocity) plus load-time `wide::f32x8`-padded SoA [`RayLutF32`](../crates/unrust-it-perception/src/ray_lut.rs) precomputation.
- **Exit Criteria**: Analytical distortion round-trip (`project` ↔ `unproject_ray`), decimated SIMD `RayLutF32`, TOML/JSON/OpenCV XML parsing, and Eye-to-Hand / Eye-in-Hand FK + Jacobian finite-difference validation tests pass.

#### Milestone 4B — Zero-Copy Observations, Deskewing & SIMD Self-Filter ✅ Complete
- **Deliverables**:
  - Borrowed zero-copy `SensorObservation<'a>` views in [`observation.rs`](../crates/unrust-it-perception/src/observation.rs) for RGB-D (`DepthU16`/`DepthF32`/`OrganizedCloud`), 2D/3D LiDAR (`LidarScan` with per-point sweep time offsets), and mmWave Radar (`RadarFrame`).
  - Pre-allocated 256-slot 1 kHz [`JointStateHistory`](../crates/unrust-it-perception/src/history.rs) with `O(log N)` interpolation, Eye-in-Hand LiDAR temporal deskewing (`deskew_lidar_scan_into`), and Eye-in-Hand Radar Doppler ego-motion compensation (`compensate_radar_frame_into`).
  - 3-stage branchless `wide::f32x8` SIMD [`RobotSelfFilter`](../crates/unrust-it-perception/src/self_filter.rs) (Super-AABB → inflated link capsules → inflated payload/link spheres) tagging robot hits as `PointTag::FreeOnlyHitRobot` while preserving nearby obstacles as `PointTag::ObstacleHit`.
- **Exit Criteria**: Verified 0 heap allocations under `CountingAlloc` for 160×120 decimated VGA depth filtering, LiDAR deskewing, Radar Doppler compensation, and `JointStateHistory::push`, plus synthetic self-occlusion, `< 1 mm` deskewing, and exact Doppler tests.

#### Milestone 4C — Dual-Layer Real-Time World Fusion & Studio Overlay ✅ Complete
- **Deliverables**:
  - 30 Hz `f32` layer: `i8` log-odds `DynamicVoxelGrid` with deduplicated 3D DDA clearing, TTL decay, Radar velocity-swept predictive capsules, parallel 3D EDT / WGSL JFA -> `min(static_esdf, dyn_esdf)` uploaded to `GpuRobotContext`.
  - 1 kHz `f64` layer: near-field ROI clustering ($\le 48$ convex primitives) + 6-state CV-EKF multi-target tracker via lock-free triple buffer -> velocity-compensated CBF inequality.
  - Studio viewport overlays for live sensor clouds, self-filtered voxels, and EKF velocity vectors.
- **Exit Criteria**: Closed-loop dynamic obstacle avoidance integration test (moving obstacle intercepted by Radar/RGB-D triggers velocity-compensated CBF braking + background MPPI replanning).

---

### Phase 5 — Mobile Manipulators, CAD Meshes & Ecosystem

#### Milestone 5A — Mobile Bases & Mobile Manipulators (`nq` / `nv` Separation) ✅ Complete
- **Deliverables**:
  - Separate $n_q$ and $n_v$ in `MultiRobotModel`, `TransformBuffer` screw columns, `JointType::Planar { drive: Holonomic | DiffDrive | Ackermann }`, and `JointType::Floating`.
  - Mounting URDF manipulators onto mobile chassis links via `parent_link`.
  - `rollout.wgsl` joint kinds 3 & 4 + raise static link array cap from `64` to `128`.
- **Exit Criteria**: Mobile manipulator planning test (holonomic and differential-drive base + 6-DOF arm reaching around obstacles cleanly).

#### Milestone 5B — CAD Mesh Ingestion & Convex Decomposition ✅ Complete
- **Deliverables**:
  - STL / OBJ / GLTF mesh loader with automatic convex hull & VHACD decomposition into Tier-1 spheres and Tier-2 `parry3d::ConvexPolyhedron` shapes for `<mesh filename="..."/>` URDF geometries and arbitrary workpieces.
- **Exit Criteria**: URDF with mesh links compiles to multi-tier collision geometry and renders natively in `apps/visualizer`.

#### Milestone 5C — Middleware & Foreign-Language Ecosystem ✅ Complete
- **Deliverables**:
  - Thin optional transport crates (`unrust-it-ros2` / Zenoh adapters), Python bindings (`PyO3`), C ABI headers for industrial PLC/C++ integration, and criterion benchmark suite tracking latency regressions.
- **Exit Criteria**: Documented end-to-end Python & C++ FFI examples and CI benchmark baseline.

---

### Phase 6 — Engineering Audit Remediation & Architectural Hardening

Tracked from the whole-repository audit in [`docs/ENGINEERING_AUDIT.md`](ENGINEERING_AUDIT.md).

#### Milestone 6A — Safety, FFI, CCD, Resident GPU & Perception Bug Fixes ✅ Complete
- **Deliverables**:
  - **FFI & Python (`C-3`)**: Validate `q_ref`/`dq_ref` lengths before `slice::from_raw_parts`, guard `NaN`/non-positive obstacle radii and zero-norm/non-finite `UnrustPose` quaternions, and expose `UnrustContext.solve_ik_ee` in `unrust_it.py`.
  - **Lipschitz CCD & `BatchIkSolver` (`C-4, C-7`)**: Incorporate `LinkGeometry` max local extent into `max_point_displacement_upper_bound` and `RobotSelfFilter`, fix the missing `2x` `Floating` quaternion angle factor, and fix `BatchIkSolver` `f64::clamp` panic / `±π` truncation on `Prismatic` and `Planar` joints.
  - **Resident GPU & Perception (`C-5, C-6, H-7`)**: Add `generation: u64` tracking to `FlatRobotModelF32` and `EsdfGridF32` in `ResidentGpuBatchBackend` plus `num_links <= 128` validation; anchor relative `f64` epoch timestamps, add ray-AABB slab clipping to `trace_dda_clear`, and guard `NaN` in `DynamicVoxelGrid`; evaluate neutral FK on empty `JointStateHistory`, preserve `max_points` across `RoiClusterScratch::clone()`, store explicit `stride` on `RayLutF32`, and gate multi-hit Radar Doppler EKF updates.
  - **URDF / SRDF / glTF / IO (`H-11`)**: Guard cyclic URDF/glTF graphs, bounds-check glTF triangle indices and checked buffer offsets, populate full multi-DOF `q_indices`/`v_indices` in `apply_srdf_str`, resolve `&prefixed` frame/link names first in `unrust-it-io`, and upsert `PlanningGroup`s by name.
- **Exit Criteria**: Regression tests covering every `C-3..C-7`, `H-7`, and `H-11` failure mode pass under `cargo test --workspace`.

#### Milestone 6B — Full `nq` / `nv` & Lie-Group (`SE(2)` / `SE(3)` / `SO(2)`) Unification ✅ Complete
- **Deliverables**:
  - Add `v_indices: Vec<usize>` to `PlanningGroup` and `MultiRobotModel::configuration_difference` (`SE(2)`/`SE(3)`/`SO(2)` tangent difference).
  - Refactor `ClosedChainGraspConstraint` & `ConstraintManifold` (`C-1`), `ReactiveServoController` (`C-2, H-1`), `SyncPipeline` & `SplitPipeline` (`C-2, H-8`), `TwoStageApproachPlanner` (`C-2`), `unrust-it-perception` (`EgoMotionScratch`, `MountedSensor`, `JointStateHistory`, `RobotSelfFilter`), and `apps/visualizer` (`eval.rs`, `io_bridge.rs`) to size velocity vectors/masks/Jacobian columns to `model.nv()` and integrate exclusively via `model.integrate_velocity`.
  - Inject linear steering-curvature inequalities into Dykstra QP for `PlanarDrive::Ackermann`, apply `inv_dof_weights` in nominal DLS IK (`H-1`), enforce 3D orientation tolerances in `LookaheadTrajectoryMonitor` (`H-8`), and unwrap `SO(2)` angles prior to `CubicSplinePath` / `JerkLimitedTrajectory` fitting (`H-2`).
- **Exit Criteria**: End-to-end `DiffDrive` (`nq=9, nv=8`), `Ackermann` (`nq=9, nv=8`), and `Floating` (`nq=13, nv=12`) integration tests pass through `SplitPipeline`, `ClosedChainGraspConstraint`, and `WorldFusionEngine` with zero panics or `WrongDof` errors.

#### Milestone 6C — True Zero-Allocation Hot Paths, SIMD Vectorization & Resident GPU Pipeline ✅ Complete
- **Deliverables**:
  - **1 kHz RT Kernel (`H-3, H-8`)**: Remove `obs.shape.clone()` inside `query_signed_distances`, pre-reserve payload and witness capacities in `CollisionWorkspace` and `ReactiveServoController`, move `BridgeCommandSink` serialization behind a lock-free SPSC ring buffer, cache-pad `TripleBufferInner`, and extend `zero_alloc_rt.rs` to count `dealloc()` across `nq != nv`, dynamic payloads, and dense obstacle scenes.
  - **Batch SIMD & GPU (`H-4, H-5`)**: Replace per-chunk heap `Vec`s in `fk_8_wide`/`fk_scalar` with stack `SmallVec` + generic `BatchReal`, fuse sphere `sample_distance` without allocating `world_spheres`/`ee_poses`, skip `final_rollouts` allocation in `BatchMppiOptimizer::optimize`, coalesce `GpuRobotContext` readbacks into a single `CommandEncoder` without `mpsc::channel`, stage topology into WGSL `var<workgroup>` memory, and persist `ResidentGpuBatchBackend` in `StudioWorker`.
  - **Perception & Studio Render Loop (`H-6, H-9, M-4`)**: Add persistent `EdtScratch` + `dirty` tracking to `DynamicVoxelGrid`, batch obstacle updates in `sync_tracked_obstacles_to_scene` honoring `scene_sync_epsilon`, upgrade `RoiClusterScratch` to `O(N)` spatial hashing, cache static local-space CAD `ConvexPolyhedron`/`TriMesh` GPU buffers in `ViewportRenderer`, and reuse `FrameSnapshot` / integer-keyed `AcmMatrixView` in-place.
- **Exit Criteria**: `zero_alloc_rt.rs` verifies `0` `alloc` and `0` `dealloc` calls on 1 kHz RT paths and 30 Hz EDT ticks; `kernel_latency` benchmark shows measurable p99 improvement on 512-state SIMD and GPU rollouts.

#### Milestone 6D — Schema Consolidation, Module Decomposition & Crate Hygiene
- **Deliverables**:
  - Unify `WorkcellSpec` onto `unrust-it-io::WorldSpec` + `unrust_it::WorldScene` with compound multi-primitive end-effectors (`ParallelGripper` preservation) and fix `StudioWorker` `CompileAndPlan` mailbox coalescing (`H-10`).
  - Consolidate `PoseSpec`, `ShapeSpec` / `LinkGeometry::from_primitive`, `linalg::cholesky_solve_in_place`, `EsdfGridF32::carve_shape_in_region`, and `planner::validate_path_convex`.
  - Split `collision.rs` and `batch.rs` into focused submodules, relocate legacy `DemoScenario`/`plots.rs` out of the main visualizer library, Joseph-stabilize `TrackedObstacle` covariance (`M-3`), and feature-gate `io` dependencies in `unrust-it-perception` (`M-2, M-5`).
- **Exit Criteria**: Lossless Studio `WorldSpec` round-trip test for multi-finger grippers and planner settings passes; full 6-command workspace gate passes with zero warnings.

---

## 4. Verification & Commit Policy

Every milestone on `main` is verified before committing with the following workspace gate (requiring exit code `0` and zero warnings):

1. `cargo clippy --workspace --all-targets -- -D warnings`
2. `cargo test --workspace`
3. `cargo test --workspace --no-default-features`
4. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
5. `cargo test --doc --workspace`
6. When `apps/visualizer` changes:
   - `cargo check -p unrust-it-visualizer --no-default-features --features render`
   - `cargo run -p unrust-it-visualizer -- --export-json target/ci_smoke.json --export-html target/ci_smoke.html`
