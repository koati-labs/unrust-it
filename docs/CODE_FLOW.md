# `unrust-it` Code Map & Execution Flows

This reference maps every file in the workspace and walks through the five primary runtime data & execution paths from API boundary down to SIMD / WGSL / QP math.

---

## 1. Repository & Module Inventory

### 1.1 `crates/unrust-it` (Core Kernel)

| File | Responsibility & Key Types | Thread Safety / Hot-Path Notes |
| :--- | :--- | :--- |
| [`src/lib.rs`](../crates/unrust-it/src/lib.rs) | Crate documentation, module tree, public re-exports, doc quick-start | Pure Rust; `gpu` feature on by default |
| [`src/robot.rs`](../crates/unrust-it/src/robot.rs) | IDs (`RobotId`, `LinkId`, `JointId`, `FrameId`, `ObstacleId`, `PayloadId`), `JointType`, `JointSpec`, `LinkSpec`, `FrameGraph`, `PlanningGroup`, `MultiRobotModel`, `Robot`, `KinodynamicLimits` | Immutable `Send + Sync` after construction; stores ancestor DOF bitmasks (`Vec<u64>`) & lever-arm bounds $L_{i,k}$ |
| [`src/kinematics.rs`](../crates/unrust-it/src/kinematics.rs) | `TransformBuffer`, `MultiRobotModel::{forward_kinematics, geometric_jacobian, compute_point_and_angular_jacobian_on_link, accumulate_point_jacobian_projection, solve_ik_dls}` | Pre-allocated per-thread `TransformBuffer`; zero-alloc FK & screw projection |
| [`src/collision.rs`](../crates/unrust-it/src/collision.rs) | `GeometryTier`, `LinkGeometry`, `WorldSphereSoA`, `LinkCapsule`, `AttachedPayload`, `AllowedCollisionMatrix`, `CollisionEnvironment`, `CollisionWorkspace`, `SignedDistanceWitness` | Hardware-`CTZ` bitset ACM, `parry3d` BVH broad-phase, zero-clone obstacle contact (`closest_shapes_to_single_witness`), `f64x4` SIMD SSV spheres, Lipschitz `is_segment_collision_free` |
| [`src/manifold.rs`](../crates/unrust-it/src/manifold.rs) | `ConstraintManifold`, `ClosedChainGraspConstraint` | Evaluates holonomic loop closure $F(q) = \mathbf{0}$, $m \times n_v$ Jacobian, and `integrate_velocity` Newton-Raphson projection |
| [`src/trajectory.rs`](../crates/unrust-it/src/trajectory.rs) | `TrajectorySample`, `CubicSplinePath`, `ToppraTrajectory`, `JerkLimitedTrajectory` | $C^2$ cubic splines + velocity/accel/jerk-bounded time parameterization with `SO(2)` unwrapping (`from_waypoints_on_model`, `from_boundary_on_model`) |
| [`src/control.rs`](../crates/unrust-it/src/control.rs) | `ServoTarget`, `ReactiveServoConfig`, `ReactiveServoController::step` | 1 kHz priority-weighted differential IK + closed-chain stabilization + tangential curl + bounded CBF rows + Dykstra QP-CBF with hard Ackermann steering curvature bounds |
| [`src/planner.rs`](../crates/unrust-it/src/planner.rs) | `Target`, `PathPlanner`, `RrtPlanner`, `ApproachTarget`, `CoarsePlannerMode`, `TwoStagePlanConfig`, `TwoStageApproachPlanner` | Flat-arena bidirectional RRT-Connect + shortcutting, and Stage-1/Stage-2 close-proximity planner over `nq`/`nv` |
| [`src/scene.rs`](../crates/unrust-it/src/scene.rs) | `WorldScene`, `ObstacleHandle`, `ObstacleOptions`, `EsdfConfig`, `SceneError` | Unified owner keeping `MultiRobotModel`, `CollisionEnvironment` BVH/rules, and dirty-region `EsdfGridF32` synchronized |
| [`src/pipeline.rs`](../crates/unrust-it/src/pipeline.rs) | `TripleBuffer`, `SyncPipeline`, `SplitPipeline`, `RtPipelineHandle`, `PlannerHandle`, stage traits & built-ins | Deterministic single-thread runner and cache-padded wait-free 1 kHz RT + background planner split with orientation tolerances |
| [`src/batch.rs`](../crates/unrust-it/src/batch.rs) | `FlatRobotModelF32`, `EsdfGridF32` (`sample_distance`), `BatchRolloutBackend`, `CpuSimdBatchBackend`, `WgpuBatchBackend`, `GpuRobotContext`, `ResidentGpuBatchBackend`, `BatchIkSolver`, `BatchMppiOptimizer` | Fused `SmallVec` + generic `BatchReal` (`f32`/`f32x8`) + `rayon`, generation-stamped resident GPU buffers with single-encoder staging readback |
| [`src/rollout.wgsl`](../crates/unrust-it/src/rollout.wgsl) | Compute shaders `fk_main` and `collision_main` (`@workgroup_size(64)`) | WebGPU-portable: $\le 8$ storage buffers, `var<workgroup> wg_joints` shared topology, `128`-link arrays |

### 1.2 `crates/unrust-it-urdf` (URDF & SRDF Loader)

| File | Responsibility & Key Types |
| :--- | :--- |
| [`src/lib.rs`](../crates/unrust-it-urdf/src/lib.rs) | `load_urdf_str`, `load_urdf_file`, `add_urdf_to_scene`, `add_urdf_file_to_scene`, `apply_srdf_str`, `apply_srdf_file`, `UrdfRobotHandle`, `SrdfData`, `UrdfError`, and `presets::{ARM_4DOF_URDF, ARM_4DOF_SRDF, ARM_6DOF_URDF, ARM_6DOF_SRDF}` |
| [`tests/three_arm_proximity.rs`](../crates/unrust-it-urdf/tests/three_arm_proximity.rs) | End-to-end 3-arm close-proximity convergence & deadlock-free crossing integration tests |

### 1.3 `crates/unrust-it-io` (Declarative World & Trajectory I/O)

| File | Responsibility & Key Types |
| :--- | :--- |
| [`src/error.rs`](../crates/unrust-it-io/src/error.rs) | Unified `IoError` (I/O, TOML/JSON parse, schema version, validation, unknown robot/obstacle/frame/link/group, DOF mismatch) |
| [`src/pose.rs`](../crates/unrust-it-io/src/pose.rs) | `FileFormat`, `PoseSpec` (`xyz`/`rpy`), and `ShapeSpec` (`Box`, `Sphere`, `Cylinder`, `Capsule`, `SegmentCapsule`) |
| [`src/world.rs`](../crates/unrust-it-io/src/world.rs) | `WorldSpec` (TOML/JSON + relative URDF/SRDF path resolution) -> `WorldSpec::compile()` -> `CompiledWorld` (`WorldScene`) |
| [`src/trajectory_io.rs`](../crates/unrust-it-io/src/trajectory_io.rs) | `TrajectorySetSpec`, `RobotTrajectoriesSpec`, `TrajectorySpec`, `TrajectoryFrameSpec`, `SubframeSpec`, `ReferenceFrame`, `SubframeRole`, `resolve_trajectory_set`, and `resolve_trajectory_set_with_model` |

### 1.4 `crates/unrust-it-perception` (Sensors, Calibration & Dynamic Perception)

| File | Responsibility & Key Types |
| :--- | :--- |
| [`src/error.rs`](../crates/unrust-it-perception/src/error.rs) | `PerceptionError` (I/O, TOML/JSON/XML parse, validation, unknown Eye-to-Hand frame / Eye-in-Hand link) |
| [`src/intrinsics.rs`](../crates/unrust-it-perception/src/intrinsics.rs) | `CameraModel` (`Pinhole`, `BrownConrady`, `KannalaBrandt`), `CameraIntrinsics` (`project`/`unproject_ray`), `LidarIntrinsics`, `RadarIntrinsics`, `SensorIntrinsics` |
| [`src/ray_lut.rs`](../crates/unrust-it-perception/src/ray_lut.rs) | Load-time `wide::f32x8`-padded SoA `RayLutF32` (`from_camera`, `from_camera_decimated`, `from_lidar`, `project_f32x8`) |
| [`src/calibration.rs`](../crates/unrust-it-perception/src/calibration.rs) | `CalibrationBundle` (TOML, JSON, OpenCV XML), `SensorMount` (`EyeToHand`, `EyeInHand`), `MountedSensorRig`, `MountedSensor::linear_velocity_world(_with_scratch)` |
| [`src/observation.rs`](../crates/unrust-it-perception/src/observation.rs) | Zero-copy `SensorObservation<'a>` (`DepthU16`, `DepthF32`, `OrganizedCloud`, `LidarScan`, `RadarFrame`, `CompensatedRadarDetection`) |
| [`src/history.rs`](../crates/unrust-it-perception/src/history.rs) | 256-slot 1 kHz `JointStateHistory`, `EgoMotionScratch`, `deskew_lidar_scan_into`, and `compensate_radar_frame_into` |
| [`src/self_filter.rs`](../crates/unrust-it-perception/src/self_filter.rs) | 3-stage branchless `wide::f32x8` SIMD `RobotSelfFilter`, `FilteredCloudSoA`, and `PointTag::{Invalid, ObstacleHit, FreeOnlyHitRobot}` |
| [`src/voxel_grid.rs`](../crates/unrust-it-perception/src/voxel_grid.rs) | 30 Hz `DynamicVoxelGrid` (relative `f64` epoch timestamps, ray-AABB slab DDA, stack-first zero-alloc parallel 3D EDT with `dirty` tracking) |
| [`src/tracker.rs`](../crates/unrust-it-perception/src/tracker.rs) | Zero-alloc $O(N)$ spatial-hash `RoiClusterScratch`, `RoiCluster`, `MultiTargetCvEkf`, Doppler-gated `TrackedObstacleSnapshot` |
| [`src/fusion.rs`](../crates/unrust-it-perception/src/fusion.rs) | `WorldFusionEngine` composing static+dynamic ESDFs and syncing tracks via `scene.batch_update` with `scene_sync_epsilon` |

### 1.4b `crates/unrust-it-bridge` (ROS 2 / Zenoh Middleware Adapter)

| File | Responsibility & Key Types |
| :--- | :--- |
| [`src/lib.rs`](../crates/unrust-it-bridge/src/lib.rs) | `TopicMap`, `TransportBackend`, `LoopbackTransport`, `BridgePerceptionIngest`, `BridgeCommandSink` (borrowed `JointStateMsgRef` serializer), and lock-free SPSC ring `RtBridgeCommandSink` + `BridgePublisherHandle` |

### 1.4c `crates/unrust-it-ffi` (C ABI & Python Wrapper)

| File | Responsibility & Key Types |
| :--- | :--- |
| [`src/lib.rs`](../crates/unrust-it-ffi/src/lib.rs) | Panic-safe `extern "C"` C99/C++17 API (`unrust_context_create`, `unrust_servo_step_joint_ref`, `unrust_solve_ik_ee`, `unrust_add_sphere_obstacle`) matching [`include/unrust_it.h`](../crates/unrust-it-ffi/include/unrust_it.h) |
| [`python/unrust_it.py`](../crates/unrust-it-ffi/python/unrust_it.py) | `ctypes` bindings (`UnrustContext`, `solve_ik_ee`, `servo_step_joint_ref`) with Python-side length/domain checks |

### 1.5 `apps/visualizer` (Desktop Studio & Headless Exporter)

| File | Responsibility |
| :--- | :--- |
| [`src/main.rs`](../apps/visualizer/src/main.rs) | CLI argument router (`--export-html`, `--export-json`, `--serve` headless vs `gui::run_gui()`) |
| [`src/lib.rs`](../apps/visualizer/src/lib.rs) | Legacy 3-scenario generator (`VisualizerScenario`), JSON serializer, and standalone HTML/Canvas renderer |
| [`src/scene/spec.rs`](../apps/visualizer/src/scene/spec.rs) | Declarative `WorkcellSpec`, `ArmSpec`, `ToolPreset`, `CustomToolSpec`, `ObstacleSpec`, `CollisionRulesSpec`, `EsdfSpec`, `PlannerSpec`, `DirtyFlags` |
| [`src/scene/compile.rs`](../apps/visualizer/src/scene/compile.rs) | Compiles `WorkcellSpec` -> `BuiltWorkcell` (`MultiRobotModel`, `CollisionEnvironment`, `FlatRobotModelF32`, carved `EsdfGridF32`) |
| [`src/scene/presets.rs`](../apps/visualizer/src/scene/presets.rs) | 5 built-in N-arm preset scenarios (`PresetId`) |
| [`src/scene/eval.rs`](../apps/visualizer/src/scene/eval.rs) | Cached planner execution (`GpuPlannerCache`, `run_planner_sync_cached` -> `PlaybackTrajectory`) and zero-churn `evaluate_frame_snapshot_into` |
| [`src/scene/io_bridge.rs`](../apps/visualizer/src/scene/io_bridge.rs) | Bidirectional `WorkcellSpec <-> WorldSpec`, `resolve_trajectory_set_for_workcell`, `build_imported_frame_markers`, `sample_trajectory_set_for_workcell`, and masked IK + QP-CBF `evaluate_imported_trajectory_set` |
| [`src/worker.rs`](../apps/visualizer/src/worker.rs) | Background `PlannerWorker` thread with atomic latest-generation coalescing, cancellation, and persisted `GpuPlannerCache` |
| [`src/plots.rs`](../apps/visualizer/src/plots.rs) | CPU RGBA8 time-series chart rasterizers (`min clearance`, `tool clearance`, `pose error`, `joint velocities`) |
| [`src/render/mod.rs`](../apps/visualizer/src/render/mod.rs) | Pure-`wgpu 30` `SceneRenderer` (4x MSAA, depth pass, dirty-tracked `CameraUniform`, static CAD mesh buffer cache, `solid.wgsl`, `lines.wgsl`, `esdf_slice.wgsl`) |
| [`src/render/extract.rs`](../apps/visualizer/src/render/extract.rs) | In-place `extract_render_scene_with_highlights_into`, cached CAD tessellation (`CustomMeshDraw`), `pick_entity_along_ray`, `SceneHighlights`, and ESDF 2D slices |
| [`src/render/camera.rs`](../apps/visualizer/src/render/camera.rs) & [`meshes.rs`](../apps/visualizer/src/render/meshes.rs) | Z-up `OrbitCamera` (`screen_ray` + view/proj) and unit sphere/box/cylinder/capsule/cone/rod meshes |
| [`src/render/offscreen.rs`](../apps/visualizer/src/render/offscreen.rs) | `OffscreenViewport` rendering `wgpu 30` scenes to RGBA8 buffers for headless CI tests |
| [`src/gui/viewport.rs`](../apps/visualizer/src/gui/viewport.rs) | `GpuViewportBridge`: zero-copy `egui-wgpu 0.37` (`Rgba8Unorm` `register_native_texture` / `update_egui_texture_from_wgpu_texture`) presentation bridge |
| [`src/gui/state.rs`](../apps/visualizer/src/gui/state.rs) | Direct-ownership `StudioState` with in-place `FrameSnapshot`/`RenderSceneData` reuse, integer-keyed ACM live-distance lookups, `PlannerWorker`, debounced replanning, and 3D ray picking |
| [`src/gui/panels/`](../apps/visualizer/src/gui/panels/mod.rs) & [`src/gui/mod.rs`](../apps/visualizer/src/gui/mod.rs) | `eframe::App` shell (`top_toolbar`, `scene_panel`, `viewport_panel`, `acm_panel`, `planner_panel`, `timeline_dock` with `egui_plot 0.38`) |

---

## 2. Execution Flow Traces

### Flow 1 — Workcell Construction & Model Compilation

```mermaid
flowchart LR
    URDF["URDF XML<br/>(per arm i)"] -->|add_urdf_to_scene| MRM["MultiRobotModel<br/>Links, Joints, FrameGraph<br/>Ancestor Bitmasks & L(i,k)"]
    SRDF["SRDF XML<br/>(per arm i)"] -->|apply_srdf_str| ACM["AllowedCollisionMatrix<br/>DisabledAdjacent / Default / Groups"]
    Tools["AttachedPayload<br/>+ touch_links + TCP Frame"] -->|attach_payload| ENV["CollisionEnvironment<br/>Tier-1 SSV + Tier-2 Convex BVH<br/>PayloadPairRules"]
    Obs["Static/Dynamic Obstacles<br/>& Workpieces"] -->|add_obstacle / carve| ENV
    MRM --> FRM["FlatRobotModelF32::compile<br/>64B FlatJointF32 + Spheres + Pairs"]
    ENV --> FRM
    ENV -->|carve_collision_environment| ESDF["EsdfGridF32<br/>3D signed distances"]
    FRM --> GPU["GpuRobotContext::new<br/>Resident wgpu Storage Buffers"]
    ESDF --> GPU
```

**Step-by-step code path**:
1. `add_urdf_to_scene()` parses XML with `roxmltree`, verifies tree connectivity, inserts `prefix`-namespaced links/joints into `MultiRobotModel` in topological order via `add_link_and_joint()`, and converts every `<collision>` primitive (box, sphere, Y/Z-aligned cylinder, capsule) into both Tier-1 `BoundingSphere`/`LinkCapsule` and Tier-2 `parry3d` `SharedShape` inside `CollisionEnvironment`.
2. Inside `MultiRobotModel::add_link_and_joint()`, ancestor bitmasks (`ancestor_dofs`) and conservative Lipschitz lever-arm bounds $L_{i,k}$ (used later by `max_link_displacement` during segment checking) are recomputed across topological descendants.
3. `apply_srdf_str()` merges adjacent and explicitly `<disable_collisions>` pairs into `AllowedCollisionMatrix`, stores `<group_state>` presets, and registers named `PlanningGroup`s.
4. Callers attach compound end-of-arm tools with `env.attach_payload(...)` (setting `touch_links` so the wrist links carrying the gripper are exempt from tool-self checks), add fixed TCP frames (`model.add_fixed_frame`), and configure `set_payload_pair_margin` / `set_payload_obstacle_margin`.
5. For `f32` batch evaluation, `FlatRobotModelF32::compile(&model, &env)` packs topological joints into C-ABI `FlatJointF32`, converts active convex/payload geometries into `FlatLinkSphereF32` (marking payloads with `SPHERE_FLAG_PAYLOAD`), and compiles active link/payload/self pairs into `FlatSpherePairF32`. `EsdfGridF32::carve_collision_environment(&env)` populates the voxel grid. Optionally, `GpuRobotContext::new(...)` uploads these once into persistent GPU buffers.

---

### Flow 2 — Two-Stage Close-Proximity Planning (`TwoStageApproachPlanner`)

```mermaid
flowchart TB
    Start["Inputs: ApproachTarget per arm<br/>(final pose + standoff_local or pre_approach_pose)"]
    Pre["Resolve Stage-1 Pre-Approach Targets<br/>approach.resolved_pre_approach_pose()"]
    IK["1. BatchIkSolver::solve_collision_free<br/>Multi-seed DLS IK over Tier-1 + ESDF -> q_pre"]
    Coarse["2. Stage-1 Coarse Trajectory<br/>MPPI (BatchMppiOptimizer) or RRT-Connect (RrtPlanner)<br/>on Tier-1 SSV & EsdfGridF32"]
    Stage2["3. Stage-2 Fine Refinement Loop (dt = 1/50..1 kHz)<br/>ReactiveServoController::step()<br/>GeometryTier::Convex + Per-Pair Margins + Priority QP-CBF + Tangential Curl"]
    Post["CubicSplinePath::from_waypoints -> ToppraTrajectory<br/>(or time-stamped Stage-1 + Stage-2 frames)"]

    Start --> Pre --> IK --> Coarse --> Stage2 --> Post
```

**Why Two Stages?**
- **Stage 1 (Global Coarse)**: Works rapidly in Tier-1 `f32` space (`BatchIkSolver` 32 seeds + `BatchMppiOptimizer` or `RrtPlanner`) to route $K$ arms from arbitrary initial configurations around large obstacles to safe standoff poses (~20–60 mm short of contact), breaking coarse spatial obstructions.
- **Stage 2 (Exact Millimeter Convergence)**: Hands `q_pre` into `ReactiveServoController::step()` using exact Tier-2 `GeometryTier::Convex` GJK/EPA witnesses (`query_signed_distances`) and per-pair custom rules (e.g., relaxing `tool ↔ workpiece` to `3 mm` while enforcing `40 mm` between arm bodies and `4 mm` between moving tools).

---

### Flow 3 — 1 kHz Reactive Servo Tick (`ReactiveServoController::step`)

Inside [`crates/unrust-it/src/control.rs`](../crates/unrust-it/src/control.rs):
1. **Forward Kinematics**: Calls `model.forward_kinematics(q_current, &mut self.workspace.transforms)` (zero-alloc into internal scratchpad).
2. **Exact Signed-Distance Query**: Calls `env.query_signed_distances(model, q_current, max_activation, GeometryTier::Convex, &mut self.workspace, &mut self.witnesses)`:
   - Updates per-link `Aabb`s, payload poses/AABBs, and checks inter-arm, active self, link-obstacle, payload-payload, payload-link (respecting `touch_links`), and payload-obstacle pairs within per-pair activation distances.
   - Emits `SignedDistanceWitness { pair, signed_distance, witness_a_world, witness_b_world, normal_world }`.
3. **Priority-Weighted Nominal Task Velocity**:
   - Populates `self.inv_dof_weights` inversely proportional to `config.arm_priorities[robot_id]` (lower priority arms yield more readily).
   - Evaluates pose/position/twist errors for each `ServoTarget`, computes the $6 \times N_{\text{dof}}$ `geometric_jacobian`, and solves priority-weighted Damped Least Squares ($\dot{\mathbf{q}}_{\text{nom}}$).
4. **Closed-Chain Manifold Stabilization** (if `manifold: Some(m)`):
   - Evaluates $F(q)$ and $J_F(q)$ and projects/adds Baumgarte stabilization $\dot{\mathbf{q}}_{\text{nom}} \leftarrow \dot{\mathbf{q}}_{\text{nom}} - k_c J_F^\# F(q)$ while remaining consistent with constraint nullspace.
5. **CBF Half-Space Assembly**:
   - For every witness within its effective activation distance `d_act`:
     - Calls `witness.compute_distance_jacobian(model, &self.workspace.transforms, &mut self.j_dist_row)`, which calls `MultiRobotModel::accumulate_point_jacobian_projection` using only precomputed joint screw axes (zero matrix allocations).
     - Enforces the linear CBF inequality $J_{\text{dist}}\,\dot{\mathbf{q}} \ge -\gamma\,(d - d_{\text{margin}})$ (with $d_{\text{margin}}$ looked up from `env.effective_pair_margin`).
     - When `tangential_curl_gain > 0`, adds a deterministic cross-product swirl component perpendicular to `normal_world` (scaled cleanly to priority) to break symmetric head-on deadlocks.
6. **Velocity-Damper Joint Bounds & Dykstra QP Projection**:
   - Clamps box bounds `[lb[k], ub[k]]` from `KinodynamicLimits` + position proximity dampers near joint limits.
   - Runs iterative Dykstra half-space projection over the CBF rows + box bounds under the weighted metric $W = \text{diag}(1 / \text{inv\_dof\_weights})$ to emit `out_dq_cmd`.

---

### Flow 4 — Batched `f32` Rollout Pipeline (CPU SIMD & WGSL)

```mermaid
flowchart LR
    Q["q_batch: f32[B * dof]"] --> FK["FK Stage<br/>CpuSimdBatchBackend (wide::f32x8 + rayon)<br/>or rollout.wgsl :: fk_main"]
    FK --> WS["out_world_spheres: vec4[B * num_spheres]<br/>+ out_ee_poses: f32[B * num_ees * 7]"]
    WS --> COL["Collision Stage<br/>CpuSimdBatchBackend or rollout.wgsl :: collision_main"]
    ESDF["EsdfGridF32 (trilinear voxel distances)"] --> COL
    PAIRS["FlatSpherePairF32 (self / inter-arm / tool pairs)"] --> COL
    COL --> COST["out_costs: f32[B]"]
    COST --> MPPI["BatchMppiOptimizer::optimize(_with_trace)<br/>Pose Cost + Smoothness + Collision -> Softmax Update"]
```

- **SIMD Path (`CpuSimdBatchBackend`)**: Evaluates `8`-state chunks in parallel via `rayon` using stack `SmallVec` + generic `BatchReal` (`f32`/`f32x8`) math (`fk_links_generic`), fusing sphere transforms and `EsdfGridF32::sample_distance` inside `collision_cost_batch_f32` without heap-allocating `world_spheres` or `ee_poses`.
- **GPU Path (`WgpuBatchBackend` / `GpuRobotContext`)**: Cooperatively caches topology into `var<workgroup> wg_joints: array<FlatJoint, 128>` in `fk_main`, dispatches `collision_main` (`@workgroup_size(64)` across $\le 8$ bindings), and coalesces staging readbacks into a single `CommandEncoder` mapped via atomic `Thread::unpark`.

---

### Flow 5 — Desktop Engineering Studio Loop (`apps/visualizer`)

```mermaid
sequenceDiagram
    participant UI as egui 0.37 UI Panels
    participant ST as StudioState
    participant WRK as PlannerWorker (BG Thread)
    participant GPU as GpuViewportBridge (wgpu 30)

    UI->>ST: Mutate WorkcellSpec + schedule_debounced(85 ms)
    ST->>WRK: Submit WorkerCommand (gen = N)
    WRK->>WRK: Coalesce stale gens -> WorkcellSpec::compile() -> run_planner_sync_cached()
    WRK-->>UI: ctx.request_repaint() -> drain_worker_events()
    ST->>ST: evaluate_frame_snapshot_into() -> extract_render_scene_with_highlights_into()
    UI->>GPU: GpuViewportBridge::ensure_rendered() (when viewport_dirty)
    GPU->>GPU: 4x MSAA Render -> resident Rgba8Unorm Texture (register/update native texture)
    GPU-->>UI: ui.painter().image(TextureId) + interactive egui_plot charts
```

1. Immediate-mode UI panels (`top_toolbar`, `scene_panel`, `acm_panel`, `planner_panel`) mutate `StudioState.spec` directly and bump an atomic generation counter on `PlannerWorker`.
2. Rapid slider drags debounce at `85 ms`; the background thread drops any superseded generation before executing expensive `BuiltWorkcell` compilation or planning.
3. On completion (`WorkerEvent::PlanReady`), `StudioState` updates `trajectory`, updates `RenderSceneData` in place via `evaluate_frame_snapshot_into` + `extract_render_scene_with_highlights_into`, and sets `viewport_dirty = true` while `timeline_dock` renders 4 interactive `egui_plot 0.38` charts. `SceneRenderer` caches static CAD mesh geometry hashes and dirty-checks `CameraUniform`.
4. Double-clicking in `viewport_panel` invokes `StudioState::pick_ray(nx, ny)`, raycasting against live poses and synchronizing Scene Tree selection and obstacle/tool inspectors. Clicking any ACM cell calls `StudioState::select_acm_pair()` + `refresh_pose_and_scene()` to highlight the pair in 3D with a cyan witness rod.

---

### Flow 6 — Declarative World & Trajectory Import (`crates/unrust-it-io` -> Studio)

1. **World Open/Save (`File ▾`)**: `WorldSpec::load_file(path)` parses `.toml` or `.json` and records `base_dir` so relative URDF/SRDF file paths resolve cleanly in `WorldSpec::compile()` (core `unrust-it-io` runtime) or `world_spec_to_workcell_spec()` (`apps/visualizer` Studio).
2. **Trajectory Import (`Import Trajectories`)**: `TrajectorySetSpec::load_file(path)` parses multi-robot ordered trajectories with `frames` and nested `subframes`. `resolve_trajectory_set_for_workcell()` delegates to `resolve_trajectory_set_with_model()` to evaluate `ReferenceFrame::{World, RobotBase, ModelFrame, Workpiece}` transforms, TCP inheritance, and `time_offset_s < 0` (pre-parent) vs `time_offset_s >= 0` (post-parent) ordering.
3. **3D Preview & Masked IK + QP-CBF Evaluation**: `build_imported_frame_markers()` populates `SceneHighlights.imported_frames` (rendering axis triads, role-colored spheres, parent-child connectors, and sequence polylines in `extract.rs`). `evaluate_imported_trajectory_set()` solves per-robot masked subgroup IK (`BatchIkSolver::solve_collision_free_masked` with DLS fallback) over executable waypoints, interpolates smooth reference trajectories, and optionally runs `ReactiveServoController::step_joint_reference()` before producing `PlaybackTrajectory` for playback and clearance plotting.

---

### Flow 7 — Composable Dual-Rate Pipeline (`SyncPipeline` & `SplitPipeline`)

```mermaid
flowchart LR
    BG["Background Thread (1–50 Hz)<br/>PerceptionIngest -> LookaheadTrajectoryMonitor<br/>-> GlobalPlannerStage -> ToppraParameterizerStage"] -->|Wait-Free TripleBufferPacket| RT["1 kHz Hard-RT Thread (RtPipelineHandle::tick)<br/>ActiveTrajectory::sample_into -> CbfSafetyFilter<br/>-> CommandSink (0 Heap Allocs)"]
    RT -->|Wait-Free TripleBufferTelemetry| BG
```

1. **Background Cycle (Planner Thread or Synchronous Step)**: Runs `PerceptionIngest::ingest(&mut scene, time_s)` and checks `TrajectoryMonitor::check_horizon` over `[world_time_s, world_time_s + lookahead_s]` in `GeometryTier::Convex`.
2. **Invalidation & Replan**: Whenever no trajectory exists or `HorizonStatus::Invalidated` fires (e.g., an obstacle added via `PlannerHandle::mutate_scene` or perception blocks the lookahead corridor), `GlobalPlannerStage::plan_waypoints` + `TimeParameterizerStage::parameterize` generate a collision-free `ActiveTrajectory` starting at the latest RT state and publish `(ActiveTrajectory, CollisionEnvironment)` atomically into `TripleBufferProducer<RtControlPacket>`.
3. **1 kHz Hard-RT Tick (`RtPipelineHandle::tick`)**: Swaps the cache-padded `TripleBufferConsumer` with an atomic `u8` operation (zero allocations, zero drops), evaluates `sample_into`, normalizes and converts $\dot{q}_{\text{ref}}$ via `qdot_to_velocity`, runs `ReactiveSafetyFilter::filter` (`ReactiveServoController::step_joint_reference`), calls `CommandSink::send_command`, integrates optional plant state via `integrate_velocity`, and writes `RtTelemetrySnapshot` back in place via `copy_from_slice`.
