# `unrust-it` Principal Engineering Audit Report

> **Audit Date**: 2026-12-06  
> **Scope**: Full-repository source audit across `crates/unrust-it`, `crates/unrust-it-urdf`, `crates/unrust-it-io`, `crates/unrust-it-perception`, `crates/unrust-it-ffi`, `crates/unrust-it-bridge`, and `apps/visualizer`, cross-checked against [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) and [`docs/CODE_FLOW.md`](CODE_FLOW.md).

---

## 1. Executive Summary

### Overall Architectural Health
`unrust-it` has a strong clean-sheet core in [`crates/unrust-it/src/robot.rs`](../crates/unrust-it/src/robot.rs), [`crates/unrust-it/src/kinematics.rs`](../crates/unrust-it/src/kinematics.rs), and the hardware-`CTZ` bitset `AllowedCollisionMatrix` in [`crates/unrust-it/src/collision.rs`](../crates/unrust-it/src/collision.rs) (`cargo clippy --workspace --all-targets -- -D warnings` passes with zero warnings). However, outside `robot.rs` and `kinematics.rs`, the workspace exhibits **three systemic engineering defects**:

1. **Incomplete `nq` vs. `nv` & Lie-group migration**: `MultiRobotModel` separates `nq()` and `nv()` (`q_index` vs. `v_index`) for `Planar { Holonomic, DiffDrive, Ackermann }` (`nq = 3, nv = 2..3`) and `Floating` (`nq = 7, nv = 6`), yet `manifold.rs`, `control.rs`, `pipeline.rs`, `planner.rs`, `trajectory.rs`, `unrust-it-perception`, `unrust-it-urdf`, and `apps/visualizer` still assume `dof == nq == nv` and apply Euclidean `q + dq * dt` integration. Any mobile-base (`DiffDrive`/`Ackermann`) or floating-base robot triggers out-of-bounds panics, immediate `WrongDof` / `InvalidJacobianShape` errors, or corrupted unit quaternions.
2. **Broken "zero-alloc" & GPU/SIMD discipline**: Several documented zero-allocation invariants in [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`CODE_FLOW.md`](CODE_FLOW.md) are violated in code—including thousands of heap `Vec` allocations inside `rayon` SIMD chunks (`fk_8_wide`) and Felzenszwalb EDT (`compute_dynamic_esdf_into`), per-call `wgpu` staging channel/closure allocations even on the resident GPU backend, per-frame CAD mesh re-tessellation in `apps/visualizer`, and `Mutex` + JSON heap allocations in `BridgeCommandSink` on the 1 kHz callback path.
3. **Split-brain duplication across scene, IO, and kinematics**: `apps/visualizer` maintains a parallel declarative schema (`WorkcellSpec` / `BuiltWorkcell`) alongside `unrust-it-io` (`WorldSpec` / `WorldScene`) bridged by a lossy 967-line adapter ([`apps/visualizer/src/scene/io_bridge.rs`](../apps/visualizer/src/scene/io_bridge.rs)), while forward kinematics and quaternion transforms are hand-implemented four separate times (`f64`, `f32x8` SIMD, `f32` scalar, and WGSL) with divergent edge-case behavior.

### Verdict on Real-Time (1 kHz) & Zero-Allocation Claims
**Partially met on narrow happy paths; violated in realistic deployments.**  
A pre-warmed `ReactiveServoController::step_joint_reference` on a fixed-topology 1-DOF-joint serial arm (`nq == nv`) with `<= 64` active collision witnesses and non-penetrating primitives avoids `malloc` (except for atomic `Arc` refcount churn on every BVH obstacle candidate). Zero-alloc **fails** on the 1 kHz path whenever:
- A tool/payload is attached or detached (`CollisionWorkspace` reallocates 3 `Vec`s on the RT thread),
- Active witness pairs exceed 64 (`ReactiveServoController` grows 5 `Vec`s on the RT thread),
- A `ConstraintManifold` with `constraint_dim() != 6` is passed (`DVector`/`DMatrix` heap reallocation),
- `ConvexPolyhedron` links penetrate obstacles (`parry3d` EPA allocates `BinaryHeap`/`Vec` on the heap),
- `BridgeCommandSink` is wired as the `CommandSink` (`Vec::clone`, `serde_json::to_vec`, `Mutex`), or
- Any `nq != nv` robot is stepped (panics in `manifold.rs` or errors out in `pipeline.rs`).

Furthermore, [`crates/unrust-it/tests/zero_alloc_rt.rs`](../crates/unrust-it/tests/zero_alloc_rt.rs) masks regressions because `CountingAlloc::dealloc` does not count frees, `COUNTING` is `thread_local!`, warmup ticks absorb lazy resizes, and tests cover only 2 static obstacles with `nq == nv == 6`.

### Top 5 Highest-Leverage Issues
1. **Systemic `nq != nv` OOB panics, `WrongDof` failures, and missing Ackermann QP constraints** across `manifold.rs`, `control.rs`, `pipeline.rs`, `planner.rs`, `perception`, and `visualizer` (**C-1, C-2, H-1, H-2**).
2. **Lipschitz continuous-collision lever-arm underestimation (`6x–8x`)** due to `MultiRobotModel::add_serial_arm` / `set_link_geometry` desynchronizing `link.bounding_radius` from attached `LinkGeometry` (**C-4**).
3. **Python/C FFI unvalidated slice lengths & NaN bypasses** causing out-of-bounds heap reads across `extern "C"` (**C-3**).
4. **Resident GPU & Perception silent corruption**: `ResidentGpuBatchBackend` silently ignores updated ESDFs and modified sphere radii/margins (**C-5**); `DynamicVoxelGrid` truncates `f64` timestamps to `f32` (`128 s` ULP at Unix epoch) and fails DDA ray clearing from external Eye-to-Hand cameras (**C-6**).
5. **Hot-path heap churn** in `CpuSimdBatchBackend::fk_8_wide` (3 `Vec`s per 8-wide chunk), `DynamicVoxelGrid::compute_dynamic_esdf_into` (`> 7,400` `Vec`s per 30 Hz tick), `sync_tracked_obstacles_to_scene` (up to 48 full BVH rebuilds per tick), and `apps/visualizer` per-frame CAD mesh re-tessellation (**H-4, H-5, H-6, H-9**).

> **Historical Baseline Note**: This audit captures the pre-Phase-6 codebase snapshot as of 2026-12-06. Milestones **6A–6C** have since remediated the critical and high-priority items tracked below; **Milestone 6D** (schema consolidation, module splits, and crate hygiene) remains pending.

### Phase 6 Remediation Status

| Finding IDs | Summary | Milestone | Status |
| :--- | :--- | :---: | :--- |
| **C-3..C-7, H-7, H-11** | FFI validation, Lipschitz CCD bounds, GPU generation stamps, `DynamicVoxelGrid` epoch/slab DDA/`NaN`, `BatchIkSolver` bounds, `RoiClusterScratch::clone`, cyclic URDF/glTF & SRDF multi-DOF | **6A** | ✅ Resolved & Verified |
| **C-1, C-2, H-1, H-2, H-8** | Full `nq`/`nv` separation (`PlanningGroup::v_indices`), Ackermann hard QP + post-box curvature clamp, priority DLS IK weights, `SO(2)`/`SE(3)` Lie-group trajectories, `LookaheadTrajectoryMonitor` orientation tolerance, worker heartbeat | **6B** | ✅ Resolved & Verified |
| **H-3..H-6, H-8 (pad), H-9, M-1 (quat), M-4, L-2** | Zero-clone obstacle contacts, bounded CBF rows, cache-padded `TripleBuffer`, `RtBridgeCommandSink` SPSC ring, `alloc`+`dealloc` tests, fused `SmallVec`+`BatchReal` SIMD (with `Floating` quat fix), single-encoder atomic GPU readbacks + `wg_joints` shared memory + `GpuPlannerCache`, stack-first zero-alloc `DynamicVoxelGrid` EDT + `dirty` flag, batched `sync_tracked_obstacles_to_scene` + `scene_sync_epsilon`, $O(N)$ spatial-hash clustering, visualizer snapshot/mesh/camera caching | **6C** | ✅ Resolved & Verified |
| **H-10, M-1 (margins/EE), M-2, M-3, M-5, L-1** | `StudioWorker` `CompileAndPlan` coalescing, `WorldSpec`/`WorkcellSpec` unification, `linalg.rs` consolidation, monolith splits, Joseph EKF, serde/legacy cleanup | **6D** | Pending |

---

## 2. Detailed Findings by Severity

### `[CRITICAL]`

#### C-1. Out-of-bounds panic and Jacobian column corruption in `ClosedChainGraspConstraint` when `nq != nv`
- **Locations**:
  - [`crates/unrust-it/src/manifold.rs:196-226`](../crates/unrust-it/src/manifold.rs#L196-L226) (`ClosedChainGraspConstraint::jacobian`)
  - [`crates/unrust-it/src/manifold.rs:39-93`](../crates/unrust-it/src/manifold.rs#L39-L93) (`ConstraintManifold::project`)
  - [`crates/unrust-it/src/control.rs:560-570`](../crates/unrust-it/src/control.rs#L560-L570) (`ReactiveServoController::step_internal`)
- **Mechanism**: `ClosedChainGraspConstraint::jacobian` sets `let dof = model.dof();` (`== model.nq()`) and loops `for q_idx in 0..dof`, passing `q_idx` into `model.point_screw_column(buf, link, &p, q_idx)` ([`kinematics.rs:257-273`](../crates/unrust-it/src/kinematics.rs#L257-L273)), which indexes `buf.v_screw_linear[v_idx]` (length `nv`) and `ancestor_v_mask[link * nv + v_idx]`, then writes `out_jacobian[(r, q_idx)]` (`6 x nv` in `control.rs:565`). Whenever `nq > nv` (`Planar { DiffDrive | Ackermann }` or `Floating`), `q_idx >= nv` **panics out-of-bounds** on the 1 kHz thread, and every joint after a `DiffDrive`/`Floating` joint reads the wrong screw column. Meanwhile, `ConstraintManifold::project` allocates `DVector::zeros(m)` and `DMatrix::zeros(m, dof)` every call and updates `q_inout[k] += dq[k]` directly (`nq != nv` dimension mismatch + unnormalized `Floating` quaternion).
- **Actionable Fix**: Loop `for v_idx in 0..model.nv()` in `ClosedChainGraspConstraint::jacobian`; size `ConstraintManifold::project` Jacobians to `(m, model.nv())`, pass a reusable `ManifoldScratch` struct, and replace Euclidean `q_inout[k] + dq[k]` with `model.integrate_velocity(&q_curr, dq.as_slice(), alpha, q_inout)`.

#### C-2. Systemic `nq` vs. `nv` mismatch breaks `SyncPipeline`, `SplitPipeline`, `TwoStageApproachPlanner`, `ReactiveServoConfig::with_planning_group`, `Perception`, and `Visualizer`
- **Locations**:
  - [`crates/unrust-it/src/pipeline.rs:1224-1241`](../crates/unrust-it/src/pipeline.rs#L1224-L1241), [`1442-1466`](../crates/unrust-it/src/pipeline.rs#L1442-L1466) (`SyncPipeline`)
  - [`crates/unrust-it/src/pipeline.rs:1592-1606`](../crates/unrust-it/src/pipeline.rs#L1592-L1606), [`1828-1832`](../crates/unrust-it/src/pipeline.rs#L1828-L1832), [`1915-1949`](../crates/unrust-it/src/pipeline.rs#L1915-L1949) (`SplitPipeline`, `RtPipelineHandle::tick`)
  - [`crates/unrust-it/src/control.rs:108-120`](../crates/unrust-it/src/control.rs#L108-L120) (`ReactiveServoConfig::with_planning_group`), [`184-194`](../crates/unrust-it/src/control.rs#L184-L194), [`335-343`](../crates/unrust-it/src/control.rs#L335-L343), [`436-455`](../crates/unrust-it/src/control.rs#L436-L455) (`ServoTarget::group_joint_reference`, `step_internal`)
  - [`crates/unrust-it/src/planner.rs:734`](../crates/unrust-it/src/planner.rs#L734), [`845-918`](../crates/unrust-it/src/planner.rs#L845-L918), [`964-1022`](../crates/unrust-it/src/planner.rs#L964-L1022) (`TwoStageApproachPlanner::plan_internal`)
  - [`crates/unrust-it-perception/src/calibration.rs:515-558`](../crates/unrust-it-perception/src/calibration.rs#L515-L558) (`MountedSensor::linear_velocity_world_with_scratch`), [`fusion.rs:45-49`](../crates/unrust-it-perception/src/fusion.rs#L45-L49) (`EgoMotionScratch`), [`self_filter.rs:174-214`](../crates/unrust-it-perception/src/self_filter.rs#L174-L214) (`RobotSelfFilter::update_robot_geometry`)
  - [`apps/visualizer/src/scene/eval.rs:394-419`](../apps/visualizer/src/scene/eval.rs#L394-L419), [`639-728`](../apps/visualizer/src/scene/eval.rs#L639-L728), [`apps/visualizer/src/scene/io_bridge.rs:680-715`](../apps/visualizer/src/scene/io_bridge.rs#L680-L715)
- **Mechanism**:
  1. `SyncPipeline` and `SplitPipeline` allocate `dq`, `dq_ref`, and `dq_cmd` with length `model.dof()` (`nq`), whereas `ReactiveServoController::step_internal` (`control.rs:324`) checks `dq_current.len() != nv`, returning `Err(RobotError::WrongDof)` on **every tick** for `DiffDrive`/`Ackermann`/`Floating` robots. Both pipelines also integrate via `self.q[d] + self.dq_cmd[d] * dt` instead of `model.integrate_velocity`, violating non-holonomic kinematics and quaternion unit norm.
  2. `ReactiveServoConfig::with_planning_group` constructs `active_dof_mask` of length `nq` indexed by `group.q_indices`, while `step_internal` (`control.rs:335`) rejects `mask.len() != nv`. Similarly, `ServoTarget::JointReference { q_indices: Some(indices) }` treats `q_indices` as velocity indices (`k >= nv` errors; misaligned joints write into wrong `dq_scratch` slots).
  3. `TwoStageApproachPlanner::plan_internal` sizes `dq_curr`, `dq_cmd`, and Stage-4 `j_mat` (`6 * n_targets x nq`) to `nq`, failing both `servo.step` and `model.geometric_jacobian` (`InvalidJacobianShape` at `kinematics.rs:227`).
  4. `EgoMotionScratch` allocates `jac_buf = DMatrix::zeros(6, nq)`, failing `geometric_jacobian` whenever an Eye-in-Hand sensor is mounted on a mobile manipulator (`nq != nv`).
  5. `io_bridge.rs:693-715` catches `Err` from `servo.step_joint_reference`, **silently copies unfiltered `q_ref`**, and still labels the trajectory `"Imported + QP-CBF"` (`io_bridge.rs:748`).
- **Actionable Fix**: Add `pub v_indices: Vec<usize>` to `PlanningGroup` (`robot.rs:247`) and a `model.configuration_difference(q_from, q_to, dt, out_v)` Lie-algebra tangent helper (`SE(2)`/`SE(3)`/`SO(2)` aware). Size all velocity vectors, masks, and Jacobian column counts across `pipeline.rs`, `planner.rs`, `control.rs`, `perception`, and `visualizer` to `model.nv()`, integrate exclusively via `model.integrate_velocity`, and propagate `servo.step_joint_reference` errors in `io_bridge.rs`.

#### C-3. Heap buffer over-read UB and NaN/zero-norm bypasses across C/Python FFI
- **Locations**:
  - [`crates/unrust-it-ffi/python/unrust_it.py:79-89`](../crates/unrust-it-ffi/python/unrust_it.py#L79-L89), [`213-231`](../crates/unrust-it-ffi/python/unrust_it.py#L213-L231) (`UnrustContext.servo_step_joint_ref`)
  - [`crates/unrust-it-ffi/src/lib.rs:246-249`](../crates/unrust-it-ffi/src/lib.rs#L246-L249) (`pose_to_isometry`), [`314-328`](../crates/unrust-it-ffi/src/lib.rs#L314-L328) (`unrust_add_sphere_obstacle`), [`418-450`](../crates/unrust-it-ffi/src/lib.rs#L418-L450) (`unrust_servo_step_joint_ref`)
- **Mechanism**:
  1. `UnrustContext.servo_step_joint_ref` sets `nq = len(q_current)` and `nv = len(dq_current)`, converts `q_ref` and `dq_ref` via `_to_c_array`, and passes `(q_ref, dq_ref, nq, nv)` to Rust **without checking `len(q_ref) == nq` or `len(dq_ref) == nv`**. Rust immediately executes `std::slice::from_raw_parts(q_ref, nq)` and `from_raw_parts(dq_ref, nv)` — causing immediate undefined behavior and out-of-bounds heap read if a Python caller passes a shorter list.
  2. `unrust_add_sphere_obstacle` checks `if radius <= 0.0` (`lib.rs:319`), which evaluates to **`false` when `radius.is_nan()`**, injecting a `NaN`-radius `Ball` into the collision BVH.
  3. `pose_to_isometry` calls `UnitQuaternion::new_normalize(Quaternion::new(qw, qx, qy, qz))` (`lib.rs:246`) with no zero-norm or finite check; passing zero-initialized `UnrustPose {0}` produces an all-`NaN` `Isometry3`.
  4. `unrust_it.py:79-89` binds `_LIB.unrust_solve_ik_ee`, but `UnrustContext` omits the `solve_ik_ee` method.
- **Actionable Fix**: Assert `len(q_ref) == nq` and `len(dq_ref) == nv` in `unrust_it.py` before calling into C; in `crates/unrust-it-ffi/src/lib.rs`, guard `!(radius.is_finite() && radius > 0.0)`, validate finite pose components and quaternion `norm_squared() > 1e-12` in `pose_to_isometry` returning `UNRUST_ERR_INVALID_ARG`, check `nq == model.nq() && nv == model.nv()` *before* `slice::from_raw_parts`, and expose `UnrustContext.solve_ik_ee`.

#### C-4. Lipschitz continuous-collision sweep bound underestimated by `6x–8x` (tunneling hazard)
- **Locations**:
  - [`crates/unrust-it/src/robot.rs:996-1025`](../crates/unrust-it/src/robot.rs#L996-L1025) (`MultiRobotModel::add_serial_arm`), [`1081-1142`](../crates/unrust-it/src/robot.rs#L1081-L1142) (`rebuild_kinematic_tables`)
  - [`crates/unrust-it/src/collision.rs:1476-1486`](../crates/unrust-it/src/collision.rs#L1476-L1486) (`CollisionEnvironment::set_link_geometry`), [`2520-2555`](../crates/unrust-it/src/collision.rs#L2520-L2555) (`max_point_displacement_upper_bound`)
- **Mechanism**:
  1. `rebuild_kinematic_tables` initializes `accumulated_length = self.links[link_idx].bounding_radius`. Across the codebase (e.g. [`benches/kernel_latency.rs:21-59`](../crates/unrust-it/benches/kernel_latency.rs#L21-L59), [`apps/visualizer/src/scene/compile.rs:186-246`](../apps/visualizer/src/scene/compile.rs#L186-L246)), callers construct links with `bounding_radius` equal to capsule *thickness* (`0.025–0.05 m`) and subsequently call `env.set_link_geometry` with a `0.18–0.40 m` capsule extending away from the link origin without updating `lever_arm_table`. `model.lever_arm_bound(leaf_link, last_wrist_joint)` returns `0.025 m` instead of `0.205 m` — an **8x underestimation** allowing `continuous_segment_collision_free` (`collision.rs:2465-2517`) to skip midpoint subdivision and tunnel thin obstacles.
  2. In `max_point_displacement_upper_bound` (`collision.rs:2539-2541`), `JointType::Floating` bounds rotational displacement by `(dqx^2 + dqy^2 + dqz^2).sqrt() * r_eff` instead of `2.0 * (...) * r_eff` (unit-quaternion chord $\|\Delta \mathbf{q}\| = 2\sin(\Delta\theta/2)$ implies $\Delta\theta \ge 2\|\Delta\mathbf{q}_{xyz}\|$), underestimating rotational sweep by **2x**.
- **Actionable Fix**: Multiply the `JointType::Floating` rotational bound by `2.0` (`2.0 * norm_xyz.min(1.0).asin() * r_eff`), compute per-link max local extent `max_p(||p|| + r)` inside `LinkGeometry`, and incorporate `max(model.link(lid).bounding_radius, env.link_max_local_extent(lid))` into `max_point_displacement_upper_bound` and `RobotSelfFilter::update_robot_geometry` (`self_filter.rs:208-213`).

#### C-5. `ResidentGpuBatchBackend` silently evaluates stale ESDFs and ignores geometry/margin updates; WGSL overflows `> 128` links
- **Locations**:
  - [`crates/unrust-it/src/batch.rs:2406-2413`](../crates/unrust-it/src/batch.rs#L2406-L2413) (`ResidentGpuBatchBackend::is_compatible`), [`2460-2485`](../crates/unrust-it/src/batch.rs#L2460-L2485) (`ResidentGpuBatchBackend::collision_cost_batch_f32`)
  - [`crates/unrust-it/src/batch.rs:2208-2211`](../crates/unrust-it/src/batch.rs#L2208-L2211), [`2302-2305`](../crates/unrust-it/src/batch.rs#L2302-L2305) (`GpuRobotContext`)
  - [`crates/unrust-it/src/rollout.wgsl:138-139`](../crates/unrust-it/src/rollout.wgsl#L138-L139)
- **Mechanism**:
  1. In `ResidentGpuBatchBackend::collision_cost_batch_f32` (`batch.rs:2472`), `if ctx.esdf().is_none() { if let Some(grid) = esdf { ctx.upload_esdf(grid); } }`: once the initial ESDF is uploaded, **every subsequent `Some(updated_esdf)` from 30 Hz perception is silently ignored**, so GPU MPPI/RRT rollouts plan against a frozen initial obstacle field.
  2. `is_compatible` (`batch.rs:2406-2413`) compares only `.len()` of `links`, `joints`, `spheres`, and `end_effectors`; modified sphere radii, attached payload dimensions, safety margins, or base poses reuse stale GPU buffers.
  3. `rollout.wgsl:138-139` indexes `var link_t: array<vec3<f32>, 128>;` with `model.num_links` without clamping or host validation (`WgpuBatchBackend` and `GpuRobotContext` never check `flat.links.len() <= 128`). Also `GpuRobotContext::forward_kinematics_resident` (`2209`) and `collision_cost_resident` (`2303`) omit `q_batch.len() % dof == 0` validation.
- **Actionable Fix**: Add a monotonic `generation: u64` stamp to `FlatRobotModelF32` and `EsdfGridF32`; compare generations in `ResidentGpuBatchBackend` and re-upload via `queue.write_buffer` when dimensions match; validate `flat.links.len() <= 128` and `q_batch.len() % dof == 0` in `GpuRobotContext`.

#### C-6. `DynamicVoxelGrid` `f32` timestamp precision collapse, missing DDA ray-box slab entry, and `NaN -> [0,0,0]` voxel corruption
- **Locations**:
  - [`crates/unrust-it-perception/src/voxel_grid.rs:84`](../crates/unrust-it-perception/src/voxel_grid.rs#L84), [`149-162`](../crates/unrust-it-perception/src/voxel_grid.rs#L149-L162) (`world_to_voxel`), [`322-331`](../crates/unrust-it-perception/src/voxel_grid.rs#L322-L331) (`decay_stale`), [`495-590`](../crates/unrust-it-perception/src/voxel_grid.rs#L495-L590) (`trace_dda_clear`)
- **Mechanism**:
  1. `last_seen_s: Vec<f32>` stores `obs.timestamp_s as f32`. For real Unix/PTP wall-clock timestamps (`~1.79e9 s`), `f32` ULP is **`128.0 s`**, breaking `stale_ttl_s = 1.5 s` decay in `decay_stale`.
  2. `trace_dda_clear` starts stepping at `origin` (`p_start = (origin - self.origin) * inv`) with `max_steps = nx + ny + nz + 8`. Overhead Eye-to-Hand cameras mounted outside the voxel AABB exhaust `max_steps` in empty air before entering the grid, failing to clear departed dynamic obstacles.
  3. In `world_to_voxel` (`150-152`), `f32::NAN.floor() as isize` saturates to `0` in Rust, returning `Some([0, 0, 0])` instead of `None` and corrupting voxel `(0, 0, 0)` on `NaN` points.
- **Actionable Fix**: Anchor `epoch_s: Option<f64>` on first observation and store `(timestamp_s - epoch_s) as f32` in `last_seen_s`; clip rays to `[grid_min, grid_max]` via slab intersection `[t_enter.max(0.0), t_exit.min(hit_dist)]` prior to 3D Amanatides-Woo traversal; guard `if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() { return None; }` in `world_to_voxel`.

#### C-7. Runtime panic (`min > max` inside `f64::clamp`) and `±π` domain truncation in `BatchIkSolver`
- **Location**: [`crates/unrust-it/src/batch.rs:2600-2604`](../crates/unrust-it/src/batch.rs#L2600-L2604) (`BatchIkSolver::solve`)
- **Mechanism**: Seed sampling computes `let lo = limits[d].position.min.max(-PI); let hi = limits[d].position.max.min(PI); ... .clamp(lo, hi)`. If any `Prismatic` gantry or `Planar` joint has `position.min > PI` (e.g. `[3.5, 6.0]` m) or `position.max < -PI`, `lo > hi` **panics at runtime inside `f64::clamp`**. For default `[-10.0, 10.0]` m `Planar` bases (`robot.rs:873`), IK seeds are silently truncated to `[-π, π]` m, and `Floating` quaternion coordinates (`q[3..7]`) are sampled without normalization.
- **Actionable Fix**: Apply `[-π, π]` clamping only to `Continuous` / unbounded `Revolute` joints, preserve `[min, max]` on bounded `Prismatic`/`Planar` translations, and normalize `Floating` quaternion slices via `MultiRobotModel::clamp_configuration`.

---

### `[HIGH]`

#### H-1. Architecture/Doc Drift in `ReactiveServoController`: unimplemented Ackermann QP bounds, unweighted nominal DLS IK, and dropped multi-DOF position dampers
- **Locations**:
  - [`crates/unrust-it/src/control.rs:505-558`](../crates/unrust-it/src/control.rs#L505-L558) (`compute_nominal_ik_velocity`), [`616-645`](../crates/unrust-it/src/control.rs#L616-L645) (box velocity dampers)
  - [`crates/unrust-it/src/robot.rs:1333-1343`](../crates/unrust-it/src/robot.rs#L1333-L1343) (`integrate_velocity`)
  - Cross-reference: [`docs/ARCHITECTURE.md:171`](ARCHITECTURE.md#L171), [`docs/CODE_FLOW.md:130-132`](CODE_FLOW.md#L130-L132)
- **Mechanism**:
  1. `ARCHITECTURE.md:171` claims `PlanarDrive::Ackermann` *"injects two linear steering-curvature half-space inequalities (`±ω - κ_max |v_fwd| ≤ 0`) into the Dykstra QP."* `control.rs` never checks `PlanarDrive::Ackermann`; instead `robot.rs:1338` post-clamps `omega` *after* the QP solve, invalidating the CBF safety guarantee when steering saturates.
  2. `CODE_FLOW.md:130-132` claims priority-weighted nominal DLS IK, yet `compute_nominal_ik_velocity` (`control.rs:530-555`) forms unweighted $G = J J^T + \lambda^2 I$, ignoring `self.inv_dof_weights`.
  3. `control.rs:629-645` skips position velocity-damper bounds whenever `joint.joint_type.nq() != 1`, ignoring `Planar` XY and `Floating` XYZ workspace bounds.
- **Actionable Fix**: Inject linear half-spaces for `PlanarDrive::Ackermann` into `cbf_a_rows`/`cbf_b_rhs`; weight the Gram solve as $G = J W^{-1} J^T + \lambda^2 I$ with $\dot{q} = W^{-1} J^T y$; emit translational damper bounds for `Planar` and `Floating` joints.

#### H-2. Euclidean C-space interpolation corrupts `Continuous` / `Planar` wrap-around and `Floating` unit quaternions across trajectories, planners, and MPPI
- **Locations**:
  - [`crates/unrust-it/src/trajectory.rs:57-120`](../crates/unrust-it/src/trajectory.rs#L57-L120) (`CubicSplinePath`), [`454-515`](../crates/unrust-it/src/trajectory.rs#L454-L515) (`JerkLimitedTrajectory`)
  - [`crates/unrust-it/src/planner.rs:322-334`](../crates/unrust-it/src/planner.rs#L322-L334) (`RrtPlanner::sample_goal_region`)
  - [`crates/unrust-it/src/batch.rs:2835-2842`](../crates/unrust-it/src/batch.rs#L2835-L2842), [`2991-2992`](../crates/unrust-it/src/batch.rs#L2991-L2992) (`BatchMppiOptimizer`)
  - [`crates/unrust-it-perception/src/history.rs:176-184`](../crates/unrust-it-perception/src/history.rs#L176-L184) (`JointStateHistory::sample_into`)
  - [`apps/visualizer/src/scene/eval.rs:490-494`](../apps/visualizer/src/scene/eval.rs#L490-L494)
- **Mechanism**: `CubicSplinePath`, `JerkLimitedTrajectory`, `BatchMppiOptimizer`, `JointStateHistory`, and `eval.rs` perform component-wise Euclidean differences `q1[j] - q0[j]`, commanding $2\pi$ reverse spins across $\pm\pi$ on `Continuous`/`Planar` joints and breaking unit-norm `Floating` quaternions.
- **Actionable Fix**: Unwrap `SO(2)` angles along waypoint sequences via `model.unwrap_continuous_path(&mut waypoints)` prior to spline/TOP-PRA fitting; sample MPPI perturbations in tangent space $\mathbb{R}^{n_v}$ integrated via `SE(2)`/`SE(3)`; delegate `JointStateHistory` and `eval.rs` interpolation to `model.interpolate`.

#### H-3. 1 kHz real-time allocation leaks and blind spots in `zero_alloc_rt.rs` and `BridgeCommandSink`
- **Locations**:
  - [`crates/unrust-it/src/collision.rs:2671`](../crates/unrust-it/src/collision.rs#L2671), [`2724`](../crates/unrust-it/src/collision.rs#L2724) (`query_signed_distances`), [`2029-2032`](../crates/unrust-it/src/collision.rs#L2029-L2032), [`2919`](../crates/unrust-it/src/collision.rs#L2919)
  - [`crates/unrust-it/src/control.rs:236-252`](../crates/unrust-it/src/control.rs#L236-L252), [`562-566`](../crates/unrust-it/src/control.rs#L562-L566)
  - [`crates/unrust-it-bridge/src/lib.rs:224-242`](../crates/unrust-it-bridge/src/lib.rs#L224-L242), [`349-369`](../crates/unrust-it-bridge/src/lib.rs#L349-L369) (`BridgeCommandSink`, `LoopbackTransport`)
  - [`crates/unrust-it/tests/zero_alloc_rt.rs:21-48`](../crates/unrust-it/tests/zero_alloc_rt.rs#L21-L48)
- **Mechanism**:
  1. `query_signed_distances` executes `obs.shape.clone()` inside the inner BVH loop (`2671, 2724`), causing atomic `Arc` refcount bouncing per obstacle candidate per link per tick.
  2. Dynamic payload attachment reallocates 3 `Vec`s in `CollisionWorkspace`; `> 64` witnesses reallocates 5 `Vec`s in `ReactiveServoController`; penetrating `ConvexPolyhedron` shapes invoke heap-allocating EPA (`2919`).
  3. `BridgeCommandSink::send_command` clones `Vec<String>`, allocates `q.to_vec()`, `dq.to_vec()`, `serde_json::to_vec`, and locks a `Mutex` in `LoopbackTransport` inside the 1 kHz `CommandSink` callback.
  4. `CountingAlloc` (`zero_alloc_rt.rs:36-38`) ignores `dealloc()` and uses `thread_local!`.
- **Actionable Fix**: Borrow `&obs.shape` without cloning `SharedShape`; pre-reserve payload and witness capacities with bounded RT truncation; decouple `BridgeCommandSink` behind an SPSC ring buffer; count `dealloc()` and test `nq != nv` + payload + `> 64` witnesses in `zero_alloc_rt.rs`.

#### H-4. Severe heap churn and missing SIMD in `CpuSimdBatchBackend` and `BatchMppiOptimizer`
- **Locations**:
  - [`crates/unrust-it/src/batch.rs:840-858`](../crates/unrust-it/src/batch.rs#L840-L858) (`fk_8_wide`), [`1004-1005`](../crates/unrust-it/src/batch.rs#L1004-L1005) (`fk_scalar`), [`1146-1199`](../crates/unrust-it/src/batch.rs#L1146-L1199) (`collision_cost_batch_f32`), [`2764-2791`](../crates/unrust-it/src/batch.rs#L2764-L2791), [`3000-3011`](../crates/unrust-it/src/batch.rs#L3000-L3011) (`BatchMppiOptimizer`)
  - [`crates/unrust-it/benches/kernel_latency.rs:128-142`](../crates/unrust-it/benches/kernel_latency.rs#L128-L142)
- **Mechanism**:
  1. `fk_8_wide` allocates 3 heap `Vec`s (`q_simd`, `link_t`, `link_q`) per 8-wide chunk inside `rayon` (`3,840` heap allocs per MPPI solve).
  2. `collision_cost_batch_f32` allocates `world_spheres` and unused `ee_poses` every call, uses scalar ESDF lookups, and calls `sample_distance_and_gradient` (`sqrt` + 3 divs) only to discard `_grad`.
  3. `BatchMppiOptimizer::optimize` materializes `final_rollouts: Vec<Vec<Configuration>>` (`B * H = 1,280` `Vec<f64>`s) via `optimize_masked` and immediately drops it.
- **Actionable Fix**: Use stack `SmallVec<[_; 32]>` inside `fk_8_wide`/`fk_scalar`; fuse register-resident sphere `sample_distance` evaluation into `fk_and_collision_cost_8_wide` (or pass `BatchRolloutScratch`); make `final_rollouts` materialization opt-in for `optimize_with_trace` only.

#### H-5. GPU compute bottlenecks: per-call buffer/channel allocations, double blocking GPU stalls, and 4 KB/thread register spill
- **Locations**:
  - [`crates/unrust-it/src/batch.rs:1394-1566`](../crates/unrust-it/src/batch.rs#L1394-L1566), [`2134-2168`](../crates/unrust-it/src/batch.rs#L2134-L2168) (`readback_buffer_into`), [`2218-2243`](../crates/unrust-it/src/batch.rs#L2218-L2243) (`GpuRobotContext::forward_kinematics_resident`)
  - [`crates/unrust-it/src/rollout.wgsl:135-217`](../crates/unrust-it/src/rollout.wgsl#L135-L217)
  - [`apps/visualizer/src/scene/eval.rs:179-185`](../apps/visualizer/src/scene/eval.rs#L179-L185) (`run_planner_sync`)
- **Mechanism**:
  1. `GpuRobotContext` calls `readback_buffer_into`, allocating `mpsc::channel()`, boxing a `map_async` closure, submitting a separate `CommandEncoder`, and blocking via `device.poll(wait_indefinitely)` — **twice sequentially** per `forward_kinematics_resident`.
  2. `rollout.wgsl` allocates `3,584 B` of private stack arrays per thread with zero `var<workgroup>` shared memory staging of `links`/`joints`/`spheres`.
  3. `apps/visualizer`'s `run_planner_sync` (`eval.rs:181`) constructs a brand-new `WgpuBatchBackend::new()` (`Instance` + `Adapter` + `Device` + shader compile) on every planner invocation instead of caching `ResidentGpuBatchBackend` on `StudioWorker`, and checks stale `num_links() <= 64`.
- **Actionable Fix**: Coalesce compute dispatch + staging copies into one `CommandEncoder` with `AtomicBool` + `Thread::unpark`; stage robot topology into `var<workgroup>` shared memory in `rollout.wgsl`; persist `ResidentGpuBatchBackend` in `StudioWorker`.

#### H-6. `DynamicVoxelGrid::compute_dynamic_esdf_into` allocates `> 7,400` `Vec`s per 30 Hz tick; `sync_tracked_obstacles_to_scene` triggers up to 48 BVH rebuilds per tick
- **Locations**:
  - [`crates/unrust-it-perception/src/voxel_grid.rs:336-438`](../crates/unrust-it-perception/src/voxel_grid.rs#L336-L438) (`compute_dynamic_esdf_into`, `edt_1d`)
  - [`crates/unrust-it-perception/src/fusion.rs:30`](../crates/unrust-it-perception/src/fusion.rs#L30), [`157`](../crates/unrust-it-perception/src/fusion.rs#L157), [`214-238`](../crates/unrust-it-perception/src/fusion.rs#L214-L238) (`sync_tracked_obstacles_to_scene`)
- **Mechanism**:
  1. `edt_1d` allocates `v` and `z` `Vec`s on every row/column/pillar plus `col_in`/`col_out` and a full-grid `y_major` transpose buffer (`7,441` heap allocations per tick on `60x60x40`), running unconditionally even when occupancy is unchanged.
  2. `sync_tracked_obstacles_to_scene` ignores `FusionConfig::scene_sync_epsilon` (`fusion.rs:30` is dead), allocates `SharedShape::ball` (`Arc`) per track, and calls `scene.update_obstacle` outside `scene.batch_update` (up to 48 full `Qbvh` rebuilds per tick).
- **Actionable Fix**: Embed reusable `EdtScratch` + `dirty: bool` inside `DynamicVoxelGrid`; wrap `sync_tracked_obstacles_to_scene` in `scene.batch_update`, honor `scene_sync_epsilon`, and update pose in-place when radius is unchanged.

#### H-7. Perception sensor/tracker bugs: Eye-to-Hand identity pose on empty history, `RoiClusterScratch::clone()` zero-capacity drop, Doppler multi-hit EKF overconfidence, and `RayLutF32` stride mismatch
- **Locations**:
  - [`crates/unrust-it-perception/src/history.rs:220-223`](../crates/unrust-it-perception/src/history.rs#L220-L223), [`296-300`](../crates/unrust-it-perception/src/history.rs#L296-L300)
  - [`crates/unrust-it-perception/src/tracker.rs:61-115`](../crates/unrust-it-perception/src/tracker.rs#L61-L115), [`407-432`](../crates/unrust-it-perception/src/tracker.rs#L407-L432), [`599-638`](../crates/unrust-it-perception/src/tracker.rs#L599-L638)
  - [`crates/unrust-it-perception/src/self_filter.rs:435-436`](../crates/unrust-it-perception/src/self_filter.rs#L435-L436), [`522-523`](../crates/unrust-it-perception/src/self_filter.rs#L522-L523)
- **Mechanism**:
  1. Empty `JointStateHistory` skips `forward_kinematics`, leaving static Eye-to-Hand sensors at `Isometry3::identity()`.
  2. `RoiClusterScratch::clone()` resets `roi_points.capacity()` to `0`, silently dropping 100% of points.
  3. Multiple radar hits update the same EKF track in one frame without Mahalanobis gating or `unit_ray_world` norm/`NaN` validation.
  4. `depth.width / lut.width` truncates `stride` whenever `width % stride != 0`.
- **Actionable Fix**: Evaluate neutral FK when history is empty; store explicit `max_points: usize` on `RoiClusterScratch`; store `stride: u32` on `RayLutF32`; validate `unit_ray_world` and gate/aggregate per-track Doppler hits.

#### H-8. Dual-rate `SplitPipeline` & `LookaheadTrajectoryMonitor` control/timing defects
- **Locations**:
  - [`crates/unrust-it/src/pipeline.rs:76-80`](../crates/unrust-it/src/pipeline.rs#L76-L80) (`TripleBufferInner`), [`541-561`](../crates/unrust-it/src/pipeline.rs#L541-L561) (`check_task_targets_reached`), [`1643-1655`](../crates/unrust-it/src/pipeline.rs#L1643-L1655), [`1705-1763`](../crates/unrust-it/src/pipeline.rs#L1705-L1763) (`planner_worker_loop`)
- **Mechanism**: `check_task_targets_reached` ignores 3D orientation error completely; `start_time_s` uses pre-solve `last_time_s` causing step jumps after planning latency; `ClearGoal` uses stale pre-telemetry `last_q`; `L1735` overwrites `publish_new_packet = scene_changed`; `TripleBufferInner` lacks cache-line padding; `RtPipelineHandle::tick` has no worker-panic detection.
- **Actionable Fix**: Check `cur.rotation.angle_to(&goal_pose.rotation) <= rot_tol_rad` with separate linear/angular tolerances; poll `telem_rx` before command handling and latch `start_time_s` post-solve; cache-pad `TripleBufferInner`; expose an `Arc<AtomicBool>` worker heartbeat in `RtTickOutcome`.

#### H-9. Visualizer per-frame CPU mesh re-tessellation, GPU re-upload, and false zero-alloc claims
- **Locations**:
  - [`apps/visualizer/src/scene/eval.rs:92-164`](../apps/visualizer/src/scene/eval.rs#L92-L164) (`evaluate_frame_snapshot`) vs. [`docs/CODE_FLOW.md:63`](CODE_FLOW.md#L63)
  - [`apps/visualizer/src/render/extract.rs:301-320`](../apps/visualizer/src/render/extract.rs#L301-L320), [`929-979`](../apps/visualizer/src/render/extract.rs#L929-L979) (`append_parry_shape`)
  - [`apps/visualizer/src/render/mod.rs:468-487`](../apps/visualizer/src/render/mod.rs#L468-L487)
  - [`apps/visualizer/src/gui/state.rs:1224-1639`](../apps/visualizer/src/gui/state.rs#L1224-L1639) (`build_acm_view`)
- **Mechanism**: `evaluate_frame_snapshot` allocates 7 `Vec`s per frame; `append_parry_shape` re-runs `poly.to_trimesh()`, CPU flat-normal generation, CPU world-vertex transform, and full `queue.write_buffer` upload for every CAD link/obstacle at 60 Hz; `build_acm_view` allocates a `HashMap<(String, String), f64>` and thousands of `String`s every UI frame.
- **Actionable Fix**: Reuse `&mut FrameSnapshot` and `&mut RenderSceneData` in-place; upload static CAD `ConvexPolyhedron`/`TriMesh` buffers once at scene compile time and update per-link `mat4x4<f32>` instance transforms per frame; key `AcmMatrixView` by `(LinkId, LinkId)` / `(LinkId, ObstacleId)`.

#### H-10. Studio worker mailbox drops scene recompiles; `io_bridge` save/load destroys multi-primitive grippers and planner config
- **Locations**:
  - [`apps/visualizer/src/worker.rs:133-147`](../apps/visualizer/src/worker.rs#L133-L147) (`StudioWorker::submit`)
  - [`apps/visualizer/src/scene/io_bridge.rs:48`](../apps/visualizer/src/scene/io_bridge.rs#L48), [`111-132`](../apps/visualizer/src/scene/io_bridge.rs#L111-L132), [`334-335`](../apps/visualizer/src/scene/io_bridge.rs#L334-L335)
- **Mechanism**: A queued `CompileAndPlan` in the single-slot mailbox is overwritten by a subsequent `ReplanOnly` carrying stale `Arc<BuiltWorkcell>`; `workcell_to_world_spec` calls `primitives.first()`, deleting both fingers of `ParallelGripper`, rounding `f64` priority to `i32`, and dropping planner/goal state.
- **Actionable Fix**: Preserve pending `CompileAndPlan` semantics when coalescing `ReplanOnly` in `StudioWorker::submit`; add compound payload geometry and planner/goal fields to `unrust-it-io::WorldSpec`.

#### H-11. URDF/SRDF/glTF & `unrust-it-io` correctness hazards: cyclic URDF infinite loop, SRDF multi-DOF truncation, glTF stack/index panics, and unprefixed frame hijacking
- **Locations**:
  - [`crates/unrust-it-urdf/src/lib.rs:353-463`](../crates/unrust-it-urdf/src/lib.rs#L353-L463), [`606-683`](../crates/unrust-it-urdf/src/lib.rs#L606-L683)
  - [`crates/unrust-it-urdf/src/mesh.rs:435-461`](../crates/unrust-it-urdf/src/mesh.rs#L435-L461), [`503-513`](../crates/unrust-it-urdf/src/mesh.rs#L503-L513), [`552-564`](../crates/unrust-it-urdf/src/mesh.rs#L552-L564)
  - [`crates/unrust-it-io/src/world.rs:399-409`](../crates/unrust-it-io/src/world.rs#L399-L409), [`425`](../crates/unrust-it-io/src/world.rs#L425), [`438-470`](../crates/unrust-it-io/src/world.rs#L438-L470), [`trajectory_io.rs:894-928`](../crates/unrust-it-io/src/trajectory_io.rs#L894-L928)
- **Mechanism**: BFS in `load_urdf_str` loops infinitely on child cycles; `apply_srdf_str` pushes only 1 `q_idx` for multi-DOF joints; `load_gltf_bytes` lacks cycle detection, triangle index bounds checks, checked byte-offset arithmetic, and zero-quaternion guards; `unrust-it-io` checks unprefixed frame/link names *before* `&prefixed` (hijacking Robot 0's frames) and pushes duplicate `PlanningGroup` entries.
- **Actionable Fix**: Track `visited` links/nodes in URDF and glTF loaders; validate glTF indices and checked offsets; push full `q_indices`/`v_indices` ranges in SRDF; resolve `&prefixed` names first in `unrust-it-io` and upsert `PlanningGroup`s by name.

---

### `[MEDIUM]` & `[LOW]`

- **M-1 (`FlatRobotModelF32` fidelity — [`batch.rs:210-227, 362-375, 925-931`](../crates/unrust-it/src/batch.rs#L210-L227))**: `compile` drops per-obstacle/per-link-obstacle margins, duplicates `end_effectors` across overlapping `PlanningGroup`s, and `fk_8_wide` produces `[0,0,0,0]` instead of `[0,0,0,1]` on zero-norm `Floating` quaternions.
- **M-2 (Dependency & doc drift — [`ARCHITECTURE.md:99, 166`](ARCHITECTURE.md#L99), [`unrust-it-urdf/Cargo.toml:13`](../crates/unrust-it-urdf/Cargo.toml#L13), [`unrust-it-perception/Cargo.toml:14-16`](../crates/unrust-it-perception/Cargo.toml#L14-L16))**: `unrust-it-urdf` depends on `serde_json` despite `ARCHITECTURE.md:99` claiming otherwise; `unrust-it-perception` compiles `serde`/`toml`/`serde_json`/`roxmltree` unconditionally; `ARCHITECTURE.md:166` cites `parry3d-f64 0.17` instead of `0.26`.
- **M-3 (Numerical conditioning — [`tracker.rs:360-432`](../crates/unrust-it-perception/src/tracker.rs#L360-L432), [`kinematics.rs:376-386`](../crates/unrust-it/src/kinematics.rs#L376-L386), [`collision.rs:778`](../crates/unrust-it/src/collision.rs#L778), [`pose.rs:76-83`](../crates/unrust-it-io/src/pose.rs#L76-L83))**: Standard-form `(I - KH)P` EKF covariance drift without symmetrization/Joseph form; inconsistent Cholesky pivot tolerances (`1e-18` vs `1e-15`); `assert!`/`unwrap()` in `LinkGeometry::from_compound`; Euler `rpy`-only serialization gimbal sensitivity.
- **M-4 (`O(N^2)` ROI point clustering — [`tracker.rs:162-192`](../crates/unrust-it-perception/src/tracker.rs#L162-L192))**: Nested `4,096^2` distance checks per perception frame; replace with fixed-capacity spatial grid hashing (`O(N)`).
- **M-5 (God-files & parallel legacy visualizer stack — [`collision.rs`](../crates/unrust-it/src/collision.rs), [`batch.rs`](../crates/unrust-it/src/batch.rs), [`pipeline.rs`](../crates/unrust-it/src/pipeline.rs), [`apps/visualizer/src/lib.rs`](../apps/visualizer/src/lib.rs), [`plots.rs`](../apps/visualizer/src/plots.rs))**: Split 3,000-line monoliths into submodules and relocate legacy `DemoScenario`/`plots.rs` to `examples/` or `tests/`.
- **L-1 (`SmallVec` sizing — [`collision.rs:2074`](../crates/unrust-it/src/collision.rs#L2074), [`planner.rs:261`](../crates/unrust-it/src/planner.rs#L261), [`trajectory.rs:472`](../crates/unrust-it/src/trajectory.rs#L472))**: Increase `touch_links` inline capacity to `16` and move per-DOF RRT/trajectory scratch buffers into solver workspaces.
- **L-2 (Redundant per-frame camera uniform writes — [`apps/visualizer/src/render/mod.rs:519`](../apps/visualizer/src/render/mod.rs#L519))**: Dirty-track `CameraUniform` before `queue.write_buffer`.

---

## 3. Duplication & Consolidation Matrix

| Duplicated Logic / Type | Observed Locations | Drift / Hazard | Target Canonical Home |
| :--- | :--- | :--- | :--- |
| **FK & Quaternion Transform Math (`4x`)** | `kinematics.rs` (`f64`), `batch.rs::fk_8_wide` (`f32x8`), `batch.rs::fk_scalar` (`f32`), `rollout.wgsl` | Zero-norm `Floating` quat mismatch; `fk_scalar` duplicates `fk_8_wide` verbatim. | Generic `BatchReal` (`f32` + `f32x8`) in `crates/unrust-it/src/batch/fk_generic.rs` + differential tests vs. `kinematics.rs` & WGSL. |
| **Weighted Gram Matrix & Cholesky DLS (`4x`)** | `kinematics.rs`, `control.rs`, `manifold.rs`, `planner.rs` | `1e-18` vs `1e-15` pivot thresholds; unweighted `control.rs` IK; heap `DMatrix` in `manifold`/`planner`. | `crates/unrust-it/src/linalg.rs` (`cholesky_solve_in_place`, `dls_weighted_solve_into`). |
| **XYZ + RPY `PoseSpec` (`4x`)** | `unrust-it-io::PoseSpec`, `unrust-it-perception::SensorPoseSpec`, `visualizer::PoseSpec`, `urdf::parse_origin` | Three near-identical structs & Euler conversion helpers. | Shared `PoseSpec` (with optional `quat_xyzw`) in `unrust-it-io` (or `unrust-it::pose`). |
| **Primitive Geometry & Sphere Decomposition (`4x`)** | `collision.rs::decompose_shape_to_spheres`, `unrust-it-urdf`, `unrust-it-io::ShapeSpec`, `visualizer::ShapePrimitiveSpec` | Repeated Cylinder `+π/2` X-rotation and divergent sphere sampling counts. | `LinkGeometry::from_primitive` in `unrust-it` + shared `ShapeSpec` in `unrust-it-io`. |
| **Workcell Compilers (`2x` + 967-line bridge)** | `unrust-it-io::WorldSpec::compile` vs. `visualizer::compile_workcell` + `io_bridge.rs` | Destroys `ParallelGripper` fingers, planner config, arm goals, and `f64` priorities on save/load. | Unified `unrust-it-io::WorldSpec` + `unrust_it::WorldScene`. |
| **ESDF Voxel Carving (`3x`)** | `EsdfGridF32::add_sphere_obstacle`, `carve_shape`, `carve_shape_in_region` | Three nested 3D voxel loops in `batch.rs`. | Delegate `carve_shape` to `carve_shape_in_region` over `full_aabb()`. |
| **Convex Segment Path Validation (`2x`)** | `planner.rs::validate_path_convex` vs. `visualizer::eval.rs::verify_path_convex` | Re-implemented Lipschitz continuous segment check in GUI crate. | `unrust_it::planner::validate_path_convex` returning structured violation details. |
| **Visualizer Scenario & Plot Stacks (`2x`)** | `visualizer/src/lib.rs` + `plots.rs` vs. `visualizer/src/scene/` + `timeline_dock.rs` | Dual simulation & plotting stacks in `apps/visualizer`. | Canonical `scene/` + `egui_plot`; move `DemoScenario`/`plots.rs` to `examples/` or `tests/`. |

---

## 4. Prioritized Refactoring Plan (Tracked as Phase 6 in [`ROADMAP.md`](ROADMAP.md))

1. **Milestone 6A — Safety, FFI, GPU Staleness & Perception Correctness Quick Wins**: Remediate **C-3, C-4, C-5, C-6, C-7, H-7, H-11**.
2. **Milestone 6B — Full `nq` / `nv` & Lie-Group (`SE(2)` / `SE(3)` / `SO(2)`) Unification**: Remediate **C-1, C-2, H-1, H-2, H-8**.
3. **Milestone 6C — Zero-Allocation Hot Paths, SIMD Vectorization & Resident GPU Pipeline**: Remediate **H-3, H-4, H-5, H-6, H-9, M-4, L-1, L-2**.
4. **Milestone 6D — Schema Consolidation, Module Decomposition & Crate Hygiene**: Remediate **H-10, M-1, M-2, M-3, M-5** and execute the Consolidation Matrix.

### Verification Gate
```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --no-default-features
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
cargo bench -p unrust-it --bench kernel_latency
```
