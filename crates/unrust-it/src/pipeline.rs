//! Composable dual-rate execution pipeline (`SyncPipeline` & lock-free `SplitPipeline`).
//!
//! Connects modular pipeline stages:
//!
//! ```text
//! PerceptionIngest ─▶ WorldScene ─▶ TrajectoryMonitor ─▶ GlobalPlannerStage ─▶ TimeParameterizerStage ─▶ ReactiveSafetyFilter ─▶ CommandSink
//! ```
//!
//! Two runtime topologies share the exact same stage traits:
//! - [`SyncPipeline`]: Deterministic single-thread runner stepping all stages synchronously in
//!   caller-controlled time `dt` (ideal for tests, discrete simulation, and reproducible replays).
//! - [`SplitPipeline`]: Wait-free dual-rate runner separating a **1 kHz hard-RT control handle**
//!   ([`RtPipelineHandle`]) from a **1–50 Hz background planner & perception thread**
//!   ([`PlannerHandle`]) via wait-free zero-allocation [`TripleBuffer`]s.

use crate::batch::CpuSimdBatchBackend;
use crate::collision::{CollisionEnvironment, CollisionError, CollisionWorkspace, GeometryTier};
use crate::control::{ControlError, ReactiveServoConfig, ReactiveServoController};
use crate::kinematics::{KinematicsError, TransformBuffer};
use crate::manifold::ConstraintManifold;
use crate::planner::{
    ApproachTarget, PathPlanner, PlannerError, RrtPlanner, Target, TwoStageApproachPlanner,
    TwoStagePlanConfig,
};
use crate::robot::{
    Configuration, KinodynamicLimits, MultiRobotModel, PlanningGroup, Robot, RobotError, TaskPose,
};
use crate::scene::{SceneError, WorldScene};
use crate::trajectory::{CubicSplinePath, ToppraTrajectory};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use thiserror::Error;

const DIRTY_BIT: u8 = 0x80;
const SLOT_MASK: u8 = 0x03;

/// Errors raised during pipeline configuration, stage execution, or worker lifecycle.
#[derive(Debug, Error)]
pub enum PipelineError {
    /// Core robot model validation error.
    #[error("robot model error: {0}")]
    Robot(#[from] RobotError),
    /// Synchronized scene update error.
    #[error("world scene error: {0}")]
    Scene(#[from] SceneError),
    /// Global or local path planner failure.
    #[error("planner error: {0}")]
    Planner(#[from] PlannerError),
    /// Kinematics / IK solver error.
    #[error("kinematics error: {0}")]
    Kinematics(#[from] KinematicsError),
    /// Collision query error.
    #[error("collision error: {0}")]
    Collision(#[from] CollisionError),
    /// 1 kHz reactive CBF filter error.
    #[error("safety filter error: {0}")]
    Control(#[from] ControlError),
    /// Invalid configuration or runtime argument.
    #[error("invalid pipeline parameter: {0}")]
    InvalidParameter(&'static str),
    /// Background planner thread in [`SplitPipeline`] exited unexpectedly.
    #[error("background planner thread disconnected")]
    PlannerDisconnected,
    /// Custom user-stage failure.
    #[error("pipeline stage error: {0}")]
    Stage(String),
}

// ============================================================================
// Wait-Free SPSC Triple Buffer
// ============================================================================

#[repr(align(64))]
struct CachePadded<T>(T);

struct TripleBufferInner<T> {
    slots: [CachePadded<UnsafeCell<T>>; 3],
    /// Lower 2 bits hold the middle slot index in `0..3`; `DIRTY_BIT` flags an unread publish.
    shared: CachePadded<AtomicU8>,
}

// SAFETY: At all times `{producer.write_idx, shared & 0x03, consumer.read_idx}` form a permutation
// of `{0, 1, 2}` updated exclusively via `AcqRel` atomic swaps, so producer and consumer never
// alias the same slot concurrently.
unsafe impl<T: Send> Send for TripleBufferInner<T> {}
unsafe impl<T: Send> Sync for TripleBufferInner<T> {}

/// Single-producer / single-consumer wait-free triple buffer factory.
pub struct TripleBuffer<T>(std::marker::PhantomData<T>);

impl<T: Send> TripleBuffer<T> {
    /// Allocates a triple buffer cloning `initial` into all three pre-allocated slots.
    #[allow(clippy::new_ret_no_self)]
    pub fn new(initial: T) -> (TripleBufferProducer<T>, TripleBufferConsumer<T>)
    where
        T: Clone,
    {
        let s0 = initial.clone();
        let s1 = initial.clone();
        let s2 = initial;
        Self::from_slots([s0, s1, s2])
    }

    /// Allocates a triple buffer calling `init()` once for each of the three slots.
    pub fn new_with(
        mut init: impl FnMut() -> T,
    ) -> (TripleBufferProducer<T>, TripleBufferConsumer<T>) {
        let s0 = init();
        let s1 = init();
        let s2 = init();
        Self::from_slots([s0, s1, s2])
    }

    fn from_slots([s0, s1, s2]: [T; 3]) -> (TripleBufferProducer<T>, TripleBufferConsumer<T>) {
        let inner = Arc::new(TripleBufferInner {
            slots: [
                CachePadded(UnsafeCell::new(s0)),
                CachePadded(UnsafeCell::new(s1)),
                CachePadded(UnsafeCell::new(s2)),
            ],
            shared: CachePadded(AtomicU8::new(1)),
        });
        (
            TripleBufferProducer {
                inner: Arc::clone(&inner),
                write_idx: 0,
            },
            TripleBufferConsumer { inner, read_idx: 2 },
        )
    }
}

/// Producer endpoint of a wait-free SPSC [`TripleBuffer`].
pub struct TripleBufferProducer<T: Send> {
    inner: Arc<TripleBufferInner<T>>,
    write_idx: u8,
}

impl<T: Send> TripleBufferProducer<T> {
    /// Exclusive mutable access to the current front write slot for in-place mutation.
    #[inline]
    pub fn write_slot(&mut self) -> &mut T {
        // SAFETY: `write_idx` is exclusively owned by this producer until `publish()`.
        unsafe { &mut *self.inner.slots[self.write_idx as usize].0.get() }
    }

    /// Publishes the current write slot atomically for the consumer and acquires a fresh write slot.
    #[inline]
    pub fn publish(&mut self) {
        let new_shared = (self.write_idx & SLOT_MASK) | DIRTY_BIT;
        let prev = self.inner.shared.0.swap(new_shared, Ordering::AcqRel);
        self.write_idx = prev & SLOT_MASK;
    }
}

/// Consumer endpoint of a wait-free SPSC [`TripleBuffer`].
pub struct TripleBufferConsumer<T: Send> {
    inner: Arc<TripleBufferInner<T>>,
    read_idx: u8,
}

impl<T: Send> TripleBufferConsumer<T> {
    /// Atomically swaps in the latest published slot if one is available.
    ///
    /// Performs **zero heap allocations**, zero blocking, and zero drops, making it safe inside
    /// 1 kHz hard-RT loops. Returns `true` when a newly published slot was acquired.
    #[inline]
    pub fn try_acquire_latest(&mut self) -> bool {
        let cur = self.inner.shared.0.load(Ordering::Relaxed);
        if (cur & DIRTY_BIT) == 0 {
            return false;
        }
        let prev = self
            .inner
            .shared
            .0
            .swap(self.read_idx & SLOT_MASK, Ordering::AcqRel);
        self.read_idx = prev & SLOT_MASK;
        true
    }

    /// Returns an immutable reference to the consumer's currently acquired slot.
    #[inline]
    pub fn latest(&self) -> &T {
        // SAFETY: `read_idx` is exclusively owned by this consumer until swapped in `try_acquire_latest()`.
        unsafe { &*self.inner.slots[self.read_idx as usize].0.get() }
    }
}

// ============================================================================
// Core Pipeline Data Types
// ============================================================================

/// High-level goal specification tracked by a pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum PipelineGoal {
    /// Direct full-DOF joint-space destination.
    JointTarget(Configuration),
    /// Simultaneous Cartesian 6-DOF end-effector poses.
    TaskTargets(Vec<TaskPose>),
    /// Standoff + tight-clearance final approach targets (used by two-stage planners).
    ApproachTargets(Vec<ApproachTarget>),
}

#[derive(Debug, Clone)]
enum TrajectoryKind {
    Hold(Vec<f64>),
    Toppra {
        traj: ToppraTrajectory,
        goal_q: Vec<f64>,
    },
}

/// Time-stamped active reference trajectory consumed on each 1 kHz control tick.
#[derive(Debug, Clone)]
pub struct ActiveTrajectory {
    /// Monotonically increasing identifier of the plan that created this trajectory (`0` = initial hold).
    pub plan_id: u64,
    /// `WorldScene::scene_revision()` at the time this trajectory was planned.
    pub scene_revision: u64,
    /// Goal revision counter at the time this trajectory was planned.
    pub goal_revision: u64,
    /// World timestamp (seconds) corresponding to local trajectory `t = 0`.
    pub start_time_s: f64,
    kind: TrajectoryKind,
}

impl ActiveTrajectory {
    /// Constructs a stationary hold trajectory at `q` for `dof` joints.
    pub fn hold(
        plan_id: u64,
        scene_revision: u64,
        goal_revision: u64,
        start_time_s: f64,
        q: Vec<f64>,
    ) -> Self {
        Self {
            plan_id,
            scene_revision,
            goal_revision,
            start_time_s,
            kind: TrajectoryKind::Hold(q),
        }
    }

    /// Constructs an [`ActiveTrajectory`] wrapping a [`ToppraTrajectory`] and precomputed endpoint `goal_q`.
    pub fn from_toppra(
        plan_id: u64,
        scene_revision: u64,
        goal_revision: u64,
        start_time_s: f64,
        traj: ToppraTrajectory,
        goal_q: Vec<f64>,
    ) -> Self {
        Self {
            plan_id,
            scene_revision,
            goal_revision,
            start_time_s,
            kind: TrajectoryKind::Toppra { traj, goal_q },
        }
    }

    /// Number of DOFs represented by this trajectory.
    #[inline]
    pub fn dof(&self) -> usize {
        match &self.kind {
            TrajectoryKind::Hold(q) => q.len(),
            TrajectoryKind::Toppra { traj, .. } => traj.dof(),
        }
    }

    /// Trajectory duration in seconds (`0.0` for stationary holds).
    #[inline]
    pub fn duration(&self) -> f64 {
        match &self.kind {
            TrajectoryKind::Hold(_) => 0.0,
            TrajectoryKind::Toppra { traj, .. } => traj.duration(),
        }
    }

    /// True if this trajectory holds a fixed position rather than following a motion spline.
    #[inline]
    pub fn is_hold(&self) -> bool {
        matches!(&self.kind, TrajectoryKind::Hold(_))
    }

    /// Copies the nominal terminal joint configuration into `out_q`.
    #[inline]
    pub fn goal_position_into(&self, out_q: &mut [f64]) {
        match &self.kind {
            TrajectoryKind::Hold(q) => {
                let n = q.len().min(out_q.len());
                out_q[..n].copy_from_slice(&q[..n]);
            }
            TrajectoryKind::Toppra { goal_q, .. } => {
                let n = goal_q.len().min(out_q.len());
                out_q[..n].copy_from_slice(&goal_q[..n]);
            }
        }
    }

    /// Strictly zero-allocation evaluation of `(q_ref, dq_ref, ddq_ref)` at `world_time_s`.
    ///
    /// Past `start_time_s + duration()`, holds the endpoint configuration with zero velocity and
    /// acceleration.
    pub fn sample_into(
        &self,
        world_time_s: f64,
        out_q: &mut [f64],
        out_dq: &mut [f64],
        out_ddq: &mut [f64],
    ) {
        match &self.kind {
            TrajectoryKind::Hold(q) => {
                let dof = q.len();
                out_q[..dof].copy_from_slice(q);
                out_dq[..dof].fill(0.0);
                out_ddq[..dof].fill(0.0);
            }
            TrajectoryKind::Toppra { traj, .. } => {
                let dof = traj.dof();
                let local_t = (world_time_s - self.start_time_s).max(0.0);
                let dur = traj.duration();
                if local_t >= dur || dur <= 1e-12 {
                    traj.sample_into(dur, out_q, out_dq, out_ddq);
                    out_dq[..dof].fill(0.0);
                    out_ddq[..dof].fill(0.0);
                } else {
                    traj.sample_into(local_t, out_q, out_dq, out_ddq);
                }
            }
        }
    }
}

/// Evaluation result returned by [`TrajectoryMonitor::check_horizon`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum HorizonStatus {
    /// Active trajectory horizon satisfies collision and clearance requirements.
    Valid {
        /// Minimum observed signed distance across the checked lookahead window (meters).
        min_clearance: f64,
    },
    /// No active trajectory exists yet for the current goal.
    NoTrajectory,
    /// Future portion of the trajectory violates clearance or collides with the updated scene.
    Invalidated {
        /// Short diagnostic summary of why the trajectory was invalidated.
        reason: &'static str,
        /// World timestamp at which the first horizon violation occurs.
        violation_time_s: f64,
        /// Minimum signed distance at the violation point (meters; negative on penetration).
        clearance: f64,
    },
    /// Trajectory completed and current configuration satisfies the goal tolerance.
    GoalReached,
}

/// Diagnostic summary returned from [`SyncPipeline::tick`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TickReport {
    /// World time after advancing this tick (seconds).
    pub time_s: f64,
    /// Currently active `plan_id`.
    pub plan_id: u64,
    /// Currently active `WorldScene::scene_revision()`.
    pub scene_revision: u64,
    /// `true` if the planner recomputed a trajectory during this tick.
    pub replanned: bool,
    /// Latest trajectory monitor verdict (if evaluated on this tick).
    pub horizon_status: Option<HorizonStatus>,
}

/// Diagnostic summary returned from [`RtPipelineHandle::tick`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtTickReport {
    /// World time after advancing this tick (seconds).
    pub time_s: f64,
    /// Active control packet `plan_id`.
    pub plan_id: u64,
    /// Active control packet `scene_revision`.
    pub scene_revision: u64,
    /// `true` if a new control packet was wait-free swapped in on this tick.
    pub acquired_new_packet: bool,
    /// `true` if the active packet commands a safe fallback hold due to a failed replan.
    pub used_fallback_hold: bool,
}

/// Thread-safe snapshot of planning, invalidation, and packet publication metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PipelineStatsSnapshot {
    /// Total successful trajectory plans produced.
    pub replan_count: u64,
    /// Total horizon invalidations triggered by obstacle changes or lookahead violations.
    pub invalidation_count: u64,
    /// Total planning attempts that failed to find a path (causing safe-hold fallback).
    pub failed_plan_count: u64,
    /// Total packets published by the background planner (for [`SplitPipeline`]).
    pub published_packets: u64,
    /// Most recent successfully planned `plan_id`.
    pub latest_plan_id: u64,
    /// Most recent observed `WorldScene::scene_revision()`.
    pub latest_scene_revision: u64,
}

// ============================================================================
// Composable Stage Traits & Built-In Implementations
// ============================================================================

/// Stage 1: Ingests perception / obstacle updates into [`WorldScene`].
///
/// Implementations return `Ok(true)` if the scene was mutated (or new obstacles arrived).
pub trait PerceptionIngest: Send {
    /// Updates `scene` for timestamp `time_s`, returning `true` when scene content changed.
    fn ingest(&mut self, scene: &mut WorldScene, time_s: f64) -> Result<bool, PipelineError>;
}

/// No-op [`PerceptionIngest`] stage for static or manually mutated scenes.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullPerception;

impl PerceptionIngest for NullPerception {
    #[inline]
    fn ingest(&mut self, _scene: &mut WorldScene, _time_s: f64) -> Result<bool, PipelineError> {
        Ok(false)
    }
}

/// Callback-backed [`PerceptionIngest`] adapter for tests and custom sensor feeds.
pub struct CallbackPerception<F>(pub F);

impl<F> PerceptionIngest for CallbackPerception<F>
where
    F: FnMut(&mut WorldScene, f64) -> Result<bool, PipelineError> + Send,
{
    fn ingest(&mut self, scene: &mut WorldScene, time_s: f64) -> Result<bool, PipelineError> {
        (self.0)(scene, time_s)
    }
}

/// Stage 2: Monitors the active trajectory horizon against the current [`WorldScene`].
pub trait TrajectoryMonitor: Send {
    /// Evaluates whether `trajectory` remains valid over upcoming lookahead time from `world_time_s`.
    fn check_horizon(
        &mut self,
        scene: &WorldScene,
        trajectory: Option<&ActiveTrajectory>,
        world_time_s: f64,
        current_q: &[f64],
        goal: Option<&PipelineGoal>,
    ) -> Result<HorizonStatus, PipelineError>;
}

/// Lookahead collision & clearance monitor reusing internal pre-allocated scratchpads.
#[derive(Debug, Clone)]
pub struct LookaheadTrajectoryMonitor {
    /// Future horizon duration to validate ahead of `world_time_s` (seconds).
    pub lookahead_s: f64,
    /// Sampling interval along the lookahead horizon (seconds).
    pub sample_dt: f64,
    /// Minimum required signed distance along the future horizon (meters).
    pub min_clearance_margin: f64,
    /// Geometry tier used for horizon collision checks.
    pub geometry_tier: GeometryTier,
    /// Position distance threshold below which an arrived robot configuration counts as [`HorizonStatus::GoalReached`] (meters or C-space distance).
    pub goal_tolerance: f64,
    /// Orientation error threshold below which task-space targets count as [`HorizonStatus::GoalReached`] (radians).
    pub goal_orientation_tolerance: f64,
    ws: Option<CollisionWorkspace>,
    tf_buf: Option<TransformBuffer>,
    witnesses: Vec<crate::collision::SignedDistanceWitness>,
    q_sample: Vec<f64>,
    dq_sample: Vec<f64>,
    ddq_sample: Vec<f64>,
    goal_q_buf: Vec<f64>,
}

impl Default for LookaheadTrajectoryMonitor {
    fn default() -> Self {
        Self {
            lookahead_s: 1.0,
            sample_dt: 0.04,
            min_clearance_margin: 0.002,
            geometry_tier: GeometryTier::Convex,
            goal_tolerance: 0.03,
            goal_orientation_tolerance: 0.05,
            ws: None,
            tf_buf: None,
            witnesses: Vec::with_capacity(64),
            q_sample: Vec::new(),
            dq_sample: Vec::new(),
            ddq_sample: Vec::new(),
            goal_q_buf: Vec::new(),
        }
    }
}

impl LookaheadTrajectoryMonitor {
    fn ensure_scratch(&mut self, scene: &WorldScene) {
        let model = scene.model();
        let env = scene.env();
        let dof = model.dof();
        let needs_ws = self.ws.as_ref().is_none_or(|ws| {
            ws.transforms.link_poses().len() != model.num_links()
                || ws.payload_poses.len() != env.attached_payloads().len()
                || ws.scratch_q.len() != dof
        });
        if needs_ws {
            self.ws = Some(scene.create_workspace());
        }
        if self
            .tf_buf
            .as_ref()
            .is_none_or(|b| b.link_poses().len() != model.num_links())
        {
            self.tf_buf = Some(scene.create_transform_buffer());
        }
        if self.q_sample.len() != dof {
            self.q_sample.resize(dof, 0.0);
            self.dq_sample.resize(dof, 0.0);
            self.ddq_sample.resize(dof, 0.0);
            self.goal_q_buf.resize(dof, 0.0);
        }
    }

    fn is_goal_reached(
        &mut self,
        scene: &WorldScene,
        current_q: &[f64],
        goal: &PipelineGoal,
    ) -> bool {
        let model = scene.model();
        match goal {
            PipelineGoal::JointTarget(q_goal) => {
                model.distance(current_q, q_goal.as_slice()) <= self.goal_tolerance
            }
            PipelineGoal::TaskTargets(targets) => self.check_task_targets_reached(
                model,
                current_q,
                targets.iter().map(|t| (t.frame, t.pose)),
            ),
            PipelineGoal::ApproachTargets(targets) => self.check_task_targets_reached(
                model,
                current_q,
                targets
                    .iter()
                    .map(|t| (t.final_pose.frame, t.final_pose.pose)),
            ),
        }
    }

    fn check_task_targets_reached(
        &mut self,
        model: &MultiRobotModel,
        current_q: &[f64],
        targets: impl Iterator<Item = (crate::robot::FrameId, nalgebra::Isometry3<f64>)>,
    ) -> bool {
        let Some(ref mut tf_buf) = self.tf_buf else {
            return false;
        };
        if model.forward_kinematics(current_q, tf_buf).is_err() {
            return false;
        }
        for (frame, target_pose) in targets {
            let actual = tf_buf.frame_pose(frame);
            let dp = (target_pose.translation.vector - actual.translation.vector).norm();
            let dr = actual.rotation.angle_to(&target_pose.rotation);
            if dp > self.goal_tolerance || dr > self.goal_orientation_tolerance {
                return false;
            }
        }
        true
    }
}

impl TrajectoryMonitor for LookaheadTrajectoryMonitor {
    fn check_horizon(
        &mut self,
        scene: &WorldScene,
        trajectory: Option<&ActiveTrajectory>,
        world_time_s: f64,
        current_q: &[f64],
        goal: Option<&PipelineGoal>,
    ) -> Result<HorizonStatus, PipelineError> {
        let Some(goal) = goal else {
            return Ok(HorizonStatus::Valid {
                min_clearance: f64::INFINITY,
            });
        };
        let Some(traj) = trajectory else {
            return Ok(HorizonStatus::NoTrajectory);
        };
        if traj.is_hold() {
            self.ensure_scratch(scene);
            return if self.is_goal_reached(scene, current_q, goal) {
                Ok(HorizonStatus::GoalReached)
            } else {
                Ok(HorizonStatus::NoTrajectory)
            };
        }

        self.ensure_scratch(scene);
        let end_time_s = traj.start_time_s + traj.duration();

        // When the active trajectory has completed, verify goal arrival vs deviation.
        if world_time_s >= end_time_s {
            if self.is_goal_reached(scene, current_q, goal) {
                return Ok(HorizonStatus::GoalReached);
            }
            traj.goal_position_into(&mut self.goal_q_buf);
            let dist_to_traj_end = scene.model().distance(current_q, &self.goal_q_buf);
            if dist_to_traj_end > self.goal_tolerance {
                return Ok(HorizonStatus::Invalidated {
                    reason: "trajectory finished away from goal",
                    violation_time_s: world_time_s,
                    clearance: f64::INFINITY,
                });
            }
            return Ok(HorizonStatus::GoalReached);
        }

        let horizon_end = end_time_s.min(world_time_s + self.lookahead_s.max(0.05));
        let dt = self.sample_dt.max(0.005);
        let num_steps = (((horizon_end - world_time_s) / dt).ceil() as usize).max(1);

        let mut min_clearance = f64::INFINITY;
        let query_cutoff = (self.min_clearance_margin.abs() + 0.08).max(0.05);
        let ws = self.ws.as_mut().expect("workspace initialized");

        for step in 0..=num_steps {
            let t = (world_time_s + (step as f64) * dt).min(horizon_end);
            traj.sample_into(
                t,
                &mut self.q_sample,
                &mut self.dq_sample,
                &mut self.ddq_sample,
            );
            scene.model().normalize_configuration(&mut self.q_sample);

            let collision_free = scene.env().is_state_collision_free(
                scene.model(),
                &self.q_sample,
                self.geometry_tier,
                ws,
            )?;
            if !collision_free {
                return Ok(HorizonStatus::Invalidated {
                    reason: "lookahead state intersects obstacle",
                    violation_time_s: t,
                    clearance: -0.001,
                });
            }

            scene.env().query_signed_distances(
                scene.model(),
                &self.q_sample,
                query_cutoff,
                self.geometry_tier,
                ws,
                &mut self.witnesses,
            )?;
            for w in &self.witnesses {
                if w.signed_distance < min_clearance {
                    min_clearance = w.signed_distance;
                }
            }
            if min_clearance < self.min_clearance_margin {
                return Ok(HorizonStatus::Invalidated {
                    reason: "lookahead clearance below margin",
                    violation_time_s: t,
                    clearance: min_clearance,
                });
            }
        }

        Ok(HorizonStatus::Valid { min_clearance })
    }
}

/// Stage 3: Computes a collision-free geometric waypoint path for `goal` from `start_q`.
pub trait GlobalPlannerStage: Send {
    /// Plans a collision-free C-space waypoint sequence from `start_q` to `goal`.
    fn plan_waypoints(
        &mut self,
        scene: &WorldScene,
        start_q: &Configuration,
        goal: &PipelineGoal,
    ) -> Result<Vec<Configuration>, PipelineError>;
}

/// Built-in [`GlobalPlannerStage`] powered by [`RrtPlanner`].
#[derive(Debug, Clone)]
pub struct RrtGlobalPlannerStage {
    /// C-space steering step size in radians.
    pub step_size: f64,
    /// Continuous collision checking workspace step (meters).
    pub max_workspace_step: f64,
    /// Maximum RRT iterations per attempt.
    pub max_iterations: usize,
    /// Base deterministic PRNG seed.
    pub seed: u64,
    /// Increment `seed` on each call vs reusing fixed `seed`.
    pub deterministic_fixed_seed: bool,
    /// Optional subgroup restricting planning to a [`PlanningGroup`].
    pub planning_group: Option<PlanningGroup>,
    attempt_counter: u64,
}

impl Default for RrtGlobalPlannerStage {
    fn default() -> Self {
        Self {
            step_size: 0.25,
            max_workspace_step: 0.03,
            max_iterations: 2000,
            seed: 0x5EED_CAFE_1234_5678,
            deterministic_fixed_seed: false,
            planning_group: None,
            attempt_counter: 0,
        }
    }
}

impl RrtGlobalPlannerStage {
    /// Restricts RRT planning to `group`'s DOFs while holding inactive DOFs at `start_q`.
    pub fn with_group(mut self, group: PlanningGroup) -> Self {
        self.planning_group = Some(group);
        self
    }

    /// Forces every call to use `self.seed` unchanged (strict reproducibility across replays).
    pub fn with_fixed_seed(mut self, fixed: bool) -> Self {
        self.deterministic_fixed_seed = fixed;
        self
    }
}

impl GlobalPlannerStage for RrtGlobalPlannerStage {
    fn plan_waypoints(
        &mut self,
        scene: &WorldScene,
        start_q: &Configuration,
        goal: &PipelineGoal,
    ) -> Result<Vec<Configuration>, PipelineError> {
        let mut rrt = RrtPlanner::new(scene.env().clone());
        rrt.step_size = self.step_size;
        rrt.max_workspace_step = self.max_workspace_step;
        rrt.max_iterations = self.max_iterations;
        rrt.seed = if self.deterministic_fixed_seed {
            self.seed
        } else {
            let s = self
                .seed
                .wrapping_add(self.attempt_counter.wrapping_mul(0x9E37_79B9));
            self.attempt_counter = self.attempt_counter.wrapping_add(1);
            s
        };

        let target = match goal {
            PipelineGoal::JointTarget(q) => Target::Joint(q.clone()),
            PipelineGoal::TaskTargets(poses) => Target::MultiPose(poses.clone()),
            PipelineGoal::ApproachTargets(approaches) => {
                Target::MultiPose(approaches.iter().map(|a| a.final_pose.clone()).collect())
            }
        };

        let robot = Robot::from_model(Arc::new(scene.model().clone()));
        let path = match &self.planning_group {
            Some(group) => rrt.plan_path_for_group(&robot, group, start_q.clone(), target)?,
            None => rrt.plan_path(&robot, start_q.clone(), target)?,
        };
        Ok(path)
    }
}

/// Built-in [`GlobalPlannerStage`] powered by [`TwoStageApproachPlanner`] + [`CpuSimdBatchBackend`]
/// for task/approach goals (falling back to [`RrtPlanner`] for direct joint goals).
#[derive(Debug, Clone, Default)]
pub struct TwoStageGlobalPlannerStage {
    /// Tuning configuration forwarded to [`TwoStageApproachPlanner`].
    pub config: TwoStagePlanConfig,
    /// Optional subgroup restricting planning to a [`PlanningGroup`].
    pub planning_group: Option<PlanningGroup>,
}

impl TwoStageGlobalPlannerStage {
    /// Creates a [`TwoStageGlobalPlannerStage`] with explicit configuration.
    pub fn new(config: TwoStagePlanConfig) -> Self {
        Self {
            config,
            planning_group: None,
        }
    }

    /// Restricts planning to `group`'s DOFs while holding inactive DOFs fixed at `start_q`.
    pub fn with_group(mut self, group: PlanningGroup) -> Self {
        self.planning_group = Some(group);
        self
    }
}

impl GlobalPlannerStage for TwoStageGlobalPlannerStage {
    fn plan_waypoints(
        &mut self,
        scene: &WorldScene,
        start_q: &Configuration,
        goal: &PipelineGoal,
    ) -> Result<Vec<Configuration>, PipelineError> {
        match goal {
            PipelineGoal::JointTarget(q) => {
                let mut rrt = RrtPlanner::new(scene.env().clone());
                rrt.step_size = self.config.rrt_step_size;
                rrt.max_workspace_step = self.config.rrt_max_workspace_step;
                rrt.max_iterations = self.config.rrt_max_iterations;
                let robot = Robot::from_model(Arc::new(scene.model().clone()));
                let path = match &self.planning_group {
                    Some(group) => rrt.plan_path_for_group(
                        &robot,
                        group,
                        start_q.clone(),
                        Target::Joint(q.clone()),
                    )?,
                    None => rrt.plan_path(&robot, start_q.clone(), Target::Joint(q.clone()))?,
                };
                Ok(path)
            }
            PipelineGoal::TaskTargets(poses) => {
                let approaches: Vec<ApproachTarget> = poses
                    .iter()
                    .map(|p| ApproachTarget::with_pre_approach(p.clone(), p.pose))
                    .collect();
                self.run_two_stage(scene, start_q, &approaches)
            }
            PipelineGoal::ApproachTargets(approaches) => {
                self.run_two_stage(scene, start_q, approaches)
            }
        }
    }
}

impl TwoStageGlobalPlannerStage {
    fn run_two_stage(
        &self,
        scene: &WorldScene,
        start_q: &Configuration,
        approaches: &[ApproachTarget],
    ) -> Result<Vec<Configuration>, PipelineError> {
        let planner = TwoStageApproachPlanner::new(self.config.clone());
        let backend = CpuSimdBatchBackend;
        let res = match &self.planning_group {
            Some(group) => planner.plan_for_group(
                &backend,
                scene.model(),
                scene.env(),
                scene.esdf(),
                group,
                start_q.clone(),
                approaches,
            )?,
            None => planner.plan(
                &backend,
                scene.model(),
                scene.env(),
                scene.esdf(),
                start_q.clone(),
                approaches,
            )?,
        };
        Ok(res.full_path)
    }
}

/// Stage 4: Time-parameterizes discrete waypoints into an [`ActiveTrajectory`].
pub trait TimeParameterizerStage: Send {
    /// Fits a smooth time-optimal trajectory through `waypoints` anchored at `start_time_s`.
    fn parameterize(
        &mut self,
        model: &MultiRobotModel,
        waypoints: &[Configuration],
        start_time_s: f64,
        scene_revision: u64,
        goal_revision: u64,
        plan_id: u64,
    ) -> Result<ActiveTrajectory, PipelineError>;
}

/// Built-in [`TimeParameterizerStage`] using [`CubicSplinePath`] + [`ToppraTrajectory`].
#[derive(Debug, Clone)]
pub struct ToppraParameterizerStage {
    /// Number of TOPP-RA reachability discretization grid intervals.
    pub grid_points: usize,
    /// Scaling applied to `model.dof_limits()` velocities (`0.0..=1.0`).
    pub velocity_scale: f64,
    /// Scaling applied to `model.dof_limits()` accelerations (`0.0..=1.0`).
    pub acceleration_scale: f64,
    scaled_limits: Vec<KinodynamicLimits>,
}

impl Default for ToppraParameterizerStage {
    fn default() -> Self {
        Self {
            grid_points: 64,
            velocity_scale: 1.0,
            acceleration_scale: 1.0,
            scaled_limits: Vec::new(),
        }
    }
}

impl TimeParameterizerStage for ToppraParameterizerStage {
    fn parameterize(
        &mut self,
        model: &MultiRobotModel,
        waypoints: &[Configuration],
        start_time_s: f64,
        scene_revision: u64,
        goal_revision: u64,
        plan_id: u64,
    ) -> Result<ActiveTrajectory, PipelineError> {
        let Some(last_wp) = waypoints.last() else {
            return Err(PipelineError::InvalidParameter(
                "waypoints must be non-empty",
            ));
        };
        if waypoints.len() < 2 {
            return Ok(ActiveTrajectory::hold(
                plan_id,
                scene_revision,
                goal_revision,
                start_time_s,
                last_wp.0.clone(),
            ));
        }

        let Some(spline) = CubicSplinePath::from_waypoints_on_model(model, waypoints) else {
            return Ok(ActiveTrajectory::hold(
                plan_id,
                scene_revision,
                goal_revision,
                start_time_s,
                last_wp.0.clone(),
            ));
        };
        if spline.total_length() <= 1e-9 {
            return Ok(ActiveTrajectory::hold(
                plan_id,
                scene_revision,
                goal_revision,
                start_time_s,
                last_wp.0.clone(),
            ));
        }

        let raw_limits = model.dof_limits();
        self.scaled_limits.clear();
        self.scaled_limits.reserve(raw_limits.len());
        let v_scale = self.velocity_scale.clamp(0.05, 1.0);
        let a_scale = self.acceleration_scale.clamp(0.05, 1.0);
        for lim in raw_limits {
            self.scaled_limits.push(KinodynamicLimits {
                max_velocity: lim.max_velocity * v_scale,
                max_acceleration: lim.max_acceleration * a_scale,
                ..*lim
            });
        }

        let toppra =
            ToppraTrajectory::parameterize(spline, &self.scaled_limits, self.grid_points.max(8))?;
        Ok(ActiveTrajectory::from_toppra(
            plan_id,
            scene_revision,
            goal_revision,
            start_time_s,
            toppra,
            last_wp.0.clone(),
        ))
    }
}

/// Stage 5: High-rate (1 kHz) safety filter enforcing hard CBF collision & limit constraints.
///
/// Implementations used inside [`SplitPipeline`] MUST perform **zero heap allocations** inside
/// [`ReactiveSafetyFilter::filter`].
pub trait ReactiveSafetyFilter: Send {
    /// Computes safe joint velocity command `out_dq_cmd` tracking `(q_ref, dq_ref)`.
    #[allow(clippy::too_many_arguments)]
    fn filter(
        &mut self,
        model: &MultiRobotModel,
        env: &CollisionEnvironment,
        q_current: &[f64],
        dq_current: &[f64],
        q_ref: &[f64],
        dq_ref: &[f64],
        manifold: Option<&dyn ConstraintManifold>,
        out_dq_cmd: &mut [f64],
    ) -> Result<(), ControlError>;
}

/// Built-in zero-allocation [`ReactiveSafetyFilter`] wrapping [`ReactiveServoController`].
pub struct CbfSafetyFilter {
    controller: ReactiveServoController,
    kp: f64,
}

impl CbfSafetyFilter {
    /// Initializes a CBF safety filter pre-sized for `model` and `env`.
    pub fn new(
        model: &MultiRobotModel,
        env: &CollisionEnvironment,
        config: ReactiveServoConfig,
        kp: f64,
    ) -> Self {
        Self {
            controller: ReactiveServoController::new(model, env, config),
            kp,
        }
    }

    /// Borrow underlying [`ReactiveServoController`] for diagnostics.
    #[inline]
    pub fn controller(&self) -> &ReactiveServoController {
        &self.controller
    }
}

impl ReactiveSafetyFilter for CbfSafetyFilter {
    #[inline]
    fn filter(
        &mut self,
        model: &MultiRobotModel,
        env: &CollisionEnvironment,
        q_current: &[f64],
        dq_current: &[f64],
        q_ref: &[f64],
        dq_ref: &[f64],
        manifold: Option<&dyn ConstraintManifold>,
        out_dq_cmd: &mut [f64],
    ) -> Result<(), ControlError> {
        self.controller.step_joint_reference(
            model, env, q_current, dq_current, q_ref, dq_ref, self.kp, manifold, out_dq_cmd,
        )
    }
}

/// Stage 6: Hardware or simulation actuator command sink invoked once per RT tick.
///
/// Implementations used inside [`SplitPipeline`] MUST perform **zero heap allocations** inside
/// [`CommandSink::send_command`].
pub trait CommandSink: Send {
    /// Delivers safe velocity command `dq_cmd` (at `q_current`, timestep `dt`) to downstream actuators.
    fn send_command(
        &mut self,
        time_s: f64,
        q_current: &[f64],
        dq_cmd: &[f64],
        dt: f64,
    ) -> Result<(), PipelineError>;
}

/// No-op [`CommandSink`] for closed-loop tests that read state directly from the pipeline handle.
#[derive(Debug, Default, Clone, Copy)]
pub struct NullCommandSink;

impl CommandSink for NullCommandSink {
    #[inline]
    fn send_command(
        &mut self,
        _time_s: f64,
        _q_current: &[f64],
        _dq_cmd: &[f64],
        _dt: f64,
    ) -> Result<(), PipelineError> {
        Ok(())
    }
}

/// Single command entry recorded into [`RingCommandSink`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedCommand {
    /// Timestamp when command was emitted (seconds).
    pub time_s: f64,
    /// Joint state `q_current` at command time.
    pub q: Vec<f64>,
    /// Filtered joint velocity command `dq_cmd`.
    pub dq_cmd: Vec<f64>,
}

/// Zero-allocation fixed-capacity ring buffer [`CommandSink`] pre-allocated at construction time.
#[derive(Debug, Clone)]
pub struct RingCommandSink {
    slots: Vec<RecordedCommand>,
    head: usize,
    len: usize,
    total_written: u64,
}

impl RingCommandSink {
    /// Allocates a fixed ring buffer capable of storing `capacity` recent `dof`-DOF commands (`nq == nv == dof`).
    pub fn with_capacity(capacity: usize, dof: usize) -> Self {
        Self::with_capacity_nq_nv(capacity, dof, dof)
    }

    /// Allocates a fixed ring buffer sized explicitly for `(nq, nv)` models (supporting non-holonomic / floating joints).
    pub fn with_capacity_nq_nv(capacity: usize, nq: usize, nv: usize) -> Self {
        let cap = capacity.max(1);
        let slots = (0..cap)
            .map(|_| RecordedCommand {
                time_s: 0.0,
                q: vec![0.0; nq],
                dq_cmd: vec![0.0; nv],
            })
            .collect();
        Self {
            slots,
            head: 0,
            len: 0,
            total_written: 0,
        }
    }

    /// Total number of commands written since creation (including overwritten older entries).
    #[inline]
    pub fn total_written(&self) -> u64 {
        self.total_written
    }

    /// Iterates recorded commands from oldest to newest.
    pub fn iter_chronological(&self) -> impl Iterator<Item = &RecordedCommand> {
        let cap = self.slots.len();
        let start = if self.len < cap { 0 } else { self.head };
        (0..self.len).map(move |i| &self.slots[(start + i) % cap])
    }
}

impl CommandSink for RingCommandSink {
    #[inline]
    fn send_command(
        &mut self,
        time_s: f64,
        q_current: &[f64],
        dq_cmd: &[f64],
        _dt: f64,
    ) -> Result<(), PipelineError> {
        let cap = self.slots.len();
        let slot = &mut self.slots[self.head];
        let nq_copy = slot.q.len().min(q_current.len());
        let nv_copy = slot.dq_cmd.len().min(dq_cmd.len());
        slot.time_s = time_s;
        slot.q[..nq_copy].copy_from_slice(&q_current[..nq_copy]);
        slot.dq_cmd[..nv_copy].copy_from_slice(&dq_cmd[..nv_copy]);
        self.head = (self.head + 1) % cap;
        self.len = (self.len + 1).min(cap);
        self.total_written += 1;
        Ok(())
    }
}

// ============================================================================
// SyncPipeline (Deterministic Single-Thread Runner)
// ============================================================================

/// Configuration for [`SyncPipeline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SyncPipelineConfig {
    /// Interval between perception + monitor + planner evaluations (`<= 0.0` evaluates every tick).
    pub planner_period_s: f64,
    /// When `true`, integrates `q += dq_cmd * dt` after sending each command.
    pub integrate_state: bool,
    /// When `true` and integrating state, clamps `q` to `model.dof_limits()` position bounds.
    pub clamp_to_limits: bool,
}

impl Default for SyncPipelineConfig {
    fn default() -> Self {
        Self {
            planner_period_s: 0.02,
            integrate_state: true,
            clamp_to_limits: true,
        }
    }
}

/// Deterministic single-thread runner executing perception, horizon monitoring, global planning,
/// TOPP-RA parameterization, reactive CBF safety filtering, and command delivery synchronously.
pub struct SyncPipeline<P, M, G, T, F, S>
where
    P: PerceptionIngest,
    M: TrajectoryMonitor,
    G: GlobalPlannerStage,
    T: TimeParameterizerStage,
    F: ReactiveSafetyFilter,
    S: CommandSink,
{
    scene: WorldScene,
    perception: P,
    monitor: M,
    planner: G,
    parameterizer: T,
    safety_filter: F,
    sink: S,
    config: SyncPipelineConfig,
    manifold: Option<Box<dyn ConstraintManifold + Send>>,
    q: Vec<f64>,
    q_next: Vec<f64>,
    dq: Vec<f64>,
    q_ref: Vec<f64>,
    qdot_ref: Vec<f64>,
    dq_ref: Vec<f64>,
    ddq_ref: Vec<f64>,
    dq_cmd: Vec<f64>,
    time_s: f64,
    last_planner_eval_s: f64,
    force_planner_eval: bool,
    goal: Option<PipelineGoal>,
    goal_revision: u64,
    next_plan_id: u64,
    active_trajectory: Option<ActiveTrajectory>,
    stats: PipelineStatsSnapshot,
}

impl<P, M, G, T, F, S> SyncPipeline<P, M, G, T, F, S>
where
    P: PerceptionIngest,
    M: TrajectoryMonitor,
    G: GlobalPlannerStage,
    T: TimeParameterizerStage,
    F: ReactiveSafetyFilter,
    S: CommandSink,
{
    /// Constructs a new [`SyncPipeline`] initialized to configuration `q_init`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        scene: WorldScene,
        q_init: Configuration,
        perception: P,
        monitor: M,
        planner: G,
        parameterizer: T,
        safety_filter: F,
        sink: S,
        config: SyncPipelineConfig,
    ) -> Result<Self, PipelineError> {
        scene.model().validate_configuration(q_init.as_slice())?;
        let nq = scene.model().nq();
        let nv = scene.model().nv();
        let rev = scene.scene_revision();
        Ok(Self {
            scene,
            perception,
            monitor,
            planner,
            parameterizer,
            safety_filter,
            sink,
            config,
            manifold: None,
            q: q_init.0.clone(),
            q_next: q_init.0.clone(),
            dq: vec![0.0; nv],
            q_ref: q_init.0,
            qdot_ref: vec![0.0; nq],
            dq_ref: vec![0.0; nv],
            ddq_ref: vec![0.0; nq],
            dq_cmd: vec![0.0; nv],
            time_s: 0.0,
            last_planner_eval_s: -config.planner_period_s.abs(),
            force_planner_eval: true,
            goal: None,
            goal_revision: 0,
            next_plan_id: 1,
            active_trajectory: None,
            stats: PipelineStatsSnapshot {
                latest_scene_revision: rev,
                ..PipelineStatsSnapshot::default()
            },
        })
    }

    /// Attaches an optional holonomic [`ConstraintManifold`] enforced during safety filtering.
    pub fn with_manifold(mut self, manifold: Box<dyn ConstraintManifold + Send>) -> Self {
        self.manifold = Some(manifold);
        self
    }

    /// Assigns a new pipeline goal and marks the next tick for immediate evaluation/planning.
    pub fn set_goal(&mut self, goal: PipelineGoal) {
        self.goal = Some(goal);
        self.goal_revision += 1;
        self.active_trajectory = None;
        self.force_planner_eval = true;
    }

    /// Clears the current goal and switches to holding the current configuration.
    pub fn clear_goal(&mut self) {
        self.goal = None;
        self.goal_revision += 1;
        self.active_trajectory = Some(ActiveTrajectory::hold(
            self.stats.latest_plan_id,
            self.scene.scene_revision(),
            self.goal_revision,
            self.time_s,
            self.q.clone(),
        ));
    }

    /// Overwrites measured state `(q, dq)` (for external plant feedback when `integrate_state == false`).
    pub fn set_state(&mut self, q: &[f64], dq: &[f64]) -> Result<(), PipelineError> {
        self.scene.model().validate_configuration(q)?;
        let nv = self.scene.model().nv();
        if dq.len() != nv {
            return Err(PipelineError::Robot(RobotError::WrongDof {
                expected: nv,
                actual: dq.len(),
            }));
        }
        self.q.copy_from_slice(q);
        self.dq.copy_from_slice(dq);
        Ok(())
    }

    /// Immutable reference to the owned [`WorldScene`].
    #[inline]
    pub fn scene(&self) -> &WorldScene {
        &self.scene
    }

    /// Mutable reference to the owned [`WorldScene`] (flags immediate monitor check on next tick).
    #[inline]
    pub fn scene_mut(&mut self) -> &mut WorldScene {
        self.force_planner_eval = true;
        &mut self.scene
    }

    /// Current joint positions `q`.
    #[inline]
    pub fn q(&self) -> &[f64] {
        &self.q
    }

    /// Current joint velocities `dq`.
    #[inline]
    pub fn dq(&self) -> &[f64] {
        &self.dq
    }

    /// Accumulated simulation time in seconds.
    #[inline]
    pub fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Immutable reference to the command sink.
    #[inline]
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// Currently active trajectory, if any.
    #[inline]
    pub fn active_trajectory(&self) -> Option<&ActiveTrajectory> {
        self.active_trajectory.as_ref()
    }

    /// Cumulative replan/invalidation statistics.
    #[inline]
    pub fn stats(&self) -> PipelineStatsSnapshot {
        self.stats
    }

    /// Advances the complete pipeline deterministically by `dt` seconds.
    pub fn tick(&mut self, dt: f64) -> Result<TickReport, PipelineError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(PipelineError::InvalidParameter("dt must be finite and > 0"));
        }

        let scene_mutated = self.perception.ingest(&mut self.scene, self.time_s)?;
        if scene_mutated {
            self.force_planner_eval = true;
        }
        let rev_now = self.scene.scene_revision();
        if rev_now != self.stats.latest_scene_revision {
            self.force_planner_eval = true;
            self.stats.latest_scene_revision = rev_now;
        }

        let eval_due = self.force_planner_eval
            || (self.goal.is_some()
                && (self.time_s - self.last_planner_eval_s) + 1e-12
                    >= self.config.planner_period_s);

        let mut replanned = false;
        let mut horizon_status = None;

        if eval_due {
            self.last_planner_eval_s = self.time_s;
            self.force_planner_eval = false;

            let status = self.monitor.check_horizon(
                &self.scene,
                self.active_trajectory.as_ref(),
                self.time_s,
                &self.q,
                self.goal.as_ref(),
            )?;
            horizon_status = Some(status);

            let needs_plan = match status {
                HorizonStatus::NoTrajectory => self.goal.is_some(),
                HorizonStatus::Invalidated { .. } => {
                    self.stats.invalidation_count += 1;
                    self.goal.is_some()
                }
                HorizonStatus::Valid { .. } | HorizonStatus::GoalReached => false,
            };

            if needs_plan {
                if let Some(ref goal) = self.goal {
                    let start_cfg = Configuration::new(self.q.clone());
                    match self.planner.plan_waypoints(&self.scene, &start_cfg, goal) {
                        Ok(waypoints) => {
                            let plan_id = self.next_plan_id;
                            self.next_plan_id += 1;
                            let active = self.parameterizer.parameterize(
                                self.scene.model(),
                                &waypoints,
                                self.time_s,
                                rev_now,
                                self.goal_revision,
                                plan_id,
                            )?;
                            self.active_trajectory = Some(active);
                            self.stats.replan_count += 1;
                            self.stats.latest_plan_id = plan_id;
                            replanned = true;
                        }
                        Err(_) => {
                            self.stats.failed_plan_count += 1;
                            let plan_id = self.stats.latest_plan_id;
                            self.active_trajectory = Some(ActiveTrajectory::hold(
                                plan_id,
                                rev_now,
                                self.goal_revision,
                                self.time_s,
                                self.q.clone(),
                            ));
                        }
                    }
                }
            }
        }

        if let Some(ref traj) = self.active_trajectory {
            traj.sample_into(
                self.time_s,
                &mut self.q_ref,
                &mut self.qdot_ref,
                &mut self.ddq_ref,
            );
            self.scene.model().normalize_configuration(&mut self.q_ref);
            self.scene
                .model()
                .qdot_to_velocity(&self.q_ref, &self.qdot_ref, &mut self.dq_ref);
        } else {
            self.q_ref.copy_from_slice(&self.q);
            self.qdot_ref.fill(0.0);
            self.dq_ref.fill(0.0);
        }

        let manifold_ref = self
            .manifold
            .as_deref()
            .map(|m| m as &dyn ConstraintManifold);
        self.safety_filter.filter(
            self.scene.model(),
            self.scene.env(),
            &self.q,
            &self.dq,
            &self.q_ref,
            &self.dq_ref,
            manifold_ref,
            &mut self.dq_cmd,
        )?;

        self.sink
            .send_command(self.time_s, &self.q, &self.dq_cmd, dt)?;

        if self.config.integrate_state {
            self.dq.copy_from_slice(&self.dq_cmd);
            self.q_next.copy_from_slice(&self.q);
            self.scene
                .model()
                .integrate_velocity(&self.q_next, &self.dq_cmd, dt, &mut self.q);
        }
        self.time_s += dt;

        Ok(TickReport {
            time_s: self.time_s,
            plan_id: self.active_trajectory.as_ref().map_or(0, |t| t.plan_id),
            scene_revision: rev_now,
            replanned,
            horizon_status,
        })
    }
}

// ============================================================================
// SplitPipeline (Lock-Free 1 kHz RT Handle + 1-50 Hz Planner Thread)
// ============================================================================

/// Configuration for [`SplitPipeline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitPipelineConfig {
    /// Sleep interval between background perception/monitor/planner passes.
    pub planner_period: Duration,
    /// When `true`, [`RtPipelineHandle::tick`] integrates `q += dq_cmd * dt`.
    pub integrate_state: bool,
    /// When `true` and integrating state, clamps `q` to `model.dof_limits()` position bounds.
    pub clamp_to_limits: bool,
}

impl Default for SplitPipelineConfig {
    fn default() -> Self {
        Self {
            planner_period: Duration::from_millis(20),
            integrate_state: true,
            clamp_to_limits: true,
        }
    }
}

#[derive(Debug, Clone)]
struct RtControlPacket {
    plan_id: u64,
    scene_revision: u64,
    used_fallback_hold: bool,
    fallback_hold_q: Vec<f64>,
    trajectory: ActiveTrajectory,
    env: CollisionEnvironment,
}

#[derive(Debug, Clone)]
struct RtTelemetrySnapshot {
    time_s: f64,
    plan_id: u64,
    q: Vec<f64>,
    dq: Vec<f64>,
}

impl RtTelemetrySnapshot {
    fn from_state(time_s: f64, q: &[f64], nv: usize) -> Self {
        Self {
            time_s,
            plan_id: 0,
            q: q.to_vec(),
            dq: vec![0.0; nv],
        }
    }
}

struct AliveGuard(Arc<AtomicBool>);

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

enum WorkerCommand {
    SetGoal(PipelineGoal),
    ClearGoal,
    TriggerReplan,
    MutateScene(Box<dyn FnOnce(&mut WorldScene) + Send>),
    Shutdown,
}

#[derive(Default)]
struct SharedStats {
    replan_count: AtomicU64,
    invalidation_count: AtomicU64,
    failed_plan_count: AtomicU64,
    published_packets: AtomicU64,
    latest_plan_id: AtomicU64,
    latest_scene_revision: AtomicU64,
}

impl SharedStats {
    fn snapshot(&self) -> PipelineStatsSnapshot {
        PipelineStatsSnapshot {
            replan_count: self.replan_count.load(Ordering::Acquire),
            invalidation_count: self.invalidation_count.load(Ordering::Acquire),
            failed_plan_count: self.failed_plan_count.load(Ordering::Acquire),
            published_packets: self.published_packets.load(Ordering::Acquire),
            latest_plan_id: self.latest_plan_id.load(Ordering::Acquire),
            latest_scene_revision: self.latest_scene_revision.load(Ordering::Acquire),
        }
    }
}

/// Factory spawning a lock-free dual-rate [`RtPipelineHandle`] + [`PlannerHandle`].
pub struct SplitPipeline;

impl SplitPipeline {
    /// Spawns a background planner thread owning `scene` and returns the wait-free 1 kHz
    /// [`RtPipelineHandle`] alongside the non-RT [`PlannerHandle`].
    #[allow(clippy::too_many_arguments)]
    pub fn spawn<P, M, G, T, F, S>(
        mut scene: WorldScene,
        q_init: Configuration,
        mut perception: P,
        mut monitor: M,
        mut planner: G,
        mut parameterizer: T,
        safety_filter: F,
        sink: S,
        config: SplitPipelineConfig,
    ) -> Result<(RtPipelineHandle<F, S>, PlannerHandle), PipelineError>
    where
        P: PerceptionIngest + 'static,
        M: TrajectoryMonitor + 'static,
        G: GlobalPlannerStage + 'static,
        T: TimeParameterizerStage + 'static,
        F: ReactiveSafetyFilter + 'static,
        S: CommandSink + 'static,
    {
        scene.model().validate_configuration(q_init.as_slice())?;
        let model = scene.model().clone();
        let nq = model.nq();
        let nv = model.nv();
        let initial_rev = scene.scene_revision();

        let initial_packet = RtControlPacket {
            plan_id: 0,
            scene_revision: initial_rev,
            used_fallback_hold: false,
            fallback_hold_q: q_init.0.clone(),
            trajectory: ActiveTrajectory::hold(0, initial_rev, 0, 0.0, q_init.0.clone()),
            env: scene.env().clone(),
        };
        let (mut packet_tx, packet_rx) = TripleBuffer::new(initial_packet);
        let initial_telemetry = RtTelemetrySnapshot::from_state(0.0, q_init.as_slice(), nv);
        let (telemetry_tx, mut telemetry_rx) = TripleBuffer::new(initial_telemetry);

        let stats = Arc::new(SharedStats::default());
        stats
            .latest_scene_revision
            .store(initial_rev, Ordering::Release);
        let worker_stats = Arc::clone(&stats);
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let worker_shutdown = Arc::clone(&shutdown_flag);
        let worker_alive = Arc::new(AtomicBool::new(true));
        let worker_alive_thread = Arc::clone(&worker_alive);

        let (cmd_tx, cmd_rx) = mpsc::channel::<WorkerCommand>();
        let worker_q_init = q_init.0.clone();

        let join_handle = thread::Builder::new()
            .name("unrust-it-split-planner".to_string())
            .spawn(move || {
                let _alive_guard = AliveGuard(worker_alive_thread);
                let mut current_goal: Option<PipelineGoal> = None;
                let mut goal_revision: u64 = 0;
                let mut next_plan_id: u64 = 1;
                let mut active_traj: Option<ActiveTrajectory> = None;
                let mut last_scene_rev = scene.scene_revision();
                let mut last_q = worker_q_init;
                let mut last_time_s = 0.0_f64;

                while !worker_shutdown.load(Ordering::Acquire) {
                    let mut force_check = false;

                    match cmd_rx.recv_timeout(config.planner_period) {
                        Ok(first_cmd) => {
                            if telemetry_rx.try_acquire_latest() {
                                let snap = telemetry_rx.latest();
                                last_time_s = snap.time_s;
                                last_q.copy_from_slice(&snap.q);
                            }
                            let mut handle_cmd = |cmd: WorkerCommand| -> bool {
                                match cmd {
                                    WorkerCommand::SetGoal(g) => {
                                        current_goal = Some(g);
                                        goal_revision += 1;
                                        active_traj = None;
                                        force_check = true;
                                        true
                                    }
                                    WorkerCommand::ClearGoal => {
                                        current_goal = None;
                                        goal_revision += 1;
                                        active_traj = Some(ActiveTrajectory::hold(
                                            next_plan_id,
                                            scene.scene_revision(),
                                            goal_revision,
                                            last_time_s,
                                            last_q.clone(),
                                        ));
                                        force_check = true;
                                        true
                                    }
                                    WorkerCommand::TriggerReplan => {
                                        active_traj = None;
                                        force_check = true;
                                        true
                                    }
                                    WorkerCommand::MutateScene(f) => {
                                        f(&mut scene);
                                        force_check = true;
                                        true
                                    }
                                    WorkerCommand::Shutdown => false,
                                }
                            };

                            let mut keep_running = handle_cmd(first_cmd);
                            while keep_running {
                                match cmd_rx.try_recv() {
                                    Ok(cmd) => keep_running = handle_cmd(cmd),
                                    Err(mpsc::TryRecvError::Empty) => break,
                                    Err(mpsc::TryRecvError::Disconnected) => {
                                        keep_running = false;
                                    }
                                }
                            }
                            if !keep_running {
                                break;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {}
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }

                    if telemetry_rx.try_acquire_latest() {
                        let snap = telemetry_rx.latest();
                        last_time_s = snap.time_s;
                        last_q.copy_from_slice(&snap.q);
                    }

                    if perception.ingest(&mut scene, last_time_s).unwrap_or(false) {
                        force_check = true;
                    }

                    let rev_now = scene.scene_revision();
                    let scene_changed = rev_now != last_scene_rev;
                    if scene_changed {
                        last_scene_rev = rev_now;
                        force_check = true;
                        worker_stats
                            .latest_scene_revision
                            .store(rev_now, Ordering::Release);
                    }

                    let mut need_replan = false;
                    let mut publish_new_packet = false;
                    let mut fallback_hold = false;
                    let mut newly_published_plan_id: Option<u64> = None;

                    if let Some(ref goal) = current_goal {
                        let status = monitor
                            .check_horizon(
                                &scene,
                                active_traj.as_ref(),
                                last_time_s,
                                &last_q,
                                Some(goal),
                            )
                            .unwrap_or(HorizonStatus::NoTrajectory);

                        match status {
                            HorizonStatus::NoTrajectory => {
                                need_replan = true;
                            }
                            HorizonStatus::Invalidated { .. } => {
                                worker_stats
                                    .invalidation_count
                                    .fetch_add(1, Ordering::AcqRel);
                                need_replan = true;
                            }
                            HorizonStatus::Valid { .. } | HorizonStatus::GoalReached => {
                                if scene_changed {
                                    publish_new_packet = true;
                                }
                            }
                        }

                        if need_replan {
                            let start_cfg = Configuration::new(last_q.clone());
                            match planner.plan_waypoints(&scene, &start_cfg, goal) {
                                Ok(waypoints) => {
                                    if telemetry_rx.try_acquire_latest() {
                                        let snap = telemetry_rx.latest();
                                        last_time_s = snap.time_s;
                                        last_q.copy_from_slice(&snap.q);
                                    }
                                    let plan_id = next_plan_id;
                                    next_plan_id += 1;
                                    match parameterizer.parameterize(
                                        scene.model(),
                                        &waypoints,
                                        last_time_s,
                                        rev_now,
                                        goal_revision,
                                        plan_id,
                                    ) {
                                        Ok(traj) => {
                                            active_traj = Some(traj);
                                            newly_published_plan_id = Some(plan_id);
                                            publish_new_packet = true;
                                        }
                                        Err(_) => {
                                            worker_stats
                                                .failed_plan_count
                                                .fetch_add(1, Ordering::AcqRel);
                                            fallback_hold = true;
                                            publish_new_packet = true;
                                        }
                                    }
                                }
                                Err(_) => {
                                    worker_stats
                                        .failed_plan_count
                                        .fetch_add(1, Ordering::AcqRel);
                                    fallback_hold = true;
                                    publish_new_packet = true;
                                }
                            }
                        }
                    } else if scene_changed || force_check {
                        publish_new_packet = true;
                    }

                    if publish_new_packet {
                        let slot = packet_tx.write_slot();
                        slot.scene_revision = rev_now;
                        slot.env = scene.env().clone();
                        if slot.fallback_hold_q.len() != last_q.len() {
                            slot.fallback_hold_q.resize(last_q.len(), 0.0);
                        }
                        slot.fallback_hold_q.copy_from_slice(&last_q);

                        if fallback_hold || current_goal.is_none() {
                            slot.used_fallback_hold = fallback_hold;
                            let pid = worker_stats.latest_plan_id.load(Ordering::Acquire);
                            slot.plan_id = pid;
                            slot.trajectory = ActiveTrajectory::hold(
                                pid,
                                rev_now,
                                goal_revision,
                                last_time_s,
                                last_q.clone(),
                            );
                        } else if let Some(ref traj) = active_traj {
                            slot.used_fallback_hold = false;
                            slot.plan_id = traj.plan_id;
                            slot.trajectory = traj.clone();
                        }
                        packet_tx.publish();
                        if let Some(pid) = newly_published_plan_id {
                            worker_stats.replan_count.fetch_add(1, Ordering::AcqRel);
                            worker_stats.latest_plan_id.store(pid, Ordering::Release);
                        }
                        worker_stats
                            .published_packets
                            .fetch_add(1, Ordering::AcqRel);
                    }
                }
            })
            .map_err(|e| PipelineError::Stage(format!("failed to spawn planner thread: {e}")))?;

        let rt_handle = RtPipelineHandle {
            model,
            safety_filter,
            sink,
            packet_rx,
            telemetry_tx,
            worker_alive,
            manifold: None,
            q: q_init.0.clone(),
            q_next: q_init.0.clone(),
            dq: vec![0.0; nv],
            q_ref: q_init.0,
            qdot_ref: vec![0.0; nq],
            dq_ref: vec![0.0; nv],
            ddq_ref: vec![0.0; nq],
            dq_cmd: vec![0.0; nv],
            time_s: 0.0,
            integrate_state: config.integrate_state,
            active_plan_id: 0,
            active_scene_revision: initial_rev,
        };

        let planner_handle = PlannerHandle {
            cmd_tx: Some(cmd_tx),
            shutdown_flag,
            stats,
            join_handle: Some(join_handle),
        };

        Ok((rt_handle, planner_handle))
    }
}

/// Hard-RT control endpoint for [`SplitPipeline`].
///
/// Executes [`RtPipelineHandle::tick`] with **zero heap allocations**, zero mutexes, and
/// wait-free triple-buffer exchange with [`PlannerHandle`].
pub struct RtPipelineHandle<F, S>
where
    F: ReactiveSafetyFilter,
    S: CommandSink,
{
    model: MultiRobotModel,
    safety_filter: F,
    sink: S,
    packet_rx: TripleBufferConsumer<RtControlPacket>,
    telemetry_tx: TripleBufferProducer<RtTelemetrySnapshot>,
    worker_alive: Arc<AtomicBool>,
    manifold: Option<Box<dyn ConstraintManifold + Send>>,
    q: Vec<f64>,
    q_next: Vec<f64>,
    dq: Vec<f64>,
    q_ref: Vec<f64>,
    qdot_ref: Vec<f64>,
    dq_ref: Vec<f64>,
    ddq_ref: Vec<f64>,
    dq_cmd: Vec<f64>,
    time_s: f64,
    integrate_state: bool,
    active_plan_id: u64,
    active_scene_revision: u64,
}

impl<F, S> RtPipelineHandle<F, S>
where
    F: ReactiveSafetyFilter,
    S: CommandSink,
{
    /// Attaches an optional holonomic [`ConstraintManifold`] enforced inside [`Self::tick`].
    pub fn with_manifold(mut self, manifold: Box<dyn ConstraintManifold + Send>) -> Self {
        self.manifold = Some(manifold);
        self
    }

    /// Executes one strictly allocation-free 1 kHz real-time safety & command tick.
    pub fn tick(&mut self, dt: f64) -> Result<RtTickReport, PipelineError> {
        if !(dt.is_finite() && dt > 0.0) {
            return Err(PipelineError::InvalidParameter("dt must be finite and > 0"));
        }

        let acquired_new_packet = self.packet_rx.try_acquire_latest();
        let packet = self.packet_rx.latest();
        self.active_plan_id = packet.plan_id;
        self.active_scene_revision = packet.scene_revision;

        if packet.used_fallback_hold {
            let n = self.q_ref.len().min(packet.fallback_hold_q.len());
            self.q_ref[..n].copy_from_slice(&packet.fallback_hold_q[..n]);
            self.qdot_ref.fill(0.0);
            self.dq_ref.fill(0.0);
        } else {
            packet.trajectory.sample_into(
                self.time_s,
                &mut self.q_ref,
                &mut self.qdot_ref,
                &mut self.ddq_ref,
            );
            self.model.normalize_configuration(&mut self.q_ref);
            self.model
                .qdot_to_velocity(&self.q_ref, &self.qdot_ref, &mut self.dq_ref);
        }

        let manifold_ref = self
            .manifold
            .as_deref()
            .map(|m| m as &dyn ConstraintManifold);
        self.safety_filter.filter(
            &self.model,
            &packet.env,
            &self.q,
            &self.dq,
            &self.q_ref,
            &self.dq_ref,
            manifold_ref,
            &mut self.dq_cmd,
        )?;

        self.sink
            .send_command(self.time_s, &self.q, &self.dq_cmd, dt)?;

        if self.integrate_state {
            self.dq.copy_from_slice(&self.dq_cmd);
            self.q_next.copy_from_slice(&self.q);
            self.model
                .integrate_velocity(&self.q_next, &self.dq_cmd, dt, &mut self.q);
        }
        self.time_s += dt;

        // Publish pre-sized telemetry in place (strictly 0 heap allocations).
        let telem = self.telemetry_tx.write_slot();
        telem.time_s = self.time_s;
        telem.plan_id = self.active_plan_id;
        telem.q.copy_from_slice(&self.q);
        telem.dq.copy_from_slice(&self.dq);
        self.telemetry_tx.publish();

        Ok(RtTickReport {
            time_s: self.time_s,
            plan_id: self.active_plan_id,
            scene_revision: self.active_scene_revision,
            acquired_new_packet,
            used_fallback_hold: packet.used_fallback_hold,
        })
    }

    /// Overwrites measured state `(q, dq)` when driving an external plant (`integrate_state == false`).
    pub fn set_state(&mut self, q: &[f64], dq: &[f64]) -> Result<(), PipelineError> {
        self.model.validate_configuration(q)?;
        let nv = self.model.nv();
        if dq.len() != nv {
            return Err(PipelineError::Robot(RobotError::WrongDof {
                expected: nv,
                actual: dq.len(),
            }));
        }
        self.q.copy_from_slice(q);
        self.dq.copy_from_slice(dq);
        Ok(())
    }

    /// Returns `true` while the background planner worker thread has not exited or panicked.
    #[inline]
    pub fn is_worker_alive(&self) -> bool {
        self.worker_alive.load(Ordering::Acquire)
    }

    /// Current joint positions `q`.
    #[inline]
    pub fn q(&self) -> &[f64] {
        &self.q
    }

    /// Current joint velocities `dq`.
    #[inline]
    pub fn dq(&self) -> &[f64] {
        &self.dq
    }

    /// Current RT clock time in seconds.
    #[inline]
    pub fn time_s(&self) -> f64 {
        self.time_s
    }

    /// Currently active `plan_id`.
    #[inline]
    pub fn active_plan_id(&self) -> u64 {
        self.active_plan_id
    }

    /// Currently active `scene_revision`.
    #[inline]
    pub fn active_scene_revision(&self) -> u64 {
        self.active_scene_revision
    }

    /// Reference to underlying [`MultiRobotModel`].
    #[inline]
    pub fn model(&self) -> &MultiRobotModel {
        &self.model
    }

    /// Immutable reference to the command sink.
    #[inline]
    pub fn sink(&self) -> &S {
        &self.sink
    }

    /// Mutable reference to the command sink.
    #[inline]
    pub fn sink_mut(&mut self) -> &mut S {
        &mut self.sink
    }
}

/// Non-RT control & scene mutation handle for the [`SplitPipeline`] background planner thread.
pub struct PlannerHandle {
    cmd_tx: Option<mpsc::Sender<WorkerCommand>>,
    shutdown_flag: Arc<AtomicBool>,
    stats: Arc<SharedStats>,
    join_handle: Option<JoinHandle<()>>,
}

impl PlannerHandle {
    /// Submits a new [`PipelineGoal`] to the background planner and triggers immediate evaluation.
    pub fn set_goal(&self, goal: PipelineGoal) -> Result<(), PipelineError> {
        self.send_cmd(WorkerCommand::SetGoal(goal))
    }

    /// Clears the current goal and instructs the RT thread to hold position.
    pub fn clear_goal(&self) -> Result<(), PipelineError> {
        self.send_cmd(WorkerCommand::ClearGoal)
    }

    /// Requests an immediate background horizon check / replan.
    pub fn trigger_replan(&self) -> Result<(), PipelineError> {
        self.send_cmd(WorkerCommand::TriggerReplan)
    }

    /// Executes `f` synchronously against the background-owned [`WorldScene`], waking the planner
    /// immediately so dynamic obstacle additions/moves/removals trigger instant horizon checks.
    pub fn mutate_scene<F, R>(&self, f: F) -> Result<R, PipelineError>
    where
        F: FnOnce(&mut WorldScene) -> R + Send + 'static,
        R: Send + 'static,
    {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        self.send_cmd(WorkerCommand::MutateScene(Box::new(move |scene| {
            let res = f(scene);
            let _ = ack_tx.send(res);
        })))?;
        ack_rx
            .recv()
            .map_err(|_| PipelineError::PlannerDisconnected)
    }

    /// Returns a consistent snapshot of planning, invalidation, and packet counters.
    #[inline]
    pub fn stats(&self) -> PipelineStatsSnapshot {
        self.stats.snapshot()
    }

    /// Gracefully stops and joins the background planner thread.
    pub fn shutdown(mut self) {
        self.shutdown_inner();
    }

    fn send_cmd(&self, cmd: WorkerCommand) -> Result<(), PipelineError> {
        let Some(ref tx) = self.cmd_tx else {
            return Err(PipelineError::PlannerDisconnected);
        };
        tx.send(cmd).map_err(|_| PipelineError::PlannerDisconnected)
    }

    fn shutdown_inner(&mut self) {
        self.shutdown_flag.store(true, Ordering::Release);
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(WorkerCommand::Shutdown);
        }
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for PlannerHandle {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}
