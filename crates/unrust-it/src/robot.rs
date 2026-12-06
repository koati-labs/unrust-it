//! Robot descriptions, multi-arm kinematic forests, and strongly typed configuration spaces.

use nalgebra::{
    DVector, Isometry3, Point3, Quaternion, Translation3, UnitQuaternion, UnitVector3, Vector3,
};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;
use thiserror::Error;

/// Strongly typed identifier for a robot or manipulator in a multi-robot system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RobotId(pub u16);

/// Strongly typed dense index for a link in a [`MultiRobotModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LinkId(pub u16);

impl LinkId {
    /// Index as `usize` for slice lookups.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Strongly typed dense index for a joint in a [`MultiRobotModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JointId(pub u16);

impl JointId {
    /// Index as `usize` for slice lookups.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Strongly typed dense index for a coordinate frame in a [`MultiRobotModel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameId(pub u16);

impl FrameId {
    /// The canonical inertial world root frame (always index 0).
    pub const WORLD: Self = Self(0);

    /// Index as `usize` for slice lookups.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Strongly typed identifier for an environment obstacle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ObstacleId(pub u32);

/// Strongly typed dense index for an attached payload or tool in a [`crate::collision::CollisionEnvironment`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PayloadId(pub u16);

impl PayloadId {
    /// Index as `usize` for slice lookups.
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// A joint's inclusive limits, expressed in radians (revolute) or meters (prismatic).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointLimit {
    /// Smallest permitted joint value.
    pub min: f64,
    /// Largest permitted joint value.
    pub max: f64,
}

impl JointLimit {
    /// Creates a joint limit and rejects an inverted range.
    pub fn new(min: f64, max: f64) -> Self {
        assert!(min <= max, "joint minimum must not exceed its maximum");
        Self { min, max }
    }

    /// Creates an unbounded joint range (`[-inf, +inf]`), e.g. for continuous joints.
    pub const fn unbounded() -> Self {
        Self {
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
        }
    }

    /// Returns whether a joint value is inside this limit.
    #[inline]
    pub fn contains(&self, value: f64) -> bool {
        (self.min..=self.max).contains(&value)
    }

    /// Clamps `value` into `[self.min, self.max]`.
    #[inline]
    pub fn clamp(&self, value: f64) -> f64 {
        value.clamp(self.min, self.max)
    }

    /// Returns the midpoint of the joint range (or `0.0` if unbounded).
    #[inline]
    pub fn midpoint(&self) -> f64 {
        if self.min.is_finite() && self.max.is_finite() {
            0.5 * (self.min + self.max)
        } else {
            0.0
        }
    }

    /// Returns the width `max - min` of the joint range.
    #[inline]
    pub fn span(&self) -> f64 {
        self.max - self.min
    }
}

/// First-, second-, and third-order kinodynamic bounds for an actuated degree of freedom.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinodynamicLimits {
    /// Position limits (rad or m).
    pub position: JointLimit,
    /// Maximum absolute velocity (rad/s or m/s).
    pub max_velocity: f64,
    /// Maximum absolute acceleration (rad/s^2 or m/s^2).
    pub max_acceleration: f64,
    /// Maximum absolute jerk (rad/s^3 or m/s^3).
    pub max_jerk: f64,
    /// Maximum generalized torque or force (N*m or N).
    pub max_effort: f64,
}

impl KinodynamicLimits {
    /// Creates kinodynamic limits from position bounds with sensible default dynamic bounds.
    pub fn from_position(position: JointLimit) -> Self {
        Self {
            position,
            max_velocity: PI,
            max_acceleration: 10.0,
            max_jerk: 100.0,
            max_effort: 100.0,
        }
    }

    /// Creates fully specified kinodynamic bounds.
    pub fn new(
        position: JointLimit,
        max_velocity: f64,
        max_acceleration: f64,
        max_jerk: f64,
        max_effort: f64,
    ) -> Self {
        assert!(max_velocity >= 0.0, "max_velocity must be non-negative");
        assert!(
            max_acceleration >= 0.0,
            "max_acceleration must be non-negative"
        );
        assert!(max_jerk >= 0.0, "max_jerk must be non-negative");
        assert!(max_effort >= 0.0, "max_effort must be non-negative");
        Self {
            position,
            max_velocity,
            max_acceleration,
            max_jerk,
            max_effort,
        }
    }
}

/// A point in configuration space (C-space), one value per degree of freedom.
#[derive(Debug, Clone, PartialEq)]
pub struct Configuration(pub Vec<f64>);

impl Configuration {
    /// Creates a joint-space configuration.
    pub fn new(values: Vec<f64>) -> Self {
        Self(values)
    }

    /// Creates a zero-initialized configuration of dimension `dof`.
    pub fn zeros(dof: usize) -> Self {
        Self(vec![0.0; dof])
    }

    /// Creates a configuration from a borrowed slice.
    pub fn from_slice(slice: &[f64]) -> Self {
        Self(slice.to_vec())
    }

    /// Returns the number of degrees of freedom represented.
    #[inline]
    pub fn dof(&self) -> usize {
        self.0.len()
    }

    /// Borrows the underlying joint values as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.0
    }

    /// Mutably borrows the underlying joint values as a contiguous slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

/// Full kinodynamic joint state ($q, \dot{q}, \ddot{q}, \tau$) for dynamic manipulation.
#[derive(Debug, Clone, PartialEq)]
pub struct JointState {
    /// Generalized joint positions $q$.
    pub q: DVector<f64>,
    /// Generalized joint velocities $\dot{q}$.
    pub dq: DVector<f64>,
    /// Generalized joint accelerations $\ddot{q}$.
    pub ddq: DVector<f64>,
    /// Optional generalized joint efforts/torques $\tau$.
    pub tau: Option<DVector<f64>>,
}

impl JointState {
    /// Creates a stationary joint state at position `q`.
    pub fn from_position(q: DVector<f64>) -> Self {
        let n = q.len();
        Self {
            q,
            dq: DVector::zeros(n),
            ddq: DVector::zeros(n),
            tau: None,
        }
    }

    /// Returns the number of degrees of freedom.
    #[inline]
    pub fn dof(&self) -> usize {
        self.q.len()
    }
}

/// A target point in 3D Cartesian task space, kept distinct from a joint configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct TaskSpacePoint {
    /// Cartesian position in the robot's world frame.
    pub position: Point3<f64>,
}

impl TaskSpacePoint {
    /// Creates a Cartesian task-space point target.
    pub fn new(position: Point3<f64>) -> Self {
        Self { position }
    }
}

/// A full 6-DOF $SE(3)$ pose target for a specific coordinate frame (e.g., an arm's TCP).
#[derive(Debug, Clone, PartialEq)]
pub struct TaskPose {
    /// The frame whose world pose is targeted.
    pub frame: FrameId,
    /// Desired world-from-frame rigid transformation $T_{\text{world}}^{\text{frame}} \in SE(3)$.
    pub pose: Isometry3<f64>,
}

impl TaskPose {
    /// Creates a new $SE(3)$ task-space pose target for `frame`.
    pub fn new(frame: FrameId, pose: Isometry3<f64>) -> Self {
        Self { frame, pose }
    }
}

/// Errors raised while constructing or validating a robot or multi-robot model.
#[derive(Debug, Error, PartialEq)]
pub enum RobotError {
    /// The configuration has a different number of values than the robot DOF.
    #[error("configuration has {actual} joints, but robot has {expected} degrees of freedom")]
    WrongDof { expected: usize, actual: usize },
    /// A joint value is outside its configured limit.
    #[error("joint {joint} value {value} is outside [{min}, {max}]")]
    JointOutOfBounds {
        joint: usize,
        value: f64,
        min: f64,
        max: f64,
    },
    /// Invalid parent link or frame index when building a kinematic tree.
    #[error("invalid topological reference: {0}")]
    InvalidTopology(String),
}

/// Drive kinematic model for a planar $SE(2)$ mobile base joint (`q = [x, y, yaw]`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PlanarDrive {
    /// Omnidirectional base: `nq = 3` (`[x, y, yaw]`), `nv = 3` (`[vx, vy, omega]`).
    Holonomic,
    /// Differential-drive base: `nq = 3` (`[x, y, yaw]`), `nv = 2` (`[v_forward, omega]`).
    DiffDrive,
    /// Ackermann bicycle-model base: `nq = 3` (`[x, y, yaw]`), `nv = 2` (`[v_forward, omega]`)
    /// with steering curvature bounded by `|omega| <= |v_forward| * tan(max_steer_rad) / wheelbase`.
    Ackermann {
        /// Distance between front and rear axles (meters).
        wheelbase: f64,
        /// Maximum front-wheel steering angle (radians).
        max_steer_rad: f64,
    },
}

/// Articulation type of a joint connecting a parent link to a child link.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JointType {
    /// Rigid weld (`nq = 0`, `nv = 0`).
    Fixed,
    /// Bounded 1-DOF rotation about `axis` in the joint frame (`nq = 1`, `nv = 1`).
    Revolute { axis: UnitVector3<f64> },
    /// Unbounded $SO(2)$ 1-DOF rotation about `axis` with $-\pi \equiv \pi$ wrap-around (`nq = 1`, `nv = 1`).
    Continuous { axis: UnitVector3<f64> },
    /// Bounded 1-DOF translation along `axis` in the joint frame (`nq = 1`, `nv = 1`).
    Prismatic { axis: UnitVector3<f64> },
    /// Planar $SE(2)$ mobile base in the joint's XY plane (`nq = 3`: `[x, y, yaw]`, `nv = 3` or `2`).
    Planar { drive: PlanarDrive },
    /// Free-floating $SE(3)$ 6-DOF joint (`nq = 7`: `[x, y, z, qx, qy, qz, qw]`, `nv = 6`: `[vx, vy, vz, wx, wy, wz]`).
    Floating,
}

impl JointType {
    /// Number of configuration coordinates (`nq`) contributed by this joint.
    #[inline]
    pub const fn nq(&self) -> usize {
        match self {
            Self::Fixed => 0,
            Self::Revolute { .. } | Self::Continuous { .. } | Self::Prismatic { .. } => 1,
            Self::Planar { .. } => 3,
            Self::Floating => 7,
        }
    }

    /// Number of velocity/tangent degrees of freedom (`nv`) contributed by this joint.
    #[inline]
    pub const fn nv(&self) -> usize {
        match self {
            Self::Fixed => 0,
            Self::Revolute { .. } | Self::Continuous { .. } | Self::Prismatic { .. } => 1,
            Self::Planar {
                drive: PlanarDrive::Holonomic,
            } => 3,
            Self::Planar {
                drive: PlanarDrive::DiffDrive | PlanarDrive::Ackermann { .. },
            } => 2,
            Self::Floating => 6,
        }
    }

    /// Number of configuration degrees of freedom contributed by this joint (alias for [`Self::nq`]).
    #[inline]
    pub const fn dof(&self) -> usize {
        self.nq()
    }

    /// Evaluates the local joint transform $T_{\text{joint}}(q_i)$ for 1-DOF or fixed joints.
    #[inline]
    pub fn local_transform(&self, q_val: f64) -> Isometry3<f64> {
        match self {
            Self::Fixed => Isometry3::identity(),
            Self::Revolute { axis } | Self::Continuous { axis } => {
                Isometry3::rotation(axis.into_inner() * q_val)
            }
            Self::Prismatic { axis } => {
                Isometry3::translation(axis.x * q_val, axis.y * q_val, axis.z * q_val)
            }
            Self::Planar { .. } => Isometry3::identity(),
            Self::Floating => Isometry3::identity(),
        }
    }

    /// Evaluates the local joint transform $T_{\text{joint}}(q_{\text{slice}})$ for any joint type.
    #[inline]
    pub fn local_transform_slice(&self, q_slice: &[f64]) -> Isometry3<f64> {
        match self {
            Self::Fixed => Isometry3::identity(),
            Self::Revolute { axis } | Self::Continuous { axis } => {
                Isometry3::rotation(axis.into_inner() * q_slice[0])
            }
            Self::Prismatic { axis } => {
                let d = q_slice[0];
                Isometry3::translation(axis.x * d, axis.y * d, axis.z * d)
            }
            Self::Planar { .. } => {
                let x = q_slice[0];
                let y = q_slice[1];
                let yaw = q_slice[2];
                Isometry3::from_parts(
                    Translation3::new(x, y, 0.0),
                    UnitQuaternion::from_axis_angle(&Vector3::z_axis(), yaw),
                )
            }
            Self::Floating => {
                let x = q_slice[0];
                let y = q_slice[1];
                let z = q_slice[2];
                let q = Quaternion::new(q_slice[6], q_slice[3], q_slice[4], q_slice[5]);
                let rot = if q.norm_squared() > 1e-24 {
                    UnitQuaternion::new_normalize(q)
                } else {
                    UnitQuaternion::identity()
                };
                Isometry3::from_parts(Translation3::new(x, y, z), rot)
            }
        }
    }

    /// Returns the local joint axis vector if this is a 1-DOF joint.
    #[inline]
    pub fn local_axis(&self) -> Option<UnitVector3<f64>> {
        match *self {
            Self::Fixed | Self::Planar { .. } | Self::Floating => None,
            Self::Revolute { axis } | Self::Continuous { axis } | Self::Prismatic { axis } => {
                Some(axis)
            }
        }
    }
}

/// Specification of a joint in a [`MultiRobotModel`].
#[derive(Debug, Clone)]
pub struct JointSpec {
    /// Human-readable joint name.
    pub name: String,
    /// Joint identifier.
    pub id: JointId,
    /// Owning robot identifier.
    pub robot: RobotId,
    /// Parent link (`None` if anchored directly to `FrameId::WORLD`).
    pub parent_link: Option<LinkId>,
    /// Child link driven by this joint.
    pub child_link: LinkId,
    /// Static origin transform from parent link (or world) to the joint frame.
    pub origin_transform: Isometry3<f64>,
    /// Joint articulation type.
    pub joint_type: JointType,
    /// Starting index into the global configuration vector `q` (`None` if `JointType::Fixed`).
    pub q_index: Option<usize>,
    /// Starting index into the global tangent velocity vector `v` (`None` if `JointType::Fixed`).
    pub v_index: Option<usize>,
    /// Kinodynamic bounds (`None` if `JointType::Fixed`).
    pub limits: Option<KinodynamicLimits>,
}

/// Specification of a rigid link in a [`MultiRobotModel`].
#[derive(Debug, Clone)]
pub struct LinkSpec {
    /// Human-readable link name.
    pub name: String,
    /// Dense link identifier (`0..num_links`).
    pub id: LinkId,
    /// Owning robot identifier.
    pub robot: RobotId,
    /// Associated coordinate frame ID in the [`FrameGraph`].
    pub frame: FrameId,
    /// Driving joint that positions this link relative to its parent.
    pub parent_joint: JointId,
    /// Parent link (`None` if root link attached to world).
    pub parent_link: Option<LinkId>,
    /// Bounding radius of the link's geometry relative to its origin (used for Lipschitz CCD bounds).
    pub bounding_radius: f64,
}

/// How a coordinate frame in [`FrameGraph`] is attached to its parent.
#[derive(Debug, Clone, Copy)]
pub enum FrameAttachment {
    /// The canonical root world frame (`FrameId::WORLD`).
    WorldRoot,
    /// Attached directly to a robot link (`LinkId`).
    Link(LinkId),
    /// Fixed offset relative to a parent frame (e.g., tool center point / TCP or camera frame).
    FixedOffset {
        parent: FrameId,
        local_pose: Isometry3<f64>,
    },
}

/// A named coordinate frame in the topological [`FrameGraph`].
#[derive(Debug, Clone)]
pub struct FrameNode {
    /// Frame identifier.
    pub id: FrameId,
    /// Human-readable frame name.
    pub name: String,
    /// Attachment rule.
    pub attachment: FrameAttachment,
    /// Closest ancestor link (`None` if attached to world without an intervening link).
    pub associated_link: Option<LinkId>,
    /// Fixed offset from `associated_link` (`Isometry3::identity()` for link frames).
    pub link_to_frame: Isometry3<f64>,
}

/// Topologically sorted coordinate frame tree supporting single-pass forward kinematics.
#[derive(Debug, Clone)]
pub struct FrameGraph {
    nodes: Vec<FrameNode>,
}

impl Default for FrameGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameGraph {
    /// Creates a new frame graph initialized with `FrameId::WORLD` at index 0.
    pub fn new() -> Self {
        Self {
            nodes: vec![FrameNode {
                id: FrameId::WORLD,
                name: "world".to_string(),
                attachment: FrameAttachment::WorldRoot,
                associated_link: None,
                link_to_frame: Isometry3::identity(),
            }],
        }
    }

    /// Total number of frames in the graph (including `FrameId::WORLD`).
    #[inline]
    pub fn num_frames(&self) -> usize {
        self.nodes.len()
    }

    /// Returns the slice of all frame nodes in topological order.
    #[inline]
    pub fn nodes(&self) -> &[FrameNode] {
        &self.nodes
    }

    /// Returns a specific frame node by ID.
    #[inline]
    pub fn node(&self, id: FrameId) -> Option<&FrameNode> {
        self.nodes.get(id.index())
    }

    /// Finds a frame ID by name.
    pub fn find_by_name(&self, name: &str) -> Option<FrameId> {
        self.nodes.iter().find(|n| n.name == name).map(|n| n.id)
    }
}

/// A named subset of joints, links, and end-effector frames (e.g., `"left_arm"`, `"right_arm"`, `"dual_arms"`).
#[derive(Debug, Clone)]
pub struct PlanningGroup {
    /// Group name.
    pub name: String,
    /// Actuated joints included in this group.
    pub joints: Vec<JointId>,
    /// Indices into the full system configuration vector `q`.
    pub q_indices: Vec<usize>,
    /// Indices into the full system tangent velocity vector `v`.
    pub v_indices: Vec<usize>,
    /// Links that move when this group's joints change.
    pub active_links: Vec<LinkId>,
    /// End-effector or tool frames controlled by this group.
    pub end_effectors: Vec<FrameId>,
}

impl PlanningGroup {
    /// Number of configuration coordinates (`q_indices.len()`) in this group.
    #[inline]
    pub fn dof(&self) -> usize {
        self.q_indices.len()
    }

    /// Number of tangent velocity DOFs (`v_indices.len()`) in this group.
    #[inline]
    pub fn nv(&self) -> usize {
        self.v_indices.len()
    }

    /// Extracts this group's joint values from a full-system configuration `full_q`.
    pub fn extract_group_q(&self, full_q: &[f64], out_group_q: &mut [f64]) {
        assert_eq!(out_group_q.len(), self.q_indices.len());
        for (dst, &q_idx) in out_group_q.iter_mut().zip(&self.q_indices) {
            *dst = full_q[q_idx];
        }
    }

    /// Writes this group's joint values into a full-system configuration `full_q`.
    pub fn inject_group_q(&self, group_q: &[f64], full_q: &mut [f64]) {
        assert_eq!(group_q.len(), self.q_indices.len());
        for (&src, &q_idx) in group_q.iter().zip(&self.q_indices) {
            full_q[q_idx] = src;
        }
    }

    /// Forms a composite multi-arm `PlanningGroup` by taking the ordered union of `self` and `other`.
    pub fn union(&self, name: impl Into<String>, other: &Self) -> Self {
        let mut joints = self.joints.clone();
        for &j in &other.joints {
            if !joints.contains(&j) {
                joints.push(j);
            }
        }
        let mut q_indices = self.q_indices.clone();
        for &q_idx in &other.q_indices {
            if !q_indices.contains(&q_idx) {
                q_indices.push(q_idx);
            }
        }
        let mut v_indices = self.v_indices.clone();
        for &v_idx in &other.v_indices {
            if !v_indices.contains(&v_idx) {
                v_indices.push(v_idx);
            }
        }
        let mut active_links = self.active_links.clone();
        for &link in &other.active_links {
            if !active_links.contains(&link) {
                active_links.push(link);
            }
        }
        let mut end_effectors = self.end_effectors.clone();
        for &ee in &other.end_effectors {
            if !end_effectors.contains(&ee) {
                end_effectors.push(ee);
            }
        }
        Self {
            name: name.into(),
            joints,
            q_indices,
            v_indices,
            active_links,
            end_effectors,
        }
    }
}

pub use crate::collision::AttachedPayload;

/// Immutable topological and kinodynamic description of a single- or multi-arm robotic system.
///
/// `MultiRobotModel` is `Send + Sync` and separates immutable robot structure from
/// per-thread [`crate::kinematics::TransformBuffer`] and [`crate::collision::CollisionWorkspace`] scratchpads.
#[derive(Debug, Clone)]
pub struct MultiRobotModel {
    links: Vec<LinkSpec>,
    joints: Vec<JointSpec>,
    frame_graph: FrameGraph,
    /// Actuated joint IDs in order of `q_index` (`0..nq`). Multi-DOF joints repeat their `JointId`.
    actuated_joints: Vec<JointId>,
    /// Local coordinate offset within the owning joint for each `q_idx` (`0..nq`).
    q_local_offsets: Vec<usize>,
    /// Actuated joint IDs in order of `v_index` (`0..nv`).
    v_joints: Vec<JointId>,
    /// Local tangent velocity offset within the owning joint for each `v_idx` (`0..nv`).
    v_local_offsets: Vec<usize>,
    /// Per-configuration-coordinate kinodynamic limits in order of `q_index` (`0..nq`).
    dof_limits: Vec<KinodynamicLimits>,
    /// Per-velocity-DOF kinodynamic limits in order of `v_index` (`0..nv`).
    v_limits: Vec<KinodynamicLimits>,
    /// Named planning groups (e.g. individual arms, dual-arm composites, mobile manipulators).
    groups: Vec<PlanningGroup>,
    /// Flattened `num_links * nq` boolean table: `ancestor_dof_mask[link * nq + q_idx]`
    /// is `true` iff configuration coordinate `q_idx` is on the kinematic path from World to `link`.
    ancestor_dof_mask: Vec<bool>,
    /// Flattened `num_links * nv` boolean table: `ancestor_v_mask[link * nv + v_idx]`
    /// is `true` iff velocity DOF `v_idx` is on the kinematic path from World to `link`.
    ancestor_v_mask: Vec<bool>,
    /// Flattened `num_links * nq` upper-bound lever arms $L_{i,k}$ (meters/rad or meters/m)
    /// for C-space Lipschitz continuous collision detection.
    lever_arm_bounds: Vec<f64>,
}

impl Default for MultiRobotModel {
    fn default() -> Self {
        Self::new()
    }
}

impl MultiRobotModel {
    /// Creates an empty multi-robot model with `FrameId::WORLD`.
    pub fn new() -> Self {
        Self {
            links: Vec::new(),
            joints: Vec::new(),
            frame_graph: FrameGraph::new(),
            actuated_joints: Vec::new(),
            q_local_offsets: Vec::new(),
            v_joints: Vec::new(),
            v_local_offsets: Vec::new(),
            dof_limits: Vec::new(),
            v_limits: Vec::new(),
            groups: Vec::new(),
            ancestor_dof_mask: Vec::new(),
            ancestor_v_mask: Vec::new(),
            lever_arm_bounds: Vec::new(),
        }
    }

    /// Total number of configuration coordinates `nq` across all robots in the model.
    #[inline]
    pub fn nq(&self) -> usize {
        self.actuated_joints.len()
    }

    /// Total number of velocity/tangent degrees of freedom `nv` across all robots in the model.
    #[inline]
    pub fn nv(&self) -> usize {
        self.v_joints.len()
    }

    /// Total number of actuated configuration coordinates (alias for [`Self::nq`]).
    #[inline]
    pub fn dof(&self) -> usize {
        self.nq()
    }

    /// Total number of rigid links across all robots in the model.
    #[inline]
    pub fn num_links(&self) -> usize {
        self.links.len()
    }

    /// Total number of joints (including fixed joints).
    #[inline]
    pub fn num_joints(&self) -> usize {
        self.joints.len()
    }

    /// Returns all link specifications in topological order (`parent < child`).
    #[inline]
    pub fn links(&self) -> &[LinkSpec] {
        &self.links
    }

    /// Returns a specific link specification.
    #[inline]
    pub fn link(&self, id: LinkId) -> &LinkSpec {
        &self.links[id.index()]
    }

    /// Returns all joint specifications in topological order.
    #[inline]
    pub fn joints(&self) -> &[JointSpec] {
        &self.joints
    }

    /// Returns a specific joint specification.
    #[inline]
    pub fn joint(&self, id: JointId) -> &JointSpec {
        &self.joints[id.index()]
    }

    /// Returns the coordinate frame graph.
    #[inline]
    pub fn frame_graph(&self) -> &FrameGraph {
        &self.frame_graph
    }

    /// Returns the per-configuration-coordinate kinodynamic limits slice (length = `self.nq()`).
    #[inline]
    pub fn dof_limits(&self) -> &[KinodynamicLimits] {
        &self.dof_limits
    }

    /// Returns the per-velocity-DOF kinodynamic limits slice (length = `self.nv()`).
    #[inline]
    pub fn v_limits(&self) -> &[KinodynamicLimits] {
        &self.v_limits
    }

    /// Returns the actuated joint ID for configuration index `q_idx`.
    #[inline]
    pub fn actuated_joint(&self, q_idx: usize) -> JointId {
        self.actuated_joints[q_idx]
    }

    /// Returns the local coordinate offset within the owning joint for configuration index `q_idx`.
    #[inline]
    pub fn q_local_offset(&self, q_idx: usize) -> usize {
        self.q_local_offsets[q_idx]
    }

    /// Returns the actuated joint ID for velocity DOF index `v_idx`.
    #[inline]
    pub fn v_joint(&self, v_idx: usize) -> JointId {
        self.v_joints[v_idx]
    }

    /// Returns the local tangent velocity offset within the owning joint for velocity DOF `v_idx`.
    #[inline]
    pub fn v_local_offset(&self, v_idx: usize) -> usize {
        self.v_local_offsets[v_idx]
    }

    /// Returns `true` if velocity DOF `v_idx` is a kinematic ancestor of `link`.
    #[inline]
    pub fn is_v_ancestor_of_link(&self, link: LinkId, v_idx: usize) -> bool {
        self.ancestor_v_mask[link.index() * self.nv() + v_idx]
    }

    /// Returns `true` if configuration coordinate `q_idx` is a continuous $SO(2)$ angle
    /// (either a `Continuous` joint or the yaw coordinate of a `Planar` joint).
    #[inline]
    pub fn is_q_continuous_angle(&self, q_idx: usize) -> bool {
        let joint = &self.joints[self.actuated_joints[q_idx].index()];
        match joint.joint_type {
            JointType::Continuous { .. } => true,
            JointType::Planar { .. } => self.q_local_offsets[q_idx] == 2,
            _ => false,
        }
    }

    /// Returns all registered planning groups.
    #[inline]
    pub fn groups(&self) -> &[PlanningGroup] {
        &self.groups
    }

    /// Finds a planning group by name.
    pub fn group_by_name(&self, name: &str) -> Option<&PlanningGroup> {
        self.groups.iter().find(|g| g.name == name)
    }

    /// Finds a link ID by name.
    pub fn link_by_name(&self, name: &str) -> Option<LinkId> {
        self.links.iter().find(|l| l.name == name).map(|l| l.id)
    }

    /// Returns `true` if actuated DOF `q_idx` is a kinematic ancestor of `link`.
    #[inline]
    pub fn is_dof_ancestor_of_link(&self, link: LinkId, q_idx: usize) -> bool {
        self.ancestor_dof_mask[link.index() * self.dof() + q_idx]
    }

    /// Returns the Lipschitz lever-arm bound $L_{i,k}$ of `link` with respect to actuated DOF `q_idx`.
    #[inline]
    pub fn lever_arm_bound(&self, link: LinkId, q_idx: usize) -> f64 {
        self.lever_arm_bounds[link.index() * self.dof() + q_idx]
    }

    /// Computes an upper bound on the maximum workspace displacement (meters) of any point
    /// on `link` when moving linearly in C-space from `q0` to `q1`.
    #[inline]
    pub fn max_link_displacement(&self, link: LinkId, q0: &[f64], q1: &[f64]) -> f64 {
        let dof = self.dof();
        let row = &self.lever_arm_bounds[link.index() * dof..(link.index() + 1) * dof];
        let mut disp = 0.0;
        for (k, &lever) in row.iter().enumerate() {
            if lever > 0.0 {
                disp += lever * self.dof_distance(k, q0[k], q1[k]);
            }
        }
        disp
    }

    /// Adds a new link driven by a joint attached to `parent_link` (`None` for world root).
    #[allow(clippy::too_many_arguments)]
    pub fn add_link_and_joint(
        &mut self,
        robot: RobotId,
        link_name: impl Into<String>,
        joint_name: impl Into<String>,
        parent_link: Option<LinkId>,
        origin_transform: Isometry3<f64>,
        joint_type: JointType,
        limits: Option<KinodynamicLimits>,
        bounding_radius: f64,
    ) -> Result<(LinkId, JointId, FrameId), RobotError> {
        if let Some(parent) = parent_link {
            if parent.index() >= self.links.len() {
                return Err(RobotError::InvalidTopology(format!(
                    "parent link index {} out of bounds (num_links = {})",
                    parent.0,
                    self.links.len()
                )));
            }
        }

        let link_id = LinkId(self.links.len() as u16);
        let joint_id = JointId(self.joints.len() as u16);
        let frame_id = FrameId(self.frame_graph.nodes.len() as u16);

        let nq_j = joint_type.nq();
        let nv_j = joint_type.nv();
        let (q_index, v_index) = if nq_j > 0 {
            let q_start = self.actuated_joints.len();
            let v_start = self.v_joints.len();
            let base_lim = limits.unwrap_or_else(|| {
                KinodynamicLimits::from_position(match joint_type {
                    JointType::Continuous { .. } => JointLimit::unbounded(),
                    JointType::Planar { .. } | JointType::Floating => JointLimit::new(-10.0, 10.0),
                    _ => JointLimit::new(-PI, PI),
                })
            });

            for offset in 0..nq_j {
                self.actuated_joints.push(joint_id);
                self.q_local_offsets.push(offset);
                let coord_lim = match joint_type {
                    JointType::Planar { .. } if offset == 2 => {
                        KinodynamicLimits::new(
                            JointLimit::unbounded(),
                            base_lim.max_velocity,
                            base_lim.max_acceleration,
                            base_lim.max_jerk,
                            base_lim.max_effort,
                        )
                    }
                    JointType::Floating if offset >= 3 => {
                        KinodynamicLimits::new(
                            JointLimit::new(-1.0 - 1e-6, 1.0 + 1e-6),
                            base_lim.max_velocity,
                            base_lim.max_acceleration,
                            base_lim.max_jerk,
                            base_lim.max_effort,
                        )
                    }
                    _ => base_lim,
                };
                self.dof_limits.push(coord_lim);
            }

            for v_off in 0..nv_j {
                self.v_joints.push(joint_id);
                self.v_local_offsets.push(v_off);
                let vel_lim = match joint_type {
                    JointType::Planar { .. } | JointType::Floating => KinodynamicLimits::new(
                        JointLimit::unbounded(),
                        base_lim.max_velocity,
                        base_lim.max_acceleration,
                        base_lim.max_jerk,
                        base_lim.max_effort,
                    ),
                    _ => base_lim,
                };
                self.v_limits.push(vel_lim);
            }

            (Some(q_start), Some(v_start))
        } else {
            (None, None)
        };

        let link_name_str = link_name.into();
        self.frame_graph.nodes.push(FrameNode {
            id: frame_id,
            name: link_name_str.clone(),
            attachment: FrameAttachment::Link(link_id),
            associated_link: Some(link_id),
            link_to_frame: Isometry3::identity(),
        });

        self.joints.push(JointSpec {
            name: joint_name.into(),
            id: joint_id,
            robot,
            parent_link,
            child_link: link_id,
            origin_transform,
            joint_type,
            q_index,
            v_index,
            limits,
        });

        self.links.push(LinkSpec {
            name: link_name_str,
            id: link_id,
            robot,
            frame: frame_id,
            parent_joint: joint_id,
            parent_link,
            bounding_radius: bounding_radius.max(0.01),
        });

        self.rebuild_kinematic_tables();
        Ok((link_id, joint_id, frame_id))
    }

    /// Attaches a fixed coordinate frame (e.g., end-effector TCP, sensor frame) to an existing frame.
    pub fn add_fixed_frame(
        &mut self,
        name: impl Into<String>,
        parent: FrameId,
        local_pose: Isometry3<f64>,
    ) -> Result<FrameId, RobotError> {
        let Some(parent_node) = self.frame_graph.node(parent).cloned() else {
            return Err(RobotError::InvalidTopology(format!(
                "parent frame {} does not exist",
                parent.0
            )));
        };
        let frame_id = FrameId(self.frame_graph.nodes.len() as u16);
        self.frame_graph.nodes.push(FrameNode {
            id: frame_id,
            name: name.into(),
            attachment: FrameAttachment::FixedOffset { parent, local_pose },
            associated_link: parent_node.associated_link,
            link_to_frame: parent_node.link_to_frame * local_pose,
        });
        Ok(frame_id)
    }

    /// Registers (or replaces by name) a named [`PlanningGroup`] (e.g. a single arm or dual-arm subgroup).
    pub fn add_planning_group(&mut self, group: PlanningGroup) -> usize {
        if let Some(idx) = self.groups.iter().position(|g| g.name == group.name) {
            self.groups[idx] = group;
            return idx;
        }
        let idx = self.groups.len();
        self.groups.push(group);
        idx
    }

    /// Convenience helper to add an $N$-DOF serial robotic arm to the model and register its [`PlanningGroup`].
    ///
    /// Each entry in `segments` specifies `(joint_axis, link_translation, joint_limit, link_radius)`.
    pub fn add_serial_arm(
        &mut self,
        robot: RobotId,
        arm_name: impl Into<String>,
        base_pose: Isometry3<f64>,
        segments: &[(UnitVector3<f64>, Vector3<f64>, JointLimit, f64)],
        tcp_offset: Isometry3<f64>,
    ) -> Result<PlanningGroup, RobotError> {
        let arm_name = arm_name.into();
        let mut parent_link = None;
        let mut joints = Vec::with_capacity(segments.len());
        let mut q_indices = Vec::with_capacity(segments.len());
        let mut v_indices = Vec::with_capacity(segments.len());
        let mut active_links = Vec::with_capacity(segments.len());

        for (i, &(axis, translation, limit, radius)) in segments.iter().enumerate() {
            let origin = if i == 0 {
                base_pose
            } else {
                Isometry3::from_parts(translation.into(), nalgebra::UnitQuaternion::identity())
            };
            let (link_id, joint_id, _) = self.add_link_and_joint(
                robot,
                format!("{arm_name}_link_{i}"),
                format!("{arm_name}_joint_{i}"),
                parent_link,
                origin,
                JointType::Revolute { axis },
                Some(KinodynamicLimits::from_position(limit)),
                radius,
            )?;
            parent_link = Some(link_id);
            joints.push(joint_id);
            let j_spec = self.joint(joint_id);
            if let Some(q0) = j_spec.q_index {
                for off in 0..j_spec.joint_type.nq() {
                    q_indices.push(q0 + off);
                }
            }
            if let Some(v0) = j_spec.v_index {
                for off in 0..j_spec.joint_type.nv() {
                    v_indices.push(v0 + off);
                }
            }
            active_links.push(link_id);
        }

        let ee_frame = if let Some(last_link) = parent_link {
            let last_frame = self.link(last_link).frame;
            self.add_fixed_frame(format!("{arm_name}_tcp"), last_frame, tcp_offset)?
        } else {
            FrameId::WORLD
        };

        let group = PlanningGroup {
            name: arm_name,
            joints,
            q_indices,
            v_indices,
            active_links,
            end_effectors: vec![ee_frame],
        };
        self.add_planning_group(group.clone());
        Ok(group)
    }

    /// Convenience helper to add a planar mobile base (`Holonomic`, `DiffDrive`, or `Ackermann`)
    /// anchored to `FrameId::WORLD` with XY workspace limits `xy_limit` and velocity limits `vel_limit`.
    ///
    /// Returns `(chassis_link_id, base_joint_id, chassis_frame_id)` so a manipulator arm can be
    /// mounted onto `chassis_link_id` via `parent_link = Some(chassis_link_id)`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_mobile_base(
        &mut self,
        robot: RobotId,
        base_name: impl Into<String>,
        origin_pose: Isometry3<f64>,
        drive: PlanarDrive,
        xy_limit: JointLimit,
        max_velocity: f64,
        chassis_radius: f64,
    ) -> Result<(LinkId, JointId, FrameId), RobotError> {
        let base_name = base_name.into();
        let lim = KinodynamicLimits::new(xy_limit, max_velocity, max_velocity * 3.0, 30.0, 200.0);
        self.add_link_and_joint(
            robot,
            format!("{base_name}_chassis"),
            format!("{base_name}_planar_joint"),
            None,
            origin_pose,
            JointType::Planar { drive },
            Some(lim),
            chassis_radius,
        )
    }

    /// Recomputes the ancestor masks (`nq` and `nv`) and conservative Lipschitz lever-arm matrix $L_{i,k}$.
    fn rebuild_kinematic_tables(&mut self) {
        let num_links = self.links.len();
        let nq = self.nq();
        let nv = self.nv();
        self.ancestor_dof_mask = vec![false; num_links * nq];
        self.ancestor_v_mask = vec![false; num_links * nv];
        self.lever_arm_bounds = vec![0.0; num_links * nq];

        // Accumulate maximum link-to-child offset distances along the kinematic tree
        for link_idx in 0..num_links {
            // Walk up from `link_idx` to the root, summing conservative link lengths
            let mut accumulated_length = self.links[link_idx].bounding_radius;
            let mut cursor = Some(LinkId(link_idx as u16));

            while let Some(curr_link_id) = cursor {
                let curr_link = &self.links[curr_link_id.index()];
                let joint = &self.joints[curr_link.parent_joint.index()];

                if let Some(q_start) = joint.q_index {
                    let j_nq = joint.joint_type.nq();
                    for off in 0..j_nq {
                        let q_idx = q_start + off;
                        self.ancestor_dof_mask[link_idx * nq + q_idx] = true;
                        let lever = match joint.joint_type {
                            JointType::Fixed => 0.0,
                            JointType::Prismatic { .. } => 1.0,
                            JointType::Revolute { .. } | JointType::Continuous { .. } => {
                                accumulated_length.max(1e-3)
                            }
                            JointType::Planar { .. } => {
                                if off < 2 {
                                    1.0
                                } else {
                                    accumulated_length.max(1e-3)
                                }
                            }
                            JointType::Floating => {
                                if off < 3 {
                                    1.0
                                } else {
                                    // Unit quaternion delta -> angle <= 2 * ||dq||
                                    2.0 * accumulated_length.max(1e-3)
                                }
                            }
                        };
                        self.lever_arm_bounds[link_idx * nq + q_idx] = lever;
                    }
                }

                if let Some(v_start) = joint.v_index {
                    let j_nv = joint.joint_type.nv();
                    for off in 0..j_nv {
                        self.ancestor_v_mask[link_idx * nv + v_start + off] = true;
                    }
                }

                accumulated_length += joint.origin_transform.translation.vector.norm()
                    + curr_link.bounding_radius;
                cursor = curr_link.parent_link;
            }
        }
    }

    /// Returns the neutral (midpoint) configuration of the multi-robot system.
    ///
    /// For [`JointType::Floating`] joints, initializes the unit quaternion to `[0, 0, 0, 1]`.
    pub fn neutral_configuration(&self) -> Configuration {
        let mut q: Vec<f64> = self
            .dof_limits
            .iter()
            .map(|lim| lim.position.midpoint())
            .collect();
        for joint in &self.joints {
            if matches!(joint.joint_type, JointType::Floating) {
                if let Some(q0) = joint.q_index {
                    q[q0 + 3] = 0.0;
                    q[q0 + 4] = 0.0;
                    q[q0 + 5] = 0.0;
                    q[q0 + 6] = 1.0;
                }
            }
        }
        Configuration::new(q)
    }

    /// Validates that `q` has length `self.dof()` and respects all joint position limits.
    pub fn validate_configuration(&self, q: &[f64]) -> Result<(), RobotError> {
        if q.len() != self.dof() {
            return Err(RobotError::WrongDof {
                expected: self.dof(),
                actual: q.len(),
            });
        }
        for (joint_idx, (&val, lim)) in q.iter().zip(&self.dof_limits).enumerate() {
            if !lim.position.contains(val) {
                return Err(RobotError::JointOutOfBounds {
                    joint: joint_idx,
                    value: val,
                    min: lim.position.min,
                    max: lim.position.max,
                });
            }
        }
        Ok(())
    }

    /// Geodesic distance for a single configuration coordinate `q_idx` (handles $SO(2)$ wrap-around
    /// for `Continuous` joints and `Planar` yaw).
    #[inline]
    pub fn dof_distance(&self, q_idx: usize, a: f64, b: f64) -> f64 {
        if self.is_q_continuous_angle(q_idx) {
            let diff = (b - a).rem_euclid(TAU);
            if diff > PI {
                TAU - diff
            } else {
                diff
            }
        } else {
            (b - a).abs()
        }
    }

    /// Signed shortest displacement `(to - from)` for a single configuration coordinate `q_idx`
    /// (wrapped to $[-\pi, \pi]$ for `Continuous` joints and `Planar` yaw).
    #[inline]
    pub fn dof_signed_diff(&self, q_idx: usize, from: f64, to: f64) -> f64 {
        if self.is_q_continuous_angle(q_idx) {
            let mut diff = (to - from).rem_euclid(TAU);
            if diff > PI {
                diff -= TAU;
            }
            diff
        } else {
            to - from
        }
    }

    /// Manifold-aware L2 distance in C-space between `q0` and `q1`.
    pub fn distance(&self, q0: &[f64], q1: &[f64]) -> f64 {
        debug_assert_eq!(q0.len(), self.dof());
        debug_assert_eq!(q1.len(), self.dof());
        let mut sum_sq = 0.0;
        for k in 0..self.dof() {
            let d = self.dof_distance(k, q0[k], q1[k]);
            sum_sq += d * d;
        }
        sum_sq.sqrt()
    }

    /// Geodesic interpolation in C-space between `q0` and `q1` at `alpha` $\in [0, 1]$ into `out_q`.
    ///
    /// Performs $SO(2)$ shortest-arc interpolation for `Continuous` joints and `Planar` yaw,
    /// and unit-quaternion SLERP for `Floating` joints.
    pub fn interpolate(&self, q0: &[f64], q1: &[f64], alpha: f64, out_q: &mut [f64]) {
        debug_assert_eq!(q0.len(), self.nq());
        debug_assert_eq!(q1.len(), self.nq());
        debug_assert_eq!(out_q.len(), self.nq());
        for joint in &self.joints {
            let Some(qi) = joint.q_index else {
                continue;
            };
            match joint.joint_type {
                JointType::Fixed => {}
                JointType::Continuous { .. } => {
                    let diff = self.dof_signed_diff(qi, q0[qi], q1[qi]);
                    out_q[qi] = (q0[qi] + alpha * diff + PI).rem_euclid(TAU) - PI;
                }
                JointType::Revolute { .. } | JointType::Prismatic { .. } => {
                    out_q[qi] = q0[qi] + alpha * (q1[qi] - q0[qi]);
                }
                JointType::Planar { .. } => {
                    out_q[qi] = q0[qi] + alpha * (q1[qi] - q0[qi]);
                    out_q[qi + 1] = q0[qi + 1] + alpha * (q1[qi + 1] - q0[qi + 1]);
                    let dyaw = self.dof_signed_diff(qi + 2, q0[qi + 2], q1[qi + 2]);
                    out_q[qi + 2] = (q0[qi + 2] + alpha * dyaw + PI).rem_euclid(TAU) - PI;
                }
                JointType::Floating => {
                    for off in 0..3 {
                        out_q[qi + off] = q0[qi + off] + alpha * (q1[qi + off] - q0[qi + off]);
                    }
                    let qa = UnitQuaternion::new_normalize(Quaternion::new(
                        q0[qi + 6],
                        q0[qi + 3],
                        q0[qi + 4],
                        q0[qi + 5],
                    ));
                    let qb = UnitQuaternion::new_normalize(Quaternion::new(
                        q1[qi + 6],
                        q1[qi + 3],
                        q1[qi + 4],
                        q1[qi + 5],
                    ));
                    let qi_slerp = qa.slerp(&qb, alpha);
                    let c = qi_slerp.coords;
                    out_q[qi + 3] = c.x;
                    out_q[qi + 4] = c.y;
                    out_q[qi + 5] = c.z;
                    out_q[qi + 6] = c.w;
                }
            }
        }
    }

    /// Zero-allocation tangent-space integration $q_{\text{out}} = q \oplus (v \cdot \Delta t)$
    /// mapping a velocity vector `v` (length `self.nv()`) onto configuration `q` (length `self.nq()`).
    ///
    /// Handles:
    /// - `Revolute` / `Prismatic`: Euler integration clamped to position bounds.
    /// - `Continuous`: $SO(2)$ wrap-around to $[-\pi, \pi]$.
    /// - `Planar { Holonomic }`: `[x + vx*dt, y + vy*dt, wrap(yaw + omega*dt)]`.
    /// - `Planar { DiffDrive | Ackermann }`: non-holonomic heading integration
    ///   `[x + v_fwd*cos(yaw)*dt, y + v_fwd*sin(yaw)*dt, wrap(yaw + omega*dt)]`
    ///   (with Ackermann curvature clamping when configured).
    /// - `Floating`: translation Euler step + left-multiplied $SO(3)$ exponential map.
    pub fn integrate_velocity(&self, q: &[f64], v: &[f64], dt: f64, out_q: &mut [f64]) {
        debug_assert_eq!(q.len(), self.nq());
        debug_assert_eq!(v.len(), self.nv());
        debug_assert_eq!(out_q.len(), self.nq());

        for joint in &self.joints {
            let (Some(qi), Some(vi)) = (joint.q_index, joint.v_index) else {
                continue;
            };
            match joint.joint_type {
                JointType::Fixed => {}
                JointType::Revolute { .. } | JointType::Prismatic { .. } => {
                    out_q[qi] = self.dof_limits[qi].position.clamp(q[qi] + v[vi] * dt);
                }
                JointType::Continuous { .. } => {
                    out_q[qi] = (q[qi] + v[vi] * dt + PI).rem_euclid(TAU) - PI;
                }
                JointType::Planar { drive } => {
                    let yaw = q[qi + 2];
                    match drive {
                        PlanarDrive::Holonomic => {
                            out_q[qi] = self.dof_limits[qi].position.clamp(q[qi] + v[vi] * dt);
                            out_q[qi + 1] = self.dof_limits[qi + 1]
                                .position
                                .clamp(q[qi + 1] + v[vi + 1] * dt);
                            out_q[qi + 2] = (yaw + v[vi + 2] * dt + PI).rem_euclid(TAU) - PI;
                        }
                        PlanarDrive::DiffDrive => {
                            let v_fwd = v[vi];
                            let omega = v[vi + 1];
                            let (sy, cy) = yaw.sin_cos();
                            out_q[qi] =
                                self.dof_limits[qi].position.clamp(q[qi] + v_fwd * cy * dt);
                            out_q[qi + 1] = self.dof_limits[qi + 1]
                                .position
                                .clamp(q[qi + 1] + v_fwd * sy * dt);
                            out_q[qi + 2] = (yaw + omega * dt + PI).rem_euclid(TAU) - PI;
                        }
                        PlanarDrive::Ackermann {
                            wheelbase,
                            max_steer_rad,
                        } => {
                            let v_fwd = v[vi];
                            let max_omega = if wheelbase > 1e-6 {
                                v_fwd.abs() * max_steer_rad.abs().tan() / wheelbase
                            } else {
                                f64::INFINITY
                            };
                            let omega = v[vi + 1].clamp(-max_omega, max_omega);
                            let (sy, cy) = yaw.sin_cos();
                            out_q[qi] =
                                self.dof_limits[qi].position.clamp(q[qi] + v_fwd * cy * dt);
                            out_q[qi + 1] = self.dof_limits[qi + 1]
                                .position
                                .clamp(q[qi + 1] + v_fwd * sy * dt);
                            out_q[qi + 2] = (yaw + omega * dt + PI).rem_euclid(TAU) - PI;
                        }
                    }
                }
                JointType::Floating => {
                    for off in 0..3 {
                        out_q[qi + off] = self.dof_limits[qi + off]
                            .position
                            .clamp(q[qi + off] + v[vi + off] * dt);
                    }
                    let q_curr = UnitQuaternion::new_normalize(Quaternion::new(
                        q[qi + 6],
                        q[qi + 3],
                        q[qi + 4],
                        q[qi + 5],
                    ));
                    let omega_dt = Vector3::new(v[vi + 3] * dt, v[vi + 4] * dt, v[vi + 5] * dt);
                    let dq = UnitQuaternion::from_scaled_axis(omega_dt);
                    let q_next = dq * q_curr;
                    let c = q_next.coords;
                    out_q[qi + 3] = c.x;
                    out_q[qi + 4] = c.y;
                    out_q[qi + 5] = c.z;
                    out_q[qi + 6] = c.w;
                }
            }
        }
    }

    /// Zero-allocation tangent-space difference $v = q_{\text{to}} \ominus q_{\text{from}}$
    /// (length `self.nv()`) suitable for proportional joint/base reference tracking.
    pub fn configuration_velocity_diff(&self, q_from: &[f64], q_to: &[f64], out_v: &mut [f64]) {
        debug_assert_eq!(q_from.len(), self.nq());
        debug_assert_eq!(q_to.len(), self.nq());
        debug_assert_eq!(out_v.len(), self.nv());

        for joint in &self.joints {
            let (Some(qi), Some(vi)) = (joint.q_index, joint.v_index) else {
                continue;
            };
            match joint.joint_type {
                JointType::Fixed => {}
                JointType::Revolute { .. }
                | JointType::Continuous { .. }
                | JointType::Prismatic { .. } => {
                    out_v[vi] = self.dof_signed_diff(qi, q_from[qi], q_to[qi]);
                }
                JointType::Planar { drive } => {
                    let dx = q_to[qi] - q_from[qi];
                    let dy = q_to[qi + 1] - q_from[qi + 1];
                    let dyaw = self.dof_signed_diff(qi + 2, q_from[qi + 2], q_to[qi + 2]);
                    match drive {
                        PlanarDrive::Holonomic => {
                            out_v[vi] = dx;
                            out_v[vi + 1] = dy;
                            out_v[vi + 2] = dyaw;
                        }
                        PlanarDrive::DiffDrive | PlanarDrive::Ackermann { .. } => {
                            let (sy, cy) = q_from[qi + 2].sin_cos();
                            // Project planar position error onto current forward heading
                            out_v[vi] = dx * cy + dy * sy;
                            out_v[vi + 1] = dyaw;
                        }
                    }
                }
                JointType::Floating => {
                    for off in 0..3 {
                        out_v[vi + off] = q_to[qi + off] - q_from[qi + off];
                    }
                    let qa = UnitQuaternion::new_normalize(Quaternion::new(
                        q_from[qi + 6],
                        q_from[qi + 3],
                        q_from[qi + 4],
                        q_from[qi + 5],
                    ));
                    let qb = UnitQuaternion::new_normalize(Quaternion::new(
                        q_to[qi + 6],
                        q_to[qi + 3],
                        q_to[qi + 4],
                        q_to[qi + 5],
                    ));
                    let rot_err = (qb * qa.inverse()).scaled_axis();
                    out_v[vi + 3] = rot_err.x;
                    out_v[vi + 4] = rot_err.y;
                    out_v[vi + 5] = rot_err.z;
                }
            }
        }
    }

    /// Zero-allocation mapping from coordinate time-derivative `qdot` (`nq`) at configuration `q`
    /// (`nq`) into the tangent velocity vector `out_v` (`nv`).
    pub fn qdot_to_velocity(&self, q: &[f64], qdot: &[f64], out_v: &mut [f64]) {
        debug_assert_eq!(q.len(), self.nq());
        debug_assert_eq!(qdot.len(), self.nq());
        debug_assert_eq!(out_v.len(), self.nv());

        for joint in &self.joints {
            let (Some(qi), Some(vi)) = (joint.q_index, joint.v_index) else {
                continue;
            };
            match joint.joint_type {
                JointType::Fixed => {}
                JointType::Revolute { .. }
                | JointType::Continuous { .. }
                | JointType::Prismatic { .. } => {
                    out_v[vi] = qdot[qi];
                }
                JointType::Planar { drive } => match drive {
                    PlanarDrive::Holonomic => {
                        out_v[vi] = qdot[qi];
                        out_v[vi + 1] = qdot[qi + 1];
                        out_v[vi + 2] = qdot[qi + 2];
                    }
                    PlanarDrive::DiffDrive | PlanarDrive::Ackermann { .. } => {
                        let (sy, cy) = q[qi + 2].sin_cos();
                        out_v[vi] = qdot[qi] * cy + qdot[qi + 1] * sy;
                        out_v[vi + 1] = qdot[qi + 2];
                    }
                },
                JointType::Floating => {
                    out_v[vi] = qdot[qi];
                    out_v[vi + 1] = qdot[qi + 1];
                    out_v[vi + 2] = qdot[qi + 2];
                    let q_raw = Quaternion::new(q[qi + 6], q[qi + 3], q[qi + 4], q[qi + 5]);
                    let n2 = q_raw.norm_squared();
                    let q_inv = if n2 > 1e-18 && n2.is_finite() {
                        q_raw.conjugate() / n2
                    } else {
                        Quaternion::new(1.0, 0.0, 0.0, 0.0)
                    };
                    let qdot_quat = Quaternion::new(
                        qdot[qi + 6],
                        qdot[qi + 3],
                        qdot[qi + 4],
                        qdot[qi + 5],
                    );
                    let omega = (qdot_quat * q_inv) * 2.0;
                    out_v[vi + 3] = omega.i;
                    out_v[vi + 4] = omega.j;
                    out_v[vi + 5] = omega.k;
                }
            }
        }
    }

    /// Zero-allocation in-place manifold canonicalization: wraps `Continuous` / `Planar` yaw
    /// coordinates to $[-\pi, \pi]$ and re-normalizes `Floating` unit quaternions.
    pub fn normalize_configuration(&self, q: &mut [f64]) {
        debug_assert_eq!(q.len(), self.nq());
        for joint in &self.joints {
            let Some(qi) = joint.q_index else {
                continue;
            };
            match joint.joint_type {
                JointType::Continuous { .. } => {
                    q[qi] = (q[qi] + PI).rem_euclid(TAU) - PI;
                }
                JointType::Planar { .. } => {
                    q[qi + 2] = (q[qi + 2] + PI).rem_euclid(TAU) - PI;
                }
                JointType::Floating => {
                    let n2 = q[qi + 3] * q[qi + 3]
                        + q[qi + 4] * q[qi + 4]
                        + q[qi + 5] * q[qi + 5]
                        + q[qi + 6] * q[qi + 6];
                    if n2 > 1e-12 && n2.is_finite() {
                        let inv = 1.0 / n2.sqrt();
                        q[qi + 3] *= inv;
                        q[qi + 4] *= inv;
                        q[qi + 5] *= inv;
                        q[qi + 6] *= inv;
                    } else {
                        q[qi + 3] = 0.0;
                        q[qi + 4] = 0.0;
                        q[qi + 5] = 0.0;
                        q[qi + 6] = 1.0;
                    }
                }
                _ => {}
            }
        }
    }

    /// Unwraps consecutive $SO(2)$ angles (shortest-arc continuity across $\pm\pi$) and aligns
    /// antipodal `Floating` quaternions along a waypoint sequence prior to spline fitting.
    pub fn unwrap_continuous_path(&self, waypoints: &mut [Configuration]) {
        if waypoints.is_empty() {
            return;
        }
        let nq = self.nq();
        self.normalize_configuration(&mut waypoints[0].0[..nq]);
        for i in 1..waypoints.len() {
            for q_idx in 0..nq {
                if self.is_q_continuous_angle(q_idx) {
                    let prev = waypoints[i - 1].0[q_idx];
                    let curr = waypoints[i].0[q_idx];
                    waypoints[i].0[q_idx] = prev + self.dof_signed_diff(q_idx, prev, curr);
                }
            }
            for joint in &self.joints {
                if matches!(joint.joint_type, JointType::Floating) {
                    if let Some(qi) = joint.q_index {
                        let n2 = waypoints[i].0[qi + 3].powi(2)
                            + waypoints[i].0[qi + 4].powi(2)
                            + waypoints[i].0[qi + 5].powi(2)
                            + waypoints[i].0[qi + 6].powi(2);
                        if n2 > 1e-12 && n2.is_finite() {
                            let inv = 1.0 / n2.sqrt();
                            for off in 3..7 {
                                waypoints[i].0[qi + off] *= inv;
                            }
                        } else {
                            waypoints[i].0[qi + 3] = 0.0;
                            waypoints[i].0[qi + 4] = 0.0;
                            waypoints[i].0[qi + 5] = 0.0;
                            waypoints[i].0[qi + 6] = 1.0;
                        }
                        let dot = waypoints[i - 1].0[qi + 3] * waypoints[i].0[qi + 3]
                            + waypoints[i - 1].0[qi + 4] * waypoints[i].0[qi + 4]
                            + waypoints[i - 1].0[qi + 5] * waypoints[i].0[qi + 5]
                            + waypoints[i - 1].0[qi + 6] * waypoints[i].0[qi + 6];
                        if dot < 0.0 {
                            for off in 3..7 {
                                waypoints[i].0[qi + off] = -waypoints[i].0[qi + off];
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The single- or multi-arm robot facade used by kinematics, collision checking, and planning.
///
/// Can be constructed directly from joint limits (`Robot::new`) or backed by a full
/// topological [`MultiRobotModel`] (`Robot::from_model`).
#[derive(Debug, Clone)]
pub struct Robot {
    /// Per-joint limits defining the valid portion of C-space.
    pub joint_limits: Vec<JointLimit>,
    /// The robot's current joint-space configuration.
    pub configuration: Configuration,
    /// Optional articulated multi-robot kinematic and geometric model.
    pub model: Option<Arc<MultiRobotModel>>,
}

impl Robot {
    /// Creates a robot at the midpoint of every joint limit.
    pub fn new(joint_limits: Vec<JointLimit>) -> Result<Self, RobotError> {
        let configuration =
            Configuration::new(joint_limits.iter().map(JointLimit::midpoint).collect());
        Ok(Self {
            joint_limits,
            configuration,
            model: None,
        })
    }

    /// Creates a `Robot` backed by an articulated [`MultiRobotModel`].
    pub fn from_model(model: Arc<MultiRobotModel>) -> Self {
        let joint_limits: Vec<JointLimit> =
            model.dof_limits().iter().map(|l| l.position).collect();
        let configuration = model.neutral_configuration();
        Self {
            joint_limits,
            configuration,
            model: Some(model),
        }
    }

    /// Returns the number of degrees of freedom of this robot.
    #[inline]
    pub fn dof(&self) -> usize {
        self.joint_limits.len()
    }

    /// Updates the current configuration after checking DOF and joint limits.
    pub fn set_configuration(&mut self, configuration: Configuration) -> Result<(), RobotError> {
        self.validate_configuration(&configuration)?;
        self.configuration = configuration;
        Ok(())
    }

    /// Checks whether a configuration is valid for this robot.
    pub fn validate_configuration(&self, configuration: &Configuration) -> Result<(), RobotError> {
        self.validate_slice(configuration.as_slice())
    }

    /// Checks whether a borrowed joint slice is valid for this robot.
    pub fn validate_slice(&self, q: &[f64]) -> Result<(), RobotError> {
        if q.len() != self.joint_limits.len() {
            return Err(RobotError::WrongDof {
                expected: self.joint_limits.len(),
                actual: q.len(),
            });
        }
        for (joint, (&value, limit)) in q.iter().zip(&self.joint_limits).enumerate() {
            if !limit.contains(value) {
                return Err(RobotError::JointOutOfBounds {
                    joint,
                    value,
                    min: limit.min,
                    max: limit.max,
                });
            }
        }
        Ok(())
    }
}
