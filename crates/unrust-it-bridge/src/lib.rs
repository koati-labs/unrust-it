//! Thin ROS 2 / Zenoh transport adapter and wire message schemas for [`unrust_it::pipeline`].
//!
//! Keeps `unrust-it` completely middleware-agnostic while providing:
//! - Standard ROS 2 / Zenoh JSON-serializable messages (`JointStateMsg`, `JointTrajectoryMsg`,
//!   `PoseStampedMsg`, `TwistMsg`, `CollisionObjectMsg`).
//! - Canonical [`TopicMap::ros2_default`] and [`TopicMap::zenoh_default`] key-expression layouts.
//! - Pluggable [`TransportBackend`] trait (with in-memory [`LoopbackTransport`] for testing and
//!   simulation, and straightforward wiring to `zenoh::Session` or `rclrs::Node`).
//! - Drop-in [`BridgePerceptionIngest`] (`PerceptionIngest`) and [`BridgeCommandSink`]
//!   (`CommandSink`) stages for [`unrust_it::SyncPipeline`] / [`unrust_it::SplitPipeline`].

use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion, Vector3};
use parry3d::shape::SharedShape;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use thiserror::Error;
use unrust_it::pipeline::{CommandSink, PerceptionIngest, PipelineError};
use unrust_it::{ObstacleHandle, WorldScene};

/// Errors raised by middleware transport adapters.
#[derive(Debug, Error)]
pub enum BridgeError {
    /// Serialization or deserialization error.
    #[error("wire codec error: {0}")]
    Codec(#[from] serde_json::Error),
    /// Transport publish or poll failure.
    #[error("transport error: {0}")]
    Transport(String),
}

/// Canonical topic / key-expression map for ROS 2 or Zenoh deployments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopicMap {
    /// Joint state feedback (`sensor_msgs/msg/JointState`).
    pub joint_states: String,
    /// Joint command output (`trajectory_msgs/msg/JointTrajectoryPoint` / velocity setpoint).
    pub joint_commands: String,
    /// Dynamic collision object updates (`moveit_msgs/msg/CollisionObject`-like).
    pub collision_objects: String,
    /// End-effector pose target (`geometry_msgs/msg/PoseStamped`).
    pub ee_pose_target: String,
    /// Mobile base velocity command (`geometry_msgs/msg/Twist`).
    pub cmd_vel: String,
}

impl TopicMap {
    /// Standard ROS 2 topic layout under `namespace` (e.g. `"/robot"` or `""`).
    pub fn ros2_default(namespace: &str) -> Self {
        let ns = namespace.trim_end_matches('/');
        Self {
            joint_states: format!("{ns}/joint_states"),
            joint_commands: format!("{ns}/unrust/joint_commands"),
            collision_objects: format!("{ns}/unrust/collision_objects"),
            ee_pose_target: format!("{ns}/unrust/ee_pose_target"),
            cmd_vel: format!("{ns}/cmd_vel"),
        }
    }

    /// Standard Zenoh key-expression layout under `prefix` (e.g. `"unrust/cell0"`).
    pub fn zenoh_default(prefix: &str) -> Self {
        let p = prefix.trim_matches('/');
        Self {
            joint_states: format!("{p}/joint_states"),
            joint_commands: format!("{p}/joint_commands"),
            collision_objects: format!("{p}/collision_objects"),
            ee_pose_target: format!("{p}/ee_pose_target"),
            cmd_vel: format!("{p}/cmd_vel"),
        }
    }
}

/// ROS 2 `sensor_msgs/msg/JointState`-compatible wire message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointStateMsg {
    /// Timestamp in seconds.
    pub stamp_s: f64,
    /// Joint names (optional for fixed-order streams).
    #[serde(default)]
    pub names: Vec<String>,
    /// Joint positions (`nq`).
    pub position: Vec<f64>,
    /// Joint velocities (`nv`).
    #[serde(default)]
    pub velocity: Vec<f64>,
}

/// Single waypoint in a [`JointTrajectoryMsg`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointTrajectoryPointMsg {
    /// Time from trajectory start (seconds).
    pub time_from_start_s: f64,
    /// Joint positions (`nq`).
    pub positions: Vec<f64>,
    /// Joint velocities (`nv`).
    #[serde(default)]
    pub velocities: Vec<f64>,
}

/// ROS 2 `trajectory_msgs/msg/JointTrajectory`-compatible wire message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JointTrajectoryMsg {
    /// Header timestamp (seconds).
    pub stamp_s: f64,
    /// Joint names.
    pub joint_names: Vec<String>,
    /// Ordered trajectory points.
    pub points: Vec<JointTrajectoryPointMsg>,
}

/// ROS 2 `geometry_msgs/msg/PoseStamped`-compatible wire message.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoseStampedMsg {
    /// Timestamp (seconds).
    pub stamp_s: f64,
    /// Reference frame ID (e.g. `"world"`).
    pub frame_id: String,
    /// Translation `[x, y, z]` in meters.
    pub position: [f64; 3],
    /// Unit quaternion `[qx, qy, qz, qw]`.
    pub orientation_xyzw: [f64; 4],
}

impl PoseStampedMsg {
    /// Converts to `nalgebra::Isometry3<f64>`.
    pub fn to_isometry(&self) -> Isometry3<f64> {
        let q = UnitQuaternion::new_normalize(Quaternion::new(
            self.orientation_xyzw[3],
            self.orientation_xyzw[0],
            self.orientation_xyzw[1],
            self.orientation_xyzw[2],
        ));
        Isometry3::from_parts(
            Translation3::new(self.position[0], self.position[1], self.position[2]),
            q,
        )
    }
}

/// ROS 2 `geometry_msgs/msg/Twist`-compatible wire message for mobile bases.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TwistMsg {
    /// Linear velocity `[vx, vy, vz]` (m/s).
    pub linear: [f64; 3],
    /// Angular velocity `[wx, wy, wz]` (rad/s).
    pub angular: [f64; 3],
}

/// Primitive geometry descriptor for [`CollisionObjectMsg`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CollisionPrimitiveMsg {
    /// Sphere with `radius` (meters).
    Sphere { radius: f64 },
    /// Axis-aligned box with full dimensions `[sx, sy, sz]` (meters).
    Box { size: [f64; 3] },
}

/// Operation code for [`CollisionObjectMsg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionObjectOp {
    /// Insert or update the named obstacle in [`WorldScene`].
    Upsert,
    /// Remove the named obstacle from [`WorldScene`].
    Remove,
}

/// Dynamic obstacle update message suitable for ROS 2 / Zenoh perception topics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CollisionObjectMsg {
    /// Unique obstacle identifier / name.
    pub id: String,
    /// Upsert or remove.
    pub operation: CollisionObjectOp,
    /// Primitive geometry (required for `Upsert`).
    pub primitive: Option<CollisionPrimitiveMsg>,
    /// World-frame position `[x, y, z]` (meters).
    pub position: [f64; 3],
    /// World-frame linear velocity `[vx, vy, vz]` (m/s) for velocity-compensated CBF.
    #[serde(default)]
    pub linear_velocity: [f64; 3],
}

/// Pluggable pub/sub transport backend (implemented by ROS 2 `rclrs`, `zenoh`, or [`LoopbackTransport`]).
pub trait TransportBackend: Send + Sync {
    /// Publishes raw UTF-8/JSON payload bytes to `topic`.
    fn publish(&self, topic: &str, payload: &[u8]) -> Result<(), BridgeError>;
    /// Non-blocking poll for the next queued message on `topic`.
    fn try_recv(&self, topic: &str) -> Result<Option<Vec<u8>>, BridgeError>;
}

/// Thread-safe in-memory pub/sub transport for deterministic tests, simulation, and local IPC.
#[derive(Debug, Default, Clone)]
pub struct LoopbackTransport {
    queues: Arc<Mutex<HashMap<String, VecDeque<Vec<u8>>>>>,
}

impl LoopbackTransport {
    /// Creates an empty [`LoopbackTransport`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Publishes a JSON-serialized message onto `topic`.
    pub fn publish_json<T: Serialize>(&self, topic: &str, msg: &T) -> Result<(), BridgeError> {
        let bytes = serde_json::to_vec(msg)?;
        self.publish(topic, &bytes)
    }

    /// Receives and deserializes the next JSON message on `topic`, if any.
    pub fn try_recv_json<T: for<'de> Deserialize<'de>>(
        &self,
        topic: &str,
    ) -> Result<Option<T>, BridgeError> {
        match self.try_recv(topic)? {
            Some(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            None => Ok(None),
        }
    }
}

impl TransportBackend for LoopbackTransport {
    fn publish(&self, topic: &str, payload: &[u8]) -> Result<(), BridgeError> {
        let mut map = self
            .queues
            .lock()
            .map_err(|_| BridgeError::Transport("loopback mutex poisoned".into()))?;
        map.entry(topic.to_string())
            .or_default()
            .push_back(payload.to_vec());
        Ok(())
    }

    fn try_recv(&self, topic: &str) -> Result<Option<Vec<u8>>, BridgeError> {
        let mut map = self
            .queues
            .lock()
            .map_err(|_| BridgeError::Transport("loopback mutex poisoned".into()))?;
        Ok(map.get_mut(topic).and_then(VecDeque::pop_front))
    }
}

/// [`PerceptionIngest`] stage that drains [`CollisionObjectMsg`] updates from a [`TransportBackend`]
/// into [`WorldScene`] (updating poses, shapes, and linear velocities for CBF avoidance).
pub struct BridgePerceptionIngest<T: TransportBackend> {
    transport: T,
    topic: String,
    handles: HashMap<String, ObstacleHandle>,
}

impl<T: TransportBackend> BridgePerceptionIngest<T> {
    /// Creates a new perception ingest bridge subscribed to `topic`.
    pub fn new(transport: T, topic: impl Into<String>) -> Self {
        Self {
            transport,
            topic: topic.into(),
            handles: HashMap::new(),
        }
    }
}

impl<T: TransportBackend> PerceptionIngest for BridgePerceptionIngest<T> {
    fn ingest(&mut self, scene: &mut WorldScene, _time_s: f64) -> Result<bool, PipelineError> {
        let mut changed = false;
        while let Some(bytes) = self
            .transport
            .try_recv(&self.topic)
            .map_err(|e| PipelineError::Stage(e.to_string()))?
        {
            let msg: CollisionObjectMsg = serde_json::from_slice(&bytes)
                .map_err(|e| PipelineError::Stage(e.to_string()))?;
            match msg.operation {
                CollisionObjectOp::Remove => {
                    if let Some(h) = self.handles.remove(&msg.id) {
                        let _ = scene.remove_obstacle(h);
                        changed = true;
                    }
                }
                CollisionObjectOp::Upsert => {
                    let pose =
                        Isometry3::translation(msg.position[0], msg.position[1], msg.position[2]);
                    let vel = Vector3::new(
                        msg.linear_velocity[0],
                        msg.linear_velocity[1],
                        msg.linear_velocity[2],
                    );
                    let shape = match msg.primitive.unwrap_or(CollisionPrimitiveMsg::Sphere {
                        radius: 0.05,
                    }) {
                        CollisionPrimitiveMsg::Sphere { radius } => {
                            SharedShape::ball(radius.max(1e-3))
                        }
                        CollisionPrimitiveMsg::Box { size } => SharedShape::cuboid(
                            (0.5 * size[0]).max(1e-3),
                            (0.5 * size[1]).max(1e-3),
                            (0.5 * size[2]).max(1e-3),
                        ),
                    };

                    if let Some(&h) = self.handles.get(&msg.id) {
                        if scene.contains_handle(h) {
                            scene.update_obstacle(h, shape, pose)?;
                            scene.set_obstacle_velocity(h, vel)?;
                            changed = true;
                            continue;
                        }
                        self.handles.remove(&msg.id);
                    }
                    let h = scene.add_obstacle(msg.id.clone(), shape, pose)?;
                    scene.set_obstacle_velocity(h, vel)?;
                    self.handles.insert(msg.id, h);
                    changed = true;
                }
            }
        }
        Ok(changed)
    }
}

/// [`CommandSink`] stage that publishes robot joint commands as [`JointStateMsg`] onto a
/// [`TransportBackend`] (ROS 2 / Zenoh).
pub struct BridgeCommandSink<T: TransportBackend> {
    transport: T,
    topic: String,
    joint_names: Vec<String>,
    published_count: u64,
}

impl<T: TransportBackend> BridgeCommandSink<T> {
    /// Creates a new command sink publishing to `topic`.
    pub fn new(transport: T, topic: impl Into<String>, joint_names: Vec<String>) -> Self {
        Self {
            transport,
            topic: topic.into(),
            joint_names,
            published_count: 0,
        }
    }

    /// Number of command messages published so far.
    #[inline]
    pub fn published_count(&self) -> u64 {
        self.published_count
    }
}

impl<T: TransportBackend> CommandSink for BridgeCommandSink<T> {
    fn send_command(
        &mut self,
        time_s: f64,
        q: &[f64],
        dq: &[f64],
        _dt: f64,
    ) -> Result<(), PipelineError> {
        let msg = JointStateMsg {
            stamp_s: time_s,
            names: self.joint_names.clone(),
            position: q.to_vec(),
            velocity: dq.to_vec(),
        };
        let bytes = serde_json::to_vec(&msg).map_err(|e| PipelineError::Stage(e.to_string()))?;
        self.transport
            .publish(&self.topic, &bytes)
            .map_err(|e| PipelineError::Stage(e.to_string()))?;
        self.published_count += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unrust_it::pipeline::{
        CbfSafetyFilter, LookaheadTrajectoryMonitor, PipelineGoal, RrtGlobalPlannerStage,
        SyncPipeline, SyncPipelineConfig, ToppraParameterizerStage,
    };
    use unrust_it::{Configuration, ReactiveServoConfig};
    use unrust_it_urdf::load_urdf_str;
    use unrust_it_urdf::presets::ARM_4DOF_URDF;

    #[test]
    fn ros2_and_zenoh_bridge_drives_sync_pipeline_over_loopback_transport() {
        let ros_topics = TopicMap::ros2_default("/cell0");
        assert_eq!(ros_topics.joint_states, "/cell0/joint_states");
        let zenoh_topics = TopicMap::zenoh_default("unrust/cell0");
        assert_eq!(zenoh_topics.collision_objects, "unrust/cell0/collision_objects");

        let transport = LoopbackTransport::new();
        let (model, env, _handle) = load_urdf_str(ARM_4DOF_URDF).unwrap();
        let dof = model.dof();
        let scene = WorldScene::new(model, env);

        // Publish a dynamic obstacle over the Zenoh topic before ticking
        transport
            .publish_json(
                &zenoh_topics.collision_objects,
                &CollisionObjectMsg {
                    id: "conveyor_box".into(),
                    operation: CollisionObjectOp::Upsert,
                    primitive: Some(CollisionPrimitiveMsg::Box {
                        size: [0.16, 0.16, 0.16],
                    }),
                    position: [0.55, 0.15, 0.45],
                    linear_velocity: [-0.2, 0.0, 0.0],
                },
            )
            .unwrap();

        let ingest = BridgePerceptionIngest::new(transport.clone(), &zenoh_topics.collision_objects);
        let sink = BridgeCommandSink::new(
            transport.clone(),
            &zenoh_topics.joint_commands,
            (0..dof).map(|i| format!("j{i}")).collect(),
        );
        let filter = CbfSafetyFilter::new(
            scene.model(),
            scene.env(),
            ReactiveServoConfig::default(),
            4.0,
        );
        let mut planner = RrtGlobalPlannerStage::default().with_fixed_seed(true);
        planner.max_iterations = 800;

        let mut pipe = SyncPipeline::new(
            scene,
            Configuration::zeros(dof),
            ingest,
            LookaheadTrajectoryMonitor::default(),
            planner,
            ToppraParameterizerStage::default(),
            filter,
            sink,
            SyncPipelineConfig::default(),
        )
        .unwrap();
        pipe.set_goal(PipelineGoal::JointTarget(Configuration::new(vec![
            0.3, -0.2, 0.25, 0.1,
        ])));

        for _ in 0..10 {
            pipe.tick(0.01).unwrap();
        }
        assert_eq!(pipe.scene().num_obstacles(), 1);
        assert_eq!(pipe.sink().published_count(), 10);

        // Read back the published JointStateMsg from the transport
        let first_cmd: JointStateMsg = transport
            .try_recv_json(&zenoh_topics.joint_commands)
            .unwrap()
            .expect("command published to Zenoh topic");
        assert_eq!(first_cmd.position.len(), dof);
        assert_eq!(first_cmd.velocity.len(), dof);
    }
}
