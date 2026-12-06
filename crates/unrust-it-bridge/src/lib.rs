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
use std::cell::UnsafeCell;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;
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

#[derive(Serialize)]
struct JointStateMsgRef<'a> {
    stamp_s: f64,
    names: &'a [String],
    position: &'a [f64],
    velocity: &'a [f64],
}

/// [`CommandSink`] stage that publishes robot joint commands as [`JointStateMsg`] onto a
/// [`TransportBackend`] (ROS 2 / Zenoh).
pub struct BridgeCommandSink<T: TransportBackend> {
    transport: T,
    topic: String,
    joint_names: Vec<String>,
    json_buf: Vec<u8>,
    published_count: u64,
}

impl<T: TransportBackend> BridgeCommandSink<T> {
    /// Creates a new command sink publishing to `topic`.
    pub fn new(transport: T, topic: impl Into<String>, joint_names: Vec<String>) -> Self {
        Self {
            transport,
            topic: topic.into(),
            joint_names,
            json_buf: Vec::with_capacity(1024),
            published_count: 0,
        }
    }

    /// Spawns a dedicated publisher thread backed by a lock-free SPSC ring buffer so the 1 kHz
    /// [`RtBridgeCommandSink::send_command`] path performs zero heap allocations and zero mutexes.
    pub fn spawn_rt(
        transport: T,
        topic: impl Into<String>,
        joint_names: Vec<String>,
        ring_capacity: usize,
        nq: usize,
        nv: usize,
    ) -> Result<(RtBridgeCommandSink, BridgePublisherHandle), BridgeError>
    where
        T: 'static,
    {
        let cap = ring_capacity.max(8);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(UnsafeCell::new(BridgeRingSlot {
                stamp_s: 0.0,
                q: vec![0.0; nq],
                dq: vec![0.0; nv],
            }));
        }
        let shared = Arc::new(BridgeSpscRing {
            slots,
            capacity: cap,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            dropped_count: AtomicUsize::new(0),
            published_count: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        });

        let topic = topic.into();
        let worker_shared = Arc::clone(&shared);
        let thread_name = "unrust-it-bridge-pub".to_string();
        let join = thread::Builder::new()
            .name(thread_name)
            .spawn(move || {
                let mut json_buf = Vec::with_capacity(1024);
                loop {
                    let mut drained_any = false;
                    loop {
                        let tail = worker_shared.tail.0.load(Ordering::Relaxed);
                        let head = worker_shared.head.0.load(Ordering::Acquire);
                        if tail == head {
                            break;
                        }
                        drained_any = true;
                        let idx = tail % worker_shared.capacity;
                        // SAFETY: SPSC protocol guarantees only this consumer reads `[tail]`.
                        let slot = unsafe { &*worker_shared.slots[idx].get() };
                        json_buf.clear();
                        let msg = JointStateMsgRef {
                            stamp_s: slot.stamp_s,
                            names: &joint_names,
                            position: &slot.q,
                            velocity: &slot.dq,
                        };
                        if serde_json::to_writer(&mut json_buf, &msg).is_ok() {
                            let _ = transport.publish(&topic, &json_buf);
                            worker_shared.published_count.fetch_add(1, Ordering::AcqRel);
                        }
                        worker_shared
                            .tail
                            .0
                            .store(tail.wrapping_add(1), Ordering::Release);
                    }

                    if worker_shared.shutdown.load(Ordering::Acquire) {
                        // Drain one final time in case producer pushed concurrently before shutdown
                        let tail = worker_shared.tail.0.load(Ordering::Relaxed);
                        let head = worker_shared.head.0.load(Ordering::Acquire);
                        if tail == head {
                            break;
                        }
                        continue;
                    }
                    if !drained_any {
                        thread::park_timeout(Duration::from_millis(2));
                    }
                }
            })
            .map_err(|e| BridgeError::Transport(format!("failed to spawn bridge publisher: {e}")))?;

        let worker_thread = join.thread().clone();
        Ok((
            RtBridgeCommandSink {
                shared: Arc::clone(&shared),
                worker_thread,
                nq,
                nv,
            },
            BridgePublisherHandle {
                shared,
                join: Some(join),
            },
        ))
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
        self.json_buf.clear();
        let msg = JointStateMsgRef {
            stamp_s: time_s,
            names: &self.joint_names,
            position: q,
            velocity: dq,
        };
        serde_json::to_writer(&mut self.json_buf, &msg)
            .map_err(|e| PipelineError::Stage(e.to_string()))?;
        self.transport
            .publish(&self.topic, &self.json_buf)
            .map_err(|e| PipelineError::Stage(e.to_string()))?;
        self.published_count += 1;
        Ok(())
    }
}

#[repr(align(64))]
struct CachePadded<T>(T);

struct BridgeRingSlot {
    stamp_s: f64,
    q: Vec<f64>,
    dq: Vec<f64>,
}

struct BridgeSpscRing {
    slots: Vec<UnsafeCell<BridgeRingSlot>>,
    capacity: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    dropped_count: AtomicUsize,
    published_count: AtomicUsize,
    shutdown: AtomicBool,
}

// SAFETY: Slots indexed by `[tail..head)` are exclusively written by `RtBridgeCommandSink` at `head`
// before advancing `head` with `Release`, and exclusively read by the single publisher thread at `tail`
// after acquiring `head` with `Acquire`.
unsafe impl Send for BridgeSpscRing {}
unsafe impl Sync for BridgeSpscRing {}

/// Allocation-free, lock-free [`CommandSink`] enqueueing joint state commands to a background
/// [`BridgePublisherHandle`] thread over a pre-allocated SPSC ring buffer.
pub struct RtBridgeCommandSink {
    shared: Arc<BridgeSpscRing>,
    worker_thread: Thread,
    nq: usize,
    nv: usize,
}

impl CommandSink for RtBridgeCommandSink {
    fn send_command(
        &mut self,
        time_s: f64,
        q: &[f64],
        dq: &[f64],
        _dt: f64,
    ) -> Result<(), PipelineError> {
        let head = self.shared.head.0.load(Ordering::Relaxed);
        let tail = self.shared.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) >= self.shared.capacity {
            self.shared.dropped_count.fetch_add(1, Ordering::Relaxed);
            self.worker_thread.unpark();
            return Ok(());
        }
        let idx = head % self.shared.capacity;
        // SAFETY: SPSC protocol guarantees `head` is outside consumer range `[tail..head)`.
        let slot = unsafe { &mut *self.shared.slots[idx].get() };
        slot.stamp_s = time_s;
        let q_len = slot.q.len().min(self.nq).min(q.len());
        let dq_len = slot.dq.len().min(self.nv).min(dq.len());
        slot.q[..q_len].copy_from_slice(&q[..q_len]);
        slot.dq[..dq_len].copy_from_slice(&dq[..dq_len]);
        self.shared
            .head
            .0
            .store(head.wrapping_add(1), Ordering::Release);
        self.worker_thread.unpark();
        Ok(())
    }
}

/// Handle managing the background serializer/publisher thread spawned by [`BridgeCommandSink::spawn_rt`].
pub struct BridgePublisherHandle {
    shared: Arc<BridgeSpscRing>,
    join: Option<JoinHandle<()>>,
}

impl BridgePublisherHandle {
    /// Total messages serialized and published by the background thread.
    #[inline]
    pub fn published_count(&self) -> usize {
        self.shared.published_count.load(Ordering::Acquire)
    }

    /// Number of RT ticks dropped due to ring overflow.
    #[inline]
    pub fn dropped_count(&self) -> usize {
        self.shared.dropped_count.load(Ordering::Acquire)
    }

    /// Signals the background publisher thread to flush queued commands and exit cleanly.
    pub fn shutdown(mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            j.thread().unpark();
            let _ = j.join();
        }
    }
}

impl Drop for BridgePublisherHandle {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            j.thread().unpark();
            let _ = j.join();
        }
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

    #[test]
    fn rt_bridge_command_sink_delivers_nq_nv_via_spsc_ring() {
        let transport = LoopbackTransport::new();
        let (mut rt_sink, pub_handle) = BridgeCommandSink::spawn_rt(
            transport.clone(),
            "unrust/nq_nv/cmd",
            (0..8).map(|i| format!("v{i}")).collect(),
            32,
            9,
            8,
        )
        .expect("spawn RT bridge sink");

        let q = vec![0.1, -0.2, 0.5, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let dq = vec![0.3, -0.1, 0.2, -0.2, 0.1, 0.0, 0.15, -0.05];
        for step in 0..10 {
            rt_sink
                .send_command((step as f64) * 0.001, &q, &dq, 0.001)
                .unwrap();
        }
        pub_handle.shutdown();

        let mut recv = Vec::new();
        while let Some(msg) = transport
            .try_recv_json::<JointStateMsg>("unrust/nq_nv/cmd")
            .unwrap()
        {
            assert_eq!(msg.position.len(), 9);
            assert_eq!(msg.velocity.len(), 8);
            recv.push(msg);
        }
        assert_eq!(recv.len(), 10);
    }
}
