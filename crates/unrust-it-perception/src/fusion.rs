//! Dual-layer real-time world fusion engine bridging 30 Hz `f32` dynamic ESDF updates and
//! 1 kHz `f64` CV-EKF near-field dynamic obstacle tracking into [`WorldScene`] and
//! [`unrust_it::pipeline`].

use crate::error::PerceptionError;
use crate::observation::CompensatedRadarDetection;
use crate::self_filter::FilteredCloudSoA;
use crate::tracker::{
    CvEkfConfig, MultiTargetCvEkf, RoiCluster, RoiClusterConfig, RoiClusterScratch,
    TrackedObstacleSnapshot, MAX_TRACKED_OBSTACLES,
};
use crate::voxel_grid::{DynamicVoxelConfig, DynamicVoxelGrid};
use nalgebra::{Isometry3, Vector3};
use parry3d::shape::SharedShape;
use std::collections::HashMap;
use unrust_it::pipeline::{TripleBuffer, TripleBufferConsumer, TripleBufferProducer};
use unrust_it::{EsdfGridF32, ObstacleHandle, ObstacleOptions, WorldScene};

/// Configuration for [`WorldFusionEngine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldFusionConfig {
    /// 30 Hz dynamic voxel grid & ESDF configuration.
    pub voxel: DynamicVoxelConfig,
    /// Near-field ROI clustering configuration (capped at ≤ 48 primitives).
    pub roi: RoiClusterConfig,
    /// 6-state CV-EKF multi-target tracker configuration.
    pub ekf: CvEkfConfig,
    /// Minimum Euclidean position change (meters) or velocity change (m/s) before updating a
    /// synced [`WorldScene`] dynamic obstacle.
    pub scene_sync_epsilon: f64,
}

impl Default for WorldFusionConfig {
    fn default() -> Self {
        Self {
            voxel: DynamicVoxelConfig::default(),
            roi: RoiClusterConfig::default(),
            ekf: CvEkfConfig::default(),
            scene_sync_epsilon: 1e-4,
        }
    }
}

/// Dual-layer real-time perception fusion engine:
///
/// - **30 Hz `f32` layer**: `i8` log-odds [`DynamicVoxelGrid`] with deduplicated 3D DDA clearing,
///   TTL decay, Radar predictive capsules, parallel 3D EDT -> `min(static_esdf, dyn_esdf)`.
/// - **1 kHz `f64` layer**: near-field ROI clustering (≤ 48 convex primitives) + 6-state CV-EKF
///   multi-target tracker published via a wait-free SPSC [`TripleBuffer`] and synced into
///   [`WorldScene`] with linear velocities for velocity-compensated CBF avoidance.
struct SyncedTrackState {
    handle: ObstacleHandle,
    position: [f64; 3],
    velocity: [f64; 3],
    radius: f64,
}

pub struct WorldFusionEngine {
    /// Fusion configuration.
    pub config: WorldFusionConfig,
    voxel_grid: DynamicVoxelGrid,
    dyn_esdf: EsdfGridF32,
    fused_esdf: EsdfGridF32,
    roi_scratch: RoiClusterScratch,
    clusters_scratch: Vec<RoiCluster>,
    tracker: MultiTargetCvEkf,
    snapshot_producer: TripleBufferProducer<TrackedObstacleSnapshot>,
    latest_snapshot: TrackedObstacleSnapshot,
    synced_tracks: HashMap<u32, SyncedTrackState>,
    stale_ids_scratch: Vec<u32>,
}

impl WorldFusionEngine {
    /// Creates a [`WorldFusionEngine`] and returns `(engine, rt_snapshot_consumer)` where
    /// `rt_snapshot_consumer` is a wait-free SPSC [`TripleBufferConsumer`] for the 1 kHz RT thread.
    pub fn new(
        config: WorldFusionConfig,
        max_roi_points: usize,
    ) -> Result<(Self, TripleBufferConsumer<TrackedObstacleSnapshot>), PerceptionError> {
        let voxel_grid = DynamicVoxelGrid::new(config.voxel)?;
        let dyn_esdf = EsdfGridF32::new(
            config.voxel.origin,
            config.voxel.voxel_size,
            config.voxel.dims,
            config.voxel.truncation_distance_m,
        );
        let fused_esdf = dyn_esdf.clone();
        let (snapshot_producer, snapshot_consumer) =
            TripleBuffer::new(TrackedObstacleSnapshot::default());

        let engine = Self {
            config,
            voxel_grid,
            dyn_esdf,
            fused_esdf,
            roi_scratch: RoiClusterScratch::with_capacity(max_roi_points),
            clusters_scratch: Vec::with_capacity(MAX_TRACKED_OBSTACLES),
            tracker: MultiTargetCvEkf::new(config.ekf),
            snapshot_producer,
            latest_snapshot: TrackedObstacleSnapshot::default(),
            synced_tracks: HashMap::with_capacity(MAX_TRACKED_OBSTACLES),
            stale_ids_scratch: Vec::with_capacity(MAX_TRACKED_OBSTACLES),
        };
        Ok((engine, snapshot_consumer))
    }

    /// Borrow the underlying 30 Hz [`DynamicVoxelGrid`].
    #[inline]
    pub fn voxel_grid(&self) -> &DynamicVoxelGrid {
        &self.voxel_grid
    }

    /// Borrow the latest dynamic-only [`EsdfGridF32`].
    #[inline]
    pub fn dynamic_esdf(&self) -> &EsdfGridF32 {
        &self.dyn_esdf
    }

    /// Borrow the latest fused `min(static_esdf, dyn_esdf)` [`EsdfGridF32`].
    #[inline]
    pub fn fused_esdf(&self) -> &EsdfGridF32 {
        &self.fused_esdf
    }

    /// Borrow the multi-target CV-EKF tracker.
    #[inline]
    pub fn tracker(&self) -> &MultiTargetCvEkf {
        &self.tracker
    }

    /// Borrow the latest published [`TrackedObstacleSnapshot`].
    #[inline]
    pub fn latest_snapshot(&self) -> &TrackedObstacleSnapshot {
        &self.latest_snapshot
    }

    /// Runs one complete perception fusion step for an optional self-filtered point cloud and
    /// optional ego-motion compensated mmWave Radar detections at `timestamp_s`:
    ///
    /// 1. Integrates cloud & radar into the 30 Hz `DynamicVoxelGrid` and decays expired TTL voxels.
    /// 2. Recomputes the dynamic 3D EDT and composites `min(static_esdf, dyn_esdf)` when
    ///    `static_esdf` is provided.
    /// 3. Runs near-field ROI clustering (≤ 48 primitives) and updates the 6-state CV-EKF tracker.
    /// 4. Publishes the updated [`TrackedObstacleSnapshot`] to the lock-free triple buffer.
    pub fn step_fusion(
        &mut self,
        sensor_origin_world: [f32; 3],
        filtered_cloud: Option<&FilteredCloudSoA>,
        radar_detections: &[CompensatedRadarDetection],
        static_esdf: Option<&EsdfGridF32>,
        timestamp_s: f64,
    ) -> Result<&TrackedObstacleSnapshot, PerceptionError> {
        if let Some(cloud) = filtered_cloud {
            self.voxel_grid
                .integrate_filtered_cloud(sensor_origin_world, cloud, timestamp_s);
        }
        if !radar_detections.is_empty() {
            self.voxel_grid
                .integrate_radar_detections(radar_detections, timestamp_s);
        }
        self.voxel_grid.decay_ttl(timestamp_s);

        // 30 Hz ESDF layer
        self.voxel_grid
            .compute_dynamic_esdf_into(&mut self.dyn_esdf)?;
        if let Some(stat) = static_esdf {
            DynamicVoxelGrid::compose_static_and_dynamic_esdf(
                stat,
                &self.dyn_esdf,
                &mut self.fused_esdf,
            )?;
        } else {
            self.fused_esdf
                .distances
                .copy_from_slice(&self.dyn_esdf.distances);
            self.fused_esdf.bump_generation();
        }

        // 1 kHz near-field ROI clustering + 6-state CV-EKF tracking
        self.clusters_scratch.clear();
        if let Some(cloud) = filtered_cloud {
            self.roi_scratch.cluster_filtered_cloud_into(
                cloud,
                &self.config.roi,
                &mut self.clusters_scratch,
            );
        }
        self.tracker
            .update(&self.clusters_scratch, radar_detections, timestamp_s);
        self.tracker
            .write_snapshot(timestamp_s, &mut self.latest_snapshot);
        self.tracker
            .publish_to_triple_buffer(timestamp_s, &mut self.snapshot_producer);

        Ok(&self.latest_snapshot)
    }

    /// Synchronizes all currently tracked dynamic obstacles into `scene` as velocity-annotated
    /// convex sphere obstacles (with `carve_esdf = false` so static ESDF stays clean).
    ///
    /// Returns `true` if any dynamic obstacle was added, updated, or removed.
    pub fn sync_tracked_obstacles_to_scene(
        &mut self,
        scene: &mut WorldScene,
    ) -> Result<bool, unrust_it::SceneError> {
        let snapshot = self.latest_snapshot;
        let active = snapshot.as_slice();
        let eps = self.config.scene_sync_epsilon.max(0.0);
        let eps_sq = eps * eps;
        let synced_tracks = &mut self.synced_tracks;
        let stale_ids = &mut self.stale_ids_scratch;

        scene.batch_update(|scene| -> Result<bool, unrust_it::SceneError> {
            let mut changed = false;

            // Remove expired tracks from WorldScene
            stale_ids.clear();
            for &track_id in synced_tracks.keys() {
                if !active.iter().any(|o| o.track_id == track_id) {
                    stale_ids.push(track_id);
                }
            }
            for stale_id in stale_ids.drain(..) {
                if let Some(prev) = synced_tracks.remove(&stale_id) {
                    let _ = scene.remove_obstacle(prev.handle);
                    changed = true;
                }
            }

            // Upsert active tracks with position, radius, and EKF linear velocity
            for obs in active {
                let rad = obs.radius.max(1e-3);
                if let Some(prev) = synced_tracks.get_mut(&obs.track_id) {
                    if scene.contains_handle(prev.handle) {
                        let dp_sq = (obs.position[0] - prev.position[0]).powi(2)
                            + (obs.position[1] - prev.position[1]).powi(2)
                            + (obs.position[2] - prev.position[2]).powi(2);
                        let dv_sq = (obs.velocity[0] - prev.velocity[0]).powi(2)
                            + (obs.velocity[1] - prev.velocity[1]).powi(2)
                            + (obs.velocity[2] - prev.velocity[2]).powi(2);
                        let dr = (rad - prev.radius).abs();
                        if dp_sq <= eps_sq && dv_sq <= eps_sq && dr <= eps {
                            continue;
                        }

                        let pose = Isometry3::translation(
                            obs.position[0],
                            obs.position[1],
                            obs.position[2],
                        );
                        let vel = Vector3::new(obs.velocity[0], obs.velocity[1], obs.velocity[2]);
                        if dr > 1e-4 {
                            scene.update_obstacle(prev.handle, SharedShape::ball(rad), pose)?;
                            prev.radius = rad;
                        } else {
                            scene.update_obstacle_pose(prev.handle, pose)?;
                        }
                        scene.set_obstacle_velocity(prev.handle, vel)?;
                        prev.position = obs.position;
                        prev.velocity = obs.velocity;
                        changed = true;
                        continue;
                    }
                    synced_tracks.remove(&obs.track_id);
                }

                let pose =
                    Isometry3::translation(obs.position[0], obs.position[1], obs.position[2]);
                let vel = Vector3::new(obs.velocity[0], obs.velocity[1], obs.velocity[2]);
                let shape = SharedShape::ball(rad);
                let name = format!("__dyn_track_{}", obs.track_id);
                let opts = ObstacleOptions {
                    carve_esdf: false,
                    ..ObstacleOptions::default()
                };
                let handle = scene.add_obstacle_with_options(name, shape, pose, opts)?;
                scene.set_obstacle_velocity(handle, vel)?;
                synced_tracks.insert(
                    obs.track_id,
                    SyncedTrackState {
                        handle,
                        position: obs.position,
                        velocity: obs.velocity,
                        radius: rad,
                    },
                );
                changed = true;
            }

            Ok(changed)
        })
    }
}
