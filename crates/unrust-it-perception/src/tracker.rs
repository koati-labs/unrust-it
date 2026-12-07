//! 1 kHz `f64` near-field ROI clustering (≤ 48 convex primitives), 6-state Constant-Velocity
//! Extended Kalman Filter (CV-EKF) multi-target tracker, and lock-free `TripleBuffer` snapshot
//! handoff for velocity-compensated CBF avoidance.

use crate::observation::CompensatedRadarDetection;
use crate::self_filter::{FilteredCloudSoA, PointTag};
use nalgebra::{Matrix3, SMatrix, SVector, Vector3};
use unrust_it::pipeline::TripleBufferProducer;

/// Maximum number of near-field convex dynamic primitives tracked simultaneously for 1 kHz CBF.
pub const MAX_TRACKED_OBSTACLES: usize = 48;

/// Configuration for near-field ROI Euclidean clustering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoiClusterConfig {
    /// Center of the near-field Region of Interest in world coordinates (meters).
    pub roi_center: [f64; 3],
    /// Spherical ROI radius around `roi_center` (meters).
    pub roi_radius_m: f64,
    /// Euclidean neighbor distance threshold for grouping points into one cluster (meters).
    pub cluster_tolerance_m: f64,
    /// Minimum number of points required to form a valid obstacle cluster.
    pub min_points_per_cluster: usize,
    /// Maximum number of clusters emitted (clamped to [`MAX_TRACKED_OBSTACLES`]).
    pub max_clusters: usize,
    /// Minimum bounding sphere radius (meters).
    pub min_radius_m: f64,
    /// Maximum bounding sphere radius (meters).
    pub max_radius_m: f64,
    /// Conservative padding added to each cluster's bounding sphere radius (meters).
    pub radius_padding_m: f64,
}

impl Default for RoiClusterConfig {
    fn default() -> Self {
        Self {
            roi_center: [0.0, 0.0, 0.5],
            roi_radius_m: 1.5,
            cluster_tolerance_m: 0.12,
            min_points_per_cluster: 3,
            max_clusters: MAX_TRACKED_OBSTACLES,
            min_radius_m: 0.03,
            max_radius_m: 0.45,
            radius_padding_m: 0.015,
        }
    }
}

/// Near-field bounding-sphere cluster extracted from obstacle hits or occupied voxels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RoiCluster {
    /// World-space cluster centroid (meters).
    pub centroid: [f64; 3],
    /// Conservative bounding sphere radius (meters).
    pub radius: f64,
    /// Number of input points belonging to this cluster.
    pub point_count: usize,
}

/// Pre-allocated scratch buffers for zero-allocation near-field $O(N)$ spatial-hash ROI clustering.
#[derive(Debug)]
pub struct RoiClusterScratch {
    max_roi_points: usize,
    roi_points: Vec<[f64; 3]>,
    visited: Vec<u8>,
    queue: Vec<usize>,
    members: Vec<usize>,
    table_mask: usize,
    bucket_heads: Vec<i32>,
    next_point: Vec<i32>,
    point_cells: Vec<[i32; 3]>,
    touched_buckets: Vec<usize>,
}

impl Clone for RoiClusterScratch {
    fn clone(&self) -> Self {
        Self::with_capacity(self.max_roi_points)
    }
}

impl RoiClusterScratch {
    /// Pre-allocates scratch capacity for up to `max_roi_points` points inside the ROI.
    pub fn with_capacity(max_roi_points: usize) -> Self {
        let cap = max_roi_points.max(64);
        let table_size = (cap * 2).next_power_of_two().max(128);
        Self {
            max_roi_points: cap,
            roi_points: Vec::with_capacity(cap),
            visited: Vec::with_capacity(cap),
            queue: Vec::with_capacity(cap),
            members: Vec::with_capacity(cap),
            table_mask: table_size - 1,
            bucket_heads: vec![-1; table_size],
            next_point: Vec::with_capacity(cap),
            point_cells: Vec::with_capacity(cap),
            touched_buckets: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn hash_cell(cell: [i32; 3], mask: usize) -> usize {
        let h = (cell[0] as u64).wrapping_mul(73_856_093)
            ^ (cell[1] as u64).wrapping_mul(19_349_663)
            ^ (cell[2] as u64).wrapping_mul(83_492_791);
        (h as usize) & mask
    }

    /// Extracts [`PointTag::ObstacleHit`] points from `cloud` inside `config`'s ROI and clusters
    /// them into at most `config.max_clusters.min(MAX_TRACKED_OBSTACLES)` bounding spheres.
    pub fn cluster_filtered_cloud_into(
        &mut self,
        cloud: &FilteredCloudSoA,
        config: &RoiClusterConfig,
        out: &mut Vec<RoiCluster>,
    ) {
        self.roi_points.clear();
        let r_sq = config.roi_radius_m * config.roi_radius_m;
        let cx = config.roi_center[0];
        let cy = config.roi_center[1];
        let cz = config.roi_center[2];
        let cap = self.max_roi_points;

        for i in 0..cloud.len {
            if cloud.tags[i] != PointTag::ObstacleHit {
                continue;
            }
            let px = cloud.x[i] as f64;
            let py = cloud.y[i] as f64;
            let pz = cloud.z[i] as f64;
            if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
                continue;
            }
            let dx = px - cx;
            let dy = py - cy;
            let dz = pz - cz;
            if dx * dx + dy * dy + dz * dz <= r_sq && self.roi_points.len() < cap {
                self.roi_points.push([px, py, pz]);
            }
        }

        self.run_euclidean_clustering(config, out);
    }

    /// Extracts world-space `f32` points (e.g. occupied voxel centers) inside `config`'s ROI and
    /// clusters them into at most `config.max_clusters.min(MAX_TRACKED_OBSTACLES)` bounding spheres.
    pub fn cluster_points_into(
        &mut self,
        points: &[[f32; 3]],
        config: &RoiClusterConfig,
        out: &mut Vec<RoiCluster>,
    ) {
        self.roi_points.clear();
        let r_sq = config.roi_radius_m * config.roi_radius_m;
        let cx = config.roi_center[0];
        let cy = config.roi_center[1];
        let cz = config.roi_center[2];
        let cap = self.max_roi_points;

        for p in points {
            let px = p[0] as f64;
            let py = p[1] as f64;
            let pz = p[2] as f64;
            if !px.is_finite() || !py.is_finite() || !pz.is_finite() {
                continue;
            }
            let dx = px - cx;
            let dy = py - cy;
            let dz = pz - cz;
            if dx * dx + dy * dy + dz * dz <= r_sq && self.roi_points.len() < cap {
                self.roi_points.push([px, py, pz]);
            }
        }

        self.run_euclidean_clustering(config, out);
    }

    fn run_euclidean_clustering(&mut self, config: &RoiClusterConfig, out: &mut Vec<RoiCluster>) {
        out.clear();
        let n = self.roi_points.len();
        if n == 0 {
            return;
        }
        self.visited.clear();
        self.visited.resize(n, 0);
        let cell_size = config.cluster_tolerance_m.max(1e-4);
        let inv_cell = 1.0 / cell_size;
        let tol_sq = cell_size * cell_size;
        let min_pts = config.min_points_per_cluster.max(1);
        let max_out = config.max_clusters.min(MAX_TRACKED_OBSTACLES);

        // Build zero-allocation spatial hash table for O(N) 27-neighbor BFS lookups
        self.next_point.clear();
        self.next_point.resize(n, -1);
        self.point_cells.clear();
        self.touched_buckets.clear();
        let mask = self.table_mask;

        for (i, p) in self.roi_points.iter().enumerate() {
            let cell = [
                (p[0] * inv_cell).floor() as i32,
                (p[1] * inv_cell).floor() as i32,
                (p[2] * inv_cell).floor() as i32,
            ];
            self.point_cells.push(cell);
            let h = Self::hash_cell(cell, mask);
            if self.bucket_heads[h] == -1 {
                self.touched_buckets.push(h);
            }
            self.next_point[i] = self.bucket_heads[h];
            self.bucket_heads[h] = i as i32;
        }

        for start in 0..n {
            if self.visited[start] != 0 {
                continue;
            }
            self.visited[start] = 1;
            self.queue.clear();
            self.members.clear();
            self.queue.push(start);

            let mut head = 0;
            while head < self.queue.len() {
                let cur = self.queue[head];
                head += 1;
                self.members.push(cur);
                let pc = self.roi_points[cur];
                let cc = self.point_cells[cur];

                for ox in -1..=1 {
                    for oy in -1..=1 {
                        for oz in -1..=1 {
                            let ncell = [cc[0] + ox, cc[1] + oy, cc[2] + oz];
                            let h = Self::hash_cell(ncell, mask);
                            let mut j_idx = self.bucket_heads[h];
                            while j_idx >= 0 {
                                let j = j_idx as usize;
                                j_idx = self.next_point[j];
                                if self.visited[j] != 0 {
                                    continue;
                                }
                                let pj = self.roi_points[j];
                                let dx = pc[0] - pj[0];
                                let dy = pc[1] - pj[1];
                                let dz = pc[2] - pj[2];
                                if dx * dx + dy * dy + dz * dz <= tol_sq {
                                    self.visited[j] = 1;
                                    self.queue.push(j);
                                }
                            }
                        }
                    }
                }
            }

            if self.members.len() < min_pts {
                continue;
            }

            let mut sx = 0.0;
            let mut sy = 0.0;
            let mut sz = 0.0;
            for &idx in &self.members {
                let p = self.roi_points[idx];
                sx += p[0];
                sy += p[1];
                sz += p[2];
            }
            let inv = 1.0 / self.members.len() as f64;
            let centroid = [sx * inv, sy * inv, sz * inv];

            let mut max_d_sq = 0.0_f64;
            for &idx in &self.members {
                let p = self.roi_points[idx];
                let dx = p[0] - centroid[0];
                let dy = p[1] - centroid[1];
                let dz = p[2] - centroid[2];
                let d_sq = dx * dx + dy * dy + dz * dz;
                if d_sq > max_d_sq {
                    max_d_sq = d_sq;
                }
            }

            let radius = (max_d_sq.sqrt() + config.radius_padding_m)
                .clamp(config.min_radius_m, config.max_radius_m);

            out.push(RoiCluster {
                centroid,
                radius,
                point_count: self.members.len(),
            });
        }

        // Prioritize closest obstacles to the ROI center when capping at max_out (<= 48)
        let c = config.roi_center;
        out.sort_by(|a, b| {
            let da = (a.centroid[0] - c[0]).powi(2)
                + (a.centroid[1] - c[1]).powi(2)
                + (a.centroid[2] - c[2]).powi(2);
            let db = (b.centroid[0] - c[0]).powi(2)
                + (b.centroid[1] - c[1]).powi(2)
                + (b.centroid[2] - c[2]).powi(2);
            da.total_cmp(&db)
        });
        if out.len() > max_out {
            out.truncate(max_out);
        }
        for &h in &self.touched_buckets {
            self.bucket_heads[h] = -1;
        }
        self.touched_buckets.clear();
    }
}

/// Tuning parameters for [`MultiTargetCvEkf`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CvEkfConfig {
    /// White-noise acceleration process standard deviation $\sigma_a$ ($\text{m/s}^2$).
    pub process_accel_std: f64,
    /// 3D centroid position measurement standard deviation (meters).
    pub meas_pos_std: f64,
    /// mmWave Radar radial Doppler velocity measurement standard deviation (m/s).
    pub meas_doppler_std: f64,
    /// Initial position standard deviation when spawning a new track (meters).
    pub init_pos_std: f64,
    /// Initial velocity standard deviation when spawning a new track (m/s).
    pub init_vel_std: f64,
    /// Euclidean nearest-neighbor association gate (meters).
    pub association_gate_m: f64,
    /// Consecutive missed updates before deleting a stale track.
    pub max_missed_updates: u32,
    /// Minimum number of observation hits before publishing a track to the RT snapshot.
    pub min_hits_to_confirm: u32,
    /// Exponential moving average weight for updating track bounding radius.
    pub radius_ema_alpha: f64,
    /// Default bounding sphere radius for radar-only tracks (meters).
    pub default_radar_radius_m: f64,
}

impl Default for CvEkfConfig {
    fn default() -> Self {
        Self {
            process_accel_std: 2.0,
            meas_pos_std: 0.02,
            meas_doppler_std: 0.10,
            init_pos_std: 0.05,
            init_vel_std: 1.0,
            association_gate_m: 0.35,
            max_missed_updates: 15,
            min_hits_to_confirm: 1,
            radius_ema_alpha: 0.35,
            default_radar_radius_m: 0.08,
        }
    }
}

/// Single 6-state Constant-Velocity EKF track: $\mathbf{x} = [p_x, p_y, p_z, v_x, v_y, v_z]^T$.
#[derive(Debug, Clone)]
pub struct CvEkfTrack {
    /// Monotonically assigned unique track identifier.
    pub id: u32,
    /// 6-element state vector `[px, py, pz, vx, vy, vz]`.
    pub state: SVector<f64, 6>,
    /// $6 \times 6$ state error covariance matrix.
    pub cov: SMatrix<f64, 6, 6>,
    /// Conservative bounding sphere radius (meters).
    pub radius: f64,
    /// Total matched observation hits.
    pub hits: u32,
    /// Consecutive missed update cycles.
    pub missed: u32,
    /// Timestamp of the last measurement update (seconds).
    pub last_update_s: f64,
}

impl CvEkfTrack {
    /// Initializes a new track from an initial position, velocity, and radius.
    pub fn new(
        id: u32,
        pos: [f64; 3],
        vel: [f64; 3],
        radius: f64,
        timestamp_s: f64,
        cfg: &CvEkfConfig,
    ) -> Self {
        let state = SVector::<f64, 6>::new(pos[0], pos[1], pos[2], vel[0], vel[1], vel[2]);
        let p_var = cfg.init_pos_std * cfg.init_pos_std;
        let v_var = cfg.init_vel_std * cfg.init_vel_std;
        let cov = SMatrix::<f64, 6, 6>::from_diagonal(&SVector::<f64, 6>::new(
            p_var, p_var, p_var, v_var, v_var, v_var,
        ));
        Self {
            id,
            state,
            cov,
            radius,
            hits: 1,
            missed: 0,
            last_update_s: timestamp_s,
        }
    }

    /// Current estimated world position `[px, py, pz]` (meters).
    #[inline]
    pub fn position(&self) -> [f64; 3] {
        [self.state[0], self.state[1], self.state[2]]
    }

    /// Current estimated world linear velocity `[vx, vy, vz]` (m/s).
    #[inline]
    pub fn velocity(&self) -> [f64; 3] {
        [self.state[3], self.state[4], self.state[5]]
    }

    /// Constant-velocity state & covariance prediction over timestep `dt` (seconds).
    pub fn predict(&mut self, dt: f64, process_accel_std: f64) {
        if dt <= 0.0 || !dt.is_finite() {
            return;
        }
        let mut f = SMatrix::<f64, 6, 6>::identity();
        f[(0, 3)] = dt;
        f[(1, 4)] = dt;
        f[(2, 5)] = dt;

        let q_var = process_accel_std * process_accel_std;
        let dt2 = dt * dt;
        let dt3 = dt2 * dt;
        let dt4 = dt2 * dt2;

        let mut q = SMatrix::<f64, 6, 6>::zeros();
        for a in 0..3 {
            q[(a, a)] = 0.25 * dt4 * q_var;
            q[(a, a + 3)] = 0.5 * dt3 * q_var;
            q[(a + 3, a)] = 0.5 * dt3 * q_var;
            q[(a + 3, a + 3)] = dt2 * q_var;
        }

        self.state = f * self.state;
        self.cov = f * self.cov * f.transpose() + q;
        self.symmetrize_cov();
    }

    /// Re-imposes exact covariance symmetry `P = (P + P^T) / 2` to cancel floating-point drift
    /// accumulated over long-running predict/update cycles (M-3).
    #[inline]
    fn symmetrize_cov(&mut self) {
        for r in 0..6 {
            for c in (r + 1)..6 {
                let avg = 0.5 * (self.cov[(r, c)] + self.cov[(c, r)]);
                self.cov[(r, c)] = avg;
                self.cov[(c, r)] = avg;
            }
        }
    }

    /// 3D Cartesian position measurement update ($H = [I_3 \; 0_{3\times 3}]$) using Joseph-form
    /// covariance update for guaranteed symmetry and positive semi-definiteness.
    pub fn update_position(&mut self, z_pos: [f64; 3], meas_pos_std: f64) {
        let z = Vector3::new(z_pos[0], z_pos[1], z_pos[2]);
        let h_x = Vector3::new(self.state[0], self.state[1], self.state[2]);
        let y = z - h_x;

        let p_pp: Matrix3<f64> = self.cov.fixed_view::<3, 3>(0, 0).into_owned();
        let r_var = (meas_pos_std * meas_pos_std).max(1e-9);
        let s = p_pp + Matrix3::identity() * r_var;
        let Some(s_inv) = s.try_inverse() else {
            return;
        };

        // K = P * H^T * S^-1  (6x3)
        let p_ht: SMatrix<f64, 6, 3> = self.cov.fixed_view::<6, 3>(0, 0).into_owned();
        let k = p_ht * s_inv;

        self.state += k * y;

        // Joseph form: P = (I - K H) P (I - K H)^T + K R K^T
        let mut i_kh = SMatrix::<f64, 6, 6>::identity();
        for r in 0..6 {
            for c in 0..3 {
                i_kh[(r, c)] -= k[(r, c)];
            }
        }
        let k_r_kt = k * (Matrix3::identity() * r_var) * k.transpose();
        self.cov = i_kh * self.cov * i_kh.transpose() + k_r_kt;
        self.symmetrize_cov();
    }

    /// Scalar mmWave Radar radial Doppler update: $z = \hat{\mathbf{u}}_w^T \mathbf{v}$.
    pub fn update_doppler(
        &mut self,
        unit_ray_world: [f64; 3],
        radial_velocity_world_mps: f64,
        meas_doppler_std: f64,
    ) {
        if !radial_velocity_world_mps.is_finite() || !unit_ray_world.iter().all(|v| v.is_finite()) {
            return;
        }
        let norm_sq = unit_ray_world[0] * unit_ray_world[0]
            + unit_ray_world[1] * unit_ray_world[1]
            + unit_ray_world[2] * unit_ray_world[2];
        if norm_sq < 1e-12 {
            return;
        }
        let inv_n = 1.0 / norm_sq.sqrt();
        let ray = [
            unit_ray_world[0] * inv_n,
            unit_ray_world[1] * inv_n,
            unit_ray_world[2] * inv_n,
        ];

        let mut h = SMatrix::<f64, 1, 6>::zeros();
        h[(0, 3)] = ray[0];
        h[(0, 4)] = ray[1];
        h[(0, 5)] = ray[2];

        let z_pred = (h * self.state)[0];
        let innov = radial_velocity_world_mps - z_pred;

        let p_ht: SVector<f64, 6> = self.cov * h.transpose();
        let r_var = (meas_doppler_std * meas_doppler_std).max(1e-9);
        let s = (h * p_ht)[0] + r_var;
        if s <= 1e-12 || !s.is_finite() {
            return;
        }
        // 4-sigma Mahalanobis outlier gate
        if innov * innov > 16.0 * s {
            return;
        }
        let k: SVector<f64, 6> = p_ht / s;

        self.state += k * innov;
        let i_kh = SMatrix::<f64, 6, 6>::identity() - k * h;
        self.cov = i_kh * self.cov * i_kh.transpose() + (k * k.transpose()) * r_var;
        self.symmetrize_cov();
    }
}

/// Compact `Copy` representation of a tracked near-field dynamic obstacle for 1 kHz RT handoff.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct TrackedObstacle {
    /// Persistent track ID.
    pub track_id: u32,
    /// Estimated world position `[x, y, z]` (meters).
    pub position: [f64; 3],
    /// Estimated world linear velocity `[vx, vy, vz]` (m/s).
    pub velocity: [f64; 3],
    /// Bounding sphere radius (meters).
    pub radius: f64,
    /// Track confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Fixed-capacity `Copy` snapshot of up to [`MAX_TRACKED_OBSTACLES`] tracked dynamic obstacles.
///
/// Designed for zero-allocation SPSC publication via [`unrust_it::pipeline::TripleBuffer`].
#[derive(Debug, Clone, Copy)]
pub struct TrackedObstacleSnapshot {
    /// Timestamp (seconds) at which `obstacles[..len]` states are valid.
    pub timestamp_s: f64,
    /// Active obstacle count (`<= MAX_TRACKED_OBSTACLES`).
    pub len: usize,
    /// Fixed-size array of tracked obstacles.
    pub obstacles: [TrackedObstacle; MAX_TRACKED_OBSTACLES],
}

impl Default for TrackedObstacleSnapshot {
    fn default() -> Self {
        Self {
            timestamp_s: 0.0,
            len: 0,
            obstacles: [TrackedObstacle::default(); MAX_TRACKED_OBSTACLES],
        }
    }
}

impl TrackedObstacleSnapshot {
    /// Returns the slice of active tracked obstacles.
    #[inline]
    pub fn as_slice(&self) -> &[TrackedObstacle] {
        &self.obstacles[..self.len.min(MAX_TRACKED_OBSTACLES)]
    }

    /// Forward-predicts every obstacle in this snapshot to `target_time_s` using constant-velocity
    /// kinematics with zero heap allocations.
    pub fn predict_at(&self, target_time_s: f64, out: &mut TrackedObstacleSnapshot) {
        let dt = (target_time_s - self.timestamp_s).clamp(0.0, 0.5);
        out.timestamp_s = target_time_s;
        out.len = self.len.min(MAX_TRACKED_OBSTACLES);
        for i in 0..out.len {
            let mut obs = self.obstacles[i];
            obs.position[0] += obs.velocity[0] * dt;
            obs.position[1] += obs.velocity[1] * dt;
            obs.position[2] += obs.velocity[2] * dt;
            out.obstacles[i] = obs;
        }
    }
}

/// Multi-target 6-state CV-EKF tracker maintaining up to [`MAX_TRACKED_OBSTACLES`] near-field
/// dynamic primitives from fused RGB-D / LiDAR ROI clusters and mmWave Radar Doppler detections.
#[derive(Debug, Clone)]
pub struct MultiTargetCvEkf {
    /// Tracker configuration.
    pub config: CvEkfConfig,
    tracks: Vec<CvEkfTrack>,
    next_id: u32,
    last_time_s: Option<f64>,
    matched_track: Vec<bool>,
    radar_matched: Vec<bool>,
}

impl MultiTargetCvEkf {
    /// Allocates a new multi-target tracker pre-sized for [`MAX_TRACKED_OBSTACLES`] tracks.
    pub fn new(config: CvEkfConfig) -> Self {
        Self {
            config,
            tracks: Vec::with_capacity(MAX_TRACKED_OBSTACLES),
            next_id: 1,
            last_time_s: None,
            matched_track: Vec::with_capacity(MAX_TRACKED_OBSTACLES),
            radar_matched: Vec::with_capacity(MAX_TRACKED_OBSTACLES),
        }
    }

    /// Returns the currently active internal EKF tracks.
    #[inline]
    pub fn tracks(&self) -> &[CvEkfTrack] {
        &self.tracks
    }

    /// Clears all active tracks and resets timestamp state.
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.last_time_s = None;
    }

    /// Advances all tracks to `timestamp_s`, associates incoming `clusters` and
    /// `radar_detections`, updates matched CV-EKF states, spawns new tracks, and prunes stale ones.
    pub fn update(
        &mut self,
        clusters: &[RoiCluster],
        radar_detections: &[CompensatedRadarDetection],
        timestamp_s: f64,
    ) {
        let dt = self
            .last_time_s
            .map(|prev| (timestamp_s - prev).max(0.0))
            .unwrap_or(0.0);
        self.last_time_s = Some(timestamp_s);

        // 1. Predict all existing tracks forward by dt
        for tr in &mut self.tracks {
            tr.predict(dt, self.config.process_accel_std);
        }

        let gate_sq = self.config.association_gate_m * self.config.association_gate_m;
        self.matched_track.clear();
        self.matched_track.resize(self.tracks.len(), false);
        self.radar_matched.clear();
        self.radar_matched.resize(self.tracks.len(), false);

        // 2. Associate ROI clusters (3D position updates)
        for cluster in clusters {
            let mut best_idx = None;
            let mut best_d_sq = gate_sq;
            for (ti, tr) in self.tracks.iter().enumerate() {
                if self.matched_track[ti] {
                    continue;
                }
                let p = tr.position();
                let dx = p[0] - cluster.centroid[0];
                let dy = p[1] - cluster.centroid[1];
                let dz = p[2] - cluster.centroid[2];
                let d_sq = dx * dx + dy * dy + dz * dz;
                if d_sq <= best_d_sq {
                    best_d_sq = d_sq;
                    best_idx = Some(ti);
                }
            }

            if let Some(ti) = best_idx {
                self.matched_track[ti] = true;
                let tr = &mut self.tracks[ti];
                tr.update_position(cluster.centroid, self.config.meas_pos_std);
                let a = self.config.radius_ema_alpha.clamp(0.0, 1.0);
                tr.radius = (1.0 - a) * tr.radius + a * cluster.radius;
                tr.hits = tr.hits.saturating_add(1);
                tr.missed = 0;
                tr.last_update_s = timestamp_s;
            } else if self.tracks.len() < MAX_TRACKED_OBSTACLES {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1).max(1);
                self.tracks.push(CvEkfTrack::new(
                    id,
                    cluster.centroid,
                    [0.0; 3],
                    cluster.radius,
                    timestamp_s,
                    &self.config,
                ));
                self.matched_track.push(true);
                self.radar_matched.push(false);
            }
        }

        // 3. Fuse mmWave Radar detections (position + radial Doppler velocity updates)
        for det in radar_detections {
            let pos = [
                det.position_world[0] as f64,
                det.position_world[1] as f64,
                det.position_world[2] as f64,
            ];
            let raw_ray = [
                det.unit_ray_world[0] as f64,
                det.unit_ray_world[1] as f64,
                det.unit_ray_world[2] as f64,
            ];
            let vr = det.radial_velocity_world_mps as f64;
            if !pos[0].is_finite()
                || !pos[1].is_finite()
                || !pos[2].is_finite()
                || !raw_ray[0].is_finite()
                || !raw_ray[1].is_finite()
                || !raw_ray[2].is_finite()
                || !vr.is_finite()
            {
                continue;
            }
            let norm_sq =
                raw_ray[0] * raw_ray[0] + raw_ray[1] * raw_ray[1] + raw_ray[2] * raw_ray[2];
            if norm_sq < 1e-12 {
                continue;
            }
            let inv_n = 1.0 / norm_sq.sqrt();
            let ray = [raw_ray[0] * inv_n, raw_ray[1] * inv_n, raw_ray[2] * inv_n];

            let mut best_idx = None;
            let mut best_d_sq = gate_sq;
            for (ti, tr) in self.tracks.iter().enumerate() {
                if self.radar_matched[ti] {
                    continue;
                }
                let p = tr.position();
                let dx = p[0] - pos[0];
                let dy = p[1] - pos[1];
                let dz = p[2] - pos[2];
                let d_sq = dx * dx + dy * dy + dz * dz;
                if d_sq <= best_d_sq {
                    best_d_sq = d_sq;
                    best_idx = Some(ti);
                }
            }

            if let Some(ti) = best_idx {
                self.matched_track[ti] = true;
                self.radar_matched[ti] = true;
                let tr = &mut self.tracks[ti];
                tr.update_position(pos, self.config.meas_pos_std * 1.5);
                tr.update_doppler(ray, vr, self.config.meas_doppler_std);
                tr.hits = tr.hits.saturating_add(1);
                tr.missed = 0;
                tr.last_update_s = timestamp_s;
            } else if self.tracks.len() < MAX_TRACKED_OBSTACLES {
                let id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1).max(1);
                let init_vel = [ray[0] * vr, ray[1] * vr, ray[2] * vr];
                self.tracks.push(CvEkfTrack::new(
                    id,
                    pos,
                    init_vel,
                    self.config.default_radar_radius_m,
                    timestamp_s,
                    &self.config,
                ));
                self.matched_track.push(true);
                self.radar_matched.push(true);
            }
        }

        // 4. Increment miss count for unmatched tracks and prune expired ones
        for (ti, tr) in self.tracks.iter_mut().enumerate() {
            if !self.matched_track[ti] {
                tr.missed = tr.missed.saturating_add(1);
            }
        }
        let max_missed = self.config.max_missed_updates;
        self.tracks.retain(|tr| tr.missed <= max_missed);
    }

    /// Writes all confirmed tracks into `out` with zero heap allocations.
    pub fn write_snapshot(&self, timestamp_s: f64, out: &mut TrackedObstacleSnapshot) {
        out.timestamp_s = timestamp_s;
        let mut count = 0;
        for tr in &self.tracks {
            if tr.hits < self.config.min_hits_to_confirm {
                continue;
            }
            if count >= MAX_TRACKED_OBSTACLES {
                break;
            }
            out.obstacles[count] = TrackedObstacle {
                track_id: tr.id,
                position: tr.position(),
                velocity: tr.velocity(),
                radius: tr.radius,
                confidence: (tr.hits as f32 / (tr.hits as f32 + tr.missed as f32 + 1.0))
                    .clamp(0.0, 1.0),
            };
            count += 1;
        }
        out.len = count;
    }

    /// Publishes confirmed tracks directly into a lock-free [`TripleBufferProducer`] for the
    /// 1 kHz RT control thread with zero heap allocations.
    pub fn publish_to_triple_buffer(
        &self,
        timestamp_s: f64,
        producer: &mut TripleBufferProducer<TrackedObstacleSnapshot>,
    ) {
        self.write_snapshot(timestamp_s, producer.write_slot());
        producer.publish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roi_cluster_scratch_preserves_capacity_after_clone() {
        let mut scratch = RoiClusterScratch::with_capacity(128).clone();
        let pts = [[0.0_f32, 0.0, 0.0], [0.02, 0.0, 0.0], [0.0, 0.02, 0.0]];
        let mut out = Vec::new();
        scratch.cluster_points_into(&pts, &RoiClusterConfig::default(), &mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].point_count, 3);
    }

    #[test]
    fn ekf_doppler_gates_nan_zero_and_repeated_radar_hits() {
        let mut ekf = MultiTargetCvEkf::new(CvEkfConfig {
            min_hits_to_confirm: 1,
            ..Default::default()
        });
        let cluster = [RoiCluster {
            centroid: [0.5, 0.0, 0.5],
            radius: 0.1,
            point_count: 5,
        }];
        ekf.update(&cluster, &[], 0.0);

        // NaN and zero ray updates must leave state finite and unchanged
        ekf.tracks[0].update_doppler([0.0, 0.0, 0.0], 1.0, 0.1);
        ekf.tracks[0].update_doppler([f64::NAN, 0.0, 0.0], 1.0, 0.1);
        assert_eq!(ekf.tracks[0].velocity(), [0.0, 0.0, 0.0]);

        // 10 repeated radar detections at identical pose in one frame should only update the track once
        let dets = vec![
            CompensatedRadarDetection {
                position_world: [0.5, 0.0, 0.5],
                unit_ray_world: [1.0, 0.0, 0.0],
                radial_velocity_world_mps: 1.0,
                rcs_dbsm: 20.0,
            };
            10
        ];
        ekf.update(&[], &dets, 0.03);
        let vx_after_10 = ekf.tracks[0].velocity()[0];
        let p_vx_after_10 = ekf.tracks[0].cov[(3, 3)];

        let mut ekf_single = MultiTargetCvEkf::new(CvEkfConfig {
            min_hits_to_confirm: 1,
            ..Default::default()
        });
        ekf_single.update(&cluster, &[], 0.0);
        ekf_single.update(&[], &dets[..1], 0.03);
        assert!((vx_after_10 - ekf_single.tracks[0].velocity()[0]).abs() < 1e-12);
        assert!((p_vx_after_10 - ekf_single.tracks[0].cov[(3, 3)]).abs() < 1e-12);
    }

    #[test]
    fn ekf_covariance_stays_symmetric_psd_over_long_horizon() {
        let cfg = CvEkfConfig::default();
        let mut track = CvEkfTrack::new(0, [0.0; 3], [0.0; 3], 0.1, 0.0, &cfg);
        for i in 0..20_000 {
            let t = i as f64 * 1e-3;
            track.predict(1e-3, 2.0);
            track.update_position([0.3 * t.sin(), 0.2 * t.cos(), 0.1 * t], 1e-4);
            if i % 3 == 0 {
                track.update_doppler([0.6, 0.8, 0.0], 0.1, 0.05);
            }
        }
        for r in 0..6 {
            assert!(track.cov[(r, r)] > 0.0 && track.cov[(r, r)].is_finite());
            for c in 0..6 {
                assert_eq!(track.cov[(r, c)], track.cov[(c, r)]);
            }
        }
        assert!(track.cov.cholesky().is_some(), "covariance must remain positive definite");
    }
}
