//! 30 Hz `f32` dynamic occupancy grid (`i8` log-odds) with deduplicated 3D DDA ray clearing,
//! TTL decay, Radar velocity-swept predictive capsules, parallel 3D Euclidean Distance Transform
//! (Felzenszwalb-Huttenlocher), and static + dynamic ESDF compositing.

use crate::error::PerceptionError;
use crate::observation::CompensatedRadarDetection;
use crate::self_filter::{FilteredCloudSoA, PointTag};
use rayon::prelude::*;
use unrust_it::EsdfGridF32;

const INF_SQ: f32 = 1.0e20;

/// Configuration for [`DynamicVoxelGrid`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicVoxelConfig {
    /// World-space minimum corner `[ox, oy, oz]` in meters.
    pub origin: [f32; 3],
    /// Isotropic voxel edge length in meters.
    pub voxel_size: f32,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Positive log-odds increment applied on an obstacle hit (e.g. `+24`).
    pub log_odds_hit: i8,
    /// Negative log-odds decrement applied on a deduplicated free-space ray traversal (e.g. `-12`).
    pub log_odds_miss: i8,
    /// Minimum clamped log-odds value (e.g. `-64`).
    pub log_odds_min: i8,
    /// Maximum clamped log-odds value (e.g. `+64`).
    pub log_odds_max: i8,
    /// Occupancy threshold (`log_odds >= occ_threshold` is treated as occupied).
    pub occ_threshold: i8,
    /// Time-to-live in seconds before unrefreshed occupied dynamic voxels decay back to unknown.
    pub ttl_s: f64,
    /// Predictive lookahead horizon in seconds for Radar Doppler velocity-swept capsules.
    pub radar_horizon_s: f32,
    /// Base capsule radius in meters for Radar detections.
    pub radar_capsule_radius_m: f32,
    /// Maximum ESDF truncation distance in meters.
    pub truncation_distance_m: f32,
}

impl DynamicVoxelConfig {
    /// Builds a [`DynamicVoxelConfig`] whose spatial bounds match an existing static [`EsdfGridF32`].
    pub fn matching_esdf(esdf: &EsdfGridF32, truncation_distance_m: f32) -> Self {
        Self {
            origin: esdf.origin,
            voxel_size: esdf.voxel_size,
            dims: esdf.dims,
            truncation_distance_m,
            ..Self::default()
        }
    }
}

impl Default for DynamicVoxelConfig {
    fn default() -> Self {
        Self {
            origin: [-1.5, -1.5, -0.2],
            voxel_size: 0.05,
            dims: [60, 60, 40],
            log_odds_hit: 24,
            log_odds_miss: -12,
            log_odds_min: -64,
            log_odds_max: 64,
            occ_threshold: 16,
            ttl_s: 1.5,
            radar_horizon_s: 0.35,
            radar_capsule_radius_m: 0.06,
            truncation_distance_m: 1.0,
        }
    }
}

/// 30 Hz `f32` dynamic voxel grid storing `i8` log-odds, TTL timestamps, deduplicated 3D DDA
/// ray-clearing stamps, and scratch buffers for exact parallel 3D Euclidean Distance Transform.
#[derive(Debug, Clone)]
pub struct DynamicVoxelGrid {
    config: DynamicVoxelConfig,
    inv_voxel_size: f32,
    /// Flattened `Z -> Y -> X` log-odds occupancy values.
    log_odds: Vec<i8>,
    /// Relative epoch anchored to the first observed timestamp so `last_hit_s` preserves `f32` precision.
    epoch_s: Option<f64>,
    /// Last hit timestamp in seconds relative to `epoch_s` (`f32::NEG_INFINITY` = never hit).
    last_hit_s: Vec<f32>,
    /// Per-voxel frame stamp preventing duplicate free-space decrements within the same scan.
    ray_stamp: Vec<u32>,
    current_stamp: u32,
    /// Pre-allocated intermediate squared-distance buffers for separable 3D EDT.
    edt_x: Vec<f32>,
    edt_xy: Vec<f32>,
    edt_y_major: Vec<f32>,
    dirty: bool,
    last_esdf_generation: u64,
}

impl DynamicVoxelGrid {
    /// Allocates a new empty [`DynamicVoxelGrid`].
    pub fn new(config: DynamicVoxelConfig) -> Result<Self, PerceptionError> {
        if !config.voxel_size.is_finite() || config.voxel_size <= 0.0 {
            return Err(PerceptionError::InvalidParameter(
                "voxel_size must be finite and positive",
            ));
        }
        if config.dims[0] == 0 || config.dims[1] == 0 || config.dims[2] == 0 {
            return Err(PerceptionError::InvalidParameter(
                "voxel grid dimensions must be non-zero",
            ));
        }
        let total = config.dims[0] * config.dims[1] * config.dims[2];
        Ok(Self {
            config,
            inv_voxel_size: 1.0 / config.voxel_size,
            log_odds: vec![0; total],
            epoch_s: None,
            last_hit_s: vec![f32::NEG_INFINITY; total],
            ray_stamp: vec![0; total],
            current_stamp: 0,
            edt_x: vec![INF_SQ; total],
            edt_xy: vec![INF_SQ; total],
            edt_y_major: vec![0.0; total],
            dirty: true,
            last_esdf_generation: 0,
        })
    }

    /// Returns the grid configuration.
    #[inline]
    pub fn config(&self) -> &DynamicVoxelConfig {
        &self.config
    }

    /// Resets all voxels to unknown (`log_odds = 0`, `last_hit_s = -inf`).
    pub fn clear(&mut self) {
        self.log_odds.fill(0);
        self.epoch_s = None;
        self.last_hit_s.fill(f32::NEG_INFINITY);
        self.ray_stamp.fill(0);
        self.current_stamp = 0;
        self.dirty = true;
    }

    #[inline]
    fn relative_time_f32(&mut self, timestamp_s: f64) -> f32 {
        if !timestamp_s.is_finite() {
            return 0.0;
        }
        let epoch = *self.epoch_s.get_or_insert(timestamp_s);
        (timestamp_s - epoch) as f32
    }

    /// Returns the linear index for `(ix, iy, iz)` in `Z -> Y -> X` order.
    #[inline]
    pub fn linear_index(&self, ix: usize, iy: usize, iz: usize) -> usize {
        (iz * self.config.dims[1] + iy) * self.config.dims[0] + ix
    }

    /// Converts a world-space point into integer voxel indices if inside the grid bounds.
    #[inline]
    pub fn world_to_voxel(&self, p: [f32; 3]) -> Option<[usize; 3]> {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return None;
        }
        let fx = ((p[0] - self.config.origin[0]) * self.inv_voxel_size).floor() as isize;
        let fy = ((p[1] - self.config.origin[1]) * self.inv_voxel_size).floor() as isize;
        let fz = ((p[2] - self.config.origin[2]) * self.inv_voxel_size).floor() as isize;
        if fx < 0
            || fy < 0
            || fz < 0
            || fx >= self.config.dims[0] as isize
            || fy >= self.config.dims[1] as isize
            || fz >= self.config.dims[2] as isize
        {
            return None;
        }
        Some([fx as usize, fy as usize, fz as usize])
    }

    /// Returns the world-space center of voxel `(ix, iy, iz)`.
    #[inline]
    pub fn voxel_center(&self, ix: usize, iy: usize, iz: usize) -> [f32; 3] {
        let vs = self.config.voxel_size;
        [
            self.config.origin[0] + (ix as f32 + 0.5) * vs,
            self.config.origin[1] + (iy as f32 + 0.5) * vs,
            self.config.origin[2] + (iz as f32 + 0.5) * vs,
        ]
    }

    /// Returns the raw log-odds value at `(ix, iy, iz)`.
    #[inline]
    pub fn log_odds_at(&self, ix: usize, iy: usize, iz: usize) -> i8 {
        self.log_odds[self.linear_index(ix, iy, iz)]
    }

    /// Returns `true` when voxel `(ix, iy, iz)` is currently classified as occupied.
    #[inline]
    pub fn is_occupied(&self, ix: usize, iy: usize, iz: usize) -> bool {
        self.log_odds_at(ix, iy, iz) >= self.config.occ_threshold
    }

    /// Counts the total number of currently occupied voxels.
    pub fn occupied_count(&self) -> usize {
        let thresh = self.config.occ_threshold;
        self.log_odds.iter().filter(|&&v| v >= thresh).count()
    }

    /// Writes world-space centers of all currently occupied voxels into `out` (reusing capacity).
    pub fn occupied_voxel_centers_into(&self, out: &mut Vec<[f32; 3]>) {
        out.clear();
        let [nx, ny, nz] = self.config.dims;
        let thresh = self.config.occ_threshold;
        for iz in 0..nz {
            let z_off = iz * ny * nx;
            for iy in 0..ny {
                let row_off = z_off + iy * nx;
                for ix in 0..nx {
                    if self.log_odds[row_off + ix] >= thresh {
                        out.push(self.voxel_center(ix, iy, iz));
                    }
                }
            }
        }
    }

    /// Integrates a self-filtered point cloud (`FilteredCloudSoA`) using deduplicated 3D DDA ray
    /// clearing from `sensor_origin_world`.
    ///
    /// - [`PointTag::ObstacleHit`] — clears intermediate free-space voxels along the ray (at most
    ///   once per voxel per scan) and increments log-odds at the endpoint voxel.
    /// - [`PointTag::FreeOnlyHitRobot`] — clears intermediate free-space voxels strictly in front of
    ///   the robot hit without marking the robot voxel occupied and without carving behind it.
    /// - [`PointTag::Invalid`] — skipped.
    pub fn integrate_filtered_cloud(
        &mut self,
        sensor_origin_world: [f32; 3],
        cloud: &FilteredCloudSoA,
        timestamp_s: f64,
    ) {
        self.advance_stamp();
        let ts = self.relative_time_f32(timestamp_s);
        let hit_delta = self.config.log_odds_hit;
        let max_lo = self.config.log_odds_max;

        for i in 0..cloud.len {
            let tag = cloud.tags[i];
            if tag == PointTag::Invalid {
                continue;
            }
            let end_w = [cloud.x[i], cloud.y[i], cloud.z[i]];
            if !end_w[0].is_finite() || !end_w[1].is_finite() || !end_w[2].is_finite() {
                continue;
            }

            // Trace deduplicated 3D DDA clearing all intermediate voxels strictly before endpoint
            self.trace_dda_clear(sensor_origin_world, end_w);

            if tag == PointTag::ObstacleHit {
                if let Some([ex, ey, ez]) = self.world_to_voxel(end_w) {
                    let idx = self.linear_index(ex, ey, ez);
                    self.log_odds[idx] = self.log_odds[idx].saturating_add(hit_delta).min(max_lo);
                    self.last_hit_s[idx] = ts;
                }
            }
        }
        if cloud.len > 0 {
            self.dirty = true;
        }
    }

    /// Integrates ego-motion compensated mmWave Radar detections as velocity-swept predictive
    /// capsules along each detection's world radial velocity vector over `radar_horizon_s`.
    pub fn integrate_radar_detections(
        &mut self,
        detections: &[CompensatedRadarDetection],
        timestamp_s: f64,
    ) {
        let ts = self.relative_time_f32(timestamp_s);
        let horizon = self.config.radar_horizon_s.max(0.0);
        let radius = self
            .config
            .radar_capsule_radius_m
            .max(0.5 * self.config.voxel_size);
        let r_sq = radius * radius;
        let hit_delta = self.config.log_odds_hit;
        let max_lo = self.config.log_odds_max;
        let [nx, ny, _nz] = self.config.dims;

        for det in detections {
            let p0 = det.position_world;
            if !p0[0].is_finite() || !p0[1].is_finite() || !p0[2].is_finite() {
                continue;
            }
            let vr = det.radial_velocity_world_mps;
            let p1 = [
                p0[0] + det.unit_ray_world[0] * vr * horizon,
                p0[1] + det.unit_ray_world[1] * vr * horizon,
                p0[2] + det.unit_ray_world[2] * vr * horizon,
            ];

            let min_w = [
                p0[0].min(p1[0]) - radius,
                p0[1].min(p1[1]) - radius,
                p0[2].min(p1[2]) - radius,
            ];
            let max_w = [
                p0[0].max(p1[0]) + radius,
                p0[1].max(p1[1]) + radius,
                p0[2].max(p1[2]) + radius,
            ];

            let Some((min_i, max_i)) = self.voxel_box_for_aabb(min_w, max_w) else {
                continue;
            };

            let ab = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

            for iz in min_i[2]..=max_i[2] {
                let cz = self.config.origin[2] + (iz as f32 + 0.5) * self.config.voxel_size;
                let z_off = iz * ny * nx;
                for iy in min_i[1]..=max_i[1] {
                    let cy = self.config.origin[1] + (iy as f32 + 0.5) * self.config.voxel_size;
                    let row_off = z_off + iy * nx;
                    for ix in min_i[0]..=max_i[0] {
                        let cx = self.config.origin[0] + (ix as f32 + 0.5) * self.config.voxel_size;
                        let ap = [cx - p0[0], cy - p0[1], cz - p0[2]];
                        let t = if ab_len_sq > 1e-10 {
                            ((ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / ab_len_sq)
                                .clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let dx = ap[0] - t * ab[0];
                        let dy = ap[1] - t * ab[1];
                        let dz = ap[2] - t * ab[2];
                        if dx * dx + dy * dy + dz * dz <= r_sq {
                            let idx = row_off + ix;
                            self.log_odds[idx] =
                                self.log_odds[idx].saturating_add(hit_delta).min(max_lo);
                            self.last_hit_s[idx] = ts;
                            self.dirty = true;
                        }
                    }
                }
            }
        }
    }

    /// Decays any occupied dynamic voxel whose last hit is older than `config.ttl_s` back to `0`.
    pub fn decay_ttl(&mut self, now_s: f64) {
        let Some(epoch) = self.epoch_s else {
            return;
        };
        if !now_s.is_finite() {
            return;
        }
        let now = (now_s - epoch) as f32;
        let ttl = self.config.ttl_s as f32;
        let thresh = self.config.occ_threshold;
        let mut any_decayed = false;
        for (lo, ts) in self.log_odds.iter_mut().zip(self.last_hit_s.iter_mut()) {
            if *lo >= thresh && ts.is_finite() && (now - *ts) > ttl {
                *lo = 0;
                *ts = f32::NEG_INFINITY;
                any_decayed = true;
            }
        }
        if any_decayed {
            self.dirty = true;
        }
    }

    /// Computes an exact 3D Euclidean Signed Distance Field from currently occupied dynamic voxels
    /// into `out_dyn_esdf` using zero-allocation parallel separable Felzenszwalb-Huttenlocher 3D EDT.
    pub fn compute_dynamic_esdf_into(
        &mut self,
        out_dyn_esdf: &mut EsdfGridF32,
    ) -> Result<(), PerceptionError> {
        const EDT_STACK_MAX: usize = 128;

        let [nx, ny, nz] = self.config.dims;
        if out_dyn_esdf.dims != self.config.dims {
            return Err(PerceptionError::InvalidParameter(
                "output EsdfGridF32 dimensions do not match DynamicVoxelGrid",
            ));
        }
        if !self.dirty
            && self.last_esdf_generation != 0
            && out_dyn_esdf.generation == self.last_esdf_generation
        {
            return Ok(());
        }

        out_dyn_esdf.origin = self.config.origin;
        out_dyn_esdf.voxel_size = self.config.voxel_size;
        out_dyn_esdf.inv_voxel_size = self.inv_voxel_size;

        let thresh = self.config.occ_threshold;
        let trunc = self.config.truncation_distance_m;
        let vs = self.config.voxel_size;

        // Fast path: no dynamic obstacles currently occupied
        if !self.log_odds.iter().any(|&v| v >= thresh) {
            out_dyn_esdf.distances.fill(trunc);
            out_dyn_esdf.bump_generation();
            self.dirty = false;
            self.last_esdf_generation = out_dyn_esdf.generation;
            return Ok(());
        }

        // Pass 1: 1D EDT along X (parallelized per (iz, iy) row)
        let log_odds = &self.log_odds;
        self.edt_x
            .par_chunks_mut(nx)
            .enumerate()
            .for_each(|(row_idx, dst_row)| {
                let src_row = &log_odds[row_idx * nx..(row_idx + 1) * nx];
                if nx <= EDT_STACK_MAX {
                    let mut f = [INF_SQ; EDT_STACK_MAX];
                    for x in 0..nx {
                        if src_row[x] >= thresh {
                            f[x] = 0.0;
                        }
                    }
                    let mut v = [0_usize; EDT_STACK_MAX];
                    let mut z = [0.0_f32; EDT_STACK_MAX + 1];
                    edt_1d(&f[..nx], dst_row, &mut v[..nx], &mut z[..=nx]);
                } else {
                    let mut f = vec![INF_SQ; nx];
                    for x in 0..nx {
                        if src_row[x] >= thresh {
                            f[x] = 0.0;
                        }
                    }
                    let mut v = vec![0_usize; nx];
                    let mut z = vec![0.0_f32; nx + 1];
                    edt_1d(&f, dst_row, &mut v, &mut z);
                }
            });

        // Pass 2: 1D EDT along Y (parallelized per iz slice)
        let stride_z = nx * ny;
        let edt_x = &self.edt_x;
        self.edt_xy
            .par_chunks_mut(stride_z)
            .enumerate()
            .for_each(|(iz, dst_slice)| {
                let src_slice = &edt_x[iz * stride_z..(iz + 1) * stride_z];
                if ny <= EDT_STACK_MAX {
                    let mut f = [0.0_f32; EDT_STACK_MAX];
                    let mut d = [0.0_f32; EDT_STACK_MAX];
                    let mut v = [0_usize; EDT_STACK_MAX];
                    let mut z = [0.0_f32; EDT_STACK_MAX + 1];
                    for ix in 0..nx {
                        for iy in 0..ny {
                            f[iy] = src_slice[iy * nx + ix];
                        }
                        edt_1d(&f[..ny], &mut d[..ny], &mut v[..ny], &mut z[..=ny]);
                        for iy in 0..ny {
                            dst_slice[iy * nx + ix] = d[iy];
                        }
                    }
                } else {
                    let mut f = vec![0.0_f32; ny];
                    let mut d = vec![0.0_f32; ny];
                    let mut v = vec![0_usize; ny];
                    let mut z = vec![0.0_f32; ny + 1];
                    for ix in 0..nx {
                        for iy in 0..ny {
                            f[iy] = src_slice[iy * nx + ix];
                        }
                        edt_1d(&f, &mut d, &mut v, &mut z);
                        for iy in 0..ny {
                            dst_slice[iy * nx + ix] = d[iy];
                        }
                    }
                }
            });

        // Pass 3: 1D EDT along Z into pre-allocated `self.edt_y_major`
        let edt_xy = &self.edt_xy;
        let cols_per_y = nx * nz;
        let mut y_major = std::mem::take(&mut self.edt_y_major);
        y_major.resize(ny * cols_per_y, 0.0);
        y_major
            .par_chunks_mut(cols_per_y)
            .enumerate()
            .for_each(|(iy, dst_y)| {
                if nz <= EDT_STACK_MAX {
                    let mut f = [0.0_f32; EDT_STACK_MAX];
                    let mut d = [0.0_f32; EDT_STACK_MAX];
                    let mut v = [0_usize; EDT_STACK_MAX];
                    let mut z = [0.0_f32; EDT_STACK_MAX + 1];
                    for ix in 0..nx {
                        for iz in 0..nz {
                            f[iz] = edt_xy[iz * stride_z + iy * nx + ix];
                        }
                        edt_1d(&f[..nz], &mut d[..nz], &mut v[..nz], &mut z[..=nz]);
                        for iz in 0..nz {
                            let dist_m = (d[iz].sqrt() * vs - 0.5 * vs).clamp(-0.5 * vs, trunc);
                            dst_y[iz * nx + ix] = dist_m;
                        }
                    }
                } else {
                    let mut f = vec![0.0_f32; nz];
                    let mut d = vec![0.0_f32; nz];
                    let mut v = vec![0_usize; nz];
                    let mut z = vec![0.0_f32; nz + 1];
                    for ix in 0..nx {
                        for iz in 0..nz {
                            f[iz] = edt_xy[iz * stride_z + iy * nx + ix];
                        }
                        edt_1d(&f, &mut d, &mut v, &mut z);
                        for iz in 0..nz {
                            let dist_m = (d[iz].sqrt() * vs - 0.5 * vs).clamp(-0.5 * vs, trunc);
                            dst_y[iz * nx + ix] = dist_m;
                        }
                    }
                }
            });

        // Scatter `[iy][iz][ix]` -> `out_dyn_esdf.distances[iz][iy][ix]` in parallel by `iz`
        out_dyn_esdf
            .distances
            .par_chunks_mut(stride_z)
            .enumerate()
            .for_each(|(iz, dst_slice)| {
                for iy in 0..ny {
                    let src_row =
                        &y_major[iy * cols_per_y + iz * nx..iy * cols_per_y + (iz + 1) * nx];
                    dst_slice[iy * nx..(iy + 1) * nx].copy_from_slice(src_row);
                }
            });
        self.edt_y_major = y_major;
        out_dyn_esdf.bump_generation();
        self.dirty = false;
        self.last_esdf_generation = out_dyn_esdf.generation;

        Ok(())
    }

    /// Composes a static [`EsdfGridF32`] and a dynamic [`EsdfGridF32`] via elementwise
    /// `min(static_esdf, dyn_esdf)` into `out_fused`.
    pub fn compose_static_and_dynamic_esdf(
        static_esdf: &EsdfGridF32,
        dyn_esdf: &EsdfGridF32,
        out_fused: &mut EsdfGridF32,
    ) -> Result<(), PerceptionError> {
        if static_esdf.dims != dyn_esdf.dims || static_esdf.dims != out_fused.dims {
            return Err(PerceptionError::InvalidParameter(
                "static, dynamic, and fused EsdfGridF32 dimensions must match",
            ));
        }
        out_fused.origin = static_esdf.origin;
        out_fused.voxel_size = static_esdf.voxel_size;
        out_fused.inv_voxel_size = static_esdf.inv_voxel_size;
        out_fused
            .distances
            .par_iter_mut()
            .zip(static_esdf.distances.par_iter())
            .zip(dyn_esdf.distances.par_iter())
            .for_each(|((dst, &s), &d)| {
                *dst = s.min(d);
            });
        out_fused.bump_generation();
        Ok(())
    }

    #[inline]
    fn advance_stamp(&mut self) {
        self.current_stamp = self.current_stamp.wrapping_add(1);
        if self.current_stamp == 0 {
            self.ray_stamp.fill(0);
            self.current_stamp = 1;
        }
    }

    fn voxel_box_for_aabb(
        &self,
        min_w: [f32; 3],
        max_w: [f32; 3],
    ) -> Option<([usize; 3], [usize; 3])> {
        let mut min_i = [0_usize; 3];
        let mut max_i = [0_usize; 3];
        for a in 0..3 {
            let lo = ((min_w[a] - self.config.origin[a]) * self.inv_voxel_size).floor() as isize;
            let hi = ((max_w[a] - self.config.origin[a]) * self.inv_voxel_size).floor() as isize;
            if hi < 0 || lo >= self.config.dims[a] as isize {
                return None;
            }
            min_i[a] = lo.max(0) as usize;
            max_i[a] = hi.min(self.config.dims[a] as isize - 1).max(0) as usize;
        }
        Some((min_i, max_i))
    }

    /// 3D Amanatides-Woo DDA traversal clearing all intermediate voxels strictly before `end_w`.
    fn trace_dda_clear(&mut self, start_w: [f32; 3], end_w: [f32; 3]) {
        if !start_w[0].is_finite()
            || !start_w[1].is_finite()
            || !start_w[2].is_finite()
            || !end_w[0].is_finite()
            || !end_w[1].is_finite()
            || !end_w[2].is_finite()
        {
            return;
        }
        let inv = self.inv_voxel_size;
        let ox = self.config.origin[0];
        let oy = self.config.origin[1];
        let oz = self.config.origin[2];

        let p0 = [
            (start_w[0] - ox) * inv,
            (start_w[1] - oy) * inv,
            (start_w[2] - oz) * inv,
        ];
        let p1 = [
            (end_w[0] - ox) * inv,
            (end_w[1] - oy) * inv,
            (end_w[2] - oz) * inv,
        ];
        let dir = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];

        let nx = self.config.dims[0] as isize;
        let ny = self.config.dims[1] as isize;
        let nz = self.config.dims[2] as isize;
        let dims_f = [nx as f32, ny as f32, nz as f32];

        // Clip ray segment t in [0, 1] against grid bounds [0, dims] so external cameras
        // enter directly at the grid boundary without burning max_steps in empty air.
        let mut t_enter = 0.0_f32;
        let mut t_exit = 1.0_f32;
        for a in 0..3 {
            let max_b = dims_f[a];
            if dir[a].abs() < 1e-12 {
                if p0[a] < 0.0 || p0[a] >= max_b {
                    return;
                }
            } else {
                let inv_d = 1.0 / dir[a];
                let mut t0 = (0.0 - p0[a]) * inv_d;
                let mut t1 = (max_b - p0[a]) * inv_d;
                if t0 > t1 {
                    std::mem::swap(&mut t0, &mut t1);
                }
                t_enter = t_enter.max(t0);
                t_exit = t_exit.min(t1);
                if t_enter > t_exit {
                    return;
                }
            }
        }

        let t_start = if t_enter > 0.0 {
            (t_enter + 1e-5).min(t_exit)
        } else {
            0.0
        };
        let ps = [
            p0[0] + dir[0] * t_start,
            p0[1] + dir[1] * t_start,
            p0[2] + dir[2] * t_start,
        ];

        let mut ix = (ps[0].floor() as isize).clamp(0, nx - 1);
        let mut iy = (ps[1].floor() as isize).clamp(0, ny - 1);
        let mut iz = (ps[2].floor() as isize).clamp(0, nz - 1);

        let ex = p1[0].floor() as isize;
        let ey = p1[1].floor() as isize;
        let ez = p1[2].floor() as isize;

        if ix == ex && iy == ey && iz == ez {
            return;
        }

        let step_x: isize = if dir[0] > 0.0 {
            1
        } else if dir[0] < 0.0 {
            -1
        } else {
            0
        };
        let step_y: isize = if dir[1] > 0.0 {
            1
        } else if dir[1] < 0.0 {
            -1
        } else {
            0
        };
        let step_z: isize = if dir[2] > 0.0 {
            1
        } else if dir[2] < 0.0 {
            -1
        } else {
            0
        };

        let (mut t_max_x, t_delta_x) = init_dda_axis(ps[0], ix, dir[0], step_x);
        let (mut t_max_y, t_delta_y) = init_dda_axis(ps[1], iy, dir[1], step_y);
        let (mut t_max_z, t_delta_z) = init_dda_axis(ps[2], iz, dir[2], step_z);

        let max_steps = (nx + ny + nz + 8) as usize;

        let miss_delta = self.config.log_odds_miss;
        let min_lo = self.config.log_odds_min;
        let stamp = self.current_stamp;

        for _ in 0..max_steps {
            if (ix == ex && iy == ey && iz == ez)
                || ix < 0
                || iy < 0
                || iz < 0
                || ix >= nx
                || iy >= ny
                || iz >= nz
            {
                break;
            }
            let idx =
                ((iz as usize) * (ny as usize) + (iy as usize)) * (nx as usize) + (ix as usize);
            if self.ray_stamp[idx] != stamp {
                self.ray_stamp[idx] = stamp;
                self.log_odds[idx] = self.log_odds[idx].saturating_add(miss_delta).max(min_lo);
            }

            if t_max_x < t_max_y {
                if t_max_x < t_max_z {
                    ix += step_x;
                    t_max_x += t_delta_x;
                } else {
                    iz += step_z;
                    t_max_z += t_delta_z;
                }
            } else if t_max_y < t_max_z {
                iy += step_y;
                t_max_y += t_delta_y;
            } else {
                iz += step_z;
                t_max_z += t_delta_z;
            }
        }
    }
}

#[inline]
fn init_dda_axis(p0: f32, i0: isize, dir: f32, step: isize) -> (f32, f32) {
    if step == 0 || dir.abs() < 1e-12 {
        (f32::INFINITY, f32::INFINITY)
    } else if step > 0 {
        let next_boundary = (i0 + 1) as f32;
        ((next_boundary - p0) / dir, 1.0 / dir)
    } else {
        let next_boundary = i0 as f32;
        ((next_boundary - p0) / dir, -1.0 / dir)
    }
}

/// Exact $O(n)$ 1D squared Euclidean Distance Transform (Felzenszwalb & Huttenlocher, 2012).
fn edt_1d(f: &[f32], out_d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        let fq = f[q];
        if fq >= INF_SQ * 0.5 {
            continue;
        }
        let qf = q as f32;
        let s = loop {
            let vk = v[k];
            let vkf = vk as f32;
            let fvk = f[vk];
            if fvk >= INF_SQ * 0.5 {
                // Replace initial dummy infinite parabola at index 0
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                k = 0;
                break f32::NEG_INFINITY;
            }
            let s_val = ((fq + qf * qf) - (fvk + vkf * vkf)) / (2.0 * (qf - vkf));
            if s_val <= z[k] {
                if k == 0 {
                    break s_val;
                }
                k -= 1;
            } else {
                break s_val;
            }
        };
        if s.is_finite() {
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
        }
    }

    if f[v[0]] >= INF_SQ * 0.5 {
        out_d.fill(INF_SQ);
        return;
    }

    k = 0;
    for (q, dst) in out_d.iter_mut().enumerate().take(n) {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let vk = v[k];
        let diff = qf - vk as f32;
        *dst = diff * diff + f[vk];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_voxel_grid_handles_unix_epoch_ttl_nan_and_external_dda_clearing() {
        let cfg = DynamicVoxelConfig {
            origin: [-0.5, -0.5, 0.0],
            voxel_size: 0.05,
            dims: [20, 20, 20],
            ttl_s: 1.5,
            ..Default::default()
        };
        let mut grid = DynamicVoxelGrid::new(cfg).unwrap();

        // NaN coordinates must never map to voxel [0, 0, 0]
        assert_eq!(grid.world_to_voxel([f32::NAN, 0.0, 0.2]), None);
        assert_eq!(grid.world_to_voxel([0.0, f32::INFINITY, 0.2]), None);

        // Integrate an obstacle at real Unix epoch timestamp (~1.79e9 s)
        let mut cloud = FilteredCloudSoA::with_capacity(8);
        cloud.len = 1;
        cloud.x[0] = 0.02;
        cloud.y[0] = 0.02;
        cloud.z[0] = 0.52;
        cloud.tags[0] = PointTag::ObstacleHit;

        let t0 = 1_790_000_000.0_f64;
        grid.integrate_filtered_cloud([0.0, 0.0, 4.0], &cloud, t0);
        grid.integrate_filtered_cloud([0.0, 0.0, 4.0], &cloud, t0 + 0.1);
        assert!(grid.occupied_count() >= 1);

        // Should still be alive before ttl_s elapses, and expire immediately after ttl_s
        grid.decay_ttl(t0 + 1.0);
        assert!(grid.occupied_count() >= 1);
        grid.decay_ttl(t0 + 1.7);
        assert_eq!(
            grid.occupied_count(),
            0,
            "Unix-epoch timestamps must preserve sub-second TTL decay precision"
        );

        // External overhead Eye-to-Hand camera far outside grid (z = 4.0 > 1.0) must still clear
        // a vacated voxel at z = 0.52 when a ray passes through it to z = 0.12
        grid.integrate_filtered_cloud([0.0, 0.0, 4.0], &cloud, t0 + 2.0);
        assert!(grid.occupied_count() >= 1);

        cloud.x[0] = 0.02;
        cloud.y[0] = 0.02;
        cloud.z[0] = 0.12;
        for step in 0..6 {
            grid.integrate_filtered_cloud([0.0, 0.0, 4.0], &cloud, t0 + 2.1 + 0.03 * step as f64);
        }
        let target_voxel = grid.world_to_voxel([0.02, 0.02, 0.52]).unwrap();
        assert!(
            !grid.is_occupied(target_voxel[0], target_voxel[1], target_voxel[2]),
            "External camera outside grid AABB must slab-clip and DDA-clear vacated voxels"
        );
    }
}
