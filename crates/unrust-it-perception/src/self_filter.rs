//! 3-stage branchless `wide::f32x8` SIMD robot self-filter tagging points falling on
//! robot links or attached payloads as [`PointTag::FreeOnlyHitRobot`].

use crate::calibration::MountedSensor;
use crate::error::PerceptionError;
use crate::observation::{DepthF32, DepthU16};
use nalgebra::{Isometry3, Point3};
use unrust_it::{
    CollisionEnvironment, JointType, LinkId, MultiRobotModel, RobotError, TransformBuffer,
};
use wide::{f32x8, CmpGe, CmpLe};

/// Per-point classification emitted by [`RobotSelfFilter`].
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointTag {
    /// Out-of-range, NaN, or SIMD padding lane.
    #[default]
    Invalid = 0,
    /// Valid environment obstacle hit preserved for occupancy/ESDF & EKF tracking.
    ObstacleHit = 1,
    /// Hit falling on the robot's own links or attached payloads: clear free space up to this
    /// point without carving behind self-occluding links or inserting false obstacles.
    FreeOnlyHitRobot = 2,
}

/// Inflation parameters for conservative self-filtering under calibration & timing uncertainty.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelfFilterConfig {
    /// Static calibration / modeling inflation radius in meters (default `0.015` = 15 mm).
    pub calib_margin_m: f32,
    /// Assumed worst-case timestamp jitter in seconds for velocity-proportional link inflation.
    pub dt_jitter_s: f32,
}

impl Default for SelfFilterConfig {
    fn default() -> Self {
        Self {
            calib_margin_m: 0.015,
            dt_jitter_s: 0.005,
        }
    }
}

/// Pre-allocated Structure-of-Arrays (SoA) world-space filtered point cloud buffer.
#[derive(Debug, Clone)]
pub struct FilteredCloudSoA {
    /// Number of logical points currently stored (`<= padded_len`).
    pub len: usize,
    /// Padded buffer length (multiple of 8 for `wide::f32x8`).
    pub padded_len: usize,
    /// World X coordinates (meters).
    pub x: Vec<f32>,
    /// World Y coordinates (meters).
    pub y: Vec<f32>,
    /// World Z coordinates (meters).
    pub z: Vec<f32>,
    /// Self-filter classification tag per point.
    pub tags: Vec<PointTag>,
}

impl FilteredCloudSoA {
    /// Pre-allocates SoA storage for at least `capacity` points (rounded up to a multiple of 8).
    pub fn with_capacity(capacity: usize) -> Self {
        let padded_len = capacity.max(8).next_multiple_of(8);
        Self {
            len: 0,
            padded_len,
            x: vec![0.0; padded_len],
            y: vec![0.0; padded_len],
            z: vec![0.0; padded_len],
            tags: vec![PointTag::Invalid; padded_len],
        }
    }

    /// Counts valid points tagged as [`PointTag::ObstacleHit`].
    pub fn count_obstacle_hits(&self) -> usize {
        self.tags[..self.len]
            .iter()
            .filter(|&&t| t == PointTag::ObstacleHit)
            .count()
    }

    /// Counts valid points tagged as [`PointTag::FreeOnlyHitRobot`].
    pub fn count_robot_hits(&self) -> usize {
        self.tags[..self.len]
            .iter()
            .filter(|&&t| t == PointTag::FreeOnlyHitRobot)
            .count()
    }
}

/// Pre-allocated 3-stage branchless `wide::f32x8` SIMD robot self-filter:
/// 1. **Stage 1**: World-space Super-AABB enclosing all inflated robot bodies (skips 8 points at once when outside).
/// 2. **Stage 2**: Inflated link capsules (`dist_sq(p, seg(a, b)) <= r_sq`).
/// 3. **Stage 3**: Inflated link & attached payload bounding spheres (`|p - c|^2 <= r_sq`).
#[derive(Debug, Clone)]
pub struct RobotSelfFilter {
    /// Calibration & motion-jitter inflation settings.
    pub config: SelfFilterConfig,
    tf_buf: TransformBuffer,
    super_min: [f32; 3],
    super_max: [f32; 3],
    // Stage 2: inflated link capsules (SoA)
    cap_ax: Vec<f32>,
    cap_ay: Vec<f32>,
    cap_az: Vec<f32>,
    cap_abx: Vec<f32>,
    cap_aby: Vec<f32>,
    cap_abz: Vec<f32>,
    cap_inv_ab_len_sq: Vec<f32>,
    cap_r_sq: Vec<f32>,
    // Stage 3: inflated payload & fallback link spheres (SoA)
    sph_x: Vec<f32>,
    sph_y: Vec<f32>,
    sph_z: Vec<f32>,
    sph_r_sq: Vec<f32>,
    // Temporary valid mask for depth ingestion
    valid_scratch: Vec<u8>,
}

impl RobotSelfFilter {
    /// Pre-allocates all internal geometry and scratch arrays for `model`, `env`, and up to
    /// `max_points` points per frame so hot-path filtering performs **0 heap allocations**.
    pub fn new(
        model: &MultiRobotModel,
        env: &CollisionEnvironment,
        config: SelfFilterConfig,
        max_points: usize,
    ) -> Self {
        let num_links = model.num_links();
        let num_payload_spheres: usize = env
            .attached_payloads()
            .iter()
            .map(|p| p.geometry.local_spheres.len().max(1))
            .sum();
        let num_link_spheres: usize = (0..num_links)
            .map(|i| {
                env.link_geometry(LinkId(i as u16))
                    .map_or(1, |g| g.local_spheres.len())
            })
            .sum();
        let sph_cap = (num_payload_spheres + num_link_spheres).max(16);
        let padded_pts = max_points.max(8).next_multiple_of(8);

        Self {
            config,
            tf_buf: model.create_transform_buffer(),
            super_min: [0.0; 3],
            super_max: [0.0; 3],
            cap_ax: Vec::with_capacity(num_links),
            cap_ay: Vec::with_capacity(num_links),
            cap_az: Vec::with_capacity(num_links),
            cap_abx: Vec::with_capacity(num_links),
            cap_aby: Vec::with_capacity(num_links),
            cap_abz: Vec::with_capacity(num_links),
            cap_inv_ab_len_sq: Vec::with_capacity(num_links),
            cap_r_sq: Vec::with_capacity(num_links),
            sph_x: Vec::with_capacity(sph_cap),
            sph_y: Vec::with_capacity(sph_cap),
            sph_z: Vec::with_capacity(sph_cap),
            sph_r_sq: Vec::with_capacity(sph_cap),
            valid_scratch: vec![0_u8; padded_pts],
        }
    }

    /// Updates Stage-1 Super-AABB, Stage-2 inflated link capsules, and Stage-3 inflated payload
    /// spheres for robot state `(q, dq)` with **zero heap allocations**.
    pub fn update_robot_geometry(
        &mut self,
        model: &MultiRobotModel,
        env: &CollisionEnvironment,
        q: &[f64],
        dq: &[f64],
    ) -> Result<(), PerceptionError> {
        let nv = model.nv();
        if dq.len() != nv {
            return Err(PerceptionError::Robot(RobotError::WrongDof {
                expected: nv,
                actual: dq.len(),
            }));
        }
        model.forward_kinematics(q, &mut self.tf_buf)?;

        self.cap_ax.clear();
        self.cap_ay.clear();
        self.cap_az.clear();
        self.cap_abx.clear();
        self.cap_aby.clear();
        self.cap_abz.clear();
        self.cap_inv_ab_len_sq.clear();
        self.cap_r_sq.clear();
        self.sph_x.clear();
        self.sph_y.clear();
        self.sph_z.clear();
        self.sph_r_sq.clear();

        let mut smin = [f32::INFINITY; 3];
        let mut smax = [f32::NEG_INFINITY; 3];
        let calib = self.config.calib_margin_m.max(0.0);
        let dt_jit = self.config.dt_jitter_s.max(0.0) as f64;

        let expand_aabb = |smin: &mut [f32; 3], smax: &mut [f32; 3], p: [f32; 3], r: f32| {
            for k in 0..3 {
                smin[k] = smin[k].min(p[k] - r);
                smax[k] = smax[k].max(p[k] + r);
            }
        };

        let link_pad = |lid: LinkId| -> f32 {
            let extra_reach = env.link_geometry(lid).map_or(0.0, |g| {
                (g.max_extent_from_origin() - model.link(lid).bounding_radius).max(0.0)
            });
            let mut motion_disp = 0.0_f64;
            for (v_idx, &dq_v) in dq.iter().enumerate() {
                if !model.is_v_ancestor_of_link(lid, v_idx) {
                    continue;
                }
                let joint = model.joint(model.v_joint(v_idx));
                let v_off = model.v_local_offset(v_idx);
                let Some(qi) = joint.q_index else { continue };
                let lever = match joint.joint_type {
                    JointType::Revolute { .. } | JointType::Continuous { .. } => {
                        model.lever_arm_bound(lid, qi) + extra_reach
                    }
                    JointType::Prismatic { .. } => model.lever_arm_bound(lid, qi),
                    JointType::Planar { .. } => {
                        let q_map = match joint.joint_type {
                            JointType::Planar {
                                drive: unrust_it::PlanarDrive::Holonomic,
                            } => qi + v_off,
                            _ => qi + if v_off == 0 { 0 } else { 2 },
                        };
                        let is_yaw = q_map == qi + 2;
                        model.lever_arm_bound(lid, q_map) + if is_yaw { extra_reach } else { 0.0 }
                    }
                    JointType::Floating => {
                        if v_off < 3 {
                            model.lever_arm_bound(lid, qi + v_off)
                        } else {
                            0.5 * model.lever_arm_bound(lid, qi + 3) + extra_reach
                        }
                    }
                    JointType::Fixed => 0.0,
                };
                motion_disp += lever * dq_v.abs() * dt_jit;
            }
            calib + (motion_disp as f32)
        };

        for idx in 0..model.num_links() {
            let lid = LinkId(idx as u16);
            let link_pose = *self.tf_buf.link_pose(lid);
            let pad = link_pad(lid);

            if let Some(geom) = env.link_geometry(lid) {
                if let Some(cap) = &geom.bounding_capsule {
                    let pa = link_pose.transform_point(&cap.endpoint_a);
                    let pb = link_pose.transform_point(&cap.endpoint_b);
                    let r = (cap.radius as f32) + pad;
                    let a = [pa.x as f32, pa.y as f32, pa.z as f32];
                    let b = [pb.x as f32, pb.y as f32, pb.z as f32];
                    let ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
                    let ab_len_sq = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

                    self.cap_ax.push(a[0]);
                    self.cap_ay.push(a[1]);
                    self.cap_az.push(a[2]);
                    self.cap_abx.push(ab[0]);
                    self.cap_aby.push(ab[1]);
                    self.cap_abz.push(ab[2]);
                    self.cap_inv_ab_len_sq.push(if ab_len_sq > 1e-10 {
                        1.0 / ab_len_sq
                    } else {
                        0.0
                    });
                    self.cap_r_sq.push(r * r);
                    expand_aabb(&mut smin, &mut smax, a, r);
                    expand_aabb(&mut smin, &mut smax, b, r);
                } else {
                    for s in &geom.local_spheres {
                        let c = link_pose.transform_point(&s.center);
                        let r = (s.radius as f32) + pad;
                        let cf = [c.x as f32, c.y as f32, c.z as f32];
                        self.sph_x.push(cf[0]);
                        self.sph_y.push(cf[1]);
                        self.sph_z.push(cf[2]);
                        self.sph_r_sq.push(r * r);
                        expand_aabb(&mut smin, &mut smax, cf, r);
                    }
                }
            }
        }

        // Stage 3: attached compound tool/payload spheres
        for payload in env.attached_payloads() {
            let payload_pose = *self.tf_buf.link_pose(payload.parent_link) * payload.local_pose;
            let pad = link_pad(payload.parent_link);
            if payload.geometry.local_spheres.is_empty() {
                let c = payload_pose.translation.vector;
                let r = (payload.geometry.max_extent_from_origin() as f32).max(0.02) + pad;
                let cf = [c.x as f32, c.y as f32, c.z as f32];
                self.sph_x.push(cf[0]);
                self.sph_y.push(cf[1]);
                self.sph_z.push(cf[2]);
                self.sph_r_sq.push(r * r);
                expand_aabb(&mut smin, &mut smax, cf, r);
            } else {
                for s in &payload.geometry.local_spheres {
                    let c = payload_pose.transform_point(&s.center);
                    let r = (s.radius as f32) + pad;
                    let cf = [c.x as f32, c.y as f32, c.z as f32];
                    self.sph_x.push(cf[0]);
                    self.sph_y.push(cf[1]);
                    self.sph_z.push(cf[2]);
                    self.sph_r_sq.push(r * r);
                    expand_aabb(&mut smin, &mut smax, cf, r);
                }
            }
        }

        self.super_min = smin;
        self.super_max = smax;
        Ok(())
    }

    /// Runs the 3-stage branchless `wide::f32x8` SIMD self-filter over world-space SoA points.
    ///
    /// Performs **zero heap allocations**. Slices must have length `>= len.next_multiple_of(8)`.
    pub fn filter_world_points_soa(
        &self,
        len: usize,
        x: &[f32],
        y: &[f32],
        z: &[f32],
        valid: &[u8],
        out_tags: &mut [PointTag],
    ) {
        let padded = len.next_multiple_of(8);
        debug_assert!(x.len() >= padded && y.len() >= padded && z.len() >= padded);
        debug_assert!(valid.len() >= padded && out_tags.len() >= padded);

        let smin_x = f32x8::splat(self.super_min[0]);
        let smin_y = f32x8::splat(self.super_min[1]);
        let smin_z = f32x8::splat(self.super_min[2]);
        let smax_x = f32x8::splat(self.super_max[0]);
        let smax_y = f32x8::splat(self.super_max[1]);
        let smax_z = f32x8::splat(self.super_max[2]);
        let zero = f32x8::splat(0.0);
        let one = f32x8::splat(1.0);

        let mut base = 0usize;
        while base < padded {
            let px = f32x8::new([
                x[base],
                x[base + 1],
                x[base + 2],
                x[base + 3],
                x[base + 4],
                x[base + 5],
                x[base + 6],
                x[base + 7],
            ]);
            let py = f32x8::new([
                y[base],
                y[base + 1],
                y[base + 2],
                y[base + 3],
                y[base + 4],
                y[base + 5],
                y[base + 6],
                y[base + 7],
            ]);
            let pz = f32x8::new([
                z[base],
                z[base + 1],
                z[base + 2],
                z[base + 3],
                z[base + 4],
                z[base + 5],
                z[base + 6],
                z[base + 7],
            ]);

            // Stage 1: Super-AABB check across 8 points simultaneously
            let in_aabb = px.cmp_ge(smin_x)
                & px.cmp_le(smax_x)
                & py.cmp_ge(smin_y)
                & py.cmp_le(smax_y)
                & pz.cmp_ge(smin_z)
                & pz.cmp_le(smax_z);

            let mut hit_bits = 0_u8;
            if in_aabb.any() {
                let mut hit_mask = f32x8::splat(0.0);

                // Stage 2: Branchless point-to-capsule squared distance
                for c in 0..self.cap_ax.len() {
                    let dax = px - f32x8::splat(self.cap_ax[c]);
                    let day = py - f32x8::splat(self.cap_ay[c]);
                    let daz = pz - f32x8::splat(self.cap_az[c]);
                    let abx = f32x8::splat(self.cap_abx[c]);
                    let aby = f32x8::splat(self.cap_aby[c]);
                    let abz = f32x8::splat(self.cap_abz[c]);
                    let dot = dax * abx + day * aby + daz * abz;
                    let t = (dot * f32x8::splat(self.cap_inv_ab_len_sq[c]))
                        .max(zero)
                        .min(one);
                    let dx = dax - abx * t;
                    let dy = day - aby * t;
                    let dz = daz - abz * t;
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    hit_mask |= dist_sq.cmp_le(f32x8::splat(self.cap_r_sq[c]));
                }

                // Stage 3: Branchless payload / fallback link spheres
                for s in 0..self.sph_x.len() {
                    let dx = px - f32x8::splat(self.sph_x[s]);
                    let dy = py - f32x8::splat(self.sph_y[s]);
                    let dz = pz - f32x8::splat(self.sph_z[s]);
                    let dist_sq = dx * dx + dy * dy + dz * dz;
                    hit_mask |= dist_sq.cmp_le(f32x8::splat(self.sph_r_sq[s]));
                }

                let mask_arr = (hit_mask & in_aabb).to_array();
                for (lane, &m) in mask_arr.iter().enumerate() {
                    if m.to_bits() != 0 {
                        hit_bits |= 1_u8 << lane;
                    }
                }
            }

            for lane in 0..8 {
                let idx = base + lane;
                if idx >= len || valid[idx] == 0 {
                    out_tags[idx] = PointTag::Invalid;
                } else if (hit_bits & (1_u8 << lane)) != 0 {
                    out_tags[idx] = PointTag::FreeOnlyHitRobot;
                } else {
                    out_tags[idx] = PointTag::ObstacleHit;
                }
            }
            base += 8;
        }
    }

    /// Projects a borrowed [`DepthU16`] image through `sensor`'s precomputed [`crate::RayLutF32`],
    /// transforms to world coordinates via `wide::f32x8`, and runs the 3-stage SIMD self-filter
    /// into `out` with **zero heap allocations**.
    pub fn ingest_depth_u16(
        &mut self,
        sensor: &MountedSensor,
        sensor_world_pose: &Isometry3<f64>,
        depth: &DepthU16<'_>,
        min_range_m: f32,
        max_range_m: f32,
        out: &mut FilteredCloudSoA,
    ) -> Result<(), PerceptionError> {
        let Some(ref lut) = sensor.ray_lut else {
            return Err(PerceptionError::InvalidCalibration(format!(
                "sensor `{}` has no precomputed RayLutF32",
                sensor.id
            )));
        };
        let n = lut.len;
        if out.padded_len < lut.padded_len || self.valid_scratch.len() < lut.padded_len {
            return Err(PerceptionError::InvalidCalibration(
                "FilteredCloudSoA or self-filter scratch buffer too small for RayLutF32".into(),
            ));
        }

        let stride_x = lut.stride.max(1);
        let stride_y = lut.stride.max(1);
        let scale = depth.depth_scale;
        let (r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz) =
            isometry_to_f32_affine(sensor_world_pose);

        let r00_v = f32x8::splat(r00);
        let r01_v = f32x8::splat(r01);
        let r02_v = f32x8::splat(r02);
        let tx_v = f32x8::splat(tx);
        let r10_v = f32x8::splat(r10);
        let r11_v = f32x8::splat(r11);
        let r12_v = f32x8::splat(r12);
        let ty_v = f32x8::splat(ty);
        let r20_v = f32x8::splat(r20);
        let r21_v = f32x8::splat(r21);
        let r22_v = f32x8::splat(r22);
        let tz_v = f32x8::splat(tz);

        let mut base = 0usize;
        while base < lut.padded_len {
            let mut d_lanes = [0.0_f32; 8];
            for (lane, d_slot) in d_lanes.iter_mut().enumerate() {
                let idx = base + lane;
                if idx < n && lut.valid[idx] != 0 {
                    let row = idx / lut.width;
                    let col = idx % lut.width;
                    let src_idx = (row * stride_y) * depth.width + (col * stride_x);
                    if src_idx < depth.data.len() {
                        let d_m = (depth.data[src_idx] as f32) * scale;
                        if d_m >= min_range_m && d_m <= max_range_m {
                            *d_slot = d_m;
                            self.valid_scratch[idx] = 1;
                            continue;
                        }
                    }
                }
                self.valid_scratch[idx] = 0;
            }

            let (sx, sy, sz) = lut.project_f32x8(base, f32x8::new(d_lanes));
            let wx = (r00_v * sx + r01_v * sy + r02_v * sz + tx_v).to_array();
            let wy = (r10_v * sx + r11_v * sy + r12_v * sz + ty_v).to_array();
            let wz = (r20_v * sx + r21_v * sy + r22_v * sz + tz_v).to_array();

            out.x[base..base + 8].copy_from_slice(&wx);
            out.y[base..base + 8].copy_from_slice(&wy);
            out.z[base..base + 8].copy_from_slice(&wz);
            base += 8;
        }

        out.len = n;
        self.filter_world_points_soa(
            n,
            &out.x,
            &out.y,
            &out.z,
            &self.valid_scratch,
            &mut out.tags,
        );
        Ok(())
    }

    /// Projects a borrowed [`DepthF32`] image through `sensor`'s precomputed [`crate::RayLutF32`],
    /// transforms to world coordinates via `wide::f32x8`, and runs the 3-stage SIMD self-filter
    /// into `out` with **zero heap allocations**.
    pub fn ingest_depth_f32(
        &mut self,
        sensor: &MountedSensor,
        sensor_world_pose: &Isometry3<f64>,
        depth: &DepthF32<'_>,
        min_range_m: f32,
        max_range_m: f32,
        out: &mut FilteredCloudSoA,
    ) -> Result<(), PerceptionError> {
        let Some(ref lut) = sensor.ray_lut else {
            return Err(PerceptionError::InvalidCalibration(format!(
                "sensor `{}` has no precomputed RayLutF32",
                sensor.id
            )));
        };
        let n = lut.len;
        if out.padded_len < lut.padded_len || self.valid_scratch.len() < lut.padded_len {
            return Err(PerceptionError::InvalidCalibration(
                "FilteredCloudSoA or self-filter scratch buffer too small for RayLutF32".into(),
            ));
        }

        let stride_x = lut.stride.max(1);
        let stride_y = lut.stride.max(1);
        let (r00, r01, r02, tx, r10, r11, r12, ty, r20, r21, r22, tz) =
            isometry_to_f32_affine(sensor_world_pose);

        let r00_v = f32x8::splat(r00);
        let r01_v = f32x8::splat(r01);
        let r02_v = f32x8::splat(r02);
        let tx_v = f32x8::splat(tx);
        let r10_v = f32x8::splat(r10);
        let r11_v = f32x8::splat(r11);
        let r12_v = f32x8::splat(r12);
        let ty_v = f32x8::splat(ty);
        let r20_v = f32x8::splat(r20);
        let r21_v = f32x8::splat(r21);
        let r22_v = f32x8::splat(r22);
        let tz_v = f32x8::splat(tz);

        let mut base = 0usize;
        while base < lut.padded_len {
            let mut d_lanes = [0.0_f32; 8];
            for (lane, d_slot) in d_lanes.iter_mut().enumerate() {
                let idx = base + lane;
                if idx < n && lut.valid[idx] != 0 {
                    let row = idx / lut.width;
                    let col = idx % lut.width;
                    let src_idx = (row * stride_y) * depth.width + (col * stride_x);
                    if src_idx < depth.data.len() {
                        let d_m = depth.data[src_idx];
                        if d_m.is_finite() && d_m >= min_range_m && d_m <= max_range_m {
                            *d_slot = d_m;
                            self.valid_scratch[idx] = 1;
                            continue;
                        }
                    }
                }
                self.valid_scratch[idx] = 0;
            }

            let (sx, sy, sz) = lut.project_f32x8(base, f32x8::new(d_lanes));
            let wx = (r00_v * sx + r01_v * sy + r02_v * sz + tx_v).to_array();
            let wy = (r10_v * sx + r11_v * sy + r12_v * sz + ty_v).to_array();
            let wz = (r20_v * sx + r21_v * sy + r22_v * sz + tz_v).to_array();

            out.x[base..base + 8].copy_from_slice(&wx);
            out.y[base..base + 8].copy_from_slice(&wy);
            out.z[base..base + 8].copy_from_slice(&wz);
            base += 8;
        }

        out.len = n;
        self.filter_world_points_soa(
            n,
            &out.x,
            &out.y,
            &out.z,
            &self.valid_scratch,
            &mut out.tags,
        );
        Ok(())
    }

    /// Reference to the internal forward-kinematics buffer populated by [`Self::update_robot_geometry`].
    #[inline]
    pub fn transform_buffer(&self) -> &TransformBuffer {
        &self.tf_buf
    }

    /// Convenience helper for projecting a single sensor-frame point through `sensor_world_pose`.
    #[inline]
    pub fn transform_point_world(
        sensor_world_pose: &Isometry3<f64>,
        p_sensor: [f32; 3],
    ) -> [f32; 3] {
        let pw = sensor_world_pose.transform_point(&Point3::new(
            p_sensor[0] as f64,
            p_sensor[1] as f64,
            p_sensor[2] as f64,
        ));
        [pw.x as f32, pw.y as f32, pw.z as f32]
    }
}

#[allow(clippy::type_complexity)]
fn isometry_to_f32_affine(
    iso: &Isometry3<f64>,
) -> (f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32) {
    let r = iso.rotation.to_rotation_matrix();
    let m = r.matrix();
    let t = iso.translation.vector;
    (
        m[(0, 0)] as f32,
        m[(0, 1)] as f32,
        m[(0, 2)] as f32,
        t.x as f32,
        m[(1, 0)] as f32,
        m[(1, 1)] as f32,
        m[(1, 2)] as f32,
        t.y as f32,
        m[(2, 0)] as f32,
        m[(2, 1)] as f32,
        m[(2, 2)] as f32,
        t.z as f32,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CalibrationBundle, SensorCalibration, SensorMount, SensorPoseSpec};
    use crate::intrinsics::{CameraIntrinsics, CameraModel, SensorIntrinsics};

    #[test]
    fn non_divisor_camera_stride_samples_exact_strided_pixels() {
        let mut model = MultiRobotModel::new();
        let cam = CameraIntrinsics {
            width: 640,
            height: 480,
            fx: 500.0,
            fy: 500.0,
            cx: 320.0,
            cy: 240.0,
            depth_scale: 0.001,
            min_range_m: 0.1,
            max_range_m: 5.0,
            depth_noise_std_m: 0.002,
            model: CameraModel::Pinhole,
        };
        let mut bundle = CalibrationBundle::new("cam");
        bundle.sensors.push(SensorCalibration {
            id: "cam0".into(),
            label: "cam0".into(),
            frame_name: "cam0_frame".into(),
            dt_offset_s: 0.0,
            mount: SensorMount::EyeToHand { parent_frame: None },
            extrinsics: SensorPoseSpec::IDENTITY,
            intrinsics: SensorIntrinsics::Camera(cam),
        });
        let rig = bundle
            .mount_into_model_with_camera_stride(&mut model, 3)
            .unwrap();
        let sensor = rig.sensor("cam0").unwrap();
        let lut = sensor.ray_lut.as_ref().unwrap();
        assert_eq!(lut.width, 214);
        assert_eq!(lut.stride, 3);

        // Set only strided pixels (row*3, col*3) to 1.0 m and all other pixels to 3.0 m.
        // Old integer division (640 / 214 = 2) would read the 3.0 m decoy pixels!
        let mut data = vec![3000_u16; 640 * 480];
        for r in 0..lut.height {
            for c in 0..lut.width {
                data[(r * 3) * 640 + (c * 3)] = 1000;
            }
        }
        let depth = DepthU16 {
            width: 640,
            height: 480,
            depth_scale: 0.001,
            data: &data,
        };
        let env = CollisionEnvironment::new();
        let mut filter = RobotSelfFilter::new(&model, &env, SelfFilterConfig::default(), lut.len);
        let mut out = FilteredCloudSoA::with_capacity(lut.len);
        filter
            .ingest_depth_u16(sensor, &Isometry3::identity(), &depth, 0.1, 5.0, &mut out)
            .unwrap();
        for i in 0..lut.len {
            assert_eq!(out.tags[i], PointTag::ObstacleHit);
            assert!(
                (out.z[i] - 1.0).abs() < 1e-4,
                "pixel {i} read wrong stride depth z={}",
                out.z[i]
            );
        }
    }
}
