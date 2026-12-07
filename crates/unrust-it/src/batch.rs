//! CuRobo-style batched `f32` kinematics, 3D Euclidean Signed Distance Fields (`EsdfGridF32`),
//! and GPU (`wgpu` Metal / Vulkan / DX12 / WebGPU) + CPU SIMD (`f32x8`) `B x H` rollout evaluation.
//!
//! While [`crate::kinematics`] and [`crate::collision`] provide exact `f64` single-query APIs
//! backed by `parry3d-f64`, GPU kernels and wide CPU SIMD require:
//! 1. **Branchless, pointer-free `#[repr(C)]` `bytemuck::Pod` `f32` data layouts** (`FlatRobotModelF32`)
//!    that upload directly to GPU storage buffers (`wgpu`, `cudarc`, `cubecl`, or Metal).
//! 2. **Batched tensor interfaces** evaluating $N = B \times H$ configurations in a single call.
//! 3. **Branchless geometric primitives** (link sphere trees + 3D ESDF voxel grids)
//!    with zero GJK/EPA while-loop warp divergence.

use crate::collision::{
    isometry_to_parry, parry_to_isometry, AllowedCollisionMatrix, CollidingPair,
    CollisionEnvironment,
};
use crate::robot::{FrameAttachment, FrameId, JointType, LinkId, MultiRobotModel, PayloadId};
use bytemuck::{Pod, Zeroable};
use nalgebra::{Isometry3, Point3, Vector3};
use parry3d::math::Vector as ParryVector;
use parry3d::shape::{SharedShape, TypedShape};
use rayon::prelude::*;
use smallvec::SmallVec;
use wide::{f32x8, CmpGt};

/// Maximum link count supported by static `rollout.wgsl` stack arrays.
pub const MAX_WGSL_LINKS: usize = 128;

static NEXT_BATCH_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

#[inline]
fn next_batch_generation() -> u64 {
    NEXT_BATCH_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// Joint kind tag encoded as a `u32` for GPU shader / kernel compatibility.
pub const JOINT_KIND_FIXED: u32 = 0;
/// Revolute or continuous rotational joint (`u32` tag).
pub const JOINT_KIND_REVOLUTE: u32 = 1;
/// Prismatic linear joint (`u32` tag).
pub const JOINT_KIND_PRISMATIC: u32 = 2;
/// Planar $SE(2)$ mobile base joint (`q = [x, y, yaw]`, `u32` tag = 3).
pub const JOINT_KIND_PLANAR: u32 = 3;
/// Free-floating $SE(3)$ base joint (`q = [x, y, z, qx, qy, qz, qw]`, `u32` tag = 4).
pub const JOINT_KIND_FLOATING: u32 = 4;

/// Flag on [`FlatLinkSphereF32::flags`] indicating the sphere belongs to an attached payload/tool.
pub const SPHERE_FLAG_PAYLOAD: u32 = 1;

/// GPU-ready `#[repr(C)]` flat joint descriptor (`f32`, 64 bytes, 16-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct FlatJointF32 {
    /// Static translation `[tx, ty, tz]` from parent link to joint frame.
    pub origin_xyz: [f32; 3],
    /// Index into configuration vector `q` (`u32::MAX` if fixed).
    pub q_index: u32,
    /// Static unit quaternion `[qx, qy, qz, qw]` from parent link to joint frame.
    pub origin_quat_xyzw: [f32; 4],
    /// Local joint axis `[ax, ay, az]`.
    pub axis_xyz: [f32; 3],
    /// Joint kind (`0 = Fixed`, `1 = Revolute/Continuous`, `2 = Prismatic`).
    pub kind: u32,
    /// Parent link index (`u32::MAX` if attached to world root).
    pub parent_link: u32,
    /// Child link index driven by this joint.
    pub child_link: u32,
    /// Position lower bound (`f32`).
    pub min_pos: f32,
    /// Position upper bound (`f32`).
    pub max_pos: f32,
}

/// GPU-ready `#[repr(C)]` sphere primitive attached to a robot link or payload (`f32`, 32 bytes, 16-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct FlatLinkSphereF32 {
    /// Local sphere center `[x, y, z]` in owning link coordinates.
    pub local_center: [f32; 3],
    /// Sphere radius in meters.
    pub radius: f32,
    /// Owning link index (`0..num_links`).
    pub link_index: u32,
    /// Minimum safety margin (meters) applied against ESDF obstacles.
    pub esdf_margin: f32,
    /// Optional per-sphere ESDF activation distance override (`<= 0.0` falls back to global uniform).
    pub esdf_activation: f32,
    /// Bit flags (`SPHERE_FLAG_PAYLOAD` if this sphere originates from an attached payload/tool).
    pub flags: u32,
}

/// GPU-ready `#[repr(C)]` active self/inter-arm/tool sphere collision pair (`f32`, 16 bytes, 16-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct FlatSpherePairF32 {
    /// First sphere index in `FlatRobotModelF32::spheres`.
    pub sphere_a: u32,
    /// Second sphere index in `FlatRobotModelF32::spheres`.
    pub sphere_b: u32,
    /// Combined radius plus pair-specific safety margin ($r_a + r_b + d_{\text{margin}}$).
    pub combined_radius: f32,
    /// Optional per-pair activation distance override (`<= 0.0` falls back to global uniform).
    pub activation_distance: f32,
}

/// GPU-ready `#[repr(C)]` end-effector frame descriptor (`f32`, 32 bytes, 16-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct FlatEndEffectorF32 {
    /// Local translation `[x, y, z]` relative to `link_index`.
    pub local_xyz: [f32; 3],
    /// Associated link index (`0..num_links`).
    pub link_index: u32,
    /// Local rotation quaternion `[qx, qy, qz, qw]` relative to `link_index`.
    pub local_quat_xyzw: [f32; 4],
}

/// GPU uniform buffer parameters for batched rollout shaders (`64 bytes`, 16-byte aligned).
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct RolloutUniformsF32 {
    /// Number of states $N = B \times H$ in the batch.
    pub batch_size: u32,
    /// Number of actuated degrees of freedom $D$.
    pub dof: u32,
    /// Number of links $L$.
    pub num_links: u32,
    /// Number of link spheres $S$.
    pub num_spheres: u32,
    /// Number of end-effector frames $E$.
    pub num_ees: u32,
    /// Number of active self/inter-arm sphere pairs.
    pub num_self_pairs: u32,
    /// `1` if an `EsdfGridF32` is bound, `0` otherwise.
    pub has_esdf: u32,
    /// Smooth collision hinge activation distance $d_{\text{act}}$.
    pub activation_distance: f32,
    /// World-space minimum corner of the ESDF grid.
    pub esdf_origin: [f32; 3],
    /// Reciprocal voxel size `1.0 / voxel_size`.
    pub esdf_inv_voxel_size: f32,
    /// ESDF grid dimensions `[nx, ny, nz]`.
    pub esdf_dims: [u32; 3],
    /// 16-byte alignment padding.
    pub _pad: u32,
}

/// Flattened, pointer-free `f32` representation of a [`MultiRobotModel`] and its Tier-1 sphere geometry.
///
/// Designed for zero-copy upload to GPU compute buffers (CUDA / Metal MPS / `wgpu`)
/// and 8-wide SIMD (`f32x8`) execution on CPU.
#[derive(Debug, Clone)]
pub struct FlatRobotModelF32 {
    /// Monotonic generation ID assigned on compilation for GPU cache invalidation.
    pub generation: u64,
    /// Number of actuated degrees of freedom $D$.
    pub dof: usize,
    /// Number of links $L$.
    pub num_links: usize,
    /// Topologically sorted joints (`len = num_links`).
    pub joints: Vec<FlatJointF32>,
    /// Link spheres across all arms (`len = num_spheres`).
    pub spheres: Vec<FlatLinkSphereF32>,
    /// Pre-compiled active self/inter-arm sphere pairs from the [`AllowedCollisionMatrix`].
    pub active_self_pairs: Vec<FlatSpherePairF32>,
    /// End-effector descriptors for task-space rollouts.
    pub end_effectors: Vec<FlatEndEffectorF32>,
}

impl FlatRobotModelF32 {
    /// Compiles a [`MultiRobotModel`] and [`CollisionEnvironment`] (including attached payloads/tools)
    /// into a contiguous GPU/SIMD-friendly `f32` model with `0.0` fallback default margin.
    pub fn compile(model: &MultiRobotModel, env: &CollisionEnvironment) -> Self {
        Self::compile_with_default_margin(model, env, 0.0)
    }

    /// Compiles a [`MultiRobotModel`] and [`CollisionEnvironment`] (including attached payloads/tools
    /// and per-pair safety margins/activations) into a contiguous GPU/SIMD-friendly `f32` model.
    pub fn compile_with_default_margin(
        model: &MultiRobotModel,
        env: &CollisionEnvironment,
        default_margin: f64,
    ) -> Self {
        let dof = model.dof();
        let num_links = model.num_links();
        let mut joints = Vec::with_capacity(num_links);

        for joint in model.joints() {
            let t = joint.origin_transform.translation.vector;
            let q = joint.origin_transform.rotation.coords;
            let (axis, kind) = match joint.joint_type {
                JointType::Fixed => ([0.0, 0.0, 0.0], JOINT_KIND_FIXED),
                JointType::Revolute { axis } | JointType::Continuous { axis } => (
                    [axis.x as f32, axis.y as f32, axis.z as f32],
                    JOINT_KIND_REVOLUTE,
                ),
                JointType::Prismatic { axis } => (
                    [axis.x as f32, axis.y as f32, axis.z as f32],
                    JOINT_KIND_PRISMATIC,
                ),
                JointType::Planar { .. } => ([0.0, 0.0, 1.0], JOINT_KIND_PLANAR),
                JointType::Floating => ([0.0, 0.0, 0.0], JOINT_KIND_FLOATING),
            };
            let (min_pos, max_pos) = joint
                .limits
                .map(|l| (l.position.min as f32, l.position.max as f32))
                .unwrap_or((-std::f32::consts::PI, std::f32::consts::PI));

            joints.push(FlatJointF32 {
                origin_xyz: [t.x as f32, t.y as f32, t.z as f32],
                q_index: joint.q_index.map_or(u32::MAX, |idx| idx as u32),
                origin_quat_xyzw: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                axis_xyz: axis,
                kind,
                parent_link: joint.parent_link.map_or(u32::MAX, |l| l.0 as u32),
                child_link: joint.child_link.0 as u32,
                min_pos,
                max_pos,
            });
        }

        let mut spheres = Vec::new();
        let mut link_sphere_ranges = vec![0..0; num_links];
        for (link_idx, range_slot) in link_sphere_ranges.iter_mut().enumerate() {
            let link_id = LinkId(link_idx as u16);
            let start = spheres.len();
            if let Some(geom) = env.link_geometry(link_id) {
                for s in &geom.local_spheres {
                    spheres.push(FlatLinkSphereF32 {
                        local_center: [s.center.x as f32, s.center.y as f32, s.center.z as f32],
                        radius: s.radius as f32,
                        link_index: link_idx as u32,
                        esdf_margin: default_margin as f32,
                        esdf_activation: 0.0,
                        flags: 0,
                    });
                }
            }
            let end = spheres.len();
            *range_slot = start..end;
        }

        let payloads = env.attached_payloads();
        let mut payload_sphere_ranges = vec![0..0; payloads.len()];
        for (p_idx, payload) in payloads.iter().enumerate() {
            if payload.parent_link.index() >= num_links {
                continue;
            }
            let start = spheres.len();
            let esdf_margin = payload.safety_margin.unwrap_or(default_margin) as f32;
            let esdf_activation = payload.activation_distance.unwrap_or(0.0) as f32;
            for s in &payload.geometry.local_spheres {
                let local_in_link = payload.local_pose.transform_point(&s.center);
                spheres.push(FlatLinkSphereF32 {
                    local_center: [
                        local_in_link.x as f32,
                        local_in_link.y as f32,
                        local_in_link.z as f32,
                    ],
                    radius: s.radius as f32,
                    link_index: payload.parent_link.0 as u32,
                    esdf_margin,
                    esdf_activation,
                    flags: SPHERE_FLAG_PAYLOAD,
                });
            }
            payload_sphere_ranges[p_idx] = start..spheres.len();
        }

        let default_acm;
        let acm = match env.acm() {
            Some(a) => a,
            None => {
                default_acm = AllowedCollisionMatrix::from_model(model);
                &default_acm
            }
        };

        let mut active_self_pairs = Vec::new();
        acm.for_each_active_pair(|link_a, link_b| {
            let pair = CollidingPair::LinkToLink { link_a, link_b };
            let margin = env.effective_pair_margin(&pair, default_margin) as f32;
            let act = env.custom_pair_activation(&pair).unwrap_or(0.0) as f32;
            let range_a = &link_sphere_ranges[link_a.index()];
            let range_b = &link_sphere_ranges[link_b.index()];
            for sa in range_a.clone() {
                for sb in range_b.clone() {
                    active_self_pairs.push(FlatSpherePairF32 {
                        sphere_a: sa as u32,
                        sphere_b: sb as u32,
                        combined_radius: spheres[sa].radius + spheres[sb].radius + margin,
                        activation_distance: act,
                    });
                }
            }
        });

        // Payload <-> Non-Touch Link sphere pairs
        for (p_idx, payload) in payloads.iter().enumerate() {
            if payload.parent_link.index() >= num_links {
                continue;
            }
            let range_p = &payload_sphere_ranges[p_idx];
            if range_p.is_empty() {
                continue;
            }
            let payload_id = PayloadId(p_idx as u16);
            for (link_idx, range_l) in link_sphere_ranges.iter().enumerate() {
                if range_l.is_empty() {
                    continue;
                }
                let link_id = LinkId(link_idx as u16);
                if link_id == payload.parent_link
                    || payload.touch_links.contains(&link_id)
                    || !env.is_payload_link_enabled(&payload.id, link_id)
                {
                    continue;
                }
                let pair = CollidingPair::PayloadToLink {
                    payload: payload_id,
                    parent_link: payload.parent_link,
                    link: link_id,
                };
                let margin = env.effective_pair_margin(&pair, default_margin) as f32;
                let act = env.custom_pair_activation(&pair).unwrap_or(0.0) as f32;
                for sa in range_p.clone() {
                    for sb in range_l.clone() {
                        active_self_pairs.push(FlatSpherePairF32 {
                            sphere_a: sa as u32,
                            sphere_b: sb as u32,
                            combined_radius: spheres[sa].radius + spheres[sb].radius + margin,
                            activation_distance: act,
                        });
                    }
                }
            }
        }

        // Payload <-> Payload sphere pairs (tool-to-tool)
        for p_a in 0..payloads.len() {
            let pa = &payloads[p_a];
            let range_a = &payload_sphere_ranges[p_a];
            if pa.parent_link.index() >= num_links || range_a.is_empty() {
                continue;
            }
            for (p_b, pb) in payloads.iter().enumerate().skip(p_a + 1) {
                let range_b = &payload_sphere_ranges[p_b];
                if pb.parent_link.index() >= num_links
                    || range_b.is_empty()
                    || pa.parent_link == pb.parent_link
                    || !env.is_payload_pair_enabled(&pa.id, &pb.id)
                {
                    continue;
                }
                let pair = CollidingPair::PayloadToPayload {
                    payload_a: PayloadId(p_a as u16),
                    parent_link_a: pa.parent_link,
                    payload_b: PayloadId(p_b as u16),
                    parent_link_b: pb.parent_link,
                };
                let margin = env.effective_pair_margin(&pair, default_margin) as f32;
                let act = env.custom_pair_activation(&pair).unwrap_or(0.0) as f32;
                for sa in range_a.clone() {
                    for sb in range_b.clone() {
                        active_self_pairs.push(FlatSpherePairF32 {
                            sphere_a: sa as u32,
                            sphere_b: sb as u32,
                            combined_radius: spheres[sa].radius + spheres[sb].radius + margin,
                            activation_distance: act,
                        });
                    }
                }
            }
        }

        let mut end_effectors = Vec::new();
        for group in model.groups() {
            for &ee_frame in &group.end_effectors {
                if let Some((link_id, local_iso)) = Self::resolve_frame_to_link(model, ee_frame) {
                    let t = local_iso.translation.vector;
                    let q = local_iso.rotation.coords;
                    end_effectors.push(FlatEndEffectorF32 {
                        local_xyz: [t.x as f32, t.y as f32, t.z as f32],
                        link_index: link_id.0 as u32,
                        local_quat_xyzw: [q.x as f32, q.y as f32, q.z as f32, q.w as f32],
                    });
                }
            }
        }

        Self {
            generation: next_batch_generation(),
            dof,
            num_links,
            joints,
            spheres,
            active_self_pairs,
            end_effectors,
        }
    }

    fn resolve_frame_to_link(
        model: &MultiRobotModel,
        frame: FrameId,
    ) -> Option<(LinkId, Isometry3<f64>)> {
        let node = model.frame_graph().node(frame)?;
        match node.attachment {
            FrameAttachment::WorldRoot => None,
            FrameAttachment::Link(link_id) => Some((link_id, Isometry3::identity())),
            FrameAttachment::FixedOffset { .. } => {
                Some((node.associated_link?, node.link_to_frame))
            }
        }
    }
}

/// 3D Euclidean Signed Distance Field (`f32`) for branchless $O(1)$ GPU/SIMD trilinear distance & gradient queries.
#[derive(Debug, Clone)]
pub struct EsdfGridF32 {
    /// Monotonic generation ID incremented whenever grid contents change.
    pub generation: u64,
    /// World-space minimum corner `[ox, oy, oz]` in meters.
    pub origin: [f32; 3],
    /// Voxel size in meters.
    pub voxel_size: f32,
    /// Precomputed `1.0 / voxel_size`.
    pub inv_voxel_size: f32,
    /// Grid dimensions `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Flattened `Z -> Y -> X` contiguous buffer of signed distances in meters (`len = nx * ny * nz`).
    pub distances: Vec<f32>,
}

impl EsdfGridF32 {
    /// Allocates a new ESDF grid initialized to `default_distance` (e.g., truncation distance).
    pub fn new(origin: [f32; 3], voxel_size: f32, dims: [usize; 3], default_distance: f32) -> Self {
        assert!(voxel_size > 0.0, "voxel_size must be positive");
        let total = dims[0] * dims[1] * dims[2];
        Self {
            generation: next_batch_generation(),
            origin,
            voxel_size,
            inv_voxel_size: 1.0 / voxel_size,
            dims,
            distances: vec![default_distance; total],
        }
    }

    /// Marks this ESDF grid as updated so resident GPU caches refresh on next evaluation.
    #[inline]
    pub fn bump_generation(&mut self) {
        self.generation = next_batch_generation();
    }

    /// Resets every voxel in the ESDF grid to `default_distance`.
    pub fn clear(&mut self, default_distance: f32) {
        self.distances.fill(default_distance);
        self.bump_generation();
    }

    /// Carves an arbitrary `parry3d` `SharedShape` posed at `pose` into the ESDF grid
    /// using parallel `rayon` Z-slice evaluation and exact signed distances (negative inside).
    pub fn carve_shape(&mut self, shape: &SharedShape, pose: &Isometry3<f64>) {
        match shape.as_typed_shape() {
            TypedShape::Ball(ball) => {
                let c = pose.translation.vector;
                self.add_sphere_obstacle([c.x as f32, c.y as f32, c.z as f32], ball.radius as f32);
                return;
            }
            TypedShape::Compound(compound) => {
                for (sub_pose, sub_shape) in compound.shapes() {
                    let world_sub = *pose * parry_to_isometry(sub_pose);
                    self.carve_shape(sub_shape, &world_sub);
                }
                return;
            }
            _ => {}
        }

        let [nx, ny, _nz] = self.dims;
        let stride_y = nx;
        let stride_z = nx * ny;
        if stride_z == 0 {
            return;
        }
        let origin = self.origin;
        let voxel_size = self.voxel_size;
        let parry_pose = isometry_to_parry(pose);
        let shape_ref = shape.as_ref();

        self.distances
            .par_chunks_mut(stride_z)
            .enumerate()
            .for_each(|(iz, slice)| {
                let pz = (origin[2] + (iz as f32 + 0.5) * voxel_size) as f64;
                for iy in 0..ny {
                    let py = (origin[1] + (iy as f32 + 0.5) * voxel_size) as f64;
                    let row_off = iy * stride_y;
                    for ix in 0..nx {
                        let px = (origin[0] + (ix as f32 + 0.5) * voxel_size) as f64;
                        let pt = ParryVector::new(px, py, pz);
                        let proj = shape_ref.project_point(&parry_pose, pt, false);
                        let dist = (proj.point - pt).length();
                        let signed_d = if proj.is_inside { -dist } else { dist } as f32;
                        let slot = &mut slice[row_off + ix];
                        if signed_d < *slot {
                            *slot = signed_d;
                        }
                    }
                }
            });
        self.bump_generation();
    }

    /// Carves all active obstacles currently registered in `env` into this ESDF grid.
    pub fn carve_collision_environment(&mut self, env: &CollisionEnvironment) {
        for (_, obs) in env.active_obstacles() {
            self.carve_shape(&obs.shape, &obs.pose);
        }
    }

    /// Maps a world-space AABB `[min_w, max_w]` into clamped inclusive voxel index bounds
    /// `(min_idx, max_idx)`, returning `None` if the AABB does not intersect the grid volume.
    pub fn voxel_region_for_world_aabb(
        &self,
        min_w: [f32; 3],
        max_w: [f32; 3],
    ) -> Option<([usize; 3], [usize; 3])> {
        let mut min_idx = [0_usize; 3];
        let mut max_idx = [0_usize; 3];
        for a in 0..3 {
            let dim = self.dims[a];
            if dim == 0 {
                return None;
            }
            let lo = ((min_w[a] - self.origin[a]) * self.inv_voxel_size - 0.5).floor() as isize;
            let hi = ((max_w[a] - self.origin[a]) * self.inv_voxel_size - 0.5).ceil() as isize;
            if hi < 0 || lo >= dim as isize {
                return None;
            }
            min_idx[a] = lo.max(0) as usize;
            max_idx[a] = (hi.min(dim as isize - 1)).max(0) as usize;
        }
        Some((min_idx, max_idx))
    }

    /// Resets voxels inside the inclusive index box `[min_idx, max_idx]` to `default_distance`.
    pub fn clear_region(
        &mut self,
        min_idx: [usize; 3],
        max_idx: [usize; 3],
        default_distance: f32,
    ) {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return;
        }
        let x0 = min_idx[0].min(nx - 1);
        let x1 = max_idx[0].min(nx - 1);
        let y0 = min_idx[1].min(ny - 1);
        let y1 = max_idx[1].min(ny - 1);
        let z0 = min_idx[2].min(nz - 1);
        let z1 = max_idx[2].min(nz - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }
        let stride_y = nx;
        let stride_z = nx * ny;
        for iz in z0..=z1 {
            let z_off = iz * stride_z;
            for iy in y0..=y1 {
                let row_off = z_off + iy * stride_y;
                self.distances[(row_off + x0)..=(row_off + x1)].fill(default_distance);
            }
        }
        self.bump_generation();
    }

    /// Carves `shape` posed at `pose` only inside the inclusive voxel index box `[min_idx, max_idx]`.
    pub fn carve_shape_in_region(
        &mut self,
        shape: &SharedShape,
        pose: &Isometry3<f64>,
        min_idx: [usize; 3],
        max_idx: [usize; 3],
    ) {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return;
        }
        let x0 = min_idx[0].min(nx - 1);
        let x1 = max_idx[0].min(nx - 1);
        let y0 = min_idx[1].min(ny - 1);
        let y1 = max_idx[1].min(ny - 1);
        let z0 = min_idx[2].min(nz - 1);
        let z1 = max_idx[2].min(nz - 1);
        if x0 > x1 || y0 > y1 || z0 > z1 {
            return;
        }

        let stride_y = nx;
        let stride_z = nx * ny;
        let origin = self.origin;
        let voxel_size = self.voxel_size;

        match shape.as_typed_shape() {
            TypedShape::Ball(ball) => {
                let c = pose.translation.vector;
                let center = [c.x as f32, c.y as f32, c.z as f32];
                let radius = ball.radius as f32;
                for iz in z0..=z1 {
                    let pz = origin[2] + (iz as f32 + 0.5) * voxel_size;
                    let dz = pz - center[2];
                    for iy in y0..=y1 {
                        let py = origin[1] + (iy as f32 + 0.5) * voxel_size;
                        let dy = py - center[1];
                        let row_off = iz * stride_z + iy * stride_y;
                        for ix in x0..=x1 {
                            let px = origin[0] + (ix as f32 + 0.5) * voxel_size;
                            let dx = px - center[0];
                            let dist = (dx * dx + dy * dy + dz * dz).sqrt() - radius;
                            let slot = &mut self.distances[row_off + ix];
                            if dist < *slot {
                                *slot = dist;
                            }
                        }
                    }
                }
                self.bump_generation();
                return;
            }
            TypedShape::Compound(compound) => {
                for (sub_pose, sub_shape) in compound.shapes() {
                    let world_sub = *pose * parry_to_isometry(sub_pose);
                    self.carve_shape_in_region(sub_shape, &world_sub, [x0, y0, z0], [x1, y1, z1]);
                }
                return;
            }
            _ => {}
        }

        let parry_pose = isometry_to_parry(pose);
        let shape_ref = shape.as_ref();
        let z_count = z1 - z0 + 1;
        let sub_slice = &mut self.distances[z0 * stride_z..(z1 + 1) * stride_z];

        let carve_slice = |(rel_z, slice): (usize, &mut [f32])| {
            let iz = z0 + rel_z;
            let pz = (origin[2] + (iz as f32 + 0.5) * voxel_size) as f64;
            for iy in y0..=y1 {
                let py = (origin[1] + (iy as f32 + 0.5) * voxel_size) as f64;
                let row_off = iy * stride_y;
                for ix in x0..=x1 {
                    let px = (origin[0] + (ix as f32 + 0.5) * voxel_size) as f64;
                    let pt = ParryVector::new(px, py, pz);
                    let proj = shape_ref.project_point(&parry_pose, pt, false);
                    let dist = (proj.point - pt).length();
                    let signed_d = if proj.is_inside { -dist } else { dist } as f32;
                    let slot = &mut slice[row_off + ix];
                    if signed_d < *slot {
                        *slot = signed_d;
                    }
                }
            }
        };

        if z_count >= 4 {
            sub_slice
                .par_chunks_mut(stride_z)
                .enumerate()
                .for_each(carve_slice);
        } else {
            sub_slice
                .chunks_mut(stride_z)
                .enumerate()
                .for_each(carve_slice);
        }
        self.bump_generation();
    }

    /// Carves `shape` posed at `pose` only within its world AABB expanded by `truncation + voxel_size`.
    pub fn carve_shape_bounded(
        &mut self,
        shape: &SharedShape,
        pose: &Isometry3<f64>,
        truncation: f32,
    ) {
        let aabb = shape.compute_aabb(&isometry_to_parry(pose));
        let pad = truncation.max(0.0) + self.voxel_size;
        let min_w = [
            aabb.mins.x as f32 - pad,
            aabb.mins.y as f32 - pad,
            aabb.mins.z as f32 - pad,
        ];
        let max_w = [
            aabb.maxs.x as f32 + pad,
            aabb.maxs.y as f32 + pad,
            aabb.maxs.z as f32 + pad,
        ];
        if let Some((min_idx, max_idx)) = self.voxel_region_for_world_aabb(min_w, max_w) {
            self.carve_shape_in_region(shape, pose, min_idx, max_idx);
        }
    }

    /// Carves an analytical spherical obstacle `(center, radius)` into the ESDF grid
    /// via exact $\min(d_{\text{existing}}, \|\mathbf{p} - \mathbf{c}\|_2 - r)$ composition.
    pub fn add_sphere_obstacle(&mut self, center: [f32; 3], radius: f32) {
        let [nx, ny, nz] = self.dims;
        let stride_y = nx;
        let stride_z = nx * ny;

        for iz in 0..nz {
            let pz = self.origin[2] + (iz as f32 + 0.5) * self.voxel_size;
            let dz = pz - center[2];
            for iy in 0..ny {
                let py = self.origin[1] + (iy as f32 + 0.5) * self.voxel_size;
                let dy = py - center[1];
                let row_off = iz * stride_z + iy * stride_y;
                for ix in 0..nx {
                    let px = self.origin[0] + (ix as f32 + 0.5) * self.voxel_size;
                    let dx = px - center[0];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt() - radius;
                    let slot = &mut self.distances[row_off + ix];
                    if dist < *slot {
                        *slot = dist;
                    }
                }
            }
        }
        self.bump_generation();
    }
    pub fn add_aabb_obstacle(&mut self, min_corner: [f32; 3], max_corner: [f32; 3]) {
        let half = [
            0.5 * (max_corner[0] - min_corner[0]),
            0.5 * (max_corner[1] - min_corner[1]),
            0.5 * (max_corner[2] - min_corner[2]),
        ];
        let center = [
            0.5 * (min_corner[0] + max_corner[0]),
            0.5 * (min_corner[1] + max_corner[1]),
            0.5 * (min_corner[2] + max_corner[2]),
        ];
        let [nx, ny, nz] = self.dims;
        let stride_y = nx;
        let stride_z = nx * ny;

        for iz in 0..nz {
            let qz =
                (self.origin[2] + (iz as f32 + 0.5) * self.voxel_size - center[2]).abs() - half[2];
            for iy in 0..ny {
                let qy = (self.origin[1] + (iy as f32 + 0.5) * self.voxel_size - center[1]).abs()
                    - half[1];
                let row_off = iz * stride_z + iy * stride_y;
                for ix in 0..nx {
                    let qx = (self.origin[0] + (ix as f32 + 0.5) * self.voxel_size - center[0])
                        .abs()
                        - half[0];
                    let out_x = qx.max(0.0);
                    let out_y = qy.max(0.0);
                    let out_z = qz.max(0.0);
                    let outside = (out_x * out_x + out_y * out_y + out_z * out_z).sqrt();
                    let inside = qx.max(qy.max(qz)).min(0.0);
                    let dist = outside + inside;
                    let slot = &mut self.distances[row_off + ix];
                    if dist < *slot {
                        *slot = dist;
                    }
                }
            }
        }
        self.bump_generation();
    }

    /// $O(1)$ branchless trilinear interpolation of signed distance only at world point `p = [x, y, z]`.
    #[inline]
    pub fn sample_distance(&self, p: [f32; 3]) -> Option<f32> {
        let gx = (p[0] - self.origin[0]) * self.inv_voxel_size - 0.5;
        let gy = (p[1] - self.origin[1]) * self.inv_voxel_size - 0.5;
        let gz = (p[2] - self.origin[2]) * self.inv_voxel_size - 0.5;

        if gx < 0.0 || gy < 0.0 || gz < 0.0 {
            return None;
        }
        let (ix, iy, iz) = (gx as usize, gy as usize, gz as usize);
        if ix + 1 >= self.dims[0] || iy + 1 >= self.dims[1] || iz + 1 >= self.dims[2] {
            return None;
        }

        let (tx, ty, tz) = (gx - ix as f32, gy - iy as f32, gz - iz as f32);
        let stride_y = self.dims[0];
        let stride_z = self.dims[0] * self.dims[1];
        let base = iz * stride_z + iy * stride_y + ix;

        let c000 = self.distances[base];
        let c100 = self.distances[base + 1];
        let c010 = self.distances[base + stride_y];
        let c110 = self.distances[base + stride_y + 1];
        let c001 = self.distances[base + stride_z];
        let c101 = self.distances[base + stride_z + 1];
        let c011 = self.distances[base + stride_z + stride_y];
        let c111 = self.distances[base + stride_z + stride_y + 1];

        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;

        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        Some(c0 * (1.0 - tz) + c1 * tz)
    }

    /// $O(1)$ branchless trilinear interpolation of signed distance and unit gradient `[gx, gy, gz]`
    /// at world point `p = [x, y, z]`.
    #[inline]
    pub fn sample_distance_and_gradient(&self, p: [f32; 3]) -> Option<(f32, [f32; 3])> {
        let gx = (p[0] - self.origin[0]) * self.inv_voxel_size - 0.5;
        let gy = (p[1] - self.origin[1]) * self.inv_voxel_size - 0.5;
        let gz = (p[2] - self.origin[2]) * self.inv_voxel_size - 0.5;

        if gx < 0.0 || gy < 0.0 || gz < 0.0 {
            return None;
        }
        let (ix, iy, iz) = (gx as usize, gy as usize, gz as usize);
        if ix + 1 >= self.dims[0] || iy + 1 >= self.dims[1] || iz + 1 >= self.dims[2] {
            return None;
        }

        let (tx, ty, tz) = (gx - ix as f32, gy - iy as f32, gz - iz as f32);
        let stride_y = self.dims[0];
        let stride_z = self.dims[0] * self.dims[1];
        let base = iz * stride_z + iy * stride_y + ix;

        let c000 = self.distances[base];
        let c100 = self.distances[base + 1];
        let c010 = self.distances[base + stride_y];
        let c110 = self.distances[base + stride_y + 1];
        let c001 = self.distances[base + stride_z];
        let c101 = self.distances[base + stride_z + 1];
        let c011 = self.distances[base + stride_z + stride_y];
        let c111 = self.distances[base + stride_z + stride_y + 1];

        let c00 = c000 * (1.0 - tx) + c100 * tx;
        let c10 = c010 * (1.0 - tx) + c110 * tx;
        let c01 = c001 * (1.0 - tx) + c101 * tx;
        let c11 = c011 * (1.0 - tx) + c111 * tx;

        let c0 = c00 * (1.0 - ty) + c10 * ty;
        let c1 = c01 * (1.0 - ty) + c11 * ty;
        let dist = c0 * (1.0 - tz) + c1 * tz;

        let dc_dx = ((c100 - c000) * (1.0 - ty) + (c110 - c010) * ty) * (1.0 - tz)
            + ((c101 - c001) * (1.0 - ty) + (c111 - c011) * ty) * tz;
        let dc_dy = (c10 - c00) * (1.0 - tz) + (c11 - c01) * tz;
        let dc_dz = c1 - c0;

        let raw_gx = dc_dx * self.inv_voxel_size;
        let raw_gy = dc_dy * self.inv_voxel_size;
        let raw_gz = dc_dz * self.inv_voxel_size;
        let norm = (raw_gx * raw_gx + raw_gy * raw_gy + raw_gz * raw_gz).sqrt();
        let grad = if norm > 1e-7 {
            [raw_gx / norm, raw_gy / norm, raw_gz / norm]
        } else {
            [0.0, 0.0, 1.0]
        };

        Some((dist, grad))
    }
}

/// Hardware-agnostic trait for batched `f32` Forward Kinematics and Collision Rollouts
/// (implemented by [`CpuSimdBatchBackend`] and [`WgpuBatchBackend`]).
pub trait BatchRolloutBackend: Send + Sync {
    /// Evaluates Forward Kinematics for a batch of $N$ configurations (`q_batch.len() == N * dof`),
    /// writing world-space spheres `[x, y, z, r]` (`len = N * num_spheres`)
    /// and end-effector poses `[tx, ty, tz, qx, qy, qz, qw]` (`len = N * num_ees`).
    fn forward_kinematics_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        q_batch: &[f32],
        out_world_spheres: &mut [[f32; 4]],
        out_ee_poses: &mut [[f32; 7]],
    );

    /// Evaluates smooth CuRobo-style collision cost for a batch of $N$ states (`N = B * H` rollouts)
    /// against self/inter-arm sphere pairs and an [`EsdfGridF32`], writing one cost per state into `out_costs`.
    fn collision_cost_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        q_batch: &[f32],
        activation_distance: f32,
        out_costs: &mut [f32],
    );
}

/// CPU backend using 8-wide `f32x8` SIMD and `rayon` multi-threading.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuSimdBatchBackend;

impl CpuSimdBatchBackend {
    /// Processes 8 configurations simultaneously in lockstep using 8-wide `f32x8` SIMD registers.
    #[inline]
    pub fn fk_8_wide(
        model: &FlatRobotModelF32,
        q_8: &[f32],
        out_spheres_8: &mut [[f32; 4]],
        out_ees_8: &mut [[f32; 7]],
    ) {
        let dof = model.dof;
        let mut q_simd: SmallVec<[f32x8; 32]> = SmallVec::with_capacity(dof);
        for d in 0..dof {
            q_simd.push(f32x8::from([
                q_8[d],
                q_8[dof + d],
                q_8[2 * dof + d],
                q_8[3 * dof + d],
                q_8[4 * dof + d],
                q_8[5 * dof + d],
                q_8[6 * dof + d],
                q_8[7 * dof + d],
            ]));
        }

        let mut link_t: SmallVec<[[f32x8; 3]; 32]> = SmallVec::new();
        let mut link_q: SmallVec<[[f32x8; 4]; 32]> = SmallVec::new();
        fk_links_generic(model, &q_simd, &mut link_t, &mut link_q);

        let num_spheres = model.spheres.len();
        for (s_idx, s) in model.spheres.iter().enumerate() {
            let l_idx = s.link_index as usize;
            let local_p = [
                f32x8::splat(s.local_center[0]),
                f32x8::splat(s.local_center[1]),
                f32x8::splat(s.local_center[2]),
            ];
            let world_p = batch_transform_point(&link_t[l_idx], &link_q[l_idx], &local_p);
            let wx: [f32; 8] = world_p[0].into();
            let wy: [f32; 8] = world_p[1].into();
            let wz: [f32; 8] = world_p[2].into();
            for lane in 0..8 {
                out_spheres_8[lane * num_spheres + s_idx] =
                    [wx[lane], wy[lane], wz[lane], s.radius];
            }
        }

        let num_ees = model.end_effectors.len();
        for (ee_idx, ee) in model.end_effectors.iter().enumerate() {
            let l_idx = ee.link_index as usize;
            let local_t = [
                f32x8::splat(ee.local_xyz[0]),
                f32x8::splat(ee.local_xyz[1]),
                f32x8::splat(ee.local_xyz[2]),
            ];
            let local_q = [
                f32x8::splat(ee.local_quat_xyzw[0]),
                f32x8::splat(ee.local_quat_xyzw[1]),
                f32x8::splat(ee.local_quat_xyzw[2]),
                f32x8::splat(ee.local_quat_xyzw[3]),
            ];
            let ee_t = batch_transform_point(&link_t[l_idx], &link_q[l_idx], &local_t);
            let ee_q = batch_quat_mul(&link_q[l_idx], &local_q);

            let tx: [f32; 8] = ee_t[0].into();
            let ty: [f32; 8] = ee_t[1].into();
            let tz: [f32; 8] = ee_t[2].into();
            let qx: [f32; 8] = ee_q[0].into();
            let qy: [f32; 8] = ee_q[1].into();
            let qz: [f32; 8] = ee_q[2].into();
            let qw: [f32; 8] = ee_q[3].into();

            for lane in 0..8 {
                out_ees_8[lane * num_ees + ee_idx] = [
                    tx[lane], ty[lane], tz[lane], qx[lane], qy[lane], qz[lane], qw[lane],
                ];
            }
        }
    }

    /// Scalar single-state FK fallback for remainder items (`N % 8`).
    #[inline]
    pub fn fk_scalar(
        model: &FlatRobotModelF32,
        q: &[f32],
        out_spheres: &mut [[f32; 4]],
        out_ees: &mut [[f32; 7]],
    ) {
        let mut link_t: SmallVec<[[f32; 3]; 32]> = SmallVec::new();
        let mut link_q: SmallVec<[[f32; 4]; 32]> = SmallVec::new();
        fk_links_generic(model, q, &mut link_t, &mut link_q);

        for (s_idx, s) in model.spheres.iter().enumerate() {
            let l_idx = s.link_index as usize;
            let wp = batch_transform_point(&link_t[l_idx], &link_q[l_idx], &s.local_center);
            out_spheres[s_idx] = [wp[0], wp[1], wp[2], s.radius];
        }

        for (ee_idx, ee) in model.end_effectors.iter().enumerate() {
            let l_idx = ee.link_index as usize;
            let t = batch_transform_point(&link_t[l_idx], &link_q[l_idx], &ee.local_xyz);
            let q_ee = batch_quat_mul(&link_q[l_idx], &ee.local_quat_xyzw);
            out_ees[ee_idx] = [t[0], t[1], t[2], q_ee[0], q_ee[1], q_ee[2], q_ee[3]];
        }
    }
}

impl BatchRolloutBackend for CpuSimdBatchBackend {
    fn forward_kinematics_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        q_batch: &[f32],
        out_world_spheres: &mut [[f32; 4]],
        out_ee_poses: &mut [[f32; 7]],
    ) {
        let dof = model.dof.max(1);
        let batch_size = q_batch.len() / dof;
        let num_spheres = model.spheres.len();
        let num_ees = model.end_effectors.len();
        assert_eq!(out_world_spheres.len(), batch_size * num_spheres);
        assert_eq!(out_ee_poses.len(), batch_size * num_ees);

        let chunk_8 = 8;
        let num_chunks = batch_size / chunk_8;

        if num_chunks > 0 {
            q_batch[..num_chunks * chunk_8 * dof]
                .par_chunks_exact(chunk_8 * dof)
                .zip(
                    out_world_spheres[..num_chunks * chunk_8 * num_spheres]
                        .par_chunks_exact_mut(chunk_8.max(1) * num_spheres.max(1)),
                )
                .zip(
                    out_ee_poses[..num_chunks * chunk_8 * num_ees]
                        .par_chunks_exact_mut(chunk_8.max(1) * num_ees.max(1)),
                )
                .for_each(|((q_chunk, spheres_chunk), ees_chunk)| {
                    Self::fk_8_wide(model, q_chunk, spheres_chunk, ees_chunk);
                });
        }

        for b in (num_chunks * chunk_8)..batch_size {
            let q_slice = &q_batch[b * dof..(b + 1) * dof];
            let s_slice = &mut out_world_spheres[b * num_spheres..(b + 1) * num_spheres];
            let e_slice = &mut out_ee_poses[b * num_ees..(b + 1) * num_ees];
            Self::fk_scalar(model, q_slice, s_slice, e_slice);
        }
    }

    fn collision_cost_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        q_batch: &[f32],
        activation_distance: f32,
        out_costs: &mut [f32],
    ) {
        let dof = model.dof.max(1);
        let batch_size = q_batch.len() / dof;
        assert_eq!(out_costs.len(), batch_size);

        let num_spheres = model.spheres.len();
        let act = activation_distance.max(1e-4);
        let inv_two_act = 0.5 / act;

        let num_chunks = batch_size / 8;
        if num_chunks > 0 {
            q_batch[..num_chunks * 8 * dof]
                .par_chunks_exact(8 * dof)
                .zip(out_costs[..num_chunks * 8].par_chunks_exact_mut(8))
                .for_each(|(q_chunk, cost_chunk)| {
                    let mut q_simd: SmallVec<[f32x8; 32]> = SmallVec::with_capacity(dof);
                    for d in 0..dof {
                        q_simd.push(f32x8::from([
                            q_chunk[d],
                            q_chunk[dof + d],
                            q_chunk[2 * dof + d],
                            q_chunk[3 * dof + d],
                            q_chunk[4 * dof + d],
                            q_chunk[5 * dof + d],
                            q_chunk[6 * dof + d],
                            q_chunk[7 * dof + d],
                        ]));
                    }

                    let mut link_t: SmallVec<[[f32x8; 3]; 32]> = SmallVec::new();
                    let mut link_q: SmallVec<[[f32x8; 4]; 32]> = SmallVec::new();
                    fk_links_generic(model, &q_simd, &mut link_t, &mut link_q);

                    let mut spheres_chunk: SmallVec<[[f32; 4]; 512]> =
                        smallvec::smallvec![[0.0_f32; 4]; 8 * num_spheres];
                    for (s_idx, s) in model.spheres.iter().enumerate() {
                        let l_idx = s.link_index as usize;
                        let local_p = [
                            f32x8::splat(s.local_center[0]),
                            f32x8::splat(s.local_center[1]),
                            f32x8::splat(s.local_center[2]),
                        ];
                        let world_p =
                            batch_transform_point(&link_t[l_idx], &link_q[l_idx], &local_p);
                        let wx: [f32; 8] = world_p[0].into();
                        let wy: [f32; 8] = world_p[1].into();
                        let wz: [f32; 8] = world_p[2].into();
                        for lane in 0..8 {
                            spheres_chunk[lane * num_spheres + s_idx] =
                                [wx[lane], wy[lane], wz[lane], s.radius];
                        }
                    }

                    for lane in 0..8 {
                        let spheres_b =
                            &spheres_chunk[lane * num_spheres..(lane + 1) * num_spheres];
                        cost_chunk[lane] = eval_single_state_collision_cost(
                            model,
                            esdf,
                            spheres_b,
                            act,
                            inv_two_act,
                        );
                    }
                });
        }

        let tail_start = num_chunks * 8;
        if tail_start < batch_size {
            let mut link_t: SmallVec<[[f32; 3]; 32]> = SmallVec::new();
            let mut link_q: SmallVec<[[f32; 4]; 32]> = SmallVec::new();
            let mut spheres_buf: SmallVec<[[f32; 4]; 64]> =
                smallvec::smallvec![[0.0_f32; 4]; num_spheres];
            for b in tail_start..batch_size {
                let q_slice = &q_batch[b * dof..(b + 1) * dof];
                fk_links_generic(model, q_slice, &mut link_t, &mut link_q);
                for (s_idx, s) in model.spheres.iter().enumerate() {
                    let l_idx = s.link_index as usize;
                    let wp = batch_transform_point(&link_t[l_idx], &link_q[l_idx], &s.local_center);
                    spheres_buf[s_idx] = [wp[0], wp[1], wp[2], s.radius];
                }
                out_costs[b] =
                    eval_single_state_collision_cost(model, esdf, &spheres_buf, act, inv_two_act);
            }
        }
    }
}

#[inline]
fn eval_single_state_collision_cost(
    model: &FlatRobotModelF32,
    esdf: Option<&EsdfGridF32>,
    spheres_b: &[[f32; 4]],
    act: f32,
    inv_two_act: f32,
) -> f32 {
    let mut total_cost = 0.0_f32;

    for pair in &model.active_self_pairs {
        let sa = spheres_b[pair.sphere_a as usize];
        let sb = spheres_b[pair.sphere_b as usize];
        let dx = sa[0] - sb[0];
        let dy = sa[1] - sb[1];
        let dz = sa[2] - sb[2];
        let d = (dx * dx + dy * dy + dz * dz).sqrt() - pair.combined_radius;
        let (pair_act, pair_inv_two_act) = if pair.activation_distance > 0.0 {
            let a = pair.activation_distance.max(1e-4);
            (a, 0.5 / a)
        } else {
            (act, inv_two_act)
        };
        total_cost += smooth_hinge_cost(d, pair_act, pair_inv_two_act);
    }

    if let Some(grid) = esdf {
        for (s_meta, s) in model.spheres.iter().zip(spheres_b.iter()) {
            if let Some(voxel_d) = grid.sample_distance([s[0], s[1], s[2]]) {
                let d = voxel_d - (s[3] + s_meta.esdf_margin);
                let (s_act, s_inv_two_act) = if s_meta.esdf_activation > 0.0 {
                    let a = s_meta.esdf_activation.max(1e-4);
                    (a, 0.5 / a)
                } else {
                    (act, inv_two_act)
                };
                total_cost += smooth_hinge_cost(d, s_act, s_inv_two_act);
            }
        }
    }

    total_cost
}

/// Cross-platform GPU compute backend powered by `wgpu` (Metal on Apple Silicon, Vulkan on Linux/Windows, DX12, WebGPU).
///
/// Compiles and dispatches `rollout.wgsl` (`fk_main` and `collision_main` compute shaders).
/// On headless CI environments without a hardware GPU, `WgpuBatchBackend` initializes `wgpu`'s
/// `Noop` validation backend so the WGSL shader, pipeline layouts, buffer alignments, and dispatches
/// are strictly verified by `naga`/`wgpu-core`, while transparently populating results via [`CpuSimdBatchBackend`].
#[cfg(feature = "gpu")]
pub struct WgpuBatchBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: wgpu::AdapterInfo,
    group0_layout: wgpu::BindGroupLayout,
    group1_layout: wgpu::BindGroupLayout,
    fk_pipeline: wgpu::ComputePipeline,
    collision_pipeline: wgpu::ComputePipeline,
}

#[cfg(feature = "gpu")]
impl WgpuBatchBackend {
    /// Initializes the `wgpu` compute device, queue, and compiled `rollout.wgsl` pipelines synchronously.
    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
    }

    /// Initializes the `wgpu` compute device, queue, and compiled `rollout.wgsl` pipelines asynchronously.
    pub async fn new_async() -> Result<Self, String> {
        // 1. Try hardware GPU backends first (Metal, Vulkan, DX12, GL)
        let hw_instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY | wgpu::Backends::GL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = match hw_instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                ..Default::default()
            })
            .await
        {
            Ok(a) => a,
            Err(_) => {
                // Fall back to wgpu's Noop backend on headless CI machines so WGSL compilation,
                // bind-group layouts, and command encoding are still validated.
                let noop_instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::NOOP,
                    backend_options: wgpu::BackendOptions {
                        noop: wgpu::NoopBackendOptions {
                            enable: true,
                            ..Default::default()
                        },
                        ..Default::default()
                    },
                    ..wgpu::InstanceDescriptor::new_without_display_handle()
                });
                noop_instance
                    .request_adapter(&wgpu::RequestAdapterOptions::default())
                    .await
                    .map_err(|e| format!("failed to acquire hardware or noop wgpu adapter: {e}"))?
            }
        };

        let adapter_info = adapter.get_info();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("unrust-it-rollout-device"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                ..Default::default()
            })
            .await
            .map_err(|e| format!("failed to create wgpu device: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("unrust-it-rollout-wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("rollout.wgsl").into()),
        });

        let storage_ro = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let storage_rw = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };

        let group0_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unrust-it-group0-layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                storage_ro(1), // joints
                storage_ro(2), // spheres
                storage_ro(3), // end_effectors
                storage_ro(4), // q_batch
                storage_rw(5), // out_world_spheres
                storage_rw(6), // out_ee_poses
            ],
        });

        let group1_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("unrust-it-group1-layout"),
            entries: &[
                storage_ro(0), // self_pairs
                storage_ro(1), // esdf_distances
            ],
        });

        let fk_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("unrust-it-fk-pipeline-layout"),
            bind_group_layouts: &[Some(&group0_layout)],
            immediate_size: 0,
        });

        let collision_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("unrust-it-collision-pipeline-layout"),
            bind_group_layouts: &[Some(&group0_layout), Some(&group1_layout)],
            immediate_size: 0,
        });

        let fk_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("unrust-it-fk-pipeline"),
            layout: Some(&fk_layout),
            module: &shader,
            entry_point: Some("fk_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let collision_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("unrust-it-collision-pipeline"),
            layout: Some(&collision_layout),
            module: &shader,
            entry_point: Some("collision_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            adapter_info,
            group0_layout,
            group1_layout,
            fk_pipeline,
            collision_pipeline,
        })
    }

    /// Returns information about the active `wgpu` adapter (e.g., Metal, Vulkan, DX12, or Noop).
    #[inline]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.adapter_info
    }

    /// Returns `true` if backed by a physical/driver GPU (Metal, Vulkan, DX12, GL) rather than `Backends::NOOP`.
    #[inline]
    pub fn is_hardware_accelerated(&self) -> bool {
        self.adapter_info.backend != wgpu::Backend::Noop
    }

    fn create_storage_buffer_from_bytes(
        &self,
        label: &str,
        bytes: &[u8],
        rw: bool,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;
        let non_empty = if bytes.is_empty() { &[0u8; 64] } else { bytes };
        let mut usage = wgpu::BufferUsages::STORAGE;
        if rw {
            usage |= wgpu::BufferUsages::COPY_SRC;
        }
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: non_empty,
                usage,
            })
    }

    fn read_buffer_sync(&self, src_buffer: &wgpu::Buffer, byte_len: u64, dst_bytes: &mut [u8]) {
        if byte_len == 0 {
            return;
        }
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("unrust-it-staging-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("unrust-it-readback-encoder"),
            });
        encoder.copy_buffer_to_buffer(src_buffer, 0, &staging, 0, byte_len);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .expect("wgpu map_async channel closed")
            .expect("failed to map staging buffer");

        let mapped = slice
            .get_mapped_range()
            .expect("failed to get mapped staging buffer range");
        dst_bytes.copy_from_slice(&mapped[..dst_bytes.len()]);
        drop(mapped);
        staging.unmap();
    }
}

#[cfg(feature = "gpu")]
impl BatchRolloutBackend for WgpuBatchBackend {
    fn forward_kinematics_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        q_batch: &[f32],
        out_world_spheres: &mut [[f32; 4]],
        out_ee_poses: &mut [[f32; 7]],
    ) {
        use wgpu::util::DeviceExt;
        let dof = model.dof.max(1);
        let batch_size = q_batch.len() / dof;
        if batch_size == 0 {
            return;
        }
        if model.num_links > MAX_WGSL_LINKS {
            CpuSimdBatchBackend.forward_kinematics_batch_f32(
                model,
                q_batch,
                out_world_spheres,
                out_ee_poses,
            );
            return;
        }

        let uniforms = RolloutUniformsF32 {
            batch_size: batch_size as u32,
            dof: model.dof as u32,
            num_links: model.num_links as u32,
            num_spheres: model.spheres.len() as u32,
            num_ees: model.end_effectors.len() as u32,
            num_self_pairs: model.active_self_pairs.len() as u32,
            has_esdf: 0,
            activation_distance: 0.1,
            esdf_origin: [0.0; 3],
            esdf_inv_voxel_size: 1.0,
            esdf_dims: [1, 1, 1],
            _pad: 0,
        };

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let joints_buf = self.create_storage_buffer_from_bytes(
            "joints",
            bytemuck::cast_slice(&model.joints),
            false,
        );
        let spheres_buf = self.create_storage_buffer_from_bytes(
            "spheres",
            bytemuck::cast_slice(&model.spheres),
            false,
        );
        let ees_buf = self.create_storage_buffer_from_bytes(
            "ees",
            bytemuck::cast_slice(&model.end_effectors),
            false,
        );
        let q_buf =
            self.create_storage_buffer_from_bytes("q_batch", bytemuck::cast_slice(q_batch), false);

        let spheres_byte_len = std::mem::size_of_val(out_world_spheres) as u64;
        let ees_byte_len = std::mem::size_of_val(out_ee_poses) as u64;

        let out_spheres_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_world_spheres"),
            size: spheres_byte_len.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_ees_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_ee_poses"),
            size: ees_byte_len.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let group0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fk_group0"),
            layout: &self.group0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: joints_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: spheres_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ees_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_spheres_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_ees_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("fk_encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fk_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.fk_pipeline);
            cpass.set_bind_group(0, &group0, &[]);
            let workgroups = (batch_size as u32).div_ceil(64);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        if self.is_hardware_accelerated() {
            self.read_buffer_sync(
                &out_spheres_buf,
                spheres_byte_len,
                bytemuck::cast_slice_mut(out_world_spheres),
            );
            self.read_buffer_sync(
                &out_ees_buf,
                ees_byte_len,
                bytemuck::cast_slice_mut(out_ee_poses),
            );
        } else {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            CpuSimdBatchBackend.forward_kinematics_batch_f32(
                model,
                q_batch,
                out_world_spheres,
                out_ee_poses,
            );
        }
    }

    fn collision_cost_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        q_batch: &[f32],
        activation_distance: f32,
        out_costs: &mut [f32],
    ) {
        use wgpu::util::DeviceExt;
        let dof = model.dof.max(1);
        let batch_size = q_batch.len() / dof;
        if batch_size == 0 {
            return;
        }
        if model.num_links > MAX_WGSL_LINKS {
            CpuSimdBatchBackend.collision_cost_batch_f32(
                model,
                esdf,
                q_batch,
                activation_distance,
                out_costs,
            );
            return;
        }

        let (has_esdf, esdf_origin, esdf_inv, esdf_dims, esdf_slice): (
            u32,
            [f32; 3],
            f32,
            [u32; 3],
            &[f32],
        ) = match esdf {
            Some(g) => (
                1,
                g.origin,
                g.inv_voxel_size,
                [g.dims[0] as u32, g.dims[1] as u32, g.dims[2] as u32],
                &g.distances,
            ),
            None => (0, [0.0; 3], 1.0, [1, 1, 1], &[1.0_f32]),
        };

        let uniforms = RolloutUniformsF32 {
            batch_size: batch_size as u32,
            dof: model.dof as u32,
            num_links: model.num_links as u32,
            num_spheres: model.spheres.len() as u32,
            num_ees: 0,
            num_self_pairs: model.active_self_pairs.len() as u32,
            has_esdf,
            activation_distance,
            esdf_origin,
            esdf_inv_voxel_size: esdf_inv,
            esdf_dims,
            _pad: 0,
        };

        let uniform_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("uniforms"),
                contents: bytemuck::bytes_of(&uniforms),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let joints_buf = self.create_storage_buffer_from_bytes(
            "joints",
            bytemuck::cast_slice(&model.joints),
            false,
        );
        let spheres_buf = self.create_storage_buffer_from_bytes(
            "spheres",
            bytemuck::cast_slice(&model.spheres),
            false,
        );
        let ees_buf = self.create_storage_buffer_from_bytes(
            "ees",
            bytemuck::cast_slice(&model.end_effectors),
            false,
        );
        let q_buf =
            self.create_storage_buffer_from_bytes("q_batch", bytemuck::cast_slice(q_batch), false);

        let spheres_byte_len = (batch_size * model.spheres.len() * 16) as u64;
        let costs_byte_len = std::mem::size_of_val(out_costs) as u64;

        let out_spheres_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_world_spheres"),
            size: spheres_byte_len.max(16),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let out_costs_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_costs"),
            size: costs_byte_len.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let pairs_buf = self.create_storage_buffer_from_bytes(
            "self_pairs",
            bytemuck::cast_slice(&model.active_self_pairs),
            false,
        );
        let esdf_buf = self.create_storage_buffer_from_bytes(
            "esdf_distances",
            bytemuck::cast_slice(esdf_slice),
            false,
        );

        let group0 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rollout_group0"),
            layout: &self.group0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: joints_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: spheres_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: ees_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: q_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: out_spheres_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: out_costs_buf.as_entire_binding(),
                },
            ],
        });

        let group1 = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rollout_group1"),
            layout: &self.group1_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pairs_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: esdf_buf.as_entire_binding(),
                },
            ],
        });

        // Dispatch both fk_main and collision_main back-to-back in a single command submission!
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("collision_rollout_encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("fk_and_collision_pass"),
                timestamp_writes: None,
            });
            let workgroups = (batch_size as u32).div_ceil(64);
            cpass.set_pipeline(&self.fk_pipeline);
            cpass.set_bind_group(0, &group0, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);

            cpass.set_pipeline(&self.collision_pipeline);
            cpass.set_bind_group(0, &group0, &[]);
            cpass.set_bind_group(1, &group1, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        self.queue.submit(Some(encoder.finish()));

        if self.is_hardware_accelerated() {
            self.read_buffer_sync(
                &out_costs_buf,
                costs_byte_len,
                bytemuck::cast_slice_mut(out_costs),
            );
        } else {
            let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
            CpuSimdBatchBackend.collision_cost_batch_f32(
                model,
                esdf,
                q_batch,
                activation_distance,
                out_costs,
            );
        }
    }
}

/// Smooth CuRobo-style piecewise-quadratic collision hinge cost ($C^1$ continuous).
#[inline]
pub fn smooth_hinge_cost(signed_dist: f32, activation_dist: f32, inv_two_act: f32) -> f32 {
    if signed_dist >= activation_dist {
        0.0
    } else if signed_dist >= 0.0 {
        let diff = activation_dist - signed_dist;
        diff * diff * inv_two_act
    } else {
        0.5 * activation_dist - signed_dist
    }
}

trait BatchReal:
    Copy + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self>
{
    const ZERO: Self;
    const ONE: Self;
    fn splat(v: f32) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn normalize_quat_or_identity(qx: Self, qy: Self, qz: Self, qw: Self) -> [Self; 4];
}

impl BatchReal for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        v
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        f32::sin_cos(self)
    }

    #[inline(always)]
    fn normalize_quat_or_identity(qx: Self, qy: Self, qz: Self, qw: Self) -> [Self; 4] {
        let n2 = qx * qx + qy * qy + qz * qz + qw * qw;
        if n2 > 1e-12 {
            let inv_n = n2.sqrt().recip();
            [qx * inv_n, qy * inv_n, qz * inv_n, qw * inv_n]
        } else {
            [0.0, 0.0, 0.0, 1.0]
        }
    }
}

impl BatchReal for f32x8 {
    const ZERO: Self = f32x8::ZERO;
    const ONE: Self = f32x8::ONE;

    #[inline(always)]
    fn splat(v: f32) -> Self {
        f32x8::splat(v)
    }

    #[inline(always)]
    fn sin_cos(self) -> (Self, Self) {
        f32x8::sin_cos(self)
    }

    #[inline(always)]
    fn normalize_quat_or_identity(qx: Self, qy: Self, qz: Self, qw: Self) -> [Self; 4] {
        let eps = f32x8::splat(1e-12);
        let n2 = qx * qx + qy * qy + qz * qz + qw * qw;
        let valid = n2.cmp_gt(eps);
        let inv_n = f32x8::ONE / n2.max(eps).sqrt();
        [
            valid.blend(qx * inv_n, f32x8::ZERO),
            valid.blend(qy * inv_n, f32x8::ZERO),
            valid.blend(qz * inv_n, f32x8::ZERO),
            valid.blend(qw * inv_n, f32x8::ONE),
        ]
    }
}

#[inline(always)]
fn batch_quat_mul<R: BatchReal>(a: &[R; 4], b: &[R; 4]) -> [R; 4] {
    [
        a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
        a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
        a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
        a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
    ]
}

#[inline(always)]
fn batch_transform_point<R: BatchReal>(t: &[R; 3], q: &[R; 4], p: &[R; 3]) -> [R; 3] {
    let two = R::splat(2.0);
    let uv_x = two * (q[1] * p[2] - q[2] * p[1]);
    let uv_y = two * (q[2] * p[0] - q[0] * p[2]);
    let uv_z = two * (q[0] * p[1] - q[1] * p[0]);

    let uuv_x = q[1] * uv_z - q[2] * uv_y;
    let uuv_y = q[2] * uv_x - q[0] * uv_z;
    let uuv_z = q[0] * uv_y - q[1] * uv_x;

    [
        t[0] + p[0] + q[3] * uv_x + uuv_x,
        t[1] + p[1] + q[3] * uv_y + uuv_y,
        t[2] + p[2] + q[3] * uv_z + uuv_z,
    ]
}

#[inline]
fn fk_links_generic<R: BatchReal>(
    model: &FlatRobotModelF32,
    q_vals: &[R],
    link_t: &mut SmallVec<[[R; 3]; 32]>,
    link_q: &mut SmallVec<[[R; 4]; 32]>,
) {
    link_t.clear();
    link_t.resize(model.num_links, [R::ZERO; 3]);
    link_q.clear();
    link_q.resize(model.num_links, [R::ZERO, R::ZERO, R::ZERO, R::ONE]);

    let half_c = R::splat(0.5);
    for joint in &model.joints {
        let (p_t, p_q) = if joint.parent_link == u32::MAX {
            ([R::ZERO; 3], [R::ZERO, R::ZERO, R::ZERO, R::ONE])
        } else {
            let p_idx = joint.parent_link as usize;
            (link_t[p_idx], link_q[p_idx])
        };

        let o_t = [
            R::splat(joint.origin_xyz[0]),
            R::splat(joint.origin_xyz[1]),
            R::splat(joint.origin_xyz[2]),
        ];
        let o_q = [
            R::splat(joint.origin_quat_xyzw[0]),
            R::splat(joint.origin_quat_xyzw[1]),
            R::splat(joint.origin_quat_xyzw[2]),
            R::splat(joint.origin_quat_xyzw[3]),
        ];

        let base_t = batch_transform_point(&p_t, &p_q, &o_t);
        let base_q = batch_quat_mul(&p_q, &o_q);

        let q_val = if joint.q_index == u32::MAX {
            R::ZERO
        } else {
            q_vals[joint.q_index as usize]
        };
        let ax = [
            R::splat(joint.axis_xyz[0]),
            R::splat(joint.axis_xyz[1]),
            R::splat(joint.axis_xyz[2]),
        ];

        let (c_t, c_q) = match joint.kind {
            JOINT_KIND_REVOLUTE => {
                let (s, c) = (q_val * half_c).sin_cos();
                let j_q = [ax[0] * s, ax[1] * s, ax[2] * s, c];
                (base_t, batch_quat_mul(&base_q, &j_q))
            }
            JOINT_KIND_PRISMATIC => {
                let disp = [ax[0] * q_val, ax[1] * q_val, ax[2] * q_val];
                (batch_transform_point(&base_t, &base_q, &disp), base_q)
            }
            JOINT_KIND_PLANAR => {
                let qi = joint.q_index as usize;
                let disp = [q_vals[qi], q_vals[qi + 1], R::ZERO];
                let (s, c) = (q_vals[qi + 2] * half_c).sin_cos();
                let j_q = [R::ZERO, R::ZERO, s, c];
                (
                    batch_transform_point(&base_t, &base_q, &disp),
                    batch_quat_mul(&base_q, &j_q),
                )
            }
            JOINT_KIND_FLOATING => {
                let qi = joint.q_index as usize;
                let disp = [q_vals[qi], q_vals[qi + 1], q_vals[qi + 2]];
                let j_q = R::normalize_quat_or_identity(
                    q_vals[qi + 3],
                    q_vals[qi + 4],
                    q_vals[qi + 5],
                    q_vals[qi + 6],
                );
                (
                    batch_transform_point(&base_t, &base_q, &disp),
                    batch_quat_mul(&base_q, &j_q),
                )
            }
            _ => (base_t, base_q),
        };

        let child_idx = joint.child_link as usize;
        link_t[child_idx] = c_t;
        link_q[child_idx] = c_q;
    }
}

impl From<&Point3<f64>> for EsdfGridF32 {
    fn from(origin: &Point3<f64>) -> Self {
        Self::new(
            [origin.x as f32, origin.y as f32, origin.z as f32],
            0.02,
            [64, 64, 64],
            1.0,
        )
    }
}

/// Converts a slice of `f64` joint values into a `Vec<f32>`.
#[inline]
pub fn config_to_f32(q: &[f64]) -> Vec<f32> {
    q.iter().map(|&v| v as f32).collect()
}

/// Helper to convert a `[tx, ty, tz, qx, qy, qz, qw]` `f32` pose back to `nalgebra::Isometry3<f64>`.
#[inline]
pub fn pose_f32_to_isometry(pose: &[f32; 7]) -> Isometry3<f64> {
    let t = Vector3::new(pose[0] as f64, pose[1] as f64, pose[2] as f64);
    let q = nalgebra::UnitQuaternion::from_quaternion(nalgebra::Quaternion::new(
        pose[6] as f64,
        pose[3] as f64,
        pose[4] as f64,
        pose[5] as f64,
    ));
    Isometry3::from_parts(t.into(), q)
}

/// Persistent GPU-resident buffer context for [`WgpuBatchBackend`].
///
/// Keeps the kinematic tree (`joints`, `spheres`, `end_effectors`, `active_self_pairs`),
/// obstacle ESDF voxel grid (`esdf_distances`), and pre-allocated input/output buffers
/// (`q_batch`, `out_world_spheres`, `out_scalars`, `staging`) resident in GPU memory.
/// Subsequent rollouts up to `max_batch_size` perform zero GPU buffer or bind-group
/// allocations, updating only `uniform_buf` and `q_buf` via `queue.write_buffer`.
#[cfg(feature = "gpu")]
pub struct GpuRobotContext {
    model: FlatRobotModelF32,
    esdf: Option<EsdfGridF32>,
    max_batch_size: usize,
    uniform_buf: wgpu::Buffer,
    #[allow(dead_code)]
    joints_buf: wgpu::Buffer,
    #[allow(dead_code)]
    spheres_buf: wgpu::Buffer,
    #[allow(dead_code)]
    ees_buf: wgpu::Buffer,
    pairs_buf: wgpu::Buffer,
    esdf_buf: wgpu::Buffer,
    q_buf: wgpu::Buffer,
    out_spheres_buf: wgpu::Buffer,
    out_scalars_buf: wgpu::Buffer,
    staging_buf: wgpu::Buffer,
    group0: wgpu::BindGroup,
    group1: wgpu::BindGroup,
}

#[cfg(feature = "gpu")]
impl GpuRobotContext {
    /// Uploads `model` and optional `esdf` to resident GPU buffers sized for up to `max_batch_size` configurations.
    pub fn new(
        backend: &WgpuBatchBackend,
        model: FlatRobotModelF32,
        esdf: Option<EsdfGridF32>,
        max_batch_size: usize,
    ) -> Self {
        use wgpu::util::DeviceExt;
        let max_batch_size = max_batch_size.max(1);
        let dof = model.dof.max(1);
        let num_spheres = model.spheres.len().max(1);
        let num_ees = model.end_effectors.len().max(1);

        let dummy_uniforms = RolloutUniformsF32 {
            batch_size: max_batch_size as u32,
            dof: model.dof as u32,
            num_links: model.num_links as u32,
            num_spheres: model.spheres.len() as u32,
            num_ees: model.end_effectors.len() as u32,
            num_self_pairs: model.active_self_pairs.len() as u32,
            has_esdf: u32::from(esdf.is_some()),
            activation_distance: 0.1,
            esdf_origin: esdf.as_ref().map_or([0.0; 3], |g| g.origin),
            esdf_inv_voxel_size: esdf.as_ref().map_or(1.0, |g| g.inv_voxel_size),
            esdf_dims: esdf.as_ref().map_or([1, 1, 1], |g| {
                [g.dims[0] as u32, g.dims[1] as u32, g.dims[2] as u32]
            }),
            _pad: 0,
        };

        let uniform_buf = backend
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident_uniforms"),
                contents: bytemuck::bytes_of(&dummy_uniforms),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            });

        let joints_buf = backend.create_storage_buffer_from_bytes(
            "resident_joints",
            bytemuck::cast_slice(&model.joints),
            false,
        );
        let spheres_buf = backend.create_storage_buffer_from_bytes(
            "resident_spheres",
            bytemuck::cast_slice(&model.spheres),
            false,
        );
        let ees_buf = backend.create_storage_buffer_from_bytes(
            "resident_ees",
            bytemuck::cast_slice(&model.end_effectors),
            false,
        );
        let pairs_buf = backend.create_storage_buffer_from_bytes(
            "resident_self_pairs",
            bytemuck::cast_slice(&model.active_self_pairs),
            false,
        );

        let esdf_bytes: &[u8] = match &esdf {
            Some(g) => bytemuck::cast_slice(&g.distances),
            None => bytemuck::bytes_of(&1.0_f32),
        };
        let esdf_buf = backend
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("resident_esdf"),
                contents: if esdf_bytes.is_empty() {
                    &[0u8; 64]
                } else {
                    esdf_bytes
                },
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            });

        let q_cap_bytes = (max_batch_size * dof * 4).max(16) as u64;
        let spheres_cap_bytes = (max_batch_size * num_spheres * 16).max(16) as u64;
        let scalars_cap_bytes =
            ((max_batch_size * num_ees * 28).max(max_batch_size * 4)).max(16) as u64;
        let aligned_spheres_cap = (spheres_cap_bytes + 255) & !255;
        let staging_cap_bytes = aligned_spheres_cap + scalars_cap_bytes;

        let q_buf = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_q_batch"),
            size: q_cap_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_spheres_buf = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_out_world_spheres"),
            size: spheres_cap_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_scalars_buf = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_out_scalars"),
            size: scalars_cap_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = backend.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("resident_staging_readback"),
            size: staging_cap_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let group0 = backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident_group0"),
                layout: &backend.group0_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: joints_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: spheres_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: ees_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: q_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: out_spheres_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: out_scalars_buf.as_entire_binding(),
                    },
                ],
            });

        let group1 = backend
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("resident_group1"),
                layout: &backend.group1_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: pairs_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: esdf_buf.as_entire_binding(),
                    },
                ],
            });

        Self {
            model,
            esdf,
            max_batch_size,
            uniform_buf,
            joints_buf,
            spheres_buf,
            ees_buf,
            pairs_buf,
            esdf_buf,
            q_buf,
            out_spheres_buf,
            out_scalars_buf,
            staging_buf,
            group0,
            group1,
        }
    }

    /// Maximum number of configurations (`B * H`) this resident context can evaluate per call.
    #[inline]
    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    /// Reference to the compiled `f32` robot model.
    #[inline]
    pub fn model(&self) -> &FlatRobotModelF32 {
        &self.model
    }

    /// Reference to the resident ESDF obstacle grid, if present.
    #[inline]
    pub fn esdf(&self) -> Option<&EsdfGridF32> {
        self.esdf.as_ref()
    }

    /// Updates the resident ESDF voxel grid on the GPU.
    ///
    /// If the voxel count matches the existing buffer, this performs an in-place `queue.write_buffer`
    /// upload without reallocating buffers or bind groups.
    pub fn update_esdf(&mut self, backend: &WgpuBatchBackend, esdf: EsdfGridF32) {
        use wgpu::util::DeviceExt;
        let new_bytes: &[u8] = bytemuck::cast_slice(&esdf.distances);
        let same_size = self
            .esdf
            .as_ref()
            .is_some_and(|old| old.distances.len() == esdf.distances.len());

        if same_size && !new_bytes.is_empty() {
            backend.queue.write_buffer(&self.esdf_buf, 0, new_bytes);
        } else {
            self.esdf_buf = backend
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("resident_esdf"),
                    contents: if new_bytes.is_empty() {
                        &[0u8; 64]
                    } else {
                        new_bytes
                    },
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                });
            self.group1 = backend
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("resident_group1"),
                    layout: &backend.group1_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.pairs_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.esdf_buf.as_entire_binding(),
                        },
                    ],
                });
        }
        self.esdf = Some(esdf);
    }

    /// Updates the resident ESDF voxel grid from a borrowed [`EsdfGridF32`] in place when dimensions match.
    pub fn update_esdf_from_ref(&mut self, backend: &WgpuBatchBackend, esdf: &EsdfGridF32) {
        let same_size = self
            .esdf
            .as_ref()
            .is_some_and(|old| old.distances.len() == esdf.distances.len());
        if same_size && !esdf.distances.is_empty() {
            backend
                .queue
                .write_buffer(&self.esdf_buf, 0, bytemuck::cast_slice(&esdf.distances));
            if let Some(cur) = self.esdf.as_mut() {
                cur.origin = esdf.origin;
                cur.voxel_size = esdf.voxel_size;
                cur.inv_voxel_size = esdf.inv_voxel_size;
                cur.dims = esdf.dims;
                cur.generation = esdf.generation;
                cur.distances.copy_from_slice(&esdf.distances);
            }
        } else {
            self.update_esdf(backend, esdf.clone());
        }
    }

    fn map_staging_sync(&self, backend: &WgpuBatchBackend, byte_len: u64) {
        let state = std::sync::Arc::new((
            std::sync::atomic::AtomicBool::new(false),
            std::sync::atomic::AtomicBool::new(false),
            std::thread::current(),
        ));
        let cb_state = std::sync::Arc::clone(&state);
        let slice = self.staging_buf.slice(..byte_len);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            cb_state
                .1
                .store(res.is_ok(), std::sync::atomic::Ordering::Release);
            cb_state.0.store(true, std::sync::atomic::Ordering::Release);
            cb_state.2.unpark();
        });
        while !state.0.load(std::sync::atomic::Ordering::Acquire) {
            let _ = backend.device.poll(wgpu::PollType::wait_indefinitely());
        }
        assert!(
            state.1.load(std::sync::atomic::Ordering::Acquire),
            "failed to map resident staging buffer"
        );
    }

    /// Evaluates batched `f32` forward kinematics using resident GPU buffers in a single encoder
    /// submission and single staging map.
    pub fn forward_kinematics_resident(
        &self,
        backend: &WgpuBatchBackend,
        q_batch: &[f32],
        out_world_spheres: &mut [[f32; 4]],
        out_ee_poses: &mut [[f32; 7]],
    ) {
        let dof = self.model.dof.max(1);
        assert_eq!(
            q_batch.len() % dof,
            0,
            "q_batch length ({}) must be a multiple of dof ({dof})",
            q_batch.len()
        );
        let batch_size = q_batch.len() / dof;
        if batch_size == 0 {
            return;
        }
        if self.model.num_links > MAX_WGSL_LINKS {
            CpuSimdBatchBackend.forward_kinematics_batch_f32(
                &self.model,
                q_batch,
                out_world_spheres,
                out_ee_poses,
            );
            return;
        }
        assert!(
            batch_size <= self.max_batch_size,
            "batch_size ({batch_size}) exceeds GpuRobotContext::max_batch_size ({})",
            self.max_batch_size
        );

        let uniforms = RolloutUniformsF32 {
            batch_size: batch_size as u32,
            dof: self.model.dof as u32,
            num_links: self.model.num_links as u32,
            num_spheres: self.model.spheres.len() as u32,
            num_ees: self.model.end_effectors.len() as u32,
            num_self_pairs: self.model.active_self_pairs.len() as u32,
            has_esdf: 0,
            activation_distance: 0.1,
            esdf_origin: [0.0; 3],
            esdf_inv_voxel_size: 1.0,
            esdf_dims: [1, 1, 1],
            _pad: 0,
        };

        backend
            .queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        backend
            .queue
            .write_buffer(&self.q_buf, 0, bytemuck::cast_slice(q_batch));

        let spheres_byte_len = std::mem::size_of_val(out_world_spheres) as u64;
        let ees_byte_len = std::mem::size_of_val(out_ee_poses) as u64;
        let ees_staging_off = (spheres_byte_len + 255) & !255;
        let total_read_bytes = if ees_byte_len > 0 {
            ees_staging_off + ees_byte_len
        } else {
            spheres_byte_len
        };

        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident_fk_encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident_fk_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&backend.fk_pipeline);
            cpass.set_bind_group(0, &self.group0, &[]);
            let workgroups = (batch_size as u32).div_ceil(64);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        if backend.is_hardware_accelerated() {
            if spheres_byte_len > 0 {
                encoder.copy_buffer_to_buffer(
                    &self.out_spheres_buf,
                    0,
                    &self.staging_buf,
                    0,
                    spheres_byte_len,
                );
            }
            if ees_byte_len > 0 {
                encoder.copy_buffer_to_buffer(
                    &self.out_scalars_buf,
                    0,
                    &self.staging_buf,
                    ees_staging_off,
                    ees_byte_len,
                );
            }
        }
        backend.queue.submit(Some(encoder.finish()));

        if backend.is_hardware_accelerated() {
            if total_read_bytes > 0 {
                self.map_staging_sync(backend, total_read_bytes);
                let slice = self.staging_buf.slice(..total_read_bytes);
                let mapped = slice
                    .get_mapped_range()
                    .expect("failed to get mapped resident staging buffer range");
                if spheres_byte_len > 0 {
                    bytemuck::cast_slice_mut::<_, u8>(out_world_spheres)
                        .copy_from_slice(&mapped[..spheres_byte_len as usize]);
                }
                if ees_byte_len > 0 {
                    let off = ees_staging_off as usize;
                    bytemuck::cast_slice_mut::<_, u8>(out_ee_poses)
                        .copy_from_slice(&mapped[off..off + ees_byte_len as usize]);
                }
                drop(mapped);
                self.staging_buf.unmap();
            }
        } else {
            let _ = backend.device.poll(wgpu::PollType::wait_indefinitely());
            CpuSimdBatchBackend.forward_kinematics_batch_f32(
                &self.model,
                q_batch,
                out_world_spheres,
                out_ee_poses,
            );
        }
    }

    /// Evaluates batched `f32` rollout collision costs using resident GPU buffers in a single
    /// encoder submission and single staging map.
    pub fn collision_cost_resident(
        &self,
        backend: &WgpuBatchBackend,
        q_batch: &[f32],
        activation_distance: f32,
        out_costs: &mut [f32],
    ) {
        let dof = self.model.dof.max(1);
        assert_eq!(
            q_batch.len() % dof,
            0,
            "q_batch length ({}) must be a multiple of dof ({dof})",
            q_batch.len()
        );
        let batch_size = q_batch.len() / dof;
        if batch_size == 0 {
            return;
        }
        if self.model.num_links > MAX_WGSL_LINKS {
            CpuSimdBatchBackend.collision_cost_batch_f32(
                &self.model,
                self.esdf.as_ref(),
                q_batch,
                activation_distance,
                out_costs,
            );
            return;
        }
        assert!(
            batch_size <= self.max_batch_size,
            "batch_size ({batch_size}) exceeds GpuRobotContext::max_batch_size ({})",
            self.max_batch_size
        );

        let (has_esdf, esdf_origin, esdf_inv, esdf_dims) = match &self.esdf {
            Some(g) => (
                1,
                g.origin,
                g.inv_voxel_size,
                [g.dims[0] as u32, g.dims[1] as u32, g.dims[2] as u32],
            ),
            None => (0, [0.0; 3], 1.0, [1, 1, 1]),
        };

        let uniforms = RolloutUniformsF32 {
            batch_size: batch_size as u32,
            dof: self.model.dof as u32,
            num_links: self.model.num_links as u32,
            num_spheres: self.model.spheres.len() as u32,
            num_ees: 0,
            num_self_pairs: self.model.active_self_pairs.len() as u32,
            has_esdf,
            activation_distance,
            esdf_origin,
            esdf_inv_voxel_size: esdf_inv,
            esdf_dims,
            _pad: 0,
        };

        backend
            .queue
            .write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        backend
            .queue
            .write_buffer(&self.q_buf, 0, bytemuck::cast_slice(q_batch));

        let costs_byte_len = std::mem::size_of_val(out_costs) as u64;
        let mut encoder = backend
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("resident_collision_encoder"),
            });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("resident_fk_and_collision_pass"),
                timestamp_writes: None,
            });
            let workgroups = (batch_size as u32).div_ceil(64);
            cpass.set_pipeline(&backend.fk_pipeline);
            cpass.set_bind_group(0, &self.group0, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);

            cpass.set_pipeline(&backend.collision_pipeline);
            cpass.set_bind_group(0, &self.group0, &[]);
            cpass.set_bind_group(1, &self.group1, &[]);
            cpass.dispatch_workgroups(workgroups, 1, 1);
        }
        if backend.is_hardware_accelerated() && costs_byte_len > 0 {
            encoder.copy_buffer_to_buffer(
                &self.out_scalars_buf,
                0,
                &self.staging_buf,
                0,
                costs_byte_len,
            );
        }
        backend.queue.submit(Some(encoder.finish()));

        if backend.is_hardware_accelerated() {
            if costs_byte_len > 0 {
                self.map_staging_sync(backend, costs_byte_len);
                let slice = self.staging_buf.slice(..costs_byte_len);
                let mapped = slice
                    .get_mapped_range()
                    .expect("failed to get mapped resident staging buffer range");
                bytemuck::cast_slice_mut::<_, u8>(out_costs).copy_from_slice(&mapped);
                drop(mapped);
                self.staging_buf.unmap();
            }
        } else {
            let _ = backend.device.poll(wgpu::PollType::wait_indefinitely());
            CpuSimdBatchBackend.collision_cost_batch_f32(
                &self.model,
                self.esdf.as_ref(),
                q_batch,
                activation_distance,
                out_costs,
            );
        }
    }
}

/// [`BatchRolloutBackend`] wrapper around a persistent [`GpuRobotContext`] so
/// [`BatchIkSolver`] and [`BatchMppiOptimizer`] reuse GPU storage buffers across all iterations.
///
/// Rollout batches larger than [`GpuRobotContext::max_batch_size`] are automatically chunked.
/// If a rollout is invoked with a differently sized [`FlatRobotModelF32`], evaluation falls back
/// seamlessly to the underlying [`WgpuBatchBackend`].
#[cfg(feature = "gpu")]
pub struct ResidentGpuBatchBackend {
    backend: std::sync::Arc<WgpuBatchBackend>,
    context: std::sync::Mutex<GpuRobotContext>,
}

#[cfg(feature = "gpu")]
impl ResidentGpuBatchBackend {
    /// Allocates resident GPU buffers once for `model` and optional `esdf` up to `max_batch_size`.
    pub fn new(
        backend: std::sync::Arc<WgpuBatchBackend>,
        model: FlatRobotModelF32,
        esdf: Option<EsdfGridF32>,
        max_batch_size: usize,
    ) -> Self {
        let context = GpuRobotContext::new(&backend, model, esdf, max_batch_size);
        Self {
            backend,
            context: std::sync::Mutex::new(context),
        }
    }

    /// Wraps an already-allocated [`GpuRobotContext`] into a reusable [`BatchRolloutBackend`].
    pub fn from_context(
        backend: std::sync::Arc<WgpuBatchBackend>,
        context: GpuRobotContext,
    ) -> Self {
        Self {
            backend,
            context: std::sync::Mutex::new(context),
        }
    }

    /// Replaces the resident ESDF voxel grid without re-uploading robot kinematics or spheres.
    pub fn update_esdf(&self, esdf: EsdfGridF32) {
        let mut ctx = self.context.lock().expect("resident GPU context mutex");
        ctx.update_esdf(&self.backend, esdf);
    }

    /// Returns a reference to the shared [`WgpuBatchBackend`].
    pub fn backend(&self) -> &WgpuBatchBackend {
        &self.backend
    }

    /// Maximum batch size per GPU dispatch configured on the inner [`GpuRobotContext`].
    pub fn max_batch_size(&self) -> usize {
        self.context
            .lock()
            .expect("resident GPU context mutex")
            .max_batch_size()
    }

    fn is_compatible(ctx: &GpuRobotContext, model: &FlatRobotModelF32) -> bool {
        let m = ctx.model();
        m.generation == model.generation && m.dof == model.dof && m.num_links == model.num_links
    }
}

#[cfg(feature = "gpu")]
impl BatchRolloutBackend for ResidentGpuBatchBackend {
    fn forward_kinematics_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        q_batch: &[f32],
        out_world_spheres: &mut [[f32; 4]],
        out_ee_poses: &mut [[f32; 7]],
    ) {
        let ctx = self.context.lock().expect("resident GPU context mutex");
        if !Self::is_compatible(&ctx, model) || model.dof == 0 {
            drop(ctx);
            self.backend.forward_kinematics_batch_f32(
                model,
                q_batch,
                out_world_spheres,
                out_ee_poses,
            );
            return;
        }
        let chunk_b = ctx.max_batch_size().max(1);
        let n_batches = q_batch.len() / model.dof;
        for b_start in (0..n_batches).step_by(chunk_b) {
            let b_end = (b_start + chunk_b).min(n_batches);
            let count = b_end - b_start;
            let q_slice = &q_batch[b_start * model.dof..b_end * model.dof];
            let sph_slice = if model.spheres.is_empty() {
                &mut [][..]
            } else {
                &mut out_world_spheres[b_start * model.spheres.len()
                    ..b_start * model.spheres.len() + count * model.spheres.len()]
            };
            let ee_slice = if model.end_effectors.is_empty() {
                &mut [][..]
            } else {
                &mut out_ee_poses[b_start * model.end_effectors.len()
                    ..b_start * model.end_effectors.len() + count * model.end_effectors.len()]
            };
            ctx.forward_kinematics_resident(&self.backend, q_slice, sph_slice, ee_slice);
        }
    }

    fn collision_cost_batch_f32(
        &self,
        model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        q_batch: &[f32],
        activation_distance: f32,
        out_costs: &mut [f32],
    ) {
        let mut ctx = self.context.lock().expect("resident GPU context mutex");
        if !Self::is_compatible(&ctx, model) || model.dof == 0 {
            drop(ctx);
            self.backend.collision_cost_batch_f32(
                model,
                esdf,
                q_batch,
                activation_distance,
                out_costs,
            );
            return;
        }
        match esdf {
            Some(grid) => {
                let stale = ctx.esdf().is_none_or(|cur| {
                    cur.generation != grid.generation
                        || cur.dims != grid.dims
                        || cur.origin != grid.origin
                        || cur.voxel_size != grid.voxel_size
                });
                if stale {
                    ctx.update_esdf_from_ref(&self.backend, grid);
                }
            }
            None => {
                if ctx.esdf().is_some() {
                    drop(ctx);
                    self.backend.collision_cost_batch_f32(
                        model,
                        None,
                        q_batch,
                        activation_distance,
                        out_costs,
                    );
                    return;
                }
            }
        }
        let chunk_b = ctx.max_batch_size().max(1);
        let n_batches = q_batch.len() / model.dof;
        for b_start in (0..n_batches).step_by(chunk_b) {
            let b_end = (b_start + chunk_b).min(n_batches);
            ctx.collision_cost_resident(
                &self.backend,
                &q_batch[b_start * model.dof..b_end * model.dof],
                activation_distance,
                &mut out_costs[b_start..b_end],
            );
        }
    }
}

/// Multi-seed collision-free inverse kinematics solver.
///
/// Evaluates `num_seeds` initial joint seeds in parallel, scores all converged IK
/// solutions in a single [`BatchRolloutBackend::collision_cost_batch_f32`] pass,
/// and validates exact collision freedom via [`CollisionEnvironment`].
#[derive(Debug, Clone)]
pub struct BatchIkSolver {
    /// Number of parallel initial seeds to evaluate.
    pub num_seeds: usize,
    /// Maximum DLS iterations per seed.
    pub max_iterations: usize,
    /// Task-space convergence tolerance.
    pub tolerance: f64,
    /// Damping factor $\lambda$ for Damped Least Squares.
    pub damping: f64,
    /// Collision activation distance (meters) used to rank converged IK candidates.
    pub activation_distance: f32,
}

impl Default for BatchIkSolver {
    fn default() -> Self {
        Self {
            num_seeds: 32,
            max_iterations: 80,
            tolerance: 1e-3,
            damping: 0.04,
            activation_distance: 0.08,
        }
    }
}

impl BatchIkSolver {
    /// Creates a new [`BatchIkSolver`] with `num_seeds` parallel seeds.
    pub fn new(num_seeds: usize) -> Self {
        Self {
            num_seeds: num_seeds.max(1),
            ..Self::default()
        }
    }

    /// Solves multi-target 6-DOF inverse kinematics across `num_seeds` initial seeds,
    /// returning the lowest-cost collision-free [`crate::robot::Configuration`].
    #[allow(clippy::too_many_arguments)]
    pub fn solve_collision_free<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        env: &CollisionEnvironment,
        esdf: Option<&EsdfGridF32>,
        q_seed: &[f64],
        targets: &[crate::robot::TaskPose],
    ) -> Result<crate::robot::Configuration, crate::kinematics::KinematicsError> {
        self.solve_collision_free_masked(
            backend, model, flat_model, env, esdf, q_seed, None, targets,
        )
    }

    /// Masked subgroup variant of [`Self::solve_collision_free`], keeping inactive DOFs
    /// (`active_dofs == Some(mask)` with `!mask[d]`) pinned to `q_seed[d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_collision_free_masked<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        env: &CollisionEnvironment,
        esdf: Option<&EsdfGridF32>,
        q_seed: &[f64],
        active_dofs: Option<&[bool]>,
        targets: &[crate::robot::TaskPose],
    ) -> Result<crate::robot::Configuration, crate::kinematics::KinematicsError> {
        let dof = model.dof();
        if q_seed.len() != dof {
            return Err(crate::kinematics::KinematicsError::InvalidConfiguration(
                crate::robot::RobotError::WrongDof {
                    expected: dof,
                    actual: q_seed.len(),
                },
            ));
        }
        if let Some(mask) = active_dofs {
            if mask.len() != dof {
                return Err(crate::kinematics::KinematicsError::InvalidConfiguration(
                    crate::robot::RobotError::WrongDof {
                        expected: dof,
                        actual: mask.len(),
                    },
                ));
            }
        }
        let is_active = |d: usize| active_dofs.is_none_or(|m| m[d]);

        let limits = model.dof_limits();
        let num_seeds = self.num_seeds.max(1);

        // Generate deterministic quasi-random seeds (seed 0 = q_seed).
        let seeds: Vec<Vec<f64>> = (0..num_seeds)
            .map(|s| {
                if s == 0 {
                    q_seed.to_vec()
                } else {
                    let mut q = q_seed.to_vec();
                    for d in 0..dof {
                        if !is_active(d) {
                            continue;
                        }
                        // Golden-ratio Kronecker sequence for low-discrepancy coverage
                        let golden = 0.5 * (1.0 + 5.0_f64.sqrt());
                        let phi = golden * ((d + 1) as f64 * 0.754_877_666_246_692_7);
                        let u = ((s as f64) * phi).fract();
                        let joint = model.joint(model.actuated_joint(d));
                        let off = model.q_local_offset(d);
                        let min_l = limits[d].position.min;
                        let max_l = limits[d].position.max;
                        let (lo, hi) = if matches!(joint.joint_type, JointType::Floating)
                            && off >= 3
                        {
                            (-1.0, 1.0)
                        } else if matches!(joint.joint_type, JointType::Continuous { .. })
                            || (matches!(joint.joint_type, JointType::Planar { .. }) && off == 2)
                        {
                            if min_l.is_finite() && max_l.is_finite() && min_l <= max_l {
                                if min_l <= std::f64::consts::PI && max_l >= -std::f64::consts::PI {
                                    (
                                        min_l.max(-std::f64::consts::PI),
                                        max_l.min(std::f64::consts::PI),
                                    )
                                } else {
                                    (min_l, max_l)
                                }
                            } else {
                                (-std::f64::consts::PI, std::f64::consts::PI)
                            }
                        } else if min_l.is_finite() && max_l.is_finite() && min_l <= max_l {
                            (min_l, max_l)
                        } else {
                            (-std::f64::consts::PI, std::f64::consts::PI)
                        };
                        let sample = lo + u * (hi - lo);
                        let alpha = ((s as f64) / (num_seeds as f64)).clamp(0.25, 1.0);
                        q[d] = ((1.0 - alpha) * q_seed[d] + alpha * sample).clamp(lo, hi);
                    }
                    for joint in model.joints() {
                        if matches!(joint.joint_type, JointType::Floating) {
                            if let Some(q0) = joint.q_index {
                                let n2 = q[q0 + 3] * q[q0 + 3]
                                    + q[q0 + 4] * q[q0 + 4]
                                    + q[q0 + 5] * q[q0 + 5]
                                    + q[q0 + 6] * q[q0 + 6];
                                if n2 > 1e-12 && n2.is_finite() {
                                    let inv = 1.0 / n2.sqrt();
                                    q[q0 + 3] *= inv;
                                    q[q0 + 4] *= inv;
                                    q[q0 + 5] *= inv;
                                    q[q0 + 6] *= inv;
                                } else {
                                    q[q0 + 3] = 0.0;
                                    q[q0 + 4] = 0.0;
                                    q[q0 + 5] = 0.0;
                                    q[q0 + 6] = 1.0;
                                }
                            }
                        }
                    }
                    q
                }
            })
            .collect();

        // Solve DLS IK in parallel across all seeds
        let converged: Vec<Vec<f64>> = seeds
            .into_par_iter()
            .filter_map(|seed| {
                let mut buf = model.create_transform_buffer();
                model
                    .solve_ik_dls_masked(
                        targets,
                        &seed,
                        active_dofs,
                        self.max_iterations,
                        self.tolerance,
                        self.damping,
                        &mut buf,
                    )
                    .ok()
                    .map(|cfg| cfg.0)
            })
            .collect();

        if converged.is_empty() {
            return Err(crate::kinematics::KinematicsError::TargetUnreachable);
        }

        // Batch-score all converged candidates using the f32 rollout backend
        let num_conv = converged.len();
        let mut q_batch_f32 = Vec::with_capacity(num_conv * dof);
        for q in &converged {
            for &v in q {
                q_batch_f32.push(v as f32);
            }
        }
        let mut costs = vec![0.0_f32; num_conv];
        backend.collision_cost_batch_f32(
            flat_model,
            esdf,
            &q_batch_f32,
            self.activation_distance,
            &mut costs,
        );

        let mut indices: Vec<usize> = (0..num_conv).collect();
        indices.sort_by(|&a, &b| {
            let cost_cmp = costs[a].total_cmp(&costs[b]);
            if cost_cmp != std::cmp::Ordering::Equal {
                return cost_cmp;
            }
            let dist_a: f64 = converged[a]
                .iter()
                .zip(q_seed.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum();
            let dist_b: f64 = converged[b]
                .iter()
                .zip(q_seed.iter())
                .map(|(x, y)| (x - y).powi(2))
                .sum();
            dist_a.total_cmp(&dist_b)
        });

        let mut workspace = env.create_workspace(model);
        for idx in indices {
            let candidate = &converged[idx];
            if env
                .is_state_collision_free(
                    model,
                    candidate,
                    crate::collision::GeometryTier::Convex,
                    &mut workspace,
                )
                .unwrap_or(false)
            {
                return Ok(crate::robot::Configuration::new(candidate.clone()));
            }
        }

        Err(crate::kinematics::KinematicsError::TargetUnreachable)
    }
}

/// Hyperparameters for [`BatchMppiOptimizer`].
#[derive(Debug, Clone)]
pub struct MppiConfig {
    /// Number of noisy trajectory rollouts $B$ evaluated per iteration.
    pub num_rollouts: usize,
    /// Number of discrete waypoints $H$ along the trajectory horizon (including start and goal).
    pub horizon: usize,
    /// Number of MPPI optimization iterations.
    pub num_iterations: usize,
    /// Standard deviation of joint-space exploration noise (radians / meters).
    pub noise_std: f64,
    /// Softmax temperature $\lambda$ controlling elite weighting selectivity.
    pub temperature: f64,
    /// Step size $\alpha \in (0, 1]$ for blending the weighted rollout update.
    pub step_size: f64,
    /// Collision activation distance (meters) for the hinge barrier cost.
    pub activation_distance: f32,
    /// Weight applied to batched collision + ESDF barrier cost.
    pub collision_weight: f64,
    /// Weight applied to first-order velocity smoothness ($\|\mathbf{q}_{t+1} - \mathbf{q}_t\|^2$).
    pub velocity_weight: f64,
    /// Weight applied to second-order acceleration smoothness ($\|\mathbf{q}_{t+1} - 2\mathbf{q}_t + \mathbf{q}_{t-1}\|^2$).
    pub acceleration_weight: f64,
}

impl Default for MppiConfig {
    fn default() -> Self {
        Self {
            num_rollouts: 64,
            horizon: 20,
            num_iterations: 25,
            noise_std: 0.25,
            temperature: 0.15,
            step_size: 0.75,
            activation_distance: 0.12,
            collision_weight: 120.0,
            velocity_weight: 2.5,
            acceleration_weight: 6.0,
        }
    }
}

/// Full trace returned by [`BatchMppiOptimizer::optimize_with_trace`].
#[derive(Debug, Clone)]
pub struct MppiOptimizationTrace {
    /// Optimized nominal trajectory waypoints (`len == horizon`).
    pub nominal: Vec<crate::robot::Configuration>,
    /// Candidate rollout trajectories from the final iteration (`len == num_rollouts`, each of length `horizon`).
    pub final_rollouts: Vec<Vec<crate::robot::Configuration>>,
    /// Total cost of each final-iteration rollout (`len == num_rollouts`).
    pub rollout_costs: Vec<f64>,
    /// Softmax importance weights of each final-iteration rollout (`len == num_rollouts`).
    pub rollout_weights: Vec<f64>,
    /// Minimum rollout cost recorded at each MPPI iteration (`len == num_iterations`).
    pub iteration_min_costs: Vec<f64>,
}

/// Batched Model Predictive Path Integral (MPPI) trajectory optimizer.
///
/// Evaluates $B \times H$ states per iteration in a single [`BatchRolloutBackend::collision_cost_batch_f32`]
/// call to bend a joint-space trajectory smoothly around 3D ESDF and self-collision obstacles.
#[derive(Debug, Clone)]
pub struct BatchMppiOptimizer {
    pub config: MppiConfig,
}

impl BatchMppiOptimizer {
    /// Creates a new [`BatchMppiOptimizer`] with the given configuration.
    pub fn new(config: MppiConfig) -> Self {
        Self { config }
    }

    /// Optimizes a collision-avoiding trajectory of length `config.horizon` between `start` and `goal`.
    pub fn optimize<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        start: &[f64],
        goal: &[f64],
    ) -> Vec<crate::robot::Configuration> {
        self.optimize_with_trace_masked(backend, model, flat_model, esdf, start, goal, None)
            .nominal
    }

    /// Masked subgroup variant of [`Self::optimize`], keeping inactive DOFs (`!mask[d]`) pinned to `start[d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn optimize_masked<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        start: &[f64],
        goal: &[f64],
        active_dofs: Option<&[bool]>,
    ) -> Vec<crate::robot::Configuration> {
        self.optimize_internal(
            backend,
            model,
            flat_model,
            esdf,
            start,
            goal,
            active_dofs,
            false,
        )
        .nominal
    }

    /// Optimizes a collision-avoiding trajectory and returns final candidate rollouts, costs,
    /// importance weights, and per-iteration minimum costs for visualization and diagnostics.
    pub fn optimize_with_trace<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        start: &[f64],
        goal: &[f64],
    ) -> MppiOptimizationTrace {
        self.optimize_with_trace_masked(backend, model, flat_model, esdf, start, goal, None)
    }

    /// Masked subgroup variant of [`Self::optimize_with_trace`], holding `!mask[d]` fixed at `start[d]`.
    #[allow(clippy::too_many_arguments)]
    pub fn optimize_with_trace_masked<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        start: &[f64],
        goal: &[f64],
        active_dofs: Option<&[bool]>,
    ) -> MppiOptimizationTrace {
        self.optimize_internal(
            backend,
            model,
            flat_model,
            esdf,
            start,
            goal,
            active_dofs,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn optimize_internal<B: BatchRolloutBackend>(
        &self,
        backend: &B,
        model: &MultiRobotModel,
        flat_model: &FlatRobotModelF32,
        esdf: Option<&EsdfGridF32>,
        start: &[f64],
        goal: &[f64],
        active_dofs: Option<&[bool]>,
        capture_trace: bool,
    ) -> MppiOptimizationTrace {
        let dof = model.dof();
        assert_eq!(start.len(), dof, "start configuration must match model DOF");
        assert_eq!(goal.len(), dof, "goal configuration must match model DOF");
        if let Some(mask) = active_dofs {
            assert_eq!(mask.len(), dof, "active_dofs mask must match model DOF");
        }
        let is_active = |d: usize| active_dofs.is_none_or(|m| m[d]);

        let h = self.config.horizon.max(3);
        let b_count = self.config.num_rollouts.max(2);
        let limits = model.dof_limits();

        // Initialize nominal trajectory via geodesic interpolation in C-space
        let mut nominal = vec![0.0_f64; h * dof];
        for t in 0..h {
            let alpha = (t as f64) / ((h - 1) as f64);
            let row = t * dof;
            model.interpolate(start, goal, alpha, &mut nominal[row..row + dof]);
            for d in 0..dof {
                if !is_active(d) {
                    nominal[row + d] = start[d];
                }
            }
        }

        let total_states = b_count * h;
        let mut rollout_q = vec![0.0_f64; total_states * dof];
        let mut rollout_q_f32 = vec![0.0_f32; total_states * dof];
        let mut state_costs = vec![0.0_f32; total_states];
        let mut rollout_costs = vec![0.0_f64; b_count];
        let mut weights = vec![0.0_f64; b_count];
        let mut iteration_min_costs = Vec::with_capacity(self.config.num_iterations);

        let mut rng_state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next_gaussian = || -> f64 {
            // Marsaglia / Box-Muller using SplitMix64
            let mut next_u = || -> f64 {
                rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng_state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
            };
            let u1 = next_u().max(1e-12);
            let u2 = next_u();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        };

        for iter in 0..self.config.num_iterations {
            // Anneal exploration noise slightly over iterations
            let decay = 1.0 - 0.5 * ((iter as f64) / (self.config.num_iterations.max(1) as f64));
            let sigma = self.config.noise_std * decay;

            // Rollout 0 is the current nominal trajectory
            rollout_q[0..h * dof].copy_from_slice(&nominal);

            // Rollouts 1..B use smooth half-sine basis perturbations pinned to 0 at t=0 and t=H-1
            for b in 1..b_count {
                let base_idx = b * h * dof;
                // Sample 3 smooth Fourier modes per joint so perturbations are naturally C^2 smooth
                for d in 0..dof {
                    if !is_active(d) {
                        for t in 0..h {
                            rollout_q[base_idx + t * dof + d] = start[d];
                        }
                        continue;
                    }
                    let c1 = next_gaussian() * sigma;
                    let c2 = next_gaussian() * (0.5 * sigma);
                    let c3 = next_gaussian() * (0.25 * sigma);
                    let lo = limits[d].position.min;
                    let hi = limits[d].position.max;

                    rollout_q[base_idx + d] = start[d];
                    rollout_q[base_idx + (h - 1) * dof + d] = goal[d];

                    for t in 1..(h - 1) {
                        let s = (t as f64) / ((h - 1) as f64);
                        let delta = c1 * (std::f64::consts::PI * s).sin()
                            + c2 * (2.0 * std::f64::consts::PI * s).sin()
                            + c3 * (3.0 * std::f64::consts::PI * s).sin();
                        rollout_q[base_idx + t * dof + d] =
                            (nominal[t * dof + d] + delta).clamp(lo, hi);
                    }
                }
                for t in 1..(h - 1) {
                    let row = base_idx + t * dof;
                    model.normalize_configuration(&mut rollout_q[row..row + dof]);
                }
            }

            for (dst, &src) in rollout_q_f32.iter_mut().zip(rollout_q.iter()) {
                *dst = src as f32;
            }

            // Evaluate all B * H states in one batched f32 rollout call
            backend.collision_cost_batch_f32(
                flat_model,
                esdf,
                &rollout_q_f32,
                self.config.activation_distance,
                &mut state_costs,
            );

            // Aggregate per-rollout cost (collision + velocity smoothness + acceleration smoothness)
            let mut min_cost = f64::INFINITY;
            for (b, cost_slot) in rollout_costs.iter_mut().enumerate() {
                let state_offset = b * h;
                let q_offset = state_offset * dof;

                let mut coll_sum = 0.0_f64;
                for t in 0..h {
                    coll_sum += state_costs[state_offset + t] as f64;
                }

                let mut vel_sum = 0.0_f64;
                for t in 0..(h - 1) {
                    let row_t = q_offset + t * dof;
                    let row_next = row_t + dof;
                    for d in 0..dof {
                        let dq =
                            model.dof_signed_diff(d, rollout_q[row_t + d], rollout_q[row_next + d]);
                        vel_sum += dq * dq;
                    }
                }

                let mut acc_sum = 0.0_f64;
                for t in 1..(h - 1) {
                    let row_prev = q_offset + (t - 1) * dof;
                    let row_t = q_offset + t * dof;
                    let row_next = q_offset + (t + 1) * dof;
                    for d in 0..dof {
                        let d_next =
                            model.dof_signed_diff(d, rollout_q[row_t + d], rollout_q[row_next + d]);
                        let d_prev =
                            model.dof_signed_diff(d, rollout_q[row_prev + d], rollout_q[row_t + d]);
                        let ddq = d_next - d_prev;
                        acc_sum += ddq * ddq;
                    }
                }

                let total = self.config.collision_weight * coll_sum
                    + self.config.velocity_weight * vel_sum
                    + self.config.acceleration_weight * acc_sum;
                *cost_slot = total;
                if total < min_cost {
                    min_cost = total;
                }
            }
            iteration_min_costs.push(min_cost);

            // Softmax importance weights
            let temp = self.config.temperature.max(1e-6);
            let mut weight_sum = 0.0_f64;
            for b in 0..b_count {
                let w = (-(rollout_costs[b] - min_cost) / temp).exp();
                weights[b] = w;
                weight_sum += w;
            }
            if weight_sum > 0.0 {
                for w in &mut weights {
                    *w /= weight_sum;
                }
            }

            // Update nominal interior waypoints using geodesic increments (keeping inactive DOFs exact `start[d]`)
            let step = self.config.step_size.clamp(0.05, 1.0);
            for t in 1..(h - 1) {
                for d in 0..dof {
                    if !is_active(d) {
                        nominal[t * dof + d] = start[d];
                        continue;
                    }
                    let nom_d = nominal[t * dof + d];
                    let mut weighted_delta = 0.0_f64;
                    for (b, &w) in weights.iter().enumerate() {
                        weighted_delta +=
                            w * model.dof_signed_diff(d, nom_d, rollout_q[(b * h + t) * dof + d]);
                    }
                    let lo = limits[d].position.min;
                    let hi = limits[d].position.max;
                    nominal[t * dof + d] = (nom_d + step * weighted_delta).clamp(lo, hi);
                }
                let row = t * dof;
                model.normalize_configuration(&mut nominal[row..row + dof]);
            }
        }

        let nominal_configs = (0..h)
            .map(|t| crate::robot::Configuration::from_slice(&nominal[t * dof..(t + 1) * dof]))
            .collect();
        let final_rollouts = if capture_trace {
            (0..b_count)
                .map(|b| {
                    let q_offset = b * h * dof;
                    (0..h)
                        .map(|t| {
                            crate::robot::Configuration::from_slice(
                                &rollout_q[q_offset + t * dof..q_offset + (t + 1) * dof],
                            )
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };

        MppiOptimizationTrace {
            nominal: nominal_configs,
            final_rollouts,
            rollout_costs,
            rollout_weights: weights,
            iteration_min_costs,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::{AllowedCollisionMatrix, LinkGeometry};
    use crate::robot::{JointLimit, KinodynamicLimits, RobotId, TaskPose};

    #[test]
    fn batch_ik_solver_handles_prismatic_limits_beyond_pi() {
        let mut model = MultiRobotModel::new();
        let lim = KinodynamicLimits::from_position(JointLimit::new(4.0, 6.0));
        let (_lid, _jid, ee) = model
            .add_link_and_joint(
                RobotId(0),
                "gantry_carriage",
                "j_prism",
                None,
                Isometry3::identity(),
                JointType::Prismatic {
                    axis: nalgebra::UnitVector3::new_normalize(Vector3::x()),
                },
                Some(lim),
                0.05,
            )
            .unwrap();
        let mut env = CollisionEnvironment::new();
        env.set_acm(AllowedCollisionMatrix::from_model(&model));
        let flat = FlatRobotModelF32::compile(&model, &env);

        let solver = BatchIkSolver {
            num_seeds: 8,
            ..Default::default()
        };
        let sol = solver
            .solve_collision_free(
                &CpuSimdBatchBackend,
                &model,
                &flat,
                &env,
                None,
                &[4.5],
                &[TaskPose::new(ee, Isometry3::translation(5.25, 0.0, 0.0))],
            )
            .expect("BatchIkSolver must not panic when prismatic limits > PI");
        assert!((sol.as_slice()[0] - 5.25).abs() < 1e-3);
    }

    #[test]
    fn flat_model_and_esdf_generations_advance_on_updates() {
        let mut model = MultiRobotModel::new();
        let lim = KinodynamicLimits::from_position(JointLimit::new(-1.0, 1.0));
        let (lid, _, _) = model
            .add_link_and_joint(
                RobotId(0),
                "link0",
                "j0",
                None,
                Isometry3::identity(),
                JointType::Prismatic {
                    axis: nalgebra::UnitVector3::new_normalize(Vector3::x()),
                },
                Some(lim),
                0.05,
            )
            .unwrap();
        let mut env = CollisionEnvironment::new();
        env.set_acm(AllowedCollisionMatrix::from_model(&model));
        env.set_link_geometry(
            lid,
            LinkGeometry::from_shape(Isometry3::identity(), SharedShape::ball(0.05)),
        );
        let f1 = FlatRobotModelF32::compile(&model, &env);
        env.set_link_geometry(
            lid,
            LinkGeometry::from_shape(Isometry3::identity(), SharedShape::ball(0.12)),
        );
        let f2 = FlatRobotModelF32::compile(&model, &env);
        assert_ne!(f1.generation, f2.generation);

        let mut esdf = EsdfGridF32::new([-0.5, -0.5, -0.5], 0.1, [10, 10, 10], 1.0);
        let g0 = esdf.generation;
        esdf.add_sphere_obstacle([0.0, 0.0, 0.0], 0.2);
        let g1 = esdf.generation;
        esdf.clear(1.0);
        let g2 = esdf.generation;
        assert!(g1 > g0 && g2 > g1);
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn resident_gpu_backend_refreshes_stale_esdf_and_falls_back_on_modified_model() {
        let Ok(backend) = WgpuBatchBackend::new() else {
            return;
        };
        let mut model = MultiRobotModel::new();
        let lim = KinodynamicLimits::from_position(JointLimit::new(-1.0, 1.0));
        let (lid, _, _) = model
            .add_link_and_joint(
                RobotId(0),
                "slider",
                "j_slide",
                None,
                Isometry3::identity(),
                JointType::Prismatic {
                    axis: nalgebra::UnitVector3::new_normalize(Vector3::z()),
                },
                Some(lim),
                0.05,
            )
            .unwrap();
        let mut env = CollisionEnvironment::new();
        env.set_acm(AllowedCollisionMatrix::from_model(&model));
        env.set_link_geometry(
            lid,
            LinkGeometry::from_shape(Isometry3::identity(), SharedShape::ball(0.05)),
        );

        let flat_orig = FlatRobotModelF32::compile(&model, &env);
        let mut esdf = EsdfGridF32::new([-0.5, -0.5, -0.5], 0.05, [20, 20, 20], 1.0);
        let resident = ResidentGpuBatchBackend::new(
            std::sync::Arc::new(backend),
            flat_orig.clone(),
            Some(esdf.clone()),
            32,
        );

        let q = [0.0_f32];
        let mut cost_clear = [0.0_f32];
        resident.collision_cost_batch_f32(&flat_orig, Some(&esdf), &q, 0.15, &mut cost_clear);
        assert_eq!(cost_clear[0], 0.0);

        // Mutate ESDF without calling resident.update_esdf manually — must auto-refresh!
        esdf.add_sphere_obstacle([0.0, 0.0, 0.0], 0.12);
        let mut cost_hit = [0.0_f32];
        resident.collision_cost_batch_f32(&flat_orig, Some(&esdf), &q, 0.15, &mut cost_hit);
        assert!(
            cost_hit[0] > 0.0,
            "ResidentGpuBatchBackend must detect updated ESDF generation, got {}",
            cost_hit[0]
        );

        // Mutate sphere radius with identical lengths — generation mismatch must avoid stale model cache
        env.set_link_geometry(
            lid,
            LinkGeometry::from_shape(Isometry3::identity(), SharedShape::ball(0.30)),
        );
        let flat_bigger = FlatRobotModelF32::compile(&model, &env);
        assert_eq!(flat_bigger.spheres.len(), flat_orig.spheres.len());
        let mut cost_bigger = [0.0_f32];
        resident.collision_cost_batch_f32(&flat_bigger, Some(&esdf), &q, 0.15, &mut cost_bigger);
        assert!(cost_bigger[0] > cost_hit[0]);
    }
}
