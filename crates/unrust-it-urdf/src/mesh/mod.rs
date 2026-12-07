//! CAD mesh ingestion (STL, OBJ, GLTF 2.0 / GLB) and automatic convex hull / VHACD
//! decomposition into Tier-1 bounding spheres and Tier-2 `parry3d::ConvexPolyhedron` shapes.

use glamx::DVec3 as ParryVector;
use nalgebra::{Isometry3, Point3, Vector3};
use parry3d::shape::{ConvexPolyhedron, SharedShape};
use parry3d::transformation::vhacd::{VHACDParameters, VHACD};
use std::path::Path;
use thiserror::Error;

#[cfg(feature = "gltf")]
mod gltf;
#[cfg(feature = "gltf")]
pub use gltf::load_gltf_bytes;
use unrust_it::{BoundingSphere, LinkCapsule, LinkGeometry};

/// Errors raised while loading or decomposing a CAD mesh.
#[derive(Debug, Error)]
pub enum MeshError {
    /// Failed to read a mesh or external buffer file from disk.
    #[error("mesh I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Unsupported file extension.
    #[error("unsupported mesh file format: {0}")]
    UnsupportedFormat(String),
    /// Malformed STL, OBJ, or GLTF/GLB data.
    #[error("invalid mesh data: {0}")]
    InvalidFormat(String),
    /// Mesh contained no usable triangles or degenerate geometry.
    #[error("mesh contains no valid geometry")]
    EmptyMesh,
    /// Convex hull or VHACD decomposition produced no valid convex polyhedra.
    #[error("convex decomposition failed to produce any valid hulls")]
    DecompositionFailed,
}

/// Raw indexed 3D triangle mesh in `f64` meters.
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMesh {
    /// Vertex positions `[x, y, z]`.
    pub vertices: Vec<[f64; 3]>,
    /// Counter-clockwise triangle vertex indices `[i0, i1, i2]`.
    pub indices: Vec<[u32; 3]>,
}

impl TriangleMesh {
    /// Scales every vertex in-place by `[sx, sy, sz]`.
    pub fn scale(&mut self, scale: [f64; 3]) {
        for v in &mut self.vertices {
            v[0] *= scale[0];
            v[1] *= scale[1];
            v[2] *= scale[2];
        }
    }

    /// Computes the axis-aligned bounding box `(min, max)` of all vertices.
    pub fn aabb(&self) -> Option<([f64; 3], [f64; 3])> {
        let first = *self.vertices.first()?;
        let mut lo = first;
        let mut hi = first;
        for &v in &self.vertices[1..] {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        Some((lo, hi))
    }
}

/// Strategy used to decompose a [`TriangleMesh`] into convex Tier-2 shapes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecompositionMode {
    /// Single tight convex hull (`parry3d::ConvexPolyhedron::from_convex_hull`).
    ConvexHull,
    /// Approximate convex decomposition using `parry3d`'s built-in VHACD algorithm.
    Vhacd {
        /// Voxelization resolution along the longest axis (e.g. `16`–`64`).
        resolution: u32,
        /// Maximum allowed concavity before splitting (`0.01`–`0.1`).
        concavity: f64,
        /// Maximum number of output convex hulls.
        max_convex_hulls: u32,
    },
}

impl Default for DecompositionMode {
    fn default() -> Self {
        Self::Vhacd {
            resolution: 24,
            concavity: 0.02,
            max_convex_hulls: 16,
        }
    }
}

/// Configuration for CAD mesh convex & sphere decomposition.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshDecompositionConfig {
    /// Convex decomposition mode (`ConvexHull` or `Vhacd`).
    pub mode: DecompositionMode,
    /// Maximum number of Tier-1 bounding spheres generated per convex hull.
    pub max_spheres_per_hull: usize,
    /// Optional non-uniform scale `[sx, sy, sz]` applied before decomposition.
    pub scale: [f64; 3],
}

impl Default for MeshDecompositionConfig {
    fn default() -> Self {
        Self {
            mode: DecompositionMode::default(),
            max_spheres_per_hull: 4,
            scale: [1.0, 1.0, 1.0],
        }
    }
}

/// Result of decomposing a CAD [`TriangleMesh`] into multi-tier collision geometry.
#[derive(Debug, Clone)]
pub struct DecomposedMesh {
    /// Tier-2 exact convex hulls (`parry3d::shape::ConvexPolyhedron` wrapped in `SharedShape`).
    pub convex_hulls: Vec<SharedShape>,
    /// Tier-1 bounding spheres enclosing the convex hulls for SIMD/WGSL batch rollouts.
    pub spheres: Vec<BoundingSphere>,
    /// Tight enclosing Tier-1 capsule for broad-phase / SSV checks.
    pub bounding_capsule: LinkCapsule,
}

impl DecomposedMesh {
    /// Combines all decomposed convex hulls into a single `SharedShape`
    /// (`ConvexPolyhedron` if 1 hull, or `SharedShape::compound` if multiple hulls),
    /// ready for use as an obstacle or workpiece in `CollisionEnvironment` / `WorldScene`.
    pub fn to_shared_shape(&self) -> SharedShape {
        if self.convex_hulls.len() == 1 {
            self.convex_hulls[0].clone()
        } else {
            let parts: Vec<(parry3d::math::Pose, SharedShape)> = self
                .convex_hulls
                .iter()
                .map(|h| (parry3d::math::Pose::IDENTITY, h.clone()))
                .collect();
            SharedShape::compound(parts)
        }
    }

    /// Converts this decomposed mesh into a multi-tier [`LinkGeometry`] placed at `local_pose`.
    pub fn to_link_geometry(&self, local_pose: Isometry3<f64>) -> LinkGeometry {
        let shapes: Vec<(Isometry3<f64>, SharedShape)> = self
            .convex_hulls
            .iter()
            .map(|h| (local_pose, h.clone()))
            .collect();
        let spheres: Vec<BoundingSphere> = self
            .spheres
            .iter()
            .map(|s| BoundingSphere::new(local_pose.transform_point(&s.center), s.radius))
            .collect();
        LinkGeometry::from_compound(shapes, spheres)
    }
}

/// Loads a CAD mesh from disk, dispatching on file extension (`.stl`, `.obj`, `.gltf`, `.glb`).
pub fn load_mesh_file(path: impl AsRef<Path>) -> Result<TriangleMesh, MeshError> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let bytes = std::fs::read(path)?;
    match ext.as_str() {
        "stl" => load_stl_bytes(&bytes),
        "obj" => load_obj_bytes(&bytes),
        #[cfg(feature = "gltf")]
        "gltf" | "glb" => load_gltf_bytes(&bytes, path.parent()),
        other => Err(MeshError::UnsupportedFormat(other.to_string())),
    }
}

/// Parses a binary or ASCII STL buffer into a [`TriangleMesh`].
pub fn load_stl_bytes(bytes: &[u8]) -> Result<TriangleMesh, MeshError> {
    if bytes.len() >= 84 {
        let tri_count = u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
        let expected_len = 84usize.saturating_add(tri_count.saturating_mul(50));
        if expected_len == bytes.len() && tri_count > 0 {
            return parse_binary_stl(bytes, tri_count);
        }
    }
    parse_ascii_stl(bytes)
}

fn parse_binary_stl(bytes: &[u8], tri_count: usize) -> Result<TriangleMesh, MeshError> {
    let mut vertices = Vec::with_capacity(tri_count * 3);
    let mut indices = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let off = 84 + t * 50;
        // Skip 12-byte facet normal; read 3 vertices (36 bytes)
        let base_idx = vertices.len() as u32;
        for v in 0..3 {
            let vo = off + 12 + v * 12;
            let x =
                f32::from_le_bytes([bytes[vo], bytes[vo + 1], bytes[vo + 2], bytes[vo + 3]]) as f64;
            let y = f32::from_le_bytes([bytes[vo + 4], bytes[vo + 5], bytes[vo + 6], bytes[vo + 7]])
                as f64;
            let z =
                f32::from_le_bytes([bytes[vo + 8], bytes[vo + 9], bytes[vo + 10], bytes[vo + 11]])
                    as f64;
            vertices.push([x, y, z]);
        }
        indices.push([base_idx, base_idx + 1, base_idx + 2]);
    }
    if indices.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriangleMesh { vertices, indices })
}

fn parse_ascii_stl(bytes: &[u8]) -> Result<TriangleMesh, MeshError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| MeshError::InvalidFormat("ASCII STL is not valid UTF-8".into()))?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut tri_verts = 0usize;

    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("vertex") {
            let mut parts = rest.split_whitespace();
            let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next()) else {
                return Err(MeshError::InvalidFormat(format!(
                    "malformed STL vertex line: {trimmed}"
                )));
            };
            let x: f64 = xs
                .parse()
                .map_err(|_| MeshError::InvalidFormat(format!("invalid float '{xs}'")))?;
            let y: f64 = ys
                .parse()
                .map_err(|_| MeshError::InvalidFormat(format!("invalid float '{ys}'")))?;
            let z: f64 = zs
                .parse()
                .map_err(|_| MeshError::InvalidFormat(format!("invalid float '{zs}'")))?;
            vertices.push([x, y, z]);
            tri_verts += 1;
            if tri_verts == 3 {
                let n = vertices.len() as u32;
                indices.push([n - 3, n - 2, n - 1]);
                tri_verts = 0;
            }
        }
    }
    if indices.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriangleMesh { vertices, indices })
}

/// Parses a Wavefront `.obj` buffer into a [`TriangleMesh`] (fan-triangulating polygons).
pub fn load_obj_bytes(bytes: &[u8]) -> Result<TriangleMesh, MeshError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|_| MeshError::InvalidFormat("OBJ file is not valid UTF-8".into()))?;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "v" => {
                let (Some(xs), Some(ys), Some(zs)) = (parts.next(), parts.next(), parts.next())
                else {
                    return Err(MeshError::InvalidFormat(format!(
                        "malformed OBJ vertex: {line}"
                    )));
                };
                let x: f64 = xs
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat(format!("invalid float '{xs}'")))?;
                let y: f64 = ys
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat(format!("invalid float '{ys}'")))?;
                let z: f64 = zs
                    .parse()
                    .map_err(|_| MeshError::InvalidFormat(format!("invalid float '{zs}'")))?;
                vertices.push([x, y, z]);
            }
            "f" => {
                let mut face_idx = Vec::with_capacity(4);
                let num_v = vertices.len() as isize;
                for tok in parts {
                    let v_str = tok.split('/').next().unwrap_or("");
                    let raw: isize = v_str.parse().map_err(|_| {
                        MeshError::InvalidFormat(format!("invalid OBJ face index '{tok}'"))
                    })?;
                    let idx = if raw > 0 {
                        (raw - 1) as usize
                    } else if raw < 0 {
                        let resolved = num_v + raw;
                        if resolved < 0 {
                            return Err(MeshError::InvalidFormat(format!(
                                "OBJ relative index {raw} out of bounds"
                            )));
                        }
                        resolved as usize
                    } else {
                        return Err(MeshError::InvalidFormat("OBJ index 0 is invalid".into()));
                    };
                    if idx >= vertices.len() {
                        return Err(MeshError::InvalidFormat(format!(
                            "OBJ vertex index {idx} out of bounds (len = {})",
                            vertices.len()
                        )));
                    }
                    face_idx.push(idx as u32);
                }
                if face_idx.len() >= 3 {
                    for k in 1..(face_idx.len() - 1) {
                        indices.push([face_idx[0], face_idx[k], face_idx[k + 1]]);
                    }
                }
            }
            _ => {}
        }
    }

    if indices.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriangleMesh { vertices, indices })
}

/// Decomposes a [`TriangleMesh`] into Tier-2 `parry3d::ConvexPolyhedron` hulls (via single convex
/// hull or VHACD) and tight Tier-1 [`BoundingSphere`] primitives.
pub fn decompose_mesh(
    mesh: &TriangleMesh,
    config: &MeshDecompositionConfig,
) -> Result<DecomposedMesh, MeshError> {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        return Err(MeshError::EmptyMesh);
    }

    let pts: Vec<ParryVector> = mesh
        .vertices
        .iter()
        .map(|v| {
            ParryVector::new(
                v[0] * config.scale[0],
                v[1] * config.scale[1],
                v[2] * config.scale[2],
            )
        })
        .collect();

    let mut convex_hulls: Vec<SharedShape> = Vec::new();
    match config.mode {
        DecompositionMode::ConvexHull => {
            if let Some(poly) = ConvexPolyhedron::from_convex_hull(&pts) {
                convex_hulls.push(SharedShape::new(poly));
            }
        }
        DecompositionMode::Vhacd {
            resolution,
            concavity,
            max_convex_hulls,
        } => {
            let params = VHACDParameters {
                resolution: resolution.clamp(8, 128),
                concavity: concavity.clamp(1e-4, 1.0),
                max_convex_hulls: max_convex_hulls.max(1),
                ..VHACDParameters::default()
            };
            let decomp = VHACD::decompose(&params, &pts, &mesh.indices, true);
            for hull in decomp.compute_convex_hulls(1) {
                if let Some(poly) = ConvexPolyhedron::from_convex_hull(&hull.0) {
                    convex_hulls.push(SharedShape::new(poly));
                }
            }
            if convex_hulls.is_empty() {
                if let Some(poly) = ConvexPolyhedron::from_convex_hull(&pts) {
                    convex_hulls.push(SharedShape::new(poly));
                }
            }
        }
    }

    if convex_hulls.is_empty() {
        return Err(MeshError::DecompositionFailed);
    }

    // Generate tight Tier-1 spheres for each convex hull
    let max_per_hull = config.max_spheres_per_hull.max(1);
    let mut spheres = Vec::with_capacity(convex_hulls.len() * max_per_hull);
    let mut global_min = Vector3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut global_max = Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);

    for hull_shape in &convex_hulls {
        if let Some(poly) = hull_shape.as_convex_polyhedron() {
            let hull_spheres = fit_spheres_to_convex_points(poly.points(), max_per_hull);
            for s in &hull_spheres {
                for k in 0..3 {
                    global_min[k] = global_min[k].min(s.center[k] - s.radius);
                    global_max[k] = global_max[k].max(s.center[k] + s.radius);
                }
            }
            spheres.extend(hull_spheres);
        }
    }

    let center = Point3::from(0.5 * (global_min + global_max));
    let half_ext = 0.5 * (global_max - global_min);
    let bounding_capsule = LinkCapsule::new(center, center, half_ext.norm().max(1e-3));

    Ok(DecomposedMesh {
        convex_hulls,
        spheres,
        bounding_capsule,
    })
}

/// Convenience helper: loads a mesh from `path` and decomposes it into Tier-1 spheres & Tier-2 hulls.
pub fn load_and_decompose_mesh_file(
    path: impl AsRef<Path>,
    config: &MeshDecompositionConfig,
) -> Result<DecomposedMesh, MeshError> {
    let mesh = load_mesh_file(path)?;
    decompose_mesh(&mesh, config)
}

/// Fits 1..=`max_spheres` enclosing spheres along the longest AABB axis of a convex hull's vertices.
fn fit_spheres_to_convex_points(points: &[ParryVector], max_spheres: usize) -> Vec<BoundingSphere> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut lo = Vector3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut hi = Vector3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in points {
        lo.x = lo.x.min(p.x);
        lo.y = lo.y.min(p.y);
        lo.z = lo.z.min(p.z);
        hi.x = hi.x.max(p.x);
        hi.y = hi.y.max(p.y);
        hi.z = hi.z.max(p.z);
    }
    let ext = hi - lo;
    let center = 0.5 * (lo + hi);

    // Pick longest axis
    let (axis_idx, longest, cross_diag) = if ext.x >= ext.y && ext.x >= ext.z {
        (0, ext.x, (ext.y * ext.y + ext.z * ext.z).sqrt())
    } else if ext.y >= ext.x && ext.y >= ext.z {
        (1, ext.y, (ext.x * ext.x + ext.z * ext.z).sqrt())
    } else {
        (2, ext.z, (ext.x * ext.x + ext.y * ext.y).sqrt())
    };

    let n = if cross_diag < 1e-6 || max_spheres == 1 {
        1
    } else {
        ((longest / cross_diag).ceil() as usize).clamp(1, max_spheres)
    };

    if n == 1 {
        let c = Point3::from(center);
        let r = points
            .iter()
            .map(|p| (Vector3::new(p.x, p.y, p.z) - center).norm())
            .fold(1e-4_f64, f64::max);
        return vec![BoundingSphere::new(c, r)];
    }

    let step = longest / (n as f64);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let seg_lo = lo[axis_idx] + (i as f64) * step;
        let seg_hi = seg_lo + step;
        let mut sc = center;
        sc[axis_idx] = 0.5 * (seg_lo + seg_hi);
        let mut r = 0.5 * (0.5 * step * step + 0.25 * cross_diag * cross_diag).sqrt();
        for p in points {
            let pv = Vector3::new(p.x, p.y, p.z);
            if pv[axis_idx] >= seg_lo - 1e-6 && pv[axis_idx] <= seg_hi + 1e-6 {
                r = r.max((pv - sc).norm());
            }
        }
        out.push(BoundingSphere::new(Point3::from(sc), r.max(1e-4)));
    }
    out
}
