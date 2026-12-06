//! CAD mesh ingestion (STL, OBJ, GLTF 2.0 / GLB) and automatic convex hull / VHACD
//! decomposition into Tier-1 bounding spheres and Tier-2 `parry3d::ConvexPolyhedron` shapes.

use glamx::DVec3 as ParryVector;
use nalgebra::{Isometry3, Matrix4, Point3, Quaternion, Translation3, UnitQuaternion, Vector3};
use parry3d::shape::{ConvexPolyhedron, SharedShape};
use parry3d::transformation::vhacd::{VHACDParameters, VHACD};
use std::path::Path;
use thiserror::Error;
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
        "gltf" | "glb" => load_gltf_bytes(&bytes, path.parent()),
        other => Err(MeshError::UnsupportedFormat(other.to_string())),
    }
}

/// Parses a binary or ASCII STL buffer into a [`TriangleMesh`].
pub fn load_stl_bytes(bytes: &[u8]) -> Result<TriangleMesh, MeshError> {
    if bytes.len() >= 84 {
        let tri_count =
            u32::from_le_bytes([bytes[80], bytes[81], bytes[82], bytes[83]]) as usize;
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
            let x = f32::from_le_bytes([bytes[vo], bytes[vo + 1], bytes[vo + 2], bytes[vo + 3]])
                as f64;
            let y =
                f32::from_le_bytes([bytes[vo + 4], bytes[vo + 5], bytes[vo + 6], bytes[vo + 7]])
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

/// Parses a glTF 2.0 (`.gltf` JSON or `.glb` binary container) into a [`TriangleMesh`].
pub fn load_gltf_bytes(bytes: &[u8], base_dir: Option<&Path>) -> Result<TriangleMesh, MeshError> {
    let (json_val, embedded_bin): (serde_json::Value, Option<&[u8]>) =
        if bytes.len() >= 12 && &bytes[0..4] == b"glTF" {
            let mut offset = 12usize;
            let mut json_chunk: Option<&[u8]> = None;
            let mut bin_chunk: Option<&[u8]> = None;
            while offset + 8 <= bytes.len() {
                let chunk_len = u32::from_le_bytes([
                    bytes[offset],
                    bytes[offset + 1],
                    bytes[offset + 2],
                    bytes[offset + 3],
                ]) as usize;
                let chunk_type = u32::from_le_bytes([
                    bytes[offset + 4],
                    bytes[offset + 5],
                    bytes[offset + 6],
                    bytes[offset + 7],
                ]);
                offset += 8;
                if offset + chunk_len > bytes.len() {
                    return Err(MeshError::InvalidFormat("truncated GLB chunk".into()));
                }
                let data = &bytes[offset..offset + chunk_len];
                match chunk_type {
                    0x4E4F_534A => json_chunk = Some(data), // "JSON"
                    0x004E_4942 => bin_chunk = Some(data),  // "BIN\0"
                    _ => {}
                }
                offset += chunk_len;
            }
            let j_bytes = json_chunk
                .ok_or_else(|| MeshError::InvalidFormat("GLB missing JSON chunk".into()))?;
            let val: serde_json::Value = serde_json::from_slice(j_bytes)
                .map_err(|e| MeshError::InvalidFormat(format!("GLB JSON parse error: {e}")))?;
            (val, bin_chunk)
        } else {
            let val: serde_json::Value = serde_json::from_slice(bytes)
                .map_err(|e| MeshError::InvalidFormat(format!("glTF JSON parse error: {e}")))?;
            (val, None)
        };

    // Resolve buffers
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    if let Some(buf_arr) = json_val.get("buffers").and_then(|b| b.as_array()) {
        for (i, buf) in buf_arr.iter().enumerate() {
            if let Some(uri) = buf.get("uri").and_then(|u| u.as_str()) {
                if let Some(b64) = uri.split(";base64,").nth(1) {
                    buffers.push(decode_base64(b64)?);
                } else {
                    let resolved = match base_dir {
                        Some(dir) => dir.join(uri),
                        None => Path::new(uri).to_path_buf(),
                    };
                    buffers.push(std::fs::read(resolved)?);
                }
            } else if i == 0 {
                if let Some(bin) = embedded_bin {
                    buffers.push(bin.to_vec());
                } else {
                    return Err(MeshError::InvalidFormat(
                        "glTF buffer 0 has no URI and no embedded BIN chunk".into(),
                    ));
                }
            } else {
                return Err(MeshError::InvalidFormat(format!(
                    "glTF buffer {i} missing uri"
                )));
            }
        }
    }

    let buffer_views = json_val
        .get("bufferViews")
        .and_then(|v| v.as_array())
        .ok_or_else(|| MeshError::InvalidFormat("glTF missing bufferViews".into()))?;
    let accessors = json_val
        .get("accessors")
        .and_then(|v| v.as_array())
        .ok_or_else(|| MeshError::InvalidFormat("glTF missing accessors".into()))?;
    let meshes = json_val
        .get("meshes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| MeshError::InvalidFormat("glTF missing meshes".into()))?;

    // Collect (mesh_idx, world_transform) pairs from nodes if present; otherwise load all meshes at identity
    let mut mesh_instances: Vec<(usize, Matrix4<f64>)> = Vec::new();
    if let Some(nodes) = json_val.get("nodes").and_then(|n| n.as_array()) {
        let mut child_set = vec![false; nodes.len()];
        for n in nodes {
            if let Some(children) = n.get("children").and_then(|c| c.as_array()) {
                for ch in children {
                    if let Some(ci) = ch.as_u64() {
                        if (ci as usize) < nodes.len() {
                            child_set[ci as usize] = true;
                        }
                    }
                }
            }
        }
        fn visit_node(
            idx: usize,
            parent_mat: Matrix4<f64>,
            nodes: &[serde_json::Value],
            on_stack: &mut [bool],
            visit_count: &mut usize,
            out: &mut Vec<(usize, Matrix4<f64>)>,
        ) -> Result<(), MeshError> {
            if on_stack[idx] {
                return Err(MeshError::InvalidFormat("cyclic glTF node hierarchy".into()));
            }
            *visit_count += 1;
            if *visit_count > 100_000 {
                return Err(MeshError::InvalidFormat(
                    "glTF node traversal limit exceeded".into(),
                ));
            }
            on_stack[idx] = true;
            let n = &nodes[idx];
            let local = parse_gltf_node_matrix(n);
            let world = parent_mat * local;
            if let Some(mi) = n.get("mesh").and_then(|m| m.as_u64()) {
                out.push((mi as usize, world));
            }
            if let Some(children) = n.get("children").and_then(|c| c.as_array()) {
                for ch in children {
                    if let Some(ci) = ch.as_u64() {
                        if (ci as usize) < nodes.len() {
                            visit_node(ci as usize, world, nodes, on_stack, visit_count, out)?;
                        }
                    }
                }
            }
            on_stack[idx] = false;
            Ok(())
        }
        let mut on_stack = vec![false; nodes.len()];
        let mut visit_count = 0usize;
        for (i, &is_child) in child_set.iter().enumerate() {
            if !is_child {
                visit_node(
                    i,
                    Matrix4::identity(),
                    nodes,
                    &mut on_stack,
                    &mut visit_count,
                    &mut mesh_instances,
                )?;
            }
        }
        if !nodes.is_empty() && mesh_instances.is_empty() && child_set.iter().all(|&c| c) {
            return Err(MeshError::InvalidFormat("cyclic glTF root nodes".into()));
        }
    }
    if mesh_instances.is_empty() {
        for i in 0..meshes.len() {
            mesh_instances.push((i, Matrix4::identity()));
        }
    }

    let mut out_vertices = Vec::new();
    let mut out_indices = Vec::new();

    for (mesh_idx, xform) in mesh_instances {
        let Some(mesh_obj) = meshes.get(mesh_idx) else {
            continue;
        };
        let Some(prims) = mesh_obj.get("primitives").and_then(|p| p.as_array()) else {
            continue;
        };
        for prim in prims {
            let mode = prim.get("mode").and_then(|m| m.as_u64()).unwrap_or(4);
            if mode != 4 {
                continue; // Only TRIANGLES (4)
            }
            let Some(pos_acc_idx) = prim
                .get("attributes")
                .and_then(|a| a.get("POSITION"))
                .and_then(|v| v.as_u64())
            else {
                continue;
            };
            let positions = read_gltf_vec3_f32(
                accessors,
                buffer_views,
                &buffers,
                pos_acc_idx as usize,
            )?;
            let base_v = out_vertices.len() as u32;
            for p in &positions {
                let tp = xform.transform_point(&Point3::new(p[0], p[1], p[2]));
                out_vertices.push([tp.x, tp.y, tp.z]);
            }

            let max_v = positions.len() as u32;
            if let Some(idx_acc_idx) = prim.get("indices").and_then(|v| v.as_u64()) {
                let raw_idx = read_gltf_indices(
                    accessors,
                    buffer_views,
                    &buffers,
                    idx_acc_idx as usize,
                )?;
                for tri in raw_idx.as_chunks::<3>().0 {
                    if tri[0] >= max_v || tri[1] >= max_v || tri[2] >= max_v {
                        return Err(MeshError::InvalidFormat(format!(
                            "glTF triangle index {:?} out of bounds (len = {max_v})",
                            tri
                        )));
                    }
                    out_indices.push([base_v + tri[0], base_v + tri[1], base_v + tri[2]]);
                }
            } else {
                let count = positions.len() as u32;
                let mut i = 0u32;
                while i + 2 < count {
                    out_indices.push([base_v + i, base_v + i + 1, base_v + i + 2]);
                    i += 3;
                }
            }
        }
    }

    if out_indices.is_empty() {
        return Err(MeshError::EmptyMesh);
    }
    Ok(TriangleMesh {
        vertices: out_vertices,
        indices: out_indices,
    })
}

fn parse_gltf_node_matrix(node: &serde_json::Value) -> Matrix4<f64> {
    if let Some(arr) = node.get("matrix").and_then(|m| m.as_array()) {
        if arr.len() == 16 {
            let vals: Vec<f64> = arr.iter().map(|v| v.as_f64().unwrap_or(0.0)).collect();
            return Matrix4::from_column_slice(&vals);
        }
    }
    let t = node
        .get("translation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Translation3::new(
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            )
        })
        .unwrap_or_else(Translation3::identity);
    let r = node
        .get("rotation")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 4)
        .map(|a| {
            let q = Quaternion::new(
                a[3].as_f64().unwrap_or(1.0),
                a[0].as_f64().unwrap_or(0.0),
                a[1].as_f64().unwrap_or(0.0),
                a[2].as_f64().unwrap_or(0.0),
            );
            if q.coords.iter().all(|v| v.is_finite()) && q.norm_squared() > 1e-12 {
                UnitQuaternion::new_normalize(q)
            } else {
                UnitQuaternion::identity()
            }
        })
        .unwrap_or_else(UnitQuaternion::identity);
    let s = node
        .get("scale")
        .and_then(|v| v.as_array())
        .filter(|a| a.len() == 3)
        .map(|a| {
            Vector3::new(
                a[0].as_f64().unwrap_or(1.0),
                a[1].as_f64().unwrap_or(1.0),
                a[2].as_f64().unwrap_or(1.0),
            )
        })
        .unwrap_or_else(|| Vector3::new(1.0, 1.0, 1.0));
    Isometry3::from_parts(t, r).to_homogeneous() * Matrix4::new_nonuniform_scaling(&s)
}

fn accessor_slice<'a>(
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &'a [Vec<u8>],
    acc_idx: usize,
) -> Result<(&'a [u8], usize, usize, u64), MeshError> {
    let acc = accessors
        .get(acc_idx)
        .ok_or_else(|| MeshError::InvalidFormat(format!("glTF accessor {acc_idx} out of bounds")))?;
    let bv_idx = acc
        .get("bufferView")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| MeshError::InvalidFormat("glTF accessor missing bufferView".into()))?
        as usize;
    let count = acc
        .get("count")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| MeshError::InvalidFormat("glTF accessor missing count".into()))?
        as usize;
    let comp_type = acc
        .get("componentType")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| MeshError::InvalidFormat("glTF accessor missing componentType".into()))?;
    let acc_off = acc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;

    let bv = buffer_views
        .get(bv_idx)
        .ok_or_else(|| MeshError::InvalidFormat(format!("glTF bufferView {bv_idx} out of bounds")))?;
    let buf_idx = bv
        .get("buffer")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| MeshError::InvalidFormat("glTF bufferView missing buffer".into()))?
        as usize;
    let bv_off = bv.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let stride = bv.get("byteStride").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let buf = buffers
        .get(buf_idx)
        .ok_or_else(|| MeshError::InvalidFormat(format!("glTF buffer {buf_idx} out of bounds")))?;
    let start = bv_off
        .checked_add(acc_off)
        .ok_or_else(|| MeshError::InvalidFormat("glTF buffer offset overflow".into()))?;
    if start > buf.len() {
        return Err(MeshError::InvalidFormat("glTF accessor offset out of bounds".into()));
    }
    Ok((&buf[start..], count, stride, comp_type))
}

fn read_gltf_vec3_f32(
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<[f64; 3]>, MeshError> {
    let (data, count, stride, comp_type) = accessor_slice(accessors, buffer_views, buffers, acc_idx)?;
    if comp_type != 5126 {
        return Err(MeshError::InvalidFormat(format!(
            "glTF POSITION must be f32 (5126), got {comp_type}"
        )));
    }
    let step = if stride == 0 { 12 } else { stride };
    if count > 0 {
        let end = (count - 1)
            .checked_mul(step)
            .and_then(|o| o.checked_add(12))
            .ok_or_else(|| MeshError::InvalidFormat("glTF POSITION buffer overflow".into()))?;
        if end > data.len() {
            return Err(MeshError::InvalidFormat("glTF POSITION buffer truncated".into()));
        }
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let x = f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]) as f64;
        let y = f32::from_le_bytes([data[o + 4], data[o + 5], data[o + 6], data[o + 7]]) as f64;
        let z = f32::from_le_bytes([data[o + 8], data[o + 9], data[o + 10], data[o + 11]]) as f64;
        out.push([x, y, z]);
    }
    Ok(out)
}

fn read_gltf_indices(
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<u32>, MeshError> {
    let (data, count, stride, comp_type) = accessor_slice(accessors, buffer_views, buffers, acc_idx)?;
    let elem_size = match comp_type {
        5121 => 1,
        5123 => 2,
        5125 => 4,
        other => {
            return Err(MeshError::InvalidFormat(format!(
                "unsupported glTF index componentType {other}"
            )))
        }
    };
    let step = if stride == 0 { elem_size } else { stride };
    if count > 0 {
        let end = (count - 1)
            .checked_mul(step)
            .and_then(|o| o.checked_add(elem_size))
            .ok_or_else(|| MeshError::InvalidFormat("glTF index buffer overflow".into()))?;
        if end > data.len() {
            return Err(MeshError::InvalidFormat("glTF index buffer truncated".into()));
        }
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let o = i * step;
        let val = match comp_type {
            5121 => data[o] as u32,
            5123 => u16::from_le_bytes([data[o], data[o + 1]]) as u32,
            5125 => u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]),
            _ => unreachable!(),
        };
        out.push(val);
    }
    Ok(out)
}

fn decode_base64(input: &str) -> Result<Vec<u8>, MeshError> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => {
                return Err(MeshError::InvalidFormat(
                    "invalid base64 character in glTF data URI".into(),
                ))
            }
        };
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gltf_rejects_cyclic_nodes_and_oob_triangle_indices() {
        let cyclic_gltf = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAA", "byteLength": 12 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 12 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC3" }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "nodes": [
                { "children": [1] },
                { "mesh": 0, "children": [2] },
                { "children": [1] }
            ]
        });
        let err = load_gltf_bytes(cyclic_gltf.to_string().as_bytes(), None);
        assert!(matches!(err, Err(MeshError::InvalidFormat(_))));

        // 3 vertices (9 floats = 36 bytes) + 3 u16 indices referencing OOB vertex index 99
        let mut raw_bytes = vec![0u8; 36 + 6];
        raw_bytes[0..4].copy_from_slice(&0.0_f32.to_le_bytes());
        raw_bytes[12..16].copy_from_slice(&1.0_f32.to_le_bytes());
        raw_bytes[28..32].copy_from_slice(&1.0_f32.to_le_bytes());
        raw_bytes[36..38].copy_from_slice(&0_u16.to_le_bytes());
        raw_bytes[38..40].copy_from_slice(&1_u16.to_le_bytes());
        raw_bytes[40..42].copy_from_slice(&99_u16.to_le_bytes());
        let b64 = encode_base64_for_test(&raw_bytes);
        let oob_gltf = serde_json::json!({
            "asset": { "version": "2.0" },
            "buffers": [{ "uri": format!("data:application/octet-stream;base64,{b64}"), "byteLength": raw_bytes.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }]
        });
        let err2 = load_gltf_bytes(oob_gltf.to_string().as_bytes(), None);
        assert!(matches!(err2, Err(MeshError::InvalidFormat(_))));
    }

    fn encode_base64_for_test(data: &[u8]) -> String {
        const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
            out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
        }
        out
    }
}
