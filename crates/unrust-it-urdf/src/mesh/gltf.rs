//! glTF 2.0 (`.gltf` JSON / `.glb` binary) triangle-mesh import (behind the `gltf` feature).

use super::{MeshError, TriangleMesh};
use nalgebra::{Isometry3, Matrix4, Point3, Quaternion, Translation3, UnitQuaternion, Vector3};
use std::path::Path;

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
                return Err(MeshError::InvalidFormat(
                    "cyclic glTF node hierarchy".into(),
                ));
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
            let positions =
                read_gltf_vec3_f32(accessors, buffer_views, &buffers, pos_acc_idx as usize)?;
            let base_v = out_vertices.len() as u32;
            for p in &positions {
                let tp = xform.transform_point(&Point3::new(p[0], p[1], p[2]));
                out_vertices.push([tp.x, tp.y, tp.z]);
            }

            let max_v = positions.len() as u32;
            if let Some(idx_acc_idx) = prim.get("indices").and_then(|v| v.as_u64()) {
                let raw_idx =
                    read_gltf_indices(accessors, buffer_views, &buffers, idx_acc_idx as usize)?;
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
    let acc = accessors.get(acc_idx).ok_or_else(|| {
        MeshError::InvalidFormat(format!("glTF accessor {acc_idx} out of bounds"))
    })?;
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

    let bv = buffer_views.get(bv_idx).ok_or_else(|| {
        MeshError::InvalidFormat(format!("glTF bufferView {bv_idx} out of bounds"))
    })?;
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
        return Err(MeshError::InvalidFormat(
            "glTF accessor offset out of bounds".into(),
        ));
    }
    Ok((&buf[start..], count, stride, comp_type))
}

fn read_gltf_vec3_f32(
    accessors: &[serde_json::Value],
    buffer_views: &[serde_json::Value],
    buffers: &[Vec<u8>],
    acc_idx: usize,
) -> Result<Vec<[f64; 3]>, MeshError> {
    let (data, count, stride, comp_type) =
        accessor_slice(accessors, buffer_views, buffers, acc_idx)?;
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
            return Err(MeshError::InvalidFormat(
                "glTF POSITION buffer truncated".into(),
            ));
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
    let (data, count, stride, comp_type) =
        accessor_slice(accessors, buffer_views, buffers, acc_idx)?;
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
            return Err(MeshError::InvalidFormat(
                "glTF index buffer truncated".into(),
            ));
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
        const TABLE: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut out = String::new();
        for chunk in data.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(if chunk.len() > 1 {
                TABLE[((n >> 6) & 63) as usize] as char
            } else {
                '='
            });
            out.push(if chunk.len() > 2 {
                TABLE[(n & 63) as usize] as char
            } else {
                '='
            });
        }
        out
    }
}
