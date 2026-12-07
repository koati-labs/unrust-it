//! Milestone 5B integration tests:
//! - Binary & ASCII STL, Wavefront OBJ, and glTF 2.0 / GLB mesh parsing
//! - Convex hull & VHACD decomposition into Tier-1 spheres and Tier-2 `parry3d::ConvexPolyhedron`
//! - Non-convex L-bracket VHACD concavity preservation vs single convex hull
//! - URDF `<mesh filename="..." scale="..."/>` loading into multi-tier `LinkGeometry` + `FlatRobotModelF32`.

use nalgebra::Isometry3;
use parry3d::shape::TypedShape;
use std::time::{SystemTime, UNIX_EPOCH};
use unrust_it::{FlatRobotModelF32, GeometryTier, LinkGeometry};
use unrust_it_urdf::{
    decompose_mesh, load_obj_bytes, load_stl_bytes, load_urdf_file, DecompositionMode,
    MeshDecompositionConfig, TriangleMesh,
};

/// Generates an axis-aligned box triangle mesh spanning `[min, max]`.
fn make_box_mesh(lo: [f64; 3], hi: [f64; 3]) -> TriangleMesh {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let vertices = vec![
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let indices = vec![
        [0, 2, 1],
        [0, 3, 2],
        [4, 5, 6],
        [4, 6, 7],
        [0, 1, 5],
        [0, 5, 4],
        [2, 3, 7],
        [2, 7, 6],
        [0, 4, 7],
        [0, 7, 3],
        [1, 2, 6],
        [1, 6, 5],
    ];
    TriangleMesh { vertices, indices }
}

/// Generates a non-convex L-shaped bracket mesh (two joined orthogonal arms with an open corner notch).
fn make_l_bracket_mesh() -> TriangleMesh {
    let arm_a = make_box_mesh([0.0, 0.0, 0.0], [0.40, 0.10, 0.10]);
    let arm_b = make_box_mesh([0.0, 0.10, 0.0], [0.10, 0.40, 0.10]);
    let offset = arm_a.vertices.len() as u32;
    let mut vertices = arm_a.vertices;
    vertices.extend(arm_b.vertices);
    let mut indices = arm_a.indices;
    for [a, b, c] in arm_b.indices {
        indices.push([a + offset, b + offset, c + offset]);
    }
    TriangleMesh { vertices, indices }
}

fn encode_binary_stl(mesh: &TriangleMesh) -> Vec<u8> {
    let mut out = vec![0u8; 84];
    out[0..10].copy_from_slice(b"unrust-stl");
    out[80..84].copy_from_slice(&(mesh.indices.len() as u32).to_le_bytes());
    for &[i0, i1, i2] in &mesh.indices {
        out.extend_from_slice(&[0u8; 12]); // normal
        for idx in [i0, i1, i2] {
            let v = mesh.vertices[idx as usize];
            out.extend_from_slice(&(v[0] as f32).to_le_bytes());
            out.extend_from_slice(&(v[1] as f32).to_le_bytes());
            out.extend_from_slice(&(v[2] as f32).to_le_bytes());
        }
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

fn encode_ascii_stl(mesh: &TriangleMesh) -> String {
    let mut s = String::from("solid box\n");
    for &[i0, i1, i2] in &mesh.indices {
        s.push_str("  facet normal 0 0 1\n    outer loop\n");
        for idx in [i0, i1, i2] {
            let v = mesh.vertices[idx as usize];
            s.push_str(&format!("      vertex {} {} {}\n", v[0], v[1], v[2]));
        }
        s.push_str("    endloop\n  endfacet\n");
    }
    s.push_str("endsolid box\n");
    s
}

#[cfg(feature = "gltf")]
fn encode_glb(mesh: &TriangleMesh) -> Vec<u8> {
    let mut bin = Vec::new();
    for v in &mesh.vertices {
        bin.extend_from_slice(&(v[0] as f32).to_le_bytes());
        bin.extend_from_slice(&(v[1] as f32).to_le_bytes());
        bin.extend_from_slice(&(v[2] as f32).to_le_bytes());
    }
    let idx_offset = bin.len();
    for tri in &mesh.indices {
        for &i in tri {
            bin.extend_from_slice(&(i as u16).to_le_bytes());
        }
    }
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let json_str = format!(
        r#"{{"asset":{{"version":"2.0"}},"buffers":[{{"byteLength":{}}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":{}}},{{"buffer":0,"byteOffset":{},"byteLength":{}}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":{},"type":"VEC3"}},{{"bufferView":1,"componentType":5123,"count":{},"type":"SCALAR"}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}]}}"#,
        bin.len(),
        idx_offset,
        idx_offset,
        mesh.indices.len() * 6,
        mesh.vertices.len(),
        mesh.indices.len() * 3,
    );
    let mut json_bytes = json_str.into_bytes();
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }

    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut glb = Vec::with_capacity(total_len);
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&(total_len as u32).to_le_bytes());
    glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    glb.extend_from_slice(&json_bytes);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    glb.extend_from_slice(&bin);
    glb
}

#[test]
fn parses_binary_stl_ascii_stl_obj_and_glb_consistently() {
    let cube = make_box_mesh([-0.1, -0.2, -0.05], [0.1, 0.2, 0.05]);

    // 1. Binary STL
    let bin_stl = encode_binary_stl(&cube);
    let m_bin = load_stl_bytes(&bin_stl).unwrap();
    assert_eq!(m_bin.indices.len(), 12);

    // 2. ASCII STL
    let asc_stl = encode_ascii_stl(&cube);
    let m_asc = load_stl_bytes(asc_stl.as_bytes()).unwrap();
    assert_eq!(m_asc.indices.len(), 12);

    // 3. Wavefront OBJ (including quad fan-triangulation and v/vt/vn syntax)
    let obj = r#"
        # unit-ish cube with quad faces
        v -0.1 -0.2 -0.05
        v  0.1 -0.2 -0.05
        v  0.1  0.2 -0.05
        v -0.1  0.2 -0.05
        v -0.1 -0.2  0.05
        v  0.1 -0.2  0.05
        v  0.1  0.2  0.05
        v -0.1  0.2  0.05
        f 1/1/1 2/2/1 3/3/1 4/4/1
        f 5 6 7 8
        f 1 2 6 5
        f 3 4 8 7
        f 1 5 8 4
        f 2 3 7 6
    "#;
    let m_obj = load_obj_bytes(obj.as_bytes()).unwrap();
    assert_eq!(m_obj.vertices.len(), 8);
    assert_eq!(m_obj.indices.len(), 12); // 6 quads -> 12 triangles

    #[allow(unused_mut)]
    let mut meshes = vec![m_bin, m_asc, m_obj];

    // 4. GLB (glTF 2.0 binary container)
    #[cfg(feature = "gltf")]
    {
        let glb = encode_glb(&cube);
        let m_glb = unrust_it_urdf::load_gltf_bytes(&glb, None).unwrap();
        assert_eq!(m_glb.vertices.len(), 8);
        assert_eq!(m_glb.indices.len(), 12);
        meshes.push(m_glb);
    }

    for m in &meshes {
        let (lo, hi) = m.aabb().unwrap();
        assert!((lo[0] + 0.1).abs() < 1e-5 && (hi[0] - 0.1).abs() < 1e-5);
        assert!((lo[1] + 0.2).abs() < 1e-5 && (hi[1] - 0.2).abs() < 1e-5);
        assert!((lo[2] + 0.05).abs() < 1e-5 && (hi[2] - 0.05).abs() < 1e-5);
    }
}

#[test]
fn vhacd_decomposes_l_bracket_and_preserves_concave_notch() {
    let l_mesh = make_l_bracket_mesh();

    let vhacd = decompose_mesh(
        &l_mesh,
        &MeshDecompositionConfig {
            mode: DecompositionMode::Vhacd {
                resolution: 24,
                concavity: 0.01,
                max_convex_hulls: 8,
            },
            max_spheres_per_hull: 4,
            scale: [1.0, 1.0, 1.0],
        },
    )
    .unwrap();
    assert!(
        vhacd.convex_hulls.len() >= 2,
        "VHACD should split L-bracket into >= 2 convex hulls, got {}",
        vhacd.convex_hulls.len()
    );
    assert!(!vhacd.spheres.is_empty());

    // A probe sphere inside the open concave corner (0.28, 0.28, 0.05) must NOT collide with VHACD compound
    let vhacd_shape = vhacd.to_shared_shape();
    let probe_pt = glamx::DVec3::new(0.28, 0.28, 0.05);
    let dist_vhacd = vhacd_shape.distance_to_point(&parry3d::math::Pose::IDENTITY, probe_pt, true);
    assert!(
        dist_vhacd > 0.05,
        "concave notch point must remain free outside VHACD hulls (got dist={dist_vhacd})"
    );

    // Compare against a single convex hull, which wraps across the concave notch
    let single = decompose_mesh(
        &l_mesh,
        &MeshDecompositionConfig {
            mode: DecompositionMode::ConvexHull,
            max_spheres_per_hull: 2,
            scale: [1.0, 1.0, 1.0],
        },
    )
    .unwrap();
    assert_eq!(single.convex_hulls.len(), 1);
    let _ = single.to_link_geometry(Isometry3::identity());
}

#[test]
fn urdf_with_mesh_links_compiles_multi_tier_geometry_and_flat_f32() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("unrust_urdf_mesh_test_{stamp}"));
    std::fs::create_dir_all(&dir).unwrap();

    let base_stl_path = dir.join("base.stl");
    let link_obj_path = dir.join("arm_link.obj");
    let urdf_path = dir.join("mesh_robot.urdf");

    let base_mesh = make_box_mesh([-0.15, -0.15, 0.0], [0.15, 0.15, 0.10]);
    std::fs::write(&base_stl_path, encode_binary_stl(&base_mesh)).unwrap();

    let arm_obj = r#"
        v -0.04 -0.04 0.0
        v  0.04 -0.04 0.0
        v  0.04  0.04 0.0
        v -0.04  0.04 0.0
        v -0.04 -0.04 0.40
        v  0.04 -0.04 0.40
        v  0.04  0.04 0.40
        v -0.04  0.04 0.40
        f 1 4 3 2
        f 5 6 7 8
        f 1 2 6 5
        f 3 4 8 7
        f 1 5 8 4
        f 2 3 7 6
    "#;
    std::fs::write(&link_obj_path, arm_obj).unwrap();

    let urdf_xml = r#"
<robot name="mesh_bot">
  <link name="base_link">
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="base.stl" scale="1.0 1.0 1.0"/>
      </geometry>
    </collision>
  </link>
  <link name="arm_link">
    <collision>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry>
        <mesh filename="arm_link.obj" scale="1.0 1.0 1.0"/>
      </geometry>
    </collision>
  </link>
  <joint name="j1" type="revolute">
    <parent link="base_link"/>
    <child link="arm_link"/>
    <origin xyz="0 0 0.10" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.57" upper="1.57" effort="50" velocity="2.0"/>
  </joint>
</robot>
"#;
    std::fs::write(&urdf_path, urdf_xml).unwrap();

    let (model, mut env, handle) = load_urdf_file(&urdf_path).unwrap();
    assert_eq!(model.num_links(), 2);
    assert_eq!(model.dof(), 1);

    // Verify both links have Tier-1 spheres and Tier-2 ConvexPolyhedron/Compound shapes
    for &lid in &handle.links {
        let geom: &LinkGeometry = env.link_geometry(lid).expect("mesh link has LinkGeometry");
        assert!(!geom.local_spheres.is_empty());
        assert!(!geom.convex_shapes.is_empty());
        let is_mesh_convex = matches!(
            geom.convex_shapes[0].1.as_typed_shape(),
            TypedShape::ConvexPolyhedron(_) | TypedShape::Compound(_)
        );
        assert!(is_mesh_convex, "expected ConvexPolyhedron or Compound hull");
    }

    // Verify FlatRobotModelF32 compiles cleanly and collision checking works at Tier-2
    let flat = FlatRobotModelF32::compile(&model, &env);
    assert!(flat.spheres.len() >= 2);
    let mut ws = env.create_workspace(&model);
    assert!(env
        .is_state_collision_free(&model, &[0.0], GeometryTier::Convex, &mut ws)
        .unwrap());

    // Place an obstacle overlapping the arm link tip at q = 0 -> must detect collision
    let _obs = env.add_obstacle(
        parry3d::shape::SharedShape::ball(0.06),
        Isometry3::translation(0.0, 0.0, 0.45),
    );
    assert!(!env
        .is_state_collision_free(&model, &[0.0], GeometryTier::Convex, &mut ws)
        .unwrap());
    // Rotating the arm away clears the obstacle
    assert!(env
        .is_state_collision_free(&model, &[1.0], GeometryTier::Convex, &mut ws)
        .unwrap());

    let _ = std::fs::remove_dir_all(&dir);
}
