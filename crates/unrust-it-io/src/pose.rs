//! Serializable 3D pose and primitive geometry specifications.

use crate::error::IoError;
use nalgebra::{Isometry3, Quaternion, Translation3, UnitQuaternion, Vector3};
use parry3d::shape::SharedShape;
use serde::{Deserialize, Serialize};
use std::path::Path;
use unrust_it::PrimitiveShape;

/// Supported on-disk interchange formats for declarative specs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FileFormat {
    /// Human-authored TOML (`.toml`).
    Toml,
    /// Structured JSON (`.json`).
    Json,
}

impl FileFormat {
    /// Detects [`FileFormat`] from a file extension (case-insensitive).
    pub fn from_path(path: &Path) -> Result<Self, IoError> {
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "toml" => Ok(Self::Toml),
            "json" => Ok(Self::Json),
            other => Err(IoError::UnsupportedFormat(other.to_string())),
        }
    }
}

/// Serializable SE(3) pose expressed as translation `xyz` (meters) and
/// URDF-style Euler angles `rpy` `[roll, pitch, yaw]` (radians).
///
/// This is the single canonical declarative pose type shared by `unrust-it-io` world and
/// trajectory files and the Studio visualizer (`apps/visualizer` re-exports it).
///
/// An optional unit quaternion `quat_xyzw` takes precedence over `rpy` when present. It is
/// emitted automatically by [`PoseSpec::from_isometry`] only near the Euler pitch singularity
/// (`|cos(pitch)| < 1e-3`), where `rpy` round-trips lose precision (M-3 gimbal sensitivity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PoseSpec {
    /// Translation `[x, y, z]` in meters.
    #[serde(default)]
    pub xyz: [f64; 3],
    /// Intrinsic ZYX / extrinsic XYZ Euler rotation `[roll, pitch, yaw]` in radians.
    #[serde(default)]
    pub rpy: [f64; 3],
    /// Optional exact unit quaternion `[x, y, z, w]` overriding `rpy` when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quat_xyzw: Option<[f64; 4]>,
}

impl Default for PoseSpec {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl PoseSpec {
    /// Identity pose at the origin.
    pub const IDENTITY: Self = Self {
        xyz: [0.0, 0.0, 0.0],
        rpy: [0.0, 0.0, 0.0],
        quat_xyzw: None,
    };

    /// Constructs a pure-translation pose `[x, y, z]` with zero rotation.
    pub const fn from_xyz(xyz: [f64; 3]) -> Self {
        Self {
            xyz,
            rpy: [0.0, 0.0, 0.0],
            quat_xyzw: None,
        }
    }

    /// Constructs a pure-translation pose from scalar coordinates.
    pub const fn translation(x: f64, y: f64, z: f64) -> Self {
        Self::from_xyz([x, y, z])
    }

    /// Constructs a pose translated to `(x, y, z)` with a yaw rotation about `+Z` (radians).
    pub const fn from_xyz_yaw(x: f64, y: f64, z: f64, yaw: f64) -> Self {
        Self::from_xyz_rpy([x, y, z], [0.0, 0.0, yaw])
    }

    /// Constructs a pose from translation `xyz` (m) and Euler `rpy` (rad).
    pub const fn from_xyz_rpy(xyz: [f64; 3], rpy: [f64; 3]) -> Self {
        Self {
            xyz,
            rpy,
            quat_xyzw: None,
        }
    }

    /// Extracts a [`PoseSpec`] from a `nalgebra::Isometry3<f64>`.
    ///
    /// Always fills `rpy`; additionally stores `quat_xyzw` near the pitch singularity so the
    /// rotation round-trips exactly.
    pub fn from_isometry(iso: &Isometry3<f64>) -> Self {
        let (r, p, y) = iso.rotation.euler_angles();
        let q = iso.rotation.coords;
        Self {
            xyz: [iso.translation.x, iso.translation.y, iso.translation.z],
            rpy: [r, p, y],
            quat_xyzw: (p.cos().abs() < 1e-3).then_some([q.x, q.y, q.z, q.w]),
        }
    }

    /// Constructs a right-handed frame at `tip` whose local `+Z` points along `z_axis`.
    pub fn from_z_approach(tip: Vector3<f64>, z_axis: Vector3<f64>) -> Self {
        let z = z_axis.normalize();
        let ref_up = if z.z.abs() < 0.9 {
            Vector3::z()
        } else {
            Vector3::x()
        };
        let x = ref_up.cross(&z).normalize();
        let y = z.cross(&x).normalize();
        let rot_mat = nalgebra::Matrix3::from_columns(&[x, y, z]);
        let rot = UnitQuaternion::from_rotation_matrix(
            &nalgebra::Rotation3::from_matrix_unchecked(rot_mat),
        );
        Self::from_isometry(&Isometry3::from_parts(Translation3::from(tip), rot))
    }

    /// Replaces the Euler angles and clears any quaternion override (used by interactive editors).
    pub fn set_rpy(&mut self, rpy: [f64; 3]) {
        self.rpy = rpy;
        self.quat_xyzw = None;
    }

    /// Returns `true` when this pose is exactly the identity transform.
    pub fn is_identity(&self) -> bool {
        self.xyz == [0.0; 3]
            && match self.quat_xyzw {
                Some(q) => q == [0.0, 0.0, 0.0, 1.0] || q == [0.0, 0.0, 0.0, -1.0],
                None => self.rpy == [0.0; 3],
            }
    }

    /// Validates that all pose coordinates are finite numbers and any quaternion is non-degenerate.
    pub fn validate(&self, context: &str) -> Result<(), IoError> {
        if self.xyz.iter().any(|v| !v.is_finite()) || self.rpy.iter().any(|v| !v.is_finite()) {
            return Err(IoError::Validation(format!(
                "non-finite pose value in `{context}`"
            )));
        }
        if let Some(q) = self.quat_xyzw {
            let n2: f64 = q.iter().map(|v| v * v).sum();
            if !n2.is_finite() || n2 < 1e-12 {
                return Err(IoError::Validation(format!(
                    "degenerate quat_xyzw in `{context}`"
                )));
            }
        }
        Ok(())
    }

    /// Converts this pose to `nalgebra::Isometry3<f64>`.
    pub fn to_isometry(&self) -> Isometry3<f64> {
        let trans = Translation3::new(self.xyz[0], self.xyz[1], self.xyz[2]);
        let rot = match self.quat_xyzw {
            Some([x, y, z, w]) => UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z)),
            None => UnitQuaternion::from_euler_angles(self.rpy[0], self.rpy[1], self.rpy[2]),
        };
        Isometry3::from_parts(trans, rot)
    }
}

/// Declarative collision primitive shape specification.
///
/// Cylinders and axial capsules default to local **+Z** alignment to match URDF
/// `<geometry>` conventions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShapeSpec {
    /// Axis-aligned box centered at the local origin with half-extents `[hx, hy, hz]` (meters).
    Box {
        /// Half-extents along X, Y, Z in meters (must be finite and `> 0`).
        half_extents: [f64; 3],
    },
    /// Sphere centered at the local origin.
    Sphere {
        /// Radius in meters (must be finite and `> 0`).
        radius: f64,
    },
    /// Z-aligned right circular cylinder centered at the local origin.
    Cylinder {
        /// Radius in meters (must be finite and `> 0`).
        radius: f64,
        /// Half-height along local Z in meters (must be finite and `> 0`).
        half_height: f64,
    },
    /// Z-aligned capsule centered at the local origin.
    Capsule {
        /// Hemisphere radius in meters (must be finite and `> 0`).
        radius: f64,
        /// Half-length of the cylindrical shaft along local Z in meters (`>= 0`).
        half_height: f64,
    },
    /// Capsule defined between two arbitrary local-frame endpoints `a` and `b`.
    SegmentCapsule {
        /// Start point `[x, y, z]` in meters.
        a: [f64; 3],
        /// End point `[x, y, z]` in meters.
        b: [f64; 3],
        /// Radius in meters (must be finite and `> 0`).
        radius: f64,
    },
}

impl ShapeSpec {
    /// Validates finite, positive primitive dimensions.
    pub fn validate(&self) -> Result<(), IoError> {
        let valid_pos = |v: f64| v.is_finite() && v > 0.0;
        let valid_nonneg = |v: f64| v.is_finite() && v >= 0.0;
        match *self {
            Self::Box { half_extents } => {
                if half_extents.iter().any(|&v| !valid_pos(v)) {
                    return Err(IoError::InvalidShape(
                        "box half_extents must be finite and > 0".into(),
                    ));
                }
            }
            Self::Sphere { radius } => {
                if !valid_pos(radius) {
                    return Err(IoError::InvalidShape(
                        "sphere radius must be finite and > 0".into(),
                    ));
                }
            }
            Self::Cylinder {
                radius,
                half_height,
            } => {
                if !valid_pos(radius) || !valid_pos(half_height) {
                    return Err(IoError::InvalidShape(
                        "cylinder radius and half_height must be finite and > 0".into(),
                    ));
                }
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                if !valid_pos(radius) || !valid_nonneg(half_height) {
                    return Err(IoError::InvalidShape(
                        "capsule radius must be > 0 and half_height >= 0".into(),
                    ));
                }
            }
            Self::SegmentCapsule { a, b, radius } => {
                if a.iter().any(|v| !v.is_finite())
                    || b.iter().any(|v| !v.is_finite())
                    || !valid_pos(radius)
                {
                    return Err(IoError::InvalidShape(
                        "segment_capsule endpoints must be finite and radius > 0".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Converts to the canonical core [`PrimitiveShape`] (all variants are Z-up).
    pub fn to_primitive(&self) -> PrimitiveShape {
        match *self {
            Self::Box { half_extents } => PrimitiveShape::Box { half_extents },
            Self::Sphere { radius } => PrimitiveShape::Sphere { radius },
            Self::Cylinder {
                radius,
                half_height,
            } => PrimitiveShape::CylinderZ {
                radius,
                half_height,
            },
            Self::Capsule {
                radius,
                half_height,
            } => PrimitiveShape::CapsuleZ {
                radius,
                half_height,
            },
            Self::SegmentCapsule { a, b, radius } => {
                PrimitiveShape::SegmentCapsule { a, b, radius }
            }
        }
    }

    /// Converts from the canonical core [`PrimitiveShape`].
    pub fn from_primitive(p: PrimitiveShape) -> Self {
        match p {
            PrimitiveShape::Box { half_extents } => Self::Box { half_extents },
            PrimitiveShape::Sphere { radius } => Self::Sphere { radius },
            PrimitiveShape::CylinderZ {
                radius,
                half_height,
            } => Self::Cylinder {
                radius,
                half_height,
            },
            PrimitiveShape::CapsuleZ {
                radius,
                half_height,
            } => Self::Capsule {
                radius,
                half_height,
            },
            PrimitiveShape::SegmentCapsule { a, b, radius } => {
                Self::SegmentCapsule { a, b, radius }
            }
        }
    }

    /// Converts this shape into `(local_offset_pose, parry3d SharedShape)`.
    pub fn to_parry_shape_and_pose(&self) -> Result<(Isometry3<f64>, SharedShape), IoError> {
        self.validate()?;
        Ok(self.to_primitive().to_parry_shape_and_pose())
    }
}

/// A [`ShapeSpec`] placed at a local pose (used for compound tool payloads).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PosedShapeSpec {
    /// Pose of the primitive relative to the owning frame.
    #[serde(default)]
    pub pose: PoseSpec,
    /// Collision primitive geometry.
    pub shape: ShapeSpec,
}
