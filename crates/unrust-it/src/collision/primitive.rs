//! Canonical Z-up collision primitive definitions shared by URDF parsing, declarative
//! `unrust-it-io` world files, and the Studio visualizer.
//!
//! `parry3d::shape::Cylinder` is aligned with its local **+Y** axis whereas URDF, `WorldSpec`,
//! and Studio primitives are **+Z** aligned. Centralizing the `+π/2` X-rotation here removes the
//! duplicated conversion previously hand-written in each crate (Consolidation Matrix row
//! "Primitive Geometry & Sphere Decomposition").

use super::LinkGeometry;
use nalgebra::{Isometry3, Point3, Vector3};
use parry3d::shape::{Ball, Capsule, Cuboid, Cylinder, SharedShape};
use std::f64::consts::FRAC_PI_2;

/// A Z-up analytic collision primitive centered at its local origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PrimitiveShape {
    /// Sphere of the given radius.
    Sphere {
        /// Radius (m).
        radius: f64,
    },
    /// Axis-aligned box with half-extents `[hx, hy, hz]`.
    Box {
        /// Half-extents along X, Y, Z (m).
        half_extents: [f64; 3],
    },
    /// Right circular cylinder aligned with local +Z.
    CylinderZ {
        /// Radius (m).
        radius: f64,
        /// Half-height along +Z (m).
        half_height: f64,
    },
    /// Capsule whose shaft is aligned with local +Z.
    CapsuleZ {
        /// Hemisphere radius (m).
        radius: f64,
        /// Half-length of the cylindrical shaft along +Z (m).
        half_height: f64,
    },
    /// Capsule between two arbitrary local endpoints.
    SegmentCapsule {
        /// First endpoint (m).
        a: [f64; 3],
        /// Second endpoint (m).
        b: [f64; 3],
        /// Radius (m).
        radius: f64,
    },
}

impl PrimitiveShape {
    /// Returns `true` when all dimensions are finite and strictly positive (capsule shafts and
    /// segment endpoints may be zero-length).
    pub fn is_valid(&self) -> bool {
        let pos = |v: f64| v.is_finite() && v > 0.0;
        let nonneg = |v: f64| v.is_finite() && v >= 0.0;
        match *self {
            Self::Sphere { radius } => pos(radius),
            Self::Box { half_extents } => half_extents.iter().all(|&v| pos(v)),
            Self::CylinderZ {
                radius,
                half_height,
            } => pos(radius) && pos(half_height),
            Self::CapsuleZ {
                radius,
                half_height,
            } => pos(radius) && nonneg(half_height),
            Self::SegmentCapsule { a, b, radius } => {
                a.iter().chain(b.iter()).all(|v| v.is_finite()) && pos(radius)
            }
        }
    }

    /// Converts to a `(shape_offset, SharedShape)` pair, where `shape_offset` re-aligns the
    /// underlying `parry3d` shape to the Z-up convention (identity for all but cylinders).
    pub fn to_parry_shape_and_pose(&self) -> (Isometry3<f64>, SharedShape) {
        match *self {
            Self::Sphere { radius } => (Isometry3::identity(), SharedShape::new(Ball::new(radius))),
            Self::Box { half_extents } => (
                Isometry3::identity(),
                SharedShape::new(Cuboid::new(Vector3::from(half_extents).into())),
            ),
            Self::CylinderZ {
                radius,
                half_height,
            } => (
                Isometry3::rotation(Vector3::x() * FRAC_PI_2),
                SharedShape::new(Cylinder::new(half_height, radius)),
            ),
            Self::CapsuleZ {
                radius,
                half_height,
            } => (
                Isometry3::identity(),
                SharedShape::new(Capsule::new_z(half_height, radius)),
            ),
            Self::SegmentCapsule { a, b, radius } => (
                Isometry3::identity(),
                SharedShape::new(Capsule::new(
                    Point3::from(a).into(),
                    Point3::from(b).into(),
                    radius,
                )),
            ),
        }
    }

    /// Returns the posed `parry3d` shape placed at `local_pose` (Z-up correction applied).
    pub fn posed_shape(&self, local_pose: &Isometry3<f64>) -> (Isometry3<f64>, SharedShape) {
        let (offset, shape) = self.to_parry_shape_and_pose();
        (local_pose * offset, shape)
    }
}

impl LinkGeometry {
    /// Builds link geometry (Tier-1 spheres + capsule, Tier-2 convex shape) from a single
    /// Z-up [`PrimitiveShape`] placed at `local_pose`.
    pub fn from_primitive(local_pose: Isometry3<f64>, primitive: PrimitiveShape) -> Self {
        let (pose, shape) = primitive.posed_shape(&local_pose);
        Self::from_shape(pose, shape)
    }

    /// Builds compound link geometry from multiple posed Z-up primitives.
    pub fn from_primitives<I>(primitives: I) -> Self
    where
        I: IntoIterator<Item = (Isometry3<f64>, PrimitiveShape)>,
    {
        Self::from_convex_shapes(
            primitives
                .into_iter()
                .map(|(pose, prim)| prim.posed_shape(&pose))
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cylinder_z_is_aligned_with_local_z() {
        let geom = LinkGeometry::from_primitive(
            Isometry3::identity(),
            PrimitiveShape::CylinderZ {
                radius: 0.05,
                half_height: 0.3,
            },
        );
        let he = geom.local_aabb.half_extents();
        assert!((he.z - 0.3).abs() < 1e-9, "half-height must lie along Z");
        assert!((he.x - 0.05).abs() < 1e-9 && (he.y - 0.05).abs() < 1e-9);
    }

    #[test]
    fn validity_checks() {
        assert!(PrimitiveShape::CapsuleZ {
            radius: 0.1,
            half_height: 0.0
        }
        .is_valid());
        assert!(!PrimitiveShape::Sphere { radius: f64::NAN }.is_valid());
        assert!(!PrimitiveShape::Box {
            half_extents: [0.1, 0.0, 0.1]
        }
        .is_valid());
    }
}
