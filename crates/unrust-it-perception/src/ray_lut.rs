//! Load-time precomputed Structure-of-Arrays (SoA) `f32x8` SIMD ray lookup table (`RayLutF32`).
//!
//! Eliminates per-pixel lens undistortion trigonometry in 30 Hz depth-projection hot paths:
//! projecting 8 depth pixels reduces to 3 `wide::f32x8` multiplies.

use crate::error::PerceptionError;
use crate::intrinsics::{CameraIntrinsics, LidarIntrinsics};
use wide::f32x8;

/// Precomputed SoA ray table padded to a multiple of 8 lanes for branchless `wide::f32x8` SIMD.
#[derive(Debug, Clone)]
pub struct RayLutF32 {
    /// Logical grid width (image columns or LiDAR azimuth steps).
    pub width: usize,
    /// Logical grid height (image rows or LiDAR vertical rings).
    pub height: usize,
    /// Pixel decimation stride used when building this LUT (`1` if full-resolution or LiDAR).
    pub stride: usize,
    /// Logical number of rays (`width * height`).
    pub len: usize,
    /// Padded array length (`len.next_multiple_of(8)`).
    pub padded_len: usize,
    /// X ray components (`len == padded_len`).
    pub dir_x: Vec<f32>,
    /// Y ray components (`len == padded_len`).
    pub dir_y: Vec<f32>,
    /// Z ray components (`len == padded_len`).
    pub dir_z: Vec<f32>,
    /// Per-ray validity mask (`1` = valid, `0` = invalid or SIMD padding; `len == padded_len`).
    pub valid: Vec<u8>,
    /// `true` for Z-depth camera rays (`[x_n, y_n, 1.0]`, so `p = z * ray`);
    /// `false` for unit range rays (`|ray| == 1`, so `p = range * ray`).
    pub is_z_depth_ray: bool,
}

impl RayLutF32 {
    /// Precomputes a full-resolution camera Z-depth ray table from `intrinsics`.
    pub fn from_camera(intrinsics: &CameraIntrinsics) -> Result<Self, PerceptionError> {
        Self::from_camera_decimated(intrinsics, 1)
    }

    /// Precomputes a decimated camera Z-depth ray table sampling every `stride` pixels in X and Y.
    pub fn from_camera_decimated(
        intrinsics: &CameraIntrinsics,
        stride: usize,
    ) -> Result<Self, PerceptionError> {
        intrinsics.validate()?;
        if stride == 0 {
            return Err(PerceptionError::InvalidCalibration(
                "camera decimation stride must be >= 1".into(),
            ));
        }

        let width = (intrinsics.width as usize).div_ceil(stride);
        let height = (intrinsics.height as usize).div_ceil(stride);
        let len = width * height;
        let padded_len = len.next_multiple_of(8);

        let mut dir_x = vec![0.0_f32; padded_len];
        let mut dir_y = vec![0.0_f32; padded_len];
        let mut dir_z = vec![0.0_f32; padded_len];
        let mut valid = vec![0_u8; padded_len];

        for row in 0..height {
            let v = (row * stride) as f64;
            for col in 0..width {
                let u = (col * stride) as f64;
                let idx = row * width + col;
                if let Some(ray) = intrinsics.unproject_ray(u, v) {
                    dir_x[idx] = ray.x as f32;
                    dir_y[idx] = ray.y as f32;
                    dir_z[idx] = ray.z as f32;
                    valid[idx] = 1;
                }
            }
        }

        Ok(Self {
            width,
            height,
            stride,
            len,
            padded_len,
            dir_x,
            dir_y,
            dir_z,
            valid,
            is_z_depth_ray: true,
        })
    }

    /// Precomputes unit beam direction vectors for a 2D/3D LiDAR (`ring` outer, `azimuth` inner).
    pub fn from_lidar(intrinsics: &LidarIntrinsics) -> Result<Self, PerceptionError> {
        intrinsics.validate()?;
        let width = intrinsics.azimuth_steps as usize;
        let height = intrinsics.ring_count();
        let len = width * height;
        let padded_len = len.next_multiple_of(8);

        let mut dir_x = vec![0.0_f32; padded_len];
        let mut dir_y = vec![0.0_f32; padded_len];
        let mut dir_z = vec![0.0_f32; padded_len];
        let mut valid = vec![0_u8; padded_len];

        for ring in 0..height {
            for col in 0..width {
                let az = intrinsics.azimuth_at(col);
                let idx = ring * width + col;
                if let Some(dir) = intrinsics.beam_direction(ring, az) {
                    dir_x[idx] = dir.x as f32;
                    dir_y[idx] = dir.y as f32;
                    dir_z[idx] = dir.z as f32;
                    valid[idx] = 1;
                }
            }
        }

        Ok(Self {
            width,
            height,
            stride: 1,
            len,
            padded_len,
            dir_x,
            dir_y,
            dir_z,
            valid,
            is_z_depth_ray: false,
        })
    }

    /// Scalar zero-allocation projection of a single depth/range measurement at flat index `idx`.
    #[inline]
    pub fn project_scalar(&self, idx: usize, depth_or_range_m: f32) -> Option<[f32; 3]> {
        if idx >= self.len || self.valid[idx] == 0 || !depth_or_range_m.is_finite() {
            return None;
        }
        Some([
            depth_or_range_m * self.dir_x[idx],
            depth_or_range_m * self.dir_y[idx],
            depth_or_range_m * self.dir_z[idx],
        ])
    }

    /// Branchless `wide::f32x8` projection of 8 contiguous depth/range samples starting at `chunk_start`.
    ///
    /// Caller must ensure `chunk_start + 8 <= self.padded_len`.
    #[inline]
    pub fn project_f32x8(&self, chunk_start: usize, depths: f32x8) -> (f32x8, f32x8, f32x8) {
        debug_assert!(chunk_start + 8 <= self.padded_len);
        let rx = f32x8::new([
            self.dir_x[chunk_start],
            self.dir_x[chunk_start + 1],
            self.dir_x[chunk_start + 2],
            self.dir_x[chunk_start + 3],
            self.dir_x[chunk_start + 4],
            self.dir_x[chunk_start + 5],
            self.dir_x[chunk_start + 6],
            self.dir_x[chunk_start + 7],
        ]);
        let ry = f32x8::new([
            self.dir_y[chunk_start],
            self.dir_y[chunk_start + 1],
            self.dir_y[chunk_start + 2],
            self.dir_y[chunk_start + 3],
            self.dir_y[chunk_start + 4],
            self.dir_y[chunk_start + 5],
            self.dir_y[chunk_start + 6],
            self.dir_y[chunk_start + 7],
        ]);
        let rz = f32x8::new([
            self.dir_z[chunk_start],
            self.dir_z[chunk_start + 1],
            self.dir_z[chunk_start + 2],
            self.dir_z[chunk_start + 3],
            self.dir_z[chunk_start + 4],
            self.dir_z[chunk_start + 5],
            self.dir_z[chunk_start + 6],
            self.dir_z[chunk_start + 7],
        ]);
        (depths * rx, depths * ry, depths * rz)
    }
}
