//! Exact `f64` sensor intrinsics and distortion models for Cameras (Pinhole,
//! Brown-Conrady, Kannala-Brandt), 2D/3D LiDAR beam tables, and mmWave Radar.

use crate::error::PerceptionError;
use nalgebra::{Point3, UnitVector3, Vector3};
#[cfg(feature = "io")]
use serde::{Deserialize, Serialize};
use std::f64::consts::FRAC_PI_2;

#[cfg(feature = "io")]
fn default_depth_scale() -> f64 {
    0.001
}

#[cfg(feature = "io")]
fn default_min_range() -> f64 {
    0.1
}

#[cfg(feature = "io")]
fn default_max_range() -> f64 {
    6.0
}

#[cfg(feature = "io")]
fn default_noise_std() -> f64 {
    0.005
}

/// Camera lens distortion model.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "io", serde(tag = "kind", rename_all = "snake_case"))]
pub enum CameraModel {
    /// Ideal distortion-free pinhole projection.
    #[default]
    Pinhole,
    /// OpenCV / ROS `plumb_bob` radial-tangential Brown-Conrady distortion.
    BrownConrady {
        /// Radial coefficient $k_1$.
        k1: f64,
        /// Radial coefficient $k_2$.
        k2: f64,
        /// Tangential coefficient $p_1$.
        p1: f64,
        /// Tangential coefficient $p_2$.
        p2: f64,
        /// Radial coefficient $k_3$.
        #[cfg_attr(feature = "io", serde(default))]
        k3: f64,
    },
    /// Equidistant fisheye Kannala-Brandt distortion ($\theta_d = \theta(1 + k_1\theta^2 + k_2\theta^4 + k_3\theta^6 + k_4\theta^8)$).
    KannalaBrandt {
        /// Fisheye coefficient $k_1$.
        k1: f64,
        /// Fisheye coefficient $k_2$.
        k2: f64,
        /// Fisheye coefficient $k_3$.
        k3: f64,
        /// Fisheye coefficient $k_4$.
        k4: f64,
    },
}

/// Monocular / RGB-D camera intrinsics in standard optical coordinates (`+Z` forward, `+X` right, `+Y` down).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
pub struct CameraIntrinsics {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Horizontal focal length in pixels.
    pub fx: f64,
    /// Vertical focal length in pixels.
    pub fy: f64,
    /// Principal point X coordinate in pixels.
    pub cx: f64,
    /// Principal point Y coordinate in pixels.
    pub cy: f64,
    /// Scale converting raw depth integers (`u16`) to meters (default `0.001` = 1 mm/LSB).
    #[cfg_attr(feature = "io", serde(default = "default_depth_scale"))]
    pub depth_scale: f64,
    /// Minimum valid depth range in meters.
    #[cfg_attr(feature = "io", serde(default = "default_min_range"))]
    pub min_range_m: f64,
    /// Maximum valid depth range in meters.
    #[cfg_attr(feature = "io", serde(default = "default_max_range"))]
    pub max_range_m: f64,
    /// Nominal 1-sigma depth measurement noise in meters.
    #[cfg_attr(feature = "io", serde(default = "default_noise_std"))]
    pub depth_noise_std_m: f64,
    /// Lens distortion model.
    #[cfg_attr(feature = "io", serde(default))]
    pub model: CameraModel,
}

impl CameraIntrinsics {
    /// Validates positive image dimensions, finite focal lengths, valid depth range, and finite distortion coefficients.
    pub fn validate(&self) -> Result<(), PerceptionError> {
        if self.width == 0 || self.height == 0 {
            return Err(PerceptionError::InvalidCalibration(
                "camera width and height must be > 0".into(),
            ));
        }
        if !(self.fx.is_finite() && self.fx > 0.0 && self.fy.is_finite() && self.fy > 0.0) {
            return Err(PerceptionError::InvalidCalibration(
                "camera fx and fy must be finite and > 0".into(),
            ));
        }
        if !(self.cx.is_finite() && self.cy.is_finite()) {
            return Err(PerceptionError::InvalidCalibration(
                "camera cx and cy must be finite".into(),
            ));
        }
        if !(self.depth_scale.is_finite() && self.depth_scale > 0.0) {
            return Err(PerceptionError::InvalidCalibration(
                "camera depth_scale must be finite and > 0".into(),
            ));
        }
        if !(self.min_range_m.is_finite()
            && self.max_range_m.is_finite()
            && self.min_range_m >= 0.0
            && self.max_range_m > self.min_range_m)
        {
            return Err(PerceptionError::InvalidCalibration(
                "camera min_range_m/max_range_m must satisfy 0 <= min < max".into(),
            ));
        }
        if !(self.depth_noise_std_m.is_finite() && self.depth_noise_std_m >= 0.0) {
            return Err(PerceptionError::InvalidCalibration(
                "camera depth_noise_std_m must be finite and >= 0".into(),
            ));
        }
        match self.model {
            CameraModel::Pinhole => {}
            CameraModel::BrownConrady { k1, k2, p1, p2, k3 } => {
                if [k1, k2, p1, p2, k3].iter().any(|v| !v.is_finite()) {
                    return Err(PerceptionError::InvalidCalibration(
                        "Brown-Conrady coefficients must be finite".into(),
                    ));
                }
            }
            CameraModel::KannalaBrandt { k1, k2, k3, k4 } => {
                if [k1, k2, k3, k4].iter().any(|v| !v.is_finite()) {
                    return Err(PerceptionError::InvalidCalibration(
                        "Kannala-Brandt coefficients must be finite".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Projects a 3D point `p_cam` in the camera optical frame (`p_cam.z > 0`) to pixel `(u, v)`.
    pub fn project(&self, p_cam: &Point3<f64>) -> Option<[f64; 2]> {
        if !(p_cam.z.is_finite() && p_cam.z > 1e-12) {
            return None;
        }
        let xn = p_cam.x / p_cam.z;
        let yn = p_cam.y / p_cam.z;
        let (xd, yd) = match self.model {
            CameraModel::Pinhole => (xn, yn),
            CameraModel::BrownConrady { k1, k2, p1, p2, k3 } => {
                let r2 = xn * xn + yn * yn;
                let r4 = r2 * r2;
                let r6 = r4 * r2;
                let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
                let xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn);
                let yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn;
                (xd, yd)
            }
            CameraModel::KannalaBrandt { k1, k2, k3, k4 } => {
                let r = (xn * xn + yn * yn).sqrt();
                if r < 1e-12 {
                    (xn, yn)
                } else {
                    let theta = r.atan();
                    let t2 = theta * theta;
                    let t4 = t2 * t2;
                    let t6 = t4 * t2;
                    let t8 = t4 * t4;
                    let theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
                    let scale = theta_d / r;
                    (xn * scale, yn * scale)
                }
            }
        };
        let u = self.fx * xd + self.cx;
        let v = self.fy * yd + self.cy;
        if u.is_finite() && v.is_finite() {
            Some([u, v])
        } else {
            None
        }
    }

    /// Undistorts pixel `(u, v)` into the normalized Z=1 optical ray `[x_n, y_n, 1.0]` such that
    /// multiplying by metric Z-depth recovers `p_cam = z * ray`.
    pub fn unproject_ray(&self, u: f64, v: f64) -> Option<Vector3<f64>> {
        if !(u.is_finite() && v.is_finite() && self.fx > 0.0 && self.fy > 0.0) {
            return None;
        }
        let xd = (u - self.cx) / self.fx;
        let yd = (v - self.cy) / self.fy;

        let (xn, yn) = match self.model {
            CameraModel::Pinhole => (xd, yd),
            CameraModel::BrownConrady { k1, k2, p1, p2, k3 } => {
                // Invert radial-tangential distortion via exact 2x2 Newton-Raphson iterations.
                let mut x = xd;
                let mut y = yd;
                for _ in 0..20 {
                    let r2 = x * x + y * y;
                    let r4 = r2 * r2;
                    let r6 = r4 * r2;
                    let radial = 1.0 + k1 * r2 + k2 * r4 + k3 * r6;
                    let drad_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r4;

                    let fx_val = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x) - xd;
                    let fy_val = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y - yd;

                    if fx_val.abs().max(fy_val.abs()) < 1e-13 {
                        break;
                    }

                    let j00 = radial + 2.0 * x * x * drad_dr2 + 2.0 * p1 * y + 6.0 * p2 * x;
                    let j01 = 2.0 * x * y * drad_dr2 + 2.0 * p1 * x + 2.0 * p2 * y;
                    let j10 = j01;
                    let j11 = radial + 2.0 * y * y * drad_dr2 + 6.0 * p1 * y + 2.0 * p2 * x;

                    let det = j00 * j11 - j01 * j10;
                    if det.abs() < 1e-15 || !det.is_finite() {
                        return None;
                    }
                    let dx = (j11 * fx_val - j01 * fy_val) / det;
                    let dy = (-j10 * fx_val + j00 * fy_val) / det;
                    x -= dx;
                    y -= dy;
                    if !(x.is_finite() && y.is_finite()) {
                        return None;
                    }
                }
                (x, y)
            }
            CameraModel::KannalaBrandt { k1, k2, k3, k4 } => {
                let rd = (xd * xd + yd * yd).sqrt();
                if rd < 1e-12 {
                    (xd, yd)
                } else {
                    let mut theta = rd.min(FRAC_PI_2 - 1e-4);
                    for _ in 0..20 {
                        let t2 = theta * theta;
                        let t4 = t2 * t2;
                        let t6 = t4 * t2;
                        let t8 = t4 * t4;
                        let f = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8) - rd;
                        if f.abs() < 1e-13 {
                            break;
                        }
                        let df =
                            1.0 + 3.0 * k1 * t2 + 5.0 * k2 * t4 + 7.0 * k3 * t6 + 9.0 * k4 * t8;
                        if df.abs() < 1e-12 || !df.is_finite() {
                            return None;
                        }
                        theta -= f / df;
                        if !(theta.is_finite() && (0.0..FRAC_PI_2 - 1e-6).contains(&theta)) {
                            return None;
                        }
                    }
                    let r = theta.tan();
                    let scale = r / rd;
                    (xd * scale, yd * scale)
                }
            }
        };

        if xn.is_finite() && yn.is_finite() {
            Some(Vector3::new(xn, yn, 1.0))
        } else {
            None
        }
    }

    /// Undistorts pixel `(u, v)` into a unit-length 3D direction ray.
    pub fn unproject_unit_ray(&self, u: f64, v: f64) -> Option<UnitVector3<f64>> {
        let ray = self.unproject_ray(u, v)?;
        UnitVector3::try_new(ray, 1e-12)
    }
}

/// 2D or 3D spinning / solid-state LiDAR beam geometry intrinsics.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
pub struct LidarIntrinsics {
    /// Minimum horizontal scan azimuth in radians (e.g. `-PI`).
    pub azimuth_min_rad: f64,
    /// Maximum horizontal scan azimuth in radians (e.g. `+PI`).
    pub azimuth_max_rad: f64,
    /// Number of horizontal azimuth steps per full scan sweep.
    pub azimuth_steps: u32,
    /// Minimum valid return range in meters.
    #[cfg_attr(feature = "io", serde(default = "default_min_range"))]
    pub min_range_m: f64,
    /// Maximum valid return range in meters.
    #[cfg_attr(feature = "io", serde(default = "default_max_range"))]
    pub max_range_m: f64,
    /// Nominal 1-sigma range noise in meters.
    #[cfg_attr(feature = "io", serde(default = "default_noise_std"))]
    pub range_noise_std_m: f64,
    /// Vertical elevation angle in radians for each laser ring (length 1 for 2D LiDAR).
    pub beam_elevations_rad: Vec<f64>,
}

impl LidarIntrinsics {
    /// Validates LiDAR beam table and scan bounds.
    pub fn validate(&self) -> Result<(), PerceptionError> {
        if self.azimuth_steps == 0 {
            return Err(PerceptionError::InvalidCalibration(
                "LiDAR azimuth_steps must be > 0".into(),
            ));
        }
        if self.beam_elevations_rad.is_empty()
            || self.beam_elevations_rad.iter().any(|v| !v.is_finite())
        {
            return Err(PerceptionError::InvalidCalibration(
                "LiDAR beam_elevations_rad must be non-empty and finite".into(),
            ));
        }
        if !(self.azimuth_min_rad.is_finite()
            && self.azimuth_max_rad.is_finite()
            && self.azimuth_max_rad >= self.azimuth_min_rad)
        {
            return Err(PerceptionError::InvalidCalibration(
                "LiDAR azimuth bounds must be finite and max >= min".into(),
            ));
        }
        if !(self.min_range_m.is_finite()
            && self.max_range_m.is_finite()
            && self.min_range_m >= 0.0
            && self.max_range_m > self.min_range_m)
        {
            return Err(PerceptionError::InvalidCalibration(
                "LiDAR range bounds must satisfy 0 <= min < max".into(),
            ));
        }
        if !(self.range_noise_std_m.is_finite() && self.range_noise_std_m >= 0.0) {
            return Err(PerceptionError::InvalidCalibration(
                "LiDAR range_noise_std_m must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }

    /// Number of vertical rings/channels.
    #[inline]
    pub fn ring_count(&self) -> usize {
        self.beam_elevations_rad.len()
    }

    /// Azimuth angle in radians for horizontal column `az_idx`.
    pub fn azimuth_at(&self, az_idx: usize) -> f64 {
        if self.azimuth_steps <= 1 {
            return self.azimuth_min_rad;
        }
        let frac = (az_idx as f64) / ((self.azimuth_steps - 1) as f64);
        self.azimuth_min_rad + frac * (self.azimuth_max_rad - self.azimuth_min_rad)
    }

    /// Unit beam direction `[cos(el)*cos(az), cos(el)*sin(az), sin(el)]` in sensor coordinates.
    pub fn beam_direction(&self, ring: usize, azimuth_rad: f64) -> Option<UnitVector3<f64>> {
        let el = *self.beam_elevations_rad.get(ring)?;
        let cos_el = el.cos();
        let dir = Vector3::new(
            cos_el * azimuth_rad.cos(),
            cos_el * azimuth_rad.sin(),
            el.sin(),
        );
        UnitVector3::try_new(dir, 1e-12)
    }
}

/// mmWave Radar field-of-view and Doppler velocity intrinsics.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
pub struct RadarIntrinsics {
    /// Total horizontal azimuth field of view in radians (symmetric `±azimuth_fov_rad/2`).
    pub azimuth_fov_rad: f64,
    /// Total vertical elevation field of view in radians (symmetric `±elevation_fov_rad/2`).
    pub elevation_fov_rad: f64,
    /// Minimum detection range in meters.
    #[cfg_attr(feature = "io", serde(default = "default_min_range"))]
    pub min_range_m: f64,
    /// Maximum detection range in meters.
    #[cfg_attr(feature = "io", serde(default = "default_max_range"))]
    pub max_range_m: f64,
    /// Nominal 1-sigma range noise in meters.
    #[cfg_attr(feature = "io", serde(default = "default_noise_std"))]
    pub range_noise_std_m: f64,
    /// Radial Doppler velocity bin resolution in m/s.
    pub doppler_resolution_mps: f64,
    /// Maximum unambiguous radial velocity magnitude in m/s.
    pub max_unambiguous_velocity_mps: f64,
}

impl RadarIntrinsics {
    /// Validates radar FOV, range, and Doppler parameters.
    pub fn validate(&self) -> Result<(), PerceptionError> {
        if !(self.azimuth_fov_rad.is_finite()
            && self.azimuth_fov_rad > 0.0
            && self.elevation_fov_rad.is_finite()
            && self.elevation_fov_rad > 0.0)
        {
            return Err(PerceptionError::InvalidCalibration(
                "Radar azimuth_fov_rad and elevation_fov_rad must be finite and > 0".into(),
            ));
        }
        if !(self.min_range_m.is_finite()
            && self.max_range_m.is_finite()
            && self.min_range_m >= 0.0
            && self.max_range_m > self.min_range_m)
        {
            return Err(PerceptionError::InvalidCalibration(
                "Radar range bounds must satisfy 0 <= min < max".into(),
            ));
        }
        if !(self.doppler_resolution_mps.is_finite()
            && self.doppler_resolution_mps > 0.0
            && self.max_unambiguous_velocity_mps.is_finite()
            && self.max_unambiguous_velocity_mps > 0.0)
        {
            return Err(PerceptionError::InvalidCalibration(
                "Radar Doppler resolution and max unambiguous velocity must be finite and > 0"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Checks whether a spherical detection `(range_m, azimuth_rad, elevation_rad)` lies inside the radar FOV.
    pub fn in_fov(&self, range_m: f64, azimuth_rad: f64, elevation_rad: f64) -> bool {
        range_m >= self.min_range_m
            && range_m <= self.max_range_m
            && azimuth_rad.abs() <= 0.5 * self.azimuth_fov_rad
            && elevation_rad.abs() <= 0.5 * self.elevation_fov_rad
    }

    /// Converts spherical radar coordinates `(range_m, azimuth_rad, elevation_rad)` into a 3D point
    /// in sensor frame (`+X` forward, `+Y` left, `+Z` up).
    pub fn spherical_to_cartesian(
        range_m: f64,
        azimuth_rad: f64,
        elevation_rad: f64,
    ) -> Point3<f64> {
        let cos_el = elevation_rad.cos();
        Point3::new(
            range_m * cos_el * azimuth_rad.cos(),
            range_m * cos_el * azimuth_rad.sin(),
            range_m * elevation_rad.sin(),
        )
    }
}

/// Tagged union of supported sensor intrinsic models.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "io", serde(tag = "kind", rename_all = "snake_case"))]
pub enum SensorIntrinsics {
    /// RGB-D / monocular camera.
    Camera(CameraIntrinsics),
    /// 2D or 3D LiDAR scanner.
    Lidar(LidarIntrinsics),
    /// mmWave Doppler radar.
    Radar(RadarIntrinsics),
}

impl SensorIntrinsics {
    /// Validates the underlying intrinsic parameters.
    pub fn validate(&self) -> Result<(), PerceptionError> {
        match self {
            Self::Camera(c) => c.validate(),
            Self::Lidar(l) => l.validate(),
            Self::Radar(r) => r.validate(),
        }
    }
}
