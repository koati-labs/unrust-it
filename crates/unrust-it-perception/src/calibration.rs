//! Sensor calibration bundles (`CalibrationBundle`) supporting TOML, JSON, and
//! OpenCV/ROS XML parsing, plus automatic Eye-to-Hand and Eye-in-Hand mounting
//! into [`unrust_it::MultiRobotModel`].

use crate::error::PerceptionError;
use crate::intrinsics::SensorIntrinsics;
#[cfg(feature = "io")]
use crate::intrinsics::{CameraIntrinsics, CameraModel};
use crate::ray_lut::RayLutF32;
use nalgebra::{DMatrix, Isometry3, Translation3, UnitQuaternion, Vector3};
#[cfg(feature = "io")]
use nalgebra::{Matrix3, Rotation3};
#[cfg(feature = "io")]
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
#[cfg(feature = "io")]
use std::path::Path;
use unrust_it::{FrameId, LinkId, MultiRobotModel, TransformBuffer};

/// Current supported schema version for [`CalibrationBundle`] files.
pub const CALIBRATION_SCHEMA_VERSION: u32 = 1;

#[cfg(feature = "io")]
fn default_schema_version() -> u32 {
    CALIBRATION_SCHEMA_VERSION
}

/// Serializable SE(3) sensor extrinsic pose (`xyz` in meters, `rpy` in radians).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
pub struct SensorPoseSpec {
    /// Translation `[x, y, z]` in meters.
    #[cfg_attr(feature = "io", serde(default))]
    pub xyz: [f64; 3],
    /// Intrinsic ZYX / extrinsic XYZ Euler rotation `[roll, pitch, yaw]` in radians.
    #[cfg_attr(feature = "io", serde(default))]
    pub rpy: [f64; 3],
}

impl SensorPoseSpec {
    /// Identity sensor extrinsic pose.
    pub const IDENTITY: Self = Self {
        xyz: [0.0, 0.0, 0.0],
        rpy: [0.0, 0.0, 0.0],
    };

    /// Creates a pose from translation `xyz` and Euler `rpy`.
    pub const fn from_xyz_rpy(xyz: [f64; 3], rpy: [f64; 3]) -> Self {
        Self { xyz, rpy }
    }

    /// Converts an `Isometry3<f64>` into [`SensorPoseSpec`].
    pub fn from_isometry(iso: &Isometry3<f64>) -> Self {
        let (r, p, y) = iso.rotation.euler_angles();
        Self {
            xyz: [iso.translation.x, iso.translation.y, iso.translation.z],
            rpy: [r, p, y],
        }
    }

    /// Validates all coordinates are finite.
    pub fn validate(&self, context: &str) -> Result<(), PerceptionError> {
        if self.xyz.iter().any(|v| !v.is_finite()) || self.rpy.iter().any(|v| !v.is_finite()) {
            return Err(PerceptionError::InvalidCalibration(format!(
                "non-finite extrinsic pose in `{context}`"
            )));
        }
        Ok(())
    }

    /// Converts this pose to `nalgebra::Isometry3<f64>`.
    pub fn to_isometry(&self) -> Isometry3<f64> {
        Isometry3::from_parts(
            Translation3::new(self.xyz[0], self.xyz[1], self.xyz[2]),
            UnitQuaternion::from_euler_angles(self.rpy[0], self.rpy[1], self.rpy[2]),
        )
    }
}

/// How a calibrated sensor is physically mounted in the workcell.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "io", serde(tag = "kind", rename_all = "snake_case"))]
pub enum SensorMount {
    /// World-fixed or fixture-fixed mounting (static relative to `world`).
    EyeToHand {
        /// Optional parent frame name in `MultiRobotModel::frame_graph()` (defaults to `"world"`).
        #[cfg_attr(
            feature = "io",
            serde(default, skip_serializing_if = "Option::is_none")
        )]
        parent_frame: Option<String>,
    },
    /// Moving link-attached mounting (e.g., camera or radar mounted on a robot flange/wrist).
    EyeInHand {
        /// Full link name in `MultiRobotModel` to which this sensor is rigidly attached.
        link_name: String,
    },
}

/// Complete calibration record for one physical sensor.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
pub struct SensorCalibration {
    /// Unique stable sensor identifier (e.g. `"wrist_rgbd"`, `"cell_lidar_0"`).
    pub id: String,
    /// Optional human-readable display name (defaults to `id`).
    #[cfg_attr(feature = "io", serde(default))]
    pub label: String,
    /// Coordinate frame name registered in `MultiRobotModel::frame_graph()` (defaults to `"sensor_{id}"`).
    #[cfg_attr(feature = "io", serde(default))]
    pub frame_name: String,
    /// Hardware/pipeline timestamp offset in seconds (`t_true = t_meas + dt_offset_s`).
    #[cfg_attr(feature = "io", serde(default))]
    pub dt_offset_s: f64,
    /// Eye-to-Hand or Eye-in-Hand physical mounting attachment.
    pub mount: SensorMount,
    /// Rigid extrinsic transform `parent_T_sensor`.
    #[cfg_attr(feature = "io", serde(default))]
    pub extrinsics: SensorPoseSpec,
    /// Sensor intrinsic & distortion model.
    pub intrinsics: SensorIntrinsics,
}

impl SensorCalibration {
    /// Validates sensor ID, timestamp offset, extrinsics, and intrinsics.
    pub fn validate(&self) -> Result<(), PerceptionError> {
        if self.id.trim().is_empty() {
            return Err(PerceptionError::InvalidCalibration(
                "sensor id cannot be empty".into(),
            ));
        }
        if !self.dt_offset_s.is_finite() {
            return Err(PerceptionError::InvalidCalibration(format!(
                "non-finite dt_offset_s on sensor `{}`",
                self.id
            )));
        }
        self.extrinsics.validate(&format!("sensor `{}`", self.id))?;
        self.intrinsics.validate()
    }

    #[cfg(feature = "io")]
    /// Parses a single camera calibration from an OpenCV `FileStorage` `<opencv_storage>` XML string.
    ///
    /// Supports standard `<image_width>`, `<image_height>`, `<camera_matrix>` (3×3),
    /// `<distortion_coefficients>` (4 or 5 values), optional `<distortion_model>`
    /// (`"pinhole"`, `"plumb_bob"` / `"brown_conrady"`, `"equidistant"` / `"kannala_brandt"`),
    /// optional `<depth_scale>`, `<dt_offset_s>`, and optional 4×4 `<extrinsics_matrix>`.
    pub fn from_opencv_xml_str(
        xml: &str,
        sensor_id: impl Into<String>,
        mount: SensorMount,
    ) -> Result<Self, PerceptionError> {
        let doc = roxmltree::Document::parse(xml)?;
        let root = doc.root_element();
        if root.tag_name().name() != "opencv_storage" {
            return Err(PerceptionError::OpenCvXml(format!(
                "expected `<opencv_storage>` root element, got `<{}>`",
                root.tag_name().name()
            )));
        }

        let width = parse_xml_scalar::<u32>(root, "image_width")?;
        let height = parse_xml_scalar::<u32>(root, "image_height")?;
        let (k_rows, k_cols, k_data) = parse_opencv_matrix(root, "camera_matrix")?;
        if k_rows != 3 || k_cols != 3 || k_data.len() != 9 {
            return Err(PerceptionError::OpenCvXml(
                "camera_matrix must be 3x3 (9 floats)".into(),
            ));
        }
        let fx = k_data[0];
        let cx = k_data[2];
        let fy = k_data[4];
        let cy = k_data[5];

        let model_tag = find_child_text(root, "distortion_model")
            .map(|s| s.trim().trim_matches('"').to_ascii_lowercase());

        let dist_data = match find_child(root, "distortion_coefficients") {
            Some(_) => parse_opencv_matrix(root, "distortion_coefficients")?.2,
            None => Vec::new(),
        };

        let model = match model_tag.as_deref() {
            Some("pinhole") | Some("none") => CameraModel::Pinhole,
            Some("equidistant") | Some("kannala_brandt") | Some("fisheye") => {
                if dist_data.len() < 4 {
                    return Err(PerceptionError::OpenCvXml(
                        "Kannala-Brandt/equidistant distortion requires 4 coefficients".into(),
                    ));
                }
                CameraModel::KannalaBrandt {
                    k1: dist_data[0],
                    k2: dist_data[1],
                    k3: dist_data[2],
                    k4: dist_data[3],
                }
            }
            Some("plumb_bob") | Some("brown_conrady") | Some("radtan") | None => {
                if dist_data.is_empty() || dist_data.iter().all(|&v| v == 0.0) {
                    CameraModel::Pinhole
                } else if dist_data.len() >= 4 {
                    CameraModel::BrownConrady {
                        k1: dist_data[0],
                        k2: dist_data[1],
                        p1: dist_data[2],
                        p2: dist_data[3],
                        k3: dist_data.get(4).copied().unwrap_or(0.0),
                    }
                } else {
                    return Err(PerceptionError::OpenCvXml(
                        "Brown-Conrady distortion requires at least 4 coefficients".into(),
                    ));
                }
            }
            Some(other) => {
                return Err(PerceptionError::OpenCvXml(format!(
                    "unsupported OpenCV distortion_model `{other}`"
                )));
            }
        };

        let depth_scale = find_child_text(root, "depth_scale")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.001);
        let dt_offset_s = find_child_text(root, "dt_offset_s")
            .and_then(|s| s.trim().parse::<f64>().ok())
            .unwrap_or(0.0);

        let extrinsics = if find_child(root, "extrinsics_matrix").is_some() {
            let (er, ec, ed) = parse_opencv_matrix(root, "extrinsics_matrix")?;
            if er != 4 || ec != 4 || ed.len() != 16 {
                return Err(PerceptionError::OpenCvXml(
                    "extrinsics_matrix must be 4x4 (16 floats)".into(),
                ));
            }
            let rot_mat = Matrix3::new(
                ed[0], ed[1], ed[2], ed[4], ed[5], ed[6], ed[8], ed[9], ed[10],
            );
            let rot = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix(&rot_mat));
            let iso = Isometry3::from_parts(Translation3::new(ed[3], ed[7], ed[11]), rot);
            SensorPoseSpec::from_isometry(&iso)
        } else {
            SensorPoseSpec::IDENTITY
        };

        let id = sensor_id.into();
        let cal = Self {
            frame_name: format!("sensor_{id}"),
            label: id.clone(),
            id,
            dt_offset_s,
            mount,
            extrinsics,
            intrinsics: SensorIntrinsics::Camera(CameraIntrinsics {
                width,
                height,
                fx,
                fy,
                cx,
                cy,
                depth_scale,
                min_range_m: 0.1,
                max_range_m: 6.0,
                depth_noise_std_m: 0.005,
                model,
            }),
        };
        cal.validate()?;
        Ok(cal)
    }
}

/// Multi-sensor calibration bundle supporting TOML, JSON, and OpenCV XML ingestion.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "io", derive(Serialize, Deserialize))]
pub struct CalibrationBundle {
    /// Bundle schema version (`1`).
    #[cfg_attr(feature = "io", serde(default = "default_schema_version"))]
    pub schema_version: u32,
    /// Human-readable bundle identifier.
    pub name: String,
    /// Optional notes describing the calibration run.
    #[cfg_attr(feature = "io", serde(default))]
    pub description: String,
    /// Calibrated sensors belonging to this rig or workcell.
    #[cfg_attr(feature = "io", serde(default))]
    pub sensors: Vec<SensorCalibration>,
}

impl CalibrationBundle {
    /// Creates an empty [`CalibrationBundle`] with schema version 1.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            schema_version: CALIBRATION_SCHEMA_VERSION,
            name: name.into(),
            description: String::new(),
            sensors: Vec::new(),
        }
    }

    /// Validates schema version, unique sensor IDs, and every sensor calibration entry.
    pub fn validate(&self) -> Result<(), PerceptionError> {
        if self.schema_version != CALIBRATION_SCHEMA_VERSION {
            return Err(PerceptionError::UnsupportedSchemaVersion {
                expected: CALIBRATION_SCHEMA_VERSION,
                found: self.schema_version,
            });
        }
        if self.name.trim().is_empty() {
            return Err(PerceptionError::InvalidCalibration(
                "calibration bundle name cannot be empty".into(),
            ));
        }
        let mut seen = HashSet::new();
        for s in &self.sensors {
            if !seen.insert(s.id.as_str()) {
                return Err(PerceptionError::DuplicateSensorId(s.id.clone()));
            }
            s.validate()?;
        }
        Ok(())
    }

    #[cfg(feature = "io")]
    /// Parses a [`CalibrationBundle`] from TOML.
    pub fn from_toml_str(s: &str) -> Result<Self, PerceptionError> {
        let bundle: Self = toml::from_str(s)?;
        bundle.validate()?;
        Ok(bundle)
    }

    #[cfg(feature = "io")]
    /// Serializes this [`CalibrationBundle`] to pretty TOML.
    pub fn to_toml_string(&self) -> Result<String, PerceptionError> {
        self.validate()?;
        Ok(toml::to_string_pretty(self)?)
    }

    #[cfg(feature = "io")]
    /// Parses a [`CalibrationBundle`] from JSON.
    pub fn from_json_str(s: &str) -> Result<Self, PerceptionError> {
        let bundle: Self = serde_json::from_str(s)?;
        bundle.validate()?;
        Ok(bundle)
    }

    #[cfg(feature = "io")]
    /// Serializes this [`CalibrationBundle`] to pretty JSON.
    pub fn to_json_string_pretty(&self) -> Result<String, PerceptionError> {
        self.validate()?;
        Ok(serde_json::to_string_pretty(self)?)
    }

    #[cfg(feature = "io")]
    /// Loads a [`CalibrationBundle`] from `.toml` or `.json` (or single-sensor OpenCV `.xml`).
    pub fn load_file(path: impl AsRef<Path>) -> Result<Self, PerceptionError> {
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let text =
            std::fs::read_to_string(path).map_err(|e| PerceptionError::io_with_path(path, e))?;
        match ext.as_str() {
            "toml" => Self::from_toml_str(&text),
            "json" => Self::from_json_str(&text),
            "xml" => {
                let stem = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("camera_0");
                let cal = SensorCalibration::from_opencv_xml_str(
                    &text,
                    stem,
                    SensorMount::EyeToHand { parent_frame: None },
                )?;
                let mut bundle = Self::new(stem);
                bundle.sensors.push(cal);
                Ok(bundle)
            }
            other => Err(PerceptionError::UnsupportedFormat(other.to_string())),
        }
    }

    #[cfg(feature = "io")]
    /// Saves this [`CalibrationBundle`] to `.toml` or `.json`.
    pub fn save_file(&self, path: impl AsRef<Path>) -> Result<(), PerceptionError> {
        self.validate()?;
        let path = path.as_ref();
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        let text = match ext.as_str() {
            "toml" => self.to_toml_string()?,
            "json" => self.to_json_string_pretty()?,
            other => return Err(PerceptionError::UnsupportedFormat(other.to_string())),
        };
        std::fs::write(path, text).map_err(|e| PerceptionError::io_with_path(path, e))
    }

    /// Mounts all sensors in this bundle into `model`'s [`unrust_it::FrameGraph`] and precomputes
    /// full-resolution [`RayLutF32`] tables for cameras and LiDARs.
    pub fn mount_into_model(
        &self,
        model: &mut MultiRobotModel,
    ) -> Result<MountedSensorRig, PerceptionError> {
        self.mount_into_model_with_camera_stride(model, 1)
    }

    /// Mounts all sensors into `model` using `camera_stride` pixel decimation when precomputing
    /// camera [`RayLutF32`] tables.
    pub fn mount_into_model_with_camera_stride(
        &self,
        model: &mut MultiRobotModel,
        camera_stride: usize,
    ) -> Result<MountedSensorRig, PerceptionError> {
        self.validate()?;
        let mut mounted = Vec::with_capacity(self.sensors.len());

        for s in &self.sensors {
            let (parent_frame_id, parent_link, is_eye_in_hand) = match &s.mount {
                SensorMount::EyeToHand { parent_frame } => {
                    let fid = match parent_frame {
                        Some(name) => model.frame_graph().find_by_name(name).ok_or_else(|| {
                            PerceptionError::UnknownParentFrame {
                                sensor_id: s.id.clone(),
                                frame: name.clone(),
                            }
                        })?,
                        None => FrameId::WORLD,
                    };
                    let assoc_link = model
                        .frame_graph()
                        .node(fid)
                        .and_then(|n| n.associated_link);
                    (fid, assoc_link, false)
                }
                SensorMount::EyeInHand { link_name } => {
                    let lid = model.link_by_name(link_name).ok_or_else(|| {
                        PerceptionError::UnknownParentLink {
                            sensor_id: s.id.clone(),
                            link: link_name.clone(),
                        }
                    })?;
                    let fid = model.link(lid).frame;
                    (fid, Some(lid), true)
                }
            };

            let frame_name = if s.frame_name.trim().is_empty() {
                format!("sensor_{}", s.id)
            } else {
                s.frame_name.clone()
            };
            let extrinsics = s.extrinsics.to_isometry();
            let frame_id =
                model.add_fixed_frame(frame_name.clone(), parent_frame_id, extrinsics)?;

            let ray_lut = match &s.intrinsics {
                SensorIntrinsics::Camera(cam) => {
                    Some(RayLutF32::from_camera_decimated(cam, camera_stride)?)
                }
                SensorIntrinsics::Lidar(lidar) => Some(RayLutF32::from_lidar(lidar)?),
                SensorIntrinsics::Radar(_) => None,
            };

            mounted.push(MountedSensor {
                id: s.id.clone(),
                label: if s.label.trim().is_empty() {
                    s.id.clone()
                } else {
                    s.label.clone()
                },
                frame_id,
                frame_name,
                parent_link,
                is_eye_in_hand,
                dt_offset_s: s.dt_offset_s,
                extrinsics,
                intrinsics: s.intrinsics.clone(),
                ray_lut,
            });
        }

        Ok(MountedSensorRig { sensors: mounted })
    }
}

/// Live sensor mounted into a [`MultiRobotModel::frame_graph`] with precomputed [`RayLutF32`].
#[derive(Debug, Clone)]
pub struct MountedSensor {
    /// Stable sensor ID.
    pub id: String,
    /// Human-readable label.
    pub label: String,
    /// Registered coordinate frame ID in `MultiRobotModel::frame_graph()`.
    pub frame_id: FrameId,
    /// Registered coordinate frame name.
    pub frame_name: String,
    /// Attached link ID for Eye-in-Hand sensors (`None` for world-fixed Eye-to-Hand).
    pub parent_link: Option<LinkId>,
    /// `true` if mounted on a moving robot link (Eye-in-Hand).
    pub is_eye_in_hand: bool,
    /// Inter-sensor hardware timestamp offset in seconds.
    pub dt_offset_s: f64,
    /// Rigid local extrinsics `parent_T_sensor`.
    pub extrinsics: Isometry3<f64>,
    /// Validated sensor intrinsics.
    pub intrinsics: SensorIntrinsics,
    /// Precomputed SIMD ray lookup table (for Camera and LiDAR sensors).
    pub ray_lut: Option<RayLutF32>,
}

impl MountedSensor {
    /// Returns the world pose `world_T_sensor` evaluated in `tf_buf`.
    #[inline]
    pub fn world_pose(&self, tf_buf: &TransformBuffer) -> Isometry3<f64> {
        *tf_buf.frame_pose(self.frame_id)
    }

    /// Computes world-frame linear velocity $\mathbf{v}_{\text{sensor}} = J_v(q)\dot{q}$ of the
    /// sensor origin (zero for static Eye-to-Hand sensors; exact analytical Jacobian velocity for
    /// moving Eye-in-Hand sensors).
    pub fn linear_velocity_world(
        &self,
        model: &MultiRobotModel,
        tf_buf: &TransformBuffer,
        dq: &[f64],
    ) -> Result<Vector3<f64>, PerceptionError> {
        let nv = model.nv();
        if dq.len() != nv {
            return Err(PerceptionError::Robot(unrust_it::RobotError::WrongDof {
                expected: nv,
                actual: dq.len(),
            }));
        }
        if self.parent_link.is_none() {
            return Ok(Vector3::zeros());
        }
        let mut jac = DMatrix::zeros(6, nv);
        self.linear_velocity_world_with_scratch(model, tf_buf, dq, &mut jac)
    }

    /// Zero-allocation variant of [`Self::linear_velocity_world`] using a caller-owned `6 × nv`
    /// Jacobian scratchpad.
    pub fn linear_velocity_world_with_scratch(
        &self,
        model: &MultiRobotModel,
        tf_buf: &TransformBuffer,
        dq: &[f64],
        jac_scratch: &mut DMatrix<f64>,
    ) -> Result<Vector3<f64>, PerceptionError> {
        let nv = model.nv();
        if dq.len() != nv {
            return Err(PerceptionError::Robot(unrust_it::RobotError::WrongDof {
                expected: nv,
                actual: dq.len(),
            }));
        }
        if self.parent_link.is_none() {
            return Ok(Vector3::zeros());
        }
        model.geometric_jacobian(tf_buf, self.frame_id, jac_scratch.as_view_mut())?;
        let mut vx = 0.0_f64;
        let mut vy = 0.0_f64;
        let mut vz = 0.0_f64;
        for col in 0..nv {
            let dqk = dq[col];
            vx += jac_scratch[(0, col)] * dqk;
            vy += jac_scratch[(1, col)] * dqk;
            vz += jac_scratch[(2, col)] * dqk;
        }
        Ok(Vector3::new(vx, vy, vz))
    }
}

/// Collection of mounted Eye-to-Hand and Eye-in-Hand sensors attached to a [`MultiRobotModel`].
#[derive(Debug, Clone, Default)]
pub struct MountedSensorRig {
    /// All mounted sensors in bundle order.
    pub sensors: Vec<MountedSensor>,
}

impl MountedSensorRig {
    /// Looks up a mounted sensor by ID.
    pub fn sensor(&self, id: &str) -> Option<&MountedSensor> {
        self.sensors.iter().find(|s| s.id == id)
    }

    /// Iterates over all Eye-in-Hand (link-attached) sensors.
    pub fn eye_in_hand_sensors(&self) -> impl Iterator<Item = &MountedSensor> {
        self.sensors.iter().filter(|s| s.is_eye_in_hand)
    }

    /// Iterates over all Eye-to-Hand (world/fixture-fixed) sensors.
    pub fn eye_to_hand_sensors(&self) -> impl Iterator<Item = &MountedSensor> {
        self.sensors.iter().filter(|s| !s.is_eye_in_hand)
    }
}

#[cfg(feature = "io")]
fn find_child<'a, 'input>(
    parent: roxmltree::Node<'a, 'input>,
    tag: &str,
) -> Option<roxmltree::Node<'a, 'input>> {
    parent
        .children()
        .find(|n| n.is_element() && n.tag_name().name() == tag)
}

#[cfg(feature = "io")]
fn find_child_text<'a, 'input>(parent: roxmltree::Node<'a, 'input>, tag: &str) -> Option<&'a str> {
    find_child(parent, tag).and_then(|n| n.text())
}

#[cfg(feature = "io")]
fn parse_xml_scalar<T: std::str::FromStr>(
    parent: roxmltree::Node<'_, '_>,
    tag: &str,
) -> Result<T, PerceptionError> {
    let text = find_child_text(parent, tag)
        .ok_or_else(|| PerceptionError::OpenCvXml(format!("missing `<{tag}>` element")))?;
    text.trim()
        .parse::<T>()
        .map_err(|_| PerceptionError::OpenCvXml(format!("invalid scalar in `<{tag}>`")))
}

#[cfg(feature = "io")]
fn parse_opencv_matrix(
    parent: roxmltree::Node<'_, '_>,
    tag: &str,
) -> Result<(usize, usize, Vec<f64>), PerceptionError> {
    let node = find_child(parent, tag)
        .ok_or_else(|| PerceptionError::OpenCvXml(format!("missing `<{tag}>` matrix")))?;
    let rows = parse_xml_scalar::<usize>(node, "rows")?;
    let cols = parse_xml_scalar::<usize>(node, "cols")?;
    let data_text = find_child_text(node, "data")
        .ok_or_else(|| PerceptionError::OpenCvXml(format!("missing `<data>` inside `<{tag}>`")))?;
    let mut values = Vec::with_capacity(rows * cols);
    for token in data_text.split_whitespace() {
        let v = token.parse::<f64>().map_err(|_| {
            PerceptionError::OpenCvXml(format!("invalid float `{token}` inside `<{tag}>`"))
        })?;
        values.push(v);
    }
    if values.len() != rows * cols {
        return Err(PerceptionError::OpenCvXml(format!(
            "`<{tag}>` declared {rows}x{cols} ({} values), found {}",
            rows * cols,
            values.len()
        )));
    }
    Ok((rows, cols, values))
}
