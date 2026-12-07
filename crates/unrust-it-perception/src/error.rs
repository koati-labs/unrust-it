//! Error types for sensor calibration, ray LUT precomputation, and frame mounting.

use std::path::PathBuf;
use thiserror::Error;
use unrust_it::{KinematicsError, RobotError};

/// Unified error type returned by `unrust-it-perception`.
#[derive(Debug, Error)]
pub enum PerceptionError {
    /// Filesystem I/O failure.
    #[error("I/O error{}: {source}", path.as_ref().map(|p| format!(" on `{}`", p.display())).unwrap_or_default())]
    Io {
        /// Optional path associated with the failing I/O operation.
        path: Option<PathBuf>,
        /// Underlying OS error.
        #[source]
        source: std::io::Error,
    },
    #[cfg(feature = "io")]
    /// TOML parse failure.
    #[error("TOML parse error: {0}")]
    TomlDeserialize(#[from] toml::de::Error),
    #[cfg(feature = "io")]
    /// TOML serialization failure.
    #[error("TOML serialization error: {0}")]
    TomlSerialize(#[from] toml::ser::Error),
    #[cfg(feature = "io")]
    /// JSON parse or serialization failure.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[cfg(feature = "io")]
    /// XML parse failure (OpenCV / ROS XML).
    #[error("XML parse error: {0}")]
    Xml(#[from] roxmltree::Error),
    /// Core robot model mounting or DOF error.
    #[error("robot model error: {0}")]
    Robot(#[from] RobotError),
    /// Kinematics / Jacobian evaluation error.
    #[error("kinematics error: {0}")]
    Kinematics(#[from] KinematicsError),
    /// Unsupported calibration bundle schema version.
    #[error("unsupported calibration schema_version `{found}` (expected `{expected}`)")]
    UnsupportedSchemaVersion {
        /// Supported schema version.
        expected: u32,
        /// Version found in input file.
        found: u32,
    },
    #[cfg(feature = "io")]
    /// Unsupported file extension.
    #[error(
        "unsupported calibration format extension `{0}` (expected `.toml`, `.json`, or `.xml`)"
    )]
    UnsupportedFormat(String),
    /// Duplicate sensor ID inside a bundle.
    #[error("duplicate sensor id `{0}` in calibration bundle")]
    DuplicateSensorId(String),
    /// Referenced Eye-to-Hand parent frame does not exist in `MultiRobotModel::frame_graph()`.
    #[error("unknown parent frame `{frame}` for sensor `{sensor_id}`")]
    UnknownParentFrame {
        /// Sensor ID.
        sensor_id: String,
        /// Missing frame name.
        frame: String,
    },
    /// Referenced Eye-in-Hand parent link does not exist in `MultiRobotModel`.
    #[error("unknown parent link `{link}` for sensor `{sensor_id}`")]
    UnknownParentLink {
        /// Sensor ID.
        sensor_id: String,
        /// Missing link name.
        link: String,
    },
    /// Semantic validation error on intrinsics, extrinsics, or LUT parameters.
    #[error("invalid calibration: {0}")]
    InvalidCalibration(String),
    #[cfg(feature = "io")]
    /// Malformed or incomplete OpenCV `FileStorage` XML document.
    #[error("OpenCV XML calibration error: {0}")]
    OpenCvXml(String),
    /// Invalid runtime parameter (e.g. non-positive voxel size or mismatched grid dimensions).
    #[error("invalid perception parameter: {0}")]
    InvalidParameter(&'static str),
}

#[cfg(feature = "io")]
impl PerceptionError {
    pub(crate) fn io_with_path(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: Some(path.into()),
            source,
        }
    }
}
