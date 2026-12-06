//! Sensor calibration, Eye-to-Hand / Eye-in-Hand mounting, zero-copy observations,
//! temporal deskewing, and `wide::f32x8` SIMD robot self-filtering for [`unrust_it`].
//!
//! # Implemented Modules (Milestones 4A, 4B & 4C)
//! - [`calibration`] & [`intrinsics`] & [`ray_lut`]: `CalibrationBundle` (TOML, JSON, OpenCV XML),
//!   Pinhole/Brown-Conrady/Kannala-Brandt/LiDAR/Radar intrinsics, Eye-to-Hand & Eye-in-Hand
//!   `MultiRobotModel` mounting, and `wide::f32x8`-padded SoA `RayLutF32`.
//! - [`observation`]: Borrowed zero-copy `SensorObservation<'a>` (`DepthU16`, `DepthF32`,
//!   `OrganizedCloud`, `LidarScan`, `RadarFrame`).
//! - [`history`]: 256-slot 1 kHz `JointStateHistory`, LiDAR temporal sweep deskewing, and
//!   Eye-in-Hand mmWave Radar Doppler ego-motion compensation.
//! - [`self_filter`]: 3-stage branchless `wide::f32x8` SIMD `RobotSelfFilter` tagging robot hits
//!   as `PointTag::FreeOnlyHitRobot` with zero heap allocations.
//! - [`voxel_grid`]: 30 Hz `f32` `i8` log-odds `DynamicVoxelGrid` with deduplicated 3D DDA
//!   clearing, TTL decay, Radar velocity-swept predictive capsules, parallel 3D EDT, and static +
//!   dynamic ESDF compositing.
//! - [`tracker`] & [`fusion`]: 1 kHz `f64` near-field ROI clustering (≤ 48 convex primitives),
//!   6-state CV-EKF multi-target tracker, lock-free `TripleBuffer` snapshot handoff, and
//!   `WorldFusionEngine` syncing velocity-annotated obstacles into `WorldScene`.

pub mod calibration;
pub mod error;
pub mod fusion;
pub mod history;
pub mod intrinsics;
pub mod observation;
pub mod ray_lut;
pub mod self_filter;
pub mod tracker;
pub mod voxel_grid;

pub use calibration::{
    CalibrationBundle, MountedSensor, MountedSensorRig, SensorCalibration, SensorMount,
    SensorPoseSpec, CALIBRATION_SCHEMA_VERSION,
};
pub use error::PerceptionError;
pub use fusion::{WorldFusionConfig, WorldFusionEngine};
pub use history::{
    compensate_radar_frame_into, deskew_lidar_scan_into, EgoMotionScratch, JointStateHistory,
    JOINT_HISTORY_CAPACITY,
};
pub use intrinsics::{
    CameraIntrinsics, CameraModel, LidarIntrinsics, RadarIntrinsics, SensorIntrinsics,
};
pub use observation::{
    CompensatedRadarDetection, DepthF32, DepthU16, LidarScan, ObservationPayload, OrganizedCloud,
    RadarDetection, RadarFrame, SensorObservation,
};
pub use ray_lut::RayLutF32;
pub use self_filter::{FilteredCloudSoA, PointTag, RobotSelfFilter, SelfFilterConfig};
pub use tracker::{
    CvEkfConfig, CvEkfTrack, MultiTargetCvEkf, RoiCluster, RoiClusterConfig, RoiClusterScratch,
    TrackedObstacle, TrackedObstacleSnapshot, MAX_TRACKED_OBSTACLES,
};
pub use voxel_grid::{DynamicVoxelConfig, DynamicVoxelGrid};
