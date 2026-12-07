//! Forward kinematics, analytical geometric Jacobians, distance Jacobian projections,
//! and multi-target damped least-squares inverse kinematics.

use crate::linalg::{dls_weighted_solve_into, DlsScratch};
use crate::robot::{
    Configuration, FrameAttachment, FrameId, JointType, LinkId, MultiRobotModel, PlanarDrive,
    Robot, RobotError, TaskPose, TaskSpacePoint,
};
use nalgebra::{DMatrix, DMatrixViewMut, DVector, Isometry3, Point3, Vector3};
use thiserror::Error;

/// Errors a kinematics or inverse-kinematics operation may report.
#[derive(Debug, Error, PartialEq)]
pub enum KinematicsError {
    /// Invalid configuration dimension or out-of-bounds joint values.
    #[error(transparent)]
    InvalidConfiguration(#[from] RobotError),
    /// Referenced frame or link ID does not exist in the model.
    #[error("invalid frame or link id")]
    InvalidFrameOrLink,
    /// Jacobian output matrix dimensions do not match `(6, dof)`.
    #[error(
        "jacobian matrix has shape ({actual_rows}, {actual_cols}), expected (6, {expected_cols})"
    )]
    InvalidJacobianShape {
        /// Provided row count.
        actual_rows: usize,
        /// Provided column count.
        actual_cols: usize,
        /// Expected column count (`model.dof()`).
        expected_cols: usize,
    },
    /// No valid configuration converged to the requested pose(s) within tolerance.
    #[error("target pose is unreachable")]
    TargetUnreachable,
    /// The requested operation is not implemented by a model.
    #[error("kinematics operation is not implemented")]
    NotImplemented,
}

/// Pre-allocated, zero-allocation workspace holding evaluated world poses and per-velocity-DOF
/// world screw columns (`len = model.nv()`).
#[derive(Debug, Clone)]
pub struct TransformBuffer {
    /// World-from-link poses `T_world_link[link_id]`.
    link_poses: Vec<Isometry3<f64>>,
    /// World-from-frame poses `T_world_frame[frame_id]`.
    frame_poses: Vec<Isometry3<f64>>,
    /// World-space linear velocity component for each velocity DOF `0..nv`.
    v_screw_linear: Vec<Vector3<f64>>,
    /// World-space angular velocity axis for each velocity DOF `0..nv`.
    v_screw_angular: Vec<Vector3<f64>>,
    /// World-space rotation pivot origin for each velocity DOF `0..nv`.
    v_screw_origin: Vec<Point3<f64>>,
}

impl TransformBuffer {
    /// Allocates a workspace sized for `model`.
    pub fn from_model(model: &MultiRobotModel) -> Self {
        let nv = model.nv();
        Self {
            link_poses: vec![Isometry3::identity(); model.num_links()],
            frame_poses: vec![Isometry3::identity(); model.frame_graph().num_frames()],
            v_screw_linear: vec![Vector3::zeros(); nv],
            v_screw_angular: vec![Vector3::zeros(); nv],
            v_screw_origin: vec![Point3::origin(); nv],
        }
    }

    /// Ensures internal buffers are sized for `model` without reallocating if capacity suffices.
    pub fn resize_for(&mut self, model: &MultiRobotModel) {
        let nv = model.nv();
        self.link_poses
            .resize(model.num_links(), Isometry3::identity());
        self.frame_poses
            .resize(model.frame_graph().num_frames(), Isometry3::identity());
        self.v_screw_linear.resize(nv, Vector3::zeros());
        self.v_screw_angular.resize(nv, Vector3::zeros());
        self.v_screw_origin.resize(nv, Point3::origin());
    }

    /// $O(1)$ lookup of a link's world pose $T_{\text{world}}^{\text{link}}$.
    #[inline]
    pub fn link_pose(&self, link: LinkId) -> &Isometry3<f64> {
        &self.link_poses[link.index()]
    }

    /// Returns the slice of all link world poses.
    #[inline]
    pub fn link_poses(&self) -> &[Isometry3<f64>] {
        &self.link_poses
    }

    /// $O(1)$ lookup of a coordinate frame's world pose $T_{\text{world}}^{\text{frame}}$.
    #[inline]
    pub fn frame_pose(&self, frame: FrameId) -> &Isometry3<f64> {
        &self.frame_poses[frame.index()]
    }

    /// $O(1)$ relative transform $T_{\text{target}}^{\text{source}} = (T_{\text{world}}^{\text{target}})^{-1} T_{\text{world}}^{\text{source}}$.
    #[inline]
    pub fn relative_pose(&self, target: FrameId, source: FrameId) -> Isometry3<f64> {
        self.frame_pose(target).inverse() * self.frame_pose(source)
    }
}

impl MultiRobotModel {
    /// Allocates a new [`TransformBuffer`] sized for this model.
    pub fn create_transform_buffer(&self) -> TransformBuffer {
        TransformBuffer::from_model(self)
    }

    /// Evaluates forward kinematics for all links, joints, and frames in a single linear pass.
    ///
    /// Performs **zero heap allocations** when `buf` has been initialized for this model.
    pub fn forward_kinematics(
        &self,
        q: &[f64],
        buf: &mut TransformBuffer,
    ) -> Result<(), KinematicsError> {
        if q.len() != self.dof() {
            return Err(KinematicsError::InvalidConfiguration(
                RobotError::WrongDof {
                    expected: self.dof(),
                    actual: q.len(),
                },
            ));
        }
        buf.resize_for(self);

        // 1. Single linear pass over topologically ordered joints/links
        for joint in self.joints() {
            let parent_pose = match joint.parent_link {
                Some(parent_id) => buf.link_poses[parent_id.index()],
                None => Isometry3::identity(),
            };
            let joint_base_world = parent_pose * joint.origin_transform;
            let nq_j = joint.joint_type.nq();
            let local_tf = match joint.q_index {
                Some(qi) if nq_j > 0 => joint.joint_type.local_transform_slice(&q[qi..qi + nq_j]),
                _ => Isometry3::identity(),
            };
            let child_pose = joint_base_world * local_tf;
            buf.link_poses[joint.child_link.index()] = child_pose;

            if let Some(vi) = joint.v_index {
                let r_base = joint_base_world.rotation;
                let o_base = Point3::from(joint_base_world.translation.vector);
                let o_child = Point3::from(child_pose.translation.vector);
                match joint.joint_type {
                    JointType::Fixed => {}
                    JointType::Revolute { axis } | JointType::Continuous { axis } => {
                        buf.v_screw_linear[vi] = Vector3::zeros();
                        buf.v_screw_angular[vi] = r_base * axis.into_inner();
                        buf.v_screw_origin[vi] = o_base;
                    }
                    JointType::Prismatic { axis } => {
                        buf.v_screw_linear[vi] = r_base * axis.into_inner();
                        buf.v_screw_angular[vi] = Vector3::zeros();
                        buf.v_screw_origin[vi] = o_base;
                    }
                    JointType::Planar { drive } => match drive {
                        PlanarDrive::Holonomic => {
                            buf.v_screw_linear[vi] = r_base * Vector3::x();
                            buf.v_screw_angular[vi] = Vector3::zeros();
                            buf.v_screw_origin[vi] = o_child;

                            buf.v_screw_linear[vi + 1] = r_base * Vector3::y();
                            buf.v_screw_angular[vi + 1] = Vector3::zeros();
                            buf.v_screw_origin[vi + 1] = o_child;

                            buf.v_screw_linear[vi + 2] = Vector3::zeros();
                            buf.v_screw_angular[vi + 2] = r_base * Vector3::z();
                            buf.v_screw_origin[vi + 2] = o_child;
                        }
                        PlanarDrive::DiffDrive | PlanarDrive::Ackermann { .. } => {
                            // Forward heading in world frame = child_pose.rotation * +X
                            buf.v_screw_linear[vi] = child_pose.rotation * Vector3::x();
                            buf.v_screw_angular[vi] = Vector3::zeros();
                            buf.v_screw_origin[vi] = o_child;

                            buf.v_screw_linear[vi + 1] = Vector3::zeros();
                            buf.v_screw_angular[vi + 1] = r_base * Vector3::z();
                            buf.v_screw_origin[vi + 1] = o_child;
                        }
                    },
                    JointType::Floating => {
                        let axes = [Vector3::x(), Vector3::y(), Vector3::z()];
                        for (k, ax) in axes.iter().enumerate() {
                            let w_ax = r_base * ax;
                            buf.v_screw_linear[vi + k] = w_ax;
                            buf.v_screw_angular[vi + k] = Vector3::zeros();
                            buf.v_screw_origin[vi + k] = o_child;

                            buf.v_screw_linear[vi + 3 + k] = Vector3::zeros();
                            buf.v_screw_angular[vi + 3 + k] = w_ax;
                            buf.v_screw_origin[vi + 3 + k] = o_child;
                        }
                    }
                }
            }
        }

        // 2. Single linear pass over topologically ordered coordinate frames
        for node in self.frame_graph().nodes() {
            buf.frame_poses[node.id.index()] = match node.attachment {
                FrameAttachment::WorldRoot => Isometry3::identity(),
                FrameAttachment::Link(link_id) => buf.link_poses[link_id.index()],
                FrameAttachment::FixedOffset { parent, local_pose } => {
                    buf.frame_poses[parent.index()] * local_pose
                }
            };
        }

        Ok(())
    }

    /// Computes the $6 \times n_v$ world-aligned geometric Jacobian $J(q)$ of `target_frame`
    /// after `forward_kinematics` has been evaluated into `buf`.
    ///
    /// - Rows `0..3`: linear velocity Jacobian $J_v(q)$ in world coordinates ($\dot{p} = J_v v$).
    /// - Rows `3..6`: angular velocity Jacobian $J_\omega(q)$ in world coordinates ($\omega = J_\omega v$).
    pub fn geometric_jacobian(
        &self,
        buf: &TransformBuffer,
        target_frame: FrameId,
        mut out_jacobian: DMatrixViewMut<'_, f64>,
    ) -> Result<(), KinematicsError> {
        let nv = self.nv();
        if out_jacobian.nrows() != 6 || out_jacobian.ncols() != nv {
            return Err(KinematicsError::InvalidJacobianShape {
                actual_rows: out_jacobian.nrows(),
                actual_cols: out_jacobian.ncols(),
                expected_cols: nv,
            });
        }
        let Some(frame_node) = self.frame_graph().node(target_frame) else {
            return Err(KinematicsError::InvalidFrameOrLink);
        };
        out_jacobian.fill(0.0);

        let Some(assoc_link) = frame_node.associated_link else {
            // Frame is fixed to the world root; Jacobian is identically zero.
            return Ok(());
        };

        let p_target = Point3::from(buf.frame_pose(target_frame).translation.vector);
        self.compute_point_and_angular_jacobian_on_link(
            buf,
            assoc_link,
            &p_target,
            &mut out_jacobian,
        );
        Ok(())
    }

    /// Computes the 6D world screw column `[vx, vy, vz, wx, wy, wz]` of velocity DOF `v_idx`
    /// for `point_world` rigidly attached to `link`.
    #[inline]
    pub(crate) fn point_screw_column(
        &self,
        buf: &TransformBuffer,
        link: LinkId,
        point_world: &Point3<f64>,
        v_idx: usize,
    ) -> [f64; 6] {
        if !self.is_v_ancestor_of_link(link, v_idx) {
            return [0.0; 6];
        }
        let lin = &buf.v_screw_linear[v_idx];
        let ang = &buf.v_screw_angular[v_idx];
        let origin_w = &buf.v_screw_origin[v_idx];
        let r = point_world - origin_w;
        let v = lin + ang.cross(&r);
        [v.x, v.y, v.z, ang.x, ang.y, ang.z]
    }

    /// Populates the $6 \times n_v$ world-aligned geometric Jacobian for an arbitrary
    /// world point `point_world` rigidly attached to `link`.
    pub fn compute_point_and_angular_jacobian_on_link(
        &self,
        buf: &TransformBuffer,
        link: LinkId,
        point_world: &Point3<f64>,
        out_jacobian: &mut DMatrixViewMut<'_, f64>,
    ) {
        let nv = self.nv();
        for v_idx in 0..nv {
            let col = self.point_screw_column(buf, link, point_world, v_idx);
            for (r, &val) in col.iter().enumerate() {
                out_jacobian[(r, v_idx)] = val;
            }
        }
    }

    /// Allocation-free projection of a link point's linear Jacobian onto a world-space direction:
    /// accumulates `scale * (normal_world^T * J_p(q))` into `out_grad_v` ($1 \times n_v$).
    ///
    /// Uses the cross-product screw identity:
    /// $\hat{\mathbf{n}} \cdot (\mathbf{v}_k + \boldsymbol{\omega}_k \times (\mathbf{p} - \mathbf{o}_k)) = \hat{\mathbf{n}} \cdot \mathbf{v}_k + ((\mathbf{p} - \mathbf{o}_k) \times \hat{\mathbf{n}}) \cdot \boldsymbol{\omega}_k$.
    #[inline]
    pub fn accumulate_point_jacobian_projection(
        &self,
        buf: &TransformBuffer,
        link: LinkId,
        point_world: &Point3<f64>,
        normal_world: &Vector3<f64>,
        scale: f64,
        out_grad_v: &mut [f64],
    ) {
        let nv = self.nv();
        debug_assert_eq!(out_grad_v.len(), nv);
        let scaled_n = normal_world * scale;

        for (v_idx, grad_slot) in out_grad_v.iter_mut().enumerate().take(nv) {
            if !self.is_v_ancestor_of_link(link, v_idx) {
                continue;
            }
            let lin = &buf.v_screw_linear[v_idx];
            let ang = &buf.v_screw_angular[v_idx];
            let origin_w = &buf.v_screw_origin[v_idx];
            let r = point_world - origin_w;
            *grad_slot += scaled_n.dot(lin) + r.cross(&scaled_n).dot(ang);
        }
    }

    /// Solves multi-target (single-arm or simultaneous multi-arm) 6-DOF Inverse Kinematics
    /// using Damped Least-Squares (Levenberg-Marquardt) starting from `q_seed`.
    pub fn solve_ik_dls(
        &self,
        targets: &[TaskPose],
        q_seed: &[f64],
        max_iterations: usize,
        tolerance: f64,
        damping: f64,
        buf: &mut TransformBuffer,
    ) -> Result<Configuration, KinematicsError> {
        self.solve_ik_dls_masked(
            targets,
            q_seed,
            None,
            max_iterations,
            tolerance,
            damping,
            buf,
        )
    }

    /// Solves multi-target 6-DOF Inverse Kinematics over the subset of active joints specified
    /// by `active_dofs` (`None` enables all DOFs), keeping inactive DOFs fixed at `q_seed`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_ik_dls_masked(
        &self,
        targets: &[TaskPose],
        q_seed: &[f64],
        active_dofs: Option<&[bool]>,
        max_iterations: usize,
        tolerance: f64,
        damping: f64,
        buf: &mut TransformBuffer,
    ) -> Result<Configuration, KinematicsError> {
        let nq = self.nq();
        let nv = self.nv();
        if q_seed.len() != nq {
            return Err(KinematicsError::InvalidConfiguration(
                RobotError::WrongDof {
                    expected: nq,
                    actual: q_seed.len(),
                },
            ));
        }
        if let Some(mask) = active_dofs {
            if mask.len() != nq {
                return Err(KinematicsError::InvalidConfiguration(
                    RobotError::WrongDof {
                        expected: nq,
                        actual: mask.len(),
                    },
                ));
            }
        }
        if targets.is_empty() {
            return Ok(Configuration::from_slice(q_seed));
        }

        let is_q_active = |k: usize| active_dofs.is_none_or(|m| m[k]);
        // Map configuration-space active mask to velocity-space active mask
        let v_active: Vec<bool> = (0..nv)
            .map(|vi| {
                let joint = self.joint(self.v_joint(vi));
                match joint.q_index {
                    Some(qi) => (0..joint.joint_type.nq()).any(|off| is_q_active(qi + off)),
                    None => false,
                }
            })
            .collect();

        let m = 6 * targets.len();
        let mut q = q_seed.to_vec();
        let mut q_next = q_seed.to_vec();
        // Clamp active initial seed DOFs into bounds (inactive DOFs remain exact `q_seed[k]`)
        for (k, lim) in self.dof_limits().iter().enumerate() {
            if is_q_active(k) {
                q[k] = lim.position.clamp(q[k]);
            }
        }

        let mut err = DVector::<f64>::zeros(m);
        let mut j_stacked = DMatrix::<f64>::zeros(m, nv);
        let mut dv = DVector::<f64>::zeros(nv);
        let mut dls = DlsScratch::with_capacity(m);

        for _ in 0..max_iterations {
            self.forward_kinematics(q.as_slice(), buf)?;

            for (i, target) in targets.iter().enumerate() {
                if target.frame.index() >= self.frame_graph().num_frames() {
                    return Err(KinematicsError::InvalidFrameOrLink);
                }
                let current_pose = buf.frame_pose(target.frame);
                let pos_err = target.pose.translation.vector - current_pose.translation.vector;
                let rot_err =
                    (target.pose.rotation * current_pose.rotation.inverse()).scaled_axis();

                let row_offset = 6 * i;
                err[row_offset] = pos_err.x;
                err[row_offset + 1] = pos_err.y;
                err[row_offset + 2] = pos_err.z;
                err[row_offset + 3] = rot_err.x;
                err[row_offset + 4] = rot_err.y;
                err[row_offset + 5] = rot_err.z;

                let mut sub_j = j_stacked.view_mut((row_offset, 0), (6, nv));
                self.geometric_jacobian(buf, target.frame, sub_j.as_view_mut())?;
                for (col, &act) in v_active.iter().enumerate() {
                    if !act {
                        for r in 0..6 {
                            sub_j[(r, col)] = 0.0;
                        }
                    }
                }
            }

            if err.norm() <= tolerance {
                return Ok(Configuration::new(q));
            }

            // Solve (J * J^T + lambda^2 * I) * y = err, dv = J^T * y
            if !dls_weighted_solve_into(
                &j_stacked,
                err.as_slice(),
                damping * damping,
                None,
                &mut dls,
                dv.as_mut_slice(),
            ) {
                return Err(KinematicsError::TargetUnreachable);
            }

            // Step size trust-region limiting to prevent wild jumps near singularities
            let max_step = 0.35;
            let dv_inf = dv.amax();
            if dv_inf > max_step {
                dv *= max_step / dv_inf;
            }
            for (vi, &act) in v_active.iter().enumerate() {
                if !act {
                    dv[vi] = 0.0;
                }
            }

            self.integrate_velocity(&q, dv.as_slice(), 1.0, &mut q_next);
            for (k, &q_orig) in q_seed.iter().enumerate() {
                if !is_q_active(k) {
                    q_next[k] = q_orig;
                }
            }
            q.copy_from_slice(&q_next);
        }

        self.forward_kinematics(q.as_slice(), buf)?;
        for (i, target) in targets.iter().enumerate() {
            let current_pose = buf.frame_pose(target.frame);
            let pos_err = target.pose.translation.vector - current_pose.translation.vector;
            let rot_err = (target.pose.rotation * current_pose.rotation.inverse()).scaled_axis();
            let row_offset = 6 * i;
            err[row_offset] = pos_err.x;
            err[row_offset + 1] = pos_err.y;
            err[row_offset + 2] = pos_err.z;
            err[row_offset + 3] = rot_err.x;
            err[row_offset + 4] = rot_err.y;
            err[row_offset + 5] = rot_err.z;
        }

        if err.norm() <= tolerance {
            Ok(Configuration::new(q.as_slice().to_vec()))
        } else {
            Err(KinematicsError::TargetUnreachable)
        }
    }
}

/// Computes link or end-effector poses from a joint-space configuration.
pub trait ForwardKinematics {
    /// Computes the primary end-effector pose in the robot's world frame.
    fn forward(&self, configuration: &Configuration) -> Result<Isometry3<f64>, KinematicsError>;
}

/// Solves for a joint-space configuration that reaches a task-space target.
pub trait InverseKinematics {
    /// Returns a valid configuration for `target`, if one exists.
    fn inverse(&self, target: &TaskSpacePoint) -> Result<Configuration, KinematicsError>;
}

impl ForwardKinematics for Robot {
    fn forward(&self, configuration: &Configuration) -> Result<Isometry3<f64>, KinematicsError> {
        self.validate_configuration(configuration)?;
        let Some(model) = &self.model else {
            return Err(KinematicsError::NotImplemented);
        };
        let mut buf = model.create_transform_buffer();
        model.forward_kinematics(configuration.as_slice(), &mut buf)?;
        let target_frame = model
            .groups()
            .first()
            .and_then(|g| g.end_effectors.first().copied())
            .unwrap_or_else(|| FrameId((model.frame_graph().num_frames() - 1) as u16));
        Ok(*buf.frame_pose(target_frame))
    }
}
