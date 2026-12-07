//! Shared allocation-free dense linear-algebra kernels.
//!
//! Consolidates the Cholesky factorization and (weighted) Damped Least-Squares solves that were
//! previously re-implemented in `kinematics`, `control`, `manifold`, and `planner` with divergent
//! pivot tolerances (M-3 / Consolidation Matrix in `docs/ENGINEERING_AUDIT.md`).

use nalgebra::DMatrix;

/// Minimum admissible Cholesky pivot (squared diagonal) before a matrix is treated as singular.
///
/// Every DLS Gram matrix in the crate carries a damping term `λ² ≥ 1e-6`, so legitimate pivots are
/// many orders of magnitude above this threshold; it only rejects genuinely degenerate or
/// non-finite systems.
pub const CHOLESKY_MIN_PIVOT: f64 = 1e-15;

/// Solves `G x = b` in place for a symmetric positive-definite row-major `n × n` matrix `gram`.
///
/// On success `gram` holds the lower-triangular Cholesky factor `L` and `rhs` holds `x`.
/// Returns `false` (leaving the buffers in an unspecified state) when a pivot is non-finite or
/// below [`CHOLESKY_MIN_PIVOT`]. Performs no heap allocation.
pub fn cholesky_solve_in_place(n: usize, gram: &mut [f64], rhs: &mut [f64]) -> bool {
    debug_assert!(gram.len() >= n * n && rhs.len() >= n);
    for i in 0..n {
        for j in 0..=i {
            let mut sum = gram[i * n + j];
            for k in 0..j {
                sum -= gram[i * n + k] * gram[j * n + k];
            }
            if i == j {
                if sum <= CHOLESKY_MIN_PIVOT || !sum.is_finite() {
                    return false;
                }
                gram[i * n + i] = sum.sqrt();
            } else {
                gram[i * n + j] = sum / gram[j * n + j];
            }
        }
    }
    for i in 0..n {
        let mut sum = rhs[i];
        for k in 0..i {
            sum -= gram[i * n + k] * rhs[k];
        }
        rhs[i] = sum / gram[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = rhs[i];
        for k in (i + 1)..n {
            sum -= gram[k * n + i] * rhs[k];
        }
        rhs[i] = sum / gram[i * n + i];
    }
    true
}

/// Reusable scratch buffers for [`dls_weighted_solve_into`].
#[derive(Debug, Clone, Default)]
pub struct DlsScratch {
    gram: Vec<f64>,
    y: Vec<f64>,
}

impl DlsScratch {
    /// Pre-reserves buffers for task-space dimension `m` so subsequent solves do not allocate.
    pub fn with_capacity(m: usize) -> Self {
        Self {
            gram: Vec::with_capacity(m * m),
            y: Vec::with_capacity(m),
        }
    }
}

/// Weighted Damped Least-Squares step:
///
/// $$G = J W^{-1} J^T + \lambda^2 I, \quad G y = b, \quad \Delta v = W^{-1} J^T y$$
///
/// `jac` is `m × n`, `rhs` has length `m`, `out_dv` has length `n`. `inv_weights` (length `n`)
/// supplies the diagonal of `W^{-1}`; `None` uses the identity. Returns `false` when the Gram
/// matrix is not numerically positive-definite. Allocation-free once `scratch` has grown to `m`.
pub fn dls_weighted_solve_into(
    jac: &DMatrix<f64>,
    rhs: &[f64],
    lambda_sq: f64,
    inv_weights: Option<&[f64]>,
    scratch: &mut DlsScratch,
    out_dv: &mut [f64],
) -> bool {
    let (m, n) = jac.shape();
    debug_assert_eq!(rhs.len(), m);
    debug_assert_eq!(out_dv.len(), n);
    if let Some(w) = inv_weights {
        debug_assert_eq!(w.len(), n);
    }
    scratch.gram.clear();
    scratch.gram.resize(m * m, 0.0);
    scratch.y.clear();
    scratch.y.extend_from_slice(rhs);

    for r in 0..m {
        for c in 0..=r {
            let mut sum = 0.0;
            for k in 0..n {
                let w = inv_weights.map_or(1.0, |w| w[k]);
                sum += jac[(r, k)] * w * jac[(c, k)];
            }
            scratch.gram[r * m + c] = sum;
            scratch.gram[c * m + r] = sum;
        }
        scratch.gram[r * m + r] += lambda_sq;
    }

    if !cholesky_solve_in_place(m, &mut scratch.gram, &mut scratch.y) {
        return false;
    }

    for (k, out) in out_dv.iter_mut().enumerate() {
        let mut sum = 0.0;
        for r in 0..m {
            sum += jac[(r, k)] * scratch.y[r];
        }
        *out = inv_weights.map_or(1.0, |w| w[k]) * sum;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_matches_nalgebra_and_rejects_singular() {
        let a = DMatrix::from_row_slice(3, 3, &[4.0, 2.0, 0.6, 2.0, 5.0, 1.0, 0.6, 1.0, 3.0]);
        let b = [1.0, -2.0, 0.5];
        let mut g: Vec<f64> = (0..9).map(|i| a[(i / 3, i % 3)]).collect();
        let mut x = b;
        assert!(cholesky_solve_in_place(3, &mut g, &mut x));
        let x_ref = a
            .cholesky()
            .unwrap()
            .solve(&nalgebra::DVector::from_row_slice(&b));
        for i in 0..3 {
            assert!((x[i] - x_ref[i]).abs() < 1e-12);
        }

        let mut singular = vec![1.0, 1.0, 1.0, 1.0];
        let mut rhs = [1.0, 1.0];
        assert!(!cholesky_solve_in_place(2, &mut singular, &mut rhs));
        let mut nan = vec![f64::NAN, 0.0, 0.0, 1.0];
        assert!(!cholesky_solve_in_place(2, &mut nan, &mut rhs));
    }

    #[test]
    fn weighted_dls_matches_closed_form() {
        let j = DMatrix::from_row_slice(2, 3, &[1.0, 0.5, -0.2, 0.0, 1.0, 0.7]);
        let b = [0.3, -0.1];
        let w_inv = [1.0, 0.25, 4.0];
        let lam = 1e-3;
        let mut dv = [0.0; 3];
        let mut scratch = DlsScratch::with_capacity(2);
        assert!(dls_weighted_solve_into(
            &j,
            &b,
            lam,
            Some(&w_inv),
            &mut scratch,
            &mut dv
        ));

        let w = DMatrix::from_diagonal(&nalgebra::DVector::from_row_slice(&w_inv));
        let g = &j * &w * j.transpose() + DMatrix::identity(2, 2) * lam;
        let y = g
            .cholesky()
            .unwrap()
            .solve(&nalgebra::DVector::from_row_slice(&b));
        let dv_ref = &w * j.transpose() * y;
        for k in 0..3 {
            assert!((dv[k] - dv_ref[k]).abs() < 1e-12);
        }

        // Unweighted path equals identity weights.
        let mut dv_unw = [0.0; 3];
        assert!(dls_weighted_solve_into(
            &j,
            &b,
            lam,
            None,
            &mut scratch,
            &mut dv_unw
        ));
        let mut dv_id = [0.0; 3];
        assert!(dls_weighted_solve_into(
            &j,
            &b,
            lam,
            Some(&[1.0; 3]),
            &mut scratch,
            &mut dv_id
        ));
        assert_eq!(dv_unw, dv_id);
    }
}
