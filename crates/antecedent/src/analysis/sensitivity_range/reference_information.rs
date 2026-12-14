//! Information factors for the linear working-model posterior draws.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_kernels::design_gram_cholesky;
use antecedent_stats::{DenseLinearAlgebra, FaerBackend, LeastSquaresFit, LeastSquaresWorkspace};
use antecedent_validate::ValidationError;

use crate::error::CausalError;

pub(super) enum ReferenceInformation {
    GramCholesky(Vec<f64>),
    QrRoot(Vec<f64>),
}

impl ReferenceInformation {
    pub(super) fn fit(
        design: &[f64],
        n: usize,
        p: usize,
        outcome: &[f64],
    ) -> Result<(LeastSquaresFit, Self), CausalError> {
        let mut workspace = LeastSquaresWorkspace::default();
        if let Some(cholesky) = design_gram_cholesky(design, n, p) {
            // Preserve the basis and therefore the exact seeded draws of established fits.
            let fit = FaerBackend
                .least_squares(design, n, p, outcome, &mut workspace)
                .map_err(ValidationError::from)?;
            return Ok((fit, Self::GramCholesky(cholesky)));
        }
        // Forming X'X can lose a direction that still has full numerical rank in X.
        let (fit, root) = FaerBackend
            .least_squares_with_information_root(design, n, p, outcome, &mut workspace)
            .map_err(ValidationError::from)?;
        Ok((fit, Self::QrRoot(root)))
    }

    pub(super) fn perturb(&self, mut z: Vec<f64>) -> Vec<f64> {
        let p = z.len();
        match self {
            Self::GramCholesky(l) => {
                for i in (0..p).rev() {
                    let mut acc = z[i];
                    for j in (i + 1)..p {
                        acc -= l[j * p + i] * z[j];
                    }
                    z[i] = acc / l[i * p + i];
                }
                z
            }
            Self::QrRoot(root) => root
                .chunks_exact(p)
                .map(|row| row.iter().zip(&z).map(|(entry, draw)| entry * draw).sum())
                .collect(),
        }
    }

    pub(super) fn inverse_diagonal(&self, p: usize, j: usize) -> f64 {
        match self {
            Self::GramCholesky(l) => {
                let mut y = vec![0.0; p];
                for i in j..p {
                    let mut acc = if i == j { 1.0 } else { 0.0 };
                    for q in j..i {
                        acc -= l[i * p + q] * y[q];
                    }
                    y[i] = acc / l[i * p + i];
                }
                y.iter().map(|value| value * value).sum()
            }
            Self::QrRoot(root) => root[j * p..(j + 1) * p].iter().map(|value| value * value).sum(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuses_faer_qr_when_a_nearly_collinear_design_loses_its_gram_factor() {
        let mut design = vec![1.0; 6];
        design.extend([1.0 - 1e-9, 1.0 + 1e-9].repeat(3));
        let (fit, info) =
            ReferenceInformation::fit(&design, 6, 2, &[1., 2., 1., 3., 2., 2.]).unwrap();
        assert_eq!(fit.rank, 2);
        assert!(matches!(info, ReferenceInformation::QrRoot(_)));
        assert!(info.perturb(vec![1.0, -1.0]).iter().all(|value| value.is_finite()));
        let expected = 1.0 / (6.0 * 1e-18);
        assert!((info.inverse_diagonal(2, 1) / expected - 1.0).abs() < 1e-6);
    }
}
