//! Extracted stage of the parent estimator module.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    AipwWorkspace, DenseLinearAlgebra, EstimationError, FaerBackend, select_rows_colmajor,
    select_values, split_by_treatment,
};

type ArmPredictions = (Vec<f64>, Vec<f64>);

/// Fit separate outcome models on the control (`T=0`) and treated (`T=1`) arms
/// of a column-major `[1 | Z…]` design under optional sampling weights.
/// Weighted least squares is computed as OLS on rows scaled by square-root weights.
///
/// # Errors
/// Empty treated/control arm, or an OLS backend failure (e.g. rank deficiency within an arm).
#[allow(
    clippy::too_many_arguments,
    reason = "the arm-specific fit needs the design, outcomes, treatment, weights, backend and workspace"
)]
pub(crate) fn fit_outcome_models_weighted(
    design_matrix: &[f64],
    nrows: usize,
    ncols: usize,
    treatment: &[f64],
    outcome: &[f64],
    weights: Option<&[f64]>,
    backend: FaerBackend,
    workspace: &mut AipwWorkspace,
) -> Result<(Vec<f64>, Vec<f64>), EstimationError> {
    let (treated_idx, control_idx) = split_by_treatment(treatment);
    if treated_idx.is_empty() || control_idx.is_empty() {
        return Err(EstimationError::data_msg(
            "AIPW outcome regression requires both treated and control rows",
        ));
    }

    select_rows_colmajor(design_matrix, nrows, ncols, &control_idx, &mut workspace.control_design);
    select_values(outcome, &control_idx, &mut workspace.control_outcome);
    if let Some(w) = weights {
        root_weight_rows(
            &mut workspace.control_design,
            &mut workspace.control_outcome,
            ncols,
            &control_idx,
            w,
        );
    }
    let fit0 = backend
        .least_squares(
            &workspace.control_design,
            control_idx.len(),
            ncols,
            &workspace.control_outcome,
            &mut workspace.outcome,
        )
        .map_err(crate::error::EstimationError::from)?;
    let beta0 = fit0.coefficients;

    select_rows_colmajor(design_matrix, nrows, ncols, &treated_idx, &mut workspace.treated_design);
    select_values(outcome, &treated_idx, &mut workspace.treated_outcome);
    if let Some(w) = weights {
        root_weight_rows(
            &mut workspace.treated_design,
            &mut workspace.treated_outcome,
            ncols,
            &treated_idx,
            w,
        );
    }
    let fit1 = backend
        .least_squares(
            &workspace.treated_design,
            treated_idx.len(),
            ncols,
            &workspace.treated_outcome,
            &mut workspace.outcome,
        )
        .map_err(crate::error::EstimationError::from)?;
    let beta1 = fit1.coefficients;

    Ok((beta0, beta1))
}

/// [`fit_outcome_models_weighted`] for several outcomes over the same design, treatment and
/// weights: element `k` of the result is what that function returns for `outcomes[k]`, bit
/// for bit.
///
/// Each arm's design is built and factored once and every outcome replaces only the
/// right-hand side. The control arm is solved for every outcome before the treated arm, so
/// one arm's factor is alive at a time.
///
/// # Errors
/// As [`fit_outcome_models_weighted`]. An arm's design refuses on its first outcome, so an
/// error is the one the first failing outcome of the outcome-major loop would raise whenever
/// only the design can fail (finite outcomes).
#[allow(
    clippy::too_many_arguments,
    reason = "the arm-specific fit needs the design, outcomes, treatment, weights, backend and workspace"
)]
pub(crate) fn fit_outcome_models_over_outcomes(
    design_matrix: &[f64],
    nrows: usize,
    ncols: usize,
    treatment: &[f64],
    outcomes: &[&[f64]],
    weights: Option<&[f64]>,
    backend: FaerBackend,
    workspace: &mut AipwWorkspace,
) -> Result<Vec<ArmPredictions>, EstimationError> {
    let (treated_idx, control_idx) = split_by_treatment(treatment);
    if treated_idx.is_empty() || control_idx.is_empty() {
        return Err(EstimationError::data_msg(
            "AIPW outcome regression requires both treated and control rows",
        ));
    }
    let mut beta0 = Vec::with_capacity(outcomes.len());
    {
        select_rows_colmajor(
            design_matrix,
            nrows,
            ncols,
            &control_idx,
            &mut workspace.control_design,
        );
        if let Some(w) = weights {
            root_weight_design(&mut workspace.control_design, ncols, &control_idx, w);
        }
        let mut arm = backend.shared_design_least_squares(
            &workspace.control_design,
            control_idx.len(),
            ncols,
        );
        for outcome in outcomes {
            select_values(outcome, &control_idx, &mut workspace.control_outcome);
            if let Some(w) = weights {
                root_weight_outcome(&mut workspace.control_outcome, &control_idx, w);
            }
            beta0.push(
                arm.coefficients(&workspace.control_outcome)
                    .map_err(crate::error::EstimationError::from)?,
            );
        }
    }
    let mut betas = Vec::with_capacity(outcomes.len());
    {
        select_rows_colmajor(
            design_matrix,
            nrows,
            ncols,
            &treated_idx,
            &mut workspace.treated_design,
        );
        if let Some(w) = weights {
            root_weight_design(&mut workspace.treated_design, ncols, &treated_idx, w);
        }
        let mut arm = backend.shared_design_least_squares(
            &workspace.treated_design,
            treated_idx.len(),
            ncols,
        );
        for (outcome, b0) in outcomes.iter().zip(beta0) {
            select_values(outcome, &treated_idx, &mut workspace.treated_outcome);
            if let Some(w) = weights {
                root_weight_outcome(&mut workspace.treated_outcome, &treated_idx, w);
            }
            let b1 = arm
                .coefficients(&workspace.treated_outcome)
                .map_err(crate::error::EstimationError::from)?;
            betas.push((b0, b1));
        }
    }
    Ok(betas)
}

/// The design half of [`root_weight_rows`]: the same products, design only.
fn root_weight_design(design: &mut [f64], ncols: usize, rows: &[usize], weights: &[f64]) {
    let m = rows.len();
    for (r, &source) in rows.iter().enumerate() {
        let root = weights[source].sqrt();
        for c in 0..ncols {
            design[c * m + r] *= root;
        }
    }
}

/// The outcome half of [`root_weight_rows`]: the same products, outcome only.
fn root_weight_outcome(outcome: &mut [f64], rows: &[usize], weights: &[f64]) {
    for (r, &source) in rows.iter().enumerate() {
        outcome[r] *= weights[source].sqrt();
    }
}

/// Multiply the rows of an arm's column-major design and outcome by the square root of the
/// weight of the source row each came from (`rows[r]` indexes `weights`).
pub(super) fn root_weight_rows(
    design: &mut [f64],
    outcome: &mut [f64],
    ncols: usize,
    rows: &[usize],
    weights: &[f64],
) {
    let m = rows.len();
    for (r, &source) in rows.iter().enumerate() {
        let root = weights[source].sqrt();
        outcome[r] *= root;
        for c in 0..ncols {
            design[c * m + r] *= root;
        }
    }
}

/// Predict `design · coef` for every row of a column-major `nrows × ncols` design.
pub(crate) fn predict_colmajor(
    design_matrix: &[f64],
    nrows: usize,
    ncols: usize,
    coef: &[f64],
    out: &mut Vec<f64>,
) {
    out.clear();
    out.resize(nrows, 0.0);
    for (r, pred) in out.iter_mut().enumerate() {
        let mut s = 0.0;
        for c in 0..ncols {
            s += design_matrix[c * nrows + r] * coef[c];
        }
        *pred = s;
    }
}
