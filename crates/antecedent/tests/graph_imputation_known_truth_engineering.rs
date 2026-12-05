//! Engineering tests of the surface `graph_imputation_known_truth.rs` covers. `graph_imputation_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use std::sync::Arc;

use antecedent::analysis::graph_imputation::{
    CompiledGraphImputation, GraphImputationSpec, GraphImputationSupport,
};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{ImputationSpec, TabularData};

const ROWS: usize = 40;
const PRIOR_SCALE: f64 = 0.5;
const POSTERIOR_DRAWS: u32 = 20_000;

/// Balanced arms (20 and 20) with outcome `1 + 2 T + e`; the noise sums to zero within each arm,
/// so the arm means are exactly 1 and 3 and the least-squares effect is exactly 2.
fn rows() -> (Vec<f64>, Vec<f64>) {
    const NOISE: [f64; 10] = [0.1, -0.1, 0.05, -0.05, 0.2, -0.2, 0.15, -0.15, 0.0, 0.0];
    let mut treatment = Vec::with_capacity(ROWS);
    let mut outcome = Vec::with_capacity(ROWS);
    for row in 0..ROWS {
        let treated = f64::from(row % 2 == 1);
        // Row pairs (2k, 2k + 1) share a noise slot rotated per arm, which keeps each arm's
        // noise a full period of the zero-sum pattern.
        let slot = (row / 2 + usize::from(row % 2 == 1) * 3) % NOISE.len();
        treatment.push(treated);
        outcome.push(1.0 + 2.0 * treated + NOISE[slot]);
    }
    (treatment, outcome)
}

/// The ridge posterior mean of the treatment coefficient, from the normal equations of the
/// design `[1, T]` with prior precision `1 / scale^2` on both coefficients.
fn ridge_treatment_effect(treatment: &[f64], outcome: &[f64], scale: f64) -> f64 {
    let lambda = 1.0 / (scale * scale);
    let n = treatment.len() as f64;
    let (mut sum_t, mut sum_y, mut sum_ty) = (0.0, 0.0, 0.0);
    for (t, y) in treatment.iter().zip(outcome) {
        sum_t += t;
        sum_y += y;
        sum_ty += t * y;
    }
    // [n + lambda, sum_t; sum_t, sum_t + lambda] beta = [sum_y, sum_ty], by Cramer's rule
    // (T is 0/1, so sum(T^2) = sum(T)).
    let (a, b, d) = (n + lambda, sum_t, sum_t + lambda);
    let determinant = a * d - b * b;
    (a * sum_ty - b * sum_y) / determinant
}

/// Sampler tolerance of the mean of the pooled posterior draws about the exact ridge posterior
/// mean: five Monte-Carlo standard errors `5 sd / sqrt(POSTERIOR_DRAWS)`, with `sd` the
/// posterior sd of the treatment coefficient, `sqrt(sigma_hat^2 [A^-1]_tt)` for the ridge normal
/// matrix `A` and `sigma_hat^2 = RSS / (n - 2)` at the posterior mean, times `sqrt(1.1)` for the
/// heavier tails of the marginal posterior under the inverse-gamma noise variance (variance
/// factor `nu / (nu - 2)`, about 1.06 at 38 degrees of freedom).
fn mean_tolerance() -> f64 {
    let (treatment, outcome) = rows();
    let lambda = 1.0 / (PRIOR_SCALE * PRIOR_SCALE);
    let n = treatment.len() as f64;
    let sum_t: f64 = treatment.iter().sum();
    let sum_y: f64 = outcome.iter().sum();
    let effect = ridge_treatment_effect(&treatment, &outcome, PRIOR_SCALE);
    let intercept = (sum_y - sum_t * effect) / (n + lambda);
    let rss: f64 =
        treatment.iter().zip(&outcome).map(|(t, y)| (y - intercept - effect * t).powi(2)).sum();
    let (a, b, d) = (n + lambda, sum_t, sum_t + lambda);
    let sd = (rss / (n - 2.0) * a / (a * d - b * b)).sqrt();
    5.0 * sd * 1.1_f64.sqrt() / f64::from(POSTERIOR_DRAWS).sqrt()
}

fn spec(support: GraphImputationSupport, variables: usize) -> GraphImputationSpec {
    GraphImputationSpec {
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        support,
        imputation: ImputationSpec::new().with_imputations(2).with_iterations(2).with_seed(17),
        domains: Arc::from(&[1u8, 0, 0][..variables]),
        posterior_draws: POSTERIOR_DRAWS,
        prior_scale: PRIOR_SCALE,
        execution_seed: 19,
    }
}

fn check(point: &antecedent::analysis::graph_imputation::GraphImputationPoint, truth: f64) {
    let tolerance = mean_tolerance();
    assert!(
        (point.mean - truth).abs() < tolerance,
        "mean {} differs from the closed form {truth} by more than {tolerance}",
        point.mean
    );
    assert!(point.unidentified_by_table.iter().all(|mass| mass.abs() < f64::EPSILON));
    // The interval is the 2.5% and 97.5% nearest-rank quantiles of the same pooled draws, so it
    // brackets both the reported mean and the closed form, and its measurement is read, not
    // gated.
    let (lower, upper) = point.interval().unwrap();
    assert!(lower < point.mean && point.mean < upper, "[{lower}, {upper}] vs {}", point.mean);
    assert!(lower < truth && truth < upper, "[{lower}, {upper}] vs {truth}");
    let _ = point.measurement();
}

#[test]
fn a_covariate_with_imputed_cells_cannot_move_a_root_treatment_mixture() {
    let (treatment, outcome) = rows();
    let truth = ridge_treatment_effect(&treatment, &outcome, PRIOR_SCALE);
    // A covariate unrelated to the design, with every fourth cell missing so the chained
    // equations must fill it. Treatment is a root in every retained graph, so the identifying
    // adjustment set is empty in all six and the mixture mean equals the two-variable answer
    // whatever weight each graph receives.
    let covariate: Vec<f64> = (0..ROWS)
        .map(|row| if row % 4 == 3 { f64::NAN } else { ((row * 7) % 11) as f64 / 11.0 - 0.5 })
        .collect();
    let data = TabularData::from_f64_columns([
        ("t", &treatment[..]),
        ("y", &outcome[..]),
        ("x", &covariate[..]),
    ])
    .unwrap();
    let ctx = ExecutionContext::for_tests(19);
    let plan = CompiledGraphImputation::compile(
        data,
        &spec(GraphImputationSupport::TreatmentRootDirectEffect, 3),
        &ctx,
    )
    .unwrap();
    check(&plan.execute(&ctx).unwrap(), truth);
}
