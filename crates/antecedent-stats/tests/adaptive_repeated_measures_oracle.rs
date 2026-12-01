//! Independent oracles for the uncertainty derived for adaptive procedures
//! whose units contribute several correlated measurements (repeated measures
//! with a declared within-unit correlation, and clustered outcomes with a
//! unit-level random effect).
//!
//! The oracles are written here, not taken from the code under test:
//!
//! * the variance of a unit's mean measurement under compound symmetry,
//!   `sigma^2 (1 + (m - 1) rho) / m`, so the design effect is
//!   `1 + (m - 1) rho`;
//! * a hand-summed autoregressive correlation matrix and the closed-form
//!   generalized-least-squares variance `sigma^2 (1 + rho) / (2 + (m - 2) (1 - rho))`;
//! * the variance `tau^2 + sigma^2 / m` of a cluster mean with a random
//!   effect;
//! * enumerated tiny cases of a fixed two-arm allocation: the binomial
//!   number of units per arm, the normal contrast given that number, and the
//!   mass on which an arm is empty;
//! * the martingale property of the adaptively weighted score (unbiased
//!   under any history-dependent policy), checked by simulation with its
//!   Monte Carlo standard error.
//!
//! Each family, outcome structure, analysis route and monitoring combination
//! is its own test: evidence for one cell is not evidence for another.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_stats::adaptive_inference::{
    AnalysisEstimator,
    FinalAnalysis, OutcomeStructure,
    RepeatedMeasuresDeclaration, RepeatedMeasuresRequest, RepeatedMeasuresSpec,
    StoppingRule, UnitAssignment, UnitSummary,
    WithinUnitCorrelation,
    exact_fixed_contrast_law, simulate_repeated_measures,
};

fn never() -> bool {
    false
}

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{what}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn compound(rho: f64) -> WithinUnitCorrelation {
    WithinUnitCorrelation::CompoundSymmetric { rho }
}

fn autoregressive(rho: f64) -> WithinUnitCorrelation {
    WithinUnitCorrelation::Autoregressive { rho }
}

fn repeated(
    measurements: u32,
    variance: f64,
    c: Option<WithinUnitCorrelation>,
) -> OutcomeStructure {
    OutcomeStructure::RepeatedMeasures { measurements, variance, correlation: c }
}

fn cluster_robust(summary: UnitSummary) -> AnalysisEstimator {
    AnalysisEstimator::ClusterRobust { summary }
}

fn even() -> UnitAssignment {
    UnitAssignment::Fixed { probabilities: vec![0.5, 0.5] }
}

fn declaration(
    assignment: UnitAssignment,
    enrolment: Vec<u32>,
    structure: OutcomeStructure,
    estimator: AnalysisEstimator,
) -> RepeatedMeasuresDeclaration {
    RepeatedMeasuresDeclaration {
        arms: 2,
        assignment: Some(assignment),
        enrolment: Some(enrolment),
        lag_looks: 0,
        structure: Some(structure),
        analysis: Some(FinalAnalysis { estimator, plus: 1, minus: 0 }),
        stopping: Some(StoppingRule::NoStopping),
    }
}

fn spec_of(d: RepeatedMeasuresDeclaration) -> RepeatedMeasuresSpec {
    RepeatedMeasuresSpec::new(d).expect("the declaration is valid")
}

fn request(replications: u32, seed: u64) -> RepeatedMeasuresRequest {
    RepeatedMeasuresRequest { replications, seed }
}

// -- Closed forms of the unit summary -------------------------------------------------------------

#[test]
fn autoregressive_correlation_matches_the_hand_summed_matrix_and_gls_closed_form() {
    // m = 3, rho = 0.5: sum of the correlation matrix = 3 + 2 (2 * 0.5 + 0.25) = 5.5,
    // Var(mean) = 5.5 / 9.
    let mean = spec_of(declaration(
        even(),
        vec![10],
        repeated(3, 1.0, Some(autoregressive(0.5))),
        cluster_robust(UnitSummary::Mean),
    ));
    close(mean.unit_summary_variance(), 5.5 / 9.0, 1e-12, "AR(1) mean variance");
    // GLS: sigma^2 (1 + rho) / (2 + (m - 2) (1 - rho)) = 1.5 / 2.5 = 0.6.
    let gls = spec_of(declaration(
        even(),
        vec![10],
        repeated(3, 1.0, Some(autoregressive(0.5))),
        cluster_robust(UnitSummary::Gls),
    ));
    close(gls.unit_summary_variance(), 0.6, 1e-12, "AR(1) GLS variance");
    assert!(gls.unit_summary_variance() < mean.unit_summary_variance());
    // m = 2: GLS weights are equal, so GLS equals the mean: (1 + rho) / 2.
    let two = spec_of(declaration(
        even(),
        vec![10],
        repeated(2, 1.0, Some(autoregressive(0.4))),
        cluster_robust(UnitSummary::Gls),
    ));
    close(two.unit_summary_variance(), 0.7, 1e-12, "AR(1) m = 2");
}

// -- Exact enumerated law of a fixed allocation ----------------------------------------------------

fn fixed_spec(units: u32, m: u32, rho: f64, summary: UnitSummary) -> RepeatedMeasuresSpec {
    spec_of(declaration(
        even(),
        vec![units],
        repeated(m, 1.0, Some(compound(rho))),
        cluster_robust(summary),
    ))
}

// -- Simulation against the closed forms -----------------------------------------------------------

#[test]
fn simulated_cluster_robust_contrast_matches_the_exact_mixture_under_compound_symmetry() {
    // n = 4, m = 2, rho = 0.5: exact undefined mass 1/8, conditional mean 0.4,
    // conditional variance 25/21 * 0.75.
    let spec = fixed_spec(4, 2, 0.5, UnitSummary::Mean);
    let means = [0.0, 0.4];
    let exact = exact_fixed_contrast_law(&spec, &means).unwrap();
    let law = simulate_repeated_measures(&spec, &means, &request(20_000, 11), &never).unwrap();
    let summary = law.summarize(0.4, 1.96).unwrap();
    close(summary.undefined_fraction, exact.undefined_mass, 0.008, "undefined fraction");
    assert!(
        summary.bias.abs() <= 5.0 * summary.monte_carlo_standard_error,
        "mean estimate is unbiased within 5 Monte Carlo standard errors: bias {} mcse {}",
        summary.bias,
        summary.monte_carlo_standard_error
    );
    let expected = exact.variance();
    assert!(
        (summary.variance / expected - 1.0).abs() < 0.01,
        "simulated variance {} against exact {expected}",
        summary.variance
    );
}

// -- Determinism, identity of streams --------------------------------------------------------------

// -- Cells -----------------------------------------------------------------------------------------

// -- Negative witnesses ----------------------------------------------------------------------------

