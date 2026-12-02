//! Smoothed dose-response transport grid: known-truth execution under both
//! sampling designs, exact-integration and oracle-score checks of the derivation, the
//! smoothing-bias diagnostic, one-family misspecification, support and request refusals,
//! the quadrature tolerance, invariances, the out-of-fold identity, the estimator menu,
//! the prepared lifecycle, the independently replayed artifact and the closed interval
//! route.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    reason = "integration test: exact replays compare bits and fixture counts are small"
)]

#[path = "smoothed_dose_dgp/mod.rs"]
mod dgp;

use antecedent::{PreparedSmoothedDose, StudyBuilder};
use antecedent_core::{ExecutionContext, SmoothedDoseTransportQuery};
use antecedent_estimate::smoothed_dose::{DoseBasis, SmoothedDoseEstimate};
use antecedent_estimate::{SmoothedDoseInput, SmoothedDoseOptions};
use antecedent_io::IoError;
use antecedent_learn::PredictionMap;
use dgp::{Design, Scenario, diagram, draw, query};

const GRID: [f64; 3] = [1.0, 2.0, 3.0];
const H: f64 = 0.5;

fn options() -> SmoothedDoseOptions {
    SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() }
}

fn prepare(
    query: SmoothedDoseTransportQuery,
    input: SmoothedDoseInput,
    options: SmoothedDoseOptions,
    seed: u64,
) -> Result<PreparedSmoothedDose, IoError> {
    let (diagram, names) = diagram();
    StudyBuilder::smoothed_dose_transport(
        diagram,
        query,
        input,
        options,
        names,
        &ExecutionContext::for_tests(seed),
    )
}

/// `E_K[(a + h u)^k]` for the Epanechnikov kernel: the moments `1, 0, 1/5, 0` of `u`.
fn kernel_power(a: f64, h: f64, k: usize) -> f64 {
    match k {
        0 => 1.0,
        1 => a,
        2 => a * a + h * h / 5.0,
        3 => a.powi(3) + 3.0 * a * h * h / 5.0,
        _ => unreachable!(),
    }
}

/// `E_K[(a + h u - c)_+]` in closed form: `h * 0.75 (1/4 - 2d/3 + d^2/2 - d^4/12)` with
/// `d = (c - a)/h` clipped to `[-1, 1]`.
fn kernel_hinge(a: f64, h: f64, c: f64) -> f64 {
    let d = ((c - a) / h).clamp(-1.0, 1.0);
    let base = h * 0.75 * (0.25 - 2.0 * d / 3.0 + d * d / 2.0 - d.powi(4) / 12.0);
    // For d < -1 the hinge is linear on the whole window: a - c exactly.
    if (c - a) / h < -1.0 { a - c } else { base }
}

/// The exact kernel integral of a stored linear outcome model at covariate `z`.
fn exact_nu(coefficients: &[f64], basis: &DoseBasis, a: f64, h: f64, z: f64) -> f64 {
    let degree = usize::from(basis.degree);
    let dose_terms: Vec<f64> = (1..=degree)
        .map(|k| kernel_power(a, h, k))
        .chain(basis.knots.iter().map(|c| kernel_hinge(a, h, *c)))
        .collect();
    let mut value = coefficients[0];
    for (d, m) in dose_terms.iter().enumerate() {
        value += coefficients[1 + d] * m;
    }
    value += coefficients[1 + dose_terms.len()] * z;
    if basis.interactions {
        for (d, m) in dose_terms.iter().enumerate() {
            value += coefficients[2 + dose_terms.len() + d] * m * z;
        }
    }
    value
}

fn exact_plug_in(
    result: &SmoothedDoseEstimate,
    input: &SmoothedDoseInput,
    basis: &DoseBasis,
    a: f64,
    h: f64,
) -> f64 {
    let target: Vec<usize> = (0..input.source.len()).filter(|i| !input.source[*i]).collect();
    let mut total = 0.0;
    for &i in &target {
        let fold = usize::from(result.folds.assignment[i]);
        let PredictionMap::Linear { coefficients, .. } = &result.models.outcome[fold].model else {
            panic!("a linear outcome model");
        };
        total += exact_nu(coefficients, basis, a, h, input.covariates[0][i]);
    }
    total / target.len() as f64
}

#[test]
fn quadrature_matches_exact_integration_and_the_oracle_score_is_centred() {
    antecedent::evidence_unit!("capability", "transport.smoothed_dose_response");
    // (a) The closed form psi_h agrees with independent numerical integration of the SCM:
    // a midpoint rule in the dose and Gauss-Hermite in the target covariate.
    let (nodes, weights) = antecedent_stats::special::gauss_hermite_standard_normal(20);
    for a in GRID {
        for h in [0.25, 0.5, 1.0] {
            let steps = 20_000;
            let mut numeric = 0.0;
            for (x, w) in nodes.iter().zip(&weights) {
                let z = Scenario::Good.target_law().0 + x;
                let mut inner = 0.0;
                for s in 0..steps {
                    let u = -1.0 + (f64::from(s) + 0.5) * 2.0 / f64::from(steps);
                    inner += 0.75 * (1.0 - u * u) * dgp::mean_outcome(Scenario::Good, a + h * u, z);
                }
                numeric += w * inner * 2.0 / f64::from(steps);
            }
            let closed = Scenario::Good.truth(a, h);
            assert!((numeric - closed).abs() < 1e-7, "a={a} h={h}: {numeric} vs {closed}");
        }
    }
    // (b) The estimator's quadrature of every stored fold model equals the model's exact
    // kernel integral. Every window is split at the knots inside it, so each piece is a
    // polynomial of degree at most 3 and both rules are exact; with knots inside every
    // window (and every half-bandwidth window) the hinge integral is exact too.
    let input = draw(Design::IndependentSamples, Scenario::Good, 2000, 1500, 3);
    for basis in [
        DoseBasis::default(),
        DoseBasis { degree: 3, knots: vec![], interactions: true },
        DoseBasis { degree: 2, knots: vec![0.8, 2.1, 2.9], interactions: true },
        DoseBasis { degree: 1, knots: vec![1.1, 1.95, 2.05, 3.3], interactions: false },
    ] {
        let opts =
            SmoothedDoseOptions { basis: basis.clone(), quadrature_tolerance: 1e-300, ..options() };
        let q = query(&GRID, H);
        let prepared = prepare(q, input.clone(), opts, 3).unwrap();
        let fit = prepared.estimate(&ExecutionContext::for_tests(3)).unwrap();
        let result = fit.estimate();
        for point in &result.grid {
            let inside = basis.knots.iter().filter(|k| (**k - point.dose).abs() < H).count();
            assert_eq!(point.quadrature.pieces, inside + 1, "{basis:?}");
            assert!(point.quadrature.exact && point.quadrature.max_row_error < 1e-12);
            let exact = exact_plug_in(result, &input, &basis, point.dose, H);
            assert!(
                (point.plug_in - exact).abs() < 1e-10,
                "{}: {} vs {exact}",
                point.dose,
                point.plug_in
            );
            let half = exact_plug_in(result, &input, &basis, point.dose, H / 2.0);
            assert!(
                (point.smoothing_bias.half_bandwidth_difference - (exact - half)).abs() < 1e-10
            );
        }
    }
    // (c) The oracle score - true mu, true membership odds, known density - is centred on
    // psi_h: the composed score has mean zero at the truth (independent samples, where
    // P(S=1 | z) = n1 phi(z) / (n1 phi(z) + n0 phi(z - m))).
    let (n1, n0) = (40_000usize, 30_000usize);
    let big = draw(Design::IndependentSamples, Scenario::Good, n1, n0, 17);
    let (m, _) = Scenario::Good.target_law();
    for a in GRID {
        let mut total = 0.0;
        let mut squares = Vec::new();
        for i in 0..big.source.len() {
            let z = big.covariates[0][i];
            if big.source[i] {
                let ratio = (n0 as f64 / n1 as f64) * (m * z - m * m / 2.0).exp();
                let dose = big.dose[i];
                let u = (dose - a) / H;
                let k = if u.abs() <= 1.0 { 0.75 * (1.0 - u * u) / H } else { 0.0 };
                let term = ratio * k / big.dose_density[i]
                    * (big.outcome[i] - dgp::mean_outcome(Scenario::Good, dose, z));
                total += term;
                squares.push(term);
            } else {
                let nu = a * a + H * H / 5.0 + z * (1.0 + a / 2.0);
                total += nu;
                squares.push(nu - Scenario::Good.truth(a, H));
            }
        }
        let oracle = total / n0 as f64;
        let se = squares.iter().map(|t| t * t).sum::<f64>().sqrt() / n0 as f64;
        let truth = Scenario::Good.truth(a, H);
        assert!((oracle - truth).abs() < 4.0 * se, "a={a}: {oracle} vs {truth} (se {se})");
        assert!(se < 0.05);
    }
}

/// The prepared Rust interval's two pointwise endpoints equal independently calculated type-7
/// quantiles from the 199 retained whole-fit replicates, and its point equals the separately
/// published fit.
#[test]
fn bootstrap_endpoints_equal_the_percentiles_of_the_facade_replicates() {
    antecedent::evidence_unit!("capability", "transport.smoothed_dose_response");
    let ctx = ExecutionContext::for_tests(9);
    let grid = [1.5, 2.5];
    let input = draw(Design::IndependentSamples, Scenario::Good, 500, 350, 21);
    let opts = SmoothedDoseOptions { bootstrap: 199, coverage_level: 0.95, ..options() };
    let prepared = prepare(query(&grid, H), input, opts, 9).unwrap();
    let interval = prepared.interval(&ctx).unwrap();
    assert_eq!(interval.unit().as_str(), "transport.smoothed_dose_response");
    let point = prepared.estimate(&ctx).unwrap();
    assert_eq!(interval.point(), point.estimate());
    assert_eq!(interval.uncertainty_reason(), None);
    assert_eq!(interval.replicates().len(), 199);
    for (dose, endpoints) in interval.intervals().iter().enumerate() {
        let mut draws: Vec<_> =
            interval.replicates().iter().map(|(_, values)| values[dose]).collect();
        draws.sort_by(f64::total_cmp);
        // The fractional ranks for 199 draws are 4.95 and 193.05.
        let lo = draws[4] + 0.95 * (draws[5] - draws[4]);
        let hi = draws[193] + 0.05 * (draws[194] - draws[193]);
        let (reported_lo, reported_hi) = endpoints.unwrap();
        assert!((reported_lo - lo).abs() < 1e-12, "dose {dose} lower");
        assert!((reported_hi - hi).abs() < 1e-12, "dose {dose} upper");
    }
}
