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

use antecedent::{PreparedSmoothedDose, StudyBuilder, consume_smoothed_dose_artifact};
use antecedent_core::{
    ExecutionContext, NonZeroThreadCount, Parallelism, SmoothedDoseTransportQuery,
};
use antecedent_estimate::smoothed_dose::{
    DoseBasis, SmoothedDoseEstimate, evaluate_smoothed_dose_models, smoothed_dose_bootstrap_groups,
    smoothed_dose_fold_assignment, smoothed_dose_replicate, smoothed_dose_workspace_bytes,
};
use antecedent_estimate::{
    EstimationError, LearnerSpec, LinearSpec, SmoothedDoseInput, SmoothedDoseOptions,
    smoothed_dose_interval_internal,
};
use antecedent_identify::{TransportIdentification, TransportIdentifier};
use antecedent_io::IoError;
use antecedent_io::smoothed_dose_artifact::{
    SmoothedDoseArtifactError as Refusal, SmoothedDoseArtifactWire, SmoothedDoseConsumeLimits,
};
use antecedent_learn::{PredictionMap, PredictionNode};
use dgp::{Design, Scenario, diagram, draw, query};

const DESIGNS: [Design; 2] = [Design::NestedCohort, Design::IndependentSamples];
const GRID: [f64; 3] = [1.0, 2.0, 3.0];
const H: f64 = 0.5;

fn options() -> SmoothedDoseOptions {
    SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() }
}

fn identify(query: &SmoothedDoseTransportQuery) -> TransportIdentification {
    let (diagram, _) = diagram();
    TransportIdentifier::new().identify(&diagram, &query.transport_query()).unwrap()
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

fn refused_code(error: IoError) -> (&'static str, String) {
    match error {
        IoError::Refused { code, message } => (code, message),
        other => panic!("expected a coded refusal, got {other}"),
    }
}

fn estimation_refusal(error: &EstimationError) -> (&'static str, &str) {
    match error {
        EstimationError::Refused { code, message } => (code, message.as_str()),
        other => panic!("expected a coded refusal, got {other:?}"),
    }
}

fn estimate(
    design: Design,
    scenario: Scenario,
    grid: &[f64],
    h: f64,
    n: (usize, usize),
    options: &SmoothedDoseOptions,
    seed: u64,
) -> Result<SmoothedDoseEstimate, EstimationError> {
    let q = query(grid, h);
    let input = draw(design, scenario, n.0, n.1, seed);
    antecedent_estimate::estimate_smoothed_dose(
        &identify(&q),
        &q,
        &input,
        options,
        &ExecutionContext::for_tests(seed),
    )
}

#[test]
fn known_truth_curve_under_both_designs() {
    for design in DESIGNS {
        let builder_query = query(&GRID, H);
        let builder_rows = draw(design, Scenario::Good, 4000, 3000, 11);
        let prepared = prepare(builder_query, builder_rows, options(), 11).unwrap();
        // The prepared plan owns its rows and certificate; nothing else is kept.
        let plan = prepared.estimate(&ExecutionContext::for_tests(11)).unwrap();
        let result = plan.estimate();
        assert_eq!(result.grid.len(), GRID.len());
        for point in &result.grid {
            let truth = Scenario::Good.truth(point.dose, H);
            assert!(
                (point.estimate - truth).abs() < 0.2,
                "{design:?} a={}: {} vs {truth}",
                point.dose,
                point.estimate
            );
            // Numerical error, smoothing bias and sampling diagnostics are separate records.
            assert!(point.quadrature.estimate_error < 1e-9, "{:?}", point.quadrature);
            assert_eq!((point.quadrature.nodes, point.quadrature.check_nodes), (16, 32));
            assert!(point.influence_se_diagnostic > 0.0 && point.influence_se_diagnostic < 0.2);
            assert!(point.support.effective_sample_size > 100.0);
            assert!((point.plug_in + point.augmentation - point.estimate).abs() < 1e-12);
        }
        assert_eq!(result.uncertainty.status, "point_only");
        assert!(!result.uncertainty.available());
        // Provider provenance for every fitted nuisance, the fold scheme and overlap.
        assert_eq!(result.provenance.len(), 2 * 3);
        assert!(result.provenance.iter().all(|p| !p.implementation.is_empty()));
        assert_eq!(result.folds.scheme, "stratified_seeded_source_and_target");
        assert_eq!(result.folds.assignment.len(), 7000);
        assert!(result.overlap.probability_min > 0.05 && result.overlap.max_odds_weight > 1.0);
        assert!(
            result.diagnostics.outcome_rmse < 1.2 && result.diagnostics.membership_logloss > 0.0
        );
        // The augmentation is exactly the inverse-odds, inverse-density residual sum over
        // the source rows, recomputed here from the fitted out-of-fold nuisances and the
        // design's own density function (not the stored densities): a constant odds weight
        // or a wrong density moves it.
        let rows = &plan.wire().input;
        let q = query(&GRID, H);
        let fitted = evaluate_smoothed_dose_models(
            &q,
            rows,
            &options(),
            &result.folds.assignment,
            &result.models,
            &ExecutionContext::for_tests(11),
        )
        .unwrap();
        let n0 = rows.source.iter().filter(|s| !**s).count() as f64;
        for point in &result.grid {
            let mut sum = 0.0;
            for i in (0..rows.source.len()).filter(|i| rows.source[*i]) {
                let (p, z, dose) = (fitted.membership[i], rows.covariates[0][i], rows.dose[i]);
                let u = (dose - point.dose) / H;
                let k = if u.abs() <= 1.0 { 0.75 * (1.0 - u * u) / H } else { 0.0 };
                sum += (1.0 - p) / p * k / dgp::dose_density(dose, z)
                    * (rows.outcome[i] - fitted.mu_observed[i]);
            }
            let recomputed = sum / n0;
            assert!(
                (recomputed - point.augmentation).abs() < 1e-9 * (1.0 + recomputed.abs()),
                "{design:?} a={}: {recomputed} vs {}",
                point.dose,
                point.augmentation
            );
            assert!(point.augmentation.abs() > 1e-4, "a non-trivial augmentation");
        }
    }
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

#[test]
fn smoothing_bias_is_reported_apart_and_the_estimate_targets_psi_h() {
    let h = 1.2;
    for design in DESIGNS {
        let result =
            estimate(design, Scenario::Good, &[2.0], h, (8000, 6000), &options(), 23).unwrap();
        let point = &result.grid[0];
        let psi_h = Scenario::Good.truth(2.0, h);
        let psi_0 = Scenario::Good.point_curve(2.0);
        // The gap psi_h - psi_0 = h^2/5 = 0.288 is detected: the estimate is psi_h's.
        assert!((point.estimate - psi_h).abs() < 0.08, "{design:?}: {} vs {psi_h}", point.estimate);
        assert!((point.estimate - psi_0).abs() > 0.2, "{design:?}: {} vs {psi_0}", point.estimate);
        // The plug-in half-bandwidth difference matches its closed form 3 h^2 / 20 for a
        // curve quadratic in the dose, and 4/3 of it recovers h^2 / 5.
        let bias = &point.smoothing_bias;
        assert!((bias.half_bandwidth_difference - 3.0 * h * h / 20.0).abs() < 0.03, "{bias:?}");
        assert!((bias.local_quadratic_bias - h * h / 5.0).abs() < 0.04, "{bias:?}");
        assert!(
            (bias.local_quadratic_bias - 4.0 / 3.0 * bias.half_bandwidth_difference).abs() < 1e-12
        );
        // The diagnostic is never added: the estimate is plug-in plus augmentation only.
        assert_eq!(point.estimate, point.plug_in + point.augmentation);
    }
}

/// The weighting-only comparator with the fitted out-of-fold odds:
/// `(1/n_0) sum_S omega_hat K_h(a - A) Y / pi`, which relies on the membership model alone.
fn weighting_only(input: &SmoothedDoseInput, membership: &[f64], a: f64, h: f64) -> f64 {
    let n0 = input.source.iter().filter(|s| !**s).count() as f64;
    (0..input.source.len())
        .filter(|i| input.source[*i])
        .map(|i| {
            let u = (input.dose[i] - a) / h;
            let k = if u.abs() <= 1.0 { 0.75 * (1.0 - u * u) / h } else { 0.0 };
            (1.0 - membership[i]) / membership[i] * k * input.outcome[i] / input.dose_density[i]
        })
        .sum::<f64>()
        / n0
}

/// The point under two mutants of the residual weight, from the same out-of-fold
/// nuisances: `(constant odds n_0/n_1, constant density 1/4 = uniform on [0, 4])`.
fn mutant_estimates(
    input: &SmoothedDoseInput,
    membership: &[f64],
    mu_observed: &[f64],
    point: &antecedent_estimate::smoothed_dose::SmoothedDoseGridPoint,
) -> (f64, f64) {
    let n0 = input.source.iter().filter(|s| !**s).count() as f64;
    let n1 = input.source.len() as f64 - n0;
    let (mut odds, mut density) = (0.0, 0.0);
    for i in (0..input.source.len()).filter(|i| input.source[*i]) {
        let u = (input.dose[i] - point.dose) / H;
        let k = if u.abs() <= 1.0 { 0.75 * (1.0 - u * u) / H } else { 0.0 };
        let residual = input.outcome[i] - mu_observed[i];
        odds += n0 / n1 * k / input.dose_density[i] * residual;
        density += (1.0 - membership[i]) / membership[i] * k / 0.25 * residual;
    }
    (point.plug_in + odds / n0, point.plug_in + density / n0)
}

/// What this shows: model double robustness, one nuisance wrong at a time, at off-centre
/// grid doses where both the covariate shift and the dose-density tilt matter, with a
/// tolerance of four influence-function standard errors.
///
/// * Outcome wrong, membership right (`Robust`: the truth has a `z a^2` term, the fit is
///   linear in the dose with interactions, so the fit's error `(1 + z) r(t)` varies with
///   `z`). The composed estimator is within tolerance; the plug-in is not. On the same
///   fitted nuisances, a constant odds weight (membership ignored) leaves the tolerance
///   at three or more doses and a constant dose density in the residual weight at one or
///   more (asserted), so this case sees both.
/// * Membership wrong, outcome right (`RobustVarianceShift`: a linear logistic against
///   log odds quadratic in `z`). The composed estimator is within tolerance while the
///   weighting-only estimator that uses the same fitted odds is visibly wrong, so the
///   odds really are wrong.
///
/// Both wrong at once is outside the claim and is not asserted.
#[test]
#[allow(clippy::too_many_lines, reason = "two robustness cases under two designs")]
fn misspecified_nuisance_cases_match_only_the_claimed_robustness() {
    let grid = [0.75, 1.5, 2.5, 3.25];
    let q = query(&grid, H);
    let id = identify(&q);
    for design in DESIGNS {
        // Outcome family wrong, membership right.
        let scenario = Scenario::Robust;
        let wrong_outcome = SmoothedDoseOptions {
            basis: DoseBasis { degree: 1, knots: vec![], interactions: true },
            min_membership_probability: 0.01,
            ..options()
        };
        let input = draw(design, scenario, 60_000, 45_000, 41);
        let ctx = ExecutionContext::for_tests(41);
        let result =
            antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &wrong_outcome, &ctx)
                .unwrap();
        let fitted = evaluate_smoothed_dose_models(
            &q,
            &input,
            &wrong_outcome,
            &result.folds.assignment,
            &result.models,
            &ctx,
        )
        .unwrap();
        let (mut plug_in_misses, mut constant_odds_misses, mut constant_density_misses) = (0, 0, 0);
        for point in &result.grid {
            let truth = scenario.truth(point.dose, H);
            let se = point.influence_se_diagnostic;
            assert!(se > 0.0 && se < 0.08, "{design:?} a={}: se {se}", point.dose);
            let tolerance = 4.0 * se;
            eprintln!(
                "outcome-wrong {design:?} a={}: estimate {:+.4} plug-in {:+.4} se {se:.4}",
                point.dose,
                point.estimate - truth,
                point.plug_in - truth
            );
            assert!(
                (point.estimate - truth).abs() < tolerance,
                "{design:?} a={}: {} vs {truth} (tolerance {tolerance})",
                point.dose,
                point.estimate
            );
            if (point.plug_in - truth).abs() > 2.5 * tolerance {
                plug_in_misses += 1;
            }
            // The two mutants of the residual weight, on the same fitted nuisances: a
            // constant odds weight (membership ignored) and a constant (uniform) dose
            // density in place of the known pi.
            let (constant_odds, constant_density) =
                mutant_estimates(&input, &fitted.membership, &fitted.mu_observed, point);
            if (constant_odds - truth).abs() > tolerance {
                constant_odds_misses += 1;
            }
            if (constant_density - truth).abs() > tolerance {
                constant_density_misses += 1;
            }
            // The smoothing-bias diagnostic sees only the fitted curve: it is exactly zero
            // for a fit linear in the dose although the true curve bends ((1 + z) a^2).
            assert!(point.smoothing_bias.half_bandwidth_difference.abs() < 1e-9);
        }
        assert!(plug_in_misses >= 3, "{design:?}: the outcome plug-in is visibly wrong");
        // Each mutant fails this case (leaves the tolerance at some dose), so the case
        // sees both the membership weight and the known density.
        assert!(constant_odds_misses >= 3, "{design:?}: constant odds {constant_odds_misses}");
        assert!(
            constant_density_misses >= 1,
            "{design:?}: constant density {constant_density_misses}"
        );

        // Membership family wrong, outcome right.
        let scenario = Scenario::RobustVarianceShift;
        let input = draw(design, scenario, 20_000, 15_000, 42);
        let ctx = ExecutionContext::for_tests(42);
        let result =
            antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &options(), &ctx).unwrap();
        let fitted = evaluate_smoothed_dose_models(
            &q,
            &input,
            &options(),
            &result.folds.assignment,
            &result.models,
            &ctx,
        )
        .unwrap();
        for point in &result.grid {
            let truth = scenario.truth(point.dose, H);
            let se = point.influence_se_diagnostic;
            assert!(se > 0.0 && se < 0.25, "{design:?} a={}: se {se}", point.dose);
            let tolerance = 4.0 * se;
            let weighted = weighting_only(&input, &fitted.membership, point.dose, H);
            eprintln!(
                "membership-wrong {design:?} a={}: estimate {:+.4} weighting-only {:+.4} se {se:.4}",
                point.dose,
                point.estimate - truth,
                weighted - truth
            );
            assert!(
                (point.estimate - truth).abs() < tolerance,
                "{design:?} a={}: {} vs {truth} (tolerance {tolerance})",
                point.dose,
                point.estimate
            );
            assert!(
                (weighted - truth).abs() > 2.0 * tolerance,
                "{design:?} a={}: the fitted odds ({weighted}) are not visibly wrong ({truth})",
                point.dose
            );
        }
    }
}

#[test]
fn weak_overlap_and_thin_dose_support_refuse_rather_than_extrapolate() {
    for design in DESIGNS {
        let error = estimate(design, Scenario::WeakOverlap, &GRID, H, (1500, 1000), &options(), 3)
            .unwrap_err();
        let (code, message) = estimation_refusal(&error);
        assert_eq!(code, "transport_support_failure");
        assert!(
            message.starts_with(antecedent_core::reason_details::dose_response::MEMBERSHIP_OVERLAP),
            "{message}"
        );
    }
    let base = draw(Design::IndependentSamples, Scenario::Good, 1500, 1000, 4);
    let q = query(&GRID, H);
    let id = identify(&q);
    let check = |input: &SmoothedDoseInput, options: &SmoothedDoseOptions| {
        let error =
            antecedent_estimate::validate_smoothed_dose(&id, &q, input, options).unwrap_err();
        let (code, message) = estimation_refusal(&error);
        (code, message.split(':').next().unwrap().to_owned())
    };
    assert!(antecedent_estimate::validate_smoothed_dose(&id, &q, &base, &options()).is_ok());
    // A known density below the declared floor, then invalid densities and doses.
    let mut floored = base.clone();
    floored.dose_density[0] = 1e-4;
    assert_eq!(
        check(&floored, &options()),
        (
            "transport_support_failure",
            antecedent_core::reason_details::dose_response::DOSE_DENSITY_FLOOR.into()
        )
    );
    for edit in [
        |i: &mut SmoothedDoseInput| i.dose_density[1] = 0.0,
        |i: &mut SmoothedDoseInput| i.dose_density[1] = f64::NAN,
        |i: &mut SmoothedDoseInput| i.dose[1] = 4.5,
    ] {
        let mut invalid = base.clone();
        edit(&mut invalid);
        assert_eq!(
            check(&invalid, &options()),
            (
                "transport_support_failure",
                antecedent_core::reason_details::dose_response::DOSE_DENSITY_INVALID.into()
            )
        );
    }
    // Thin local support: move all but eight source doses out of the window at a = 2.
    let mut thin = base.clone();
    let mut kept = 0;
    for i in 0..thin.source.len() {
        if thin.source[i] && (thin.dose[i] - 2.0).abs() < H {
            if kept < 8 {
                kept += 1;
            } else {
                thin.dose[i] = if thin.dose[i] < 2.0 { thin.dose[i] - H } else { thin.dose[i] + H };
            }
        }
    }
    let loose = SmoothedDoseOptions { min_distinct_doses: 2, ..options() };
    assert_eq!(
        check(&thin, &loose),
        (
            "transport_support_failure",
            antecedent_core::reason_details::dose_response::LOCAL_DOSE_ESS.into()
        )
    );
    // A too-discrete dose: rounded to integers, one dose value carries all weight at 2.
    let mut discrete = base;
    for i in 0..discrete.source.len() {
        if discrete.source[i] {
            discrete.dose[i] = discrete.dose[i].round();
        }
    }
    assert_eq!(
        check(&discrete, &options()),
        (
            "treatment_support_too_discrete",
            antecedent_core::reason_details::dose_response::DOSE_TOO_DISCRETE.into()
        )
    );
}

#[test]
#[allow(clippy::too_many_lines, reason = "one refusal per assertion group")]
fn requests_outside_the_cell_refuse_with_their_details() {
    let base = draw(Design::IndependentSamples, Scenario::Good, 1500, 1000, 8);
    let detail = |error: IoError| {
        let (code, message) = refused_code(error);
        (code, message.split(':').next().unwrap().to_owned())
    };
    // An extrapolative grid window (no boundary kernels).
    assert_eq!(
        detail(prepare(query(&[3.8], H), base.clone(), options(), 1).unwrap_err()),
        (
            "transport_support_failure",
            antecedent_core::reason_details::dose_response::GRID_OUTSIDE_DOSE_SUPPORT.into()
        )
    );
    assert_eq!(
        detail(prepare(query(&[0.4], H), base.clone(), options(), 1).unwrap_err()).1,
        antecedent_core::reason_details::dose_response::GRID_OUTSIDE_DOSE_SUPPORT
    );
    // An estimated density.
    let mut estimated = query(&GRID, H);
    estimated.density_provenance = "estimated".into();
    assert_eq!(
        detail(prepare(estimated, base.clone(), options(), 1).unwrap_err()),
        (
            "route_not_supported",
            antecedent_core::reason_details::dose_response::ESTIMATED_DOSE_DENSITY.into()
        )
    );
    // A non-portable learner.
    let neural = SmoothedDoseOptions {
        outcome: LearnerSpec::NeuralNet(antecedent_estimate::NeuralSpec::default()),
        ..options()
    };
    assert_eq!(
        detail(prepare(query(&GRID, H), base.clone(), neural, 1).unwrap_err()),
        (
            "route_not_supported",
            antecedent_core::reason_details::dose_response::LEARNER_NOT_PORTABLE.into()
        )
    );
    // Named targets, sampling designs and kernels.
    let parse = |r: Result<(), EstimationError>| {
        let e = r.unwrap_err();
        let (code, message) = estimation_refusal(&e);
        (code, message.split(':').next().unwrap().to_owned())
    };
    for target in ["point_curve", "stochastic", "coarsened", "incremental", "derivative"] {
        assert_eq!(
            parse(antecedent_estimate::smoothed_dose::parse_smoothed_dose_target(target)),
            (
                "route_not_supported",
                antecedent_core::reason_details::dose_response::TARGET_NOT_SMOOTHED.into()
            )
        );
    }
    for target in ["cate", "simultaneous_band"] {
        assert_eq!(
            parse(antecedent_estimate::smoothed_dose::parse_smoothed_dose_target(target)),
            (
                "route_not_supported",
                antecedent_core::reason_details::dose_response::CATE_OR_SIMULTANEOUS.into()
            )
        );
    }
    assert!(
        antecedent_estimate::smoothed_dose::parse_smoothed_dose_target("smoothed_dose_response")
            .is_ok()
    );
    assert_eq!(
        parse(
            antecedent_estimate::smoothed_dose::parse_smoothed_dose_sampling("clustered")
                .map(|_| ())
        ),
        (
            "sampling_dependence_unknown",
            antecedent_core::reason_details::dose_response::NON_IID_DESIGN.into()
        )
    );
    assert_eq!(
        parse(antecedent_estimate::smoothed_dose::parse_smoothing_kernel("gaussian").map(|_| ())),
        (
            "route_not_supported",
            antecedent_core::reason_details::dose_response::KERNEL_NOT_SUPPORTED.into()
        )
    );
    // The size bounds are recorded reference points, not ceilings: a request past each one still
    // validates (the workspace estimate bounds it), while the node set and the degree floor refuse.
    let q = query(&GRID, H);
    let id = identify(&q);
    let validate =
        |q: &SmoothedDoseTransportQuery, input: &SmoothedDoseInput, o: &SmoothedDoseOptions| {
            antecedent_estimate::validate_smoothed_dose(&id, q, input, o)
        };
    let bounds_refused = |r: Result<(), EstimationError>| {
        matches!(&r, Err(EstimationError::Refused { code: "route_not_supported", message })
            if message.starts_with(antecedent_core::reason_details::dose_response::BOUNDS_EXCEEDED))
    };
    let grid16: Vec<f64> = (0..16).map(|i| 0.5 + 3.0 * f64::from(i) / 15.0).collect();
    let grid17: Vec<f64> = (0..17).map(|i| 0.5 + 3.0 * f64::from(i) / 16.0).collect();
    assert!(validate(&query(&grid16, H), &base, &options()).is_ok());
    assert!(validate(&query(&grid17, H), &base, &options()).is_ok());
    for (at_reference, past_reference) in [
        (
            SmoothedDoseOptions { folds: 20, ..options() },
            SmoothedDoseOptions { folds: 21, ..options() },
        ),
        (
            SmoothedDoseOptions { bootstrap: 2000, ..options() },
            SmoothedDoseOptions { bootstrap: 2001, ..options() },
        ),
        (
            SmoothedDoseOptions {
                basis: DoseBasis { degree: 3, ..DoseBasis::default() },
                ..options()
            },
            SmoothedDoseOptions {
                basis: DoseBasis { degree: 4, ..DoseBasis::default() },
                ..options()
            },
        ),
        (
            SmoothedDoseOptions {
                basis: DoseBasis {
                    knots: (1..=8).map(|k| 0.4 * f64::from(k)).collect(),
                    ..DoseBasis::default()
                },
                ..options()
            },
            SmoothedDoseOptions {
                basis: DoseBasis {
                    knots: (1..=9).map(|k| 0.4 * f64::from(k)).collect(),
                    ..DoseBasis::default()
                },
                ..options()
            },
        ),
    ] {
        assert!(validate(&q, &base, &at_reference).is_ok(), "{at_reference:?}");
        assert!(validate(&q, &base, &past_reference).is_ok(), "{past_reference:?}");
    }
    assert!(
        validate(&q, &base, &SmoothedDoseOptions { quadrature_nodes: 32, ..options() }).is_ok()
    );
    for refused in [
        SmoothedDoseOptions { quadrature_nodes: 64, ..options() },
        SmoothedDoseOptions { quadrature_nodes: 8, ..options() },
        SmoothedDoseOptions { folds: 65_536, ..options() },
        SmoothedDoseOptions { basis: DoseBasis { degree: 0, ..DoseBasis::default() }, ..options() },
    ] {
        assert!(bounds_refused(validate(&q, &base, &refused)), "{refused:?}");
    }
    // Rows: past the reference of 200000 rows the request still validates.
    let rows = |n: usize| {
        let mut big = draw(Design::IndependentSamples, Scenario::Good, n - n / 3, n / 3, 9);
        big.sampling = antecedent_estimate::TrialSampling::IndependentSamples;
        big
    };
    assert!(validate(&q, &rows(200_000), &options()).is_ok());
    assert!(validate(&q, &rows(200_001), &options()).is_ok());
    // Covariates: a certificate that really standardizes over 256 covariates validates, and so
    // does one over 257.
    let wide = |k: usize| {
        let mut graph = antecedent_graph::Admg::with_variables(k as u32 + 2);
        for from in 0..=k {
            graph
                .insert_directed(
                    antecedent_graph::DenseNodeId::from_raw(from as u32),
                    antecedent_graph::DenseNodeId::from_raw(k as u32 + 1),
                )
                .unwrap();
        }
        let selected: Vec<_> = (0..k as u32).map(antecedent_core::VariableId::from_raw).collect();
        let diagram = antecedent_graph::SelectionDiagram::try_new(graph, selected).unwrap();
        let wide_query = SmoothedDoseTransportQuery {
            dose: antecedent_core::VariableId::from_raw(k as u32),
            outcome: antecedent_core::VariableId::from_raw(k as u32 + 1),
            ..query(&GRID, H)
        };
        let id =
            TransportIdentifier::new().identify(&diagram, &wide_query.transport_query()).unwrap();
        let mut rows = base.clone();
        rows.features = (0..k as u32).collect();
        rows.covariates =
            (0..k).map(|j| base.covariates[0].iter().map(|z| z + j as f64).collect()).collect();
        antecedent_estimate::validate_smoothed_dose(&id, &wide_query, &rows, &options())
    };
    assert!(wide(256).is_ok(), "{:?}", wide(256));
    assert!(wide(257).is_ok(), "{:?}", wide(257));
    // A replicate request below the floor keeps the point and withholds the interval.
    let below = SmoothedDoseOptions { bootstrap: 1, ..options() };
    let result = prepare(query(&GRID, H), base.clone(), below.clone(), 2)
        .unwrap()
        .estimate(&ExecutionContext::for_tests(2))
        .unwrap();
    let uncertainty = &result.estimate().uncertainty;
    assert_eq!(uncertainty.reason, "estimator_inference_mismatch");
    assert_eq!(
        uncertainty.detail.as_deref(),
        Some(antecedent_core::reason_details::dose_response::BOOTSTRAP_BELOW_FLOOR)
    );
    let error =
        smoothed_dose_interval_internal(&id, &q, &base, &below, &ExecutionContext::for_tests(2))
            .unwrap_err();
    assert_eq!(estimation_refusal(&error).0, "estimator_inference_mismatch");
}

/// A portable regression tree over the hinge design `[1, t, (t - 2.1)_+, z]`: for `z <= 0`
/// a step in the dose at `1.93` (not a knot, so splitting the window does not remove it),
/// for `z > 0` a constant.
fn step_tree(
    provenance: antecedent_learn::LearnerProvenance,
) -> antecedent_learn::PortablePredictor {
    let split = |feature, threshold, left, right| PredictionNode::Split {
        feature,
        threshold,
        inclusive: true,
        left,
        right,
        missing: right,
    };
    antecedent_learn::PortablePredictor {
        version: 1,
        columns: 4,
        provenance,
        model: PredictionMap::Trees {
            trees: vec![vec![
                split(3, 0.0, 1, 4),
                split(1, 1.93, 2, 3),
                PredictionNode::Leaf { value: Some(0.0) },
                PredictionNode::Leaf { value: Some(3.0) },
                PredictionNode::Leaf { value: Some(1.0) },
            ]],
            base: 0.0,
            average: false,
            logistic: false,
            probability: false,
        },
    }
}

/// What this shows: (a) a linear fit on a hinge basis is integrated exactly once every
/// window is split at the knot, so a kinked fitted curve never needs a tolerance; (b) a
/// fitted curve that is not piecewise polynomial between the split points (a step, as a
/// tree learner fits) is gated on the largest target-row difference of the two rules,
/// which refuses at a tolerance the grid-averaged difference would pass.
#[test]
fn a_kinked_fitted_curve_surfaces_its_quadrature_error_and_refuses_at_a_tight_tolerance() {
    let input = draw(Design::IndependentSamples, Scenario::Kinked, 3000, 2000, 31);
    let q = query(&[2.0], H);
    let id = identify(&q);
    let hinge = DoseBasis { degree: 1, knots: vec![2.1], interactions: false };
    let run = |nodes: usize, tolerance: f64| {
        let opts = SmoothedDoseOptions {
            basis: hinge.clone(),
            quadrature_nodes: nodes,
            quadrature_tolerance: tolerance,
            ..options()
        };
        antecedent_estimate::estimate_smoothed_dose(
            &id,
            &q,
            &input,
            &opts,
            &ExecutionContext::for_tests(31),
        )
    };
    // (a) The kink at 2.1 lies inside the window [1.5, 2.5]: two pieces, both rules exact,
    // the point equal to the closed-form hinge integral, no tolerance gated.
    for nodes in [16, 32] {
        let result = run(nodes, 1e-300).unwrap();
        let point = &result.grid[0];
        assert!(point.quadrature.exact, "{:?}", point.quadrature);
        assert_eq!(point.quadrature.pieces, 2);
        assert!(point.quadrature.max_row_error < 1e-12, "{:?}", point.quadrature);
        let exact = exact_plug_in(&result, &input, &hinge, 2.0, H);
        assert!((point.plug_in - exact).abs() < 1e-10, "{} vs {exact}", point.plug_in);
        let truth = 2.0 + 3.0 * kernel_hinge(2.0, H, 2.1) + 0.6;
        assert!((point.estimate - truth).abs() < 0.2, "{} vs {truth}", point.estimate);
    }
    // (b) Replace every fold's outcome model with a step-shaped tree and evaluate.
    let fitted = run(16, 1e-6).unwrap();
    let mut models = fitted.models.clone();
    for model in &mut models.outcome {
        *model = step_tree(model.provenance.clone());
    }
    let evaluate = |tolerance: f64| {
        let opts = SmoothedDoseOptions {
            basis: hinge.clone(),
            quadrature_tolerance: tolerance,
            ..options()
        };
        evaluate_smoothed_dose_models(
            &q,
            &input,
            &opts,
            &fitted.folds.assignment,
            &models,
            &ExecutionContext::for_tests(31),
        )
    };
    let loose = evaluate(1.0).unwrap();
    let record = &loose.grid[0].quadrature;
    assert!(!record.exact && record.pieces == 2, "{record:?}");
    // Rows with z > 0 see a constant curve and no error, so the grid-averaged difference
    // is strictly below the largest row difference.
    assert!(record.max_row_error > 1e-4, "{record:?}");
    assert!(record.estimate_error < 0.8 * record.max_row_error, "{record:?}");
    for tolerance in [f64::midpoint(record.estimate_error, record.max_row_error), 1e-9] {
        let error = evaluate(tolerance).unwrap_err();
        let (code, message) = estimation_refusal(&error);
        assert_eq!(code, "transport_numerical_failure");
        assert!(
            message
                .starts_with(antecedent_core::reason_details::dose_response::QUADRATURE_TOLERANCE),
            "{message}"
        );
    }
    assert!(evaluate(record.max_row_error).is_ok());
}

#[test]
fn thread_budget_changes_leave_seeded_results_identical() {
    let q = query(&[1.5, 2.5], H);
    let id = identify(&q);
    for design in DESIGNS {
        let input = draw(design, Scenario::Good, 300, 220, 21);
        let opts = SmoothedDoseOptions { bootstrap: 199, min_local_ess: 10.0, ..options() };
        let serial = ExecutionContext::for_tests(9);
        let mut parallel = ExecutionContext::for_tests(9);
        parallel.parallelism = Parallelism::bounded(NonZeroThreadCount::new(4).unwrap());
        let a = smoothed_dose_interval_internal(&id, &q, &input, &opts, &serial).unwrap();
        let b = smoothed_dose_interval_internal(&id, &q, &input, &opts, &parallel).unwrap();
        assert_eq!(a.replicates, b.replicates);
        assert_eq!(a.failures, b.failures);
        assert_eq!(a.intervals, b.intervals);
        assert_eq!(a.point, b.point);
        assert_eq!(a.replicates.len() + a.failures as usize, 199);
        assert!(a.replicates.windows(2).all(|w| w[0].0 < w[1].0));
        // The public point route is invariant too.
        let point = |ctx: &ExecutionContext| {
            antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &opts, ctx).unwrap()
        };
        assert_eq!(point(&serial), point(&parallel));
    }
}

#[test]
fn permuting_the_grid_permutes_the_results_bit_for_bit() {
    let forward = [1.0, 1.5, 2.0, 3.0];
    let permuted = [3.0, 1.0, 2.0, 1.5];
    let input = draw(Design::NestedCohort, Scenario::Good, 1500, 1000, 12);
    let run = |grid: &[f64]| {
        let q = query(grid, H);
        antecedent_estimate::estimate_smoothed_dose(
            &identify(&q),
            &q,
            &input,
            &options(),
            &ExecutionContext::for_tests(12),
        )
        .unwrap()
    };
    let a = run(&forward);
    let b = run(&permuted);
    for point in &b.grid {
        let same = a.grid.iter().find(|p| p.dose == point.dose).unwrap();
        assert_eq!(same, point, "grid dose {}", point.dose);
        assert_eq!(same.estimate.to_bits(), point.estimate.to_bits());
    }
    assert_eq!(b.grid.iter().map(|p| p.dose).collect::<Vec<_>>(), permuted);
    assert_eq!(a.models, b.models);
}

#[test]
fn the_bandwidth_is_part_of_the_estimand_identity() {
    let input = draw(Design::IndependentSamples, Scenario::Good, 3000, 2000, 14);
    let run = |h: f64| {
        let builder = prepare(query(&[2.0], h), input.clone(), options(), 14).unwrap();
        builder.estimate(&ExecutionContext::for_tests(14)).unwrap()
    };
    let (narrow, wide) = (run(0.4), run(1.0));
    // A different bandwidth is a different target: closed forms differ by (1 - 0.16)/5.
    let gap = Scenario::Good.truth(2.0, 1.0) - Scenario::Good.truth(2.0, 0.4);
    assert!((gap - 0.168).abs() < 1e-12);
    let moved = wide.estimate().grid[0].estimate - narrow.estimate().grid[0].estimate;
    assert!((moved - gap).abs() < 0.08, "{moved} vs {gap}");
    // The bandwidth is bound into the premises digest and the execution identity.
    assert_ne!(narrow.wire().premises_digest, wide.wire().premises_digest);
    assert_eq!(narrow.wire().data_digest, wide.wire().data_digest);
    assert_ne!(narrow.identity(), wide.identity());
    assert_eq!(narrow.wire().query.bandwidth, 0.4);
}

/// Refit one nuisance on `train` rows alone and return its portable map.
fn refit(
    design: &[f64],
    rows: usize,
    columns: usize,
    target: &[f64],
    train: &[usize],
    spec: LearnerSpec,
    task: antecedent_learn::PredictionTask,
) -> antecedent_learn::PortablePredictor {
    use antecedent_learn::{DesignView, RowSelection, TargetView, resolve_for};
    let ctx = ExecutionContext::for_tests(0);
    let view = DesignView::from_column_major(design, rows, columns).unwrap();
    let train: Vec<u64> = train.iter().map(|i| u64::try_from(*i).expect("row")).collect();
    resolve_for(spec, task)
        .unwrap()
        .fit(
            view.with_rows(RowSelection::new(&train)).unwrap(),
            TargetView::new(target),
            None,
            &ctx,
        )
        .unwrap()
        .portable()
        .unwrap()
}

/// Every stored fold model of `result` equals a refit on the rows outside that fold of
/// `input` alone (membership on `[1, z]`, outcome on the default basis of the source rows).
fn assert_models_out_of_fold(
    result: &SmoothedDoseEstimate,
    input: &SmoothedDoseInput,
    opts: &SmoothedDoseOptions,
) {
    use antecedent_learn::PredictionTask::{BinaryProbability, Regression};
    let n = input.source.len();
    let z = &input.covariates[0];
    let mut membership = vec![1.0; n];
    membership.extend_from_slice(z);
    let labels: Vec<f64> = input.source.iter().map(|s| f64::from(*s)).collect();
    let source: Vec<usize> = (0..n).filter(|i| input.source[*i]).collect();
    let m = source.len();
    let mut outcome = vec![1.0; m];
    let dose: Vec<f64> = source.iter().map(|i| input.dose[*i]).collect();
    let x: Vec<f64> = source.iter().map(|i| z[*i]).collect();
    outcome.extend(dose.iter());
    outcome.extend(dose.iter().map(|t| t * t));
    outcome.extend(x.iter());
    outcome.extend(dose.iter().zip(&x).map(|(t, v)| t * v));
    outcome.extend(dose.iter().zip(&x).map(|(t, v)| t * t * v));
    let y: Vec<f64> = source.iter().map(|i| input.outcome[*i]).collect();
    let folds = &result.folds.assignment;
    for k in 0..opts.folds {
        let outside: Vec<usize> = (0..n).filter(|i| usize::from(folds[*i]) != k).collect();
        let reference =
            refit(&membership, n, 2, &labels, &outside, opts.membership, BinaryProbability);
        assert_eq!(reference.model, result.models.membership[k].model, "membership fold {k}");
        let outside: Vec<usize> = (0..m).filter(|r| usize::from(folds[source[*r]]) != k).collect();
        let reference = refit(&outcome, m, 6, &y, &outside, opts.outcome, Regression);
        assert_eq!(reference.model, result.models.outcome[k].model, "outcome fold {k}");
    }
}

/// What this proves: every stored fold model is fitted on the other folds alone, and
/// editing a fold's own outcomes, covariates and doses leaves its models bit-identical.
/// The dose basis is a row-wise transform with no fitted statistic, so preprocessing
/// inside folds holds trivially today; a future full-sample transform would move the
/// models off the reference refit and fail this test.
#[test]
fn every_fold_model_is_fitted_out_of_fold_and_fold_edits_never_reach_it() {
    let q = query(&GRID, H);
    let id = identify(&q);
    let opts = options();
    let input = draw(Design::IndependentSamples, Scenario::Good, 900, 600, 4);
    let ctx = ExecutionContext::for_tests(4);
    let base = antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &opts, &ctx).unwrap();
    assert_eq!(base.folds.assignment, smoothed_dose_fold_assignment(&input, 3));
    assert_models_out_of_fold(&base, &input, &opts);
    // Edit everything about fold 0's own rows: outcomes, covariates and doses.
    let folds = base.folds.assignment.clone();
    let mut edited = input.clone();
    for i in 0..edited.source.len() {
        if folds[i] == 0 {
            if edited.source[i] {
                edited.outcome[i] += 100.0;
                edited.dose[i] = 4.0 - edited.dose[i];
            }
            edited.covariates[0][i] = 0.3 + 0.9 * edited.covariates[0][i];
        }
    }
    assert_eq!(smoothed_dose_fold_assignment(&edited, 3), folds);
    let moved = antecedent_estimate::estimate_smoothed_dose(&id, &q, &edited, &opts, &ctx).unwrap();
    // Fold 0's models never saw fold 0's rows: they are unchanged bit for bit.
    assert_eq!(moved.models.outcome[0], base.models.outcome[0]);
    assert_eq!(moved.models.membership[0], base.models.membership[0]);
    // The other folds train on the edited rows, so their models do move.
    assert_ne!(moved.models.outcome[1], base.models.outcome[1]);
    assert_ne!(moved.models.membership[2], base.models.membership[2]);
    assert_models_out_of_fold(&moved, &edited, &opts);
    // Perturb membership labels: source rows of fold 0 become target rows. Labels define
    // the fold strata, so the assignment is recomputed; the identity holds under it.
    let mut relabelled = input.clone();
    let flipped: Vec<usize> =
        (0..input.source.len()).filter(|i| folds[*i] == 0 && input.source[*i]).take(20).collect();
    assert_eq!(flipped.len(), 20);
    for &i in &flipped {
        relabelled.source[i] = false;
    }
    let relabelled_folds = smoothed_dose_fold_assignment(&relabelled, 3);
    assert_ne!(relabelled_folds, folds);
    let after =
        antecedent_estimate::estimate_smoothed_dose(&id, &q, &relabelled, &opts, &ctx).unwrap();
    assert_eq!(after.folds.assignment, relabelled_folds);
    assert_models_out_of_fold(&after, &relabelled, &opts);
}

#[test]
fn bootstrap_grouping_follows_the_declared_sampling_design() {
    let ctx = ExecutionContext::for_tests(3);
    let trial_rows = |input: &SmoothedDoseInput, replicate: u32| {
        let groups = smoothed_dose_bootstrap_groups(input);
        let rows =
            antecedent_estimate::learned_trial::bootstrap_rows(&groups, replicate, &ctx).unwrap();
        assert_eq!(rows.len(), input.source.len());
        rows.iter().filter(|i| input.source[**i]).count()
    };
    let independent = draw(Design::IndependentSamples, Scenario::Good, 80, 40, 1);
    assert_eq!(smoothed_dose_bootstrap_groups(&independent).len(), 2);
    assert!((0..40).all(|r| trial_rows(&independent, r) == 80));
    let nested = draw(Design::NestedCohort, Scenario::Good, 80, 40, 1);
    assert_eq!(smoothed_dose_bootstrap_groups(&nested).len(), 1);
    let counts: std::collections::BTreeSet<_> = (0..40).map(|r| trial_rows(&nested, r)).collect();
    assert!(counts.len() > 1, "{counts:?}");
    let groups = smoothed_dose_bootstrap_groups(&independent);
    let draw_of = |r| antecedent_estimate::learned_trial::bootstrap_rows(&groups, r, &ctx).unwrap();
    assert_eq!(draw_of(7), draw_of(7));
    assert_ne!(draw_of(7), draw_of(8));
}

#[test]
fn estimate_reuses_the_prepared_certificate_and_refresh_keeps_it() {
    let prepared = prepare(
        query(&GRID, H),
        draw(Design::IndependentSamples, Scenario::Good, 1500, 1000, 7),
        options(),
        7,
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(7);
    let first = prepared.estimate(&ctx).unwrap();
    assert_eq!(first.identity(), prepared.estimate(&ctx).unwrap().identity());
    let fresh = draw(Design::IndependentSamples, Scenario::Good, 1500, 1000, 8);
    let refreshed = prepared.refresh(fresh.clone(), &ctx).unwrap();
    assert_eq!(refreshed.identification(), prepared.identification());
    assert_eq!(refreshed.query(), prepared.query());
    assert_ne!(refreshed.estimate(&ctx).unwrap().identity(), first.identity());
    let mut nested = fresh.clone();
    nested.sampling = antecedent_estimate::TrialSampling::NestedCohort;
    assert!(prepared.refresh(nested, &ctx).is_err());
}

#[test]
fn refresh_replaces_rows_and_refuses_a_changed_schema() {
    let builder_rows = draw(Design::NestedCohort, Scenario::Good, 1500, 1000, 15);
    let prepared = prepare(query(&GRID, H), builder_rows, options(), 15).unwrap();
    let ctx = ExecutionContext::for_tests(15);
    let fresh = draw(Design::NestedCohort, Scenario::Good, 1500, 1000, 16);
    let refreshed = prepared.refresh(fresh.clone(), &ctx).unwrap();
    let plan = refreshed.estimate(&ctx).unwrap();
    assert_eq!(plan.wire().input, fresh);
    assert_eq!(
        plan.wire().premises_digest,
        prepared.estimate(&ctx).unwrap().wire().premises_digest
    );
    // A changed schema is re-preparation; a snapshot whose density leaves the floor or
    // whose doses thin out is refused by the same validation as preparation.
    let mut wide = fresh.clone();
    wide.features = vec![0, 1];
    assert!(
        matches!(prepared.refresh(wide, &ctx), Err(IoError::Convert(m)) if m.contains("reprepare_required"))
    );
    let mut floored = fresh;
    let row = floored.source.iter().position(|s| *s).unwrap();
    floored.dose_density[row] = 1e-5;
    let (code, message) = refused_code(prepared.refresh(floored, &ctx).unwrap_err());
    assert_eq!(code, "transport_support_failure");
    assert!(
        message.starts_with(antecedent_core::reason_details::dose_response::DOSE_DENSITY_FLOOR)
    );
    // A cancelled refresh refuses before reading the rows.
    let cancelled = ExecutionContext::for_tests(15);
    cancelled.cancellation.cancel();
    let (code, _) = refused_code(
        prepared
            .refresh(draw(Design::NestedCohort, Scenario::Good, 90, 60, 1), &cancelled)
            .unwrap_err(),
    );
    assert_eq!(code, "transport_budget_cancel");
}

fn exported(design: Design) -> (Vec<u8>, SmoothedDoseArtifactWire) {
    let prepared =
        prepare(query(&GRID, H), draw(design, Scenario::Good, 900, 600, 13), options(), 13)
            .unwrap();
    let bytes = prepared.estimate(&ExecutionContext::for_tests(13)).unwrap().export().unwrap();
    let wire = SmoothedDoseArtifactWire::decode(&bytes).unwrap();
    (bytes, wire)
}

fn refused(bytes: &[u8]) -> Refusal {
    match consume_smoothed_dose_artifact(
        bytes,
        SmoothedDoseConsumeLimits::default(),
        &ExecutionContext::for_tests(0),
    ) {
        Err(IoError::SmoothedDose(kind)) => kind,
        other => {
            panic!("expected a typed refusal, got {:?}", other.map(|r| r.identity().to_owned()))
        }
    }
}

#[test]
fn the_exported_grid_is_replayed_by_an_independent_consumer() {
    for design in DESIGNS {
        let (bytes, wire) = exported(design);
        let consumed = consume_smoothed_dose_artifact(
            &bytes,
            SmoothedDoseConsumeLimits::default(),
            &ExecutionContext::for_tests(0),
        )
        .unwrap();
        assert_eq!(consumed.unit(), None);
        assert_eq!(consumed.estimate(), &wire.result);
        assert_eq!(consumed.identity(), wire.identity().unwrap());
        assert_eq!(wire.certificate.formula, "standardize");
        assert_eq!(wire.result.models.outcome.len(), 3);
        assert_eq!(wire.query.grid, GRID);
        assert_eq!(wire.query.kernel, "epanechnikov");
        assert_eq!(wire.variable_names, ["z", "a", "y"]);
        assert_eq!(wire.result.uncertainty.status, "point_only");
        // Consumption re-exports the same bytes without fitting.
        assert_eq!(consumed.export().unwrap(), bytes);
    }
}

#[test]
fn bootstrap_endpoints_equal_the_percentiles_of_the_facade_replicates() {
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

fn mutate(
    wire: &SmoothedDoseArtifactWire,
    edit: impl Fn(&mut SmoothedDoseArtifactWire),
    reseal: bool,
) -> Vec<u8> {
    let mut wire = wire.clone();
    edit(&mut wire);
    if reseal {
        wire.premises_digest = wire.expected_premises_digest().unwrap();
        wire.data_digest = wire.expected_data_digest().unwrap();
        wire.evidence_digest = wire.expected_evidence_digest().unwrap();
    }
    wire.export().unwrap()
}

fn coefficient(
    wire: &mut SmoothedDoseArtifactWire,
    role_outcome: bool,
    fold: usize,
    column: usize,
    delta: f64,
) {
    let models = if role_outcome {
        &mut wire.result.models.outcome
    } else {
        &mut wire.result.models.membership
    };
    let PredictionMap::Linear { coefficients, .. } = &mut models[fold].model else {
        panic!("linear")
    };
    coefficients[column] += delta;
}

#[test]
fn invalid_fold_predictors_keep_semantic_refusals_at_the_artifact_boundary() {
    let (bytes, wire) = exported(Design::NestedCohort);
    assert_eq!(
        refused(&mutate(&wire, |w| w.result.models.outcome[0].columns += 1, true)),
        Refusal::ProvenanceMismatch
    );
    assert_eq!(
        refused(&mutate(&wire, |w| w.result.models.membership[0].version = 2, true)),
        Refusal::ProvenanceMismatch
    );
    assert_eq!(
        refused(&mutate(
            &wire,
            |w| {
                w.result.models.outcome[0].model = PredictionMap::Trees {
                    trees: vec![vec![PredictionNode::Split {
                        feature: 0,
                        threshold: 0.0,
                        inclusive: true,
                        left: 0,
                        right: 0,
                        missing: 0,
                    }]],
                    base: 0.0,
                    average: false,
                    logistic: false,
                    probability: false,
                };
            },
            true
        )),
        Refusal::ProvenanceMismatch
    );
    // Neither malformed CBOR nor a different field's type failure is a model
    // semantics refusal; classification follows the owned payload path.
    assert!(matches!(SmoothedDoseArtifactWire::decode(&[0xff]), Err(IoError::Cbor(_))));
    let mut with_trailing = bytes.clone();
    with_trailing.push(0);
    assert!(matches!(SmoothedDoseArtifactWire::decode(&with_trailing), Err(IoError::Cbor(_))));
    let mut value: ciborium::Value = ciborium::from_reader(bytes.as_slice()).unwrap();
    let ciborium::Value::Map(fields) = &mut value else { panic!("artifact map") };
    let (_, seed) = fields
        .iter_mut()
        .find(|(key, _)| matches!(key, ciborium::Value::Text(key) if key == "seed"))
        .unwrap();
    *seed = ciborium::Value::Text("not an integer".into());
    let mut invalid_seed = Vec::new();
    ciborium::into_writer(&value, &mut invalid_seed).unwrap();
    assert!(matches!(SmoothedDoseArtifactWire::decode(&invalid_seed), Err(IoError::Cbor(_))));
}

#[test]
#[allow(clippy::too_many_lines, reason = "one mutation per assertion group")]
fn a_mutated_artifact_fails_independent_consumption_with_a_typed_error() {
    let (bytes, original) = exported(Design::NestedCohort);
    // Unsealed edits of the result fail the evidence digest.
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[0].estimate += 1e-9, false)),
        Refusal::EvidenceMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| coefficient(w, true, 0, 1, 1e-9), false)),
        Refusal::EvidenceMismatch
    );
    // Re-sealed semantic mutations fail replay for the right reason.
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[1].estimate += 1e-9, true)),
        Refusal::PointMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[1].plug_in += 1e-9, true)),
        Refusal::PointMismatch
    );
    // A fold model edit moves the replayed point: the stored point no longer replays.
    assert_eq!(
        refused(&mutate(&original, |w| coefficient(w, true, 1, 2, 1e-3), true)),
        Refusal::PointMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| coefficient(w, false, 2, 1, 1e-3), true)),
        Refusal::PointMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[0].quadrature.estimate_error += 1e-12, true)),
        Refusal::QuadratureMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[0].quadrature.nodes = 32, true)),
        Refusal::QuadratureMismatch
    );
    assert_eq!(
        refused(&mutate(
            &original,
            |w| w.result.grid[2].smoothing_bias.local_quadratic_bias += 1e-9,
            true
        )),
        Refusal::SmoothingBiasMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[0].support.distinct_doses += 1, true)),
        Refusal::SupportMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.grid[0].influence_se_diagnostic *= 1.01, true)),
        Refusal::SupportMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.diagnostics.outcome_rmse += 1e-9, true)),
        Refusal::DiagnosticsMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.overlap.max_odds_weight += 1e-9, true)),
        Refusal::OverlapMismatch
    );
    let swapped = mutate(
        &original,
        |w| {
            let first = w.result.folds.assignment[0];
            let other = w.result.folds.assignment.iter().position(|f| *f != first).unwrap();
            w.result.folds.assignment.swap(0, other);
        },
        true,
    );
    assert_eq!(refused(&swapped), Refusal::FoldMismatch);
    assert!(matches!(
        refused(&mutate(&original, |w| w.result.uncertainty.reason = "x".into(), true)),
        Refusal::UncertaintyMismatch(_)
    ));
    // Provenance and fold models are checked against the learner specs and design.
    assert_eq!(
        refused(&mutate(&original, |w| w.result.provenance[0].version = "9".into(), true)),
        Refusal::ProvenanceMismatch
    );
    assert_eq!(
        refused(&mutate(
            &original,
            |w| {
                for m in &mut w.result.models.outcome {
                    m.provenance.spec = "ridge".into();
                }
                w.result.provenance = w
                    .result
                    .models
                    .membership
                    .iter()
                    .chain(&w.result.models.outcome)
                    .map(|m| m.provenance.clone())
                    .collect();
            },
            true
        )),
        Refusal::ProvenanceMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.result.models.outcome[0].columns += 1, true)),
        Refusal::ProvenanceMismatch
    );
    // Premises: grid, bandwidth, kernel, support, provenance, options, seed and names.
    for (label, edit) in [
        (
            "grid",
            Box::new(|w: &mut SmoothedDoseArtifactWire| w.query.grid[0] = 1.1)
                as Box<dyn Fn(&mut SmoothedDoseArtifactWire)>,
        ),
        ("bandwidth", Box::new(|w| w.query.bandwidth = 0.45)),
        ("kernel", Box::new(|w| w.query.kernel = "gaussian".into())),
        ("support", Box::new(|w| w.query.dose_support = (0.0, 5.0))),
        ("density", Box::new(|w| w.query.density_provenance = "estimated".into())),
        ("tolerance", Box::new(|w| w.options.quadrature_tolerance = 1e-3)),
        ("seed", Box::new(|w| w.seed += 1)),
        ("names", Box::new(|w| w.variable_names.swap(0, 2))),
    ] {
        assert_eq!(refused(&mutate(&original, edit, false)), Refusal::PremisesMismatch, "{label}");
    }
    // Re-sealed premise mutations fail replay for the right reason.
    assert_eq!(
        refused(&mutate(&original, |w| w.query.grid[0] = 1.1, true)),
        Refusal::PointMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.query.bandwidth = 0.45, true)),
        Refusal::PointMismatch
    );
    assert!(matches!(
        refused(&mutate(&original, |w| w.query.kernel = "gaussian".into(), true)),
        Refusal::ReplayRefused { code: "route_not_supported", ref message } if message.starts_with(antecedent_core::reason_details::dose_response::KERNEL_NOT_SUPPORTED)
    ));
    assert!(matches!(
        refused(&mutate(&original, |w| w.query.density_provenance = "estimated".into(), true)),
        Refusal::ReplayRefused { code: "route_not_supported", ref message } if message.starts_with(antecedent_core::reason_details::dose_response::ESTIMATED_DOSE_DENSITY)
    ));
    assert!(matches!(
        refused(&mutate(&original, |w| w.query.grid[2] = 3.9, true)),
        Refusal::ReplayRefused { code: "transport_support_failure", ref message } if message.starts_with(antecedent_core::reason_details::dose_response::GRID_OUTSIDE_DOSE_SUPPORT)
    ));
    // A polynomial curve integrates identically up to rounding under 32/64 nodes: the
    // replay differs in the recorded node counts, or in the point's last bits.
    assert!(matches!(
        refused(&mutate(&original, |w| w.options.quadrature_nodes = 32, true)),
        Refusal::QuadratureMismatch | Refusal::PointMismatch
    ));
    assert!(matches!(
        refused(&mutate(&original, |w| w.options.min_membership_probability = 0.45, true)),
        Refusal::ReplayRefused { code: "transport_support_failure", ref message } if message.starts_with(antecedent_core::reason_details::dose_response::MEMBERSHIP_OVERLAP)
    ));
    assert_eq!(
        refused(&mutate(&original, |w| w.options.folds = 4, true)),
        Refusal::UnsupportedSemantics("result shape")
    );
    // A fold count past the recorded reference has no stored models for its folds.
    assert_eq!(
        refused(&mutate(&original, |w| w.options.folds = 21, true)),
        Refusal::UnsupportedSemantics("result shape")
    );
    assert!(matches!(
        refused(&mutate(&original, |w| w.options.bootstrap = 199, true)),
        Refusal::UncertaintyMismatch(_)
    ));
    assert!(matches!(
        refused(&mutate(&original, |w| w.certificate.rule = "forged".into(), true)),
        Refusal::ProofMismatch(_)
    ));
    // Data: rows, doses and known densities are bound by the data digest; re-sealed edits
    // replay to a different point or a refused density.
    let row = (0..original.input.source.len())
        .find(|i| original.input.source[*i] && (original.input.dose[*i] - 2.0).abs() < 0.2)
        .unwrap();
    assert_eq!(
        refused(&mutate(&original, |w| w.input.outcome[row] += 1.0, false)),
        Refusal::DataIdentityMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.input.dose_density[row] *= 1.1, false)),
        Refusal::DataIdentityMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.input.outcome[row] += 1.0, true)),
        Refusal::PointMismatch
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.input.dose_density[row] *= 1.1, true)),
        Refusal::PointMismatch
    );
    assert!(matches!(
        refused(&mutate(&original, |w| w.input.dose_density[row] = 0.0, true)),
        Refusal::ReplayRefused { code: "transport_support_failure", ref message } if message.starts_with(antecedent_core::reason_details::dose_response::DOSE_DENSITY_INVALID)
    ));
    // A replay refusal carries its registered reason code through IoError.
    let error = consume_smoothed_dose_artifact(
        &mutate(&original, |w| w.input.dose_density[row] = 0.0, true),
        SmoothedDoseConsumeLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap_err();
    assert_eq!(error.reason_code(), Some("transport_support_failure"));
    // Format: features, limits, an interval field and a foreign version.
    assert!(matches!(
        refused(&mutate(&original, |w| w.required_features.push("interval".into()), false)),
        Refusal::UnsupportedSemantics(_)
    ));
    assert!(matches!(
        consume_smoothed_dose_artifact(
            &bytes,
            SmoothedDoseConsumeLimits { max_rows: 10, ..Default::default() },
            &ExecutionContext::for_tests(0)
        ),
        Err(IoError::SmoothedDose(Refusal::LimitsExceeded("row count")))
    ));
    let value: ciborium::Value = ciborium::from_reader(bytes.as_slice()).unwrap();
    let ciborium::Value::Map(mut entries) = value else { panic!("a map") };
    entries.push((ciborium::Value::Text("interval".into()), ciborium::Value::Array(vec![])));
    let mut with_interval = Vec::new();
    ciborium::into_writer(&ciborium::Value::Map(entries), &mut with_interval).unwrap();
    // An interval field is an unknown field of the v1 wire: a typed CBOR decode failure
    // naming it, before any verification.
    match consume_smoothed_dose_artifact(
        &with_interval,
        SmoothedDoseConsumeLimits::default(),
        &ExecutionContext::for_tests(0),
    ) {
        Err(IoError::Cbor(message)) => {
            assert!(message.contains("unknown field") && message.contains("interval"), "{message}");
        }
        other => panic!("expected a CBOR unknown-field error, got {:?}", other.err()),
    }
    assert!(matches!(
        consume_smoothed_dose_artifact(
            &mutate(&original, |w| w.version = 2, false),
            SmoothedDoseConsumeLimits::default(),
            &ExecutionContext::for_tests(0)
        ),
        Err(IoError::UnsupportedVersion { version: 2 })
    ));
    assert_eq!(original.check_variable_names(&original.variable_names.clone()), Ok(()));
    let mut relabelled = original.variable_names.clone();
    relabelled.swap(0, 2);
    assert_eq!(original.check_variable_names(&relabelled), Err(Refusal::NamesMismatch));
    // What replay cannot detect: a fold model replaced together with everything it implies
    // (the point, errors and diagnostics recomputed from it) and re-sealed. Replay proves
    // consistency with the stored models, not that the producer fitted them.
    let mut forged = original.clone();
    coefficient(&mut forged, true, 0, 0, 0.25);
    let q = forged.query.to_query().unwrap();
    let replay = antecedent_estimate::smoothed_dose::evaluate_smoothed_dose_models(
        &q,
        &forged.input,
        &forged.options,
        &forged.result.folds.assignment,
        &forged.result.models,
        &ExecutionContext::for_tests(0),
    )
    .unwrap();
    forged.result.grid = replay.grid;
    forged.result.diagnostics = replay.diagnostics;
    forged.result.overlap = replay.overlap;
    let forged = mutate(&forged, |_| {}, true);
    assert!(
        consume_smoothed_dose_artifact(
            &forged,
            SmoothedDoseConsumeLimits::default(),
            &ExecutionContext::for_tests(0)
        )
        .is_ok()
    );
    // Premises that do not enter the replayed point consume when re-sealed: the seed (the
    // folds are deterministic in the source flags and the fits are not replayed), the
    // sampling design (it only groups the bootstrap) and a support threshold the stored
    // rows still pass. A threshold the rows fail is refused by re-validation.
    let replays = |edit: fn(&mut SmoothedDoseArtifactWire)| {
        consume_smoothed_dose_artifact(
            &mutate(&original, edit, true),
            SmoothedDoseConsumeLimits::default(),
            &ExecutionContext::for_tests(0),
        )
    };
    for edit in [
        (|w: &mut SmoothedDoseArtifactWire| w.seed += 1) as fn(&mut SmoothedDoseArtifactWire),
        |w| w.input.sampling = antecedent_estimate::TrialSampling::IndependentSamples,
        |w| w.options.min_local_ess = 2.0,
        |w| w.options.min_distinct_doses = 2,
        |w| w.options.min_dose_density = 1e-6,
        |w| w.options.min_membership_probability = 0.01,
    ] {
        assert!(replays(edit).is_ok());
    }
    assert!(matches!(
        replays(|w| w.options.min_local_ess = 1e9),
        Err(IoError::SmoothedDose(Refusal::ReplayRefused { code: "transport_support_failure", ref message }))
            if message.starts_with(antecedent_core::reason_details::dose_response::LOCAL_DOSE_ESS)
    ));
}

#[test]
#[allow(clippy::too_many_lines, reason = "one limit per assertion group")]
fn the_io_wire_consumes_bytes_directly_under_its_own_limits() {
    let (bytes, original) = exported(Design::IndependentSamples);
    let limits = SmoothedDoseConsumeLimits::default();
    let ctx = ExecutionContext::for_tests(0);
    let consumed = SmoothedDoseArtifactWire::consume(&bytes, limits, &ctx).unwrap();
    assert_eq!(consumed.wire.result, original.result);
    assert_eq!(consumed.identification, identify(&query(&GRID, H)));
    let coded =
        |bytes: &[u8], limits, ctx: &ExecutionContext| match SmoothedDoseArtifactWire::consume(
            bytes, limits, ctx,
        ) {
            Err(IoError::SmoothedDose(kind)) => kind,
            Err(other) => panic!("expected a typed refusal, got {other}"),
            Ok(_) => panic!("expected a refusal"),
        };
    let rows = original.input.source.len();
    assert_eq!(
        coded(&bytes, SmoothedDoseConsumeLimits { max_rows: rows - 1, ..limits }, &ctx),
        Refusal::LimitsExceeded("row count")
    );
    assert_eq!(
        coded(&bytes, SmoothedDoseConsumeLimits { max_features: 0, ..limits }, &ctx),
        Refusal::LimitsExceeded("feature count")
    );
    assert!(
        SmoothedDoseArtifactWire::consume(
            &bytes,
            SmoothedDoseConsumeLimits { max_rows: rows, ..limits },
            &ctx
        )
        .is_ok()
    );
    // The enforced stored bounds are compared field by field with this build's: a lower
    // replicate floor, a node count this build lacks or a larger workspace cap is a named
    // limits refusal before any replay work.
    for (edit, name) in [
        (
            (|w: &mut SmoothedDoseArtifactWire| w.bounds.min_bootstrap = 1)
                as fn(&mut SmoothedDoseArtifactWire),
            "stored bound min_bootstrap is below this build's floor",
        ),
        (
            |w| w.bounds.quadrature_nodes = [16, 64],
            "stored bound quadrature_nodes offers a node count this build does not",
        ),
        (
            |w| w.bounds.max_workspace_bytes += 1,
            "stored bound max_workspace_bytes exceeds this build's",
        ),
    ] {
        assert_eq!(
            coded(&mutate(&original, edit, true), limits, &ctx),
            Refusal::LimitsExceeded(name)
        );
    }
    // The recorded size bounds (rows, grid, folds, ...) are the producer's measured envelope,
    // not ceilings: any value replays, and the bounds stay in the premises digest.
    let tighter = mutate(
        &original,
        |w| {
            w.bounds.max_rows = w.input.source.len();
            w.bounds.max_grid = 3;
            w.bounds.max_folds = 3;
            w.bounds.quadrature_nodes = [16, 16];
            w.bounds.max_workspace_bytes = 64 << 20;
        },
        true,
    );
    let replayed = SmoothedDoseArtifactWire::consume(&tighter, limits, &ctx).unwrap();
    assert_eq!(replayed.wire.result, original.result);
    assert_ne!(replayed.wire.premises_digest, original.premises_digest);
    let looser = mutate(
        &original,
        |w| {
            w.bounds.max_rows = w.input.source.len() - 1;
            w.bounds.max_grid = 64;
            w.bounds.max_rows += 10_000_000;
        },
        true,
    );
    assert!(SmoothedDoseArtifactWire::consume(&looser, limits, &ctx).is_ok());
    assert_eq!(
        coded(&mutate(&original, |w| w.bounds.quadrature_nodes = [32, 32], true), limits, &ctx),
        Refusal::LimitsExceeded("request above the stored frozen bounds")
    );
    assert_eq!(
        refused(&mutate(&original, |w| w.bounds.max_rows = w.input.source.len(), false)),
        Refusal::PremisesMismatch
    );
    // The replay workspace estimate is capped: at the limit it replays, one byte below it
    // is refused before any replay work, through the consumer's own limit or its
    // context's hard memory limit.
    let workspace = original.replay_workspace_bytes(&ctx).unwrap();
    assert!(workspace < limits.max_memory_bytes);
    assert!(
        SmoothedDoseArtifactWire::consume(
            &bytes,
            SmoothedDoseConsumeLimits { max_memory_bytes: workspace, ..limits },
            &ctx
        )
        .is_ok()
    );
    assert_eq!(
        coded(
            &bytes,
            SmoothedDoseConsumeLimits { max_memory_bytes: workspace - 1, ..limits },
            &ctx
        ),
        Refusal::LimitsExceeded("replay workspace above the memory limit")
    );
    let mut tight = ExecutionContext::for_tests(0);
    tight.set_memory_limit(Some(workspace - 1));
    assert_eq!(
        coded(&bytes, limits, &tight),
        Refusal::LimitsExceeded("replay workspace above the memory limit")
    );
    // A consumer limit above the mandatory cap does not raise it.
    assert!(
        SmoothedDoseArtifactWire::consume(
            &bytes,
            SmoothedDoseConsumeLimits { max_memory_bytes: u64::MAX, ..limits },
            &ctx
        )
        .is_ok()
    );
    // The consumer's cancellation token reaches the replay: every pre-replay check passes,
    // then the replay's first chunk poll refuses with the registered reason code.
    let cancelled = ExecutionContext::for_tests(0);
    cancelled.cancellation.cancel();
    let refusal = coded(&bytes, limits, &cancelled);
    assert!(
        matches!(&refusal, Refusal::ReplayRefused { code: "transport_budget_cancel", message } if message.contains("cancelled")),
        "{refusal:?}"
    );
    assert_eq!(refusal.reason_code(), Some("transport_budget_cancel"));
    // A certificate forgery is still reported as such under the cancelled token: the
    // cancellation is observed inside the replay, after the proof check.
    assert!(matches!(
        coded(
            &mutate(&original, |w| w.certificate.rule = "forged".into(), true),
            limits,
            &cancelled
        ),
        Refusal::ProofMismatch(_)
    ));
    let foreign = mutate(&original, |w| w.required_features = vec!["other_v9".into()], false);
    assert!(matches!(coded(&foreign, limits, &ctx), Refusal::UnsupportedSemantics(_)));
    assert!(!matches!(
        SmoothedDoseArtifactWire::consume(&bytes[..bytes.len() / 2], limits, &ctx),
        Err(IoError::SmoothedDose(_))
    ));
}

/// What this shows: a bootstrap replicate keeps every drawn row in the fold the point
/// run gave it (a row drawn twice sits in one fold twice), rather than dealing the
/// replicate's rows afresh.
#[test]
fn a_bootstrap_replicate_reuses_the_point_run_fold_of_every_drawn_row() {
    let ctx = ExecutionContext::for_tests(5);
    for design in DESIGNS {
        let input = draw(design, Scenario::Good, 300, 200, 5);
        let point_folds = smoothed_dose_fold_assignment(&input, 3);
        let groups = smoothed_dose_bootstrap_groups(&input);
        for replicate in 0..5 {
            let rows = antecedent_estimate::learned_trial::bootstrap_rows(&groups, replicate, &ctx)
                .unwrap();
            let (sample, folds) = smoothed_dose_replicate(&input, &point_folds, &rows);
            assert_eq!((sample.source.len(), folds.len()), (rows.len(), rows.len()));
            for (j, i) in rows.iter().enumerate() {
                assert_eq!(folds[j], point_folds[*i], "row {i} drawn at {j}");
                assert_eq!(sample.outcome[j].to_bits(), input.outcome[*i].to_bits());
                assert_eq!(sample.source[j], input.source[*i]);
            }
            // A duplicated row keeps one fold across its copies.
            let mut seen = std::collections::BTreeMap::new();
            let mut duplicates = 0;
            for (j, i) in rows.iter().enumerate() {
                if let Some(previous) = seen.insert(*i, folds[j]) {
                    assert_eq!(previous, folds[j]);
                    duplicates += 1;
                }
            }
            assert!(duplicates > 50, "{duplicates}");
            // Dealing the replicate's rows afresh would move rows to other folds.
            assert_ne!(folds, smoothed_dose_fold_assignment(&sample, 3));
        }
    }
}

/// What this shows: overlap is gated on every row, target rows included. One target row
/// far outside the source covariate range drives its out-of-fold membership below the
/// floor while every source row stays above it, and the estimate refuses.
#[test]
fn a_target_row_below_the_membership_floor_refuses_even_when_every_source_row_clears_it() {
    let q = query(&GRID, H);
    let id = identify(&q);
    let ctx = ExecutionContext::for_tests(19);
    let mut input = draw(Design::IndependentSamples, Scenario::Good, 1500, 1000, 19);
    let target = input.source.iter().position(|s| !*s).unwrap();
    input.covariates[0][target] = 12.0;
    let error =
        antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &options(), &ctx).unwrap_err();
    let (code, message) = estimation_refusal(&error);
    assert_eq!(code, "transport_support_failure");
    assert!(
        message.starts_with(antecedent_core::reason_details::dose_response::MEMBERSHIP_OVERLAP),
        "{message}"
    );
    // The same fold models under a negligible floor: every source row clears 0.05, the
    // edited target row does not.
    let loose = SmoothedDoseOptions { min_membership_probability: 1e-300, ..options() };
    let fitted =
        antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &loose, &ctx).unwrap();
    let evaluation = evaluate_smoothed_dose_models(
        &q,
        &input,
        &loose,
        &fitted.folds.assignment,
        &fitted.models,
        &ctx,
    )
    .unwrap();
    let source_min = (0..input.source.len())
        .filter(|i| input.source[*i])
        .map(|i| evaluation.membership[i])
        .fold(f64::INFINITY, f64::min);
    assert!(source_min > 0.05, "{source_min}");
    assert!(evaluation.membership[target] < 0.05, "{}", evaluation.membership[target]);
    assert_eq!(evaluation.overlap.probability_min, evaluation.membership[target]);
}

#[test]
fn the_interval_route_reports_the_bootstrap_interval_with_its_calibration() {
    let rows = draw(Design::IndependentSamples, Scenario::Good, 900, 600, 2);
    let requested = SmoothedDoseOptions { bootstrap: 199, ..options() };
    let prepared = prepare(query(&GRID, H), rows.clone(), requested, 2).unwrap();
    let ctx = ExecutionContext::for_tests(2);
    let interval = prepared.interval(&ctx).unwrap();
    // A pointwise interval about each grid dose, or the stated reason none was produced.
    if let Some(reason) = interval.uncertainty_reason() {
        assert!(!reason.is_empty());
    } else {
        assert!(interval.intervals().iter().all(|band| band.is_some_and(|(lo, hi)| lo <= hi)));
    }
    assert_eq!(interval.point().grid.len(), GRID.len());
    // The slot annotates; it is never a gate.
    let _ = interval.calibration().status;
    // The point result records the request; the interval is formed by the interval route.
    let requested = SmoothedDoseOptions { bootstrap: 199, ..options() };
    let result = prepare(query(&GRID, H), rows, requested, 2).unwrap().estimate(&ctx).unwrap();
    let uncertainty = &result.estimate().uncertainty;
    assert_eq!(
        (uncertainty.status.as_str(), uncertainty.reason.as_str()),
        ("bootstrap_interval_requested", "joint_outer_bootstrap")
    );
    assert!(!uncertainty.available());
}

#[test]
fn the_estimator_layer_returns_the_grid_and_refuses_directly() {
    let q = query(&GRID, H);
    let id = identify(&q);
    let input = draw(Design::IndependentSamples, Scenario::Good, 2000, 1500, 21);
    let ctx = ExecutionContext::for_tests(21);
    let direct =
        antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &options(), &ctx).unwrap();
    assert_eq!(direct.grid.len(), 3);
    assert_eq!(direct.folds.assignment, smoothed_dose_fold_assignment(&input, 3));
    assert_eq!(direct.models.outcome.len(), 3);
    // The seeded estimator layer and the prepared facade agree bit for bit.
    let facade = prepare(q.clone(), input.clone(), options(), 21).unwrap().estimate(&ctx).unwrap();
    assert_eq!(facade.estimate(), &direct);
    // The mandatory workspace cap: a hard memory limit equal to the workspace estimate
    // runs, one byte below it refuses before any fit (a resource refusal, not a
    // cancellation).
    let workspace =
        smoothed_dose_workspace_bytes(q.grid.len(), &input, &options(), &ctx, true).unwrap();
    assert!(workspace < 512 * 1024 * 1024);
    // The estimate covers the rows and the designs actually allocated.
    let (n, n1) = (input.source.len(), input.source.iter().filter(|s| **s).count());
    assert!(workspace >= 8 * (n * 2 + 2 * n1 * 6) as u64, "{workspace}");
    let mut exact = ExecutionContext::for_tests(21);
    exact.set_memory_limit(Some(workspace));
    assert_eq!(
        antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &options(), &exact).unwrap(),
        direct
    );
    let mut tight = ExecutionContext::for_tests(21);
    tight.set_memory_limit(Some(workspace - 1));
    let error = antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &options(), &tight)
        .unwrap_err();
    let (code, message) = estimation_refusal(&error);
    assert_eq!(code, "transport_budget_cancel");
    assert!(message.contains("memory cap") && !message.contains("cancel"), "{message}");
    // Cancellation before execution refuses too.
    let cancelled = ExecutionContext::for_tests(21);
    cancelled.cancellation.cancel();
    let error =
        antecedent_estimate::estimate_smoothed_dose(&id, &q, &input, &options(), &cancelled)
            .unwrap_err();
    assert_eq!(estimation_refusal(&error).0, "transport_budget_cancel");
    // The layer validates on its own.
    let error = antecedent_estimate::estimate_smoothed_dose(
        &id,
        &query(&[3.9], H),
        &input,
        &options(),
        &ctx,
    )
    .unwrap_err();
    assert!(
        estimation_refusal(&error)
            .1
            .starts_with(antecedent_core::reason_details::dose_response::GRID_OUTSIDE_DOSE_SUPPORT)
    );
}

/// A graph whose selection acts on the outcome certifies nothing.
fn selection_on_the_outcome_certifies_no_smoothed_dose_estimate(q: &SmoothedDoseTransportQuery) {
    let mut graph = antecedent_graph::Admg::with_variables(3);
    for (from, to) in [(0, 2), (1, 2)] {
        graph
            .insert_directed(
                antecedent_graph::DenseNodeId::from_raw(from),
                antecedent_graph::DenseNodeId::from_raw(to),
            )
            .unwrap();
    }
    let blocked = antecedent_graph::SelectionDiagram::try_new(
        graph,
        vec![antecedent_core::VariableId::from_raw(2)],
    )
    .unwrap();
    let menu = StudyBuilder::smoothed_dose_menu(&blocked, q, None).unwrap();
    assert_eq!(
        menu.entries
            .iter()
            .find(|e| e.estimator == "smoothed_dose_transport_aipw")
            .unwrap()
            .refusal
            .clone()
            .unwrap()
            .code,
        "transport_not_certified"
    );
}

#[test]
fn dose_menu_lists_refused_estimators_with_reasons() {
    let (diagram, _) = diagram();
    let q = query(&GRID, H);
    let menu = StudyBuilder::smoothed_dose_menu(&diagram, &q, None).unwrap();
    let by_name = |m: &antecedent_estimate::EstimatorMenu, name: &str| {
        m.entries.iter().find(|e| e.estimator == name).unwrap().clone()
    };
    assert_eq!(menu.selection, "manual");
    assert!(!serde_json::to_string(&menu).unwrap().contains("recommend"));
    let smoothed = by_name(&menu, "smoothed_dose_transport_aipw");
    assert!(smoothed.eligible && smoothed.static_fields.is_empty());
    assert!(
        smoothed
            .required_laws
            .iter()
            .any(|l| l.contains("X=[v0]") && l.contains("[a - 0.5, a + 0.5]"))
    );
    assert!(smoothed.nuisance_tasks.iter().all(|t| t.contains("default")));
    for (name, detail) in [
        (
            "kennedy_local_linear_point_curve",
            Some(antecedent_core::reason_details::dose_response::TARGET_NOT_SMOOTHED),
        ),
        (
            "generalized_propensity_estimated_density",
            Some(antecedent_core::reason_details::dose_response::ESTIMATED_DOSE_DENSITY),
        ),
        (
            "dose_response_simultaneous_band",
            Some(antecedent_core::reason_details::dose_response::CATE_OR_SIMULTANEOUS),
        ),
        ("conditional_group_dose_response", None),
    ] {
        let entry = by_name(&menu, name);
        assert!(!entry.eligible && entry.static_fields.len() == 6, "{name}");
        assert_eq!(entry.refusal.unwrap().detail.as_deref(), detail, "{name}");
    }
    for entry in &menu.entries {
        assert_eq!(entry.eligible, entry.refusal.is_none(), "{}", entry.estimator);
        assert!(!entry.required_laws.is_empty() && !entry.nuisance_tasks.is_empty());
    }
    // Computed fields follow the query and the options in force.
    let tuned =
        SmoothedDoseOptions { folds: 7, quadrature_nodes: 32, min_local_ess: 50.0, ..options() };
    let tuned_menu =
        StudyBuilder::smoothed_dose_menu(&diagram, &query(&[2.0], 0.8), Some(&tuned)).unwrap();
    let entry = by_name(&tuned_menu, "smoothed_dose_transport_aipw");
    assert!(
        entry.nuisance_tasks[0].contains("7-fold") && !entry.nuisance_tasks[0].contains("default")
    );
    assert!(entry.support_requirements.iter().any(|s| s.contains("32-node and 64-node")));
    assert!(entry.support_requirements.iter().any(|s| s.contains("at least 50")));
    assert!(entry.required_laws[0].contains("[a - 0.8, a + 0.8]"));
    // Query and provider refusals.
    let extrapolative =
        StudyBuilder::smoothed_dose_menu(&diagram, &query(&[3.9], H), None).unwrap();
    let entry = by_name(&extrapolative, "smoothed_dose_transport_aipw");
    assert_eq!(
        entry.refusal.unwrap().detail.as_deref(),
        Some(antecedent_core::reason_details::dose_response::GRID_OUTSIDE_DOSE_SUPPORT)
    );
    let neural = SmoothedDoseOptions {
        outcome: LearnerSpec::NeuralNet(antecedent_estimate::NeuralSpec::default()),
        ..options()
    };
    let refused_menu = StudyBuilder::smoothed_dose_menu(&diagram, &q, Some(&neural)).unwrap();
    assert_eq!(
        by_name(&refused_menu, "smoothed_dose_transport_aipw").refusal.unwrap().detail.as_deref(),
        Some(antecedent_core::reason_details::dose_response::LEARNER_NOT_PORTABLE)
    );
    selection_on_the_outcome_certifies_no_smoothed_dose_estimate(&q);
    // The binary-contrast menu lists the smoothed estimator as refused.
    let binary_query = antecedent_core::TransportQuery::new(
        antecedent_core::ResponseQuery::new(antecedent_core::ResponseFunctional::MeanCurve {
            outcome: antecedent_core::VariableId::from_raw(2),
            treatment: antecedent_core::ContinuousDomain::new(
                antecedent_core::VariableId::from_raw(1),
                antecedent_core::GridSpec::Values(std::sync::Arc::from([0.0, 1.0])),
            ),
        }),
        "trial",
        "target",
        [antecedent_core::VariableId::from_raw(1)],
    );
    let binary = StudyBuilder::learned_continuous_menu(&diagram, &binary_query, None).unwrap();
    let entry = by_name(&binary, "smoothed_dose_transport_aipw");
    assert!(!entry.eligible && entry.refusal.unwrap().code == "route_not_supported");
    // The prepared study exposes its own menu without fitting.
    let prepared =
        prepare(q, draw(Design::NestedCohort, Scenario::Good, 900, 600, 1), options(), 1).unwrap();
    let plan = prepared.estimator_menu();
    assert_eq!(by_name(&plan, "smoothed_dose_transport_aipw").sampling_design, ["nested_cohort"]);
}

#[test]
fn the_free_dose_menu_follows_its_options_without_the_builder() {
    let q = query(&GRID, H);
    let id = identify(&q);
    let defaulted = antecedent_estimate::smoothed_dose_estimator_menu(&id, &q, None, None);
    let explicit = antecedent_estimate::smoothed_dose_estimator_menu(
        &id,
        &q,
        Some(&SmoothedDoseOptions {
            outcome: LearnerSpec::Linear(LinearSpec::default()),
            bootstrap: 300,
            ..options()
        }),
        Some(antecedent_estimate::TrialSampling::IndependentSamples),
    );
    let (a, b) = (&defaulted.entries[0], &explicit.entries[0]);
    assert_eq!(a.estimator, "smoothed_dose_transport_aipw");
    assert!(a.nuisance_tasks.iter().all(|t| t.contains("default: none requested")));
    assert!(b.nuisance_tasks.iter().all(|t| !t.contains("default")));
    assert!(
        b.uncertainty_status.starts_with("bootstrap_interval_requested: joint_outer_bootstrap")
            && b.uncertainty_status.contains("300")
    );
    assert_eq!(b.sampling_design, ["independent_samples"]);
    assert_eq!(a.sampling_design.len(), 2);
    // Pure: it fits nothing and repeats.
    assert_eq!(
        serde_json::to_string(&defaulted).unwrap(),
        serde_json::to_string(&antecedent_estimate::smoothed_dose_estimator_menu(
            &id, &q, None, None
        ))
        .unwrap()
    );
    let estimated = SmoothedDoseTransportQuery { density_provenance: "estimated".into(), ..q };
    let refused = antecedent_estimate::smoothed_dose_estimator_menu(&id, &estimated, None, None);
    assert_eq!(
        refused.entries[0].refusal.as_ref().unwrap().detail.as_deref(),
        Some(antecedent_core::reason_details::dose_response::ESTIMATED_DOSE_DENSITY)
    );
}

#[test]
fn smoothed_dose_posterior_mean_stays_at_the_known_truth() {
    use antecedent_estimate::posterior_mean::{PosteriorRequest, smoothed_dose_score_posterior};
    let estimate =
        estimate(Design::NestedCohort, Scenario::Good, &GRID, H, (4000, 3000), &options(), 11)
            .unwrap();
    let grids: Vec<Vec<f64>> = estimate.grid.iter().map(|point| point.row_scores.clone()).collect();
    for point in &estimate.grid {
        let score_mean = point.row_scores.iter().sum::<f64>() / point.row_scores.len() as f64;
        assert!((score_mean - point.estimate).abs() < 1e-8, "{score_mean} vs {}", point.estimate);
    }
    let means =
        smoothed_dose_score_posterior(&grids, PosteriorRequest::IndependentNormal { scale: 1.0e6 })
            .unwrap();
    for (point, mean) in estimate.grid.iter().zip(&means) {
        assert!((mean - point.estimate).abs() < 1e-6, "{mean} vs {}", point.estimate);
        let truth = Scenario::Good.truth(point.dose, H);
        assert!((mean - truth).abs() < 0.2, "{mean} vs {truth}");
    }
}

#[test]
fn smoothed_dose_posterior_refuses_an_external_power_prior() {
    use antecedent_estimate::posterior_mean::{PosteriorRequest, smoothed_dose_score_posterior};
    let err =
        smoothed_dose_score_posterior(&[vec![0.0, 1.0, 2.0]], PosteriorRequest::ExternalPower)
            .unwrap_err();
    let EstimationError::Refused { message, .. } = err else {
        panic!("expected a refusal");
    };
    assert!(
        message.contains(
            antecedent_core::reason_details::smoothed_dose_posterior::EXTERNAL_POWER_PRIOR
        ),
        "{message}"
    );
}

#[test]
fn smoothed_dose_posterior_consumer_replays_the_score_mean() {
    use antecedent_estimate::posterior_mean::{PosteriorRequest, smoothed_dose_score_posterior};
    let means = smoothed_dose_score_posterior(
        &[vec![1.0, 3.0]],
        PosteriorRequest::IndependentNormal { scale: 1.0 },
    )
    .unwrap();
    let n = 2.0;
    let sample_mean = 2.0;
    let variance = 2.0;
    let weight = (n / variance) / (n / variance + 1.0);
    assert!((means[0] - weight * sample_mean).abs() < 1e-12, "{}", means[0]);
}

#[test]
fn a_missing_outcome_dose_or_covariate_is_refused_instead_of_the_row_being_dropped() {
    let base = draw(Design::IndependentSamples, Scenario::Good, 1500, 1000, 4);
    let q = query(&GRID, H);
    let id = identify(&q);
    assert!(antecedent_estimate::validate_smoothed_dose(&id, &q, &base, &options()).is_ok());
    let edits: [(&str, fn(&mut SmoothedDoseInput)); 3] = [
        ("outcome", |i| i.outcome[2] = f64::NAN),
        ("dose", |i| i.dose[2] = f64::NAN),
        ("covariate", |i| i.covariates[0][2] = f64::NAN),
    ];
    for (column, edit) in edits {
        let mut input = base.clone();
        edit(&mut input);
        let error = antecedent_estimate::validate_smoothed_dose(&id, &q, &input, &options())
            .err()
            .unwrap_or_else(|| panic!("a missing {column} was accepted"));
        let text = error.to_string();
        assert!(
            text.contains("finite")
                || text
                    .contains(antecedent_core::reason_details::dose_response::DOSE_DENSITY_INVALID)
                || text.contains("invalid certified smoothed dose transport input"),
            "{column}: {text}"
        );
    }
}
