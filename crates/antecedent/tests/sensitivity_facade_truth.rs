//! Facade truth for the sensitivity publishers: each value is read from the `antecedent`
//! publishing route and checked against the hand derivation of its kernel test.
//!
//! * Marginal sensitivity model (`antecedent-validate/tests/msm_sensitivity.rs`): two strata
//!   of mass 1/2, propensities 0.5 and 0.25, binary outcome rates 0.8 / 0.4 and 0.5 / 0.3. At
//!   `Lambda = 2` the sharp ATE bounds are `[0.04375, 0.4875]` by the stratum-wise shift
//!   algebra written out there.
//! * Mechanism discrepancy (`antecedent-estimate/tests/mechanism_discrepancy.rs`): source rows
//!   `x = 0..3`, `y = 1, 3, 2, 4`; the target adds `0.5 x`. The slope difference is 0.5 with
//!   summed variance `2 * 0.18 = 0.36`, so `W = 0.25 / 0.36` on one degree of freedom and
//!   `p = erfc(sqrt(W / 2)) = 0.40465676192728617`.
//! * Mechanism posterior (`antecedent-estimate/tests/mechanism_ridge_exact.rs`): with
//!   `sigma2 = 0.9` and prior scale `s`, `lambda = 0.9 / s^2` and the ridge solution is
//!   `beta_1 = 16 / (20 + 4 lambda)`, `beta_0 = (26 + 10 lambda) / (20 + 4 lambda)`.
//! * MNAR shift (`antecedent-validate/tests/mnar_sensitivity.rs`): treated outcomes 1..=6 with
//!   4 missing, control 0..=4 with 5 missing; `effect(delta) = 1.5 + delta (l1 f1 - l0 f0)`.
//!   Treated-only loading tips the sign at `delta = -3.75` and the decision "effect above 1" at
//!   `-1.25`; common loading tips the sign at `delta = 15`.
//!
//! None of these routes returns a value carrying its unit, so each test declares the capability
//! its publishing route decides.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_discrepancy::{
    MeasurementWire, MechanismDiscrepancyRequestWire, MechanismMeasurement, MechanismSummary,
    ParentSpec, ParentWire, PopulationSample, PopulationWire, consume_mechanism_discrepancy,
    published_mechanism_discrepancy, summarize_sample,
};
use antecedent::analysis::mnar_sensitivity::{
    ArmLoading, MnarConclusionKind, MnarData, MnarDecision, MnarMechanism, MnarModel,
    MnarSensitivitySpec, mnar_sensitivity_in,
};
use antecedent::analysis::msm_sensitivity::{MsmOutcomeLaw, MsmStratum, published_msm_ate_bounds};
use antecedent::analysis::posterior_point::{self, mechanism_coefficients};
use antecedent_core::ExecutionContext;
use antecedent_estimate::posterior_mean::PosteriorRequest;

fn close(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!((actual - expected).abs() <= tolerance, "{what}: {actual} vs {expected}");
}

// ------------------------------------------------------------- marginal sensitivity model

fn stratum(mass: f64, propensity: f64, r1: f64, r0: f64) -> MsmStratum {
    let binary =
        |rate: f64| MsmOutcomeLaw { values: vec![0.0, 1.0], probabilities: vec![1.0 - rate, rate] };
    MsmStratum { mass, propensity, treated: binary(r1), control: binary(r0) }
}

#[test]
fn published_msm_bounds_at_lambda_two_match_the_hand_derivation() {
    antecedent::evidence_unit!("capability", "design_based.msm_bounds_estimate");
    let ctx = ExecutionContext::for_tests(1);
    let strata = [stratum(0.5, 0.5, 0.8, 0.4), stratum(0.5, 0.25, 0.5, 0.3)];
    let point = published_msm_ate_bounds(&strata, 2.0, &ctx).unwrap();
    close(point.lower, 0.04375, 1e-12, "lower");
    close(point.upper, 0.4875, 1e-12, "upper");
    // Lambda = 1 is the identified stratified ATE 0.5 * 0.4 + 0.5 * 0.2.
    let identified = published_msm_ate_bounds(&strata, 1.0, &ctx).unwrap();
    close(identified.lower, 0.3, 1e-12, "identified lower");
    close(identified.upper, 0.3, 1e-12, "identified upper");
}

/// `posterior_point::marginal_structural_model` with concentration 1: masses stay (.5,.5), every
/// contrast shrinks by 1/3, posterior-mean ATE 0.3/3=0.1
#[test]
fn published_msm_posterior_mean_is_the_hand_dirichlet_update() {
    antecedent::evidence_unit!("capability", "design_based.marginal_structural_model_bayesian");
    let ctx = ExecutionContext::for_tests(2);
    // Two binary strata of mass 1/2 with treated/control rates 0.8/0.4 and 0.5/0.3. At
    // concentration 1 every probability p becomes (p + 1) / (1 + 2) and the masses stay
    // (1/2, 1/2); each rate difference shrinks by 1/3, so the identified contrast of the
    // updated law is (0.4 * 0.5 + 0.2 * 0.5) / 3 = 0.1.
    let strata = [stratum(0.5, 0.5, 0.8, 0.4), stratum(0.5, 0.25, 0.5, 0.3)];
    let got = posterior_point::marginal_structural_model(
        &strata,
        PosteriorRequest::IndependentNormal { scale: 1.0 },
        &ctx,
    )
    .unwrap();
    close(got, 0.1, 1e-12, "posterior-mean ATE");
}

// ------------------------------------------------------------------ mechanism discrepancy

const X: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
const YS: [f64; 4] = [1.0, 3.0, 2.0, 4.0];
/// `YS + 0.5 x`: slope shifted by 0.5, intercept unchanged.
const YT_SLOPE: [f64; 4] = [1.0, 3.5, 3.0, 5.5];

fn sample(label: &str, y: &[f64]) -> PopulationSample {
    PopulationSample {
        label: label.into(),
        measurement: MechanismMeasurement {
            node: "V".into(),
            node_unit: "mg".into(),
            parents: vec![ParentSpec { name: "x".into(), unit: "cm".into() }],
            protocol_id: "protocol-1".into(),
        },
        outcome: y.to_vec(),
        parent_values: vec![X.to_vec()],
        unit_ids: vec![],
    }
}

/// The facade's sufficient statistics of one population's raw rows.
fn summary(label: &str, y: &[f64]) -> MechanismSummary {
    summarize_sample(&sample(label, y)).unwrap()
}

fn wire(summary: &MechanismSummary) -> PopulationWire {
    PopulationWire {
        label: summary.label.clone(),
        measurement: MeasurementWire {
            node: summary.measurement.node.clone(),
            node_unit: summary.measurement.node_unit.clone(),
            parents: summary
                .measurement
                .parents
                .iter()
                .map(|parent| ParentWire { name: parent.name.clone(), unit: parent.unit.clone() })
                .collect(),
            protocol_id: summary.measurement.protocol_id.clone(),
        },
        n: summary.n as u64,
        xtx: summary.xtx.clone(),
        xty: summary.xty.clone(),
        yty: summary.yty,
    }
}

#[test]
fn published_discrepancy_of_a_slope_shift_matches_the_df1_closed_form() {
    antecedent::evidence_unit!("capability", "propagation_chain.mechanism_discrepancy_diagnostic");
    let ctx = ExecutionContext::for_tests(3);
    let source = summary("source", &YS);
    // Sufficient statistics by hand: X'X = [[4, 6], [6, 14]], X'y = [10, 19], y'y = 30.
    assert_eq!(source.xtx, [4.0, 6.0, 6.0, 14.0]);
    assert_eq!(source.xty, [10.0, 19.0]);
    close(source.yty, 30.0, 1e-12, "y'y");
    let request = MechanismDiscrepancyRequestWire {
        source: wire(&source),
        target: wire(&summary("target", &YT_SLOPE)),
        compare_intercept: false,
        alpha: 0.05,
        power: 0.8,
        dependence: "independent".to_owned(),
    };
    let artifact = published_mechanism_discrepancy(&request, &ctx).unwrap();
    let w = 0.25 / 0.36;
    let check =
        |result: &antecedent::analysis::mechanism_discrepancy::MechanismDiscrepancyReportWire| {
            let test = &result.result;
            assert_eq!(test.degrees_of_freedom, 1);
            close(test.statistic, w, 1e-9, "W");
            // P(chi2_1 > w) = erfc(sqrt(w / 2)), the value from Python's math.erfc.
            close(test.p_value, 0.404_656_761_927_286_17, 1e-9, "p (df 1)");
            assert_eq!(test.coefficients.len(), 1);
            let slope = &test.coefficients[0];
            assert_eq!(slope.name, "x");
            close(slope.difference, 0.5, 1e-9, "delta");
            close(slope.standard_error, 0.6, 1e-9, "se");
            close(slope.z, 0.5 / 0.6, 1e-9, "z");
            close(slope.p_holm, slope.p_value, 1e-9, "holm over one coefficient");
            assert_eq!(test.conclusion, "not_rejected");
            assert!(!test.non_rejection_certifies_invariance);
        };
    check(&artifact.report());
    // The consumer recomputes the same diagnostic from the sealed bytes.
    let bytes = artifact.to_bytes("facade-slope-shift").unwrap();
    let consumed = consume_mechanism_discrepancy(&bytes, Some(artifact.identity())).unwrap();
    check(&consumed.report());
}

#[test]
fn published_mechanism_posterior_mean_is_the_exact_ridge_solution() {
    antecedent::evidence_unit!("capability", "design_based.mechanism_discrepancy_bayesian");
    let ctx = ExecutionContext::for_tests(5);
    let source = summary("source", &YS);
    let mut previous_slope = 0.0;
    for scale in [0.5, 1.0, 2.0, 4.0] {
        let posterior =
            mechanism_coefficients(&source, PosteriorRequest::IndependentNormal { scale }, &ctx)
                .unwrap();
        // sigma2 = RSS / (n - p) = 1.8 / 2.
        let lambda = 0.9 / (scale * scale);
        let det = 20.0 + 4.0 * lambda;
        close(posterior[0], (26.0 + 10.0 * lambda) / det, 1e-10, &format!("intercept, s {scale}"));
        close(posterior[1], 16.0 / det, 1e-10, &format!("slope, s {scale}"));
        assert!(posterior[1] > previous_slope && posterior[1] < 0.8);
        previous_slope = posterior[1];
    }
}

// --------------------------------------------------------------------------------- MNAR

fn shift_data() -> (Vec<f64>, Vec<Option<f64>>) {
    let mut treatment = vec![1.0; 10];
    treatment.extend(vec![0.0; 10]);
    let mut outcome: Vec<Option<f64>> = (1..=6).map(|v| Some(f64::from(v))).collect();
    outcome.extend([None; 4]);
    outcome.extend((0..=4).map(|v| Some(f64::from(v))));
    outcome.extend([None; 5]);
    (treatment, outcome)
}

fn shift(loading: ArmLoading, lower: f64, upper: f64) -> MnarSensitivitySpec {
    MnarSensitivitySpec::new(
        MnarMechanism { model: MnarModel::DeltaPatternMixture, loading },
        lower,
        upper,
    )
}

#[test]
fn published_mnar_shift_tipping_points_match_the_closed_form() {
    antecedent::evidence_unit!("capability", "design_based.missing_outcome_departure_sensitivity");
    let (treatment, outcome) = shift_data();
    let data = MnarData::new(&treatment, &outcome);
    let mut spec = shift(ArmLoading::treated_only(), -10.0, 10.0);
    spec.decisions = vec![MnarDecision { name: "treat".into(), threshold: 1.0 }];
    let result =
        mnar_sensitivity_in(&data, &spec, &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap();
    close(result.mar.effect, 1.5, 1e-12, "MAR effect");
    // Treated-only slope l1 f1 = 0.4: the sign tips at -1.5 / 0.4.
    let sign = result.tipping.iter().find(|t| t.kind == MnarConclusionKind::Sign).unwrap();
    assert_eq!(sign.at_mar, 1);
    let negative = sign.negative.unwrap();
    close(negative.parameter, -3.75, 1e-9, "sign tipping");
    assert!(negative.bracket_lower > negative.parameter);
    // The effect is exactly zero at the tipping point: bisection lands on it or just past.
    assert!(negative.changes_to <= 0);
    assert!(sign.positive.is_none());
    // "Act when the effect exceeds 1" tips at (1 - 1.5) / 0.4.
    let treat = &result.decisions[0];
    assert!(treat.acts_at_mar && treat.changes_within_range);
    close(treat.tipping.negative.unwrap().parameter, -1.25, 1e-9, "decision tipping");
    assert!(treat.tipping.positive.is_none());

    // Common loading: slope 0.4 - 0.5 = -0.1, the sign tips at 15.
    let result = mnar_sensitivity_in(
        &data,
        &shift(ArmLoading::common(), -20.0, 20.0),
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap();
    let sign = result.tipping.iter().find(|t| t.kind == MnarConclusionKind::Sign).unwrap();
    close(sign.positive.unwrap().parameter, 15.0, 1e-9, "common sign tipping");
    assert!(sign.negative.is_none());
}
