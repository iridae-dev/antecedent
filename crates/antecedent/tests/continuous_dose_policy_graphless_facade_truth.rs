//! Facade truth of the continuous-dose-policy graphless rows: each test runs the public
//! `ContinuousDoseResponse` route through `Study::tabular(..).prepare(..).estimate(..)` on a
//! design that meets its row, asserts that the result names the row, and holds the published
//! values to the independent truth of the row's kernel check.
//!
//! * The inverse-density kernel row runs the frozen `interval_supported_known` case of
//!   `antecedent-estimate/tests/oracle_data/estimate_policy_continuous_dose_reference.json`
//!   (exact-rational Fractions on dyadic inputs: 700 rows in two groups, known density), the
//!   only frozen case that meets the row, at the kernel test's tolerances.
//! * The quadratic conjugate posterior row needs three coefficients (the route states its row
//!   only for the measured quadratic model), so the frozen cubic case of
//!   `dose_posterior_reference.json` cannot reach it. The test holds the published draws to the
//!   same closed form the kernel check uses: under `beta | sigma^2 ~ N(0, sigma^2 s^2)` and
//!   `sigma^2 ~ InvGamma(a, b)` each group's window functional is Student-t with mean
//!   `L' m_n` and variance `L' Lambda_n^-1 L b_n / (a_n - 1)`, groups independent and weighted by
//!   their observed fractions, and the Epanechnikov window average of `z^2` is `z_t^2 + c^2 / 5`
//!   for the rescaled half-width `c`. Tolerances are the kernel check's: five Monte Carlo
//!   standard errors for the means and 5% for the variances at 100,000 draws.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    reason = "row counts convert exactly; the 3 x 3 solve indexes rows and columns"
)]

use std::sync::Arc;

use antecedent::support::UnitRef;
use antecedent::{BayesianConfig, DesignPosteriorModel, InferenceMode, Study, StudyResult};
use antecedent_core::{
    CausalQuery, CausalRng, ContinuousDoseResponseQuery, ExecutionContext, FixedGroupDosePolicy,
    VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::dose_basis_regression::ResidualPrior;
use serde_json::Value;

const KERNEL_ROW: &str = "continuous_dose_policy:fixed_group_kernel:inverse_density_kernel_paired_scores:policy_reference_incremental_pointwise_95_normal_intervals";
const POSTERIOR_ROW: &str = "continuous_dose_policy:fixed_group_kernel:quadratic_group_dose_conjugate_posterior:policy_reference_incremental_pointwise_95_posterior_quantiles";

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn unit_of(result: &StudyResult) -> Option<String> {
    result.unit().map(UnitRef::record_id)
}

fn rule(pairs: &[(String, f64)]) -> Arc<[(Arc<str>, f64)]> {
    pairs.iter().map(|(group, dose)| (Arc::<str>::from(group.as_str()), *dose)).collect()
}

fn run(
    data: &TabularData,
    query: ContinuousDoseResponseQuery,
    inference: Option<InferenceMode>,
) -> StudyResult {
    let ctx = ExecutionContext::for_tests(0xD05E);
    let mut builder =
        Study::tabular(data.clone()).query(CausalQuery::ContinuousDoseResponse(query));
    if let Some(inference) = inference {
        builder = builder.inference(inference);
    }
    builder.build().unwrap().prepare(&ctx).unwrap().estimate(data, &ctx).unwrap()
}

// ------------------------------------------------------------------ inverse-density kernel row

fn num(v: &Value) -> f64 {
    v.as_str().unwrap().parse().unwrap()
}

fn nums(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(num).collect()
}

fn close(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs().max(1e-300),
        "{what}: got {got:.17e} want {want:.17e}"
    );
}

fn reference_rule(v: &Value) -> Vec<(String, f64)> {
    v.as_object().unwrap().iter().map(|(g, d)| (g.clone(), num(d))).collect()
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`published_fixed_dose_policy_matches_the_exact_rational_reference`)
#[test]
fn published_fixed_dose_policy_matches_the_exact_rational_reference() {
    antecedent::evidence_unit!("graphless", KERNEL_ROW);
    let reference: Value = serde_json::from_str(include_str!(
        "../../antecedent-estimate/tests/oracle_data/estimate_policy_continuous_dose_reference.json"
    ))
    .unwrap();
    let case = reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"].as_str() == Some("interval_supported_known"))
        .unwrap();
    assert!(case["density_known"].as_bool().unwrap());
    let (dose, density, outcome) =
        (nums(&case["dose"]), nums(&case["density"]), nums(&case["outcome"]));
    let data = TabularData::from_f64_columns([
        ("outcome", outcome.as_slice()),
        ("dose", dose.as_slice()),
        ("density", density.as_slice()),
    ])
    .unwrap();
    let query = ContinuousDoseResponseQuery {
        outcome: v(0),
        dose: v(1),
        dose_density: v(2),
        baseline_groups: case["groups"]
            .as_array()
            .unwrap()
            .iter()
            .map(|g| Arc::<str>::from(g.as_str().unwrap()))
            .collect::<Vec<_>>()
            .into(),
        target_doses: nums(&case["targets"]).into(),
        bandwidth: num(&case["bandwidth"]),
        min_local_support: usize::try_from(case["min_local_support"].as_u64().unwrap()).unwrap(),
        density_provenance: Arc::from("known"),
        fixed_policy: Some(FixedGroupDosePolicy {
            policy_doses: rule(&reference_rule(&case["policy"])),
            reference_doses: rule(&reference_rule(&case["reference"])),
        }),
    };
    let result = run(&data, query, None);
    assert_eq!(unit_of(&result).as_deref(), Some(KERNEL_ROW));
    let response = result.continuous_dose_response().unwrap();

    let want = case["response"].as_array().unwrap();
    assert_eq!(response.points.len(), want.len(), "cells");
    for (got, w) in response.points.iter().zip(want) {
        let cell = format!("{} @ {}", got.baseline_group, got.target_dose);
        assert_eq!(got.baseline_group, w["group"].as_str().unwrap());
        close(got.response, num(&w["response"]), 3e-16, &format!("{cell} response"));
        assert_eq!(got.local_rows as u64, w["local_rows"].as_u64().unwrap(), "{cell}");
        close(got.effective_sample_size, num(&w["ess"]), 1e-12, &format!("{cell} ess"));
        close(got.minimum_dose_density, num(&w["min_density"]), 1e-15, &cell);
        close(got.maximum_normalized_weight, num(&w["max_norm_weight"]), 1e-12, &cell);
        close(got.local_outcome_sd, num(&w["local_sd"]), 1e-9, &format!("{cell} sd"));
    }

    let value = response.fixed_policy.as_ref().unwrap();
    let f = &case["fixed"];
    close(value.policy_value, num(&f["policy_value"]), 3e-16, "policy");
    close(value.reference_value, num(&f["reference_value"]), 3e-16, "reference");
    let ulp = f64::EPSILON * num(&f["policy_value"]).abs();
    assert!(
        (value.incremental_value - num(&f["incremental_value"])).abs() <= 2.0 * ulp,
        "incremental {} vs {}",
        value.incremental_value,
        num(&f["incremental_value"])
    );
    for (got, key) in [
        (value.policy_variance, "policy_variance"),
        (value.reference_variance, "reference_variance"),
        (value.incremental_variance, "incremental_variance"),
    ] {
        close(got, num(&f[key]), 1e-12, key);
    }
    assert_eq!(value.minimum_local_rows as u64, f["minimum_local_rows"].as_u64().unwrap());
    close(
        value.minimum_effective_sample_size,
        num(&f["minimum_effective_sample_size"]),
        1e-12,
        "ess",
    );
    close(value.maximum_normalized_weight, num(&f["maximum_normalized_weight"]), 1e-12, "weight");
    close(value.minimum_dose_density, num(&f["minimum_dose_density"]), 1e-15, "density");
    assert!(f["interval_supported"].as_bool().unwrap());
    for (interval, centre, variance) in [
        (value.policy_interval_95, value.policy_value, value.policy_variance),
        (value.reference_interval_95, value.reference_value, value.reference_variance),
        (value.incremental_interval_95, value.incremental_value, value.incremental_variance),
    ] {
        let [lo, hi] = interval.expect("the row publishes all three intervals");
        let radius = 1.959_963_984_540_054 * variance.sqrt();
        close(hi - lo, 2.0 * radius, 1e-12, "width");
        close(f64::midpoint(hi, lo), centre, 1e-12, "centre");
    }
}

// --------------------------------------------------------- quadratic conjugate posterior row

const CURVES: [[f64; 3]; 2] = [[1.0, 0.5, 0.25], [2.0, -0.3, 0.4]];
const POLICY: [f64; 2] = [1.5, 2.5];
const REFERENCE: [f64; 2] = [2.5, 1.5];
const SUPPORT: (f64, f64) = (0.0, 4.0);
const BANDWIDTH: f64 = 1.0;
const SCALE: f64 = 10.0;
const SHAPE: f64 = 1.0;
const IG_SCALE: f64 = 1.0;
const DRAWS: usize = 100_000;

fn rescale(dose: f64) -> f64 {
    (2.0 * dose - SUPPORT.0 - SUPPORT.1) / (SUPPORT.1 - SUPPORT.0)
}

/// The Epanechnikov window average of `(1, z, z^2)` at rule dose `t`: the window's variance on
/// the rescaled axis is `c^2 / 5` with `c = 2 h / (hi - lo)`.
fn window_functional(target: f64) -> [f64; 3] {
    let z = rescale(target);
    let c = 2.0 * BANDWIDTH / (SUPPORT.1 - SUPPORT.0);
    [1.0, z, z * z + c * c / 5.0]
}

fn solve3(a: [[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let mut m = [[0.0; 4]; 3];
    for r in 0..3 {
        m[r][..3].copy_from_slice(&a[r]);
        m[r][3] = b[r];
    }
    for p in 0..3 {
        let pivot = m[p][p];
        for c in 0..4 {
            m[p][c] /= pivot;
        }
        for r in 0..3 {
            if r != p {
                let factor = m[r][p];
                for c in 0..4 {
                    m[r][c] -= factor * m[p][c];
                }
            }
        }
    }
    [m[0][3], m[1][3], m[2][3]]
}

/// Exact Student-t mean and variance of the policy, reference and incremental values.
fn conjugate_moments(dose: &[f64], outcome: &[f64], groups: &[usize]) -> ([f64; 3], [f64; 3]) {
    let n = dose.len() as f64;
    let (mut means, mut variances) = ([0.0; 3], [0.0; 3]);
    for group in 0..2 {
        let (mut gram, mut xty, mut yty, mut rows) = ([[0.0; 3]; 3], [0.0; 3], 0.0, 0.0);
        for i in (0..dose.len()).filter(|&i| groups[i] == group) {
            let z = rescale(dose[i]);
            let x = [1.0, z, z * z];
            for r in 0..3 {
                for c in 0..3 {
                    gram[r][c] += x[r] * x[c];
                }
                xty[r] += x[r] * outcome[i];
            }
            yty += outcome[i] * outcome[i];
            rows += 1.0;
        }
        for r in 0..3 {
            gram[r][r] += 1.0 / (SCALE * SCALE);
        }
        let mean = solve3(gram, xty);
        let quadratic: f64 = (0..3).map(|r| mean[r] * xty[r]).sum();
        let shape = SHAPE + rows / 2.0;
        let scale = IG_SCALE + (yty - quadratic) / 2.0;
        let fraction = rows / n;
        let (p, q) = (window_functional(POLICY[group]), window_functional(REFERENCE[group]));
        let d = [p[0] - q[0], p[1] - q[1], p[2] - q[2]];
        for (slot, l) in [p, q, d].iter().enumerate() {
            let spread = solve3(gram, *l);
            let quad: f64 = (0..3).map(|r| l[r] * spread[r]).sum();
            means[slot] += fraction * (0..3).map(|r| l[r] * mean[r]).sum::<f64>();
            variances[slot] += fraction * fraction * quad * scale / (shape - 1.0);
        }
    }
    (means, variances)
}

fn normal(rng: &mut CausalRng) -> f64 {
    let radius = (-2.0 * (1.0 - rng.next_f64()).ln()).sqrt();
    radius * (std::f64::consts::TAU * rng.next_f64()).cos()
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`published_dose_policy_posterior_has_the_student_t_moments_of_the_conjugate_model`)
#[test]
fn published_dose_policy_posterior_has_the_student_t_moments_of_the_conjugate_model() {
    antecedent::evidence_unit!("graphless", POSTERIOR_ROW);
    // Two groups of 200 with exactly quadratic curves, doses uniform on [0, 4], unit noise.
    let mut rng = CausalRng::from_seed(29);
    let (mut dose, mut outcome, mut group_of) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..400 {
        let group = i % 2;
        let d = 4.0 * rng.next_f64();
        let [a, b, c] = CURVES[group];
        dose.push(d);
        outcome.push(a + b * d + c * d * d + normal(&mut rng));
        group_of.push(group);
    }
    let density = vec![1.0; dose.len()];
    let data = TabularData::from_f64_columns([
        ("outcome", outcome.as_slice()),
        ("dose", dose.as_slice()),
        ("density", density.as_slice()),
    ])
    .unwrap();
    let rules = |doses: [f64; 2]| -> Arc<[(Arc<str>, f64)]> {
        [(Arc::<str>::from("A"), doses[0]), (Arc::<str>::from("B"), doses[1])].into_iter().collect()
    };
    let query = ContinuousDoseResponseQuery {
        outcome: v(0),
        dose: v(1),
        dose_density: v(2),
        baseline_groups: group_of
            .iter()
            .map(|&g| Arc::<str>::from(if g == 0 { "A" } else { "B" }))
            .collect::<Vec<_>>()
            .into(),
        target_doses: Arc::from([]),
        bandwidth: BANDWIDTH,
        min_local_support: 20,
        density_provenance: Arc::from("known"),
        fixed_policy: Some(FixedGroupDosePolicy {
            policy_doses: rules(POLICY),
            reference_doses: rules(REFERENCE),
        }),
    };
    let model = DesignPosteriorModel::DosePolynomial {
        support: SUPPORT,
        coefficient_scales: Arc::from([SCALE, SCALE, SCALE].as_slice()),
        residual: ResidualPrior::InverseGamma { shape: SHAPE, scale: IG_SCALE },
    };
    let inference =
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(DRAWS).design_model(model));
    let result = run(&data, query, Some(inference));
    assert_eq!(unit_of(&result).as_deref(), Some(POSTERIOR_ROW));

    let row = result.posterior_row().expect("the posterior row");
    assert_eq!(row.coordinates, ["policy_value", "reference_value", "incremental_value"]);
    assert_eq!(row.draws, DRAWS);
    let covariance = row.covariance.as_ref().expect("the draw covariance");
    let (means, variances) = conjugate_moments(&dose, &outcome, &group_of);
    let n = DRAWS as f64;
    for slot in 0..3 {
        let sd = variances[slot].sqrt();
        assert!(
            (row.mean[slot] - means[slot]).abs() < 5.0 * sd / n.sqrt(),
            "mean {slot}: {} vs {}",
            row.mean[slot],
            means[slot]
        );
        // Student-t on about 200 degrees of freedom: the draw variance has a relative standard
        // error near 0.0045 at 100,000 draws, so 5% is well beyond Monte Carlo error.
        close(covariance[slot * 3 + slot], variances[slot], 0.05, "draw variance");
        assert!(row.lower[slot] < row.mean[slot] && row.mean[slot] < row.upper[slot]);
    }
}
