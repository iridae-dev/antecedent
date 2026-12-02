//! Policy-value graphless rows through the study facade, against the independent truths their
//! kernel checks use.
//!
//! * Binary IPW, held-out AIPW and cross-fitted AIPW scores: the frozen rational reference
//!   `antecedent-estimate/tests/oracle_data/policy_value_reference.json` (written in
//!   `fractions.Fraction` arithmetic by `policy_value_reference.py`), reached through
//!   `Study::tabular(..).query(CausalQuery::PolicyValue(..))`, plus the published pointwise 95%
//!   intervals of a 600-row design written from their definition.
//! * Uplift bins and their intervals, multi-action CATE group intervals: the hand computations of
//!   `graphless_published_intervals_known_truth.rs`, on the same fixtures.
//! * Finite-class regret: the frozen Bonferroni contrasts of the reference JSON.
//! * The Bayesian-bootstrap incremental value: the exact first two moments of the
//!   Dirichlet(1, ..., 1)-weighted mean of the hand inverse-probability scores.
//!
//! Every frequentist result names the graphless row it was decided under; the posterior route
//! returns no unit, so its test declares the row it executes.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    reason = "fixtures build small counters; the reference fixture preserves exact values"
)]

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{BayesianConfig, InferenceMode, Study, StudyResult};
use antecedent_core::{
    CausalQuery, FixedCandidateRegretInputs, MultiActionPolicyInputs, PolicyValueQuery, VariableId,
};
use antecedent_data::TabularData;
use serde_json::Value;

const Z975: f64 = 1.959_963_984_540_054;

const BINARY_IPW: &str = "policy_value:binary_ipw:fixed_randomized_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals";
const BINARY_AIPW: &str = "policy_value:binary_aipw:fixed_held_out_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals";
const BINARY_AIPW_CROSSFIT: &str = "policy_value:binary_aipw_crossfit:fixed_crossfit_randomized_aipw_scores:paired_policy_incremental_pointwise_95_normal_intervals";
const BINARY_IPW_UPLIFT: &str = "policy_value:binary_ipw_uplift:fixed_randomized_ipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals";
const BINARY_AIPW_UPLIFT: &str = "policy_value:binary_aipw_uplift:fixed_held_out_randomized_aipw_frozen_rank_scores:paired_policy_incremental_and_all_uplift_pointwise_95_normal_intervals";
const BINARY_IPW_REGRET: &str = "policy_value:binary_ipw_regret:fixed_randomized_ipw_finite_class_scores:finite_class_regret_simultaneous_95_normal_interval";
const MULTI_ACTION_IPW: &str = "policy_value:multi_action_ipw:fixed_randomized_multi_action_ipw_scores:paired_policy_incremental_pointwise_95_normal_intervals";
const MULTI_ACTION_CATE: &str = "policy_value:multi_action_ipw_cate:fixed_randomized_multi_action_ipw_fixed_group_scores:paired_policy_incremental_and_all_cate_pointwise_95_normal_intervals";
const BINARY_IPW_POSTERIOR: &str = "policy_value:binary_ipw:fixed_randomized_ipw_scores_bayesian_bootstrap:incremental_pointwise_95_posterior_quantiles";

// ------------------------------------------------------------------ shared plumbing

fn cases(kind: &str) -> Vec<Value> {
    serde_json::from_str::<Value>(include_str!(
        "../../antecedent-estimate/tests/oracle_data/policy_value_reference.json"
    ))
    .unwrap()["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["kind"] == kind)
        .cloned()
        .collect()
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()
}

fn bools(v: &Value) -> Vec<bool> {
    v.as_array().unwrap().iter().map(|x| x.as_bool().unwrap()).collect()
}

fn idx(v: &Value) -> Vec<usize> {
    v.as_array().unwrap().iter().map(|x| usize::try_from(x.as_u64().unwrap()).unwrap()).collect()
}

/// The reference script lists one value per row; a constant list is passed in its scalar form.
fn scalar_or_rows(v: &[f64]) -> Arc<[f64]> {
    if v.iter().all(|x| *x == v[0]) { Arc::from([v[0]]) } else { Arc::from(v) }
}

/// The kernel checks' tolerance: 1e-10 relative to the larger of the value and one.
fn close(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-10 * want.abs().max(1.0), "{what}: got {got} want {want}");
}

/// The published-interval checks' tolerance: 1e-11 relative to one plus the value.
fn close_hand(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() <= 1e-11 * (1.0 + want.abs()), "{what}: got {got}, want {want}");
}

fn spread(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

fn subject_ids(n: usize) -> Arc<[Arc<str>]> {
    (0..n).map(|i| Arc::<str>::from(format!("eval-{i}"))).collect::<Vec<_>>().into()
}

/// A binary query with no nuisance predictions, no uplift and no regret.
fn binary_query(assignment: &[bool], actions: &[bool], reference: &[bool]) -> PolicyValueQuery {
    PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: Arc::from(assignment),
        propensity: Arc::from([0.5]),
        actions: Arc::from(actions),
        reference: Arc::from(reference),
        mu0: Arc::from([]),
        mu1: Arc::from([]),
        costs: Arc::from([0.0]),
        reference_costs: Arc::from([0.0]),
        evaluation_subject_ids: subject_ids(assignment.len()),
        disjoint_training_subjects: false,
        crossfit_fold_ownership_valid: false,
        global_constraints_present: false,
        multi_action: None,
        uplift_bins: Arc::from([]),
        uplift_bin_count: 0,
        uplift_training_subject_ids: Arc::from([]),
        regret: None,
    }
}

/// A multi-action query: every binary field empty.
fn multi_query(policy: MultiActionPolicyInputs) -> PolicyValueQuery {
    let n = policy.assignment.len();
    PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: Arc::from([]),
        propensity: Arc::from([]),
        actions: Arc::from([]),
        reference: Arc::from([]),
        mu0: Arc::from([]),
        mu1: Arc::from([]),
        costs: Arc::from([]),
        reference_costs: Arc::from([]),
        evaluation_subject_ids: subject_ids(n),
        disjoint_training_subjects: false,
        crossfit_fold_ownership_valid: false,
        global_constraints_present: false,
        multi_action: Some(policy),
        uplift_bins: Arc::from([]),
        uplift_bin_count: 0,
        uplift_training_subject_ids: Arc::from([]),
        regret: None,
    }
}

/// Run the policy-value study on `outcome` and return its result.
fn run(outcome: &[f64], query: PolicyValueQuery, seed: u64) -> StudyResult {
    let data = TabularData::from_f64_columns([("outcome", outcome)]).unwrap();
    let ctx = ExecutionContext::for_tests(seed);
    Study::tabular(data.clone())
        .query(CausalQuery::PolicyValue(query))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap()
}

/// The result was decided under the graphless row `row`.
fn assert_unit(result: &StudyResult, row: &str) {
    let unit = result.unit().expect("a policy-value result names the row it was decided under");
    assert_eq!(unit.kind(), "graphless");
    assert_eq!(unit.record_id(), row);
}

// ------------------------------------------------------- frozen binary reference cases

/// Run one frozen binary case through the facade and compare every published score.
fn check_binary_case(case: &Value, ownership: Option<(bool, bool)>, row: &str, seed: u64) {
    let name = case["name"].as_str().unwrap();
    let y = floats(&case["y"]);
    let mut query =
        binary_query(&bools(&case["t"]), &bools(&case["actions"]), &bools(&case["reference"]));
    query.propensity = scalar_or_rows(&floats(&case["e"]));
    query.costs = scalar_or_rows(&floats(&case["costs"]));
    query.reference_costs = scalar_or_rows(&floats(&case["reference_costs"]));
    if let Some((disjoint, crossfit)) = ownership {
        query.mu0 = Arc::from(floats(&case["mu0"]));
        query.mu1 = Arc::from(floats(&case["mu1"]));
        query.disjoint_training_subjects = disjoint;
        query.crossfit_fold_ownership_valid = crossfit;
    }
    let result = run(&y, query, seed);
    assert_unit(&result, row);
    let answer = result.policy_value().expect("a policy-value answer");
    for (got, key) in [
        (answer.policy_value, "policy_value"),
        (answer.reference_value, "reference_value"),
        (answer.incremental_value, "incremental_value"),
        (answer.policy_standard_error, "policy_se"),
        (answer.reference_standard_error, "reference_se"),
        (answer.incremental_standard_error, "incremental_se"),
        (answer.treatment_rate, "treatment_rate"),
        (answer.total_cost, "total_cost"),
        (answer.propensity_min, "propensity_min"),
        (answer.propensity_max, "propensity_max"),
    ] {
        close(got, case[key].as_f64().unwrap(), &format!("{name} {key}"));
    }
    close(answer.relative_value_gap, answer.reference_value - answer.policy_value, name);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`binary_ipw_facade_scores_match_the_frozen_rational_reference`)
#[test]
fn binary_ipw_facade_scores_match_the_frozen_rational_reference() {
    antecedent::evidence_unit!("graphless", BINARY_IPW);
    let ipw: Vec<Value> =
        cases("binary").into_iter().filter(|case| case["mu0"].is_null()).collect();
    assert_eq!(ipw.len(), 3, "scalar, extreme-propensity and two-row IPW cases");
    for (seed, case) in (0..).zip(&ipw) {
        check_binary_case(case, None, BINARY_IPW, 100 + seed);
    }
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`held_out_aipw_facade_scores_match_the_frozen_rational_reference`)
#[test]
fn held_out_aipw_facade_scores_match_the_frozen_rational_reference() {
    antecedent::evidence_unit!("graphless", BINARY_AIPW);
    let aipw: Vec<Value> =
        cases("binary").into_iter().filter(|case| !case["mu0"].is_null()).collect();
    assert_eq!(aipw.len(), 3, "scalar, extreme-propensity and 1e7-offset AIPW cases");
    for (seed, case) in (0..).zip(&aipw) {
        check_binary_case(case, Some((true, false)), BINARY_AIPW, 200 + seed);
    }
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`crossfit_aipw_facade_scores_match_the_frozen_rational_reference`)
#[test]
fn crossfit_aipw_facade_scores_match_the_frozen_rational_reference() {
    antecedent::evidence_unit!("graphless", BINARY_AIPW_CROSSFIT);
    // Cross-fitted fold ownership changes the row, never the score: the same exact values.
    let aipw: Vec<Value> =
        cases("binary").into_iter().filter(|case| !case["mu0"].is_null()).collect();
    for (seed, case) in (0..).zip(&aipw) {
        check_binary_case(case, Some((false, true)), BINARY_AIPW_CROSSFIT, 300 + seed);
    }
}

// ------------------------------------------------------- 600-row published intervals

struct PolicyFixture {
    outcome: Vec<f64>,
    assignment: Vec<bool>,
    actions: Vec<bool>,
    reference: Vec<bool>,
    bins: Vec<usize>,
}

/// The fixture of `graphless_published_intervals_known_truth.rs`.
fn policy_fixture() -> PolicyFixture {
    let n = 600;
    PolicyFixture {
        outcome: (0..n)
            .map(|i| 1.0 + (i % 300) as f64 / 300.0 + 0.8 * (spread(40 + i as u64) - 0.5))
            .collect(),
        assignment: (0..n).map(|i| i % 2 == 0).collect(),
        actions: (0..n).map(|i| i % 3 != 0).collect(),
        reference: vec![false; n],
        bins: (0..n).map(|i| i / 300).collect(),
    }
}

/// Held-out nuisance predictions of the AIPW published-interval check.
fn aipw_nuisance(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mu0: Vec<f64> = (0..n)
        .map(|i| 1.0 + 0.5 * (i % 300) as f64 / 300.0 + 0.1 * spread(90 + i as u64))
        .collect();
    let mu1: Vec<f64> = (0..n).map(|i| mu0[i] + 0.3 + 0.2 * spread(95 + i as u64)).collect();
    (mu0, mu1)
}

/// The fixture as a facade query at p = 1/2 with policy cost 0.1.
fn fixture_query(f: &PolicyFixture, nuisance: Option<&(Vec<f64>, Vec<f64>)>) -> PolicyValueQuery {
    let mut query = binary_query(&f.assignment, &f.actions, &f.reference);
    query.costs = Arc::from([0.1]);
    if let Some((mu0, mu1)) = nuisance {
        query.mu0 = Arc::from(mu0.as_slice());
        query.mu1 = Arc::from(mu1.as_slice());
    }
    query
}

/// The scalar policy and incremental intervals written from the score definitions.
fn assert_hand_policy_intervals(
    result: &StudyResult,
    f: &PolicyFixture,
    nuisance: Option<&(Vec<f64>, Vec<f64>)>,
) {
    let (n, p, cost) = (f.outcome.len(), 0.5, 0.1);
    let score = |i: usize, a: bool| {
        let expected = nuisance.map_or(0.0, |(m0, m1)| if a { m1[i] } else { m0[i] });
        expected
            + if f.assignment[i] == a {
                (f.outcome[i] - expected) / if a { p } else { 1.0 - p }
            } else {
                0.0
            }
    };
    let policy: Vec<f64> =
        (0..n).map(|i| score(i, f.actions[i]) - cost * f64::from(f.actions[i])).collect();
    let reference: Vec<f64> = (0..n).map(|i| score(i, f.reference[i])).collect();
    let incremental: Vec<f64> = policy.iter().zip(&reference).map(|(a, b)| a - b).collect();
    let nf = n as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / nf;
    let se = |v: &[f64]| {
        let m = mean(v);
        (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (nf * (nf - 1.0))).sqrt()
    };
    let answer = result.policy_value().expect("a policy-value answer");
    close_hand(answer.policy_value, mean(&policy), "policy value");
    close_hand(answer.reference_value, mean(&reference), "reference value");
    close_hand(answer.incremental_standard_error, se(&incremental), "incremental se");
    let policy_interval = answer.policy_interval_95.expect("600 rows publish the policy interval");
    close_hand(policy_interval[0], mean(&policy) - Z975 * se(&policy), "policy lower");
    close_hand(policy_interval[1], mean(&policy) + Z975 * se(&policy), "policy upper");
    let incremental_interval =
        answer.incremental_interval_95.expect("600 rows publish the incremental interval");
    close_hand(
        incremental_interval[0],
        mean(&incremental) - Z975 * se(&incremental),
        "incremental lower",
    );
    close_hand(
        incremental_interval[1],
        mean(&incremental) + Z975 * se(&incremental),
        "incremental upper",
    );
}

/// The two frozen-rank uplift bins and their intervals written from the Horvitz-Thompson scores.
fn assert_hand_uplift_bins(result: &StudyResult, f: &PolicyFixture) {
    let p = 0.5;
    let bins = &result.policy_value().expect("a policy-value answer").uplift_bins;
    assert_eq!(bins.len(), 2);
    for (b, bin) in bins.iter().enumerate() {
        let scores: Vec<f64> = (0..f.outcome.len())
            .filter(|&i| f.bins[i] == b)
            .map(|i| if f.assignment[i] { f.outcome[i] / p } else { -f.outcome[i] / (1.0 - p) })
            .collect();
        let m = scores.len() as f64;
        let effect = scores.iter().sum::<f64>() / m;
        let se =
            (scores.iter().map(|s| (s - effect).powi(2)).sum::<f64>() / (m * (m - 1.0))).sqrt();
        assert_eq!(bin.evaluation_rows, 300);
        close_hand(bin.effect, effect, "bin effect");
        close_hand(bin.standard_error, se, "bin standard error");
        let interval = bin.interval_95.expect("300 rows and 150 per arm publish a bin interval");
        close_hand(interval[0], effect - Z975 * se, "bin interval lower");
        close_hand(interval[1], effect + Z975 * se, "bin interval upper");
    }
}

#[test]
fn binary_ipw_facade_intervals_match_the_hand_computation() {
    antecedent::evidence_unit!("graphless", BINARY_IPW);
    let f = policy_fixture();
    let result = run(&f.outcome, fixture_query(&f, None), 401);
    assert_unit(&result, BINARY_IPW);
    assert_hand_policy_intervals(&result, &f, None);
}

#[test]
fn held_out_aipw_facade_intervals_match_the_hand_computation() {
    antecedent::evidence_unit!("graphless", BINARY_AIPW);
    let f = policy_fixture();
    let nuisance = aipw_nuisance(f.outcome.len());
    let mut query = fixture_query(&f, Some(&nuisance));
    query.disjoint_training_subjects = true;
    let result = run(&f.outcome, query, 402);
    assert_unit(&result, BINARY_AIPW);
    assert_hand_policy_intervals(&result, &f, Some(&nuisance));
}

#[test]
fn crossfit_aipw_facade_intervals_match_the_hand_computation() {
    antecedent::evidence_unit!("graphless", BINARY_AIPW_CROSSFIT);
    let f = policy_fixture();
    let nuisance = aipw_nuisance(f.outcome.len());
    let mut query = fixture_query(&f, Some(&nuisance));
    query.crossfit_fold_ownership_valid = true;
    let result = run(&f.outcome, query, 403);
    assert_unit(&result, BINARY_AIPW_CROSSFIT);
    assert_hand_policy_intervals(&result, &f, Some(&nuisance));
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`ipw_uplift_facade_bins_and_policy_intervals_match_the_hand_computation`)
#[test]
fn ipw_uplift_facade_bins_and_policy_intervals_match_the_hand_computation() {
    antecedent::evidence_unit!("graphless", BINARY_IPW_UPLIFT);
    let f = policy_fixture();
    let mut query = fixture_query(&f, None);
    query.uplift_bins = Arc::from(f.bins.as_slice());
    query.uplift_bin_count = 2;
    query.uplift_training_subject_ids = Arc::from([Arc::<str>::from("rank-training")]);
    let result = run(&f.outcome, query, 404);
    assert_unit(&result, BINARY_IPW_UPLIFT);
    assert_hand_uplift_bins(&result, &f);
    assert_hand_policy_intervals(&result, &f, None);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`aipw_uplift_facade_bins_and_policy_intervals_match_the_hand_computation`)
#[test]
fn aipw_uplift_facade_bins_and_policy_intervals_match_the_hand_computation() {
    antecedent::evidence_unit!("graphless", BINARY_AIPW_UPLIFT);
    // The bins are the Horvitz-Thompson bins; the scalar intervals use the doubly robust scores
    // with frozen held-out nuisance predictions.
    let f = policy_fixture();
    let nuisance = aipw_nuisance(f.outcome.len());
    let mut query = fixture_query(&f, Some(&nuisance));
    query.disjoint_training_subjects = true;
    query.uplift_bins = Arc::from(f.bins.as_slice());
    query.uplift_bin_count = 2;
    query.uplift_training_subject_ids = Arc::from([Arc::<str>::from("rank-training")]);
    let result = run(&f.outcome, query, 405);
    assert_unit(&result, BINARY_AIPW_UPLIFT);
    assert_hand_uplift_bins(&result, &f);
    assert_hand_policy_intervals(&result, &f, Some(&nuisance));
}

// ------------------------------------------------------------------ finite-class regret

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`finite_class_regret_facade_interval_matches_the_frozen_bonferroni_contrasts`)
#[test]
fn finite_class_regret_facade_interval_matches_the_frozen_bonferroni_contrasts() {
    antecedent::evidence_unit!("graphless", BINARY_IPW_REGRET);
    let cases = cases("regret");
    assert_eq!(cases.len(), 1);
    let case = &cases[0];
    let (y, t, e) = (floats(&case["y"]), bools(&case["t"]), floats(&case["e"]));
    let candidates: Vec<Vec<bool>> =
        case["candidates"].as_array().unwrap().iter().map(bools).collect();
    let selected = usize::try_from(case["selected"].as_u64().unwrap()).unwrap();
    let mut query = binary_query(&t, &candidates[selected], &vec![false; y.len()]);
    query.propensity = scalar_or_rows(&e);
    query.costs = scalar_or_rows(&floats(&case["costs"]));
    query.regret = Some(FixedCandidateRegretInputs {
        candidates: candidates.iter().map(|c| Arc::<[bool]>::from(c.as_slice())).collect(),
        selected_index: selected,
        training_subject_ids: Arc::from([Arc::<str>::from("selection-training")]),
    });
    let result = run(&y, query, 501);
    assert_unit(&result, BINARY_IPW_REGRET);
    let regret = result.policy_value().unwrap().regret.as_ref().expect("a regret bound");
    assert_eq!(regret.selected_index, selected);
    let values = floats(&case["values"]);
    assert_eq!(regret.candidate_values.len(), values.len());
    for (got, want) in regret.candidate_values.iter().zip(values) {
        close(*got, want, "candidate value");
    }
    close(regret.regret, case["regret"].as_f64().unwrap(), "regret");
    for (got, want) in regret.contrast_standard_errors.iter().zip(floats(&case["ses"])) {
        close(*got, want, "contrast se");
    }
    let want = floats(&case["interval"]);
    close(regret.interval_95[0], want[0], "regret lower");
    close(regret.interval_95[1], want[1], "regret upper");
}

// ------------------------------------------------------------------------ multi-action

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`multi_action_facade_scores_match_the_frozen_rational_reference`)
#[test]
fn multi_action_facade_scores_match_the_frozen_rational_reference() {
    antecedent::evidence_unit!("graphless", MULTI_ACTION_IPW);
    for (seed, case) in (0..).zip(cases("multi")) {
        let name = case["name"].as_str().unwrap();
        let y = floats(&case["y"]);
        let labels: Vec<Arc<str>> = case["labels"]
            .as_array()
            .unwrap()
            .iter()
            .map(|s| Arc::from(s.as_str().unwrap()))
            .collect();
        let (n, k) = (y.len(), labels.len());
        // No strata: the scalar row, not the CATE row.
        let policy = MultiActionPolicyInputs {
            action_labels: Arc::from(labels),
            assignment: Arc::from(idx(&case["assignment"])),
            actions: Arc::from(idx(&case["actions"])),
            reference: Arc::from(idx(&case["reference"])),
            propensities: Arc::from(floats(&case["propensities"])),
            available: Arc::from(vec![true; n * k]),
            costs: Arc::from(floats(&case["costs"])),
            reference_costs: Arc::from(floats(&case["reference_costs"])),
            capacities: Arc::from(vec![n; k]),
            reference_capacities: Arc::from(vec![n; k]),
            budget: None,
            reference_budget: None,
            cate_groups: Arc::from([]),
        };
        let result = run(&y, multi_query(policy), 600 + seed);
        assert_unit(&result, MULTI_ACTION_IPW);
        let answer = result.policy_value().unwrap();
        assert!(answer.multi_action_cate.is_empty());
        for (got, key) in [
            (answer.policy_value, "policy_value"),
            (answer.reference_value, "reference_value"),
            (answer.incremental_value, "incremental_value"),
            (answer.policy_standard_error, "policy_se"),
            (answer.reference_standard_error, "reference_se"),
            (answer.incremental_standard_error, "incremental_se"),
            (answer.treatment_rate, "non_control_rate"),
            (answer.total_cost, "policy_cost"),
            (answer.propensity_min, "propensity_min"),
            (answer.propensity_max, "propensity_max"),
        ] {
            close(got, case[key].as_f64().unwrap(), &format!("{name} {key}"));
        }
    }
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`multi_action_cate_facade_group_intervals_match_the_hand_computation`)
#[test]
fn multi_action_cate_facade_group_intervals_match_the_hand_computation() {
    antecedent::evidence_unit!("graphless", MULTI_ACTION_CATE);
    let (g1, g2) = (360_usize, 330_usize);
    let n = g1 + g2;
    let k = 3;
    let labels: Vec<Arc<str>> = vec![Arc::from("control"), Arc::from("a"), Arc::from("b")];
    let assignment: Vec<usize> = (0..n)
        .map(|i| match i % 10 {
            0..=3 => 0,
            4..=6 => 1,
            _ => 2,
        })
        .collect();
    let outcome: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 0.6 * assignment[i] as f64
                + (if i < g1 { 0.0 } else { 0.5 })
                + (spread(500 + i as u64) - 0.5)
        })
        .collect();
    let group = |i: usize| if i < g1 { "g1" } else { "g2" };
    let policy = MultiActionPolicyInputs {
        action_labels: Arc::from(labels),
        assignment: Arc::from(assignment.clone()),
        actions: Arc::from(vec![0_usize; n]),
        reference: Arc::from(vec![0_usize; n]),
        propensities: Arc::from((0..n).flat_map(|_| [0.4, 0.3, 0.3]).collect::<Vec<_>>()),
        available: Arc::from(vec![true; n * k]),
        costs: Arc::from(vec![0.0; k]),
        reference_costs: Arc::from(vec![0.0; k]),
        capacities: Arc::from(vec![n; k]),
        reference_capacities: Arc::from(vec![n; k]),
        budget: None,
        reference_budget: None,
        cate_groups: Arc::from((0..n).map(|i| Arc::<str>::from(group(i))).collect::<Vec<_>>()),
    };
    let result = run(&outcome, multi_query(policy), 701);
    assert_unit(&result, MULTI_ACTION_CATE);
    let got = &result.policy_value().unwrap().multi_action_cate;
    assert_eq!(got.len(), 4);
    let prob = [0.4, 0.3, 0.3];
    let mut index = 0;
    for name in ["g1", "g2"] {
        let rows: Vec<usize> = (0..n).filter(|&i| group(i) == name).collect();
        for action in 1..k {
            let scores: Vec<f64> = rows
                .iter()
                .map(|&i| {
                    if assignment[i] == action {
                        outcome[i] / prob[action]
                    } else if assignment[i] == 0 {
                        -outcome[i] / prob[0]
                    } else {
                        0.0
                    }
                })
                .collect();
            let m = rows.len() as f64;
            let effect = scores.iter().sum::<f64>() / m;
            let se =
                (scores.iter().map(|s| (s - effect).powi(2)).sum::<f64>() / (m * (m - 1.0))).sqrt();
            let point = &got[index];
            index += 1;
            assert_eq!(point.group, name);
            close_hand(point.effect, effect, "CATE effect");
            close_hand(point.standard_error, se, "CATE standard error");
            let [lo, hi] = point.interval_95.expect("300+ rows, 50+ per arm, overlap 0.3 publish");
            close_hand(lo, effect - Z975 * se, "CATE interval lower");
            close_hand(hi, effect + Z975 * se, "CATE interval upper");
        }
    }
}

// ------------------------------------------------------------ Bayesian-bootstrap posterior

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`bayesian_bootstrap_incremental_posterior_has_the_exact_dirichlet_mean_moments`)
#[test]
fn bayesian_bootstrap_incremental_posterior_has_the_exact_dirichlet_mean_moments() {
    // 200 rows under a fair coin (even rows treated), a policy that treats every row but the
    // multiples of five against a reference that treats none, zero costs. The incremental
    // inverse-probability score is 2y on a treated row the policy treats, -2y on an untreated
    // row the policy treats, and 0 where policy and reference agree (160 disagreeing rows).
    let n = 200;
    let assignment: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let actions: Vec<bool> = (0..n).map(|i| i % 5 != 0).collect();
    let outcome: Vec<f64> =
        (0..n).map(|i| 1.0 + 0.3 * (i % 7) as f64 + spread(9_000 + i as u64)).collect();
    let scores: Vec<f64> = (0..n)
        .map(|i| match (actions[i], assignment[i]) {
            (false, _) => 0.0,
            (true, true) => 2.0 * outcome[i],
            (true, false) => -2.0 * outcome[i],
        })
        .collect();
    let nf = n as f64;
    let mean = scores.iter().sum::<f64>() / nf;
    // The Dirichlet(1, ..., 1)-weighted mean has mean s-bar and variance
    // sum (s_i - s-bar)^2 / (n (n + 1)).
    let variance = scores.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (nf * (nf + 1.0));

    let draws = 100_000;
    let data = TabularData::from_f64_columns([("outcome", outcome.as_slice())]).unwrap();
    let ctx = ExecutionContext::for_tests(801);
    let result = Study::tabular(data.clone())
        .query(CausalQuery::PolicyValue(binary_query(&assignment, &actions, &vec![false; n])))
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(draws)))
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap();
    antecedent::evidence_unit!("graphless", BINARY_IPW_POSTERIOR);
    let posterior = result.posterior.as_ref().expect("a posterior");
    let column = posterior.effect_column().expect("the incremental value is the effect column");
    assert_eq!(posterior.draws.n_draws, draws);
    let incremental = &posterior.draws.values[column * draws..(column + 1) * draws];
    let d = draws as f64;
    let draw_mean = incremental.iter().sum::<f64>() / d;
    let draw_variance =
        incremental.iter().map(|x| (x - draw_mean).powi(2)).sum::<f64>() / (d - 1.0);
    // Monte Carlo error: five standard errors of the mean, and a relative error of the
    // variance well above 5 sqrt(2 / draws) = 0.022.
    assert!(
        (draw_mean - mean).abs() < 5.0 * (variance / d).sqrt(),
        "draw mean {draw_mean} vs exact {mean}"
    );
    assert!(
        (draw_variance / variance - 1.0).abs() < 0.03,
        "draw variance {draw_variance} vs exact {variance}"
    );
    // The published equal-tailed interval sits at the 2.5% and 97.5% points of those draws.
    let (lower, upper) = (posterior.summaries.q025[column], posterior.summaries.q975[column]);
    let below = |x: f64| incremental.iter().filter(|v| **v <= x).count() as f64 / d;
    assert!((below(lower) - 0.025).abs() < 0.002, "lower {lower}");
    assert!((below(upper) - 0.975).abs() < 0.002, "upper {upper}");
    // At 200 rows the law is near normal: each endpoint is within a tenth of a posterior
    // standard deviation of the normal endpoint.
    let sd = variance.sqrt();
    assert!((lower - (mean - Z975 * sd)).abs() < 0.1 * sd, "lower {lower}");
    assert!((upper - (mean + Z975 * sd)).abs() < 0.1 * sd, "upper {upper}");
}
