//! Fixed observational policy checks.
//!
//! The two-thousand-row study is replicated over independent seeds: in each
//! replicate the published value of the threshold policy must sit within
//! `z_0.975` of its published standard errors of the closed-form policy value
//! `1 + 1.5 phi(0)`, so the success rate measures whether the standard error
//! is as wide as the estimator's sampling error (the score replay is kept as a
//! per-replicate consistency check, not as the scored truth). The
//! six-thousand-row study is the closed-form point: the threshold policy and
//! both constant actions sit within four of their reported standard errors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

#[path = "../../antecedent-estimate/tests/common/observational_effects.rs"]
mod observational_effects;

use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observational_policy::{
    ObservationalPolicyReportWire, ObservationalPolicyRequest, ObservationalPolicySpecWire,
    compile_observational_policy,
};
use antecedent_core::ExecutionContext;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, Z95, grid_seed, map_replicates, n_sim,
    stream_seed,
};
use observational_effects::{PHI_0, binary_study, offset_binary_study};

const LEVEL: f64 = 0.95;
const UNIT: &str = "design_based.observational_policy";

fn request(data: &observational_effects::BinaryStudy, seed: u64) -> ObservationalPolicyRequest {
    let policy: Vec<f64> = data.z.iter().map(|&z| f64::from(u8::from(z > 0.0))).collect();
    ObservationalPolicyRequest {
        outcome: data.outcome.clone(),
        treatment: data.treatment.clone(),
        adjustment: vec![AdjustmentColumn { name: "z".into(), values: data.z.clone() }],
        spec: ObservationalPolicySpecWire {
            support: Some(vec![0.0, 1.0]),
            objective: Some("maximize".into()),
            evaluation: Some("prespecified".into()),
            policy_actions: Some(policy),
            policy_origin: Some("prespecified".into()),
            seed,
            ..ObservationalPolicySpecWire::default()
        },
    }
}

fn evaluate(data: &observational_effects::BinaryStudy, seed: u64) -> ObservationalPolicyReportWire {
    let ctx = ExecutionContext::for_tests(seed);
    compile_observational_policy(request(data, seed), &ctx).unwrap().execute(&ctx).unwrap()
}

fn replayed(scores: &[f64], estimate: f64, se: f64) -> bool {
    let n = scores.len() as f64;
    let mean = scores.iter().sum::<f64>() / n;
    let variance = scores.iter().map(|score| (score - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean - estimate).abs() < 1e-12 && (variance.sqrt() / n.sqrt() - se).abs() < 1e-12
}

fn within(estimate: f64, se: f64, truth: f64) -> bool {
    (estimate - truth).abs() <= 4.0 * se
}

fn construction(query: &str) -> Construction {
    Construction {
        query: query.into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{UNIT}")),
    }
}

fn scope(rows: u64) -> ScopeFacts {
    ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    }
}

#[doc = "antecedent-measurement-group 2036 once"]
#[doc = "antecedent-measurement-assay capability:design_based.observational_policy estimate.observational_policy_value.se.2 cov.observational_policy.not_applicable.frequentist.none.l95.policy_se_matches_the_scores.v2_validation_not_applicable.score_replay"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn policy_se_matches_the_scores() {
    let test = "policy_se_matches_the_scores";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "seeded_threshold_policy", interval: "none" },
        LEVEL,
    )
    .labelled("score_replay")
    .measures("capability", UNIT)
    .for_product("estimate.observational_policy_value.se.2");
    let construction = construction("ObservationalPolicy");
    let rows = scope(2000);
    // `Y = 1 + z + 1.5 z T + e` with `z ~ N(0, 1)`: the policy that treats `z > 0` has value
    // `E[Y(pi)] = 1 + E[z] + 1.5 E[z 1{z > 0}] = 1 + 1.5 phi(0)`, derived from the generating
    // law alone. A standard error that understates the sampling error misses this truth more
    // often than `1 - LEVEL`.
    let truth = 1.0 + 1.5 * PHI_0;
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = grid_seed(stream_seed(0x2036, replicate));
        let data = binary_study(2000, seed, 1.5, 0, 1.0);
        let report = evaluate(&data, seed);
        let consistent = report.evaluation_rows == 2000
            && report.scores.len() == 2000
            && replayed(&report.scores, report.value, report.se);
        (report.value, report.se, consistent)
    });
    for &(value, se, consistent) in &runs {
        assert!(consistent, "the published value and SE are the retained scores' mean and SE");
        tally.bind_validation(&construction, rows, "not_applicable");
        let success = se.is_finite() && se > 0.0 && (value - truth).abs() <= Z95 * se;
        tally.record_performance(&vec![value, se], success);
    }
    tally.assert_performance("closed_form_policy_value_within_z975_published_standard_errors");
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2037 once"]
#[doc = "antecedent-measurement-assay capability:design_based.observational_policy estimate.observational_policy_value.point.1 cov.observational_policy.not_applicable.frequentist.none.l95.threshold_sits_within_four_errors.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn threshold_sits_within_four_errors() {
    let test = "threshold_sits_within_four_errors";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "offset_threshold_policy", interval: "none" },
        LEVEL,
    )
    .labelled("closed_form")
    .measures("capability", UNIT)
    .for_product("estimate.observational_policy_value.point.1");
    let construction = construction("ObservationalPolicy");
    let rows = scope(6000);
    let optimum = 1.0 + 1.5 * PHI_0;
    let data = offset_binary_study(6000, 21, 1.5, 0, 0.6, 1.0);
    let report = evaluate(&data, 3);
    let (never, always) = (&report.action_values[0], &report.action_values[1]);
    let returned = vec![report.value, report.se, never.value, never.se, always.value, always.se];
    let matched = report.evaluation_rows == 6000
        && never.level == 0.0
        && always.level == 1.0
        && within(report.value, report.se, optimum)
        && within(never.value, never.se, 1.0)
        && within(always.value, always.se, 1.0);
    assert!(matched, "closed form: {returned:?}");
    tally.bind_validation(&construction, rows, "not_applicable");
    tally.record_exact_fixture(&returned, matched);
    tally.assert_exact_fixture("within_four_reported_standard_errors");
}
