//! Fixed observational policy checks.
//!
//! The two-thousand-row study is the seeded score replay: the published
//! standard error is the standard deviation of its retained scores. The
//! six-thousand-row study is the closed-form point: the threshold policy and
//! both constant actions sit within four of their reported standard errors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

#[path = "../../antecedent-estimate/tests/common/observational_effects.rs"]
mod observational_effects;

use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observational_policy::{
    ObservationalPolicyReportWire, ObservationalPolicyRequest, ObservationalPolicySpecWire,
    compile_observational_policy,
};
use antecedent_core::ExecutionContext;

use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};
use observational_effects::{PHI_0, binary_study, offset_binary_study};

const LEVEL: f64 = 0.95;
const UNIT: &str = "estimate.observational_policy_value";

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

#[doc = "antecedent-calibration-group 2036 once"]
#[doc = "antecedent-calibration-assay capability:estimate.observational_policy_value estimate.observational_policy_value.se.2 cov.observational_policy.not_applicable.frequentist.none.l95.policy_se_matches_the_scores.v2_validation_not_applicable.score_replay"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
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
    for returned in map_replicates(n_sim(), |_| {
        let data = binary_study(2000, 33, 1.5, 0, 1.0);
        let report = evaluate(&data, 11);
        let matched = report.evaluation_rows == 2000
            && report.scores.len() == 2000
            && replayed(&report.scores, report.value, report.se);
        vec![f64::from(matched)]
    }) {
        let matched = returned == [1.0];
        assert!(matched, "score replay: {returned:?}");
        tally.bind_validation(&construction, rows, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_1e-12_of_the_retained_scores");
}

#[doc = "antecedent-calibration-group 2037 once"]
#[doc = "antecedent-calibration-assay capability:estimate.observational_policy_value estimate.observational_policy_value.point.1 cov.observational_policy.not_applicable.frequentist.none.l95.threshold_sits_within_four_errors.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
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
    for returned in map_replicates(n_sim(), |_| {
        let data = offset_binary_study(6000, 21, 1.5, 0, 0.6, 1.0);
        let report = evaluate(&data, 3);
        let (never, always) = (&report.action_values[0], &report.action_values[1]);
        let flags = [
            report.evaluation_rows == 6000 && never.level == 0.0 && always.level == 1.0,
            within(report.value, report.se, optimum),
            within(never.value, never.se, 1.0),
            within(always.value, always.se, 1.0),
        ];
        flags.map(|flag| f64::from(flag)).to_vec()
    }) {
        let matched = returned.len() == 4 && returned.iter().all(|flag| *flag == 1.0);
        assert!(matched, "closed form: {returned:?}");
        tally.bind_validation(&construction, rows, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_four_reported_standard_errors");
}
