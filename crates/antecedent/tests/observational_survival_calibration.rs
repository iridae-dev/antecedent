//! Fixed observational survival checks.
//!
//! The fifteen-hundred-row study is the seeded score replay: the published
//! survival-difference standard error is the standard deviation of its retained
//! scores. The four-thousand-row study is the closed-form point: each arm
//! summary and both contrasts sit within four of their reported standard errors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

#[path = "../../antecedent-estimate/tests/common/observational_effects.rs"]
mod observational_effects;

use antecedent::analysis::multi_level_treatment::AdjustmentColumn;
use antecedent::analysis::observational_survival::{
    ObservationalSurvivalEffect, ObservationalSurvivalReportWire, ObservationalSurvivalRequest,
    ObservationalSurvivalSpecWire,
};
use antecedent_core::ExecutionContext;

use common::calibration::{
    Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates, n_sim,
};
use observational_effects::{Censoring, HORIZON, survival_study, survival_truth};

const LEVEL: f64 = 0.95;
const UNIT: &str = "estimate.observational_survival_effect";

fn request(data: &observational_effects::SurvivalStudy, seed: u64) -> ObservationalSurvivalRequest {
    ObservationalSurvivalRequest {
        duration: data.duration.clone(),
        event: data.event.clone(),
        treatment: data.treatment.clone(),
        adjustment: vec![
            AdjustmentColumn { name: "z1".into(), values: data.z1.clone() },
            AdjustmentColumn { name: "z2".into(), values: data.z2.clone() },
        ],
        spec: ObservationalSurvivalSpecWire {
            active: 1.0,
            control: 0.0,
            horizon: Some(HORIZON),
            censoring: Some("independent_within_arm".into()),
            folds: None,
            min_propensity: None,
            min_censoring_survival: None,
            seed,
        },
    }
}

fn evaluate(
    data: &observational_effects::SurvivalStudy,
    seed: u64,
) -> ObservationalSurvivalReportWire {
    ObservationalSurvivalEffect::evaluate(&request(data, seed), &ExecutionContext::for_tests(seed))
        .unwrap()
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

#[doc = "antecedent-calibration-group 2030 once"]
#[doc = "antecedent-calibration-assay capability:estimate.observational_survival_effect estimate.observational_survival_effect.se.2 cov.observational_survival.not_applicable.frequentist.none.l95.survival_se_matches_the_scores.v2_validation_not_applicable.score_replay"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn survival_se_matches_the_scores() {
    let test = "survival_se_matches_the_scores";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "seeded_independent_censoring", interval: "none" },
        LEVEL,
    )
    .labelled("score_replay")
    .measures("capability", UNIT)
    .for_product("estimate.observational_survival_effect.se.2");
    let construction = construction("ObservationalSurvival");
    let rows = scope(1500);
    for returned in map_replicates(n_sim(), |_| {
        let data = survival_study(1500, 14, Censoring::Independent(0.1), 1.0);
        let report = evaluate(&data, 9);
        let matched = report.n_obs == 1500
            && report.survival_difference_scores.len() == 1500
            && replayed(
                &report.survival_difference_scores,
                report.survival_difference.estimate,
                report.survival_difference.se,
            );
        vec![f64::from(matched)]
    }) {
        let matched = returned == [1.0];
        assert!(matched, "score replay: {returned:?}");
        tally.bind_validation(&construction, rows, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_1e-12_of_the_retained_scores");
}

#[doc = "antecedent-calibration-group 2031 once"]
#[doc = "antecedent-calibration-assay capability:estimate.observational_survival_effect estimate.observational_survival_effect.point.1 cov.observational_survival.not_applicable.frequentist.none.l95.closed_form_sits_within_four_errors.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with scripts/measure_calibration.sh"]
fn closed_form_sits_within_four_errors() {
    let test = "closed_form_sits_within_four_errors";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "independent_censoring_closed_form", interval: "none" },
        LEVEL,
    )
    .labelled("closed_form")
    .measures("capability", UNIT)
    .for_product("estimate.observational_survival_effect.point.1");
    let construction = construction("ObservationalSurvival");
    let rows = scope(4000);
    let (active_survival, active_rmst) = survival_truth(1.0, HORIZON);
    let (control_survival, control_rmst) = survival_truth(0.0, HORIZON);
    for returned in map_replicates(n_sim(), |_| {
        let data = survival_study(4000, 11, Censoring::Independent(0.15), 1.0);
        let report = evaluate(&data, 3);
        let flags = [
            within(report.active.survival, report.active.survival_se, active_survival),
            within(report.control.survival, report.control.survival_se, control_survival),
            within(report.active.rmst, report.active.rmst_se, active_rmst),
            within(report.control.rmst, report.control.rmst_se, control_rmst),
            within(
                report.survival_difference.estimate,
                report.survival_difference.se,
                active_survival - control_survival,
            ),
            within(
                report.rmst_difference.estimate,
                report.rmst_difference.se,
                active_rmst - control_rmst,
            ),
        ];
        flags.map(|flag| f64::from(flag)).to_vec()
    }) {
        let matched = returned.len() == 6 && returned.iter().all(|flag| *flag == 1.0);
        assert!(matched, "closed form: {returned:?}");
        tally.bind_validation(&construction, rows, "not_applicable");
        tally.record_performance(&returned, matched);
    }
    tally.assert_performance("within_four_reported_standard_errors");
}
