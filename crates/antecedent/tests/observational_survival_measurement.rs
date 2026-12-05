//! Fixed observational survival checks.
//!
//! The fifteen-hundred-row study scores each published standard error against the
//! sampling standard deviation of its estimate over four hundred independently drawn
//! studies. The four-thousand-row study is the closed-form point: each arm
//! summary and both contrasts sit within four of their reported standard errors.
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
use antecedent::analysis::observational_survival::{
    ObservationalSurvivalEffect, ObservationalSurvivalReportWire, ObservationalSurvivalRequest,
    ObservationalSurvivalSpecWire,
};
use antecedent_core::ExecutionContext;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts, map_replicates};
use observational_effects::{Censoring, HORIZON, survival_study, survival_truth};

const LEVEL: f64 = 0.95;
const UNIT: &str = "design_based.observational_survival_effect";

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

/// Independent datasets in the standard-error study.
///
/// The empirical standard deviation of `R` independent estimates has relative standard error
/// about `1 / sqrt(2 (R - 1))` under near-normal sampling, 0.035 at `R = 400`. The root mean
/// square of the reported standard errors varies far less across datasets than one estimate
/// does, so the ratio's Monte Carlo error is dominated by the empirical SD's.
const SE_STUDY_REPLICATES: u64 = 400;

/// Allowed relative error of the reported standard error against the sampling SD: 0.15 is
/// above four Monte Carlo standard errors (4 x 0.035) of the ratio at `R = 400`.
const SE_RATIO_TOLERANCE: f64 = 0.15;

/// The six published standard errors and their estimates, in record field order.
fn estimates_and_errors(report: &ObservationalSurvivalReportWire) -> [(f64, f64); 6] {
    [
        (report.survival_difference.estimate, report.survival_difference.se),
        (report.rmst_difference.estimate, report.rmst_difference.se),
        (report.active.survival, report.active.survival_se),
        (report.control.survival, report.control.survival_se),
        (report.active.rmst, report.active.rmst_se),
        (report.control.rmst, report.control.rmst_se),
    ]
}

/// Ratio of the root mean square reported standard error to the empirical standard deviation
/// of the estimate, per field, over `SE_STUDY_REPLICATES` independent studies. The truth is
/// the estimator's sampling spread across freshly drawn datasets, which the code under test
/// never sees; a replicate that fails to fit is returned as `None` and fails the study.
fn sampling_ratios() -> Option<[f64; 6]> {
    let seeds: Vec<u64> = (0..SE_STUDY_REPLICATES).collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from).max(1);
    let chunk = seeds.len().div_ceil(threads);
    let runs: Vec<Option<[(f64, f64); 6]>> = std::thread::scope(|scope| {
        let handles: Vec<_> = seeds
            .chunks(chunk)
            .map(|block| {
                scope.spawn(move || {
                    block
                        .iter()
                        .map(|&r| {
                            let data = survival_study(
                                1500,
                                0x5345_0000 + r,
                                Censoring::Independent(0.1),
                                1.0,
                            );
                            let report = ObservationalSurvivalEffect::evaluate(
                                &request(&data, 0x5346_0000 + r),
                                &ExecutionContext::for_tests(r),
                            )
                            .ok()?;
                            (report.n_obs == 1500).then(|| estimates_and_errors(&report))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|handle| handle.join().unwrap()).collect()
    });
    let runs: Vec<[(f64, f64); 6]> = runs.into_iter().collect::<Option<_>>()?;
    let n = runs.len() as f64;
    let mut ratios = [0.0; 6];
    for (field, ratio) in ratios.iter_mut().enumerate() {
        let mean = runs.iter().map(|run| run[field].0).sum::<f64>() / n;
        let empirical =
            (runs.iter().map(|run| (run[field].0 - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let rms_se = (runs.iter().map(|run| run[field].1.powi(2)).sum::<f64>() / n).sqrt();
        *ratio = rms_se / empirical;
    }
    Some(ratios)
}

#[doc = "antecedent-measurement-group 2030 once"]
#[doc = "antecedent-measurement-assay capability:design_based.observational_survival_effect estimate.observational_survival_effect.se.2 cov.observational_survival.not_applicable.frequentist.none.l95.survival_se_matches_the_scores.v2_validation_not_applicable.sampling_sd_ratio"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn survival_se_matches_the_scores() {
    // The reported standard errors are scored against the sampling standard deviation of
    // their estimates over independently drawn studies, not against the retained scores the
    // same call returns: replaying the scores would reproduce the code, not measure it.
    let test = "survival_se_matches_the_scores";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "independent_censoring_sampling_spread", interval: "none" },
        LEVEL,
    )
    .labelled("sampling_sd_ratio")
    .measures("capability", UNIT)
    .for_product("estimate.observational_survival_effect.se.2");
    let construction = construction("ObservationalSurvival");
    let rows = scope(1500);
    for returned in map_replicates(1, |_| sampling_ratios().map_or_else(Vec::new, |r| r.to_vec())) {
        let matched = returned.len() == 6
            && returned.iter().all(|ratio| (ratio - 1.0).abs() <= SE_RATIO_TOLERANCE);
        assert!(matched, "reported SE / sampling SD: {returned:?}");
        tally.bind_validation(&construction, rows, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture(
        "rms_reported_se_within_15_percent_of_the_sampling_sd_over_400_studies",
    );
}

#[allow(
    clippy::float_cmp,
    reason = "This fixture compares exact levels, retained fields, or arithmetic identities."
)]
#[doc = "antecedent-measurement-group 2031 once"]
#[doc = "antecedent-measurement-assay capability:design_based.observational_survival_effect estimate.observational_survival_effect.point.1 cov.observational_survival.not_applicable.frequentist.none.l95.closed_form_sits_within_four_errors.v2_validation_not_applicable.closed_form"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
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
    for returned in map_replicates(1, |_| {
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
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("within_four_reported_standard_errors");
}
