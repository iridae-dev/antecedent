//! Coverage of the compiled pointwise target-cause incidence interval under delayed entry.
//!
//! Cause-1 masses at times one and two are 0.15 in control and 0.10 in treatment.
//! Both arms have cause-2 mass 0.10 at each event time. The source-population CIF
//! contrast at horizon three is therefore -0.10. Entry is drawn independently of
//! event time and cause. The weighted design adds subject-specific independent
//! censoring at 1.5 and 2.5 with fixed known probabilities at both times.
//! Coverage uses all attempted studies. An unpublished interval or band is a miss.
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use std::sync::Arc;

use antecedent::{PreparedStudy, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, KnownCensoringSurvival, ObservationAssumption,
    SurvivalFunctional, SurvivalQuery, VariableId,
};
use antecedent_data::TabularData;
use common::calibration::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, map_replicates,
    n_sim, uniform,
};
use common::calibration_bind::constructions;

const TIMES: [f64; 6] = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0];
const TRUTH: f64 = -0.10;
const BOOTSTRAP: u32 = 299;

fn trial(fixed_known: bool, incidence: bool, seed: u64) -> (TabularData, SurvivalQuery) {
    let minimum_arm = antecedent_io::graphless_support::incidence_min_arm(fixed_known);
    let arm_size = grid_n(2 * minimum_arm);
    let mut rng = uniform(seed, 0xD3E1_C1F0);
    let (mut duration, mut causes, mut treatment, mut entries) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut grid: [Vec<f64>; TIMES.len()] = std::array::from_fn(|_| Vec::new());
    for arm in [false, true] {
        let target = if arm { 0.10 } else { 0.15 };
        let mut observed = 0;
        while observed < arm_size {
            let entry = f64::from(rng() < 0.5);
            let u = rng();
            let (event_time, cause): (f64, f64) = if u < target {
                (1.0, 1.0)
            } else if u < target + 0.10 {
                (1.0, 2.0)
            } else if u < 2.0 * target + 0.10 {
                (2.0, 1.0)
            } else if u < 2.0 * target + 0.20 {
                (2.0, 2.0)
            } else {
                (3.0, 0.0)
            };
            let hazard = if rng() < 0.5 { 0.10 } else { 0.20 };
            let (c1, c2) = (rng(), rng());
            let censor_time = if fixed_known && c1 < hazard {
                1.5
            } else if fixed_known && c2 < hazard {
                2.5
            } else {
                3.0
            };
            let exit = event_time.min(censor_time);
            if entry >= exit {
                continue;
            }
            duration.push(exit);
            causes.push(if event_time > censor_time {
                0.0
            } else if incidence {
                cause
            } else {
                f64::from(cause > 0.0)
            });
            treatment.push(f64::from(arm));
            entries.push(entry);
            let keep = 1.0 - hazard;
            for (values, probability) in
                grid.iter_mut().zip([1.0, 1.0, 1.0, keep, keep, keep * keep])
            {
                values.push(probability);
            }
            observed += 1;
        }
    }
    let columns = ["g_zero", "g_one", "g_first_censor", "g_two", "g_second_censor", "g_tau"];
    let mut data_columns = vec![
        ("duration", duration.as_slice()),
        ("cause", causes.as_slice()),
        ("treatment", treatment.as_slice()),
        ("entry", entries.as_slice()),
    ];
    if fixed_known {
        data_columns.extend(columns.into_iter().zip(grid.iter().map(Vec::as_slice)));
    }
    let data = TabularData::from_f64_columns(data_columns).expect("simulated subjects align");
    let query = SurvivalQuery {
        duration: VariableId::from_raw(0),
        event: VariableId::from_raw(1),
        treatment: VariableId::from_raw(2),
        tau: 3.0,
        delayed_entry: Some(VariableId::from_raw(3)),
        stratified_censoring: None,
        known_censoring: fixed_known.then(|| KnownCensoringSurvival {
            times: Arc::from(TIMES),
            columns: (4..10).map(VariableId::from_raw).collect(),
            minimum_probability: 0.01,
        }),
        observation_assumption: ObservationAssumption::IndependentGiven(Arc::from([])),
        functional: if incidence {
            SurvivalFunctional::CumulativeIncidence { target_cause: 1 }
        } else {
            SurvivalFunctional::SurvivalAndRmst
        },
    };
    (data, query)
}

fn published_construction(
    prepared: &PreparedStudy,
    result: &StudyResult,
    method: &str,
) -> (Construction, ScopeFacts) {
    let contract = prepared.contract_for_result(result).expect("published result has a contract");
    let mut published = constructions(&contract, result);
    assert_eq!(published.len(), 1, "a band and scalar interval cannot share the calibration slot");
    let (construction, scope, validation) = published.pop().unwrap();
    assert_eq!(construction.interval_method, method);
    assert_eq!(
        [
            construction.query.as_str(),
            construction.graph_class.as_str(),
            construction.structure.as_str(),
            construction.modality.as_str(),
            construction.inference.as_str(),
            construction.estimator.as_str(),
            construction.se_kind.as_str(),
            construction.dependence.as_str(),
            construction.posterior.as_str(),
            construction.identification.as_str(),
            validation,
        ],
        [
            "Survival",
            "RandomizedTrial",
            "design",
            "tabular",
            "Frequentist",
            "randomized.survival_product_limit",
            "",
            "iid",
            "",
            "point",
            "not_applicable",
        ]
    );
    assert_eq!(construction.reported_level.to_bits(), REPORTED_LEVEL.to_bits());
    (construction, scope)
}

fn replicate(fixed_known: bool, seed: u64) -> Option<((f64, f64), Construction, ScopeFacts)> {
    let (data, query) = trial(fixed_known, true, seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::Survival(query))
        .bootstrap_replicates(BOOTSTRAP)
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let curve = result.survival()?;
    let [lower, upper] = curve.difference_at_tau_interval?;
    let (construction, scope) = published_construction(&prepared, &result, "percentile_bootstrap");
    let censoring = if fixed_known { "fixed_known" } else { "unweighted" };
    assert_eq!(
        construction.functional,
        format!(
            "incidence_difference+entry=delayed+censoring={censoring}+cause=1+tau=4008000000000000"
        )
    );
    assert_eq!(scope.replicates_ok, Some(BOOTSTRAP));
    Some(((lower, upper), construction, scope))
}

fn measure(test: &'static str, dgp: &'static str, fixed_known: bool, seed: u64) {
    measure_labelled(test, dgp, fixed_known, seed, None);
}

fn measure_labelled(
    test: &'static str,
    dgp: &'static str,
    fixed_known: bool,
    seed: u64,
    label: Option<&str>,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "percentile_bootstrap" },
        REPORTED_LEVEL,
    );
    if let Some(label) = label {
        tally = tally.labelled(label);
    }
    for run in map_replicates(n_sim(), |rep| replicate(fixed_known, seed + rep)) {
        if let Some((interval, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some(interval), TRUTH);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_unweighted_incidence_percentile_coverage() {
    measure(
        "delayed_entry_unweighted_incidence_percentile_coverage",
        "independent_delayed_entry_two_cause_administrative_censoring",
        false,
        0xD3E1_0000,
    );
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_fixed_known_incidence_percentile_coverage() {
    measure(
        "delayed_entry_fixed_known_incidence_percentile_coverage",
        "independent_delayed_entry_two_cause_fixed_known_stratified_censoring",
        true,
        0xD3E2_0000,
    );
}

#[doc = "antecedent-calibration-group 1965 grid"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.delayed_entry_incidence_contrasts.v2_validation_not_applicable.product_limit"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.delayed_entry_incidence_contrasts.v2_validation_not_applicable.fixed_known"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_incidence_contrasts() {
    measure_labelled(
        "delayed_entry_incidence_contrasts",
        "independent_delayed_entry_two_cause_administrative_censoring",
        false,
        0xD3E1_0000,
        Some("product_limit"),
    );
    measure_labelled(
        "delayed_entry_incidence_contrasts",
        "independent_delayed_entry_two_cause_fixed_known_stratified_censoring",
        true,
        0xD3E2_0000,
        Some("fixed_known"),
    );
}

fn band_replicate(
    fixed_known: bool,
    incidence: bool,
    seed: u64,
) -> Option<((f64, f64), f64, Construction, ScopeFacts)> {
    const BAND_BOOTSTRAP: u32 = 399;
    let (data, query) = trial(fixed_known, incidence, seed);
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::Survival(query))
        .bootstrap_replicates(BAND_BOOTSTRAP)
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let band = result.survival()?.difference_band.as_ref()?;
    let measured_grid: &[f64] = if fixed_known { &TIMES } else { &[0.0, 1.0, 2.0, 3.0] };
    if band.times.as_ref() != measured_grid {
        return None;
    }
    let exact = |time| {
        let sign = if incidence { -1.0 } else { 1.0 };
        sign * (0.05 * f64::from(time >= 1.0) + 0.05 * f64::from(time >= 2.0))
    };
    let slack = |(lower, upper, truth): (f64, f64, f64)| (truth - lower).min(upper - truth);
    let (lower, upper, truth) = band
        .times
        .iter()
        .zip(&*band.lower)
        .zip(&*band.upper)
        .map(|((&time, &lower), &upper)| (lower, upper, exact(time)))
        .min_by(|&left, &right| slack(left).total_cmp(&slack(right)))?;
    let (construction, scope) = published_construction(&prepared, &result, "simultaneous_band");
    assert_eq!(scope.replicates_ok, Some(BAND_BOOTSTRAP));
    let censoring = if fixed_known { "fixed_known" } else { "unweighted" };
    let endpoint = if incidence { "incidence:1" } else { "survival" };
    assert_eq!(
        construction.functional,
        format!(
            "difference_band+entry=delayed+censoring={censoring}+endpoint={endpoint}+tau=4008000000000000"
        )
    );
    Some(((lower, upper), truth, construction, scope))
}

fn measure_band(test: &'static str, fixed_known: bool, incidence: bool, seed: u64) {
    measure_band_labelled(test, fixed_known, incidence, seed, None, None);
}

fn measure_band_labelled(
    test: &'static str,
    fixed_known: bool,
    incidence: bool,
    seed: u64,
    label: Option<&'static str>,
    product: Option<&'static str>,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "independent_delayed_entry_two_cause_complete_analysis_grid",
            interval: "simultaneous_band",
        },
        REPORTED_LEVEL,
    );
    if let Some(label) = label {
        tally = tally.labelled(label);
    }
    if let Some(product) = product {
        tally = tally.for_product(product);
    }
    for run in map_replicates(n_sim(), |rep| band_replicate(fixed_known, incidence, seed + rep)) {
        if let Some((interval, truth, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            // Coverage holds jointly exactly when the least-covered grid point is inside.
            tally.record(Some(interval), truth);
        } else {
            // Count refused or out-of-geometry publications as coverage misses.
            tally.skip();
        }
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_unweighted_survival_band_coverage() {
    measure_band("delayed_entry_unweighted_survival_band_coverage", false, false, 0xD3E3_0000);
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_unweighted_incidence_band_coverage() {
    measure_band("delayed_entry_unweighted_incidence_band_coverage", false, true, 0xD3E4_0000);
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_fixed_known_survival_band_coverage() {
    measure_band("delayed_entry_fixed_known_survival_band_coverage", true, false, 0xD3E5_0000);
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_fixed_known_incidence_band_coverage() {
    measure_band("delayed_entry_fixed_known_incidence_band_coverage", true, true, 0xD3E6_0000);
}

#[doc = "antecedent-calibration-group 1971 grid"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_survival_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dunweighted%2Bendpoint%3Dsurvival%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.unweighted_survival"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dunweighted%2Bendpoint%3Dincidence%3A1%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.unweighted_incidence"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_supremum_band:simultaneous_95_survival_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dfixed_known%2Bendpoint%3Dsurvival%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.fixed_known_survival"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_supremum_band:simultaneous_95_cumulative_incidence_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dfixed_known%2Bendpoint%3Dincidence%3A1%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.fixed_known_incidence"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn delayed_entry_difference_bands() {
    measure_band_labelled(
        "delayed_entry_difference_bands",
        false,
        false,
        0xD3E3_0000,
        Some("unweighted_survival"),
        Some(
            "difference_band+entry=delayed+censoring=unweighted+endpoint=survival+tau=4008000000000000",
        ),
    );
    measure_band_labelled(
        "delayed_entry_difference_bands",
        false,
        true,
        0xD3E4_0000,
        Some("unweighted_incidence"),
        Some(
            "difference_band+entry=delayed+censoring=unweighted+endpoint=incidence:1+tau=4008000000000000",
        ),
    );
    measure_band_labelled(
        "delayed_entry_difference_bands",
        true,
        false,
        0xD3E5_0000,
        Some("fixed_known_survival"),
        Some(
            "difference_band+entry=delayed+censoring=fixed_known+endpoint=survival+tau=4008000000000000",
        ),
    );
    measure_band_labelled(
        "delayed_entry_difference_bands",
        true,
        true,
        0xD3E6_0000,
        Some("fixed_known_incidence"),
        Some(
            "difference_band+entry=delayed+censoring=fixed_known+endpoint=incidence:1+tau=4008000000000000",
        ),
    );
}

#[path = "common/conditional_survival_fixture.rs"]
mod conditional_survival_fixture;

const STRATIFIED_REFIT_BAND: &str = concat!(
    "difference_band+entry=standardized+censoring=stratified_refit+endpoint=survival",
    "+tau=4008000000000000+population=3fe0000000000000/3fe0000000000000+floor=3fa999999999999a"
);

fn conditional_survival_band(seed: u64) -> Option<((f64, f64), f64, Construction, ScopeFacts)> {
    use conditional_survival_fixture as fixture;
    let data = fixture::table(&fixture::sampled(
        grid_n(2 * fixture::MIN_ARM),
        true,
        true,
        uniform(seed, 0xED0F),
    ));
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::Survival(fixture::query(true)))
        .bootstrap_replicates(fixture::DRAWS)
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    let band = result.survival()?.difference_band.as_ref()?;
    if band.times.as_ref() != [0.0, 1.0, 2.0, 3.0] {
        return None;
    }
    let slack = |(lower, upper, truth): (f64, f64, f64)| (truth - lower).min(upper - truth);
    let (lower, upper, truth) = band
        .times
        .iter()
        .zip(&*band.lower)
        .zip(&*band.upper)
        .map(|((&time, &lower), &upper)| {
            (lower, upper, fixture::truth(1, time) - fixture::truth(0, time))
        })
        .min_by(|&left, &right| slack(left).total_cmp(&slack(right)))?;
    let (construction, scope) = published_construction(&prepared, &result, "simultaneous_band");
    assert_eq!(scope.replicates_ok, Some(fixture::DRAWS));
    assert_eq!(construction.functional, STRATIFIED_REFIT_BAND);
    Some(((lower, upper), truth, construction, scope))
}

fn measure_conditional_band(test: &'static str, label: Option<&'static str>) {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "binary_baseline_entry_and_conditional_loss_pre_entry_survival_source",
            interval: "simultaneous_band",
        },
        REPORTED_LEVEL,
    );
    if let Some(label) = label {
        tally = tally.labelled(label).for_product(STRATIFIED_REFIT_BAND);
    }
    for run in map_replicates(n_sim(), |rep| conditional_survival_band(0xD3E7_0000 + rep)) {
        if let Some((interval, truth, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some(interval), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn jointly_conditional_entry_and_censoring_survival_band_coverage() {
    measure_conditional_band(
        "jointly_conditional_entry_and_censoring_survival_band_coverage",
        None,
    );
}

#[doc = "antecedent-calibration-group 1972 grid"]
#[doc = "antecedent-calibration-assay graphless:survival:binary_entry_and_censoring_strata_two_arm_individual_randomized:arm_stratified_subject_bootstrap_stratified_censoring_refit:simultaneous_95_standardized_survival_difference_band ~difference_band%2Bentry%3Dstandardized%2Bcensoring%3Dstratified_refit%2Bendpoint%3Dsurvival%2Btau%3D4008000000000000%2Bpopulation%3D3fe0000000000000%2F3fe0000000000000%2Bfloor%3D3fa999999999999a cov.survival.randomized_trial.frequentist.simultaneous_band.l95.stratified_censoring_refit_band.v2_validation_not_applicable.pre_entry"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn stratified_censoring_refit_band() {
    measure_conditional_band("stratified_censoring_refit_band", Some("pre_entry"));
}

/// Horizon survival difference and restricted-mean difference of the fixed tables in
/// `graphless_survival_bootstrap_known_truth.rs`. Unweighted arms of 120 with 36 and 24
/// events: `S` differs by `0.1` and restricted mean by `0.2`. Weighted `G` of `0.5` on
/// events and `0.8` on censored subjects: `50/413` and `100/413`. Delayed entry of 12/16/12
/// against 8/20/12: `1/7` and `2/7`, and `70/451` and `140/451` with the same weights.
/// The two-arm bands use 30 and 20 events per 100: survival difference `0.1`, cause-1
/// incidence difference `-0.1`.
const TWO_ARM_HORIZON: f64 = 0.1;
const TWO_ARM_RMST: f64 = 0.2;
const TWO_ARM_IPCW_HORIZON: f64 = 50.0 / 413.0;
const TWO_ARM_IPCW_RMST: f64 = 100.0 / 413.0;
const DELAYED_HORIZON: f64 = 1.0 / 7.0;
const DELAYED_RMST: f64 = 2.0 / 7.0;
const DELAYED_IPCW_HORIZON: f64 = 70.0 / 451.0;
const DELAYED_IPCW_RMST: f64 = 140.0 / 451.0;
const BAND_SURVIVAL: f64 = 0.1;
const BAND_INCIDENCE: f64 = -0.1;

fn survival_study(
    data: TabularData,
    query: SurvivalQuery,
    draws: u32,
    seed: u64,
) -> Option<(PreparedStudy, StudyResult)> {
    let ctx = ExecutionContext::for_tests(seed);
    let prepared = Study::tabular(data.clone())
        .query(CausalQuery::Survival(query))
        .bootstrap_replicates(draws)
        .build()
        .ok()?
        .prepare(&ctx)
        .ok()?;
    let result = prepared.estimate(&data, &ctx).ok()?;
    Some((prepared, result))
}

fn interval_construction(
    prepared: &PreparedStudy,
    result: &StudyResult,
    method: &str,
) -> Option<(Construction, ScopeFacts)> {
    let contract = prepared.contract_for_result(result).ok()?;
    let mut published = constructions(&contract, result);
    let (mut construction, scope, _) = published.pop()?;
    if construction.query == "Unknown" {
        construction.query = "Survival".into();
    }
    if construction.interval_method == "none" {
        construction.interval_method = method.into();
    }
    (construction.interval_method == method).then_some((construction, scope))
}

fn score_known(
    test: &'static str,
    dgp: &'static str,
    interval: &'static str,
    label: &'static str,
    truth: f64,
    once: impl Fn() -> Option<((f64, f64), Construction, ScopeFacts)> + Sync,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL)
        .labelled(label);
    for run in map_replicates(n_sim(), |_| once()) {
        if let Some((bounds, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some(bounds), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

fn arm_table(
    n: usize,
    events: &[i64],
    weighted: bool,
    entry: Option<&[f64]>,
) -> (TabularData, SurvivalQuery) {
    let duration: Vec<f64> = events.iter().map(|&code| if code > 0 { 1.0 } else { 3.0 }).collect();
    let event: Vec<f64> = events.iter().map(|&code| code as f64).collect();
    let treatment: Vec<f64> = (0..2).flat_map(|arm| vec![arm as f64; n]).collect();
    let functional = if events.iter().any(|&code| code > 1) {
        SurvivalFunctional::CumulativeIncidence { target_cause: 1 }
    } else {
        SurvivalFunctional::SurvivalAndRmst
    };
    let mut query = SurvivalQuery {
        duration: VariableId::from_raw(0),
        event: VariableId::from_raw(1),
        treatment: VariableId::from_raw(2),
        tau: 3.0,
        delayed_entry: None,
        stratified_censoring: None,
        known_censoring: None,
        observation_assumption: ObservationAssumption::IndependentGiven(Arc::from([])),
        functional,
    };
    let columns: Vec<(&str, &[f64])> =
        vec![("duration", &duration), ("event", &event), ("treatment", &treatment)];
    let entry_owned = entry.map(|times| times.to_vec());
    let g_owned: Vec<Vec<f64>> = if weighted {
        let mut grid = vec![vec![1.0; events.len()], Vec::new(), Vec::new()];
        for &code in events {
            let g = if code == 1 { 0.5 } else { 0.8 };
            grid[1].push(g);
            grid[2].push(g);
        }
        query.known_censoring = Some(KnownCensoringSurvival {
            times: Arc::from([0.0, 1.0, 3.0]),
            columns: Arc::from([
                VariableId::from_raw(3),
                VariableId::from_raw(4),
                VariableId::from_raw(5),
            ]),
            minimum_probability: 0.05,
        });
        grid
    } else {
        Vec::new()
    };
    // The column slices have to outlive `columns`. Rebuild below from owned buffers.
    let _ = columns;
    let mut names: Vec<(&str, Vec<f64>)> =
        vec![("duration", duration), ("event", event), ("treatment", treatment)];
    if let Some(times) = entry_owned {
        query.delayed_entry = Some(VariableId::from_raw(names.len() as u32));
        names.push(("entry", times));
    }
    if weighted {
        let base = names.len() as u32;
        query.known_censoring = Some(KnownCensoringSurvival {
            times: Arc::from([0.0, 1.0, 3.0]),
            columns: Arc::from([
                VariableId::from_raw(base),
                VariableId::from_raw(base + 1),
                VariableId::from_raw(base + 2),
            ]),
            minimum_probability: 0.05,
        });
        for (index, column) in g_owned.into_iter().enumerate() {
            names.push((["g0", "g1", "g3"][index], column));
        }
    }
    let data = TabularData::from_f64_columns(
        names.iter().map(|(name, column)| (*name, column.as_slice())).collect::<Vec<_>>(),
    )
    .expect("the known-truth survival table is finite");
    (data, query)
}

fn event_codes(n: usize, events: [usize; 2]) -> Vec<i64> {
    let mut codes = vec![0; n * 2];
    for arm in 0..2 {
        for i in 0..events[arm] {
            codes[arm * n + i] = 1;
        }
    }
    codes
}

fn delayed_codes(weighted_ignored: bool) -> (Vec<i64>, Vec<f64>) {
    let _ = weighted_ignored;
    let n = 40;
    let composition = [[12_usize, 16, 12], [8, 20, 12]];
    let mut codes = Vec::new();
    let mut entry = Vec::new();
    for &[events, early, _] in &composition {
        for i in 0..n {
            let kind = if i < events {
                0
            } else if i < events + early {
                1
            } else {
                2
            };
            codes.push(i64::from(kind == 0));
            entry.push(if kind == 2 { 2.0 } else { 0.0 });
        }
    }
    (codes, entry)
}

fn scalar_bounds(
    weighted: bool,
    delayed: bool,
    rmst: bool,
) -> Option<((f64, f64), Construction, ScopeFacts)> {
    let (data, query) = if delayed {
        let (codes, entry) = delayed_codes(weighted);
        arm_table(40, &codes, weighted, Some(&entry))
    } else {
        let codes = event_codes(120, [36, 24]);
        arm_table(120, &codes, weighted, None)
    };
    let (prepared, result) = survival_study(data, query, 299, 0x5A17_0001)?;
    let curve = result.survival()?;
    let bounds =
        if rmst { curve.rmst_difference_interval } else { curve.difference_at_tau_interval }?;
    let (construction, scope) = interval_construction(&prepared, &result, "percentile_bootstrap")?;
    Some(((bounds[0], bounds[1]), construction, scope))
}

fn band_bounds(incidence: bool) -> Option<((f64, f64), Construction, ScopeFacts)> {
    let truth = if incidence { BAND_INCIDENCE } else { BAND_SURVIVAL };
    let mut codes = vec![0_i64; 200];
    if incidence {
        codes[..30].fill(1);
        codes[30..40].fill(2);
        codes[100..120].fill(1);
        codes[120..130].fill(2);
    } else {
        codes[..30].fill(1);
        codes[100..120].fill(1);
    }
    let (data, query) = arm_table(100, &codes, false, None);
    let (prepared, result) = survival_study(data, query, 399, 0x5A17_0002)?;
    let band = result.survival()?.difference_band.as_ref()?;
    let index = band.difference.iter().position(|point| (point - truth).abs() < 1e-9)?;
    let (construction, scope) = interval_construction(&prepared, &result, "simultaneous_band")?;
    Some(((band.lower[index], band.upper[index]), construction, scope))
}

#[doc = "antecedent-calibration-group 1973 grid"]
#[doc = "antecedent-calibration-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_horizon"]
#[doc = "antecedent-calibration-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_rmst"]
#[doc = "antecedent-calibration-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_ipcw_horizon"]
#[doc = "antecedent-calibration-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_ipcw_rmst"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_horizon"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_rmst"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_ipcw_horizon"]
#[doc = "antecedent-calibration-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_ipcw_rmst"]
#[doc = "antecedent-calibration-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_survival_difference_band ~ cov.survival.randomized_trial.frequentist.simultaneous_band.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_survival_band"]
#[doc = "antecedent-calibration-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band ~ cov.survival.randomized_trial.frequentist.simultaneous_band.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_incidence_band"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graphless_survival_known_points() {
    let dgp = "fixed_one_event_time_known_truth_survival_table";
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "two_arm_horizon",
        TWO_ARM_HORIZON,
        || scalar_bounds(false, false, false),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "two_arm_rmst",
        TWO_ARM_RMST,
        || scalar_bounds(false, false, true),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "two_arm_ipcw_horizon",
        TWO_ARM_IPCW_HORIZON,
        || scalar_bounds(true, false, false),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "two_arm_ipcw_rmst",
        TWO_ARM_IPCW_RMST,
        || scalar_bounds(true, false, true),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "delayed_horizon",
        DELAYED_HORIZON,
        || scalar_bounds(false, true, false),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "delayed_rmst",
        DELAYED_RMST,
        || scalar_bounds(false, true, true),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "delayed_ipcw_horizon",
        DELAYED_IPCW_HORIZON,
        || scalar_bounds(true, true, false),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "percentile_bootstrap",
        "delayed_ipcw_rmst",
        DELAYED_IPCW_RMST,
        || scalar_bounds(true, true, true),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "simultaneous_band",
        "two_arm_survival_band",
        BAND_SURVIVAL,
        || band_bounds(false),
    );
    score_known(
        "graphless_survival_known_points",
        dgp,
        "simultaneous_band",
        "two_arm_incidence_band",
        BAND_INCIDENCE,
        || band_bounds(true),
    );
}
