//! Coverage of the compiled pointwise target-cause incidence interval under delayed entry.
//!
//! Cause-1 masses at times one and two are 0.15 in control and 0.10 in treatment.
//! Both arms have cause-2 mass 0.10 at each event time. The source-population CIF
//! contrast at horizon three is therefore -0.10. Entry is drawn independently of
//! event time and cause. The weighted design adds subject-specific independent
//! censoring at 1.5 and 2.5 with fixed known probabilities at both times.
//! Coverage uses all attempted studies. An unpublished interval or band is a miss.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::{PreparedStudy, Study, StudyResult};
use antecedent_core::{
    CausalQuery, ExecutionContext, KnownCensoringSurvival, ObservationAssumption,
    SurvivalFunctional, SurvivalQuery, VariableId,
};
use antecedent_data::TabularData;
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, map_replicates,
    n_sim, uniform,
};
use common::measurement_bind::constructions;

const TIMES: [f64; 6] = [0.0, 1.0, 1.5, 2.0, 2.5, 3.0];
const TRUTH: f64 = -0.10;
const BOOTSTRAP: u32 = 299;

fn trial(fixed_known: bool, incidence: bool, seed: u64) -> (TabularData, SurvivalQuery) {
    let minimum_arm = antecedent_io::graphless_support::incidence_min_arm(fixed_known);
    trial_with(true, fixed_known, incidence, minimum_arm, seed)
}

/// The two-cause law of [`trial`], with or without delayed entry, at arms of `minimum_arm`,
/// twice and four times it across the grid. Without delayed entry every subject enters at 0.
fn trial_with(
    delayed: bool,
    fixed_known: bool,
    incidence: bool,
    minimum_arm: usize,
    seed: u64,
) -> (TabularData, SurvivalQuery) {
    let arm_size = grid_n(2 * minimum_arm);
    let mut rng = uniform(seed, 0xD3E1_C1F0);
    let (mut duration, mut causes, mut treatment, mut entries) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut grid: [Vec<f64>; TIMES.len()] = std::array::from_fn(|_| Vec::new());
    for arm in [false, true] {
        let target = if arm { 0.10 } else { 0.15 };
        let mut observed = 0;
        while observed < arm_size {
            let entry = if delayed { f64::from(rng() < 0.5) } else { 0.0 };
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
    ];
    if delayed {
        data_columns.push(("entry", entries.as_slice()));
    }
    let first_weight = u32::try_from(data_columns.len()).expect("a handful of columns");
    if fixed_known {
        data_columns.extend(columns.into_iter().zip(grid.iter().map(Vec::as_slice)));
    }
    let data = TabularData::from_f64_columns(data_columns).expect("simulated subjects align");
    let query = SurvivalQuery {
        duration: VariableId::from_raw(0),
        event: VariableId::from_raw(1),
        treatment: VariableId::from_raw(2),
        tau: 3.0,
        delayed_entry: delayed.then(|| VariableId::from_raw(3)),
        stratified_censoring: None,
        known_censoring: fixed_known.then(|| KnownCensoringSurvival {
            times: Arc::from(TIMES),
            columns: (first_weight..first_weight + 6).map(VariableId::from_raw).collect(),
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

#[doc = "antecedent-measurement-group 1965 grid"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval ~incidence_difference%2Bentry%3Ddelayed%2Bcensoring%3Dunweighted%2Bcause%3D1%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.delayed_entry_incidence_contrasts.v2_validation_not_applicable.product_limit"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:cumulative_incidence_difference_at_horizon_pointwise_95_percentile_interval ~incidence_difference%2Bentry%3Ddelayed%2Bcensoring%3Dfixed_known%2Bcause%3D1%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.delayed_entry_incidence_contrasts.v2_validation_not_applicable.fixed_known"]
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
    let (mut construction, scope) = published_construction(&prepared, &result, "simultaneous_band");
    // The primary unit may own the pointwise interval. Read the separate band
    // publisher from the graphless route the executed result recorded.
    let method = if fixed_known {
        "arm_stratified_subject_bootstrap_ipcw_supremum_band"
    } else {
        "arm_stratified_subject_bootstrap_supremum_band"
    };
    let claim = if incidence {
        "simultaneous_95_cumulative_incidence_difference_band"
    } else {
        "simultaneous_95_survival_difference_band"
    };
    let band_route =
        format!("survival:delayed_entry_two_arm_individual_randomized:{method}:{claim}");
    let published = result.diagnostics.iter().any(|diagnostic| {
        diagnostic.code.as_ref() == antecedent_io::graphless_support::GRAPHLESS_ROUTE_CODE
            && diagnostic.fields.iter().any(|(name, value)| {
                name.as_ref() == antecedent_io::graphless_support::ROUTE_FIELD
                    && value.as_ref() == format!("Survival/{band_route}")
            })
    });
    if !published {
        return None;
    }
    construction.unit = Some(format!("graphless\t{band_route}"));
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

#[doc = "antecedent-measurement-group 1971 grid"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_survival_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dunweighted%2Bendpoint%3Dsurvival%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.unweighted_survival"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dunweighted%2Bendpoint%3Dincidence%3A1%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.unweighted_incidence"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_supremum_band:simultaneous_95_survival_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dfixed_known%2Bendpoint%3Dsurvival%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.fixed_known_survival"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_supremum_band:simultaneous_95_cumulative_incidence_difference_band ~difference_band%2Bentry%3Ddelayed%2Bcensoring%3Dfixed_known%2Bendpoint%3Dincidence%3A1%2Btau%3D4008000000000000 cov.survival.randomized_trial.frequentist.simultaneous_band.l95.delayed_entry_difference_bands.v2_validation_not_applicable.fixed_known_incidence"]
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
    let (mut construction, scope) = published_construction(&prepared, &result, "simultaneous_band");
    // The standardized band is the returned graphless unit even when the
    // matrix support status is absent.
    construction.unit = Some(common::measurement_bind::graphless_publisher(&result)?);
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

#[doc = "antecedent-measurement-group 1972 grid"]
#[doc = "antecedent-measurement-assay graphless:survival:binary_entry_and_censoring_strata_two_arm_individual_randomized:arm_stratified_subject_bootstrap_stratified_censoring_refit:simultaneous_95_standardized_survival_difference_band ~difference_band%2Bentry%3Dstandardized%2Bcensoring%3Dstratified_refit%2Bendpoint%3Dsurvival%2Btau%3D4008000000000000%2Bpopulation%3D3fe0000000000000%2F3fe0000000000000%2Bfloor%3D3fa999999999999a cov.survival.randomized_trial.frequentist.simultaneous_band.l95.stratified_censoring_refit_band.v2_validation_not_applicable.pre_entry"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn stratified_censoring_refit_band() {
    measure_conditional_band("stratified_censoring_refit_band", Some("pre_entry"));
}

/// Repeated studies of the two-cause law of [`trial_with`] (failures at 1 and 2, cause-1 mass
/// 0.15 then 0.15 in control and 0.10 then 0.10 in treatment, cause-2 mass 0.10 at each time,
/// administrative censoring at 3). Survival at the horizon is `0.5` in control and `0.6` in
/// treatment, so the survival difference is `0.1`. Restricted means to 3 are `1 + 0.75 + 0.5`
/// and `1 + 0.8 + 0.6`, a difference of `0.15`. Independent entry, and independent censoring
/// with the known survival grid, leave these source-population values unchanged. The bands
/// cover `0.05` after time 1 and `0.1` after time 2 for survival, and the negatives for cause-1
/// incidence. Each design draws its smallest arm at the floor of the row it measures.
const KNOWN_HORIZON: f64 = 0.1;
const KNOWN_RMST: f64 = 0.15;

/// Treatment-minus-control survival or cause-1 incidence difference at `time`.
fn known_band_truth(incidence: bool, time: f64) -> f64 {
    let sign = if incidence { -1.0 } else { 1.0 };
    sign * (0.05 * f64::from(time >= 1.0) + 0.05 * f64::from(time >= 2.0))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "The fixture owns its inputs and forwards their values to the checked entry point."
)]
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
    replicate: impl Fn(u64) -> Option<((f64, f64), Construction, ScopeFacts)> + Sync,
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval }, REPORTED_LEVEL)
        .labelled(label);
    for run in map_replicates(n_sim(), replicate) {
        if let Some((bounds, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some(bounds), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

fn scalar_bounds(
    delayed: bool,
    weighted: bool,
    rmst: bool,
    minimum_arm: usize,
    seed: u64,
) -> Option<((f64, f64), Construction, ScopeFacts)> {
    let (data, query) = trial_with(delayed, weighted, false, minimum_arm, seed);
    let (prepared, result) = survival_study(data, query, 299, seed)?;
    let curve = result.survival()?;
    let bounds =
        if rmst { curve.rmst_difference_interval } else { curve.difference_at_tau_interval }?;
    let (mut construction, mut scope) =
        interval_construction(&prepared, &result, "percentile_bootstrap")?;
    let design = if delayed {
        "delayed_entry_two_arm_individual_randomized"
    } else {
        "two_arm_individual_randomized"
    };
    let method = if weighted {
        "arm_stratified_subject_bootstrap_ipcw_product_limit"
    } else {
        "arm_stratified_subject_bootstrap_product_limit"
    };
    let route = format!(
        "survival:{design}:{method}:rmst_and_horizon_survival_pointwise_95_percentile_intervals"
    );
    let publisher = common::measurement_bind::graphless_publisher(&result)?;
    if publisher != format!("graphless\t{route}")
        || curve.uncertainty.as_ref() != "subject_stratified_percentile_bootstrap_pointwise_95"
    {
        return None;
    }
    construction.structure = "design".into();
    construction.reported_level = REPORTED_LEVEL;
    construction.unit = Some(publisher);
    scope.replicates_ok = curve.bootstrap_replicates_ok;
    Some(((bounds[0], bounds[1]), construction, scope))
}

/// The whole-grid band of an unweighted two-arm study without delayed entry, scored at its
/// least-covered grid point: joint coverage holds exactly when that point is inside.
fn band_bounds(incidence: bool, seed: u64) -> Option<((f64, f64), f64, Construction, ScopeFacts)> {
    let (data, query) = trial_with(false, false, incidence, 80, seed);
    let (prepared, result) = survival_study(data, query, 399, seed)?;
    let band = result.survival()?.difference_band.as_ref()?;
    let slack = |(lower, upper, truth): (f64, f64, f64)| (truth - lower).min(upper - truth);
    let (lower, upper, truth) = band
        .times
        .iter()
        .zip(&*band.lower)
        .zip(&*band.upper)
        .map(|((&time, &lower), &upper)| (lower, upper, known_band_truth(incidence, time)))
        .min_by(|&left, &right| slack(left).total_cmp(&slack(right)))?;
    let (mut construction, mut scope) =
        interval_construction(&prepared, &result, "simultaneous_band")?;
    let claim = if incidence {
        "simultaneous_95_cumulative_incidence_difference_band"
    } else {
        "simultaneous_95_survival_difference_band"
    };
    let route = format!(
        "survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:{claim}"
    );
    let published = result.diagnostics.iter().any(|diagnostic| {
        diagnostic.code.as_ref() == antecedent_io::graphless_support::GRAPHLESS_ROUTE_CODE
            && diagnostic.fields.iter().any(|(name, value)| {
                name.as_ref() == antecedent_io::graphless_support::ROUTE_FIELD
                    && value.as_ref() == format!("Survival/{route}")
            })
    });
    if !published || band.support_status != Some(antecedent::support::CellStatus::Supported) {
        return None;
    }
    construction.structure = "design".into();
    construction.reported_level = REPORTED_LEVEL;
    construction.unit = Some(format!("graphless\t{route}"));
    scope.replicates_ok = Some(band.replicates_ok);
    Some(((lower, upper), truth, construction, scope))
}

fn score_band(
    test: &'static str,
    dgp: &'static str,
    label: &'static str,
    incidence: bool,
    seed: u64,
) {
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp, interval: "simultaneous_band" },
        REPORTED_LEVEL,
    )
    .labelled(label);
    for run in map_replicates(n_sim(), |rep| band_bounds(incidence, seed + rep)) {
        if let Some((bounds, truth, construction, scope)) = run {
            tally.bind_validation(&construction, scope, "not_applicable");
            tally.record(Some(bounds), truth);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

#[doc = "antecedent-measurement-group 1973 grid"]
#[doc = "antecedent-measurement-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_horizon"]
#[doc = "antecedent-measurement-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_rmst"]
#[doc = "antecedent-measurement-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_ipcw_horizon"]
#[doc = "antecedent-measurement-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_ipcw_rmst"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_horizon"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_rmst"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_ipcw_horizon"]
#[doc = "antecedent-measurement-assay graphless:survival:delayed_entry_two_arm_individual_randomized:arm_stratified_subject_bootstrap_ipcw_product_limit:rmst_and_horizon_survival_pointwise_95_percentile_intervals ~ cov.survival.randomized_trial.frequentist.percentile_bootstrap.l95.graphless_survival_known_points.v2_validation_not_applicable.delayed_ipcw_rmst"]
#[doc = "antecedent-measurement-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_survival_difference_band ~ cov.survival.randomized_trial.frequentist.simultaneous_band.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_survival_band"]
#[doc = "antecedent-measurement-assay graphless:survival:two_arm_individual_randomized:arm_stratified_subject_bootstrap_supremum_band:simultaneous_95_cumulative_incidence_difference_band ~ cov.survival.randomized_trial.frequentist.simultaneous_band.l95.graphless_survival_known_points.v2_validation_not_applicable.two_arm_incidence_band"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn graphless_survival_known_points() {
    let test = "graphless_survival_known_points";
    let dgp = "two_cause_failures_at_one_and_two_administrative_censoring_at_three";
    // (label, delayed entry, known censoring weights, RMST, the row's per-arm floor, seed).
    let scalars = [
        ("two_arm_horizon", false, false, false, 120, 0x5A17_1000),
        ("two_arm_rmst", false, false, true, 120, 0x5A17_2000),
        ("two_arm_ipcw_horizon", false, true, false, 160, 0x5A17_3000),
        ("two_arm_ipcw_rmst", false, true, true, 160, 0x5A17_4000),
        ("delayed_horizon", true, false, false, 160, 0x5A17_5000),
        ("delayed_rmst", true, false, true, 160, 0x5A17_6000),
        ("delayed_ipcw_horizon", true, true, false, 200, 0x5A17_7000),
        ("delayed_ipcw_rmst", true, true, true, 200, 0x5A17_8000),
    ];
    for (label, delayed, weighted, rmst, minimum_arm, seed) in scalars {
        score_known(
            test,
            dgp,
            "percentile_bootstrap",
            label,
            if rmst { KNOWN_RMST } else { KNOWN_HORIZON },
            |rep| scalar_bounds(delayed, weighted, rmst, minimum_arm, seed + rep),
        );
    }
    score_band(test, dgp, "two_arm_survival_band", false, 0x5A17_9000);
    score_band(test, dgp, "two_arm_incidence_band", true, 0x5A17_A000);
}
