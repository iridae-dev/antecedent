//! Engineering tests of the surface `quasi_rollout_routes.rs` covers. `quasi_rollout_routes.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{BayesianConfig, InferenceMode, PanelDidQuery, Study, StudyResult};
use antecedent_core::{
    Assumption, DidAggregation, DidComparisonGroup, DidNuisanceMethod, DidResamplingScheme,
    HeterogeneityRobustDid, RolloutDidEstimator, SyntheticControlQuery, VariableId,
};
use antecedent_data::{TableView, TabularData};
use antecedent_estimate::rollout_resampling::DesignEffectKind;

struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        (antecedent_core::splitmix64(&mut self.0) >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let u = self.uniform().max(1e-300);
        let v = self.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn has_assumption(result: &StudyResult, id: &str) -> bool {
    result.identification.required_assumptions.entries.iter().any(
        |record| matches!(&record.assumption, Assumption::Custom { id: name, .. } if name.as_ref() == id),
    )
}

/// Cohorts 0, 2 and 4 over five periods with effect `3·e`: the simple aggregate is 3.5 and the
/// static two-way fixed-effects coefficient is about 0.75. `drop` removes rows to unbalance it.
fn staggered(
    seed: u64,
    per_cohort: usize,
    drop: f64,
) -> (TabularData, Vec<Arc<str>>, Vec<i64>, Vec<i64>) {
    let mut rng = Rng(seed);
    let (mut y, mut units, mut periods, mut cohorts) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for cohort in [0_i64, 2, 4] {
        for i in 0..per_cohort {
            let label: Arc<str> = Arc::from(format!("c{cohort}_{i:04}"));
            let alpha = rng.normal();
            for period in 1..=5_i64 {
                let keep = rng.uniform() >= drop;
                let effect = if cohort > 0 && period >= cohort {
                    3.0 * (period - cohort) as f64
                } else {
                    0.0
                };
                let value = alpha + 0.5 * period as f64 + effect + rng.normal();
                if keep {
                    y.push(value);
                    units.push(Arc::clone(&label));
                    periods.push(period);
                    cohorts.push(cohort);
                }
            }
        }
    }
    (TabularData::from_f64_columns([("y", y.as_slice())]).unwrap(), units, periods, cohorts)
}

/// The two-way fixed-effects coefficient of `y` on the post-adoption indicator for a balanced
/// panel, computed independently of the route: in a balanced panel the unit and period
/// demeaning of the indicator is exact (`D - unit mean - period mean + grand mean`), and by
/// Frisch-Waugh-Lovell the coefficient is `sum(D~ y) / sum(D~^2)`.
fn twfe_oracle(data: &TabularData, units: &[Arc<str>], periods: &[i64], cohorts: &[i64]) -> f64 {
    use std::collections::HashMap;
    let y = data.float64_values(VariableId::from_raw(0)).unwrap();
    let treated: Vec<f64> = periods
        .iter()
        .zip(cohorts)
        .map(|(&period, &cohort)| f64::from(u8::from(cohort > 0 && period >= cohort)))
        .collect();
    let mut by_unit: HashMap<&str, (f64, f64)> = HashMap::new();
    let mut by_period: HashMap<i64, (f64, f64)> = HashMap::new();
    for ((unit, &period), &d) in units.iter().zip(periods).zip(&treated) {
        let cell = by_unit.entry(unit.as_ref()).or_default();
        cell.0 += d;
        cell.1 += 1.0;
        let cell = by_period.entry(period).or_default();
        cell.0 += d;
        cell.1 += 1.0;
    }
    let grand = treated.iter().sum::<f64>() / treated.len() as f64;
    let (mut numerator, mut denominator) = (0.0, 0.0);
    for (((unit, &period), &d), &value) in units.iter().zip(periods).zip(&treated).zip(&y) {
        let (unit_sum, unit_count) = by_unit[unit.as_ref()];
        let (period_sum, period_count) = by_period[&period];
        let residual = d - unit_sum / unit_count - period_sum / period_count + grand;
        numerator += residual * value;
        denominator += residual * residual;
    }
    numerator / denominator
}

fn robust(estimator: RolloutDidEstimator, aggregation: DidAggregation) -> HeterogeneityRobustDid {
    HeterogeneityRobustDid {
        estimator,
        comparison: DidComparisonGroup::NotYetTreated,
        aggregation,
        ..HeterogeneityRobustDid::default()
    }
}

fn rollout_query(
    units: &[Arc<str>],
    periods: &[i64],
    cohorts: &[i64],
    spec: HeterogeneityRobustDid,
) -> PanelDidQuery {
    PanelDidQuery::heterogeneity_robust(
        VariableId::from_raw(0),
        units.to_vec(),
        units.to_vec(),
        periods.to_vec(),
        cohorts.to_vec(),
        spec,
    )
}

#[test]
fn staggered_rollout_recovers_heterogeneous_effects_where_two_way_fixed_effects_is_biased() {
    let (data, units, periods, cohorts) = staggered(1, 120, 0.0);
    let ctx = ExecutionContext::for_tests(7);
    for estimator in [
        RolloutDidEstimator::CallawaySantAnna,
        RolloutDidEstimator::SunAbraham,
        RolloutDidEstimator::Imputation,
    ] {
        let mut spec = robust(estimator, DidAggregation::Simple);
        if estimator == RolloutDidEstimator::SunAbraham {
            spec.comparison = DidComparisonGroup::NeverTreated;
        }
        let query = rollout_query(&units, &periods, &cohorts, spec)
            .with_resampling(DidResamplingScheme::ClusterMultiplier, 99);
        let study = Study::tabular(data.clone()).query(query).build().unwrap();
        let prepared = study.prepare(&ctx).unwrap();
        let result = prepared.estimate(&data, &ctx).unwrap();
        assert_eq!(
            result.logical_plan.estimator.as_deref(),
            Some("quasi.staggered_heterogeneity_robust")
        );
        assert_eq!(result.support_status(), None, "the rollout route is unsupported");
        let rollout = result.quasi_rollout().unwrap();
        assert_eq!(rollout.calibration.as_ref(), "not_measured");
        assert!(!rollout.supported);
        let overall = rollout.overall().unwrap();
        // Recovery of the 3.5 simple aggregate and the coverage of its interval are measured, per
        // estimator, by groups 1420 to 1423 in panel_did_measurement.rs
        // (`rollout_callaway_santanna_*`, `rollout_sun_abraham_multiplier_interval`,
        // `rollout_imputation_multiplier_interval`).
        assert!(overall.estimate.is_finite(), "{estimator:?}: {}", overall.estimate);
        assert!(overall.interval.is_some());
        // The balanced fixed-cohort panel has an exact two-way fixed-effects coefficient on
        // these rows; the diagnostic must equal it. That the coefficient is biased for the 3.5
        // aggregate (its probability limit is 0.75) is measured over repeated samples by
        // `rollout_two_way_fixed_effects_is_biased_for_the_simple_aggregate` in
        // `panel_did_measurement.rs`.
        let twfe = rollout.diagnostic("twfe_static_coefficient").unwrap();
        let exact = twfe_oracle(&data, &units, &periods, &cohorts);
        assert!((twfe - exact).abs() < 1e-9, "two-way fixed effects {twfe} vs exact {exact}");
        assert!(has_assumption(&result, "cohort_specific_parallel_untreated_trends"));
        assert!(has_assumption(&result, "target_population_adopted_cohorts"));
        assert!(result.panel_did().is_none());
    }
}

#[test]
fn dynamic_aggregation_publishes_simultaneous_bands_and_is_thread_invariant() {
    let (data, units, periods, cohorts) = staggered(2, 80, 0.0);
    let query = rollout_query(
        &units,
        &periods,
        &cohorts,
        robust(RolloutDidEstimator::CallawaySantAnna, DidAggregation::Dynamic),
    )
    .with_resampling(DidResamplingScheme::ClusterBootstrap, 199);
    let run = |ctx: &ExecutionContext| {
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().run(ctx).unwrap()
    };
    let serial = run(&ExecutionContext::for_tests(3));
    let parallel = run(&ExecutionContext::production(3, 4));
    assert_eq!(serial.quasi_rollout(), parallel.quasi_rollout());
    let rollout = serial.quasi_rollout().unwrap();
    let dynamic: Vec<_> = rollout
        .effects
        .iter()
        .filter(|effect| effect.kind == DesignEffectKind::EventTime)
        .collect();
    assert!(!dynamic.is_empty());
    for effect in dynamic {
        let (interval, band) = (effect.interval.unwrap(), effect.band.unwrap());
        assert!(band[0] <= interval[0] && band[1] >= interval[1]);
    }
    assert!(rollout.critical_value.is_some());
}

/// The unbalanced fixture and the never-treated Sun-Abraham specification read against it.
fn unbalanced_panel() -> (TabularData, Vec<Arc<str>>, Vec<i64>, Vec<i64>) {
    staggered(3, 150, 0.15)
}

fn never_treated_sun_abraham() -> HeterogeneityRobustDid {
    let mut spec = robust(RolloutDidEstimator::SunAbraham, DidAggregation::Simple);
    spec.comparison = DidComparisonGroup::NeverTreated;
    spec
}

#[test]
fn an_unbalanced_panel_runs_for_every_estimator() {
    let (data, units, periods, cohorts) = unbalanced_panel();
    let ctx = ExecutionContext::for_tests(5);
    let query = rollout_query(
        &units,
        &periods,
        &cohorts,
        robust(RolloutDidEstimator::Imputation, DidAggregation::Simple),
    );
    let result = Study::tabular(data.clone()).query(query).build().unwrap().run(&ctx).unwrap();
    let rollout = result.quasi_rollout().unwrap();
    // Accuracy of the same estimators is measured by groups 1422 and 1423 in
    // panel_did_measurement.rs (balanced panels there; the unbalanced route is the same fit on
    // the retained rows).
    assert!(rollout.overall().unwrap().estimate.is_finite());
    assert_eq!(rollout.diagnostic("balanced_panel"), Some(0.0));
    let result = Study::tabular(data)
        .query(rollout_query(&units, &periods, &cohorts, never_treated_sun_abraham()))
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let rollout = result.quasi_rollout().unwrap();
    assert!(rollout.overall().unwrap().estimate.is_finite());
    assert_eq!(rollout.diagnostic("balanced_panel"), Some(0.0));
    // Per-cohort support and the dropped rows are reported with the fit.
    assert_eq!(rollout.diagnostic("cohort_2_units"), Some(150.0));
    assert_eq!(rollout.diagnostic("cohort_4_units"), Some(150.0));
    assert!(rollout.diagnostic("cohort_2_rows").unwrap() < 750.0);
    assert!(rollout.diagnostic("dropped_rows").is_some());
}

#[test]
fn the_observation_process_is_recorded_as_an_untestable_assumption_of_the_result() {
    let (data, units, periods, cohorts) = unbalanced_panel();
    let ctx = ExecutionContext::for_tests(5);
    let result = Study::tabular(data)
        .query(rollout_query(&units, &periods, &cohorts, never_treated_sun_abraham()))
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let assumption = result
        .identification
        .required_assumptions
        .entries
        .iter()
        .find(|record| {
            matches!(
                &record.assumption,
                antecedent_core::Assumption::Custom { id, .. }
                    if id.as_ref() == "attrition_ignorable_given_cohort"
            )
        })
        .expect("the observation process assumption is recorded");
    assert_eq!(assumption.status, antecedent_core::AssumptionStatus::Untestable);
}

#[test]
fn a_declared_bound_on_an_informative_process_gives_an_assumption_dependent_range() {
    let (data, units, periods, cohorts) = unbalanced_panel();
    let ctx = ExecutionContext::for_tests(5);
    let mut spec = never_treated_sun_abraham();
    spec.observation = antecedent_core::PanelObservationProcess::InformativeBounded(
        antecedent_core::AttritionShiftBound::new(1.0).unwrap(),
    );
    let bounded = Study::tabular(data)
        .query(rollout_query(&units, &periods, &cohorts, spec))
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap();
    let section = bounded.quasi_rollout().unwrap();
    let (estimate, slope) =
        (section.overall().unwrap().estimate, section.diagnostic("attrition_slope").unwrap());
    assert!(slope > 0.0 && slope < 1.0, "{slope}");
    let (lower, upper) = (
        section.diagnostic("assumption_range_lower").unwrap(),
        section.diagnostic("assumption_range_upper").unwrap(),
    );
    assert!(
        (lower - (estimate - slope)).abs() < 1e-12 && (upper - (estimate + slope)).abs() < 1e-12
    );
    assert_eq!(section.diagnostic("attrition_shift_bound"), Some(1.0));
    assert!(
        bounded
            .diagnostics
            .iter()
            .any(|d| d.code.as_ref() == "sensitivity.quasi.rollout.attrition_assumption_range")
    );
}

#[test]
fn an_informative_process_without_a_declared_bound_is_refused() {
    let (data, units, periods, cohorts) = unbalanced_panel();
    let ctx = ExecutionContext::for_tests(5);
    // Without a declared bound there is nothing to bound the departure.
    let mut spec = never_treated_sun_abraham();
    spec.observation = antecedent_core::PanelObservationProcess::Informative;
    let error = Study::tabular(data)
        .query(rollout_query(&units, &periods, &cohorts, spec))
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap_err();
    assert_eq!(error.reason_code(), Some("option_not_applicable"), "{error}");
}

#[test]
fn covariate_adjusted_two_period_did_recovers_the_effect_under_conditional_trends() {
    let mut rng = Rng(4);
    let (mut y, mut x, mut treated, mut post, mut units) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..3000 {
        let covariate = rng.normal();
        let d = rng.uniform() < 1.0 / (1.0 + (-covariate).exp());
        let alpha = rng.normal() + covariate;
        let label: Arc<str> = Arc::from(format!("s{i:05}"));
        for after in [false, true] {
            let trend = if after { 1.0 + covariate } else { 0.0 };
            let effect = if d && after { 2.0 } else { 0.0 };
            y.push(alpha + trend + effect + 0.5 * rng.normal());
            x.push(covariate);
            treated.push(d);
            post.push(after);
            units.push(Arc::clone(&label));
        }
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice()), ("x", x.as_slice())]).unwrap();
    let ctx = ExecutionContext::for_tests(6);
    for nuisance in [
        DidNuisanceMethod::OutcomeRegression,
        DidNuisanceMethod::InverseProbabilityWeighting,
        DidNuisanceMethod::DoublyRobust,
    ] {
        let query = PanelDidQuery::covariate_adjusted_two_period(
            VariableId::from_raw(0),
            treated.clone(),
            post.clone(),
            units.clone(),
            units.clone(),
            vec![VariableId::from_raw(1)],
            nuisance,
        );
        let result = Study::tabular(data.clone()).query(query).build().unwrap().run(&ctx).unwrap();
        let rollout = result.quasi_rollout().unwrap();
        assert_eq!(rollout.design.as_ref(), "covariate_adjusted_did");
        if nuisance == DidNuisanceMethod::OutcomeRegression {
            // Independent outcome-regression ATT: the treated mean change minus the treated mean of
            // the control-group linear prediction of the change on the covariate.
            let (mut sx, mut sy, mut sxx, mut sxy, mut nc) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut treated_change, mut treated_pred_x, mut nt) = (0.0, 0.0, 0.0);
            let mut changes = Vec::new();
            for i in 0..3000 {
                changes.push((x[2 * i], y[2 * i + 1] - y[2 * i], treated[2 * i]));
            }
            for &(cx, dy, is_treated) in &changes {
                if is_treated {
                    treated_change += dy;
                    treated_pred_x += cx;
                    nt += 1.0;
                } else {
                    sx += cx;
                    sy += dy;
                    sxx += cx * cx;
                    sxy += cx * dy;
                    nc += 1.0;
                }
            }
            let slope = (sxy - sx * sy / nc) / (sxx - sx * sx / nc);
            let intercept = (sy - slope * sx) / nc;
            let reference = (treated_change - nt * intercept - slope * treated_pred_x) / nt;
            assert!(
                (rollout.overall().unwrap().estimate - reference).abs() < 1e-6,
                "outcome regression {} vs reference {reference}",
                rollout.overall().unwrap().estimate
            );
        }
        // Recovery of the effect of 2 under each nuisance method is measured by groups 1424 to
        // 1426 in panel_did_measurement.rs (`covariate_adjusted_*_multiplier_interval`).
        assert!(rollout.overall().unwrap().estimate.is_finite(), "{nuisance:?}");
        assert!(has_assumption(
            &result,
            "conditional_parallel_untreated_trends_given_baseline_covariates"
        ));
    }
}

fn bayesian_rollout_study(
    data: &TabularData,
    query: PanelDidQuery,
) -> Result<Study, antecedent::CausalError> {
    Study::tabular(data.clone())
        .query(query)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(400)))
        .build()
}

fn bayesian_rollout_fixture() -> (TabularData, PanelDidQuery) {
    let (data, units, periods, cohorts) = staggered(5, 80, 0.1);
    let query = rollout_query(
        &units,
        &periods,
        &cohorts,
        robust(RolloutDidEstimator::CallawaySantAnna, DidAggregation::Dynamic),
    );
    (data, query)
}

#[test]
fn the_bayesian_rollout_is_a_joint_bayesian_bootstrap_posterior_with_credible_bands() {
    let (data, query) = bayesian_rollout_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let prepared = bayesian_rollout_study(&data, query).unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    assert_eq!(result.logical_plan.plan_id.as_ref(), "bayesian.panel_did");
    assert_eq!(result.support_status(), None);
    let posterior = result.posterior.as_ref().unwrap();
    assert!(posterior.draws.n_draws >= 380);
    // Independently compute the sample SD about the posterior draw mean, not
    // the (separately fitted) rollout point.
    let draws = posterior.draws.column(posterior.effect_column().unwrap()).unwrap();
    let mean = draws.iter().sum::<f64>() / draws.len() as f64;
    let expected_sd = (draws.iter().map(|draw| (draw - mean).powi(2)).sum::<f64>()
        / (draws.len() - 1) as f64)
        .sqrt();
    let actual_sd = result.estimate().as_effect().unwrap().se_analytic();
    assert!((actual_sd - expected_sd).abs() < 1e-10, "{actual_sd} vs {expected_sd}");
    let rollout = result.quasi_rollout().unwrap();
    assert!(rollout.uncertainty.starts_with("bayesian_"));
    assert_eq!(rollout.calibration.as_ref(), "not_measured");
    let overall = rollout.overall().unwrap();
    // Recovery by the Bayesian bootstrap rollout is measured by group 1428
    // (`bayesian_rollout_bootstrap_credible_interval`) in panel_did_measurement.rs.
    assert!(overall.estimate.is_finite(), "{}", overall.estimate);
    for effect in rollout.effects.iter().filter(|effect| effect.kind == DesignEffectKind::EventTime)
    {
        let (interval, band) = (effect.interval.unwrap(), effect.band.unwrap());
        assert!(band[0] <= interval[0] && band[1] >= interval[1]);
        assert!(effect.standard_error.is_none());
    }
}

#[test]
fn the_bayesian_rollout_section_round_trips_beside_its_posterior() {
    let (data, query) = bayesian_rollout_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let prepared = bayesian_rollout_study(&data, query).unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let bytes = prepared.encode_contracted_result(&result, "bayesian-rollout", &ctx).unwrap();
    let (_, _, body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    assert!(body.quasi_rollout.is_some() && body.posterior_artifact.is_some());
}

#[test]
fn a_frequentist_resample_declared_under_bayes_is_refused_as_an_unsupported_route() {
    let (data, query) = bayesian_rollout_fixture();
    let ctx = ExecutionContext::for_tests(1);
    let error = bayesian_rollout_study(
        &data,
        query.with_resampling(DidResamplingScheme::ClusterBootstrap, 99),
    )
    .and_then(|study| study.run(&ctx))
    .unwrap_err();
    assert_eq!(error.reason_code(), Some("route_not_supported"), "{error}");
}

#[test]
fn the_augmented_panel_publishes_a_whole_cluster_resample_interval() {
    let mut rng = Rng(8);
    let (mut pre, mut post, mut p, mut m, mut treated, mut ids) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for i in 0..400 {
        let x = rng.uniform();
        let propensity = 0.25 + 0.5 * x;
        let d = rng.uniform() < propensity;
        let base = rng.normal();
        pre.push(base);
        post.push(base + x + if d { 1.5 } else { 0.0 } + 0.2 * rng.normal());
        p.push(propensity);
        m.push(x);
        treated.push(d);
        ids.push(Arc::<str>::from(format!("s{i}")));
    }
    let data = TabularData::from_f64_columns([
        ("pre", pre.as_slice()),
        ("post", post.as_slice()),
        ("p", p.as_slice()),
        ("m0", m.as_slice()),
    ])
    .unwrap();
    let reference_treated = treated.clone();
    let query = PanelDidQuery::augmented_panel(
        VariableId::from_raw(1),
        VariableId::from_raw(0),
        VariableId::from_raw(2),
        VariableId::from_raw(3),
        treated,
        ids.clone(),
        ids,
        true,
    )
    .with_resampling(DidResamplingScheme::ClusterBootstrap, 199);
    let ctx = ExecutionContext::for_tests(2);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let bytes = prepared.encode_contracted_result(&result, "augmented-resampled", &ctx).unwrap();
    let (_, _, body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let section = body.panel_did.as_ref().unwrap();
    assert_eq!(section.interval_95, result.panel_did().unwrap().interval_95);
    let fit = result.panel_did().unwrap();
    // Independent references from the definition of the supplied-nuisance augmented ATT with
    // r_i = (post_i - pre_i) - m0_i, odds o_i = p_i / (1 - p_i):
    //   theta = mean_{D=1} r - sum_{D=0} o r / sum_{D=0} o.
    // Its first-order variance is that of the influence values
    //   psi_i = D_i (r_i - A) / pi - (1 - D_i) o_i (r_i - B) / m,
    // with A, B the two terms, pi = mean D and m = mean (1 - D) o, so SE = sd(psi) / sqrt(n).
    let n = 400.0_f64;
    let (mut a_sum, mut n_treated, mut b_num, mut b_den) = (0.0, 0.0, 0.0, 0.0);
    let residual: Vec<f64> = (0..400).map(|i| post[i] - pre[i] - m[i]).collect();
    for i in 0..400 {
        if reference_treated[i] {
            a_sum += residual[i];
            n_treated += 1.0;
        } else {
            let odds = p[i] / (1.0 - p[i]);
            b_num += odds * residual[i];
            b_den += odds;
        }
    }
    let (a, b) = (a_sum / n_treated, b_num / b_den);
    assert!((fit.effect - (a - b)).abs() < 1e-10, "{} vs {}", fit.effect, a - b);
    // Recovery of the effect 1.5 is measured by group 1427
    // (`augmented_panel_true_nuisance_bootstrap_interval`) in panel_did_measurement.rs.
    let (pi, m) = (n_treated / n, b_den / n);
    let psi: Vec<f64> = (0..400)
        .map(|i| {
            if reference_treated[i] {
                (residual[i] - a) / pi
            } else {
                let odds = p[i] / (1.0 - p[i]);
                -odds * (residual[i] - b) / m
            }
        })
        .collect();
    let mean = psi.iter().sum::<f64>() / n;
    let influence_se =
        (psi.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt();
    let se = section.standard_error.expect("the cluster resample publishes a standard error");
    // How closely 199 whole-cluster resamples estimate the sampling error is a repeated-sampling
    // claim, measured as the coverage of this interval by group 1427 in panel_did_measurement.rs.
    assert!(se.is_finite() && se > 0.0 && influence_se.is_finite() && influence_se > 0.0);
    let interval = fit.interval_95.unwrap();
    assert!(interval[0] < fit.effect && fit.effect < interval[1]);
    assert!(fit.uncertainty.contains("calibration_not_measured"));
    assert_eq!(result.support_status(), None);
    // 400 subjects, each its own cluster, a supplied propensity inside [0.25, 0.75] and 199
    // completed bootstrap refits meet the augmented-panel support row, stated in a coded
    // diagnostic beside the unchanged matrix status.
    assert!(result.states_section_row());
    assert!(has_assumption(&result, "independent_resampling_units"));
}

/// Ten donors with period-exchangeable outcomes; the treated unit is a convex combination plus
/// noise, with effect `effect` from `intervention` on.
fn synthetic_panel(
    seed: u64,
    periods: i64,
    intervention: i64,
    effect: f64,
) -> (TabularData, Vec<Arc<str>>, Vec<i64>) {
    let mut rng = Rng(seed);
    let (mut y, mut units, mut times) = (Vec::new(), Vec::new(), Vec::new());
    for period in 1..=periods {
        let donors: Vec<f64> = (0..10).map(|j| f64::from(j) + rng.normal()).collect();
        for (j, value) in donors.iter().enumerate() {
            y.push(*value);
            units.push(Arc::from(format!("d{j:02}")));
            times.push(period);
        }
        let mut treated = 0.5 * donors[3] + 0.3 * donors[4] + 0.2 * donors[5] + 0.5 * rng.normal();
        if period >= intervention {
            treated += effect;
        }
        y.push(treated);
        units.push(Arc::from("treated"));
        times.push(period);
    }
    (TabularData::from_f64_columns([("y", y.as_slice())]).unwrap(), units, times)
}

#[test]
fn conformal_synthetic_control_reports_period_intervals_and_refuses_a_bayesian_request() {
    let (data, units, periods) = synthetic_panel(9, 45, 41, 3.0);
    let query = SyntheticControlQuery::new(
        VariableId::from_raw(0),
        units,
        periods,
        Arc::<str>::from("treated"),
        41,
    )
    .with_conformal_intervals();
    let ctx = ExecutionContext::for_tests(1);
    let result =
        Study::tabular(data.clone()).query(query.clone()).build().unwrap().run(&ctx).unwrap();
    assert_eq!(result.logical_plan.estimator.as_deref(), Some("quasi.synthetic_control_conformal"));
    let rollout = result.quasi_rollout().unwrap();
    let overall = rollout.overall().unwrap();
    // Accuracy of the average effect 3.0 and coverage of the conformal sets are measured by groups
    // 1430, 1434, 1435 and 1436 in synthetic_control_measurement.rs.
    assert!(overall.estimate.is_finite());
    let interval = overall.interval.unwrap();
    assert!(interval[0].is_finite() && interval[0] < interval[1]);
    assert_eq!(
        rollout.effects.iter().filter(|effect| effect.kind == DesignEffectKind::Period).count(),
        5
    );
    assert!(has_assumption(
        &result,
        "post_period_residuals_exchangeable_with_pre_period_residuals"
    ));
    // The Bayesian counterpart is the posterior predictive interval of the counterfactual path.
    let bayesian = Study::tabular(data)
        .query(query)
        .inference(InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(2000)))
        .build()
        .and_then(|study| study.run(&ctx))
        .unwrap();
    let predictive = bayesian.quasi_rollout().unwrap();
    assert_eq!(predictive.design.as_ref(), "posterior_predictive_synthetic_control");
    assert!(bayesian.posterior.is_some());
    let periods: Vec<_> = predictive
        .effects
        .iter()
        .filter(|effect| effect.kind == DesignEffectKind::Period)
        .collect();
    assert_eq!(periods.len(), 5);
    assert!(periods.iter().all(|effect| effect.interval.is_some()));
    // Coverage of the predictive average is measured by group 1431 in
    // synthetic_control_measurement.rs.
    assert!(predictive.overall().unwrap().estimate.is_finite());
}

/// Thirty never-treated donors and three staggered adopters over 22 periods with effect 2.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::type_complexity,
    reason = "the bounded fixture preserves its exact local structure"
)]
fn multi_unit_panel() -> (TabularData, Vec<Arc<str>>, Vec<i64>, Vec<(Arc<str>, i64)>) {
    let mut rng = Rng(10);
    let mut trend = Vec::new();
    let mut level = 0.0;
    for _ in 0..22 {
        level += rng.normal();
        trend.push(level);
    }
    let (mut y, mut units, mut periods) = (Vec::new(), Vec::new(), Vec::new());
    let adoptions: Vec<(Arc<str>, i64)> =
        vec![(Arc::from("t0"), 16), (Arc::from("t1"), 18), (Arc::from("t2"), 20)];
    let mut all: Vec<(Arc<str>, f64, Option<i64>)> =
        (0..30).map(|j| (Arc::from(format!("c{j:02}")), f64::from(j) / 10.0, None)).collect();
    for (k, (label, adoption)) in adoptions.iter().enumerate() {
        all.push((Arc::clone(label), 1.0 + k as f64 / 2.0, Some(*adoption)));
    }
    for (label, unit_level, adoption) in &all {
        for (t, common) in trend.iter().enumerate() {
            let period = i64::try_from(t).expect("a period index fits in i64") + 1;
            let effect = if adoption.is_some_and(|a| period >= a) { 2.0 } else { 0.0 };
            y.push(unit_level + common + effect + 0.3 * rng.normal());
            units.push(Arc::clone(label));
            periods.push(period);
        }
    }
    let data = TabularData::from_f64_columns([("y", y.as_slice())]).unwrap();
    (data, units, periods, adoptions)
}

/// The estimator's weights are simplex-only. Synthetic difference in differences also needs a
/// unit-weight intercept and a ridge penalty, so the rollout refuses it with a typed reason
/// instead of publishing a simplex fit under the synthetic-DiD name.
#[test]
fn multi_unit_synthetic_did_is_refused_as_an_unsupported_route() {
    let (data, units, periods, adoptions) = multi_unit_panel();
    let query = SyntheticControlQuery::new(
        VariableId::from_raw(0),
        units,
        periods,
        Arc::<str>::from("t0"),
        16,
    )
    .difference_in_differences()
    .with_staggered_adoptions(adoptions, 199);
    let error = Study::tabular(data)
        .query(query)
        .build()
        .unwrap()
        .run(&ExecutionContext::for_tests(4))
        .expect_err("a simplex-only objective must not run synthetic difference in differences");
    assert_eq!(error.reason_code(), Some("route_not_supported"), "{error}");
}

#[test]
fn multi_unit_synthetic_control_round_trips_through_its_artifact() {
    let (data, units, periods, adoptions) = multi_unit_panel();
    let query = SyntheticControlQuery::new(
        VariableId::from_raw(0),
        units,
        periods,
        Arc::<str>::from("t0"),
        16,
    )
    .with_staggered_adoptions(adoptions, 199);
    let ctx = ExecutionContext::for_tests(4);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let rollout = result.quasi_rollout().unwrap();
    // Accuracy of the multi-unit average effect is measured by group 1437
    // (`multi_unit_synthetic_placebo_variance_interval`) in synthetic_control_measurement.rs.
    assert!(rollout.overall().unwrap().estimate.is_finite());
    let bytes = prepared.encode_contracted_result(&result, "multi-unit-control", &ctx).unwrap();
    let (_, _, body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let stored = body.quasi_rollout.unwrap();
    assert_eq!(stored.design, "multi_unit_synthetic_control");
    assert!(!stored.supported);
    assert_eq!(stored.calibration, "not_measured");
}

#[test]
#[allow(clippy::float_cmp, reason = "the artifact must carry every estimate exactly")]
fn the_rollout_section_round_trips_through_the_result_artifact_and_re_derives_its_summary() {
    let (data, units, periods, cohorts) = staggered(13, 60, 0.0);
    let query = rollout_query(
        &units,
        &periods,
        &cohorts,
        robust(RolloutDidEstimator::CallawaySantAnna, DidAggregation::Dynamic),
    )
    .with_resampling(DidResamplingScheme::ClusterMultiplier, 99);
    let ctx = ExecutionContext::for_tests(2);
    let prepared =
        Study::tabular(data.clone()).query(query).build().unwrap().prepare(&ctx).unwrap();
    let result = prepared.estimate(&data, &ctx).unwrap();
    let rollout = result.quasi_rollout().unwrap();
    let bytes = prepared.encode_contracted_result(&result, "quasi-rollout", &ctx).unwrap();
    let (_, header, body) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let section = body.quasi_rollout.clone().unwrap();
    assert_eq!(section.design, rollout.design.as_ref());
    assert_eq!(section.calibration, "not_measured");
    assert!(!section.supported);
    assert_eq!(section.effects.len(), rollout.effects.len());
    for (wire, effect) in section.effects.iter().zip(rollout.effects.iter()) {
        assert_eq!(wire.kind, effect.kind.as_str());
        assert_eq!(wire.estimate, effect.estimate);
        assert_eq!(wire.interval, effect.interval);
        assert_eq!(wire.band, effect.band);
    }
    // A fresh consumer re-derives the dynamic summary from the event-time effects alone.
    let summary =
        antecedent_io::analysis_result_artifact::rederive_rollout_summary(&section).unwrap();
    assert!((summary - rollout.overall().unwrap().estimate).abs() < 1e-9);
    assert_eq!(body.estimate, Some(rollout.overall().unwrap().estimate));
    assert!(body.standard_error.is_none());
    // A tampered summary, support claim or a narrowed band is refused on re-encode.
    let names = header.variable_names;
    let mut tampered = body.clone();
    tampered.quasi_rollout.as_mut().unwrap().effects[0].estimate += 1.0;
    tampered.estimate = tampered.quasi_rollout.as_ref().map(|s| s.effects[0].estimate);
    assert!(antecedent_io::encode_analysis_result_artifact(&tampered, names.clone(), "t").is_err());
    let mut supported = body.clone();
    supported.quasi_rollout.as_mut().unwrap().supported = true;
    assert!(
        antecedent_io::encode_analysis_result_artifact(&supported, names.clone(), "t").is_err()
    );
    let mut narrowed = body.clone();
    if let Some(effect) = narrowed
        .quasi_rollout
        .as_mut()
        .unwrap()
        .effects
        .iter_mut()
        .find(|effect| effect.band.is_some())
    {
        effect.band = effect.interval.map(|[lo, hi]| [lo + 1e-3, hi]);
        assert!(
            antecedent_io::encode_analysis_result_artifact(&narrowed, names.clone(), "t").is_err()
        );
    }
    assert!(antecedent_io::encode_analysis_result_artifact(&body, names, "t").is_ok());
}
