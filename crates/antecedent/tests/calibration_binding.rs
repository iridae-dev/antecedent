//! Every estimator-level coverage record describes a construction the facade reports.
//!
//! `crates/antecedent-estimate/src/calibration_coverage.rs` measures estimator
//! configurations directly, without a `Study`. Its records are keyed with the
//! facade construction listed in `common/estimator_level.rs`. This test runs
//! the facade with each of those configurations and checks that the runtime's
//! own calibration key is exactly that construction, so an estimator-level
//! record cannot describe an interval the facade reports differently.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::float_cmp, reason = "fixture values and categorical codes are compared exactly")]
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

mod common;

use antecedent::{
    EstimatorId, IdentifierId, PublishedScalarUncertainty, RdConfig, RefuteSuite, Study,
    StudyResult,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, TargetPopulation, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{
    AipwAte, AnalyticSeKind, FrontDoorTwoStage, LinearAdjustmentAte, PropensityMatching,
    PropensityNuisance, PropensityWeighting, RidgeTuning, TwoStageLeastSquares, WaldIv,
};
use antecedent_graph::{Dag, DenseNodeId};

use common::calibration::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, gaussian, grid_n,
    map_replicates, n_sim,
};
use common::calibration_bind::constructions;
use common::estimator_level::{CASES, case_for};

const N: usize = 300;
const LINEAR_CELL_ID: &str = "AverageEffect/Dag/explicit/Frequentist/none";

fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn table(columns: &[(&str, &[f64])]) -> TabularData {
    TabularData::from_f64_columns(columns.iter().map(|(name, col)| (*name, *col))).unwrap()
}

/// `z -> t -> y`, `z -> y`: back-door adjustment on `z`, with 10-row clusters.
fn backdoor_data(seed: u64) -> (TabularData, Vec<u32>) {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    let mut clusters = vec![0u32; N];
    for i in 0..N {
        clusters[i] = (i / 10) as u32;
        z[i] = g();
        t[i] = f64::from(0.8 * z[i] + g() > 0.0);
        y[i] = 2.0 * t[i] + t[i] * z[i] + z[i] + 0.6 * g();
    }
    (table(&[("t", &t), ("y", &y), ("z", &z)]), clusters)
}

fn backdoor_dag() -> Dag {
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(d(2), d(0)).unwrap();
    dag.insert_directed(d(2), d(1)).unwrap();
    dag.insert_directed(d(0), d(1)).unwrap();
    dag
}

/// Binary instrument `z -> t -> y` with an unmeasured confounder (absent from
/// the graph), the shape the IV route identifies.
fn iv_data(seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut z) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let u = g();
        z[i] = (i % 2) as f64;
        t[i] = 0.6 * z[i] + u + 0.1 * g();
        y[i] = 2.0 * t[i] + u + 0.1 * g();
    }
    table(&[("t", &t), ("y", &y), ("z", &z)])
}

fn iv_dag() -> Dag {
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(d(2), d(0)).unwrap();
    dag.insert_directed(d(0), d(1)).unwrap();
    dag
}

/// `t -> m -> y` with a unmeasured `t <- u -> y` (absent from the graph).
fn frontdoor_data(seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut m) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let u = g();
        t[i] = u + 0.8 * g();
        m[i] = t[i] + 0.7 * g();
        y[i] = 2.0 * m[i] + 1.5 * u + 0.5 * g();
    }
    table(&[("t", &t), ("y", &y), ("m", &m)])
}

/// Binary treatment on the same graph; the mediator is binary (`discrete`) or continuous.
fn frontdoor_functional_data(seed: u64, discrete: bool) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut m) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let u = f64::from(g() > 0.25);
        t[i] = f64::from(g() + 0.8 * u > 0.6);
        m[i] = if discrete { f64::from(g() + t[i] > 0.5) } else { 1.0 + 0.4 * t[i] + g() };
        y[i] = 2.0 * m[i] * (0.5 + u) + 0.5 * u + 0.6 * g();
    }
    table(&[("t", &t), ("y", &y), ("m", &m)])
}

fn frontdoor_dag() -> Dag {
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(d(0), d(2)).unwrap();
    dag.insert_directed(d(2), d(1)).unwrap();
    dag
}

/// Running variable `r` around the cutoff; RD derives treatment from it.
fn rd_data(seed: u64) -> TabularData {
    let mut g = gaussian(seed);
    let (mut t, mut y, mut r) = (vec![0.0; N], vec![0.0; N], vec![0.0; N]);
    for i in 0..N {
        let centered = -1.0 + 2.0 * (i as f64) / (N as f64);
        let treated = f64::from(centered >= 0.0);
        r[i] = centered;
        t[i] = treated;
        y[i] = 1.0 + 0.5 * centered + 2.0 * treated - 0.8 * treated * centered + 0.3 * g();
    }
    table(&[("t", &t), ("y", &y), ("r", &r)])
}

fn ate_query() -> AverageEffectQuery {
    AverageEffectQuery::binary_ate(v(0), v(1))
}

fn continuous_query() -> AverageEffectQuery {
    AverageEffectQuery::with_levels(v(0), v(1), 0.0, 1.0)
}

/// Run the facade with the configuration of estimator-level test `test`.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per calibrated facade route builds that route's study and result"
)]
fn facade_result(test: &str) -> (Study, StudyResult) {
    let ctx = ExecutionContext::for_tests(11);
    let (data, clusters) = backdoor_data(7);
    let builder = |spec: antecedent::EstimatorSpec, query: AverageEffectQuery| {
        Study::tabular(data.clone())
            .graph(backdoor_dag())
            .query(query)
            .estimator(spec)
            .refute(RefuteSuite::None)
    };
    let study = match test {
        "linear_adjustment_analytic_ci_coverage" => {
            builder(LinearAdjustmentAte::default().with_bootstrap_replicates(0).into(), ate_query())
        }
        "linear_adjustment_hc1_ci_coverage" => builder(
            LinearAdjustmentAte::default()
                .with_bootstrap_replicates(0)
                .with_se_kind(AnalyticSeKind::Hc1)
                .into(),
            ate_query(),
        ),
        "ipw_hajek_bootstrap_ci_coverage" => {
            builder(PropensityWeighting::new().with_bootstrap_replicates(60).into(), ate_query())
        }
        "ipw_hajek_analytic_ci_coverage"
        | "ipw_hajek_analytic_conformance_scm_ci_coverage"
        | "ipw_hajek_weak_overlap_adversarial_ci_coverage" => {
            builder(PropensityWeighting::new().with_bootstrap_replicates(0).into(), ate_query())
        }
        "aipw_analytic_ci_coverage" => {
            builder(AipwAte::new().with_bootstrap_replicates(0).into(), ate_query())
        }
        "aipw_ate_hc1_ci_coverage" => builder(
            AipwAte::new().with_bootstrap_replicates(0).with_se_kind(AnalyticSeKind::Hc1).into(),
            ate_query(),
        ),
        "aipw_att_hc1_ci_coverage" => builder(
            AipwAte::new().with_bootstrap_replicates(0).with_se_kind(AnalyticSeKind::Hc1).into(),
            ate_query().with_target_population(TargetPopulation::Treated),
        ),
        "aipw_atc_hc1_boundary_within_band" => builder(
            AipwAte::new().with_bootstrap_replicates(0).with_se_kind(AnalyticSeKind::Hc1).into(),
            ate_query().with_target_population(TargetPopulation::Untreated),
        ),
        "aipw_ridge_influence_ci_coverage" | "aipw_ridge_refit_bootstrap_ci_coverage" => {
            let ridge =
                PropensityNuisance::ridge_logistic(RidgeTuning::new(&[0.5, 5.0, 50.0], 3).unwrap());
            let replicates = if test.contains("bootstrap") { 20 } else { 0 };
            builder(
                AipwAte { propensity: ridge, ..AipwAte::new() }
                    .with_bootstrap_replicates(replicates)
                    .into(),
                ate_query(),
            )
        }
        "aipw_lasso_influence_ci_coverage" | "aipw_lasso_refit_bootstrap_ci_coverage" => {
            let lasso =
                PropensityNuisance::lasso_with(RidgeTuning::new(&[2.0, 10.0, 40.0], 3).unwrap());
            let replicates = if test.contains("bootstrap") { 20 } else { 0 };
            builder(
                AipwAte { propensity: lasso, ..AipwAte::new() }
                    .with_bootstrap_replicates(replicates)
                    .into(),
                ate_query(),
            )
        }
        "aipw_att_cluster_ci_coverage" => builder(
            AipwAte::new()
                .with_bootstrap_replicates(0)
                .with_se_kind(AnalyticSeKind::Cluster)
                .with_cluster_ids(clusters)
                .into(),
            ate_query().with_target_population(TargetPopulation::Treated),
        ),
        "matching_homoskedastic_ci_coverage"
        | "matching_heteroskedastic_adversarial_ci_coverage"
        | "matching_heterogeneous_att_ci_coverage" => builder(
            PropensityMatching::new()
                .with_bootstrap_replicates(0)
                .with_se_kind(AnalyticSeKind::Homoskedastic)
                .into(),
            ate_query().with_target_population(TargetPopulation::Treated),
        ),
        "matching_heterogeneous_atc_ci_coverage" => builder(
            PropensityMatching::new()
                .with_bootstrap_replicates(0)
                .with_se_kind(AnalyticSeKind::Homoskedastic)
                .into(),
            ate_query().with_target_population(TargetPopulation::Untreated),
        ),
        "matching_heterogeneous_ate_ci_coverage" => builder(
            PropensityMatching::new()
                .with_bootstrap_replicates(0)
                .with_se_kind(AnalyticSeKind::Homoskedastic)
                .into(),
            ate_query(),
        ),
        "wald_iv_analytic_ci_coverage"
        | "wald_iv_weak_first_stage_adversarial_ci_coverage"
        | "wald_iv_hc1_ci_coverage" => {
            let se_kind = if test == "wald_iv_hc1_ci_coverage" {
                AnalyticSeKind::Hc1
            } else {
                AnalyticSeKind::Homoskedastic
            };
            Study::tabular(iv_data(9))
                .graph(iv_dag())
                .query(continuous_query())
                .identifier(IdentifierId::Iv)
                .estimator(WaldIv::new().with_bootstrap_replicates(0).with_se_kind(se_kind))
                .refute(RefuteSuite::None)
        }
        "iv_2sls_analytic_ci_coverage" | "iv_2sls_hc1_heteroskedastic_ci_coverage" => {
            let se_kind = if test == "iv_2sls_hc1_heteroskedastic_ci_coverage" {
                AnalyticSeKind::Hc1
            } else {
                AnalyticSeKind::Homoskedastic
            };
            Study::tabular(iv_data(10))
                .graph(iv_dag())
                .query(continuous_query())
                .identifier(IdentifierId::Iv)
                .estimator(
                    TwoStageLeastSquares::new().with_bootstrap_replicates(0).with_se_kind(se_kind),
                )
                .refute(RefuteSuite::None)
        }
        "frontdoor_stacked_hc0_ci_coverage"
        | "frontdoor_stacked_hc1_ci_coverage"
        | "frontdoor_stacked_hc1_curved_mediator_ci_coverage" => {
            let se_kind = if test == "frontdoor_stacked_hc0_ci_coverage" {
                AnalyticSeKind::Hc0
            } else {
                AnalyticSeKind::Hc1
            };
            Study::tabular(frontdoor_data(12))
                .graph(frontdoor_dag())
                .query(continuous_query())
                .identifier(IdentifierId::Frontdoor)
                .estimator(
                    FrontDoorTwoStage::new().with_bootstrap_replicates(0).with_se_kind(se_kind),
                )
                .refute(RefuteSuite::None)
        }
        "frontdoor_functional_saturated_ci_coverage"
        | "frontdoor_functional_arm_linear_ci_coverage" => {
            let discrete = test == "frontdoor_functional_saturated_ci_coverage";
            Study::tabular(frontdoor_functional_data(14, discrete))
                .graph(frontdoor_dag())
                .query(continuous_query())
                .identifier(IdentifierId::Frontdoor)
                .estimator(EstimatorId::FrontDoorFunctional)
                .bootstrap_replicates(0)
                .refute(RefuteSuite::None)
        }
        "rd_sharp_analytic_ci_coverage"
        | "rd_sharp_hc1_heteroskedastic_ci_coverage"
        | "rd_sharp_hc1_curved_adversarial_ci_coverage" => {
            let se_kind = if test.starts_with("rd_sharp_hc1_") {
                AnalyticSeKind::Hc1
            } else {
                AnalyticSeKind::Homoskedastic
            };
            // The sharp design as a graph: r -> t -> y and r -> y.
            let mut design = Dag::with_variables(3);
            design.insert_directed(d(2), d(0)).unwrap();
            design.insert_directed(d(0), d(1)).unwrap();
            design.insert_directed(d(2), d(1)).unwrap();
            Study::tabular(rd_data(13))
                .graph(design)
                .query(ate_query())
                .identifier(IdentifierId::RdSharp)
                .estimator(EstimatorId::RdSharp)
                .rd_design(RdConfig::new(v(2), 0.0, 1.0).with_se_kind(se_kind))
                .bootstrap_replicates(0)
                .refute(RefuteSuite::None)
        }
        other => panic!("no facade configuration for {other}"),
    };
    let study = study.build().unwrap_or_else(|err| panic!("{test}: build {err}"));
    let result = study.run(&ctx).unwrap_or_else(|err| panic!("{test}: run {err}"));
    (study, result)
}

#[test]
fn estimator_level_records_key_the_facade_construction() {
    for case in CASES {
        let (study, result) = facade_result(case.test);
        let contract = study.inspect().unwrap();
        let reported = constructions(&contract, &result);
        let expected = case_for(case.test).construction();
        assert!(
            reported.iter().any(|(construction, _, _)| {
                Construction { unit: None, ..construction.clone() } == expected
            }),
            "{}: the facade reports {:#?}, not the construction the record claims {expected:#?}",
            case.test,
            reported.iter().map(|(c, _, _)| c).collect::<Vec<_>>()
        );
    }
}

fn published_linear_trial(
    rows: usize,
    seed: u64,
) -> ((Construction, ScopeFacts, &'static str), (f64, f64)) {
    let [t, y, z] = common::static_dgp::estimator_level_linear_columns(rows, seed);
    let context = ExecutionContext::for_tests(seed);
    let data = table(&[("t", &t), ("y", &y), ("z", &z)]);
    let study = Study::tabular(data.clone())
        .graph(backdoor_dag())
        .query(ate_query())
        .estimator(LinearAdjustmentAte::default().with_bootstrap_replicates(0))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(&context).unwrap();
    let result = prepared.estimate(&data, &context).unwrap();
    let owner = result.unit().expect("the measured interval has a producing unit");
    assert_eq!(owner.kind(), "matrix");
    assert_eq!(owner.record_id(), LINEAR_CELL_ID);
    let mut bases =
        constructions(&prepared.contract_for_result(&result).unwrap(), &result).into_iter();
    let basis = bases.next().expect("the public result reports a calibration basis");
    assert!(bases.next().is_none());
    let expected = case_for("linear_adjustment_analytic_ci_coverage").construction();
    assert_eq!(Construction { unit: None, ..basis.0.clone() }, expected);
    assert_eq!(basis.1.row_count, u64::try_from(rows).unwrap());
    assert_eq!(basis.2, "none");
    let effect = result.estimate().as_effect().unwrap();
    let published = PublishedScalarUncertainty::select(effect);
    assert_eq!(published.method.as_str(), basis.0.interval_method);
    assert_eq!(published.level.to_bits(), basis.0.reported_level.to_bits());
    (basis, published.interval(effect).expect("the published analytic interval"))
}

#[cfg(feature = "development")]
#[test]
fn published_linear_adjustment_scores_the_facade_interval() {
    let (_, (low, high)) = published_linear_trial(300, 1000);
    assert!(low.is_finite() && high.is_finite() && low < high);
    // The population effect is 2. This fixed sample may miss it even with a usable interval.
    assert!((low.midpoint(high) - 2.0).abs() < 0.3);
}

#[test]
#[ignore = "calibration: run via assurance/measurement.sh"]
fn published_linear_adjustment_analytic_interval_coverage() {
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "published_linear_adjustment_analytic_interval_coverage",
            dgp: "published_linear_trial",
            interval: "analytic_se",
        },
        REPORTED_LEVEL,
    );
    let rows = grid_n(300);
    for ((construction, scope, validation), interval) in
        map_replicates(n_sim(), |rep| published_linear_trial(rows, 1000 + rep))
    {
        tally.bind_validation(&construction, scope, validation);
        tally.record(Some(interval), 2.0);
    }
    tally.assert();
}

#[test]
fn interval_tally_requires_one_exact_owner_for_each_scored_attempt() {
    let a = format!("matrix\t{LINEAR_CELL_ID}");
    let b = "matrix\tAverageEffect/Dag/accepted/Frequentist/none";
    let base = case_for("linear_adjustment_analytic_ci_coverage").construction();
    let key = RecordKey {
        test: "interval_tally_requires_one_exact_owner_for_each_scored_attempt",
        dgp: "fixed_tally_arithmetic",
        interval: "analytic_se",
    };
    let scope = ScopeFacts {
        row_count: 300,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let bind = |tally: &mut CoverageTally, owner: Option<&str>| {
        tally.bind_validation(
            &Construction { unit: owner.map(str::to_owned), ..base.clone() },
            scope,
            "none",
        );
    };
    let score = |tally: &mut CoverageTally| tally.record(Some((1.0, 3.0)), 2.0);
    let mut owned = CoverageTally::for_record(key, REPORTED_LEVEL);
    bind(&mut owned, Some(&a));
    score(&mut owned);
    bind(&mut owned, Some(&a));
    score(&mut owned);
    assert_eq!(owned.observed_owner(), Some(a.as_str()));
    for extra in [None, Some(b)] {
        let mut mixed = owned.clone();
        bind(&mut mixed, extra);
        score(&mut mixed);
        assert_eq!(mixed.observed_owner(), None);
    }
    let mut unbound = owned.clone();
    score(&mut unbound);
    assert_eq!(unbound.observed_owner(), None);
    let mut doubled = owned.clone();
    bind(&mut doubled, Some(&a));
    bind(&mut doubled, Some(&a));
    score(&mut doubled);
    assert_eq!(doubled.observed_owner(), None);
    assert_eq!(owned.measures("matrix", b.split_once('\t').unwrap().1).observed_owner(), None);

    // A skip or an unbound refusal is no attempt of any publisher: within the skip cap it
    // keeps the owner (and stays a miss); above the cap, or a skip of another unit, it does not.
    let mut many = CoverageTally::for_record(key, REPORTED_LEVEL);
    for _ in 0..200 {
        bind(&mut many, Some(&a));
        score(&mut many);
    }
    let mut skipped = many.clone();
    skipped.skip();
    skipped.record(None, 2.0);
    assert_eq!(skipped.observed_owner(), Some(a.as_str()));
    assert!(skipped.rate() < many.rate());
    let mut skipped_after_bind = many.clone();
    bind(&mut skipped_after_bind, Some(&a));
    skipped_after_bind.skip();
    assert_eq!(skipped_after_bind.observed_owner(), Some(a.as_str()));
    let mut foreign_skip = many.clone();
    bind(&mut foreign_skip, Some(b));
    foreign_skip.skip();
    assert_eq!(foreign_skip.observed_owner(), None);
    let mut over_cap = many.clone();
    for _ in 0..10 {
        over_cap.skip();
    }
    assert_eq!(over_cap.observed_owner(), None);
    let mut answered_unbound = many;
    answered_unbound.record(Some((1.0, 3.0)), 2.0);
    assert_eq!(answered_unbound.observed_owner(), None);
}

/// Closed-form front-door effect of the 0 -> 1 contrast for binary `t`, `m` (columns 0, 2) and
/// outcome `y` (column 1), by plug-in counting:
/// `sum_m P(m | t = a) sum_t' P(t') E[y | t', m]`, then the difference of the two arms.
fn frontdoor_saturated_effect(data: &TabularData) -> f64 {
    let column = |id: usize| -> Vec<f64> {
        match &data.storage().columns()[id] {
            antecedent_data::OwnedColumn::Float64(c) => c.values.to_vec(),
            other => panic!("unexpected column {other:?}"),
        }
    };
    let (t, y, m) = (column(0), column(1), column(2));
    let n = t.len() as f64;
    let count = |tv: f64, mv: Option<f64>| {
        (0..t.len()).filter(|&i| t[i] == tv && mv.is_none_or(|v| m[i] == v)).count() as f64
    };
    let mean_y = |tv: f64, mv: f64| {
        let rows: Vec<usize> = (0..t.len()).filter(|&i| t[i] == tv && m[i] == mv).collect();
        rows.iter().map(|&i| y[i]).sum::<f64>() / rows.len() as f64
    };
    let value = |arm: f64| -> f64 {
        [0.0, 1.0]
            .iter()
            .map(|&mv| {
                let p_m = count(arm, Some(mv)) / count(arm, None);
                let inner: f64 =
                    [0.0, 1.0].iter().map(|&tp| count(tp, None) / n * mean_y(tp, mv)).sum();
                p_m * inner
            })
            .sum()
    };
    value(1.0) - value(0.0)
}

fn assert_owned_static_construction(
    study: &Study,
    result: &StudyResult,
    owner: &str,
    accepted: bool,
) {
    let reported = constructions(&study.inspect().unwrap(), result);
    assert!(
        reported.iter().any(|(key, scope, _)| {
            key.query == "AverageEffect"
                && key.graph_class == "Dag"
                && key.structure == (if accepted { "accepted" } else { "fixed" })
                && key.inference == "Frequentist"
                && key.estimator == owner
                && key.interval_method == "analytic_se"
                && key.dependence == "iid"
                && scope.row_count == u64::try_from(N).unwrap()
        }),
        "missing actual scientific owner {owner}: {reported:?}"
    );
    assert!(result.estimate().as_effect().unwrap().ate.is_finite());
    assert!(
        result.estimate().as_effect().unwrap().se_analytic().is_finite()
            && result.estimate().as_effect().unwrap().se_analytic() > 0.0
    );
}

#[test]
fn checked_score_learner_calibration_owners_execute_all_static_coordinates() {
    let (data, _) = backdoor_data(7);
    let context = ExecutionContext::for_tests(82_019);
    for (owner, spec) in [
        ("dml", antecedent::EstimatorSpec::from(antecedent_estimate::DmlAte::new())),
        ("dr.learner", antecedent::EstimatorSpec::from(antecedent_estimate::DrLearner::new())),
        (
            "causal.forest",
            antecedent::EstimatorSpec::from(
                antecedent_estimate::CausalForest::new().with_n_trees(40),
            ),
        ),
    ] {
        for accepted in [false, true] {
            for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
                let builder = if accepted {
                    Study::tabular(data.clone())
                        .graph(antecedent::AcceptedGraph::from(backdoor_dag()))
                } else {
                    Study::tabular(data.clone()).graph(backdoor_dag())
                };
                let study = builder
                    .query(ate_query())
                    .estimator(spec.clone())
                    .refute(suite)
                    .build()
                    .unwrap();
                let result = study.run(&context).unwrap();
                assert_owned_static_construction(&study, &result, owner, accepted);
                let prepared = study.prepare(&context).unwrap();
                let replay = prepared.estimate(&data, &context).unwrap();
                let contract = prepared.contract_for_result(&replay).unwrap();
                let expected_validation = match suite {
                    RefuteSuite::None => "none",
                    RefuteSuite::Cheap => "cheap",
                    RefuteSuite::Full => "full",
                    RefuteSuite::PlaceboAndRcc => {
                        unreachable!("this fixture only runs these suites")
                    }
                };
                let reported = constructions(&contract, &replay);
                assert!(
                    reported.iter().any(|(key, _, validation)| key.structure
                        == (if accepted { "accepted" } else { "fixed" })
                        && *validation == expected_validation),
                    "{reported:?}"
                );
                assert_eq!(
                    replay.estimate().as_effect().unwrap().ate.to_bits(),
                    result.estimate().as_effect().unwrap().ate.to_bits()
                );
                assert_eq!(
                    replay.estimate().as_effect().unwrap().se_analytic().to_bits(),
                    result.estimate().as_effect().unwrap().se_analytic().to_bits()
                );
                if suite != RefuteSuite::None {
                    assert!(!result.refutations.is_empty());
                }
            }
        }
    }
}

#[test]
fn checked_frontdoor_functional_calibration_owner_executes_all_static_coordinates() {
    let context = ExecutionContext::for_tests(14);
    for discrete in [false, true] {
        let data = frontdoor_functional_data(14, discrete);
        for accepted in [false, true] {
            for suite in [RefuteSuite::None, RefuteSuite::Cheap, RefuteSuite::Full] {
                let builder = if accepted {
                    Study::tabular(data.clone())
                        .graph(antecedent::AcceptedGraph::from(frontdoor_dag()))
                } else {
                    Study::tabular(data.clone()).graph(frontdoor_dag())
                };
                let study = builder
                    .query(continuous_query())
                    .identifier(IdentifierId::Frontdoor)
                    .estimator(EstimatorId::FrontDoorFunctional)
                    .bootstrap_replicates(0)
                    .refute(suite)
                    .build()
                    .unwrap();
                let result = study.run(&context).unwrap();
                assert_owned_static_construction(&study, &result, "frontdoor.functional", accepted);
                if discrete {
                    let reference = frontdoor_saturated_effect(&data);
                    let ate = result.estimate().as_effect().unwrap().ate;
                    assert!(
                        (ate - reference).abs() < 1e-9,
                        "saturated front-door effect {ate} against plug-in counts {reference}"
                    );
                }
                let prepared = study.prepare(&context).unwrap();
                let replay = prepared.estimate(&data, &context).unwrap();
                let contract = prepared.contract_for_result(&replay).unwrap();
                let expected_validation = match suite {
                    RefuteSuite::None => "none",
                    RefuteSuite::Cheap => "cheap",
                    RefuteSuite::Full => "full",
                    RefuteSuite::PlaceboAndRcc => {
                        unreachable!("this fixture only runs these suites")
                    }
                };
                let reported = constructions(&contract, &replay);
                assert!(
                    reported.iter().any(|(key, _, validation)| key.structure
                        == (if accepted { "accepted" } else { "fixed" })
                        && *validation == expected_validation),
                    "{reported:?}"
                );
                assert_eq!(
                    replay.estimate().as_effect().unwrap().ate.to_bits(),
                    result.estimate().as_effect().unwrap().ate.to_bits()
                );
                assert_eq!(
                    replay.estimate().as_effect().unwrap().se_analytic().to_bits(),
                    result.estimate().as_effect().unwrap().se_analytic().to_bits()
                );
                if suite != RefuteSuite::None {
                    assert!(!result.refutations.is_empty());
                }
            }
        }
    }
}

#[test]
fn point_performance_scores_successes_without_fabricating_intervals() {
    use common::calibration::{CoverageTally, RecordKey, ScopeFacts};

    let key = RecordKey {
        test: "point_performance_scores_successes_without_fabricating_intervals",
        dgp: "point_accuracy_protocol_fixture",
        interval: "none",
    };
    let mut construction = CASES[0].construction();
    construction.interval_method = "none".into();
    let scope = ScopeFacts {
        row_count: 300,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let mut tally = CoverageTally::for_record(key, 0.90);
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tally.record(Some((-1.0, 1.0)), 0.0);
        }))
        .is_err()
    );
    assert_eq!(tally.attempts(), 0);
    tally.bind_validation(&construction, scope, "none");
    tally.record_performance(&1.0_f64, true);
    tally.bind_validation(&construction, scope, "none");
    tally.record_performance(&2.0_f64, false);
    tally.skip();
    assert_eq!(tally.attempts(), 3);
    assert_eq!(tally.covered(), 1);
    assert!(tally.mean_length().is_nan());
    assert!(tally.record_id().unwrap().contains(".none."));
}

#[test]
fn coverage_tally_versions_validation_and_rejects_mixed_replicates() {
    use common::calibration::{CoverageTally, RecordKey, ScopeFacts};
    let case = &CASES[0];
    let key = RecordKey { test: case.test, dgp: "validation_test", interval: case.interval };
    let construction = case.construction();
    let scope = ScopeFacts {
        row_count: 300,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let mut none = CoverageTally::for_record(key, 0.95);
    none.bind_validation(&construction, scope, "none");
    let none_id = none.record_id().unwrap();
    assert!(none_id.contains(".v2_validation_none"));
    let mut graphless = CoverageTally::for_record(key, 0.95);
    graphless.bind_validation(&construction, scope, "not_applicable");
    assert!(graphless.record_id().unwrap().contains(".v2_validation_not_applicable"));
    let mut cheap = CoverageTally::for_record(key, 0.95);
    cheap.bind_validation(&construction, scope, "cheap");
    assert_ne!(none_id, cheap.record_id().unwrap());
    let mut accepted_construction = construction.clone();
    accepted_construction.structure = "accepted".into();
    let mut accepted = CoverageTally::for_record(key, 0.95);
    accepted.bind_validation(&accepted_construction, scope, "none");
    let accepted_id = accepted.record_id().unwrap();
    assert!(accepted_id.contains(".v2_validation_none.v2_structure_accepted"));
    assert_ne!(none_id, accepted_id);
    let mut posterior_construction = construction.clone();
    posterior_construction.structure = "graph_posterior".into();
    let mut posterior = CoverageTally::for_record(key, 0.95);
    posterior.bind_validation(&posterior_construction, scope, "none");
    let posterior_id = posterior.record_id().unwrap();
    assert!(posterior_id.contains(".v2_validation_none.v2_structure_graph_posterior"));
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            none.bind_validation(&construction, scope, "full");
        }))
        .is_err()
    );
    let mut unknown = CoverageTally::for_record(key, 0.95);
    unknown.bind(&construction, scope);
    assert!(unknown.record_id().unwrap().contains(".v2_validation_unknown"));
}
