//! A declared interval construction is published by the study that runs the estimator.
//!
//! The study route returns the endpoints of the direct construction the estimator forms, the
//! published uncertainty names the construction and its statement, and an estimator that does
//! not form the declared construction refuses.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the deprecated direct construction is the path under comparison")]

use antecedent::{PublishedScalarUncertainty, RefuteSuite, Study};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, ExecutionContext, StreamDomain, TargetPopulation, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::{
    AipwAte, AipwWorkspace, CateProfile, DmlAte, DrLearner, IntervalConstruction,
    PropensityEstimationWorkspace, PropensityWeighting,
};
use antecedent_expr::{ExprId, IdentifiedEstimand};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_kernels::{sigmoid, standard_normal};
use std::sync::Arc;

const T: VariableId = VariableId::from_raw(0);
const Y: VariableId = VariableId::from_raw(1);
const Z: VariableId = VariableId::from_raw(2);

fn data(n: usize) -> TabularData {
    let mut rng = ExecutionContext::for_tests(5).rng.stream_for(StreamDomain::Test, 0x77);
    let (mut t, mut y, mut z) = (vec![], vec![], vec![]);
    for _ in 0..n {
        let zi = standard_normal(&mut rng);
        let ti = f64::from(rng.next_f64() < sigmoid(0.8 * zi));
        y.push(0.5 * zi + ti + 0.6 * standard_normal(&mut rng));
        t.push(ti);
        z.push(zi);
    }
    TabularData::from_f64_columns([("t", t.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())])
        .unwrap()
}

fn dag() -> Dag {
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    graph
}

fn estimand() -> IdentifiedEstimand {
    IdentifiedEstimand::backdoor("backdoor.adjustment", Arc::from([Z]), ExprId::from_raw(0))
}

#[test]
fn the_study_publishes_the_construction_the_direct_estimator_forms() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1);
    let estimator = AipwAte::new().with_bootstrap_replicates(0);
    let prepared = estimator.prepare(&data, &estimand(), &query).unwrap();
    let direct = estimator
        .population_linear_interval(
            &prepared,
            &mut AipwWorkspace::default(),
            &ctx,
            AssumptionSet::new(),
            0.95,
        )
        .unwrap();
    let declared = estimator.with_interval_construction(IntervalConstruction::PopulationLinear);
    let study = Study::tabular(data.clone())
        .graph(dag())
        .query(query)
        .estimator(declared)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
    let effect = result.estimate().as_effect().unwrap();
    let published = PublishedScalarUncertainty::select(effect);
    assert_eq!(published.construction, Some(IntervalConstruction::PopulationLinear));
    assert!(published.statement().is_some_and(|text| text.contains("arm-linear")));
    let (lower, upper) = published.interval(effect).unwrap();
    assert!((lower - direct.lower).abs() < 1e-9, "{lower} {}", direct.lower);
    assert!((upper - direct.upper).abs() < 1e-9, "{upper} {}", direct.upper);
}

#[test]
fn an_estimator_refuses_a_construction_it_does_not_form() {
    let data = data(200);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1);
    let refused_specs: [antecedent::EstimatorSpec; 2] = [
        DmlAte::new().with_interval_construction(IntervalConstruction::PopulationScore).into(),
        PropensityWeighting::new()
            .with_bootstrap_replicates(0)
            .with_interval_construction(IntervalConstruction::PopulationLinear)
            .into(),
    ];
    for refused in refused_specs {
        let study = Study::tabular(data.clone())
            .graph(dag())
            .query(query.clone())
            .estimator(refused)
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let outcome = study.prepare(&ctx).and_then(|prepared| prepared.estimate(&data, &ctx));
        assert!(outcome.is_err());
    }
}

/// The interval, its level and the pointwise rows a study publishes for `estimator`.
struct Published {
    lower: f64,
    upper: f64,
    level: f64,
    pointwise: Option<Vec<antecedent_estimate::PointwiseCateEstimate>>,
}

fn publish(
    data: &TabularData,
    estimator: impl Into<antecedent::EstimatorSpec>,
    query: AverageEffectQuery,
) -> Published {
    let ctx = ExecutionContext::for_tests(1);
    let study = Study::tabular(data.clone())
        .graph(dag())
        .query(query)
        .estimator(estimator)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let result = study.prepare(&ctx).unwrap().estimate(data, &ctx).unwrap();
    let effect = result.estimate().as_effect().unwrap();
    let declared = effect.uncertainty.declared_interval.expect("a declared interval");
    Published {
        lower: declared.lower,
        upper: declared.upper,
        level: declared.level,
        pointwise: effect.heterogeneity.pointwise.as_ref().map(|rows| rows.to_vec()),
    }
}

fn assert_same_interval(published: &Published, lower: f64, upper: f64, level: f64) {
    assert_eq!(published.lower.to_bits(), lower.to_bits(), "{} {lower}", published.lower);
    assert_eq!(published.upper.to_bits(), upper.to_bits(), "{} {upper}", published.upper);
    assert_eq!(published.level.to_bits(), level.to_bits());
}

fn width(published: &Published) -> f64 {
    published.upper - published.lower
}

#[test]
fn the_atc_construction_equals_the_direct_control_population_interval() {
    let data = data(300);
    let query =
        AverageEffectQuery::binary_ate(T, Y).with_target_population(TargetPopulation::Untreated);
    let ctx = ExecutionContext::for_tests(1);
    let estimator = AipwAte::new().with_bootstrap_replicates(0);
    let prepared = estimator.prepare(&data, &estimand(), &query).unwrap();
    let direct = estimator
        .population_linear_atc_interval(
            &prepared,
            &mut AipwWorkspace::default(),
            &ctx,
            AssumptionSet::new(),
            0.95,
        )
        .unwrap();
    let declared = estimator.with_interval_construction(IntervalConstruction::PopulationLinearAtc);
    let published = publish(&data, declared, query);
    assert_same_interval(&published, direct.lower, direct.upper, direct.level);
}

#[test]
fn the_dml_construction_equals_the_direct_population_interval() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1);
    let estimator = DmlAte::new();
    let prepared = estimator.prepare(&data, &estimand(), &query).unwrap();
    let direct =
        estimator.population_linear_interval(&prepared, &ctx, AssumptionSet::new(), 0.95).unwrap();
    let declared = estimator.with_interval_construction(IntervalConstruction::PopulationLinear);
    assert_same_interval(
        &publish(&data, declared, query),
        direct.lower,
        direct.upper,
        direct.level,
    );
}

#[test]
fn the_dr_learner_construction_equals_the_direct_population_interval() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1);
    let estimator = DrLearner::new();
    let prepared = estimator.prepare(&data, &estimand(), &query).unwrap();
    let direct =
        estimator.population_linear_interval(&prepared, &ctx, AssumptionSet::new(), 0.95).unwrap();
    let declared = estimator.with_interval_construction(IntervalConstruction::PopulationLinear);
    assert_same_interval(
        &publish(&data, declared, query),
        direct.lower,
        direct.upper,
        direct.level,
    );
}

#[test]
fn both_balanced_weighting_constructions_equal_their_direct_intervals() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1);
    let estimator =
        PropensityWeighting::new().with_bootstrap_replicates(0).with_covariate_balance(true);
    let prepared = estimator.prepare(&data, &estimand(), &query).unwrap();
    let score = estimator
        .population_score_interval(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ctx,
            AssumptionSet::new(),
            0.95,
        )
        .unwrap();
    let linear = estimator
        .population_linear_score_interval(
            &prepared,
            &mut PropensityEstimationWorkspace::default(),
            &ctx,
            AssumptionSet::new(),
            0.95,
        )
        .unwrap();
    let declared_score =
        estimator.clone().with_interval_construction(IntervalConstruction::PopulationScore);
    assert_same_interval(
        &publish(&data, declared_score, query.clone()),
        score.lower,
        score.upper,
        score.level,
    );
    let declared_linear =
        estimator.with_interval_construction(IntervalConstruction::PopulationLinearScore);
    assert_same_interval(
        &publish(&data, declared_linear, query),
        linear.lower,
        linear.upper,
        linear.level,
    );
}

#[test]
fn the_pointwise_profiles_equal_the_direct_profile_fit() {
    for level in [0.95, 0.9] {
        pointwise_profiles_equal_the_direct_profile_fit_at(level);
    }
}

fn pointwise_profiles_equal_the_direct_profile_fit_at(level: f64) {
    // A discrete covariate makes every profile an exact design row seen in both arms.
    let mut rng = ExecutionContext::for_tests(9).rng.stream_for(StreamDomain::Test, 0x31);
    let (mut t, mut y, mut z) = (vec![], vec![], vec![]);
    for _ in 0..600 {
        let zi = (rng.next_f64() * 3.0).floor().min(2.0);
        let ti = f64::from(rng.next_f64() < sigmoid(0.5 * zi - 0.2));
        y.push(0.5 * zi + (1.0 + 0.4 * zi) * ti + 0.6 * standard_normal(&mut rng));
        t.push(ti);
        z.push(zi);
    }
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("z", z.as_slice()),
    ])
    .unwrap();
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1);
    let profile = CateProfile { values: Arc::from([1.0]) };
    let learner = DrLearner::new().with_interval_level(level);
    let prepared = learner.prepare(&data, &estimand(), &query).unwrap();
    let (_, direct) = learner
        .fit_pointwise_profiles(
            &prepared,
            std::slice::from_ref(&profile),
            &ctx,
            AssumptionSet::new(),
        )
        .unwrap();
    let declared = learner
        .with_pointwise_profiles(vec![profile])
        .with_interval_construction(IntervalConstruction::PopulationLinear);
    let published = publish(&data, declared, query);
    let rows = published.pointwise.expect("pointwise rows");
    assert_eq!(rows.len(), direct.len());
    assert_eq!(rows[0].estimate.to_bits(), direct[0].estimate.to_bits());
    assert_eq!(rows[0].standard_error.to_bits(), direct[0].standard_error.to_bits());
    assert_eq!(rows[0].lower_95.to_bits(), direct[0].lower_95.to_bits());
    assert_eq!(rows[0].upper_95.to_bits(), direct[0].upper_95.to_bits());
    assert_eq!(rows[0].level.to_bits(), level.to_bits());
    if level.to_bits() != 0.95_f64.to_bits() {
        // The level is the declared one, not the default read back from the profile fit.
        assert_ne!(rows[0].level.to_bits(), 0.95_f64.to_bits());
    }
}

#[test]
fn a_lower_declared_level_publishes_a_narrower_interval() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let at = |level: f64| {
        let declared = AipwAte::new()
            .with_bootstrap_replicates(0)
            .with_interval_construction(IntervalConstruction::PopulationLinear)
            .with_interval_level(level);
        publish(&data, declared, query.clone())
    };
    let (wide, narrow) = (at(0.95), at(0.9));
    assert!((wide.level - 0.95).abs() < 1e-15 && (narrow.level - 0.9).abs() < 1e-15);
    assert!(width(&narrow) < width(&wide), "{} {}", width(&narrow), width(&wide));
    // The level is the one the direct construction takes.
    let ctx = ExecutionContext::for_tests(1);
    let estimator = AipwAte::new().with_bootstrap_replicates(0);
    let prepared = estimator.prepare(&data, &estimand(), &query).unwrap();
    let direct = estimator
        .population_linear_interval(
            &prepared,
            &mut AipwWorkspace::default(),
            &ctx,
            AssumptionSet::new(),
            0.9,
        )
        .unwrap();
    assert_same_interval(&narrow, direct.lower, direct.upper, direct.level);
}

#[test]
fn every_declaring_estimator_honours_its_level() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let widths = |make: &dyn Fn(f64) -> antecedent::EstimatorSpec| {
        (
            width(&publish(&data, make(0.95), query.clone())),
            width(&publish(&data, make(0.8), query.clone())),
        )
    };
    let (wide, narrow) = widths(&|level| {
        DmlAte::new()
            .with_interval_construction(IntervalConstruction::PopulationLinear)
            .with_interval_level(level)
            .into()
    });
    assert!(narrow < wide);
    let (wide, narrow) = widths(&|level| {
        DrLearner::new()
            .with_interval_construction(IntervalConstruction::PopulationLinear)
            .with_interval_level(level)
            .into()
    });
    assert!(narrow < wide);
    let (wide, narrow) = widths(&|level| {
        PropensityWeighting::new()
            .with_bootstrap_replicates(0)
            .with_covariate_balance(true)
            .with_interval_construction(IntervalConstruction::PopulationLinearScore)
            .with_interval_level(level)
            .into()
    });
    assert!(narrow < wide);
}

#[test]
fn an_unusable_declared_level_refuses_whether_or_not_a_construction_is_declared() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    for level in [f64::NAN, 0.0, 1.0, -0.5, f64::INFINITY] {
        assert!(
            AipwAte::new().with_interval_level(level).prepare(&data, &estimand(), &query).is_err(),
            "aipw {level}"
        );
        assert!(
            DmlAte::new().with_interval_level(level).prepare(&data, &estimand(), &query).is_err(),
            "dml {level}"
        );
        assert!(
            DrLearner::new()
                .with_interval_level(level)
                .prepare(&data, &estimand(), &query)
                .is_err(),
            "dr learner {level}"
        );
        assert!(
            PropensityWeighting::new()
                .with_interval_level(level)
                .prepare(&data, &estimand(), &query)
                .is_err(),
            "propensity weighting {level}"
        );
    }
    assert!(AipwAte::new().with_interval_level(0.9).prepare(&data, &estimand(), &query).is_ok());
}

#[test]
fn a_point_only_run_returns_the_same_point_with_and_without_a_declared_construction() {
    let data = data(300);
    let query = AverageEffectQuery::binary_ate(T, Y);
    let ctx = ExecutionContext::for_tests(1).with_point_only();
    let point = |estimator: AipwAte| {
        let study = Study::tabular(data.clone())
            .graph(dag())
            .query(query.clone())
            .estimator(estimator)
            .refute(RefuteSuite::None)
            .build()
            .unwrap();
        let result = study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap();
        result.estimate().as_effect().unwrap().clone()
    };
    let plain = point(AipwAte::new().with_bootstrap_replicates(0));
    let declared = point(
        AipwAte::new()
            .with_bootstrap_replicates(0)
            .with_interval_construction(IntervalConstruction::PopulationLinear),
    );
    assert_eq!(plain.ate.to_bits(), declared.ate.to_bits());
    assert!(declared.uncertainty.declared_interval.is_none());
}
