//! A declared interval construction is published by the study that runs the estimator.
//!
//! The study route returns the endpoints of the direct construction the estimator forms, the
//! published uncertainty names the construction and its statement, and an estimator that does
//! not form the declared construction refuses.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "the deprecated direct construction is the path under comparison")]

use antecedent::{PublishedScalarUncertainty, RefuteSuite, Study};
use antecedent_core::{
    AssumptionSet, AverageEffectQuery, ExecutionContext, StreamDomain, VariableId,
};
use antecedent_data::TabularData;
use antecedent_estimate::{
    AipwAte, AipwWorkspace, DmlAte, IntervalConstruction, PropensityWeighting,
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
