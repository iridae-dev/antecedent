//! Linear unfolded temporal counterfactual, path, nested, and interventional mean.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, CounterfactualQuery, ExecutionContext, Intervention,
    InterventionalDistributionQuery, Lag, NestedCounterfactualQuery, PathSpecificEffectQuery,
    Value, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};

fn series() -> TimeSeriesData {
    let n = 200;
    let mut x = vec![0.0; n];
    let mut m = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 0..n {
        x[t] = ((t as f64) * 0.37).sin();
        if t > 0 {
            let shock = if t % 2 == 0 { 0.3 } else { -0.3 };
            m[t] = 0.5 * x[t - 1] + shock;
            y[t] = 1.5 * x[t - 1] + 4.0 * m[t];
        }
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("m", m.as_slice()), ("y", y.as_slice())],
        1,
    )
    .unwrap()
}

fn graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let m0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, m0).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(m0, y0).unwrap();
    graph
}

fn queries() -> Vec<(&'static str, CausalQuery, f64)> {
    let x = VariableId::from_raw(0);
    let m = VariableId::from_raw(1);
    let y = VariableId::from_raw(2);
    vec![
        (
            "nested",
            CausalQuery::NestedCounterfactual(NestedCounterfactualQuery::new(x, m, y).unwrap()),
            1.5,
        ),
        (
            "path",
            CausalQuery::PathSpecific(PathSpecificEffectQuery::binary(x, y).with_path_nodes([m])),
            2.0,
        ),
        (
            "counterfactual",
            CausalQuery::Counterfactual(
                CounterfactualQuery::new(y, Arc::from([Intervention::set(x, Value::f64(1.0))]))
                    .with_control_level(0.0),
            ),
            3.5,
        ),
        (
            "distribution",
            CausalQuery::Distribution(InterventionalDistributionQuery::new(
                y,
                [Intervention::set(x, Value::f64(1.0))],
            )),
            3.5,
        ),
    ]
}

/// Independent check previously cited by the claim of matrix
/// `Counterfactual/TemporalDag/accepted/Bayesian/none`, matrix
/// `Counterfactual/TemporalDag/accepted/Frequentist/none`, matrix
/// `Counterfactual/TemporalDag/explicit/Bayesian/none`, matrix
/// `Counterfactual/TemporalDag/explicit/Frequentist/none`, matrix
/// `InterventionalDistribution/TemporalDag/accepted/Bayesian/none`, matrix
/// `InterventionalDistribution/TemporalDag/accepted/Frequentist/none` and 10 more; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one mechanism check: the pinned points, the study, and the comparison stay together"
)]
fn temporal_dag_cross_world_points_match_the_linear_mechanism() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_cross_world/expected.json"
    ))
    .unwrap();
    let data = series();
    let graph = graph();
    let ctx = ExecutionContext::for_tests(11);
    let tolerance = pin["tolerance"].as_f64().unwrap();
    for (key, query, _) in queries() {
        let truth = pin[key].as_f64().unwrap();
        for accepted in [false, true] {
            for bayesian in [false, true] {
                let builder = Study::series(data.clone()).query(query.clone());
                let builder = if accepted {
                    builder.graph(AcceptedGraph::from(graph.clone()))
                } else {
                    builder.graph(graph.clone())
                };
                let builder = builder.refute(RefuteSuite::None);
                let builder = if bayesian {
                    builder.inference(InferenceMode::Bayesian(
                        BayesianConfig::conjugate().prior_scale(1_000.0).n_draws(8),
                    ))
                } else {
                    builder
                };
                let study = builder.clone().build().unwrap();
                assert_eq!(
                    study.support_status(),
                    Some(antecedent::support::CellStatus::Supported),
                    "{key}"
                );
                let prepared = study.prepare(&ctx).unwrap();
                drop(builder);
                drop(study);
                let result = prepared.estimate_retained(&ctx).unwrap();
                // The Bayesian unit counterfactual is the posterior of the slope times the
                // contrast; every other cell is the linear unfolded point.
                let posterior_cell = bayesian && key == "counterfactual";
                assert!(
                    (result.estimate().as_effect().unwrap().ate - truth).abs()
                        < if posterior_cell { tolerance.max(0.25) } else { tolerance },
                    "{key} accepted={accepted} bayesian={bayesian} ate={}",
                    result.estimate().as_effect().unwrap().ate
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|d| { d.code.as_ref() == "estimate.temporal.cross_world" })
                );
                // Every Bayesian cell publishes a posterior. A frequentist nested or unit
                // counterfactual resamples only when replicates are requested, so with the
                // omitted default it is point only and carries no interval binding; the
                // path-specific effect and the interventional mean publish their shared
                // circular-block interval.
                assert_eq!(result.posterior.is_some(), bayesian, "{key}");
                let method = result.interval().as_ref().map(|binding| binding.method);
                if bayesian {
                    assert_eq!(method, Some(antecedent_core::IntervalMethod::PosteriorQuantile));
                } else if matches!(key, "nested" | "counterfactual") {
                    assert_eq!(method, None, "{key}");
                } else {
                    assert_eq!(
                        method,
                        Some(antecedent_core::IntervalMethod::CircularBlockSe),
                        "{key}"
                    );
                }
                let plan = &result.logical_plan;
                assert_eq!(
                    plan.estimator.as_deref(),
                    Some(if posterior_cell {
                        "bayesian.temporal.gcomp"
                    } else {
                        "temporal.linear.adjustment"
                    })
                );
                let rule = result
                    .identification
                    .arena
                    .derivation(result.estimand.functional)
                    .map(|meta| meta.rule.to_string());
                assert!(result.estimand.adjustment_set.is_empty(), "{key}");
                match key {
                    "nested" => {
                        assert_eq!(rule.as_deref(), Some("temporal.cross_world.direct_slope"));
                        assert_eq!(result.estimand.method.as_ref(), "temporal_mediation.direct");
                        assert_eq!(result.estimand.mediators.as_ref(), &[VariableId::from_raw(1)]);
                        assert!(matches!(
                            result.identification.arena.node(result.estimand.functional),
                            antecedent_expr::ExprNode::Contrast { .. }
                        ));
                    }
                    "path" => {
                        assert_eq!(
                            rule.as_deref(),
                            Some("temporal.cross_world.mediator_edge_product")
                        );
                        assert_eq!(result.estimand.method.as_ref(), "path_specific.natural");
                        assert_eq!(result.estimand.mediators.as_ref(), &[VariableId::from_raw(1)]);
                        assert!(matches!(
                            result.identification.arena.node(result.estimand.functional),
                            antecedent_expr::ExprNode::Product(_)
                        ));
                    }
                    "counterfactual" | "distribution" => {
                        assert_eq!(rule.as_deref(), Some("backdoor.adjustment"));
                        assert_eq!(result.estimand.method.as_ref(), "temporal.backdoor.unfolded");
                        assert!(result.estimand.mediators.is_empty());
                    }
                    _ => panic!("{key}"),
                }
            }
        }
    }
}
