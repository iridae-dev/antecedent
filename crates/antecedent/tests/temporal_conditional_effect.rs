//! One-modifier temporal conditional pulse and sustained effects.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{AcceptedGraph, BayesianConfig, InferenceMode, RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, Lag, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};

fn series() -> TimeSeriesData {
    let n = 80;
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut y = vec![0.0; n];
    for t in 0..n {
        x[t] = ((t as f64) * 0.37).sin();
        w[t] = if t % 2 == 0 { 0.0 } else { 1.0 };
        if t > 0 {
            y[t] = 1.5 * x[t - 1] + 0.2 * w[t] + 0.8 * x[t - 1] * w[t];
        }
    }
    TimeSeriesData::from_f64_columns(
        [("x", x.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap()
}

fn graph() -> TemporalDag {
    let mut graph = TemporalDag::empty();
    let x1 = ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
    let y0 = ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
    let w0 = ensure_lagged(&mut graph, VariableId::from_raw(2), Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(x1, y0).unwrap();
    graph.insert_directed(w0, y0).unwrap();
    graph
}

fn query(sustained: bool) -> TemporalEffectQuery {
    let base = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_horizon_steps(1)
        .with_max_history_lag(Some(1))
        .with_effect_modifiers([VariableId::from_raw(2)]);
    if sustained {
        base.with_policy(TemporalPolicy::sustained(-1, -1))
    } else {
        base.with_policy(TemporalPolicy::pulse(-1))
    }
}

/// Independent check previously cited by the claim of matrix
/// `TemporalConditionalPulse/TemporalDag/accepted/Bayesian/none`, matrix
/// `TemporalConditionalPulse/TemporalDag/accepted/Frequentist/none`, matrix
/// `TemporalConditionalPulse/TemporalDag/explicit/Bayesian/none`, matrix
/// `TemporalConditionalPulse/TemporalDag/explicit/Frequentist/none`, matrix
/// `TemporalConditionalSustained/TemporalDag/accepted/Bayesian/none`, matrix
/// `TemporalConditionalSustained/TemporalDag/accepted/Frequentist/none` and 2 more; kept a
/// scientific row after the per-unit citation fields were removed.
#[test]
fn temporal_dag_conditional_pulse_and_sustained_publish_the_marginal_point() {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/temporal_conditional/expected.json"
    ))
    .unwrap();
    let data = series();
    let graph = graph();
    let ctx = ExecutionContext::for_tests(11);
    // The structural population value is pinned at 1.9; the finite series weights the modifier by
    // its sample mean over the rows the regression uses (t >= 1), 1.5 + 0.8 * 40 / 79.
    assert!((pin["marginal_effect"].as_f64().unwrap() - 1.9).abs() < 1e-12);
    let truth = 1.5 + 0.8 * 40.0 / 79.0;
    for sustained in [false, true] {
        for accepted in [false, true] {
            for bayesian in [false, true] {
                let builder = Study::series(data.clone())
                    .query(CausalQuery::TemporalEffect(query(sustained)));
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
                    Some(antecedent::support::CellStatus::Supported)
                );
                let prepared = study.prepare(&ctx).unwrap();
                drop(builder);
                drop(study);
                let result = prepared.estimate_retained(&ctx).unwrap();
                assert!(
                    (result.estimate().as_effect().unwrap().ate - truth).abs()
                        < if bayesian { 5e-3 } else { 1e-8 },
                    "sustained={sustained} accepted={accepted} bayesian={bayesian} ate={}",
                    result.estimate().as_effect().unwrap().ate
                );
                if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
                    antecedent::evidence_unit!("matrix", &unit.record_id());
                }
                let plan = &result.logical_plan;
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|d| { d.code.as_ref() == "estimate.temporal.conditional_marginal" }),
                    "ate={} diagnostics={:?}",
                    result.estimate().as_effect().unwrap().ate,
                    result.diagnostics.iter().map(|d| d.code.as_ref()).collect::<Vec<_>>()
                );
                // Bayesian: the tempered slope posterior's credible interval. Frequentist:
                // the shared circular-block interval, withheld when this exact-fit fixture
                // leaves the replicates without spread.
                assert_eq!(result.posterior.is_some(), bayesian);
                let method = result.interval().as_ref().map(|binding| binding.method);
                if bayesian {
                    assert_eq!(method, Some(antecedent_core::IntervalMethod::PosteriorQuantile));
                } else {
                    assert!(
                        matches!(
                            method,
                            Some(
                                antecedent_core::IntervalMethod::CircularBlockSe
                                    | antecedent_core::IntervalMethod::None
                            )
                        ),
                        "{method:?}"
                    );
                }
                assert_eq!(plan.estimator.as_deref(), Some("temporal.linear.adjustment"));
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|d| { d.code.as_ref() == "estimate.temporal.conditional_marginal" })
                );
            }
        }
    }
}
