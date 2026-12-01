//! Engineering tests of the surface `temporal_conditional_effect.rs` covers. `temporal_conditional_effect.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{RefuteSuite, Study};
use antecedent_core::{
    CausalQuery, ExecutionContext, Lag, TemporalEffectQuery, TemporalPolicy, VariableId,
};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};

#[test]
#[allow(
    clippy::needless_range_loop,
    reason = "each step reads t[i - 1] and w[i] alongside the index-dependent signal term"
)]
fn multi_step_sustained_effect_uses_a_named_modifier() {
    let n = 250;
    let mut t = vec![0.0; n];
    let mut w = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        t[i] = match i % 5 {
            0 => -2.0,
            1 => -1.0,
            2 => 0.0,
            3 => 1.0,
            _ => 2.0,
        };
    }
    for i in 2..n {
        let t1 = t[i - 1];
        let t2 = t[i - 2];
        let noise = match i % 4 {
            0 => -1.5,
            1 => -0.5,
            2 => 0.5,
            _ => 1.5,
        };
        w[i] = 0.8 + 0.6 * t1 + noise;
        y[i] = t1 + 0.5 * t2 + 3.0 * t1 * w[i];
    }
    let mean_w = w[2..].iter().sum::<f64>() / (n - 2) as f64;
    let expected = 1.0 + 3.0 * mean_w + 0.5;
    let data = TimeSeriesData::from_f64_columns(
        [("t", t.as_slice()), ("y", y.as_slice()), ("w", w.as_slice())],
        1,
    )
    .unwrap();
    let mut graph = TemporalDag::empty();
    let treatment = VariableId::from_raw(0);
    let outcome = VariableId::from_raw(1);
    let t1 = ensure_lagged(&mut graph, treatment, Lag::from_raw(1)).unwrap();
    let t2 = ensure_lagged(&mut graph, treatment, Lag::from_raw(2)).unwrap();
    let y0 = ensure_lagged(&mut graph, outcome, Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(t1, y0).unwrap();
    graph.insert_directed(t2, y0).unwrap();
    let base = TemporalEffectQuery::sustained(treatment, outcome, 0, 1.0)
        .with_policy(TemporalPolicy::sustained(-2, -1));
    let modified = base.clone().with_effect_modifiers([VariableId::from_raw(2)]);
    let ctx = ExecutionContext::for_tests(11);
    let run = |query: TemporalEffectQuery| {
        let study = Study::series(data.clone())
            .graph(graph.clone())
            .query(CausalQuery::TemporalEffect(query))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap();
        let one_shot = study.run(&ctx).unwrap();
        let retained = study.prepare(&ctx).unwrap().estimate_retained(&ctx).unwrap();
        (one_shot.estimate().as_effect().unwrap().ate, retained.estimate().as_effect().unwrap().ate)
    };
    let (fresh, retained) = run(modified);
    let (plain_fresh, plain_retained) = run(base);
    assert!((fresh - expected).abs() < 1e-8, "fresh {fresh} expected {expected}");
    assert!((retained - expected).abs() < 1e-8, "retained {retained} expected {expected}");
    assert!((fresh - plain_fresh).abs() > 0.5, "fresh {fresh} plain {plain_fresh}");
    assert!((retained - plain_retained).abs() > 0.5, "retained {retained} plain {plain_retained}");
}
