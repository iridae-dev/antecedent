// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::mechanism_reuse::{admit_retained_mechanism, retain_fitted_mechanism};
use antecedent::query::{CausalQuery, SimulateQuery, SimulationTarget};
use antecedent::{BatchStudy, CompiledExecution, EstimatorId, RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{Dag, DenseNodeId};

fn main() {
    let ctx = ExecutionContext::for_tests(7);
    let n = 10000;
    let x: Vec<_> = (0..n).map(|i| (i % 2) as f64).collect();
    let y: Vec<_> = (0..n).map(|i| 2. * x[i] + (i as f64).sin()).collect();
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let t = VariableId::from_raw(0);
    let o = VariableId::from_raw(1);
    let batch = BatchStudy::new(data.clone(), graph.clone())
        .estimator(EstimatorId::LinearAdjustmentAte)
        .bootstrap_replicates(0)
        .refute(RefuteSuite::None)
        .prepare(&[AverageEffectQuery::binary_ate(t, o)], &ctx)
        .unwrap();
    let run = || batch.execute_retained(&ctx).unwrap();
    let out = run();
    println!(
        "{} {}",
        out.results()[0].estimate().as_effect().unwrap().ate.to_bits(),
        serde_json::to_string(out.prepared().data_diagnostics()[0].unwrap()).unwrap()
    );
    let model = |active| {
        Study::tabular(data.clone())
            .graph(graph.clone())
            .query(CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::UnitEffects {
                treatment: t,
                outcome: o,
                active,
                control: 0.0,
            })))
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
    };
    let source = model(1.0).prepare(&ctx).unwrap();
    let fit = retain_fitted_mechanism(&source).unwrap();
    let simulate = || {
        let q = admit_retained_mechanism(&fit, &model(2.0), &ctx).unwrap();
        CompiledExecution::run(&q, &ctx).unwrap()
    };
    let sim = simulate();
    println!(
        "{} {:?}",
        serde_json::to_string(sim.prepared().data_diagnostics().unwrap()).unwrap(),
        sim.result().estimate()
    );
    for name in ["batch", "simulation"] {
        let start = std::time::Instant::now();
        for _ in 0..5 {
            if name == "batch" {
                std::hint::black_box(run());
            } else {
                std::hint::black_box(simulate());
            }
        }
        eprintln!("{name},{}", start.elapsed().as_micros());
    }
}
