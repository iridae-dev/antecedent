//! Engineering tests of the surface `temporal_attribution_route_evidence.rs` covers. `temporal_attribution_route_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::{InferenceMode, RefuteSuite, Study};
use antecedent_core::{AnomalyAttributionQuery, CausalQuery, ExecutionContext, Lag, VariableId};
use antecedent_data::TimeSeriesData;
use antecedent_graph::{TemporalDag, ensure_lagged};

fn series(x: &[f64], y: &[f64]) -> TimeSeriesData {
    TimeSeriesData::from_f64_columns([("x", x), ("y", y)], 1).unwrap()
}

fn anomaly_series(outlier: f64) -> TimeSeriesData {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = (0..20).map(|i| if i == 19 { outlier } else { 2.0 * f64::from(i) }).collect();
    series(&x, &y)
}

/// A non-temporal anomaly attribution over a table records no temporal row law in its program.
fn assert_static_anomaly_has_no_temporal_rows(ctx: &ExecutionContext) {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = (0..20).map(|i| if i == 19 { 200.0 } else { 2.0 * f64::from(i) }).collect();
    let table =
        antecedent_data::TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())])
            .unwrap();
    let mut static_graph = antecedent_graph::Dag::with_variables(2);
    static_graph
        .insert_directed(
            antecedent_graph::DenseNodeId::from_raw(0),
            antecedent_graph::DenseNodeId::from_raw(1),
        )
        .unwrap();
    let static_study = Study::tabular(table.clone())
        .graph(static_graph)
        .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        )))
        .inference(InferenceMode::Frequentist)
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let static_prepared = static_study.prepare(ctx).unwrap();
    let static_result = static_prepared.estimate(&table, ctx).unwrap();
    let bytes =
        static_prepared.encode_contracted_result(&static_result, "static-anomaly", ctx).unwrap();
    let (artifact, _, _) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
    let contract = antecedent_io::decode_analysis_result_contract(&artifact).unwrap().unwrap();
    let program = contract.program.as_ref().unwrap();
    assert_eq!(program.temporal_attribution_rows, None);
    assert_eq!(
        *antecedent_io::program_digest(program).unwrap().as_bytes(),
        contract.identities.program
    );
}

#[test]
fn temporal_anomaly_rows_use_original_ticks_after_a_two_tick_prefix() {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let ctx = ExecutionContext::for_tests(13);
            let data = anomaly_series(200.0);
            let mut graph = TemporalDag::empty();
            let parent =
                ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(2)).unwrap();
            let outcome =
                ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
            graph.insert_directed(parent, outcome).unwrap();
            let study = |rows: Vec<usize>| {
                Study::series(data.clone())
                    .graph(graph.clone())
                    .query(CausalQuery::AnomalyAttribution(
                        AnomalyAttributionQuery::new([VariableId::from_raw(1)], 100)
                            .with_unit_rows(rows),
                    ))
                    .inference(InferenceMode::Frequentist)
                    .refute(RefuteSuite::None)
                    .build()
                    .unwrap()
            };
            // Of source ticks 0..20, only 2..20 have a complete two-lag history.
            let requested = vec![2, 7, 19];
            let prepared = study(requested.clone()).prepare(&ctx).unwrap();
            let result = prepared.estimate_series(&data, &ctx).unwrap();
            let bytes = prepared
                .encode_contracted_result(&result, "temporal-complete-window", &ctx)
                .unwrap();
            let (artifact, _, _) = antecedent_io::decode_analysis_result_artifact(&bytes).unwrap();
            let contract =
                antecedent_io::decode_analysis_result_contract(&artifact).unwrap().unwrap();
            let program = contract.program.as_ref().unwrap();
            assert_eq!(
                program.temporal_attribution_rows,
                Some(
                    antecedent_io::TemporalAttributionRowsWire::CompleteObservedDerivedRunBlocksV2
                )
            );
            assert_eq!(
                *antecedent_io::program_digest(program).unwrap().as_bytes(),
                contract.identities.program
            );
            let held =
                result.retained_admitted_bytes().expect("mapped row identity retains admission");
            assert!(held > 0);
            let result_clone = result.clone();
            assert_eq!(result_clone.retained_admitted_bytes(), Some(held));
            let score = result
                .anomaly()
                .unwrap()
                .iter()
                .find(|score| score.target == VariableId::from_raw(1))
                .unwrap();
            assert_eq!(score.rows.as_ref(), requested.as_slice());
            assert_eq!(score.scores.len(), requested.len());
            assert!(score.scores.iter().all(|value| value.is_finite()));

            // A non-temporal attribution never advertises the temporal row law.
            assert_static_anomaly_has_no_temporal_rows(&ctx);

            // Tick 1 exists in the source, but has no complete two-step history.
            let weighted = data.with_weights(vec![1.0; 20].into()).unwrap();
            let weighted_result = Study::series(weighted)
                .graph(graph.clone())
                .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
                    [VariableId::from_raw(1)],
                    100,
                )))
                .inference(InferenceMode::Frequentist)
                .refute(RefuteSuite::None)
                .build()
                .and_then(|study| study.run(&ctx));
            assert!(weighted_result.is_err());
            let error = study(vec![1, 7]).run(&ctx).unwrap_err();
            assert!(matches!(&error, antecedent::CausalError::Compile { .. }), "{error}");
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn temporal_rollout_reads_original_tail_when_complete_window_is_shorter_than_history() {
    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            use antecedent::analysis::structure_route::SimulationOutcome;
            use antecedent_core::{InterventionSequence, SimulateQuery, SimulationTarget};

            // n = 31, history = 16, so the fitting window has only 15 rows. The
            // first rollout step still needs source tick 31 - 16 = 15.
            let x: Vec<f64> = (0..31).map(|i| (f64::from(i) * 0.37).sin()).collect();
            let y: Vec<f64> = (0_usize..31)
                .map(|i| 0.8 * x[i.saturating_sub(16)] + (i as f64 * 1.13).sin() * 0.1)
                .collect();
            let data = series(&x, &y);
            let mut graph = TemporalDag::empty();
            let lagged =
                ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(16)).unwrap();
            let outcome =
                ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
            graph.insert_directed(lagged, outcome).unwrap();
            let query =
                CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::TemporalRollout {
                    schedule: InterventionSequence::new(Vec::new()),
                    n_rows: 1,
                    n_steps: 1,
                    window: 16,
                    history: Arc::from([]),
                    seed: 9,
                }));
            let ctx = ExecutionContext::for_tests(13);
            let study = Study::series(data.clone())
                .graph(graph)
                .query(query)
                .inference(InferenceMode::Frequentist)
                .refute(RefuteSuite::None)
                .build()
                .unwrap();
            let result = study.prepare(&ctx).unwrap().estimate_series(&data, &ctx).unwrap();
            let SimulationOutcome::Temporal(path) = &result.simulation().unwrap().outcome else {
                panic!("temporal rollout expected");
            };
            assert_eq!(path.n_rows, 1);
            assert_eq!(path.steps.len(), 1);
            // The unfolded order has x,y at time 0, then x,y at the oldest lag.
            // Its x(t-16) assignment must read the observed x at original tick 15.
            assert_eq!(path.column(0, 2).unwrap(), &[x[15]]);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn temporal_rollout_keeps_live_callback_bound_to_its_compiled_owner() {
    use antecedent::analysis::structure_route::SimulationOutcome;
    use antecedent_core::{
        BatchCallback, CallbackError, CallbackImplementation, CallbackOutput, CallbackSpec,
        Intervention, InterventionSequence, SequencedIntervention, SimulateQuery, SimulationTarget,
        TemporalPolicy, ValueExpr,
    };

    #[derive(Debug)]
    struct ConstantCallback {
        spec: CallbackSpec,
        value: f64,
    }
    impl BatchCallback for ConstantCallback {
        fn spec(&self) -> &CallbackSpec {
            &self.spec
        }
        fn call(&self, _inputs: &[&[f64]], out: &mut [f64]) -> Result<(), CallbackError> {
            out.fill(self.value);
            Ok(())
        }
    }

    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let x: Vec<f64> = (0..40).map(|i| (f64::from(i) * 0.37).sin()).collect();
            let y: Vec<f64> = (0_usize..40)
                .map(|i| 0.8 * x[i.saturating_sub(1)] + (i as f64 * 1.13).sin() * 0.1)
                .collect();
            let data = series(&x, &y);
            let mut graph = TemporalDag::empty();
            let lagged =
                ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
            let outcome =
                ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
            graph.insert_directed(lagged, outcome).unwrap();
            let spec = CallbackSpec {
                name: "temporal-policy".into(),
                inputs: Arc::from([]),
                output: CallbackOutput::Real,
                dependencies: Arc::from([]),
                implementation: CallbackImplementation::Runtime,
            };
            let study = |value| {
                let callback: Arc<dyn BatchCallback> =
                    Arc::new(ConstantCallback { spec: spec.clone(), value });
                let action = Intervention::assign(
                    VariableId::from_raw(0),
                    ValueExpr::callback(callback, Arc::<[ValueExpr]>::from([])),
                );
                let schedule = InterventionSequence::new([SequencedIntervention::new(
                    action,
                    TemporalPolicy::pulse(0),
                )]);
                let query =
                    CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::TemporalRollout {
                        schedule,
                        n_rows: 1,
                        n_steps: 1,
                        window: 1,
                        history: Arc::from([]),
                        seed: 9,
                    }));
                Study::series(data.clone())
                    .graph(graph.clone())
                    .query(query)
                    .inference(InferenceMode::Frequentist)
                    .refute(RefuteSuite::None)
                    .build()
                    .unwrap()
            };
            let first = study(2.0);
            let other = study(3.0);
            let ctx = ExecutionContext::for_tests(13);
            let plan = first.compile(&ctx).unwrap();
            assert!(
                other.execute(&plan, &ctx).is_err(),
                "a distinct live callback cannot use this plan"
            );
            let result = first.execute(&plan, &ctx).unwrap();
            let SimulationOutcome::Temporal(path) = &result.simulation().unwrap().outcome else {
                panic!("temporal rollout expected")
            };
            assert_eq!(path.column(0, 0).unwrap(), &[2.0]);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test compares three rollout inputs against the same fitted model"
)]
fn temporal_rollout_uses_a_supplied_history_instead_of_the_fitted_tail() {
    use antecedent::analysis::structure_route::SimulationOutcome;
    use antecedent_core::{Intervention, SequencedIntervention, TemporalPolicy, Value};
    use antecedent_core::{InterventionSequence, SimulateQuery, SimulationTarget};

    antecedent::support::caller_thread()
        .stack_size(16 * 1024 * 1024)
        .spawn(|| {
            let x: Vec<f64> = (0..40).map(|i| (f64::from(i) * 0.37).sin()).collect();
            let y: Vec<f64> = (0_usize..40)
                .map(|i| 0.8 * x[i.saturating_sub(1)] + (i as f64 * 1.13).sin() * 0.1)
                .collect();
            let data = series(&x, &y);
            let mut graph = TemporalDag::empty();
            let lagged =
                ensure_lagged(&mut graph, VariableId::from_raw(0), Lag::from_raw(1)).unwrap();
            let outcome =
                ensure_lagged(&mut graph, VariableId::from_raw(1), Lag::CONTEMPORANEOUS).unwrap();
            graph.insert_directed(lagged, outcome).unwrap();
            let ctx = ExecutionContext::for_tests(13);
            let run = |history: Arc<[f64]>| {
                let query =
                    CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::TemporalRollout {
                        schedule: InterventionSequence::new(Vec::new()),
                        n_rows: 1,
                        n_steps: 1,
                        window: 1,
                        history,
                        seed: 9,
                    }));
                Study::series(data.clone())
                    .graph(graph.clone())
                    .query(query)
                    .inference(InferenceMode::Frequentist)
                    .refute(RefuteSuite::None)
                    .build()
                    .unwrap()
                    .prepare(&ctx)
                    .unwrap()
                    .estimate_series(&data, &ctx)
                    .unwrap()
            };
            let fitted = run(Arc::from([]));
            let SimulationOutcome::Temporal(path) = &fitted.simulation().unwrap().outcome else {
                panic!("temporal rollout expected");
            };
            let mut supplied = vec![0.0; path.n_nodes];
            supplied[0] = 7.0;
            let from_history = run(Arc::from(supplied.clone()));
            let SimulationOutcome::Temporal(path) = &from_history.simulation().unwrap().outcome
            else {
                panic!("temporal rollout expected");
            };
            assert_eq!(path.column(0, 2).unwrap(), &[7.0]);
            let SimulationOutcome::Temporal(rolled) = &from_history.simulation().unwrap().outcome
            else {
                panic!("temporal rollout expected");
            };
            let law = antecedent::analysis::structure_route::declared_temporal_law(rolled, None)
                .expect("a declared rollout law");
            assert_eq!(law.law().as_draws().unwrap().values()[2].to_bits(), 7.0_f64.to_bits());
            assert!(
                law.declaration().coordinates().column(2).unwrap().quantity().regime.is_observed()
            );
            assert_eq!(law.declaration().reading().kind().name(), "observational");

            let schedule =
                antecedent_core::InterventionSequence::new([SequencedIntervention::new(
                    Intervention::set(VariableId::from_raw(0), Value::f64(1.0)),
                    TemporalPolicy::sustained(0, 0),
                )]);
            let scheduled = {
                let query =
                    CausalQuery::Simulate(SimulateQuery::new(SimulationTarget::TemporalRollout {
                        schedule: schedule.clone(),
                        n_rows: 1,
                        n_steps: 1,
                        window: 1,
                        history: Arc::from(supplied),
                        seed: 9,
                    }));
                Study::series(data.clone())
                    .graph(graph.clone())
                    .query(query)
                    .inference(InferenceMode::Frequentist)
                    .refute(RefuteSuite::None)
                    .build()
                    .unwrap()
                    .prepare(&ctx)
                    .unwrap()
                    .estimate_series(&data, &ctx)
                    .unwrap()
            };
            let SimulationOutcome::Temporal(rolled) = &scheduled.simulation().unwrap().outcome
            else {
                panic!("temporal rollout expected");
            };
            let scheduled_law = antecedent::analysis::structure_route::declared_temporal_law(
                rolled,
                Some(&schedule),
            )
            .unwrap();
            assert!(
                scheduled_law
                    .declaration()
                    .coordinates()
                    .column(0)
                    .unwrap()
                    .quantity()
                    .regime
                    .schedule()
                    .is_some()
            );
            assert_eq!(scheduled_law.declaration().reading().kind().name(), "interventional");
        })
        .unwrap()
        .join()
        .unwrap();
}
