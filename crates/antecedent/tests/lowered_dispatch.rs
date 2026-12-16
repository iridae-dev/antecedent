//! Dispatch executes only the lowered program `Study::compile` attached.
//!
//! A physical plan compiled from the logical plan alone carries no lowered program
//! and is refused before any route runs. A context already inside a lowered
//! dispatch refuses to compile, prepare or run another study. A one-shot run
//! identifies once: compile reports `identify.compute` when its lowered program
//! retains an identification, and the execution takes that retained product
//! instead of identifying again.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::{Arc, Mutex};

use antecedent::{
    AnomalyAttributionQuery, AverageEffectQuery, CausalQuery, Dag, DenseNodeId,
    RandomizedEffectQuery, RefuteSuite, Study, TemporalDag, TemporalEffectQuery, TemporalPolicy,
};
use antecedent_core::{
    ExecutionContext, Intervention, Lag, ProgressSink, ResponseFunctional, ResponseQuery, Value,
    VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_graph::{Cpdag, TemporalCpdag, ensure_lagged};

#[path = "fixtures_common/mod.rs"]
mod common;

use common::fixtures::{confounded_scm, mixture_graph_posterior};

#[derive(Default)]
struct RecordingProgress(Mutex<Vec<String>>);

impl ProgressSink for RecordingProgress {
    fn report(&self, _fraction: f64, stage: &str) {
        self.0.lock().unwrap().push(stage.to_owned());
    }
}

fn recording_ctx(seed: u64) -> (ExecutionContext, Arc<RecordingProgress>) {
    let sink = Arc::new(RecordingProgress::default());
    let mut ctx = ExecutionContext::for_tests(seed);
    ctx.progress = Some(Arc::clone(&sink) as Arc<dyn ProgressSink>);
    (ctx, sink)
}

fn identify_computations(sink: &RecordingProgress) -> usize {
    sink.0.lock().unwrap().iter().filter(|stage| stage.as_str() == "identify.compute").count()
}

fn static_effect_study() -> Study {
    static_effect_study_with_replicates(0)
}

fn static_effect_study_with_replicates(replicates: u32) -> Study {
    let (data, dag, query) = confounded_scm(128, 41);
    Study::tabular(data)
        .graph(dag)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(replicates)
        .build()
        .unwrap()
}

/// `t -> y` and a binary confounder `z`, with the posterior over the three graphs
/// `mixture_graph_posterior` weighs.
fn mixture_data() -> TabularData {
    let mut treatment = Vec::new();
    let mut outcome = Vec::new();
    let mut confounder = Vec::new();
    for _ in 0..10 {
        for (z, t, count) in [(0.0, 0.0, 6), (0.0, 1.0, 2), (1.0, 0.0, 2), (1.0, 1.0, 6)] {
            for row in 0..count {
                let epsilon = if row % 2 == 0 { -0.2 } else { 0.2 };
                treatment.push(t);
                confounder.push(z);
                outcome.push(2.0 * t + 2.0 * z + epsilon);
            }
        }
    }
    TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", confounder.as_slice()),
    ])
    .unwrap()
}

fn graph_posterior_study() -> Study {
    Study::tabular(mixture_data())
        .graph_posterior(mixture_graph_posterior())
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// The confounded fixture under the equivalence class of its DAG.
fn class_effect_study() -> Study {
    let (data, dag, query) = confounded_scm(128, 43);
    Study::tabular(data)
        .graph(Cpdag::from_dag(&dag))
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// The mean outcome of the confounded fixture under `do(t = 1)`.
fn static_response_study() -> Study {
    let (data, dag, query) = confounded_scm(128, 47);
    let response = ResponseQuery::new(ResponseFunctional::InterventionResponse {
        outcome: query.outcome,
        interventions: [Intervention::set(query.treatment, Value::f64(1.0))].into(),
    });
    Study::tabular(data)
        .graph(dag)
        .query(CausalQuery::Response(response))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// The lagged series of `temporal_effect_study` and its temporal graph.
fn lagged_series() -> (TimeSeriesData, TemporalDag, TemporalEffectQuery) {
    let rows = 96;
    let mut x = vec![0.0; rows];
    let mut y = vec![0.0; rows];
    for t in 0..rows {
        let clock = t as f64;
        x[t] = (0.37 * clock).sin();
        if t > 0 {
            y[t] = 0.8 * x[t - 1] + 0.1 * (1.3 * clock).cos();
        }
    }
    let series =
        TimeSeriesData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())], 1).unwrap();
    let (treatment, outcome) = (VariableId::from_raw(0), VariableId::from_raw(1));
    let mut graph = TemporalDag::empty();
    let lagged = ensure_lagged(&mut graph, treatment, Lag::from_raw(1)).unwrap();
    let current = ensure_lagged(&mut graph, outcome, Lag::CONTEMPORANEOUS).unwrap();
    graph.insert_directed(lagged, current).unwrap();
    let query = TemporalEffectQuery::pulse(treatment, outcome, 1.0)
        .with_policy(TemporalPolicy::pulse(-1))
        .with_horizon_steps(1);
    (series, graph, query)
}

/// `y_t = 0.8 x_{t-1}` plus a small periodic term, under `x_{t-1} -> y_t`.
fn temporal_effect_study() -> Study {
    let (series, graph, query) = lagged_series();
    Study::series(series)
        .graph(graph)
        .temporal_query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// The lagged series under the temporal equivalence class of its graph.
fn temporal_class_study() -> Study {
    let (series, graph, query) = lagged_series();
    Study::series(series)
        .graph(TemporalCpdag::from_temporal_dag(&graph))
        .temporal_query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// `y = 2x` with one outlier, under `x -> y`.
fn structural_study() -> Study {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = (0..20).map(|i| if i == 19 { 200.0 } else { 2.0 * f64::from(i) }).collect();
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            100,
        )))
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
}

/// A Bernoulli-randomized two-arm intention-to-treat effect.
fn design_study() -> Study {
    let n = 200;
    let assignment: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let outcomes: Vec<f64> = (0..n)
        .map(|i| 1.0 + 2.0 * f64::from(u8::from(assignment[i])) + 0.5 * (i as f64 * 0.3).sin())
        .collect();
    let units: Vec<Arc<str>> = (0..n).map(|i| Arc::<str>::from(format!("unit-{i}"))).collect();
    let query = RandomizedEffectQuery::bernoulli_itt(
        VariableId::from_raw(0),
        assignment,
        vec![0.5; n],
        units.clone(),
        units,
        ("control", "treated"),
    );
    let data = TabularData::from_f64_columns([("outcome", outcomes.as_slice())]).unwrap();
    Study::tabular(data).query(query).build().unwrap()
}

#[test]
fn dispatch_refuses_a_plan_without_a_lowered_program() {
    let ctx = ExecutionContext::for_tests(3);
    let study = static_effect_study();
    let plan = study.compile_logical().unwrap().compile_physical(&ctx).unwrap();
    assert!(plan.lowered().is_none(), "the logical plan alone lowers no program");
    let refusal = study.execute(&plan, &ctx).unwrap_err();
    assert_eq!(refusal.reason_code(), Some("route_not_lowered"), "{refusal}");
    let compiled = study.compile(&ctx).unwrap();
    let lowered = compiled.lowered().expect("compile attaches a lowered program");
    let result = study.execute(&compiled, &ctx).unwrap();
    assert_eq!(result.lowered_program_identity(), Some(lowered.identity()));
}

/// The registered reason code of a result that must be a refusal.
fn refusal_code<T>(result: Result<T, antecedent::CausalError>) -> Option<String> {
    match result {
        Err(error) => error.reason_code().map(str::to_owned),
        Ok(_) => panic!("the call must be refused"),
    }
}

#[test]
fn lowered_dispatch_refuses_public_builder_reentry() {
    let ctx = ExecutionContext::for_tests(3);
    let study = static_effect_study();
    let plan = study.compile(&ctx).unwrap();
    let inside = ctx.enter_lowered_dispatch(plan.lowered().unwrap().identity());
    let compiled = study.compile(&inside).unwrap_err();
    assert_eq!(compiled.reason_code(), Some("public_builder_reentry"), "{compiled}");
    for (what, code) in [
        ("prepare", refusal_code(study.prepare(&inside))),
        ("a one-shot run", refusal_code(study.run(&inside))),
        ("another study's run", refusal_code(graph_posterior_study().run(&inside))),
    ] {
        assert_eq!(code.as_deref(), Some("public_builder_reentry"), "{what} inside a dispatch");
    }
}

#[test]
fn one_shot_run_identifies_once_per_family() {
    // Compile identifies what preparation would and reports `identify.compute` once
    // (single-graph, class, temporal, structural and design products alike; the
    // posterior builders report their own). Every executor then takes the prepared
    // cache, the product the plan retained, or only then a fresh identification,
    // which reports too: a one-shot run that identified twice reports two.
    for (family, study) in vec![
        ("graph posterior", graph_posterior_study()),
        ("static effect", static_effect_study()),
        ("class effect", class_effect_study()),
        ("static response", static_response_study()),
        ("temporal", temporal_effect_study()),
        ("temporal class", temporal_class_study()),
        ("structural", structural_study()),
        ("design", design_study()),
    ]
    .into_boxed_slice()
    {
        let (ctx, sink) = recording_ctx(7);
        let result = study.run(&ctx).unwrap_or_else(|error| panic!("{family}: {error}"));
        assert_eq!(identify_computations(&sink), 1, "{family}: a one-shot run identifies once");
        assert!(result.lowered_program_identity().is_some(), "{family}: the run is lowered");
    }
}

#[test]
fn a_compiled_single_graph_plan_executes_its_retained_identification() {
    // An execution of a compiled plan takes the retained product: compile identifies
    // once and the execution adds no identification. It is not a prepared handle, so
    // the published result is the one a fresh identification produces.
    for (family, study) in [
        ("class effect", class_effect_study()),
        ("structural", structural_study()),
        ("temporal class", temporal_class_study()),
    ] {
        let (ctx, sink) = recording_ctx(13);
        let plan = study.compile(&ctx).unwrap();
        assert!(plan.lowered().unwrap().identification_retained(), "{family}: retained");
        assert_eq!(identify_computations(&sink), 1, "{family}: compile identifies once");
        let reused = study.execute(&plan, &ctx).unwrap();
        assert_eq!(identify_computations(&sink), 1, "{family}: execution reuses the product");
        assert!(
            !reused
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.code.as_ref() == "exec.identify.cached"),
            "{family}: a compiled plan publishes the diagnostics of a fresh identification"
        );
        // A plan compiled for another study keeps nothing it could reuse here.
        let (other_ctx, other_sink) = recording_ctx(13);
        let foreign = static_effect_study().compile(&other_ctx).unwrap();
        let fresh = study.execute(&foreign, &other_ctx);
        assert_eq!(
            refusal_code(fresh).as_deref(),
            Some("route_not_lowered"),
            "{family}: a foreign plan's lowered cell does not match"
        );
        assert_eq!(identify_computations(&other_sink), 1, "{family}: only the foreign compile");
    }
}

#[test]
fn compiled_execution_takes_the_identification_the_program_retained() {
    let study = graph_posterior_study();
    let (ctx, sink) = recording_ctx(11);
    let plan = study.compile(&ctx).unwrap();
    assert!(plan.lowered().unwrap().identification_retained());
    assert_eq!(identify_computations(&sink), 1, "compile identifies every atom once");
    let result = study.execute(&plan, &ctx).unwrap();
    assert_eq!(identify_computations(&sink), 1, "execution installs the retained atoms");
    assert_eq!(result.lowered_program_identity(), plan.lowered_program_identity());
    let cached = |code: &str| code == "exec.identify.cached";
    assert!(
        !result.diagnostics.iter().any(|diagnostic| cached(diagnostic.code.as_ref())),
        "a compiled plan is not a prepared handle; its published diagnostics are unchanged"
    );
}

/// The confounded fixture with the confounder's edges dropped: the same route cell, data
/// schema and query as [`static_effect_study`], under another graph.
fn unconfounded_effect_study() -> Study {
    let (data, _, query) = confounded_scm(128, 41);
    let mut dag = Dag::with_variables(3);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data)
        .graph(dag)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

#[test]
fn a_plan_compiled_for_another_study_of_the_same_cell_is_refused() {
    let (ctx, sink) = recording_ctx(17);
    let own = static_effect_study();
    let other = unconfounded_effect_study();
    let own_plan = own.compile(&ctx).unwrap();
    let other_plan = other.compile(&ctx).unwrap();
    assert_eq!(
        own_plan.lowered().unwrap().route(),
        other_plan.lowered().unwrap().route(),
        "both studies execute in one route cell"
    );
    assert_ne!(own_plan.lowered_program_identity(), other_plan.lowered_program_identity());
    let identified = identify_computations(&sink);
    assert_eq!(
        refusal_code(own.execute(&other_plan, &ctx)).as_deref(),
        Some("route_not_lowered"),
        "a plan compiled for a different study"
    );
    assert_eq!(refusal_code(other.execute(&own_plan, &ctx)).as_deref(), Some("route_not_lowered"));
    assert_eq!(identify_computations(&sink), identified, "the refusal precedes any execution");
    // Each study still executes its own plan and stamps its own program.
    let result = own.execute(&own_plan, &ctx).unwrap();
    assert_eq!(result.lowered_program_identity(), own_plan.lowered_program_identity());
}

#[test]
fn a_plan_compiled_for_other_resampling_is_refused_before_execution() {
    let (ctx, sink) = recording_ctx(17);
    let source = static_effect_study();
    let changed = static_effect_study_with_replicates(4);
    let plan = source.compile(&ctx).unwrap();
    let identified = identify_computations(&sink);
    assert_eq!(refusal_code(changed.execute(&plan, &ctx)).as_deref(), Some("route_not_lowered"));
    assert_eq!(identify_computations(&sink), identified);
    source.execute(&plan, &ctx).unwrap();
}

#[test]
fn compiled_dispatch_checks_each_scientific_binding_before_execution() {
    let (data, dag, query) = confounded_scm(128, 41);
    let static_study = |query| {
        Study::tabular(data.clone())
            .graph(dag.clone())
            .query(query)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
    };
    let (ctx, sink) = recording_ctx(17);
    let plan = static_study(query.clone()).compile(&ctx).unwrap();
    let controls = sink.0.lock().unwrap().clone();
    let mut reversed = query.clone();
    std::mem::swap(&mut reversed.active, &mut reversed.control);
    let mut other_outcome = query.clone();
    other_outcome.outcome = VariableId::from_raw(2);
    for changed in [
        reversed,
        other_outcome,
        query.with_target_population(antecedent_core::TargetPopulation::Treated),
    ] {
        assert_eq!(
            refusal_code(static_study(changed).execute(&plan, &ctx)).as_deref(),
            Some("route_not_lowered")
        );
    }
    assert_eq!(*sink.0.lock().unwrap(), controls);

    let (series, graph, query) = lagged_series();
    let temporal_study = |query| {
        Study::series(series.clone())
            .graph(graph.clone())
            .temporal_query(query)
            .refute(RefuteSuite::None)
            .bootstrap_replicates(0)
            .build()
            .unwrap()
    };
    let plan = temporal_study(query.clone()).compile(&ctx).unwrap();
    let controls = sink.0.lock().unwrap().clone();
    assert_eq!(
        refusal_code(temporal_study(query.with_horizon_steps(2)).execute(&plan, &ctx)).as_deref(),
        Some("route_not_lowered")
    );
    assert_eq!(*sink.0.lock().unwrap(), controls);
}

#[test]
fn explicit_and_implicit_linear_choices_agree_in_fresh_and_prepared_execution() {
    let (data, dag, query) = confounded_scm(128, 41);
    let base = || {
        Study::tabular(data.clone())
            .graph(dag.clone())
            .query(query.clone())
            .refute(RefuteSuite::None)
            .bootstrap_replicates(8)
    };
    let implicit = base().build().unwrap();
    let explicit = base().estimator(antecedent::EstimatorId::LinearAdjustmentAte).build().unwrap();
    let ctx = ExecutionContext::for_tests(17);
    let estimate = |result: antecedent::StudyResult| {
        let effect = result.estimate().as_effect().unwrap();
        (effect.ate.to_bits(), effect.se_bootstrap().unwrap().to_bits())
    };
    let reference = estimate(implicit.run(&ctx).unwrap());
    for study in [implicit, explicit] {
        let plan = study.compile(&ctx).unwrap();
        assert_eq!(estimate(study.execute(&plan, &ctx).unwrap()), reference);
        assert_eq!(
            estimate(study.prepare(&ctx).unwrap().estimate(&data, &ctx).unwrap()),
            reference
        );
    }
}

#[test]
fn a_changed_logical_strategy_cannot_override_the_lowered_program() {
    let study = static_effect_study();
    let (ctx, sink) = recording_ctx(17);
    let mut plan = study.compile(&ctx).unwrap();
    let before = sink.0.lock().unwrap().clone();
    plan.logical.record.estimator = Some(Arc::from("aipw"));
    // Linear admission checks the estimator against the identification product
    // before the general execution seal is checked.
    let error = study.execute(&plan, &ctx).unwrap_err();
    assert_eq!(error.reason_code(), Some("quantity_semantics_mismatch"));
    assert!(error.to_string().contains("linear admission mismatch: method"), "{error}");
    assert_eq!(*sink.0.lock().unwrap(), before);
}

#[test]
fn a_plan_with_a_retained_linear_design_requires_its_source_content() {
    let ctx = ExecutionContext::for_tests(17);
    let original = static_effect_study();
    let plan = original.compile(&ctx).unwrap();
    assert!(plan.compiled_linear_program().is_some());

    let (data, dag, query) = confounded_scm(128, 42);
    let other = Study::tabular(data)
        .graph(dag)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    assert_eq!(refusal_code(other.execute(&plan, &ctx)).as_deref(), Some("route_not_lowered"));
    other.execute(&other.compile(&ctx).unwrap(), &ctx).unwrap();
}

#[test]
fn resampling_is_reproducible_across_worker_counts_and_after_cancellation() {
    let study = static_effect_study_with_replicates(8);
    let serial = ExecutionContext::production(17, 1);
    let parallel = ExecutionContext::production(17, 4);
    let reference = study.run(&serial).unwrap();
    assert!(reference.physical_plan.deterministic_reductions);

    let cancelled = ExecutionContext::production(17, 4);
    cancelled.cancellation.cancel();
    assert!(study.run(&cancelled).is_err());

    let retried = study.run(&parallel).unwrap();
    assert!(retried.physical_plan.deterministic_reductions);
    let reference = reference.estimate().as_effect().unwrap();
    let retried = retried.estimate().as_effect().unwrap();
    assert_eq!(reference.ate.to_bits(), retried.ate.to_bits());
    assert_eq!(
        reference.se_bootstrap().expect("bootstrap standard error").to_bits(),
        retried.se_bootstrap().expect("retried bootstrap standard error").to_bits(),
    );

    let mut fast = ExecutionContext::production(17, 4);
    fast.determinism = antecedent_core::execution::Determinism::PreferFast;
    let plan = study.compile(&fast).unwrap();
    assert!(!plan.record.deterministic_reductions);
    assert!(!study.execute(&plan, &fast).unwrap().physical_plan.deterministic_reductions);
    let prepared = study.prepare(&serial).unwrap();
    assert!(!prepared.estimate_retained(&fast).unwrap().physical_plan.deterministic_reductions);
}

#[test]
fn inspection_reports_deferred_materialization_without_running_work() {
    let study = static_effect_study();
    let (ctx, events) = recording_ctx(17);
    let deferred = study.prepare_deferred(&ctx).unwrap();
    let before = events.0.lock().unwrap().clone();
    let view = deferred.plan_view().unwrap().to_json();
    assert_eq!(
        view.pointer("/reuse/preparation_materialized").and_then(serde_json::Value::as_bool),
        Some(false)
    );
    assert_eq!(*events.0.lock().unwrap(), before);

    let ready = deferred.materialize(&ctx).unwrap();
    let before = events.0.lock().unwrap().clone();
    let view = ready.plan_view().unwrap().to_json();
    assert_eq!(
        view.pointer("/reuse/preparation_materialized").and_then(serde_json::Value::as_bool),
        Some(true)
    );
    assert_eq!(*events.0.lock().unwrap(), before);
}

#[test]
fn admitted_streaming_windows_preserve_the_linear_result_bit_for_bit() {
    let rows = 4_096;
    let (data, dag, query) = confounded_scm(rows, 41);
    let study = Study::tabular(data)
        .graph(dag)
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let resident = study.compile(&ExecutionContext::production(17, 1)).unwrap();
    let width = usize::try_from(resident.lowered().unwrap().physical().design().columns().unwrap())
        .unwrap();
    let resident_bytes = resident.record.estimated_peak_memory_bytes.unwrap();
    let at_resident_limit =
        ExecutionContext::production(17, 1).with_memory_limit(Some(resident_bytes));
    let below_resident_limit =
        ExecutionContext::production(17, 1).with_memory_limit(Some(resident_bytes - 1));
    assert_eq!(
        study.compile(&at_resident_limit).unwrap().choice.selected(),
        resident.choice.selected()
    );
    assert_eq!(
        study.compile(&below_resident_limit).unwrap().choice.selected(),
        antecedent_core::physical_choice::PhysicalAlternative::StreamedReduction,
    );
    let quote = |batch| {
        antecedent_io_core::capacity_account::quote_borrowed_weighted_capacity(
            width,
            batch,
            rows as u64,
        )
        .unwrap()
        .total_bytes
    };
    let run = |batch| {
        let ctx = ExecutionContext::production(17, 1).with_memory_limit(Some(quote(batch)));
        let plan = study.compile(&ctx).unwrap();
        assert_eq!(plan.record.batch_size, Some(batch));
        assert_eq!(plan.record.estimated_peak_memory_bytes, Some(quote(batch)));
        let view = plan.plan_view().unwrap().to_json();
        assert_eq!(
            view.pointer("/physical/streamed_scan/pass_bound").and_then(serde_json::Value::as_u64),
            Some(2)
        );
        assert_eq!(
            plan.choice.selected(),
            antecedent_core::physical_choice::PhysicalAlternative::StreamedReduction,
        );
        study.execute(&plan, &ctx).unwrap()
    };
    let tight = ExecutionContext::production(17, 1).with_memory_limit(Some(quote(1) - 1));
    assert!(matches!(study.compile(&tight), Err(antecedent::CausalError::Resource { .. })));
    let first = run(1);
    let second = run(19);
    let first = first.estimate().as_effect().unwrap();
    let second = second.estimate().as_effect().unwrap();
    assert_eq!(first.ate.to_bits(), second.ate.to_bits());
    assert_eq!(first.se_analytic().to_bits(), second.se_analytic().to_bits());
}

#[test]
fn streamed_crossfit_admission_includes_the_fold_assignment_workspace() {
    let rows = 4_096;
    let (data, dag, query) = confounded_scm(rows, 41);
    let study = Study::tabular(data)
        .graph(dag)
        .query(query)
        .estimator(antecedent_estimate::AipwAte::new().with_bootstrap_replicates(0))
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let fold_bytes =
        antecedent_estimate::AipwAte::streamed_fold_workspace_bytes(rows as u64).unwrap();
    let with_limit = |bytes| ExecutionContext::production(17, 1).with_memory_limit(Some(bytes));
    assert!(matches!(
        study.compile(&with_limit(fold_bytes - 1)),
        Err(antecedent::CausalError::Resource { .. })
    ));
    let ctx = with_limit(fold_bytes);
    let plan = study.compile(&ctx).unwrap();
    assert_eq!(
        plan.choice.selected(),
        antecedent_core::physical_choice::PhysicalAlternative::StreamedReduction,
    );
    assert_eq!(plan.record.estimated_peak_memory_bytes, Some(fold_bytes));
    assert!(study.execute(&plan, &ctx).unwrap().estimate().as_effect().unwrap().ate.is_finite());
}

/// A validated attribution on the outlier fixture, with `samples` Monte Carlo draws.
fn validated_structural_study(samples: usize) -> Study {
    let x: Vec<f64> = (0..20).map(f64::from).collect();
    let y: Vec<f64> = (0..20).map(|i| if i == 19 { 200.0 } else { 2.0 * f64::from(i) }).collect();
    let data = TabularData::from_f64_columns([("x", x.as_slice()), ("y", y.as_slice())]).unwrap();
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    Study::tabular(data)
        .graph(graph)
        .query(CausalQuery::AnomalyAttribution(AnomalyAttributionQuery::new(
            [VariableId::from_raw(1)],
            samples,
        )))
        .refute(RefuteSuite::Cheap)
        .build()
        .unwrap()
}

#[test]
fn a_validated_run_honours_the_supplied_plan_or_refuses_it() {
    let ctx = ExecutionContext::for_tests(19);
    let study = validated_structural_study(100);
    // An unlowered plan is refused before the refit path prepares its own.
    let logical = study.compile_logical().unwrap().compile_physical(&ctx).unwrap();
    assert_eq!(refusal_code(study.execute(&logical, &ctx)).as_deref(), Some("route_not_lowered"));
    // So is the plan of a different study of the same cell, and of another cell.
    let other = validated_structural_study(50).compile(&ctx).unwrap();
    assert_eq!(
        refusal_code(study.execute(&other, &ctx)).as_deref(),
        Some("route_not_lowered"),
        "a plan compiled for a different study"
    );
    let foreign = static_effect_study().compile(&ctx).unwrap();
    assert_eq!(refusal_code(study.execute(&foreign, &ctx)).as_deref(), Some("route_not_lowered"));
    // Its own plan is accepted: whatever the validated refit reports, it is not a plan refusal.
    let own = study.compile(&ctx).unwrap();
    if let Err(error) = study.execute(&own, &ctx) {
        assert_ne!(error.reason_code(), Some("route_not_lowered"), "{error}");
    }
}
