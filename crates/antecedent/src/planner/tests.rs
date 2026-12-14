use std::sync::Arc;

use antecedent_contract::{DataClassification, LogicalAnalysisPlanRecord};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, TemporalEffectQuery, VariableId,
};
use antecedent_data::{DiscoveryEstimationSplit, TabularData, TimeSeriesData};
use antecedent_graph::{Dag, TemporalDag};

use crate::accepted::AcceptedGraph;
use crate::error::CausalError;
use crate::strategy_table::{EstimatorId, IdentifierId};

use super::*;

fn tabular_plan(rows: u64) -> LogicalAnalysisPlan {
    let q = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    LogicalAnalysisPlan {
        record: LogicalAnalysisPlanRecord {
            plan_id: Arc::from("test"),
            data_classification: DataClassification::Tabular,
            discovery_algorithm: None,
            graph_review_required: false,
            identifier: Some(Arc::from("backdoor.adjustment")),
            estimator: Some(Arc::from("linear.adjustment.ate")),
            validation_suite: None,
            query_variables: Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]),
        },
        query: CausalQuery::AverageEffect(q),
        split: None,
        design_columns_hint: 2,
        row_count_hint: rows,
    }
}

#[test]
fn static_ate_compiles_with_schedule_and_copies() {
    let plan = tabular_plan(200);
    plan.validate().unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let physical = plan.compile_physical(&ctx).unwrap();
    assert!(physical.record.estimated_peak_memory_bytes.is_some());
    assert_eq!(physical.record.kernels.len(), 1);
    assert_eq!(physical.record.estimated_copy_bytes, Some(200 * 2 * 8));
    assert_eq!(physical.record.task_schedule.len(), 1);
    assert_eq!(&*physical.record.task_schedule[0].dimension, "serial");
    assert!(!physical.record.materializations.is_empty());
}

#[test]
fn tabular_plans_with_a_temporal_query_or_a_temporal_discovery_algorithm_fail_validation() {
    let v0 = VariableId::from_raw(0);
    let v1 = VariableId::from_raw(1);
    let cases = [
        (
            "temporal query",
            CausalQuery::TemporalEffect(TemporalEffectQuery::pulse(v0, v1, 1.0)),
            None,
            false,
        ),
        (
            "pcmci discovery",
            CausalQuery::AverageEffect(AverageEffectQuery::binary_ate(v0, v1)),
            Some(Arc::from("pcmci")),
            true,
        ),
    ];
    for (name, query, discovery_algorithm, graph_review_required) in cases {
        let plan = LogicalAnalysisPlan {
            record: LogicalAnalysisPlanRecord {
                plan_id: Arc::from("bad"),
                data_classification: DataClassification::Tabular,
                discovery_algorithm,
                graph_review_required,
                identifier: None,
                estimator: None,
                validation_suite: None,
                query_variables: Arc::from([v0, v1]),
            },
            query,
            split: None,
            design_columns_hint: 2,
            row_count_hint: 10,
        };
        assert!(matches!(plan.validate(), Err(CausalError::Compile { .. })), "{name}");
    }
}

#[test]
fn memory_limit_refuses_dense_plan() {
    // An estimator with no streamed reduction cannot leave the resident design.
    let mut plan = tabular_plan(10_000);
    plan.record.estimator = Some(Arc::from("glm.adjustment"));
    let mut ctx = ExecutionContext::for_tests(1);
    ctx.set_memory_limit(Some(64));
    assert!(matches!(plan.compile_physical(&ctx), Err(CausalError::Resource { .. })));
}

#[test]
fn memory_limit_hands_a_streamable_plan_to_the_streamed_reduction() {
    // The closed-form linear adjustment streams its rows, so the resident quote is not the
    // admission test: the starting record is admitted and the streamed alternative is chosen
    // when the route is lowered.
    let plan = tabular_plan(10_000);
    let mut ctx = ExecutionContext::for_tests(1);
    ctx.set_memory_limit(Some(64));
    let physical = plan.compile_physical(&ctx).expect("a streamable plan is admitted");
    // The starting record is quoted from one batch of one column, not from the resident
    // 10 000 x 2 design, and fits inside the limit.
    assert_eq!(physical.record.estimated_copy_bytes, Some(8));
    assert!(physical.record.estimated_peak_memory_bytes.is_some_and(|peak| peak <= 64));
}

#[test]
fn streamed_admission_uses_the_same_byte_reservation_as_the_capacity_engine() {
    use antecedent_core::physical_choice::PhysicalAlternative;
    use antecedent_io_core::capacity_account::quote_borrowed_weighted_capacity;

    let rows = 10_000;
    let columns = 4;
    let exact = quote_borrowed_weighted_capacity(columns, 1, rows).unwrap();
    let logical = tabular_plan(rows);
    let ctx = ExecutionContext::for_tests(1);
    let mut plan = logical.compile_physical(&ctx).unwrap();
    let too_small = ctx.clone().with_memory_limit(Some(exact.total_bytes - 1));
    assert!(matches!(
        plan.bind_streamed_linear_views(columns as u64, rows, &too_small),
        Err(CausalError::Resource { .. })
    ));

    let exact_fit = ctx.with_memory_limit(Some(exact.total_bytes));
    plan.bind_streamed_linear_views(columns as u64, rows, &exact_fit).unwrap();
    assert_eq!(plan.record.batch_size, Some(1));
    assert_eq!(plan.record.estimated_copy_bytes, Some(0));
    assert_eq!(plan.record.estimated_peak_memory_bytes, Some(exact.total_bytes));
    assert_eq!(plan.memory_quote.unwrap().total(), exact.total_bytes);
    assert_eq!(
        plan.route_choice.unwrap().quote(PhysicalAlternative::StreamedReduction).resident_bytes(),
        exact.total_bytes
    );
}

#[test]
fn split_row_hint_drives_batch_size() {
    let mut plan = tabular_plan(100);
    plan.split = Some(DiscoveryEstimationSplit::from_sizes(100, 50, 10, 40).unwrap());
    plan.row_count_hint = 40;
    let ctx = ExecutionContext::for_tests(1);
    let physical = plan.compile_physical(&ctx).unwrap();
    assert_eq!(physical.record.batch_size, Some(40));
}

fn toy_static_input() -> (TabularData, Dag, AverageEffectQuery) {
    use antecedent_core::{
        CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{Float64Column, OwnedColumn, OwnedColumnarStorage, ValidityBitmap};
    use antecedent_graph::DenseNodeId;
    use std::sync::Arc as StdArc;

    let n = 10usize;
    let mut b = CausalSchemaBuilder::new();
    b.add_variable(
        "t",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::TreatmentCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    b.add_variable(
        "y",
        ValueType::Continuous,
        SmallRoleSet::from_hint(RoleHint::OutcomeCandidate),
        None,
        None,
        MeasurementSpec::default(),
    )
    .unwrap();
    let schema = b.build().unwrap();
    let t: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 0.0 } else { 1.0 }).collect();
    let y: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * t[i]).collect();
    let cols = vec![
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(0),
                StdArc::from(t),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
        OwnedColumn::Float64(
            Float64Column::new(
                VariableId::from_raw(1),
                StdArc::from(y),
                ValidityBitmap::all_valid(n),
            )
            .unwrap(),
        ),
    ];
    let storage = OwnedColumnarStorage::try_new(schema, cols, None, None).unwrap();
    let mut dag = Dag::with_variables(2);
    dag.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let query = AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    (TabularData::new(storage), dag, query)
}

#[test]
fn incompatible_identifier_estimator_pairs_are_refused() {
    let (data, graph, query) = toy_static_input();
    for (identifier, estimator) in [
        (IdentifierId::BackdoorAdjustment, EstimatorId::Iv2Sls),
        (IdentifierId::Frontdoor, EstimatorId::PropensityWeighting),
    ] {
        let err = compile_logical_static_ate(StaticAteCompileInput {
            data: &data,
            graph: &graph,
            query: &query,
            validation_suite: None,
            identifier,
            estimator,
        })
        .unwrap_err();
        assert!(
            matches!(err, CausalError::Compile { .. }),
            "{identifier:?} with {estimator:?}: {err:?}"
        );
    }
}

#[test]
fn refuses_att_target_population_with_linear_adjustment() {
    use antecedent_core::TargetPopulation;
    let (data, graph, query) = toy_static_input();
    let att_query = query.with_target_population(TargetPopulation::Treated);
    let err = compile_logical_static_ate(StaticAteCompileInput {
        data: &data,
        graph: &graph,
        query: &att_query,
        validation_suite: None,
        identifier: IdentifierId::BackdoorAdjustment,
        estimator: EstimatorId::LinearAdjustmentAte,
    })
    .unwrap_err();
    let message = err.to_string();
    assert_eq!(
        antecedent_core::reason_code::split_prefix(&message).map(|(code, _)| code),
        Some("population_not_estimable"),
        "linear adjustment must refuse ATT by code: {message}"
    );
}

/// All-zero regular series over up to four variables: treatment, outcome, then two context
/// columns.
fn zero_series(variables: usize, n: usize) -> TimeSeriesData {
    use antecedent_core::{
        CausalSchemaBuilder, MeasurementSpec, RoleHint, SmallRoleSet, ValueType,
    };
    use antecedent_data::{
        Float64Column, OwnedColumn, OwnedColumnarStorage, SamplingRegularity, TimeIndex,
        ValidityBitmap,
    };
    use std::sync::Arc as StdArc;

    let mut b = CausalSchemaBuilder::new();
    for (name, hint) in [
        ("t", RoleHint::TreatmentCandidate),
        ("y", RoleHint::OutcomeCandidate),
        ("lo", RoleHint::Context),
        ("hi", RoleHint::Context),
    ]
    .into_iter()
    .take(variables)
    {
        b.add_variable(
            name,
            ValueType::Continuous,
            SmallRoleSet::from_hint(hint),
            None,
            None,
            MeasurementSpec::default(),
        )
        .unwrap();
    }
    let schema = b.build().unwrap();
    let zeros = vec![0.0; n];
    let columns: Vec<OwnedColumn> = (0_u32..)
        .take(variables)
        .map(|i| {
            OwnedColumn::Float64(
                Float64Column::new(
                    VariableId::from_raw(i),
                    StdArc::from(zeros.clone()),
                    ValidityBitmap::all_valid(n),
                )
                .unwrap(),
            )
        })
        .collect();
    let storage = OwnedColumnarStorage::try_new(schema, columns, None, None).unwrap();
    TimeSeriesData::try_new(
        storage,
        TimeIndex { regularity: SamplingRegularity::Regular { interval_ns: 1 }, length: n },
    )
    .unwrap()
}

#[test]
fn temporal_compiles_refuse_an_unplanned_population_foreign_query_variables_and_unsupported_observation()
 {
    use antecedent_core::{
        ContinuousDomain, GridSpec, ObservationAssumption, ObservationSpec, PredicateExpr,
        ResponseFunctional, ResponseQuery, TEMPORAL_OBSERVATION_UNSUPPORTED, TargetPopulation,
        TemporalPolicy, TemporalResponseSpec,
    };
    use antecedent_graph::ensure_lagged;
    use std::sync::Arc as StdArc;

    // A planned target population is refused on a temporal effect.
    let data = zero_series(2, 8);
    let graph = TemporalDag::empty();
    let query = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0)
        .with_target_population(TargetPopulation::Predicate(PredicateExpr::named("cohort_a")));
    let err = compile_logical_temporal_effect(&data, &graph, &query, None, false).unwrap_err();
    assert!(matches!(err, CausalError::Compile { .. }), "planned population: {err:?}");

    // A populated temporal DAG that does NOT name the query variables: the plan must
    // fail at compile time rather than silently accepting an unfounded query
    // (target_population is left at the default AllObserved so the later population
    // check cannot be the one firing).
    //
    // The DAG must be non-empty: a node-less TemporalDag is the placeholder the
    // graph-posterior path supplies, and is deliberately exempt from this check —
    // see `validate_query_vars_in_temporal_dag`.
    let mut graph = TemporalDag::empty();
    graph.add_lagged(VariableId::from_raw(7), antecedent_core::Lag::CONTEMPORANEOUS).unwrap();
    graph.add_lagged(VariableId::from_raw(8), antecedent_core::Lag::CONTEMPORANEOUS).unwrap();
    let query = TemporalEffectQuery::pulse(VariableId::from_raw(0), VariableId::from_raw(1), 1.0);
    let err = compile_logical_temporal_effect(&data, &graph, &query, None, false).unwrap_err();
    let Some(message) = err.compile_message() else {
        panic!("foreign query variables: expected a compile refusal, got {err:?}");
    };
    assert!(
        message.contains("not in temporal graph"),
        "expected a temporal-DAG membership error, got: {message}"
    );

    // An unsupported observation model is refused by its stable constant.
    let data = zero_series(4, 16);
    let mut graph = TemporalDag::empty();
    let t1 = ensure_lagged(&mut graph, VariableId::from_raw(0), antecedent_core::Lag::from_raw(1))
        .unwrap();
    let y0 =
        ensure_lagged(&mut graph, VariableId::from_raw(1), antecedent_core::Lag::CONTEMPORANEOUS)
            .unwrap();
    graph.insert_directed(t1, y0).unwrap();
    let query = ResponseQuery::new(ResponseFunctional::MeanCurve {
        outcome: VariableId::from_raw(1),
        treatment: ContinuousDomain::new(
            VariableId::from_raw(0),
            GridSpec::Values(StdArc::from([0.0, 1.0])),
        ),
    })
    .with_temporal(TemporalResponseSpec::new(vec![1u32], TemporalPolicy::pulse(-1), None).unwrap())
    .with_observation(
        ObservationSpec::IntervalCensored {
            latent: VariableId::from_raw(1),
            lower: VariableId::from_raw(2),
            upper: VariableId::from_raw(3),
        },
        [ObservationAssumption::IndependentGiven(StdArc::from([]))],
    );
    let err = compile_logical_temporal_response(&data, &graph, &query, false).unwrap_err();
    let Some(message) = err.compile_message() else {
        panic!("unsupported observation: expected a compile refusal, got {err:?}");
    };
    assert!(
        message.contains(TEMPORAL_OBSERVATION_UNSUPPORTED),
        "unsupported observation: stable refuse, got {message}"
    );
}

#[test]
fn accepted_identifier_estimator_pairs_record_their_wire_names() {
    let (data, graph, query) = toy_static_input();
    for (estimator, wire) in [
        (EstimatorId::LinearAdjustmentAte, "linear.adjustment.ate"),
        (EstimatorId::PropensityWeighting, "propensity.weighting"),
    ] {
        let plan = compile_logical_static_ate(StaticAteCompileInput {
            data: &data,
            graph: &graph,
            query: &query,
            validation_suite: None,
            identifier: IdentifierId::BackdoorAdjustment,
            estimator,
        })
        .unwrap();
        assert_eq!(plan.record.identifier.as_deref(), Some("backdoor.adjustment"), "{wire}");
        assert_eq!(plan.record.estimator.as_deref(), Some(wire), "{wire}");
    }
}

#[test]
fn refuses_dag_only_identifier_on_pag() {
    use antecedent_graph::Pag;
    let structure = AcceptedGraph::pag(Pag::with_variables(2));
    let err = reject_dag_only_on_pag(&structure, IdentifierId::BackdoorAdjustment).unwrap_err();
    assert!(matches!(err, CausalError::Compile { .. }));
    // Class-aware identifier is allowed through this gate.
    let structure = AcceptedGraph::pag(Pag::with_variables(2));
    reject_dag_only_on_pag(&structure, IdentifierId::GeneralizedAdjustment).unwrap();
}
