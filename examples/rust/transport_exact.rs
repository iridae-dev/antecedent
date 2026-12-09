//! Transport an experimental result to a target population from exact supplied laws.
//!
//! Question: what is `P(Y = 1 | do(X = x))` in a target population, given the experimental law
//! of a source population and a selection diagram that marks no difference between them?
//!
//! Inputs and truth: the graph is `X -> Y` with no selection node, and the source experiment
//! supplies `P(Y | do(X = 0)) = (0.5, 0.5)` and `P(Y | do(X = 1)) = (0.2, 0.8)` as exact laws.
//! With no marked difference the target law is the source law: 0.5 and 0.8. A second snapshot of
//! the laws gives 0.7 at `X = 1`.
//!
//! Asserted: the transported probabilities equal 0.5, 0.8 and, after the refresh, 0.7 to within
//! `1e-12`. Before and after estimation the reasoning view has identification and assumptions
//! available and uncertainty unavailable.
//!
//! What this establishes: identification is decided once against the evidence catalog, and the
//! bound functional is evaluated on whichever laws are supplied. The laws are exact inputs, so
//! there is no sampling interval, and the uncertainty slot says so instead of reporting zero
//! width. The absence of selection nodes is the caller's assumption; nothing here tests it.
//!
//! Run: `cargo run -p antecedent --example transport_exact`
//! Source: `examples/rust/transport_exact.rs`

use std::sync::Arc;

use antecedent::analysis::transport_identification::{
    TransportIdentificationOutcome, TransportIdentificationRequest,
    compile_transport_identification,
};
use antecedent::analysis::{ExactPreparedState, PreparedStudy, StudyBuilder};
use antecedent::prelude::*;
use antecedent_contract::ReasoningView;
use antecedent_core::{
    DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind, EvidenceRegime, RegimeId,
    RegimeKind, TargetSampling, VariableCoordinate, VariableDomain,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    BoundTransportFunctional, CatalogTransportResult, ClassicalTransportQuery, SidLimits,
};

fn v(id: u32) -> VariableId {
    VariableId::from_raw(id)
}

fn slots(view: &ReasoningView, uncertainty: bool) {
    assert!(view.identification.is_available());
    assert!(view.assumptions.is_available());
    assert_eq!(view.uncertainty.is_available(), uncertainty);
    println!(
        "identification={} support={} uncertainty={} assumptions={}",
        view.identification.is_available(),
        view.support.is_available(),
        view.uncertainty.is_available(),
        view.assumptions.is_available()
    );
}

fn coordinates() -> [VariableCoordinate; 2] {
    [0, 1].map(|n| VariableCoordinate {
        variable: v(n),
        domain: VariableDomain::Binary,
        unit: None,
    })
}

fn law(x: i64, p: [f64; 2], snapshot: &str) -> ExactDiscreteLaw {
    ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [InterventionAssignment { variable: v(0), value: Value::Int64(x) }],
        [DiscreteAxis { variable: v(1), values: Arc::from([Value::Int64(0), Value::Int64(1)]) }],
        p,
        snapshot,
        LawTolerance::default(),
    )
    .expect("normalized binary law")
}

pub(crate) fn identify()
-> Result<(SelectionDiagram, BoundTransportFunctional), Box<dyn std::error::Error>> {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1))?;
    let diagram = SelectionDiagram::try_new(graph, [])?;
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(0);
    let catalog = EvidenceCatalog::try_new(
        [
            Environment::try_new("source", coordinates(), [])?,
            Environment::try_new("target", coordinates(), [])?,
        ],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [v(0)],
            [],
            [v(1)],
            "source",
            DistributionAvailability::Joint,
        )?],
        [],
        Some(TargetSampling::RepresentativeSample),
    )?;
    let compiled = compile_transport_identification(
        TransportIdentificationRequest::Catalog {
            diagram: diagram.clone(),
            query,
            catalog,
            limits: SidLimits::default(),
        },
        &ctx,
    )?;
    let TransportIdentificationOutcome::Catalog(CatalogTransportResult::Identified(functional)) =
        compiled.identify(&ctx)?
    else {
        return Err("expected catalog-bound exact transport".into());
    };
    Ok((diagram, *functional))
}

pub(crate) fn prepare(
    functional: BoundTransportFunctional,
    diagram: SelectionDiagram,
    snapshot: &str,
    p0: [f64; 2],
    p1: [f64; 2],
    x: i64,
) -> Result<PreparedStudy<ExactPreparedState>, Box<dyn std::error::Error>> {
    let ctx = ExecutionContext::for_tests(0);
    Ok(StudyBuilder::exact_transport(
        diagram,
        functional,
        ExactTransportData::try_new([law(0, p0, snapshot), law(1, p1, snapshot)], 1000)?,
        Assignment::from_pairs([(v(0), Value::Int64(x))]),
        ExactEvaluationLimits::default(),
        &ctx,
    )?)
}

/// Runs the example end to end; `main` calls it and the example test suite runs it.
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let (diagram, functional) = identify()?;
    let ctx = ExecutionContext::for_tests(0);
    let mut means = Vec::new();
    for x in [0, 1] {
        let prepared =
            prepare(functional.clone(), diagram.clone(), "source-v1", [0.5, 0.5], [0.2, 0.8], x)?;
        // Inspect before running: the four slots are already decided, and the execution identity
        // read here is the one the checked estimate must match.
        let before = prepared.inspect();
        slots(&before.reasoning, false);
        let result = prepared.estimate_checked(&before.identities.execution, &ctx)?;
        slots(result.reasoning(), false);
        means.push(result.distribution().mean(v(1)).expect("P(Y=1)"));
    }
    assert!((means[0] - 0.5).abs() < 1e-12);
    assert!((means[1] - 0.8).abs() < 1e-12);
    println!("means = {means:?}");

    // New source laws under a new snapshot identity: the same identified functional is
    // evaluated again without repeating identification.
    let mut refreshed = prepare(functional, diagram, "source-v1", [0.5, 0.5], [0.2, 0.8], 1)?;
    let previous = refreshed.inspect().identities.execution;
    let next = ExactTransportData::try_new(
        [law(0, [0.6, 0.4], "source-v2"), law(1, [0.3, 0.7], "source-v2")],
        1000,
    )?;
    let result = refreshed.refresh(next, &ctx)?;
    assert!((result.distribution().mean(v(1)).expect("P(Y=1)") - 0.7).abs() < 1e-12);
    assert!(refreshed.estimate_checked(&previous, &ctx).is_err());
    let bytes = refreshed.export(&result)?;
    let (_, replay) = PreparedStudy::<ExactPreparedState>::consume(
        &bytes,
        ExactEvaluationLimits::default(),
        &ctx,
    )?;
    assert_eq!(replay.identities(), result.identities());
    assert_eq!(result.publication_unit(), Some("structural.exact_law_transport"));
    assert_eq!(replay.publication_unit(), None);
    assert_eq!(replay.distribution().probabilities, result.distribution().probabilities);
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
