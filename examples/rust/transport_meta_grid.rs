//! Combine two complementary source experiments and evaluate the transported law on a grid.
//!
//! Question: what is `P(Y = 1 | do(X = x))` in a target population when no single source can be
//! transported, but one source supplies the first stage and another the second?
//!
//! Inputs and truth: the graph is `X -> W -> Y` with latent confounding between `X` and `W` and
//! between `X` and `Y`. Source `a` differs from the target in the mechanism of `Y` and supplies
//! an experiment on `X` measuring `W`: `P(W = 1 | do(X = 0)) = 0.2`, `P(W = 1 | do(X = 1)) = 0.8`.
//! Source `b` differs in the mechanism of `W` and supplies an experiment on `W` measuring `Y`:
//! `P(Y = 1 | do(W = 0)) = 0.1`, `P(Y = 1 | do(W = 1)) = 0.9`. Composing the two stages gives
//! `0.8 * 0.1 + 0.2 * 0.9 = 0.26` at `X = 0` and `0.2 * 0.1 + 0.8 * 0.9 = 0.74` at `X = 1`.
//!
//! Asserted: the two grid points equal 0.26 and 0.74 to within `1e-12`; identification and
//! assumptions are available and uncertainty is not, because the laws are exact.
//!
//! What this establishes: each source contributes the stage in which it does not differ from
//! the target, and the grid evaluates one identified functional at several assignments. The
//! selection declarations and the graph are the caller's assumptions.
//!
//! Run: `cargo run -p antecedent --example transport_meta_grid`
//! Source: `examples/rust/transport_meta_grid.rs`

use std::sync::Arc;

use antecedent::analysis::transport_identification::{
    TransportIdentificationOutcome, TransportIdentificationRequest,
    compile_transport_identification,
};
use antecedent::analysis::{
    PreparedStudy, StudyBuilder, TransportGridData, TransportGridPoint, TransportGridQuery,
    TransportGridState,
};
use antecedent::prelude::*;
use antecedent_contract::ReasoningView;
use antecedent_core::{
    DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind, EvidenceRegime, RegimeId,
    RegimeKind, VariableCoordinate, VariableDomain,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{ClassicalTransportResult, MetaSource, MetaTransportQuery, SidLimits};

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

fn coordinates() -> [VariableCoordinate; 3] {
    [0, 1, 2].map(|n| VariableCoordinate {
        variable: v(n),
        domain: VariableDomain::Binary,
        unit: None,
    })
}

fn law(
    population: &str,
    regime: u32,
    treatment: u32,
    outcome: u32,
    x: i64,
    p: [f64; 2],
) -> ExactDiscreteLaw {
    ExactDiscreteLaw::try_new(
        population,
        RegimeId::from_raw(regime),
        [InterventionAssignment { variable: v(treatment), value: Value::Int64(x) }],
        [DiscreteAxis {
            variable: v(outcome),
            values: Arc::from([Value::Int64(0), Value::Int64(1)]),
        }],
        p,
        "supplied-v1",
        LawTolerance::default(),
    )
    .expect("normalized binary law")
}

/// Runs the example end to end; `main` calls it and the example test suite runs it.
pub fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1))?;
    graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2))?;
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1))?;
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2))?;
    // Each source lists the variables whose mechanism may differ from the target's: source a
    // differs at Y (variable 2), source b at W (variable 1).
    let query = MetaTransportQuery {
        outcomes: Arc::from([v(2)]),
        treatments: Arc::from([v(0)]),
        target: Arc::from("target"),
        sources: vec![
            MetaSource { population: "a".into(), selections: vec![2] },
            MetaSource { population: "b".into(), selections: vec![1] },
        ],
    };
    let ctx = ExecutionContext::for_tests(0);
    let compiled = compile_transport_identification(
        TransportIdentificationRequest::Meta {
            graph: graph.clone(),
            query: query.clone(),
            limits: SidLimits::default(),
        },
        &ctx,
    )?;
    let TransportIdentificationOutcome::Meta(ClassicalTransportResult::Identified(proof)) =
        compiled.identify(&ctx)?
    else {
        return Err("expected complementary sources to identify".into());
    };
    let catalog = EvidenceCatalog::try_new(
        [
            Environment::try_new("a", coordinates(), [v(2)])?,
            Environment::try_new("b", coordinates(), [v(1)])?,
            Environment::try_new("target", coordinates(), [])?,
        ],
        [
            EvidenceRegime::try_new(
                RegimeId::from_raw(0),
                RegimeKind::Experimental,
                EvidenceKind::Available,
                [v(0)],
                [],
                [v(1)],
                "a",
                DistributionAvailability::Joint,
            )?,
            EvidenceRegime::try_new(
                RegimeId::from_raw(1),
                RegimeKind::Experimental,
                EvidenceKind::Available,
                [v(1)],
                [],
                [v(2)],
                "b",
                DistributionAvailability::Joint,
            )?,
        ],
        [],
        None,
    )?;
    let functional = proof.bind_catalog(&catalog)?;
    let diagram = SelectionDiagram::try_new(graph, [v(2)])?;
    let data = ExactTransportData::try_new(
        [
            law("a", 0, 0, 1, 0, [0.8, 0.2]),
            law("a", 0, 0, 1, 1, [0.2, 0.8]),
            law("b", 1, 1, 2, 0, [0.9, 0.1]),
            law("b", 1, 1, 2, 1, [0.1, 0.9]),
        ],
        1000,
    )?;
    let prepared: PreparedStudy<TransportGridState> = StudyBuilder::transport_grid(
        TransportGridQuery {
            diagram,
            functional,
            at: vec![
                Assignment::from_pairs([(v(0), Value::Int64(0))]),
                Assignment::from_pairs([(v(0), Value::Int64(1))]),
            ],
            limits: ExactEvaluationLimits::default(),
        },
        TransportGridData::Exact(data),
        &ctx,
    )?;
    let result = prepared.estimate(&ctx)?;
    slots(&result.reasoning(), false);
    let means: Vec<f64> = result
        .points()
        .iter()
        .map(|point| match point {
            TransportGridPoint::Exact(_, executed) => {
                executed.distribution().mean(v(2)).expect("P(Y=1)")
            }
            other => panic!("expected exact grid point, got {other:?}"),
        })
        .collect();
    assert!((means[0] - 0.26).abs() < 1e-12);
    assert!((means[1] - 0.74).abs() < 1e-12);
    println!("means = {means:?}");
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run()
}
