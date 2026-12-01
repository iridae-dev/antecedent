//! Engineering tests of the surface `transport_grid_missing_evidence.rs` covers. `transport_grid_missing_evidence.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

use std::sync::Arc;

use antecedent::PreparedStudy;
use antecedent::StudyBuilder;
use antecedent::analysis::{
    TransportGridData, TransportGridPoint, TransportGridQuery, TransportGridState,
};
use antecedent_core::{
    DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind, EvidenceRegime,
    ExecutionContext, RegimeId, RegimeKind, SupportStatus, Value, VariableCoordinate,
    VariableDomain, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{ClassicalTransportQuery, ClassicalTransportResult, SidLimits};

fn v(n: u32) -> VariableId {
    VariableId::from_raw(n)
}

fn grid() -> PreparedStudy<TransportGridState> {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, []).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(1)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(0);
    let ClassicalTransportResult::Identified(proof) =
        antecedent_identify::identify_classical_transport(
            &diagram,
            &query,
            SidLimits::default(),
            &ctx,
        )
        .unwrap()
    else {
        panic!("the direct transport question is identified");
    };
    let env = |name| {
        Environment::try_new(
            name,
            [0, 1].map(|n| VariableCoordinate {
                variable: v(n),
                domain: VariableDomain::Binary,
                unit: None,
            }),
            [],
        )
        .unwrap()
    };
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [v(0)],
        [],
        [v(1)],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let catalog =
        EvidenceCatalog::try_new([env("source"), env("target")], [regime], [], None).unwrap();
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [InterventionAssignment { variable: v(0), value: Value::Int64(1) }],
        [DiscreteAxis { variable: v(1), values: Arc::from([Value::Int64(0), Value::Int64(1)]) }],
        [0.3, 0.7],
        "snapshot",
        LawTolerance::default(),
    )
    .unwrap();
    let data = ExactTransportData::try_new([law], 1000).unwrap();
    StudyBuilder::transport_grid(
        TransportGridQuery {
            diagram,
            functional: proof.bind_catalog(&catalog).unwrap(),
            at: vec![
                Assignment::from_pairs([(v(0), Value::Int64(0))]),
                Assignment::from_pairs([(v(0), Value::Int64(1))]),
            ],
            limits: ExactEvaluationLimits::default(),
        },
        TransportGridData::Exact(data),
        &ctx,
    )
    .unwrap()
}

#[test]
fn missing_evidence_survives_the_artifact_round_trip_unchanged() {
    let ctx = ExecutionContext::for_tests(0);
    let result = grid().estimate(&ctx).unwrap();
    let bytes = result.export().unwrap();
    let (_, loaded) = PreparedStudy::<TransportGridState>::consume(
        &bytes,
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    assert_eq!(loaded.points().len(), 2);
    assert_eq!(loaded.points()[0].support_status(), SupportStatus::MissingEvidence);
    assert_eq!(loaded.points()[1].support_status(), SupportStatus::Supported);
    assert_eq!(loaded.identity(), result.identity());
    assert_eq!(loaded.export().unwrap(), bytes);
    // A support failure is a different kind and a different label.
    let TransportGridPoint::Unavailable(missing) = &loaded.points()[0] else {
        panic!("unavailable point");
    };
    let mut failed = missing.clone();
    failed.kind = "support_failure".into();
    assert_eq!(
        TransportGridPoint::Unavailable(failed).support_status(),
        SupportStatus::OutsideEmpiricalSupport
    );
}
