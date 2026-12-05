//! The executable coordinate of an exact transport grid.
//!
//! Graph `x -> y` with `x <-> y`. The source supplies one law,
//! `P(y | do(x = 1)) = (0.3, 0.7)`. The request asks for `do(x = 0)` and then
//! `do(x = 1)`. The second coordinate is that law, so `E[y] = 0.7`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::StudyBuilder;
use antecedent::analysis::{TransportGridData, TransportGridPoint, TransportGridQuery};
use antecedent_core::{
    DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind, EvidenceRegime,
    ExecutionContext, RegimeId, RegimeKind, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{ClassicalTransportQuery, ClassicalTransportResult, SidLimits};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn v(n: u32) -> VariableId {
    VariableId::from_raw(n)
}

fn executable_mean(ctx: &ExecutionContext) -> f64 {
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
    let ClassicalTransportResult::Identified(proof) =
        antecedent_identify::identify_classical_transport(
            &diagram,
            &query,
            SidLimits::default(),
            ctx,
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
    let prepared = StudyBuilder::transport_grid(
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
        ctx,
    )
    .unwrap();
    let result = prepared.estimate(ctx).unwrap();
    // No law is supplied for `do(x = 0)`: that coordinate keeps its position, unavailable.
    assert_eq!(result.points().len(), 2, "one point per requested coordinate");
    assert!(
        matches!(result.points()[0], TransportGridPoint::Unavailable(_)),
        "the coordinate without a supplied law is unavailable"
    );
    result.points()[1].distribution().unwrap().mean(v(1)).unwrap()
}

#[doc = "antecedent-measurement-group 2147 once"]
#[doc = "antecedent-measurement-assay capability:design_based.transport_grid_exact transport.grid_exact.values.1 cov.exact_grid_mean.not_applicable.frequentist.none.l95.executable_coordinate_matches_the_supplied_mean.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn executable_coordinate_matches_the_supplied_mean() {
    let got = vec![executable_mean(&ExecutionContext::for_tests(0))];
    let want = [0.7];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12), "{got:?} vs {want:?}");
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "executable_coordinate_matches_the_supplied_mean",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.transport_grid_exact")
    .for_product("transport.grid_exact.values.1");
    tally.bind_validation(
        &Construction {
            query: "ExactGridMean".into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some("capability\tdesign_based.transport_grid_exact".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
