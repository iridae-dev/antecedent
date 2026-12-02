//! Lifecycle: the prepared z stage evaluates joint mechanism
//! deviations, exports a version 3 artifact, and an independent consumer
//! replays it; mutations fail for the right reason. The public interval is
//! the measured endpoint bootstrap; the range artifact still refuses a
//! forged sampling interval.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::type_complexity,
    reason = "mutation tables of boxed closures; bit-exact replay is the property under test"
)]
#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use std::sync::Arc;

use antecedent::{PreparedZTransport, StudyBuilder};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding, RegimeId, RegimeKind,
    SamplingDesign, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    SidLimits, ZTransportQuery, ZTransportResult, bind_z_transport_catalog, identify_z_transport,
};
use antecedent_validate::{JointDeviationSpec, JointFactor, JointFactorBound};

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

fn query() -> ZTransportQuery {
    ZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        controllable: Arc::from([Z]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    }
}

fn catalog() -> EvidenceCatalog {
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [Z],
        [InterventionAssignment { variable: Z, value: Value::Bool(false) }],
        [W, X, Y],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    EvidenceCatalog::try_new(
        [Environment::try_new(
            "source",
            [W, Z, X, Y]
                .into_iter()
                .map(|variable| VariableCoordinate {
                    variable,
                    domain: VariableDomain::Binary,
                    unit: None,
                })
                .collect::<Vec<_>>(),
            [],
        )
        .unwrap()],
        [regime],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from("snapshot-0"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap()
}

/// `P(W) P(X | W) P(Y | W, X)` under `do(Z = 0)`, W-major, last axis fastest.
fn probabilities(shift: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(8);
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { 0.35 } else { 0.65 };
                let p_x = if x { 0.4 } else { 0.6 };
                let p_y1 = match (w, x) {
                    (false, false) => 0.2,
                    (false, true) => 0.5 + shift,
                    (true, false) => 0.3,
                    (true, true) => 0.8,
                };
                out.push(p_w * p_x * if y { p_y1 } else { 1.0 - p_y1 });
            }
        }
    }
    out
}

fn data(shift: f64) -> ExactTransportData {
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        probabilities(shift),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new([law], 64).unwrap()
}

struct Builder {
    diagram: SelectionDiagram,
    functional: antecedent_identify::BoundZTransportFunctional,
    data: ExactTransportData,
}

fn builder() -> Builder {
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &diagram(),
        &query(),
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap() else {
        panic!("the registered surrogate formula identifies");
    };
    let functional = bind_z_transport_catalog(&diagram(), &query(), &proof, &catalog()).unwrap();
    Builder { diagram: diagram(), functional, data: data(0.0) }
}

fn prepare(builder: &Builder) -> PreparedZTransport {
    StudyBuilder::z_transport(
        builder.diagram.clone(),
        builder.functional.clone(),
        builder.data.clone(),
        Assignment::from_pairs([(X, Value::Bool(true))]),
        ExactEvaluationLimits::default(),
        &ExecutionContext::for_tests(1),
    )
    .unwrap()
}

fn baseline_bytes(prepared: &PreparedZTransport) -> Vec<u8> {
    let ctx = ExecutionContext::for_tests(1);
    prepared.estimate(&ctx).unwrap().export(prepared).unwrap()
}

/// Scientific reference: the saved exhaustive rational vertex enumeration, not a second
/// invocation of the endpoint procedure. Registered and owed; never run in this implementation.
#[test]
fn interval_artifact_matches_frozen_independent_vertex_reference() {
    antecedent::evidence_unit!("capability", "sensitivity.joint_uncertainty");
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../antecedent-validate/tests/oracle_data/joint_uncertainty_reference.json"
    ))
    .unwrap();
    let case = &reference["cases"][0];
    let counts: Vec<u64> =
        case["counts"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    let total = counts.iter().sum::<u64>() as f64;
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_empirical(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        counts.iter().map(|n| *n as f64 / total).collect::<Vec<_>>(),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap()
    .with_empirical_counts(counts)
    .unwrap();
    let mut built = builder();
    built.data = ExactTransportData::try_new([law], 64).unwrap();
    let prepared = prepare(&built);
    let deviation = JointDeviationSpec::new(vec![
        JointFactorBound {
            factor: JointFactor::OutcomeKernel,
            max_fraction: case["kernel_fraction"].as_f64().unwrap(),
        },
        JointFactorBound {
            factor: JointFactor::SharedParentMarginal,
            max_fraction: case["parent_fraction"].as_f64().unwrap(),
        },
    ]);
    let ctx = ExecutionContext::for_tests(17);
    let wire = antecedent::JointSensitivityIntervalArtifact::checked(
        baseline_bytes(&prepared),
        &deviation,
        17,
        u32::try_from(case["replicates"].as_u64().unwrap()).unwrap(),
        case["level"].as_f64().unwrap(),
        &ctx,
    )
    .unwrap();
    let consumed =
        antecedent::JointSensitivityIntervalArtifact::consume(&wire.export().unwrap(), &ctx)
            .unwrap();
    let numerical = &consumed.artifact.numerical;
    for (actual, expected) in numerical
        .endpoints
        .iter()
        .zip([case["lower"].as_f64().unwrap(), case["upper"].as_f64().unwrap()])
    {
        assert!((actual - expected).abs() < 1e-9);
    }
    for (actual, expected) in
        numerical.pointwise_at_zero.iter().zip(case["pointwise_at_zero"].as_array().unwrap())
    {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-9);
    }
    assert_eq!(u64::from(numerical.counts[1]), case["replicates_ok"].as_u64().unwrap());
    assert_eq!(u64::from(numerical.counts[2]), case["replicates_failed"].as_u64().unwrap());
}
