//! Engineering tests of the surface `sensitivity_capability_measurement.rs` covers. `sensitivity_capability_measurement.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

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
    BoundZTransportFunctional, SidLimits, ZTransportQuery, ZTransportResult,
    bind_z_transport_catalog, identify_z_transport,
};
use antecedent_validate::{JointDeviationSpec, JointFactor, JointFactorBound};

const POSITIVE_FRACTION: f64 = 0.05;

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn p_y1(w: bool, x: bool) -> f64 {
    match (w, x) {
        (false, false) => 0.2,
        (false, true) => 0.5,
        (true, false) => 0.3,
        (true, true) => 0.8,
    }
}

fn probabilities() -> Vec<f64> {
    let mut out = Vec::with_capacity(8);
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { 0.35 } else { 0.65 };
                let p_x = if x { 0.4 } else { 0.6 };
                let p_y = if y { p_y1(w, x) } else { 1.0 - p_y1(w, x) };
                out.push(p_w * p_x * p_y);
            }
        }
    }
    out
}

/// `psi` at the maximizing vertex of a box whose two fractions equal `fraction`.
///
/// The kernel replacement puts all mass on `y = 1` in the active arm and on
/// `y = 0` in the control arm. The parent replacement puts all mass on `w = 1`.
/// At `fraction = 0` this is the generating-law contrast.
fn truth(fraction: f64) -> f64 {
    let q_y1 = |w: bool, x: bool| (1.0 - fraction) * p_y1(w, x) + fraction * f64::from(u8::from(x));
    let q_w1 = (1.0 - fraction) * 0.35 + fraction;
    let effect = |w: bool| q_y1(w, true) - q_y1(w, false);
    (1.0 - q_w1) * effect(false) + q_w1 * effect(true)
}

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

fn functional() -> BoundZTransportFunctional {
    let query = ZTransportQuery {
        outcomes: Arc::from([Y]),
        treatments: Arc::from([X]),
        controllable: Arc::from([Z]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: Z,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let diagram = diagram();
    let ZTransportResult::Identified(proof) = identify_z_transport(
        &diagram,
        &query,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .unwrap() else {
        panic!("registered surrogate");
    };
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
    let catalog = EvidenceCatalog::try_new(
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
    .unwrap();
    bind_z_transport_catalog(&diagram, &query, &proof, &catalog).unwrap()
}

fn binary(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

fn law(probabilities: Vec<f64>, counts: Option<Vec<u64>>) -> ExactTransportData {
    let mut law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        probabilities,
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    if let Some(counts) = counts {
        law = law.with_empirical_counts(counts).unwrap();
    }
    ExactTransportData::try_new([law], 64).unwrap()
}

fn stage(data: ExactTransportData) -> PreparedZTransport {
    StudyBuilder::z_transport(
        diagram(),
        functional(),
        data,
        Assignment::from_pairs([(X, Value::Bool(true))]),
        ExactEvaluationLimits::default(),
        &ExecutionContext::for_tests(1),
    )
    .expect("registered surrogate prepares")
}

fn box_spec(fraction: f64) -> JointDeviationSpec {
    JointDeviationSpec::new(vec![
        JointFactorBound { factor: JointFactor::OutcomeKernel, max_fraction: fraction },
        JointFactorBound { factor: JointFactor::SharedParentMarginal, max_fraction: fraction },
    ])
}

/// The public range maximum is the closed-form maximizing vertex, including the
/// baseline `0.37` at the zero box.
#[test]
fn the_public_range_maximum_is_the_extremal_vertex() {
    antecedent::evidence_unit!("capability", "structural.joint_z_transport_mechanism_sensitivity");
    let ctx = ExecutionContext::for_tests(1);
    let prepared = stage(law(probabilities(), None));
    assert!((truth(0.0) - 0.37).abs() <= 1e-12);
    for fraction in [0.0, POSITIVE_FRACTION] {
        let result = prepared.joint_mechanism_sensitivity(&box_spec(fraction), &ctx).unwrap();
        assert!((result.range.maximum - truth(fraction)).abs() <= 1e-12, "fraction {fraction}");
        if fraction > 0.0 {
            assert_eq!(result.range.maximizing_parent_level, Some(1));
            assert!(truth(fraction) > result.baseline);
        } else {
            assert_eq!(result.range.maximum.to_bits(), result.baseline.to_bits());
            assert_eq!(result.range.maximizing_parent_level, None);
        }
    }
}
