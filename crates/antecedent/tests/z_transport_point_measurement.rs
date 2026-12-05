//! Single-source z-transport against the enumerated structural law.
//!
//! `U1 ~ Bern(0.3)`, `U2 ~ Bern(0.4)`, `U3 ~ Bern(0.35)`, with
//! `W = U1`, `Z = W xor U2 xor U3`, `X = Z xor U3`,
//! `Y = (X and U2) or (W and not X)`. Setting `X` makes `Y = U2` when
//! `X = 1` and `Y = U1` when `X = 0`, so the target risks are `0.4` and `0.3`.
//! The source evidence is the joint of `(W, X, Y)` under `do(Z = 0)`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::Study;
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
    BoundZTransportFunctional, SidLimits, ZTransportQuery, ZTransportResult as Identified,
    bind_z_transport_catalog, identify_z_transport,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);
const P_U1: f64 = 0.3;
const P_U2: f64 = 0.4;
const P_U3: f64 = 0.35;

fn world(u: [bool; 3], do_z: Option<bool>, do_x: Option<bool>) -> [bool; 4] {
    let [u1, u2, u3] = u;
    let w = u1;
    let z = do_z.unwrap_or(w ^ u2 ^ u3);
    let x = do_x.unwrap_or(z ^ u3);
    let y = (x && u2) || (w && !x);
    [w, z, x, y]
}

fn latents() -> Vec<([bool; 3], f64)> {
    let bit = |value: bool, p: f64| if value { p } else { 1.0 - p };
    let mut out = Vec::with_capacity(8);
    for u1 in [false, true] {
        for u2 in [false, true] {
            for u3 in [false, true] {
                out.push(([u1, u2, u3], bit(u1, P_U1) * bit(u2, P_U2) * bit(u3, P_U3)));
            }
        }
    }
    out
}

fn truth(x: bool) -> f64 {
    latents().iter().filter(|(u, _)| world(*u, None, Some(x))[3]).map(|(_, p)| p).sum()
}

fn source_joint() -> Vec<f64> {
    let mut joint = vec![0.0; 8];
    for (u, p) in latents() {
        let [w, _, x, y] = world(u, Some(false), None);
        joint[usize::from(w) * 4 + usize::from(x) * 2 + usize::from(y)] += p;
    }
    joint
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
    let Identified::Identified(proof) = identify_z_transport(
        &diagram(),
        &query,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .expect("identified") else {
        panic!("the surrogate graph identifies P*(Y | do(X))");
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
    let coordinates = [W, Z, X, Y].map(|variable| VariableCoordinate {
        variable,
        domain: VariableDomain::Binary,
        unit: None,
    });
    let catalog = EvidenceCatalog::try_new(
        [Environment::try_new("source", coordinates, Arc::<[VariableId]>::from([])).unwrap()],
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
    bind_z_transport_catalog(&diagram(), &query, &proof, &catalog).unwrap()
}

fn law() -> ExactTransportData {
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
    let law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary(W), binary(X), binary(Y)],
        source_joint(),
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap();
    ExactTransportData::try_new([law], 64).unwrap()
}

fn y_risk(result: &antecedent::ZTransportResult) -> f64 {
    let distribution = result.distribution();
    distribution
        .atoms
        .iter()
        .zip(distribution.probabilities.iter())
        .filter(|(atom, _)| atom[0] == Value::Bool(true))
        .map(|(_, probability)| *probability)
        .sum()
}

#[doc = "antecedent-measurement-group 2102 once"]
#[doc = "antecedent-measurement-assay capability:design_based.z_transport_estimate transport.single_source_z_transport.values.1 cov.z_transport.not_applicable.frequentist.none.l95.z_transport_matches_the_enumerated_law.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn z_transport_matches_the_enumerated_law() {
    let unit = "design_based.z_transport_estimate";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "z_transport_matches_the_enumerated_law",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("transport.single_source_z_transport.values.1");
    let ctx = ExecutionContext::for_tests(3);
    let diagram = diagram();
    let functional = functional();
    let data = law();
    let mut risks = Vec::new();
    for x in [false, true] {
        let result = Study::compile_z_transport(
            diagram.clone(),
            functional.clone(),
            data.clone(),
            Assignment::from_pairs([(X, Value::Bool(x))]),
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .expect("program")
        .estimate(&ctx)
        .expect("estimate");
        risks.push(y_risk(&result));
    }
    let expected = [truth(false), truth(true)];
    let matched = (expected[0] - P_U1).abs() < 1e-12
        && (expected[1] - P_U2).abs() < 1e-12
        && risks.iter().zip(expected).all(|(got, want)| (got - want).abs() < 1e-12);
    assert!(matched, "{risks:?} vs {expected:?}");
    tally.bind_validation(
        &Construction {
            query: "ZTransport".into(),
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
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: 8,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&risks, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
