//! Z-transport combinations against the product of their component laws.
//!
//! Independent components are `P(Z = 1 | do(W)) = 0.25` and `P(Y = 1 | do(X)) = 0.60`
//! on disconnected graphs, so the joint is the product. Factorized components are
//! `P(Z = 1 | do(X = 0)) = 0.3` and `P(Y = 1 | do(X = 0)) = 0.6`, and given `X`
//! the joint is that product.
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
    SidLimits, ZTransportDecision, ZTransportQuery, bind_z_transport_catalog,
    decide_z_transport_with_catalog,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

struct Component {
    diagram: SelectionDiagram,
    functional: antecedent_identify::BoundZTransportFunctional,
    data: ExactTransportData,
    request: Assignment,
}

fn binary(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

fn component(
    diagram: &SelectionDiagram,
    population: &str,
    treatment: VariableId,
    outcome: VariableId,
    probability_true: f64,
) -> Component {
    let nodes: Vec<VariableId> = diagram
        .causal_graph()
        .nodes()
        .iter()
        .filter_map(|node| match node {
            antecedent_graph::NodeRef::Static(variable) => Some(*variable),
            _ => None,
        })
        .collect();
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(0),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [treatment],
        [InterventionAssignment { variable: treatment, value: Value::Bool(false) }],
        [outcome],
        population,
        DistributionAvailability::Joint,
    )
    .unwrap();
    let snapshot = format!("{population}-joint");
    let coordinates: Vec<VariableCoordinate> = nodes
        .iter()
        .map(|&variable| VariableCoordinate {
            variable,
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect();
    let catalog = EvidenceCatalog::try_new(
        ["alpha", "beta", "target"].map(|name| {
            Environment::try_new(name, coordinates.clone(), Arc::<[VariableId]>::from([])).unwrap()
        }),
        [regime],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(0),
            snapshot_identity: Arc::from(snapshot.as_str()),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .unwrap();
    let query = ZTransportQuery {
        outcomes: Arc::from([outcome]),
        treatments: Arc::from([treatment]),
        controllable: Arc::from([treatment]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: treatment,
            value: Value::Bool(false),
        }]),
        source: Arc::from(population),
        target: Arc::from("target"),
    };
    let ZTransportDecision::Identified(proof) = decide_z_transport_with_catalog(
        diagram,
        &query,
        &catalog,
        SidLimits::default(),
        &ExecutionContext::for_tests(0),
    )
    .expect("identified") else {
        panic!("the component joint identifies");
    };
    let functional = bind_z_transport_catalog(diagram, &query, &proof, &catalog).unwrap();
    let law = ExactDiscreteLaw::try_new(
        population,
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(treatment, Value::Bool(false))],
        [binary(outcome)],
        [1.0 - probability_true, probability_true],
        snapshot,
        LawTolerance::default(),
    )
    .unwrap();
    Component {
        diagram: diagram.clone(),
        functional,
        data: ExactTransportData::try_new([law], 8).unwrap(),
        request: Assignment::from_pairs([(treatment, Value::Bool(false))]),
    }
}

fn compile(
    component: Component,
    ctx: &ExecutionContext,
) -> antecedent::analysis::kernel_programs::z_transport::CompiledZTransport {
    Study::compile_z_transport(
        component.diagram,
        component.functional,
        component.data,
        component.request,
        ExactEvaluationLimits::default(),
        ctx,
    )
    .expect("program")
}

/// Probabilities of `(first, second)` in declaration order, from the returned atoms.
fn returned_joint(result: &antecedent::ZTransportResult) -> [f64; 4] {
    let distribution = result.distribution();
    let mut out = [f64::NAN; 4];
    for (atom, probability) in distribution.atoms.iter().zip(distribution.probabilities.iter()) {
        let index = usize::from(atom[0] == Value::Bool(true)) * 2
            + usize::from(atom[1] == Value::Bool(true));
        out[index] = *probability;
    }
    out
}

fn product(left: f64, right: f64) -> [f64; 4] {
    [(1.0 - left) * (1.0 - right), (1.0 - left) * right, left * (1.0 - right), left * right]
}

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
    tally.bind_validation(
        &Construction {
            query: query.into(),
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
            row_count: 4,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(values, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

#[doc = "antecedent-measurement-group 2110 once"]
#[doc = "antecedent-measurement-assay capability:structural.z_transport_independent_components transport.z_transport.independent_components.values.1 cov.independent_components.not_applicable.frequentist.none.l95.independent_components_match_the_product.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn independent_components_match_the_product() {
    let ctx = ExecutionContext::for_tests(0);
    let mut graph = Admg::with_variables(4);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(3)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    let (w, z, x, y) = (
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        VariableId::from_raw(2),
        VariableId::from_raw(3),
    );
    let left = compile(component(&diagram, "alpha", w, z, 0.25), &ctx);
    let right = compile(component(&diagram, "beta", x, y, 0.60), &ctx);
    let result = antecedent::analysis::kernel_programs::z_transport::CompiledZTransport::estimate_independent_components(
        &left, &right, 4, &ctx,
    )
    .expect("combination");
    let got = returned_joint(&result);
    let want = product(0.25, 0.60);
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?} vs {want:?}");
    score(
        "structural.z_transport_independent_components",
        "independent_components_match_the_product",
        "transport.z_transport.independent_components.values.1",
        "IndependentComponents",
        &got,
    );
}

#[doc = "antecedent-measurement-group 2111 once"]
#[doc = "antecedent-measurement-assay capability:structural.z_transport_factorized_components transport.z_transport.intervention_factorized_components.values.1 cov.factorized_components.not_applicable.frequentist.none.l95.factorized_components_match_the_product.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn factorized_components_match_the_product() {
    let ctx = ExecutionContext::for_tests(0);
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    let (x, z, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let left = compile(component(&diagram, "alpha", x, z, 0.3), &ctx);
    let right = compile(component(&diagram, "beta", x, y, 0.6), &ctx);
    let result = antecedent::analysis::kernel_programs::z_transport::CompiledZTransport::estimate_intervention_factorized_components(
        &left, &right, 4, &ctx,
    )
    .expect("combination");
    let got = returned_joint(&result);
    let want = product(0.3, 0.6);
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?} vs {want:?}");
    score(
        "structural.z_transport_factorized_components",
        "factorized_components_match_the_product",
        "transport.z_transport.intervention_factorized_components.values.1",
        "FactorizedComponents",
        &got,
    );
}

/// hand product of 0.25 and 0.60
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn independent_components_publish_the_product_of_their_laws() {
    antecedent::evidence_unit!("capability", "structural.z_transport_independent_components");
    let ctx = ExecutionContext::for_tests(0);
    let mut graph = Admg::with_variables(4);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(3)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    let (w, z, x, y) = (
        VariableId::from_raw(0),
        VariableId::from_raw(1),
        VariableId::from_raw(2),
        VariableId::from_raw(3),
    );
    let left = compile(component(&diagram, "alpha", w, z, 0.25), &ctx);
    let right = compile(component(&diagram, "beta", x, y, 0.60), &ctx);
    let result = antecedent::analysis::kernel_programs::z_transport::CompiledZTransport::estimate_independent_components(
        &left, &right, 4, &ctx,
    )
    .expect("combination");
    // Disconnected components: the joint is the product 0.25 x 0.60 of the hand marginals.
    let got = returned_joint(&result);
    let want = product(0.25, 0.60);
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?} vs {want:?}");
}

/// hand product of 0.3 and 0.6
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn factorized_components_publish_the_product_of_their_laws() {
    antecedent::evidence_unit!("capability", "structural.z_transport_factorized_components");
    let ctx = ExecutionContext::for_tests(0);
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
    let (x, z, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let left = compile(component(&diagram, "alpha", x, z, 0.3), &ctx);
    let right = compile(component(&diagram, "beta", x, y, 0.6), &ctx);
    let result = antecedent::analysis::kernel_programs::z_transport::CompiledZTransport::estimate_intervention_factorized_components(
        &left, &right, 4, &ctx,
    )
    .expect("combination");
    // Given do(X = 0) the outcomes are independent: the joint is 0.3 x 0.6 by hand.
    let got = returned_joint(&result);
    let want = product(0.3, 0.6);
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?} vs {want:?}");
}
