//! The published beyond-adjustment PAG evaluates to the Equation 14 factor product.
//!
//! Under `do(X1 = 1, X2 = 0)` each of the 32 binary outcome atoms is the product of
//! the five published conditional factors.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::pag_identification::{
    PagIdentificationProblem, compile_pag_identification,
};
use antecedent_core::{ExecutionContext, RegimeId, Value, VariableId};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, LawTolerance,
};
use antecedent_graph::{DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag};
use serde::Deserialize;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

#[derive(Deserialize)]
struct Fixture {
    names: Vec<String>,
    edges: Vec<(u32, u32, String, String)>,
    actions: Vec<u32>,
    outcomes: Vec<u32>,
    given: Vec<u32>,
}

fn atom(mask: usize, size: usize) -> Vec<usize> {
    (0..size).map(|i| (mask >> (size - i - 1)) & 1).collect()
}

fn binary_mass(bit: usize, probability: f64) -> f64 {
    [1.0 - probability, probability][bit]
}

fn reference_eq_14(x1: usize, x2: usize, y: &[usize]) -> f64 {
    binary_mass(y[0], 0.1 + [0.0, 0.2][x1] + [0.0, 0.2][y[4]])
        * binary_mass(y[1], [0.2, 0.7][x2])
        * binary_mass(y[2], [0.2, 0.6][y[3]])
        * binary_mass(y[3], 0.4)
        * binary_mass(y[4], [0.3, 0.8][y[3]])
}

fn published_atoms() -> Vec<f64> {
    let fixtures: std::collections::BTreeMap<String, Fixture> = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/pag_direct_reference.json"
    ))
    .expect("published PAG fixtures");
    let Fixture { names, edges, actions, outcomes, given } = fixtures
        .into_iter()
        .find(|(name, _)| name == "marginal_beyond_adjustment")
        .expect("beyond-adjustment graph")
        .1;
    let endpoint = |mark: &str| match mark {
        "arrow" => Endpoint::Arrow,
        "tail" => Endpoint::Tail,
        "circle" => Endpoint::Circle,
        _ => panic!("unexpected mark"),
    };
    let mut graph = Pag::with_variables(u32::try_from(names.len()).expect("width"));
    for (a, b, at_a, at_b) in edges {
        graph
            .insert_marked(MarkedEdge {
                a: DenseNodeId::from_raw(a),
                b: DenseNodeId::from_raw(b),
                at_a: endpoint(&at_a),
                at_b: endpoint(&at_b),
                middle: MiddleMark::Empty,
            })
            .expect("published edge");
    }
    let problem = PagIdentificationProblem {
        graph: antecedent_io::pag_to_wire(&graph).expect("wire"),
        names,
        actions,
        outcomes,
        given,
        population: "observed".into(),
    };
    let ctx = ExecutionContext::for_tests(7);
    let plan = compile_pag_identification(problem, &ExecutionContext::for_tests(0))
        .expect("the published graph identifies");
    let artifact = plan.execute(&ctx).expect("the route returns the functional");
    let axes: Arc<[_]> = (0..7)
        .map(|id| DiscreteAxis {
            variable: VariableId::from_raw(id),
            values: Arc::from([Value::Int64(0), Value::Int64(1)]),
        })
        .collect::<Vec<_>>()
        .into();
    let probabilities: Arc<[_]> = (0..(1usize << 7))
        .map(|mask| {
            let cell = atom(mask, 7);
            binary_mass(cell[0], 0.4)
                * binary_mass(cell[1], [0.3, 0.55][cell[0]])
                * reference_eq_14(cell[0], cell[1], &cell[2..])
        })
        .collect::<Vec<_>>()
        .into();
    let laws = ExactDiscreteLaw::try_new(
        "observed",
        RegimeId::from_raw(0),
        [],
        axes,
        probabilities,
        "published-reference",
        LawTolerance::default(),
    )
    .expect("the observational law is a probability");
    let result = artifact
        .evaluate(
            laws,
            &Assignment::from_pairs([
                (VariableId::from_raw(0), Value::Int64(1)),
                (VariableId::from_raw(1), Value::Int64(0)),
            ]),
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .expect("Equation 14 evaluates");
    let got: Vec<f64> = (0..32).map(|i| reference_eq_14(1, 0, &atom(i, 5))).collect();
    assert!(
        result
            .probabilities
            .iter()
            .zip(&got)
            .all(|(value, expected)| (value - expected).abs() < 1e-12),
        "{:?}",
        result.probabilities
    );
    got
}

#[doc = "antecedent-measurement-group 2154 once"]
#[doc = "antecedent-measurement-assay capability:structural.direct_pag_identification identify.pag_direct.beyond_adjustment cov.pag_beyond_adjustment.not_applicable.frequentist.none.l95.equation_14_atoms_match_the_factor_product.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn equation_14_atoms_match_the_factor_product() {
    let got = published_atoms();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "equation_14_atoms_match_the_factor_product",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "structural.direct_pag_identification")
    .for_product("identify.pag_direct.beyond_adjustment");
    tally.bind_validation(
        &Construction {
            query: "PagBeyondAdjustment".into(),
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
            unit: Some("capability\tstructural.direct_pag_identification".into()),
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
