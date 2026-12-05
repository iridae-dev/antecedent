//! Engineering tests of the surface `z_transport_known_truth.rs` covers. `z_transport_known_truth.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

use std::sync::Arc;

use antecedent::{StudyBuilder, ZTransportResult};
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

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

const P_U1: f64 = 0.3;
const P_U2: f64 = 0.4;
const P_U3: f64 = 0.35;

/// The structural equations. `do_z` and `do_x` replace the equation of Z or X.
fn world(u: [bool; 3], do_z: Option<bool>, do_x: Option<bool>) -> [bool; 4] {
    let [u1, u2, u3] = u;
    let w = u1;
    let z = do_z.unwrap_or(w ^ u2 ^ u3);
    let x = do_x.unwrap_or(z ^ u3);
    let y = (x && u2) || (w && !x);
    [w, z, x, y]
}

/// Every latent configuration with its probability.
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

/// `P*(Y = 1 | do(X = x))` from the equations.
fn truth(x: bool) -> f64 {
    latents().iter().filter(|(u, _)| world(*u, None, Some(x))[3]).map(|(_, p)| p).sum()
}

/// The source joint of (W, X, Y) under `do(Z = 0)`, W slowest and Y fastest.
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
    .unwrap() else {
        panic!("the surrogate graph identifies P*(Y | do(X)) from the do(Z) experiment");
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

fn law(probabilities: Vec<f64>, counts: Option<Vec<u64>>) -> ExactTransportData {
    let binary = |variable| DiscreteAxis {
        variable,
        values: Arc::from([Value::Bool(false), Value::Bool(true)]),
    };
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

fn y_risk(result: &ZTransportResult) -> f64 {
    let distribution = result.distribution();
    assert_eq!(distribution.outcomes.as_ref(), [Y]);
    let total: f64 = distribution.probabilities.iter().sum();
    assert!((total - 1.0).abs() < 1e-12, "the target law sums to {total}");
    distribution
        .atoms
        .iter()
        .zip(distribution.probabilities.iter())
        .filter(|(atom, _)| atom[0] == Value::Bool(true))
        .map(|(_, probability)| probability)
        .sum()
}

#[test]
fn the_prepared_estimate_is_repeatable_and_its_point_is_the_enumerated_truth() {
    // Evaluating the frozen formula twice gives the same bits: the prepared route holds no
    // state an estimate changes, and each call reads the retained plan.
    let joint = source_joint();
    let ctx = ExecutionContext::for_tests(3);
    let prepared = StudyBuilder::z_transport(
        diagram(),
        functional(),
        law(joint, None),
        Assignment::from_pairs([(X, Value::Bool(true))]),
        ExactEvaluationLimits::default(),
        &ctx,
    )
    .unwrap();
    let first = y_risk(&prepared.estimate(&ctx).unwrap());
    let second = y_risk(&prepared.estimate(&ctx).unwrap());
    assert_eq!(first.to_bits(), second.to_bits());
    assert!((first - truth(true)).abs() < 1e-12, "{first}");
}

#[test]
fn a_posterior_interval_on_an_empirical_table_at_the_law_keeps_the_enumerated_point() {
    antecedent::evidence_unit!("capability", "design_based.z_transport_estimate");
    // The posterior interval replaces only the interval: the point is still the plug-in
    // evaluation of the frozen formula, which equals the enumerated truth on a table at the law.
    let joint = source_joint();
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a probability in [0, 1] scaled by 10 000 and rounded to a count"
    )]
    let counts: Vec<u64> = joint.iter().map(|p| (p * 10_000.0).round() as u64).collect();
    let frequencies: Vec<f64> = counts.iter().map(|count| *count as f64 / 10_000.0).collect();
    let ctx = ExecutionContext::for_tests(5);
    for provider in [
        antecedent_estimate::BayesianTransportLawProvider::EmpiricalSupport,
        antecedent_estimate::BayesianTransportLawProvider::DeclaredStateSpaceDirichlet,
    ] {
        for x in [false, true] {
            let prepared = antecedent::Study::compile_z_transport_empirical(
                diagram(),
                functional(),
                law(frequencies.clone(), Some(counts.clone())),
                Assignment::from_pairs([(X, Value::Bool(x))]),
                ExactEvaluationLimits::default(),
                &ctx,
            )
            .unwrap();
            let result = prepared.estimate_bayesian(provider, 399, &ctx).unwrap();
            assert_eq!(
                result.publication_unit().map(antecedent::support::UnitId::as_str),
                Some("design_based.z_transport_estimate")
            );
            let risk = y_risk(&result);
            assert!(
                (risk - truth(x)).abs() < 1e-12,
                "posterior-route P*(Y=1 | do(X={x})) = {risk}"
            );
            assert_eq!(
                result.interval_reason(),
                antecedent_estimate::Z_TRANSPORT_INTERVAL_NOT_MEASURED
            );
            let (outcome, lower, upper) = result.mean_intervals()[0];
            assert_eq!(outcome, Y);
            let target = truth(x);
            assert!(lower <= target && target <= upper, "[{lower}, {upper}] around {target}");
            assert!(upper - lower < 0.1, "10 000 units give a narrow posterior interval");
        }
    }
}
