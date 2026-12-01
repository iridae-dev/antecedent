//! Positive z-transport from the joints a formula cites.
//!
//! Truth is enumerated from structural equations. These tests do not call the
//! identifier to compute a probability.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
    EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding, RegimeId, RegimeKind,
    SamplingDesign, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_estimate::{
    BayesianTransportLawProvider, POSTERIOR_EQUAL_TAIL, Z_TRANSPORT_INTERVAL_NOT_MEASURED,
    bayesian_z_transport_interval, evaluate_exact_z_transport,
    statistical_transport::BayesianZTransportIntervalOptions,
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

const W: VariableId = VariableId::from_raw(0);
const Z: VariableId = VariableId::from_raw(1);
const X: VariableId = VariableId::from_raw(2);
const Y: VariableId = VariableId::from_raw(3);

fn binary_axis(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

fn y_risk(distribution: &antecedent_expr::ExactDistribution) -> f64 {
    distribution
        .atoms
        .iter()
        .zip(distribution.probabilities.iter())
        .filter(|(atom, _)| atom[0] == Value::Bool(true))
        .map(|(_, probability)| probability)
        .sum()
}

fn surrogate_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    for (a, b) in [(0, 3), (1, 3), (1, 2)] {
        graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

fn surrogate_query() -> ZTransportQuery {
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

fn binding(regime: u32) -> RegimeBinding {
    RegimeBinding {
        dataset_identity: None,
        regime: RegimeId::from_raw(regime),
        snapshot_identity: Arc::from(format!("snapshot-{regime}")),
        schema_names: Arc::from([]),
        sampling: SamplingDesign::Independent,
        weights: None,
        dependence: DependenceGroup::IndependentStudies,
    }
}

fn environment(name: &str, variables: impl IntoIterator<Item = VariableId>) -> Environment {
    Environment::try_new(
        name,
        variables
            .into_iter()
            .map(|variable| VariableCoordinate {
                variable,
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>(),
        [],
    )
    .unwrap()
}

/// Product law P(W)P(X)P(Y|X) on axes (W, X, Y). P(Y=1 | X=0) = 0.2.
fn cited_wyx_probabilities() -> Vec<f64> {
    let mut probabilities = Vec::new();
    for w in [false, true] {
        for x in [false, true] {
            for y in [false, true] {
                let p_w = if w { 0.25 } else { 0.75 };
                let p_x = if x { 0.35 } else { 0.65 };
                let p_y = if y == x { 0.8 } else { 0.2 };
                probabilities.push(p_w * p_x * p_y);
            }
        }
    }
    probabilities
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The fixture probabilities are nonnegative and the chosen sample sizes fit u64."
)]
fn scaled_fixture_counts(probabilities: &[f64], sample_size: f64) -> Vec<u64> {
    probabilities.iter().map(|probability| (probability * sample_size).round() as u64).collect()
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one staged artifact lifecycle covers both posterior providers"
)]
fn bayesian_cited_margin_publishes_an_not_measured_posterior() {
    let diagram = surrogate_diagram();
    let query = surrogate_query();
    let catalog = EvidenceCatalog::try_new(
        [environment("source", [W, Z, X, Y])],
        [EvidenceRegime::try_new(
            RegimeId::from_raw(0),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [Z],
            [InterventionAssignment { variable: Z, value: Value::Bool(false) }],
            [W, X, Y],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap()],
        [binding(0)],
        None,
    )
    .unwrap();
    let probabilities = cited_wyx_probabilities();
    let counts = scaled_fixture_counts(&probabilities, 4_000.0);
    let total = counts.iter().sum::<u64>() as f64;
    let empirical = counts.iter().map(|count| *count as f64 / total).collect::<Vec<_>>();
    let law = ExactDiscreteLaw::try_empirical(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary_axis(W), binary_axis(X), binary_axis(Y)],
        empirical,
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap()
    .with_empirical_counts(counts.clone())
    .unwrap();
    let data = ExactTransportData::try_new([law], 64).unwrap();
    let context = ExecutionContext::for_tests(11);
    let ZTransportDecision::Identified(derivation) =
        decide_z_transport_with_catalog(&diagram, &query, &catalog, SidLimits::default(), &context)
            .unwrap()
    else {
        panic!("cited margin identifies");
    };
    let bound = bind_z_transport_catalog(&diagram, &query, &derivation, &catalog).unwrap();
    let request = Assignment::from_pairs([(X, Value::Bool(false))]);
    let point = evaluate_exact_z_transport(
        &bound,
        data.clone(),
        request.clone(),
        ExactEvaluationLimits::default(),
        &context,
    )
    .unwrap();
    let risk = y_risk(&point);
    // The enumerated structural truth P(Y=1 | do(X=0)) = 0.2 anchors the point the posterior
    // brackets, so the interval cannot merely enclose a product value that drifted from it.
    assert!((risk - 0.2).abs() < 5e-3, "point {risk} vs structural truth 0.2");
    for provider in [
        BayesianTransportLawProvider::EmpiricalSupport,
        BayesianTransportLawProvider::DeclaredStateSpaceDirichlet,
    ] {
        let interval = bayesian_z_transport_interval(
            &bound,
            &data,
            &request,
            ExactEvaluationLimits::default(),
            BayesianZTransportIntervalOptions { provider, draws: 40, coverage_level: 0.95 },
            &context,
        )
        .unwrap()
        .expect("iid counts publish a posterior interval");
        assert_eq!(interval.method.as_ref(), POSTERIOR_EQUAL_TAIL);
        assert_eq!(interval.reason.as_ref(), Z_TRANSPORT_INTERVAL_NOT_MEASURED);
        assert!(interval.mean_intervals[0].1 <= risk && risk <= interval.mean_intervals[0].2);
        assert!(
            interval.mean_intervals[0].1 <= 0.2 && 0.2 <= interval.mean_intervals[0].2,
            "{provider:?}: structural truth 0.2 outside {:?}",
            interval.mean_intervals[0]
        );
    }

    let mut empty_arm = counts;
    for (index, count) in empty_arm.iter_mut().enumerate() {
        if index % 4 < 2 {
            *count = 0;
        }
    }
    let total = empty_arm.iter().sum::<u64>() as f64;
    let empirical = empty_arm.iter().map(|count| *count as f64 / total).collect::<Vec<_>>();
    let law = ExactDiscreteLaw::try_empirical(
        "source",
        RegimeId::from_raw(0),
        [antecedent_expr::InterventionAssignment::concrete(Z, Value::Bool(false))],
        [binary_axis(W), binary_axis(X), binary_axis(Y)],
        empirical,
        "snapshot-0",
        LawTolerance::default(),
    )
    .unwrap()
    .with_empirical_counts(empty_arm)
    .unwrap();
    let data = ExactTransportData::try_new([law], 64).unwrap();
    let withheld = bayesian_z_transport_interval(
        &bound,
        &data,
        &request,
        ExactEvaluationLimits::default(),
        BayesianZTransportIntervalOptions {
            provider: BayesianTransportLawProvider::EmpiricalSupport,
            draws: 8,
            coverage_level: 0.95,
        },
        &context,
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(withheld, "bootstrap_failure_fraction");
}

