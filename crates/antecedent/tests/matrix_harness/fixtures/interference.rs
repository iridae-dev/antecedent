//! Interference on a structure the design reads only for its unit schema: the enumerated
//! two-unit Bernoulli design of `assurance/verification/conformance/response/randomized_interference`
//! (Horvitz-Thompson -6, Hajek -3) for the design-based estimator, and the stated Gaussian
//! exposure model of `assurance/verification/conformance/estimate/bayesian_interference` (contrast
//! -1) for the Bayesian one. A graph posterior's atoms are drawn over two covariate columns; three
//! are members of the posterior's class and one is a directed cycle, so the identified mass is
//! 0.8. Factored from `transport_interference_cell_evidence.rs`, whose expected values are
//! computed without the engine.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::support::SupportGraphClass as G;
use antecedent::{
    AcceptedGraph, BayesianConfig, EstimatorId, InferenceMode, InterferenceSpec, RefuteSuite,
    Study, StudyBuilder, StudyResult,
};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ExposureLevel, ExposureMapping, IdentificationStatus,
    InterferenceFunctional, InterferenceQuery, ResponseValue, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_discovery::{GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, set_edge};
use antecedent_graph::{Admg, Cpdag, Dag, Pag, TemporalAdmg};
use antecedent_prob::InferenceDiagnostics;
use antecedent_validate::RefutationReport;

use crate::matrix_harness::{Case, Run};

fn bernoulli_query() -> InterferenceQuery {
    InterferenceQuery::new(
        AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) },
        ExposureMapping::NeighborCount,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 1.0 },
            to: ExposureLevel { own: 1.0, neighbors: 0.0 },
        },
    )
}

fn unit_network(data: &TabularData, edges: &[(u64, u64)]) -> NetworkData {
    NetworkData::try_new(
        data.clone(),
        edges.iter().map(|&(from, to)| NetworkEdge::new(from, to, 1.0)).collect::<Vec<_>>(),
    )
    .unwrap()
}

/// The enumerated two-unit Bernoulli design.
struct BernoulliPin {
    outcomes: Vec<f64>,
    data: TabularData,
    spec: InterferenceSpec,
    horvitz_thompson: f64,
    hajek: f64,
    variance: f64,
    minimum_probability: f64,
    atol: f64,
}

fn bernoulli_pin() -> BernoulliPin {
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/response/randomized_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        pin["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        pin["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    let edges: Vec<(u64, u64)> = pin["directed_edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| (edge[0].as_u64().unwrap(), edge[1].as_u64().unwrap()))
        .collect();
    let expected = &pin["expected"];
    BernoulliPin {
        spec: InterferenceSpec {
            network: unit_network(&data, &edges),
            assignment: Arc::from(assignment),
        },
        outcomes,
        data,
        horvitz_thompson: expected["horvitz_thompson_contrast"].as_f64().unwrap(),
        hajek: expected["hajek_contrast"].as_f64().unwrap(),
        variance: expected["conservative_variance"].as_f64().unwrap(),
        minimum_probability: expected["minimum_exposure_probability"].as_f64().unwrap(),
        atol: pin["tolerance"]["atol"].as_f64().unwrap(),
    }
}

/// The stated Gaussian exposure model: `y = 2 + 3 own + 4 treated neighbors`, so (own 0, one
/// treated neighbor) -> (own 1, none) is -1.
struct GaussianPin {
    outcomes: Vec<f64>,
    data: TabularData,
    spec: InterferenceSpec,
    contrast: f64,
    tolerance: f64,
}

fn gaussian_pin() -> GaussianPin {
    let fixture: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../assurance/verification/conformance/estimate/bayesian_interference/expected.json"
    ))
    .unwrap();
    let outcomes: Vec<f64> =
        fixture["outcomes"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect();
    let assignment: Vec<bool> =
        fixture["assignment"].as_array().unwrap().iter().map(|v| v.as_bool().unwrap()).collect();
    let edges: Vec<(u64, u64)> = fixture["edges"]
        .as_array()
        .unwrap()
        .iter()
        .map(|edge| (edge[0].as_u64().unwrap(), edge[1].as_u64().unwrap()))
        .collect();
    let data = TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
    GaussianPin {
        spec: InterferenceSpec {
            network: unit_network(&data, &edges),
            assignment: Arc::from(assignment),
        },
        outcomes,
        data,
        contrast: fixture["expected_contrast"].as_f64().unwrap(),
        tolerance: fixture["tolerance"].as_f64().unwrap(),
    }
}

/// The one-variable structure of a class: it binds only the unit schema.
fn bind(builder: StudyBuilder, case: &Case) -> Result<StudyBuilder, String> {
    macro_rules! with {
        ($graph:expr) => {
            if case.accepted() {
                builder.graph(AcceptedGraph::from($graph))
            } else {
                builder.graph($graph)
            }
        };
    }
    Ok(match case.graph_class() {
        G::Dag => with!(Dag::with_variables(1)),
        G::Admg => with!(Admg::with_variables(1)),
        G::TemporalAdmg => {
            with!(TemporalAdmg::from_static_contemporaneous(&Admg::with_variables(1)).unwrap())
        }
        G::Cpdag => with!(Cpdag::with_variables(1)),
        G::Pag => with!(Pag::with_variables(1)),
        other => {
            return Err(format!("{}: no interference structure for {other:?}", case.unit_id()));
        }
    })
}

fn atom_kind(class: G) -> Option<GraphPosteriorAtomKind> {
    Some(match class {
        G::Dag => GraphPosteriorAtomKind::Dag,
        G::Admg => GraphPosteriorAtomKind::Admg,
        G::TemporalAdmg => GraphPosteriorAtomKind::TemporalAdmg,
        G::Cpdag => GraphPosteriorAtomKind::Cpdag,
        G::Pag => GraphPosteriorAtomKind::Pag,
        _ => return None,
    })
}

/// Atoms over `[y, z, w]`: `y -> z`, the empty graph, `z -> y`, and the directed cycle
/// `y -> z -> w -> y`, which is no member of any class (weights 0.4, 0.3, 0.1, 0.2).
fn exposure_posterior(kind: GraphPosteriorAtomKind) -> GraphPosterior {
    let cycle = set_edge(set_edge(set_edge(0, 3, 0, 1, true), 3, 1, 2, true), 3, 2, 0, true);
    GraphPosterior::new(
        3,
        vec![0.4, 0.3, 0.1, 0.2],
        vec![set_edge(0, 3, 0, 1, true), 0, set_edge(0, 3, 1, 0, true), cycle],
        vec![0.0; 9],
        vec![0.0; 9],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("graph_posterior_interference"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(kind)
}

/// The unit table with two covariate columns the posterior's atoms are drawn over.
fn with_covariates(outcomes: &[f64]) -> TabularData {
    let z: Vec<f64> = (0..outcomes.len()).map(|row| (row % 2) as f64).collect();
    let w: Vec<f64> = (0..outcomes.len()).map(|row| ((row / 2) % 2) as f64).collect();
    TabularData::from_f64_columns([("y", outcomes), ("z", z.as_slice()), ("w", w.as_slice())])
        .unwrap()
}

/// The sharp-null re-randomization distribution of the two-unit Bernoulli design, enumerated
/// without the engine: its mean and variance.
fn rerandomization_moments(outcomes: &[f64]) -> (f64, f64) {
    assert_eq!(outcomes.len(), 2);
    let mut values = Vec::new();
    for bits in 0_u8..4 {
        let z = [bits & 1 == 1, bits & 2 == 2];
        let mut total = 0.0;
        for unit in 0..2 {
            let (own, neighbor) = (z[unit], z[1 - unit]);
            if own && !neighbor {
                total += 4.0 * outcomes[unit];
            }
            if !own && neighbor {
                total -= 4.0 * outcomes[unit];
            }
        }
        values.push(total / 2.0);
    }
    let mean = values.iter().sum::<f64>() / 4.0;
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / 4.0;
    (mean, variance)
}

fn report<'a>(result: &'a StudyResult, id: &str) -> &'a RefutationReport {
    result.refutations.iter().find(|report| report.refuter.as_ref() == id).unwrap_or_else(|| {
        panic!(
            "no report {id} in {:?}",
            result.refutations.iter().map(|r| r.refuter.to_string()).collect::<Vec<_>>()
        )
    })
}

/// The design-native suite on the pinned designs, each statistic counted by hand.
fn assert_suite(result: &StudyResult, suite: RefuteSuite, bayesian: bool) {
    let found: Vec<String> = result.refutations.iter().map(|r| r.refuter.to_string()).collect();
    if suite == RefuteSuite::None {
        assert!(found.is_empty(), "{found:?}");
        return;
    }
    let calibration = report(result, "interference.assignment_calibration");
    if bayesian {
        // [treated, control, treated, control]: two treated units where fair coins imply two.
        assert!((calibration.original_ate - 2.0).abs() < 1e-12);
        assert!((calibration.refuted_ate - 2.0).abs() < 1e-12);
        assert_eq!(found.len(), 1, "{found:?}");
    } else {
        // [treated, control]: one treated unit where fair coins imply one.
        assert!((calibration.original_ate - 1.0).abs() < 1e-12);
        assert!((calibration.refuted_ate - 1.0).abs() < 1e-12);
        let overlap = report(result, "interference.exposure_overlap");
        assert!((overlap.original_ate - bernoulli_pin().minimum_probability).abs() < 1e-12);
        assert!((overlap.comparison - 0.25).abs() < 1e-12 && overlap.passed);
        let randomized = found.iter().any(|id| id == "interference.randomization_unbiasedness");
        assert_eq!(randomized, suite == RefuteSuite::Full, "{found:?}");
        if suite == RefuteSuite::Full {
            // The enumerated re-randomization mean is zero; the check computes it exactly.
            let unbiased = report(result, "interference.randomization_unbiasedness");
            let (mean, variance) = rerandomization_moments(&bernoulli_pin().outcomes);
            assert!(mean.abs() < 1e-12 && (variance - 18.0).abs() < 1e-12);
            assert_eq!(unbiased.replicates, 1, "{unbiased:?}");
            assert!(unbiased.original_ate.abs() < 1e-12, "{unbiased:?}");
            assert!(unbiased.passed, "{unbiased:?}");
        }
    }
    assert!((calibration.comparison - 1.0).abs() < 1e-12 && calibration.passed);
}

/// The pinned contrast on the pinned design.
fn assert_point(result: &StudyResult, bayesian: bool) {
    let effect = result.estimate().as_effect().unwrap();
    if bayesian {
        let pin = gaussian_pin();
        assert!((effect.ate - pin.contrast).abs() < pin.tolerance, "contrast {}", effect.ate);
        assert!(result.posterior.is_some(), "no posterior");
    } else {
        let pin = bernoulli_pin();
        let estimated = result.interference().expect("design-based contrast");
        assert!((estimated.contrast.horvitz_thompson - pin.horvitz_thompson).abs() < pin.atol);
        assert!((estimated.contrast.hajek - pin.hajek).abs() < pin.atol);
        assert!((estimated.contrast.conservative_variance - pin.variance).abs() < 1e-9);
        assert!((effect.ate - pin.horvitz_thompson).abs() < pin.atol, "contrast {}", effect.ate);
    }
}

/// Three atoms are members of the posterior's class and carry the one design identification;
/// the directed cycle is unidentified mass.
fn assert_mixture(result: &StudyResult, bayesian: bool) {
    let (bernoulli, gaussian) = (bernoulli_pin(), gaussian_pin());
    let mixture = result.structural_response.as_ref().expect("a structural mixture");
    assert!((mixture.identified_mass - 0.8).abs() < 1e-9);
    assert!((mixture.unidentified_mass - 0.2).abs() < 1e-9);
    assert!(mixture.unevaluable_mass.abs() < 1e-12);
    assert_eq!(mixture.atoms.len(), 4);
    assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
    for atom in mixture.atoms.iter().filter(|atom| atom.value.is_some()) {
        match atom.value {
            Some(ResponseValue::Scalar(value)) => {
                let want = if bayesian { gaussian.contrast } else { bernoulli.horvitz_thompson };
                let band = if bayesian { gaussian.tolerance } else { bernoulli.atol };
                assert!((value - want).abs() < band, "atom {value}");
            }
            ref other => panic!("an interference atom value is a scalar: {other:?}"),
        }
    }
    if let Some(posterior) = result.posterior.as_ref() {
        assert!((posterior.unidentified_mass - 0.2).abs() < 1e-9);
    }
}

/// The interference cases of a query and graph class.
pub fn prepare(case: &Case) -> Result<Run, String> {
    let bayesian = match case.estimator {
        EstimatorId::InterferenceHtHajek => false,
        EstimatorId::InterferenceBayesianGaussian => true,
        _ => return Err(case.no_design()),
    };
    let (bernoulli, gaussian) = (bernoulli_pin(), gaussian_pin());
    let (outcomes, data, spec) = if bayesian {
        (gaussian.outcomes, gaussian.data, gaussian.spec)
    } else {
        (bernoulli.outcomes, bernoulli.data, bernoulli.spec)
    };
    let builder = if case.graph_posterior() {
        let kind = atom_kind(case.graph_class()).ok_or_else(|| case.no_design())?;
        Study::tabular(with_covariates(&outcomes)).graph_posterior(exposure_posterior(kind))
    } else {
        bind(Study::tabular(data), case)?
    };
    let inference = if bayesian {
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(20_000))
    } else {
        InferenceMode::Frequentist
    };
    let builder = builder
        .query(CausalQuery::Interference(bernoulli_query()))
        .interference(spec)
        .inference(inference);
    Ok(Run::new(builder, 8_402, move |case, result| {
        assert_point(result, bayesian);
        assert_suite(result, case.suite(), bayesian);
        if case.graph_posterior() {
            assert_mixture(result, bayesian);
        } else {
            // The structure binds only the unit schema: nothing in it can move the contrast.
            assert_eq!(result.logical_plan.identifier.as_deref(), Some("interference.design"));
        }
    }))
}
