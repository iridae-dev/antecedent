//! ADMG graph-posterior `AverageEffect`: functional.effect per atom, posterior mix.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::{
    BayesianConfig, InferenceMode, RefuteSuite, StructuralAggregationPolicy, StructuralWeightBasis,
    Study,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, IdentificationStatus, VariableId};
use antecedent_data::TabularData;
use antecedent_discovery::adjacency_mask::{
    adjacency_mask_from_admg, admg_from_adjacency_mask, set_edge,
};
use antecedent_discovery::{
    AdjacencyMask, GraphPosterior, GraphPosteriorAtomKind, SamplingSummary,
};
use antecedent_graph::{Admg, DenseNodeId};
use antecedent_prob::InferenceDiagnostics;

fn pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/admg_frontdoor_functional/expected.json"
    ))
    .unwrap()
}

fn expand_contingency(pin: &serde_json::Value) -> TabularData {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut values: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
    for cell in pin["contingency_table"].as_array().unwrap() {
        let count = usize::try_from(cell["count"].as_u64().unwrap()).unwrap();
        for (i, name) in columns.iter().enumerate() {
            values[i].extend(std::iter::repeat_n(cell[*name].as_f64().unwrap(), count));
        }
    }
    let pairs: Vec<(&str, &[f64])> =
        columns.iter().zip(values.iter()).map(|(name, col)| (*name, col.as_slice())).collect();
    TabularData::from_f64_columns(pairs).unwrap()
}

fn node(columns: &[&str], name: &str) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap())
}

fn admg_from_pin(pin: &serde_json::Value) -> Admg {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let mut admg = Admg::with_variables(u32::try_from(columns.len()).unwrap());
    for edge in pin["graph"]["directed_edges"].as_array().unwrap() {
        admg.insert_directed(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    for edge in pin["graph"]["bidirected_edges"].as_array().unwrap() {
        admg.insert_bidirected(
            node(&columns, edge[0].as_str().unwrap()),
            node(&columns, edge[1].as_str().unwrap()),
        )
        .unwrap();
    }
    admg
}

fn query_from_pin(pin: &serde_json::Value) -> AverageEffectQuery {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let treatment = node(&columns, pin["query"]["treatment"].as_str().unwrap());
    let outcome = node(&columns, pin["query"]["outcome"].as_str().unwrap());
    AverageEffectQuery::with_levels(
        VariableId::from_raw(treatment.raw()),
        VariableId::from_raw(outcome.raw()),
        pin["query"]["control_level"].as_f64().unwrap(),
        pin["query"]["active_level"].as_f64().unwrap(),
    )
}

/// Directed cycle: not an ADMG, so the atom stays unidentified.
///
/// A 3-node bow `T→Y` plus `T↔Y` cannot be packed (both-bits already mean
/// bidirected). Invalid construction is the same unidentified-mass rule DAG
/// graph-posterior uses when `dag_from_adjacency_mask` fails.
fn cyclic_mask(n: usize) -> AdjacencyMask {
    let mut mask = AdjacencyMask::EMPTY;
    mask = set_edge(mask, n, 0, 1, true);
    if n >= 3 {
        mask = set_edge(mask, n, 1, 2, true);
        mask = set_edge(mask, n, 2, 0, true);
    } else {
        mask = set_edge(mask, n, 1, 0, true);
    }
    mask
}

fn admg_posterior(n: usize, weights: &[f64], masks: &[AdjacencyMask]) -> GraphPosterior {
    GraphPosterior::from_atoms(
        n,
        weights.to_vec(),
        masks.to_vec(),
        vec![0.0; n * n],
        vec![0.0; n * n],
        SamplingSummary {
            ess: 1.0,
            diagnostics: InferenceDiagnostics::analytic("admg_posterior_ate"),
            rejected_invalid: 0,
        },
    )
    .unwrap()
    .with_atom_kind(GraphPosteriorAtomKind::Admg)
}

fn run(
    data: TabularData,
    gp: GraphPosterior,
    query: AverageEffectQuery,
    inference: InferenceMode,
    refute: RefuteSuite,
) -> antecedent::StudyResult {
    let ctx = ExecutionContext::for_tests(1);
    Study::tabular(data)
        .graph_posterior(gp)
        .query(query)
        .refute(refute)
        .inference(inference)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .run(&ctx)
        .unwrap()
}

#[test]
fn admg_unidentified_fraction_is_invariant_to_posterior_weight_scale() {
    let pin = pin();
    let data = expand_contingency(&pin);
    let query = query_from_pin(&pin);
    let identified = admg_from_pin(&pin);
    let n = identified.node_count();
    let masks = [adjacency_mask_from_admg(&identified).unwrap(), cyclic_mask(n)];
    for scale in [1.0, 1e-20] {
        let gp = admg_posterior(n, &[0.8 * scale, 0.2 * scale], &masks);
        let result =
            run(data.clone(), gp, query.clone(), InferenceMode::Frequentist, RefuteSuite::None);
        assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
        assert!(
            (result.structural_response.as_ref().unwrap().unidentified_mass - 0.2).abs() < 1e-12
        );
    }
}

/// Independent check previously cited by the claim of matrix
/// `AverageEffect/Admg/graph_posterior/Bayesian/none`, matrix
/// `AverageEffect/Admg/graph_posterior/Frequentist/none`; kept a scientific row after the per-unit
/// citation fields were removed.
#[test]
fn admg_posterior_average_effect_none_runs() {
    let pin = pin();
    let data = expand_contingency(&pin);
    let query = query_from_pin(&pin);
    let identified = admg_from_pin(&pin);
    let n = identified.node_count();
    let identified_mask = adjacency_mask_from_admg(&identified).unwrap();
    assert!(admg_from_adjacency_mask(cyclic_mask(n), n).is_err());
    let expected = pin["frequentist"]["expected_ate"].as_f64().unwrap();
    let tolerance = pin["frequentist"]["absolute_tolerance"].as_f64().unwrap();
    let weights = [0.8, 0.2];
    let gp = admg_posterior(n, &weights, &[identified_mask, cyclic_mask(n)]);
    assert_eq!(gp.atom_kind(), GraphPosteriorAtomKind::Admg);

    for inference in [
        InferenceMode::Frequentist,
        InferenceMode::Bayesian(BayesianConfig::conjugate().n_draws(32)),
    ] {
        let band: f64 = if matches!(inference, InferenceMode::Frequentist) { 1e-9 } else { 0.01 };
        let result = run(data.clone(), gp.clone(), query.clone(), inference, RefuteSuite::None);
        assert_eq!(result.logical_plan.identifier.as_deref(), Some("general.id"));
        assert_eq!(result.logical_plan.estimator.as_deref(), Some("functional.effect"));
        assert_eq!(result.support_status().unwrap().as_str(), "supported");
        let mixture = result.structural_response.as_ref().expect("ADMG posterior mixture");
        assert_eq!(mixture.weight_basis, StructuralWeightBasis::PosteriorProbability);
        assert!(
            (mixture.unidentified_mass - 0.2).abs() < 1e-12,
            "unidentified posterior mass must be retained: {}",
            mixture.unidentified_mass
        );
        assert_eq!(mixture.atoms.len(), 2);
        let identified_w =
            mixture.atoms.iter().find(|atom| atom.value.is_some()).map(|atom| atom.weight).unwrap();
        let unidentified_w =
            mixture.atoms.iter().find(|atom| atom.value.is_none()).map(|atom| atom.weight).unwrap();
        assert!(
            (identified_w - 0.8).abs() < 1e-12,
            "outer atoms keep posterior weights, not completion mass: {identified_w}"
        );
        assert!((unidentified_w - 0.2).abs() < 1e-12);
        assert_eq!(result.identification.status, IdentificationStatus::GraphDependent);
        assert!(
            result.posterior.is_none(),
            "conditional atom posterior must not describe unidentified mass"
        );

        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| { d.code.as_ref() == "estimate.graph_posterior.structural_aggregation" })
        );
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| { d.code.as_ref() == "estimate.graph_posterior.admg_functional" })
        );
        assert!(
            has_policy(&result, StructuralAggregationPolicy::SameEstimandWeightedMean),
            "one identified front-door atom should mix as a scalar"
        );
        // The Frequentist route evaluates the front-door functional on the contingency counts,
        // which the fixture's exact rational reference reproduces to round-off; the Bayesian
        // posterior mean carries Monte Carlo error over 32 draws (observed 0.0023, held to 0.01), well inside the gap to
        // the observational contrast (0.62) the front door removes.
        assert!(
            (result.estimate().as_effect().unwrap().ate - expected).abs() < band.max(tolerance),
            "identified-atom mixture should recover the front-door pin {expected}, got {}",
            result.estimate().as_effect().unwrap().ate
        );
        if let Some(unit @ antecedent::support::UnitRef::Matrix(_)) = result.unit() {
            antecedent::evidence_unit!("matrix", &unit.record_id());
        }
        assert!(
            !result
                .diagnostics
                .iter()
                .any(|d| { d.code.as_ref() == "estimate.class_graph_posterior" }),
            "ADMG atoms must not take the class / gcomp envelope"
        );
    }
}

fn has_policy(result: &antecedent::StudyResult, policy: StructuralAggregationPolicy) -> bool {
    result.diagnostics.iter().any(|d| {
        d.code.as_ref() == "estimate.graph_posterior.structural_aggregation"
            && d.fields.iter().any(|(k, v)| k.as_ref() == "policy" && v.as_ref() == policy.as_str())
    })
}
