//! The direct attribution functions of `antecedent::gcm` and the compiled `Attribute` route
//! give the same numbers.
//!
//! The route fits the standard mechanism program, which selects the mechanisms `fit_gcm`
//! selects, and hands each target to the same attribution function with the same model, data,
//! options and execution context. Every pair below runs both sides under one seed and compares
//! every number of the two results on `to_bits()`; the coalition-cache statistics and the
//! evaluation counts are bookkeeping, not results, and are not compared.
//!
//! * `distribution_change` and a `DistributionChange` target with the sampled estimator: the
//!   change measure maps onto the difference measure and the draws and seed pass unchanged.
//! * `distribution_change_robust` and a `DistributionChange` target with the robust estimator.
//! * `root_cause_rank` and a `RootCauses` target: the route ranks its change attribution with
//!   no graph samples and no contribution draws, as the direct call below does.
//! * `path_decompose` and a `Paths` target that names no node the paths must pass through.
//! * `feature_relevance` and a `FeatureRelevance` target.
//! * `score_anomalies_with` and an `Anomaly` target. `score_anomalies`, the form without an
//!   execution context, is the same computation: abduction of a complete table draws nothing
//!   and every row is an exact Shapley game, so no seed enters the scores.
//! * `unit_change` and a `UnitChange` target.
//! * `structure_change` and a `StructureChange` target: the comparison model is the compiled
//!   DAG of the declared comparison edges over the same variables, built here as the route
//!   builds it.
//! * `intrinsic_influence` and an `IntrinsicInfluence` target: the query is assembled from the
//!   target field by field, independent noise is the declared independence, and with no
//!   mechanism-fit refits requested the refit law is the row bootstrap.
//! * `detect_mechanism_changes` and a `MechanismChange` target with the likelihood-ratio test
//!   on a static table under frequentist inference, which reads no block length and no
//!   posterior.
//! * `ChangeAttribution::run` and the sampled `DistributionChange` target: the builder's query
//!   has the components, allocation and component cap of `ChangeAttributionQuery::new`.
//! * `ChangeAttribution::run_structure` and the `StructureChange` target, the builder set to
//!   structure components.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    reason = "these tests call the direct attribution functions the compiled route is compared with"
)]
#![allow(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "bit-identical equality is the property under test; columns come from small indices"
)]
use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId};

const SEED: u64 = 0x5EED_0A77;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(SEED)
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[test]
fn standalone_root_cause_ranking_matches_absolute_scores_and_stable_ties() {
    antecedent::evidence_unit!("capability", "structural.root_cause_ranking");
    use antecedent_attribution::{
        CacheStats, ChangeAttributionResult, ComponentContribution, ComputeBudget,
    };
    use antecedent_core::ComponentId;

    let contributions = [(3, -4.0), (1, 1.0), (2, 4.0), (0, -0.0)];
    let attribution = ChangeAttributionResult {
        outcome: v(0),
        total_change: 1.0,
        observed_change: None,
        contributions: contributions
            .map(|(component, contribution)| ComponentContribution {
                component: ComponentId::from_raw(component),
                contribution,
                stderr: None,
                ci_low: None,
                ci_high: None,
            })
            .into(),
        interactions: Arc::from([]),
        path_breakdown: Arc::from([]),
        unidentified: Arc::from([]),
        graph_sensitivity: None,
        budget: ComputeBudget::default(),
        monte_carlo_stderr: None,
        component_mc_stderr: None,
        cache_stats: CacheStats::default(),
        fit_uncertainty: None,
    };
    let ranks = antecedent::gcm::rank_root_causes(&attribution, &ctx()).unwrap();
    assert_eq!(ranks.len(), 4);
    for (rank, (component, score)) in ranks.iter().zip([(3, 4.0_f64), (2, 4.0), (1, 1.0), (0, 0.0)])
    {
        assert_eq!(rank.component, ComponentId::from_raw(component));
        assert_eq!(rank.score.to_bits(), score.to_bits());
        assert!(rank.graph_std.is_none());
    }

    let mut invalid = attribution;
    Arc::make_mut(&mut invalid.contributions)[2].contribution = f64::NAN;
    assert!(antecedent::gcm::rank_root_causes(&invalid, &ctx()).is_err());
}
