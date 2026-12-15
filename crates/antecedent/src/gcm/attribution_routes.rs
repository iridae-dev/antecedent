use super::{
    AnomalyAttributionQuery, AnomalyScores, Arc, CausalError, CausalRng, ChangeAttributionQuery,
    ChangeAttributionResult, CompiledCausalModel, DistributionChangeOptions, ExecutionContext,
    FeatureRelevance, InterventionalDistributionQuery, IntrinsicInfluenceQuery,
    IntrinsicInfluenceResult, MechanismChangeMethod, MechanismChangeQuery, NoiseIndependence,
    PathSpecificEffectQuery, RobustChangeOptions, RootCauseRank, StructureChangeOptions,
    TabularData, TargetPopulation, UnitChangeQuery, UnitChangeResult, ValueBatch, VariableId,
    sample_do,
};
use antecedent_attribution::anomaly::score_anomalies;
use antecedent_attribution::anomaly::score_anomalies_with;
use antecedent_attribution::detect_mechanism_changes;
use antecedent_attribution::distribution_change;
use antecedent_attribution::distribution_change_robust;
use antecedent_attribution::feature_relevance;
use antecedent_attribution::intrinsic_influence;
use antecedent_attribution::path::path_decompose;
use antecedent_attribution::root_cause::root_cause_rank;
use antecedent_attribution::structure_change;
use antecedent_attribution::unit_change;

/// The anomaly query over `outcomes` with the default reference.
fn anomaly_query(
    outcomes: impl IntoIterator<Item = VariableId>,
    max_units: usize,
) -> AnomalyAttributionQuery {
    AnomalyAttributionQuery::new(outcomes.into_iter().collect::<Arc<[VariableId]>>(), max_units)
}

internal_engine! {
    /// Score anomalies for listed outcome variables.
    ///
    /// # Errors
    ///
    /// Attribution failures.
    #[doc(hidden)]
    pub fn anomaly_attribution(
        model: &CompiledCausalModel,
        data: &TabularData,
        outcomes: impl IntoIterator<Item = VariableId>,
        max_units: usize,
    ) -> Result<Vec<AnomalyScores>, CausalError> {
        let q = anomaly_query(outcomes, max_units);
        score_anomalies(model, data, &q).map_err(CausalError::from)
    }
}

/// Forwards sub-crate attribution entry points through the one error mapping the facade owns:
/// every forwarded function keeps its arguments and returns the sub-crate's value with the
/// failure converted by `CausalError::from`.
macro_rules! forward_mapped {
    ($(
        $(#[$meta:meta])*
        $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty => $target:path;
    )+) => {
        $(
            internal_engine! {
                $(#[$meta])*
                #[doc(hidden)]
                pub fn $name($($arg: $ty),*) -> Result<$ret, CausalError> {
                    $target($($arg),*).map_err(CausalError::from)
                }
            }
        )+
    };
}

forward_mapped! {
    /// [`anomaly_attribution`] against a full [`AnomalyAttributionQuery`] under an execution
    /// context: rows are scored in parallel up to its thread budget, a cancelled context stops
    /// the run, and the query's reference (`Empirical` / `Fixed`) is honored rather than
    /// reconstructed.
    ///
    /// # Errors
    ///
    /// Attribution failures.
    anomaly_attribution_query_with(
        model: &CompiledCausalModel,
        data: &TabularData,
        query: &AnomalyAttributionQuery,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Vec<AnomalyScores> => score_anomalies_with;

    /// Intrinsic causal influence: the Shapley split of `query.target`'s variance among the
    /// exogenous noise terms of its ancestors and itself, with permutation-sampling, simulation
    /// and mechanism-fit uncertainty reported as separate components.
    ///
    /// `noise` must declare the noise terms independent (or pass a structure without bidirected
    /// edges); `data`, when supplied with a requested bootstrap, is resampled to quantify
    /// mechanism-fitting uncertainty, which is otherwise marked unquantified.
    ///
    /// # Errors
    ///
    /// Coded refusals for undeclared or correlated noise, unsupported mechanisms, oversized
    /// plans and invalid settings; model or replay failures; cancellation.
    attribute_intrinsic_influence(
        model: &CompiledCausalModel,
        noise: NoiseIndependence<'_>,
        data: Option<&TabularData>,
        query: &IntrinsicInfluenceQuery,
        ctx: &ExecutionContext,
    ) -> IntrinsicInfluenceResult => intrinsic_influence;

    /// Distribution-change attribution (pinned baseline-GCM parity).
    ///
    /// # Errors
    ///
    /// Attribution failures.
    attribute_distribution_change(
        model: &CompiledCausalModel,
        data: &TabularData,
        query: &ChangeAttributionQuery,
        options: &DistributionChangeOptions,
        ctx: &ExecutionContext,
    ) -> ChangeAttributionResult => distribution_change;

    /// Robust distribution-change attribution.
    ///
    /// # Errors
    ///
    /// Attribution failures.
    attribute_distribution_change_robust(
        model: &CompiledCausalModel,
        data: &TabularData,
        query: &ChangeAttributionQuery,
        options: &RobustChangeOptions,
        ctx: &ExecutionContext,
    ) -> ChangeAttributionResult => distribution_change_robust;

    /// Structure-change attribution between two DAGs (parent-set Shapley).
    ///
    /// # Errors
    ///
    /// Attribution failures.
    attribute_structure_change(
        baseline_model: &CompiledCausalModel,
        comparison_model: &CompiledCausalModel,
        data: &TabularData,
        query: &ChangeAttributionQuery,
        options: &StructureChangeOptions,
        ctx: &ExecutionContext,
    ) -> ChangeAttributionResult => structure_change;

    /// Mechanism-change detection (not attribution).
    ///
    /// # Errors
    ///
    /// Detection failures.
    mechanism_change_detection(
        model: &CompiledCausalModel,
        data: &TabularData,
        query: &MechanismChangeQuery,
        method: MechanismChangeMethod,
        ctx: &ExecutionContext,
    ) -> Vec<antecedent_attribution::MechanismChangeDetection> => detect_mechanism_changes;

    /// Unit-change attribution.
    ///
    /// # Errors
    ///
    /// Attribution failures.
    attribute_unit_change(
        model: &CompiledCausalModel,
        data: &TabularData,
        query: &UnitChangeQuery,
        ctx: &ExecutionContext,
    ) -> UnitChangeResult => unit_change;

    /// Path decomposition.
    ///
    /// # Errors
    ///
    /// Path / model failures.
    attribute_paths(
        model: &CompiledCausalModel,
        sources: &[VariableId],
        outcome: VariableId,
        max_paths: usize,
        max_len: usize,
        ctx: &ExecutionContext,
    ) -> ChangeAttributionResult => path_decompose;

    /// Feature relevance under interventions, with the sampling options as one value.
    ///
    /// # Errors
    ///
    /// Sampling failures.
    attribute_feature_relevance_with(
        model: &CompiledCausalModel,
        data: &TabularData,
        outcome: VariableId,
        features: &[VariableId],
        options: &antecedent_attribution::FeatureRelevanceOptions,
        ctx: &ExecutionContext,
    ) -> Vec<FeatureRelevance> => feature_relevance;
}

internal_engine! {
    /// Sample an interventional distribution under [`InterventionalDistributionQuery`].
    ///
    /// Thin wrapper over [`sample_do`]. Only [`TargetPopulation::AllObserved`] is supported.
    ///
    /// # Errors
    ///
    /// Query validation, unsupported target population, or sampling failures.
    #[doc(hidden)]
    pub fn sample_interventional_distribution(
        model: &CompiledCausalModel,
        query: &InterventionalDistributionQuery,
        n: usize,
        rng: &mut CausalRng,
        ctx: &ExecutionContext,
    ) -> Result<ValueBatch, CausalError> {
        query.validate()?;
        if query.target_population != TargetPopulation::AllObserved {
            return Err(crate::unsupported_reason!(
                "population_not_estimable",
                "sample_interventional_distribution only supports TargetPopulation::AllObserved"
            ));
        }
        sample_do(model, &query.interventions, n, rng, ctx)
    }
}

internal_engine! {
    /// Path-specific contribution via [`PathSpecificEffectQuery`].
    ///
    /// Thin wrapper over [`path_decompose`]. Only [`TargetPopulation::AllObserved`] is supported.
    /// When `path_nodes` is non-empty, keeps paths that visit every listed intermediate node.
    ///
    /// # Errors
    ///
    /// Query validation, unsupported target population, or path decomposition failures.
    #[doc(hidden)]
    pub fn attribute_path_specific(
        model: &CompiledCausalModel,
        query: &PathSpecificEffectQuery,
        ctx: &ExecutionContext,
    ) -> Result<ChangeAttributionResult, CausalError> {
        query.validate()?;
        if query.target_population != TargetPopulation::AllObserved {
            return Err(crate::unsupported_reason!(
                "population_not_estimable",
                "attribute_path_specific only supports TargetPopulation::AllObserved"
            ));
        }
        let mut result = path_decompose(
            model,
            &[query.treatment],
            query.outcome,
            query.max_paths,
            query.max_len,
            ctx,
        )?;
        if !query.path_nodes.is_empty() {
            let filtered: Vec<_> = result
                .path_breakdown
                .iter()
                .filter(|p| query.path_nodes.iter().all(|n| p.path.iter().any(|v| v == n)))
                .cloned()
                .collect();
            result.total_change = filtered.iter().map(|p| p.contribution).sum();
            result.path_breakdown = Arc::from(filtered);
        }
        Ok(result)
    }
}

internal_engine! {
    /// Feature relevance under interventions.
    ///
    /// Positional form of [`attribute_feature_relevance_with`], kept for the Python binding's
    /// keyword arguments.
    ///
    /// # Errors
    ///
    /// Sampling failures.
    #[allow(
        clippy::too_many_arguments,
        reason = "positional form of attribute_feature_relevance_with, which the Python binding calls with its keyword arguments"
    )]
    #[doc(hidden)]
    pub fn attribute_feature_relevance(
        model: &CompiledCausalModel,
        data: &TabularData,
        outcome: VariableId,
        features: &[VariableId],
        delta: f64,
        n_samples: usize,
        max_features: usize,
        ctx: &ExecutionContext,
    ) -> Result<Vec<FeatureRelevance>, CausalError> {
        let options =
            antecedent_attribution::FeatureRelevanceOptions { delta, n_samples, max_features };
        attribute_feature_relevance_with(model, data, outcome, features, &options, ctx)
    }
}

/// A change-attribution result, every field the ranking and its published product read: the
/// outcome, the totals, each contribution with its sampling error and interval, the
/// interactions, the path breakdown, the unidentified components, the graph sensitivity, the
/// compute budget, the Monte Carlo errors and the bootstrap uncertainty. The coalition cache's
/// hit counts are telemetry of the run, not of the result, and are not part of the question.
struct AttributionIdentity<'a>(&'a ChangeAttributionResult);

impl crate::analysis::supplied_identity::Canonical for AttributionIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let result = self.0;
        out.word(u64::from(result.outcome.raw())).real(result.total_change);
        result.observed_change.encode(out);
        out.word(result.contributions.len() as u64);
        for contribution in result.contributions.iter() {
            out.word(u64::from(contribution.component.raw())).real(contribution.contribution);
            contribution.stderr.encode(out);
            contribution.ci_low.encode(out);
            contribution.ci_high.encode(out);
        }
        out.word(result.interactions.len() as u64);
        for term in result.interactions.iter() {
            out.word(u64::from(term.a.raw())).word(u64::from(term.b.raw())).real(term.value);
        }
        out.word(result.path_breakdown.len() as u64);
        for path in result.path_breakdown.iter() {
            out.word(path.path.len() as u64);
            for node in path.path.iter() {
                out.word(u64::from(node.raw()));
            }
            out.real(path.contribution);
        }
        out.word(result.unidentified.len() as u64);
        for component in result.unidentified.iter() {
            out.word(u64::from(component.raw()));
        }
        result.graph_sensitivity.as_deref().encode(out);
        out.word(result.budget.evaluations)
            .word(result.budget.samples)
            .word(result.budget.exact_coalitions);
        result.monte_carlo_stderr.encode(out);
        result.component_mc_stderr.as_deref().encode(out);
        match &result.fit_uncertainty {
            None => {
                out.presence(false);
            }
            Some(fit) => {
                out.presence(true)
                    .word(u64::from(fit.replicates))
                    .word(u64::from(fit.failures))
                    .real(fit.level);
                fit.lower.as_deref().encode(out);
                fit.upper.as_deref().encode(out);
                match fit.total_interval {
                    None => {
                        out.presence(false);
                    }
                    Some((lower, upper)) => {
                        out.presence(true).real(lower).real(upper);
                    }
                }
            }
        }
    }
}

/// The question of a root-cause ranking.
fn root_cause_question(attribution: &ChangeAttributionResult) -> [u8; 32] {
    let mut d = crate::analysis::supplied_identity::Declaration::new(
        "antecedent.gcm.root_cause_ranking.v2",
    );
    d.field("attribution", &AttributionIdentity(attribution));
    d.finish()
}

/// Rank root causes from an attribution result.
///
/// # Errors
///
/// Ranking failures.
pub fn rank_root_causes(
    attribution: &ChangeAttributionResult,
    ctx: &ExecutionContext,
) -> Result<Vec<RootCauseRank>, CausalError> {
    let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::RootCauseRanking,
        "rank_root_causes",
        root_cause_question(attribution),
    )?;
    publication.finish(root_cause_rank(attribution, None, None, &scoped).map_err(CausalError::from))
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_attribution::{ComponentContribution, ComputeBudget};
    use antecedent_core::ComponentId;

    fn attribution(contribution: f64, evaluations: u64) -> ChangeAttributionResult {
        ChangeAttributionResult {
            outcome: VariableId::from_raw(1),
            total_change: 1.0,
            observed_change: None,
            contributions: Arc::from(vec![ComponentContribution {
                component: ComponentId::from_raw(0),
                contribution,
                stderr: None,
                ci_low: None,
                ci_high: None,
            }]),
            interactions: Arc::from(Vec::new()),
            path_breakdown: Arc::from(Vec::new()),
            unidentified: Arc::from(Vec::new()),
            graph_sensitivity: None,
            budget: ComputeBudget { evaluations, samples: 0, exact_coalitions: 0 },
            monte_carlo_stderr: None,
            component_mc_stderr: None,
            cache_stats: antecedent_attribution::CacheStats::default(),
            fit_uncertainty: None,
        }
    }

    #[test]
    fn fa7_attribution_pairing() {
        let cases: Vec<_> = (0_u8..16).collect();
        crate::identity_laws::injective(
            &cases,
            |x| *x,
            |&bits| {
                let mut result = attribution(0.5, 4);
                result.contributions = Arc::from([0, 2].map(|i| ComponentContribution {
                    component: ComponentId::from_raw(u32::from((bits >> i) & 1)),
                    contribution: f64::from((bits >> (i + 1)) & 1),
                    stderr: None,
                    ci_low: None,
                    ci_high: None,
                }));
                Some(root_cause_question(&result))
            },
        );
    }

    #[test]
    fn the_root_cause_question_binds_the_attribution() {
        let base = root_cause_question(&attribution(0.5, 4));
        assert_eq!(base, root_cause_question(&attribution(0.5, 4)));
        assert_ne!(base, root_cause_question(&attribution(0.6, 4)));
        assert_ne!(base, root_cause_question(&attribution(0.5, 5)));
    }
}
