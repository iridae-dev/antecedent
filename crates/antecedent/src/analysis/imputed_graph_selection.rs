//! Multiple imputation with the graph selection re-run on every completed table.
//!
//! A graph posterior supplied to a study is fixed before the imputation, so the pooled effect
//! carries no uncertainty about which structure the data support once the missing cells are
//! drawn. Here the structure search is part of the imputed procedure: each completed table is
//! searched afresh for its own structure posterior, the effect study is built on that posterior
//! and run on that table, and the tables' effect posteriors, each already a mixture over its
//! own graphs with its own weights, are stacked with equal weight. The between-table spread
//! therefore contains the change in the selected structures as well as the change in the filled
//! cells.
//!
//! The search runs here, at the top level, and not inside a study's dispatch: a lowered
//! dispatch refuses to build and run another study, and the effect study of each table is a
//! study of its own.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{CanonicalWriter, ExecutionContext, VariableId};
use antecedent_data::column::OwnedColumn;
use antecedent_data::{
    ImputationSpec, MissingPolicy, RowAccounting, TableView, TabularData, complete_float_columns,
};
use antecedent_estimate::multiple_imputation::{
    self, ImputationColumn, ImputationFit, Imputer, MultipleImputationFailure, PooledEstimate,
};

use super::StudyBuilder;
use super::missing_data::{self, MissingRoute};
use super::missing_imputation::{analysed_variables, fit_of, refused};
use super::supplied_identity::{Canonical, Declaration, Digest, unencodable};
use crate::discovery::{BayesianDiscoverParams, GraphPosterior};
use crate::error::CausalError;
use crate::result::{ImputationReport, StudyResult};
use antecedent_state::GraphScoreFamily;

/// The imputation declaration: every field by value, the model and assumption by their stable
/// names.
struct SpecIdentity<'a>(&'a ImputationSpec);

impl Canonical for SpecIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let spec = self.0;
        out.text(spec.model.name())
            .word(u64::from(spec.imputations))
            .word(u64::from(spec.iterations))
            .word(spec.seed)
            .text(spec.assumption.name())
            .word(u64::from(spec.bootstrap_replicates));
    }
}

/// The search declaration: the prior's background knowledge, global and per-edge inclusion
/// probabilities and soft tiers, the score family, the searched variables in order and the
/// declared imputation domains in name order.
struct SelectionIdentity<'a>(&'a GraphSelectionPerImputation);

impl Canonical for SelectionIdentity<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let selection = self.0;
        let prior = &selection.params.prior;
        out.bytes(&antecedent_discovery::selective::background_knowledge_identity(
            &prior.constraints,
        ));
        out.opt_real(prior.edge_inclusion);
        match &prior.edge_priors {
            Some(priors) => {
                out.presence(true).word(priors.edges.len() as u64);
                for &(from, to, probability) in priors.edges.iter() {
                    out.word(u64::from(from.raw())).word(u64::from(to.raw())).real(probability);
                }
                out.opt_real(priors.default);
            }
            None => {
                out.presence(false);
            }
        }
        match &prior.soft_tiers {
            Some(soft) => {
                out.presence(true).word(soft.tiers.len() as u64);
                for tier in soft.tiers.iter() {
                    let raw: Vec<u32> = tier.iter().map(|variable| variable.raw()).collect();
                    out.u32s(&raw);
                }
                out.real(soft.log_penalty);
            }
            None => {
                out.presence(false);
            }
        }
        match selection.params.score_family {
            GraphScoreFamily::GaussianBic => {
                out.text("gaussian_bic");
            }
            GraphScoreFamily::LaplaceBic => {
                out.text("laplace_bic");
            }
            GraphScoreFamily::GaussianSignedUniform => {
                out.text("gaussian_signed_uniform");
            }
            _ => unencodable(out, "graph score family"),
        }
        let variables: Vec<u32> =
            selection.variables.iter().map(|variable| variable.raw()).collect();
        out.u32s(&variables);
        out.word(selection.domains.len() as u64);
        for (name, domain) in selection.domains.iter() {
            out.text(name).text(domain.name());
        }
    }
}

/// The question of one imputed graph selection: the table's identity, the imputation
/// declaration and the search declaration.
fn selection_question(
    table: [u8; 32],
    spec: &ImputationSpec,
    selection: &GraphSelectionPerImputation,
) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.imputed_graph_selection.v2");
    declaration
        .field("table", &Digest(table))
        .field("spec", &SpecIdentity(spec))
        .field("selection", &SelectionIdentity(selection));
    declaration.finish()
}

/// The structure search re-run on every completed table: an exact (or order-MCMC above the
/// enumeration cap) posterior over directed acyclic graphs of the table's columns.
#[derive(Clone, Debug)]
pub struct GraphSelectionPerImputation {
    params: BayesianDiscoverParams,
    variables: Arc<[VariableId]>,
    domains: Arc<[(Arc<str>, antecedent_data::ImputationDomain)]>,
}

impl GraphSelectionPerImputation {
    /// A search with `params` over `variables`, which must be the table's columns in order
    /// (the posterior's atoms index the searched variables by position).
    #[must_use]
    pub fn new(params: BayesianDiscoverParams, variables: impl Into<Arc<[VariableId]>>) -> Self {
        Self { params, variables: variables.into(), domains: Arc::from([]) }
    }

    /// Declare domains of named imputation columns; duplicate and unknown names are refused.
    #[must_use]
    pub fn with_domains(
        mut self,
        domains: impl Into<Arc<[(Arc<str>, antecedent_data::ImputationDomain)]>>,
    ) -> Self {
        let mut domains = domains.into().to_vec();
        // A repeated name is refused when the imputer is built; entries of one name order by the
        // domain they write, so the listed order never reaches the identity through a tie.
        domains.sort_by_key(|(name, domain)| (Arc::clone(name), domain.name()));
        self.domains = domains.into();
        self
    }

    /// The searched variables.
    #[must_use]
    pub fn variables(&self) -> &[VariableId] {
        &self.variables
    }

    /// Request an interval for the combined imputation and graph-selection procedure.
    ///
    /// # Errors
    /// Returns `route_not_supported`: the pooled point estimator defines no combined interval.
    pub fn interval() -> Result<std::convert::Infallible, CausalError> {
        Err(crate::unsupported_reason!(
            "route_not_supported",
            detail =
                antecedent_core::reason_details::graph_selection_imputation::INTERVAL_NOT_MEASURED,
            "an interval for the combined \
             imputation, graph-selection and effect procedure is not supported"
        ))
    }
}

/// The pooling rule label of a result whose graph selection ran on every completed table.
pub(crate) const RERUN_POOLING: &str = "stacked_graph_posterior_rerun";

/// Impute `spec.imputations` completed tables of `data`, search each for its structure
/// posterior with `selection`, run the Bayesian effect study `effect_study` builds on that
/// posterior and table, and stack the effect posteriors.
///
/// `effect_study` receives the completed table and its graph posterior and returns the study
/// to run: a Bayesian average-effect study over `graph_posterior(..)` with no missing-data
/// declaration (the table is complete). Every table must run `bayesian.gcomp`.
///
/// The result is the first table's result with the stacked effect posterior, the pooled mean
/// and standard deviation of the effect, and a missing-data report whose pooling is
/// `stacked_graph_posterior_rerun`; its claim evidence names
/// `graph_selection_rerun_per_imputation`. No interval is published.
///
/// # Errors
///
/// A specification out of range or declared not at random; a table whose columns are not all
/// float columns in the searched order; a discovery failure; the effect study's own errors; an
/// estimator other than `bayesian.gcomp`; posteriors that differ in draws or quantities.
#[allow(
    clippy::too_many_lines,
    reason = "the complete route keeps related contract checks together"
)]
pub fn estimate_with_graph_selection_per_imputation<F>(
    data: &TabularData,
    spec: ImputationSpec,
    selection: &GraphSelectionPerImputation,
    ctx: &ExecutionContext,
    effect_study: F,
) -> Result<StudyResult, CausalError>
where
    F: Fn(&TabularData, GraphPosterior) -> StudyBuilder,
{
    let question = selection_question(
        crate::analysis::supplied_terminal::table_identity(data),
        &spec,
        selection,
    );
    let publication = enter_selection(ctx, question)?;
    PreparedGraphSelectionPerImputation::bind(data, spec, selection, question)?.execute(
        ctx,
        effect_study,
        publication,
    )
}

fn enter_selection(
    ctx: &ExecutionContext,
    question: [u8; 32],
) -> Result<crate::analysis::supplied_terminal::FamilyPublication, CausalError> {
    let (_, publication) = crate::analysis::supplied_terminal::enter_family(
        ctx,
        crate::planner::lowered::ProgramCell::GraphSelectionPerImputation,
        "imputation_selection.evidence_owed",
        question,
    )?;
    Ok(publication)
}

/// A checked imputation model and search declaration over a fixed source.
/// Each run creates new completed tables, graph posteriors and child studies.
#[derive(Clone, Debug)]
pub struct PreparedGraphSelectionPerImputation {
    data: TabularData,
    spec: ImputationSpec,
    selection: GraphSelectionPerImputation,
    question: [u8; 32],
    imputer: Imputer,
    imputed: Vec<usize>,
}

impl GraphSelectionPerImputation {
    /// Bind the source and domain declarations before drawing any missing cells.
    ///
    /// # Errors
    /// Refuses re-entry, incompatible columns and invalid imputation declarations.
    pub fn prepare(
        &self,
        data: &TabularData,
        spec: ImputationSpec,
        ctx: &ExecutionContext,
    ) -> Result<PreparedGraphSelectionPerImputation, CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let question = selection_question(
            crate::analysis::supplied_terminal::table_identity(data),
            &spec,
            self,
        );
        PreparedGraphSelectionPerImputation::bind(data, spec, self, question)
    }
}

impl PreparedGraphSelectionPerImputation {
    fn bind(
        data: &TabularData,
        spec: ImputationSpec,
        selection: &GraphSelectionPerImputation,
        question: [u8; 32],
    ) -> Result<Self, CausalError> {
        multiple_imputation::check_spec(&spec)
            .map_err(|error| CausalError::Estimate(error.into()))?;
        let float_ids: Vec<VariableId> = data
            .storage()
            .columns()
            .iter()
            .filter_map(|column| match column {
                OwnedColumn::Float64(float) => Some(float.id),
                _ => None,
            })
            .collect();
        let all_float = float_ids.len() == data.schema().variables().len();
        if !all_float || float_ids.as_slice() != selection.variables() {
            return Err(refused(
                "a graph selection re-run on every completed table needs a table of float columns \
             only, searched in column order, because the posterior's atoms index the searched \
             variables by position",
            ));
        }
        if float_ids.len() > multiple_imputation::MAX_IMPUTATION_VARIABLES {
            return Err(refused(format!(
                "the table has {} float columns and an imputation model reads at most {}",
                float_ids.len(),
                multiple_imputation::MAX_IMPUTATION_VARIABLES
            )));
        }
        let mut columns = Vec::with_capacity(float_ids.len());
        for &id in &float_ids {
            let name = Arc::clone(&data.schema().get(id)?.name);
            let values: Arc<[f64]> = Arc::from(data.float64_values(id)?);
            columns.push(ImputationColumn::new(name, values));
        }
        let units = multiple_imputation::bind_units(None, None, data.row_count())
            .map_err(|error| CausalError::Estimate(error.into()))?;
        let imputer = Imputer::new_with_domains(columns, spec, units, &selection.domains)
            .map_err(|error| CausalError::Estimate(error.into()))?;
        let imputed: Vec<usize> = imputer
            .variables()
            .iter()
            .enumerate()
            .filter(|(_, v)| v.missing > 0)
            .map(|(j, _)| j)
            .collect();

        Ok(Self {
            data: data.clone(),
            spec,
            selection: selection.clone(),
            question,
            imputer,
            imputed,
        })
    }

    /// Reselect and fit each completed table, then publish the pooled diagnostic result.
    ///
    /// # Errors
    /// Propagates publication, imputation, discovery, child-study and pooling refusals.
    pub fn run<F>(
        &self,
        ctx: &ExecutionContext,
        effect_study: F,
    ) -> Result<StudyResult, CausalError>
    where
        F: Fn(&TabularData, GraphPosterior) -> StudyBuilder,
    {
        self.execute(ctx, effect_study, enter_selection(ctx, self.question)?)
    }

    fn execute<F>(
        &self,
        ctx: &ExecutionContext,
        effect_study: F,
        publication: crate::analysis::supplied_terminal::FamilyPublication,
    ) -> Result<StudyResult, CausalError>
    where
        F: Fn(&TabularData, GraphPosterior) -> StudyBuilder,
    {
        let data = &self.data;
        let selection = &self.selection;
        let float_ids = selection.variables();
        let imputed = &self.imputed;
        let spec = self.spec;
        let mut base: Option<StudyResult> = None;
        let run = multiple_imputation::run(&self.imputer, ctx, |table, ctx| {
            let replacements: Vec<(VariableId, Arc<[f64]>)> =
                imputed.iter().map(|&j| (float_ids[j], Arc::clone(&table.columns()[j]))).collect();
            let completed = complete_float_columns(data, &replacements)?;
            // The structure is selected afresh on this table, so the pooled spread carries it.
            let graph_posterior = crate::discovery::engines::discover_exact_dag_posterior(
                &completed,
                &selection.variables,
                &selection.params,
                ctx,
            )?;
            let result = effect_study(&completed, graph_posterior).build()?.run(ctx)?;
            let estimator = result.logical_plan.estimator.as_deref().unwrap_or("");
            if estimator != "bayesian.gcomp" {
                return Err(refused(format!(
                    "a graph selection re-run on every completed table stacks `bayesian.gcomp` \
                 effect posteriors; the study ran `{estimator}`"
                )));
            }
            let fit = fit_of(&result, true)?;
            if base.is_none() {
                base = Some(result);
            }
            Ok::<ImputationFit, CausalError>(fit)
        })
        .map_err(|failure| match failure {
            MultipleImputationFailure::Imputation(error) => CausalError::Estimate(error.into()),
            MultipleImputationFailure::Fit { error, .. } => error,
        })?;
        let mut result = base.ok_or_else(|| refused("no completed table was fitted"))?;
        let PooledEstimate::Stacked(stacked) = &run.pooled else {
            return Err(refused("the pooling rule is not one a Bayesian effect posterior reports"));
        };
        // The first table's posterior is not a source-bound posterior of the full
        // imputation-and-selection procedure. Keep the pooled point and diagnostic
        // variance, but do not publish its draws or derived quantiles as authority.
        result.posterior = None;
        if let Some(effect) = result.estimate.as_effect_mut() {
            effect.ate = stacked.mean;
            effect.uncertainty.analytic.se = stacked.variance.sqrt();
            effect.uncertainty.analytic.kind = None;
            effect.uncertainty.analytic.reference_df = None;
        }
        let points: Arc<[f64]> = run.fits.iter().map(|fit| fit.point).collect();
        let estimator: Arc<str> = Arc::from(result.logical_plan.estimator.as_deref().unwrap_or(""));
        let report = ImputationReport {
            spec,
            unit: Arc::from(run.unit),
            units: run.units,
            imputed_cells: run.imputed_cells.clone().into(),
            estimator,
            pooling: Arc::from(RERUN_POOLING),
            points,
            within: stacked.within,
            between: stacked.between,
            total: stacked.variance,
            df: None,
            df_complete: None,
            fraction_missing_information: None,
            relative_increase: None,
            assumptions_digest: Arc::from(run.assumptions.digest()),
            imputation_domains: run.assumptions.domains.clone().into(),
            binary_boundary_variables: run.assumptions.binary_boundary_variables.clone().into(),
            lags: 0,
            vector: None,
        };
        result.extras.interval = None;
        result.executed_contract = None;
        let variables: Vec<VariableId> = analysed_variables(&result);
        let accounting = RowAccounting::imputed(
            data,
            data.storage().analysis_mask(),
            MissingPolicy::MultipleImputation(spec),
            &variables,
        )?;
        let covariates: Arc<[Arc<str>]> = Arc::from(Vec::new());
        let mut missing = missing_data::report(MissingRoute::Static, true, covariates, accounting);
        missing.imputation = Some(report);
        result.extras.missing_data = Some(missing);
        if let Some(decision) = publication.decision() {
            result.stamp_support(Some(decision.status), Some(decision.unit.clone()));
        }
        publication.finish(Ok(result))
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use crate::discovery::{EdgePriors, GraphPrior};

    fn selection(params: BayesianDiscoverParams) -> GraphSelectionPerImputation {
        GraphSelectionPerImputation::new(
            params,
            vec![VariableId::from_raw(0), VariableId::from_raw(1)],
        )
    }

    #[test]
    fn the_selection_question_reads_every_input() {
        let spec = ImputationSpec::new();
        let base =
            selection_question([1; 32], &spec, &selection(BayesianDiscoverParams::default()));
        assert_eq!(
            base,
            selection_question([1; 32], &spec, &selection(BayesianDiscoverParams::default()))
        );
        assert_ne!(
            base,
            selection_question([2; 32], &spec, &selection(BayesianDiscoverParams::default()))
        );
        let other_spec = ImputationSpec { seed: 7, ..spec };
        assert_ne!(
            base,
            selection_question([1; 32], &other_spec, &selection(BayesianDiscoverParams::default()))
        );
        let mut prior = GraphPrior::uniform();
        prior.edge_inclusion = Some(0.25);
        let params = BayesianDiscoverParams { prior, ..BayesianDiscoverParams::default() };
        assert_ne!(base, selection_question([1; 32], &spec, &selection(params)));
        let mut prior = GraphPrior::uniform();
        prior.edge_priors =
            Some(EdgePriors::new(vec![(VariableId::from_raw(0), VariableId::from_raw(1), 0.5)]));
        let params = BayesianDiscoverParams { prior, ..BayesianDiscoverParams::default() };
        assert_ne!(base, selection_question([1; 32], &spec, &selection(params)));
        let params = BayesianDiscoverParams {
            score_family: GraphScoreFamily::LaplaceBic,
            ..BayesianDiscoverParams::default()
        };
        assert_ne!(base, selection_question([1; 32], &spec, &selection(params)));
    }
    #[test]
    fn domains_of_one_name_do_not_take_the_listed_order() {
        use antecedent_data::ImputationDomain::{Binary, Continuous};
        let question = |domains: Vec<(Arc<str>, antecedent_data::ImputationDomain)>| {
            selection_question(
                [1; 32],
                &ImputationSpec::new(),
                &selection(BayesianDiscoverParams::default()).with_domains(domains),
            )
        };
        let (a, b) = ((Arc::<str>::from("x"), Binary), (Arc::<str>::from("x"), Continuous));
        // The imputer refuses the repeat when it is built; the declared identity must not depend
        // on which duplicate was listed first.
        assert_eq!(question(vec![a.clone(), b.clone()]), question(vec![b.clone(), a.clone()]));
        assert_ne!(question(vec![a.clone(), b]), question(vec![a]));
    }

    #[test]
    fn fa7_prior_edges_and_tier_members_keep_scientific_associations() {
        type Case = (Vec<(u32, u32, f64)>, Vec<Vec<u32>>);
        use crate::discovery::SoftTiers;
        let cases = [
            (vec![(0_u32, 1_u32, 0.2_f64), (1, 0, 0.8)], vec![vec![0_u32, 1], vec![2]]),
            (vec![(1, 0, 0.8), (0, 1, 0.2)], vec![vec![1, 0], vec![2]]),
            (vec![(0, 1, 0.8), (1, 0, 0.2)], vec![vec![0, 1], vec![2]]),
            (vec![(0, 1, 0.2), (1, 0, 0.8)], vec![vec![0, 2], vec![1]]),
            (vec![(0, 1, 0.2), (1, 0, 0.8)], vec![vec![0, 0, 1], vec![2]]),
        ];
        let key = |(edges, tiers): &Case| {
            let edges =
                edges.iter().map(|(from, to, p)| (*from, *to, p.to_bits())).collect::<Vec<_>>();
            (edges, tiers.clone())
        };
        let digest = |(edges, tiers): &Case| {
            let mut prior = GraphPrior::uniform();
            prior.edge_priors = Some(EdgePriors::new(
                edges
                    .iter()
                    .map(|(from, to, p)| {
                        (VariableId::from_raw(*from), VariableId::from_raw(*to), *p)
                    })
                    .collect::<Vec<_>>(),
            ));
            let tiers: Vec<Arc<[VariableId]>> = tiers
                .iter()
                .map(|tier| {
                    tier.iter().map(|id| VariableId::from_raw(*id)).collect::<Vec<_>>().into()
                })
                .collect();
            prior.soft_tiers = Some(SoftTiers::with_log_penalty(tiers, 1.0));
            let params = BayesianDiscoverParams { prior, ..BayesianDiscoverParams::default() };
            selection_question(
                [1; 32],
                &ImputationSpec::new(),
                &GraphSelectionPerImputation::new(
                    params,
                    (0..3).map(VariableId::from_raw).collect::<Vec<_>>(),
                ),
            )
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(key(a) == key(b), digest(a) == digest(b));
            }
        }
    }
}
