//! Compiled structure discovery, attribution and simulation.
//!
//! [`DiscoverySpec`] is the executable configuration of a structure search and
//! [`MechanismProgram`] the mechanism fit a fitted-model route runs. A study
//! carries one of them beside its [`CausalQuery::Discover`],
//! [`CausalQuery::Attribute`] or [`CausalQuery::Simulate`] query: compile lowers
//! the route to a complete program, preparation retains it, and an estimate runs
//! the existing search, attribution or simulation engine under the lowered
//! program's dispatch scope, leases its buffers from the admission pool before
//! allocating them, and stamps the answer with the lowered identity and the
//! executed contract.
//!
//! A discovered structure reaches a downstream study only through its review
//! gate, [`accept_discovered`], which records the search, its bounds, the data
//! snapshot it read, the discovery program and claim, and the review on the
//! [`AcceptedGraph`]. Every study prepared on that graph carries the record in
//! its contract and binds it into its program identity.
//!
//! None of these routes is a geometric support-matrix cell. They execute and
//! carry calibration status `not_measured`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimEnvelope;
use antecedent_core::{
    AttributeQuery, AttributeTarget, CanonicalWriter, CausalQuery, CausalRng, ChangeEstimator,
    ChangeMeasure, DiscoverQuery, DiscoveryMethod, ExecutionContext, InfluenceAllocation,
    MechanismChangeTest, NoiseDeclaration, ScreenWeight, SearchBounds, SearchSchedule,
    SimulateQuery, SimulationTarget, StructurePriorSpec, VariableId,
};
use antecedent_data::{
    MissingPolicy, MultiEnvironmentData, PanelData, PanelUnit, TableView, TabularData,
    TimeSeriesData,
};
use antecedent_graph::{Admg, Dag, DenseNodeId};
use antecedent_model::ValueBatch;

use crate::accepted::{AcceptedGraph, StructureProvenance};
use crate::discovery::{
    BayesianDiscoverParams, CiSoftWeight, CpdagDiscoveryResult, DagDiscoveryResult, DiscoverParams,
    ExactDagMarginals, GraphMcmcSchedule, GraphPosterior, NotearsDiscoveryResult,
    PagDiscoveryResult, RegimeAssignment, RegimeCountPolicy, RpcmciDiscoveryResult, RpcmciLearning,
    StaticCpdagDiscoveryResult, StaticDagDiscoveryResult, StaticDiscoverParams,
    StaticPagDiscoveryResult, StructureStability,
};
use crate::error::CausalError;
use crate::gcm::{
    AnomalyScores, ChangeAttributionResult, DifferenceMeasure, DistributionChangeOptions,
    FeatureRelevance, FitResampling, FittedGcm, IntrinsicAllocation, IntrinsicInfluenceQuery,
    IntrinsicInfluenceResult, IteResult, MechanismAssignment, MechanismChangeDetection,
    MechanismChangeMethod, MechanismRegistry, NoiseIndependence, PolicyValue, RobustChangeOptions,
    RootCauseRank, SelectionOptions, UnitChangeResult,
};
use crate::result::StudyResult;

/// The bytes of one `f64` cell, as a quote factor.
const CELL_BYTES: u64 = 8;

// ---------------------------------------------------------------------------
// Discovery specification
// ---------------------------------------------------------------------------

/// The executable parameter set of one search family.
#[derive(Clone, Debug)]
enum SearchParams {
    /// Static constraint- or score-based search.
    Static(StaticDiscoverParams),
    /// PCMCI-family temporal search.
    Temporal(DiscoverParams),
    /// Bayesian structure posterior.
    Bayesian(BayesianDiscoverParams),
    /// PC-skeleton screening followed by a structure posterior.
    Screened {
        /// Prior and score of the posterior.
        bayesian: BayesianDiscoverParams,
        /// Screening search.
        screen: StaticDiscoverParams,
    },
    /// A selective search: the frozen contract of a static or temporal selective adapter,
    /// optionally resumed from a retained portable state.
    Selective(Arc<selective_route::SelectiveSearch>),
}

/// The executable configuration of a structure search.
///
/// The search method and its options, the conditional-independence test, the
/// multiple-testing rule, background knowledge, multi-dataset constraints,
/// regime assignment, prior, score and MCMC schedule. [`Self::query`] states
/// the search as a [`DiscoverQuery`] whose identity covers all of them: the
/// method and bounds by value, the rest through the configuration digest.
#[derive(Clone, Debug)]
pub struct DiscoverySpec {
    method: DiscoveryMethod,
    search: SearchParams,
    ci_label: Arc<str>,
    max_lag: u32,
    schedule: Option<GraphMcmcSchedule>,
    regimes: Option<RegimeAssignment>,
    regime_learning: Option<RpcmciLearning>,
    min_regime_len: Option<usize>,
    missing: Option<MissingPolicy>,
    /// The draw limit of exact signed-uniform marginals over a partially observed last column.
    observed_draws: Option<usize>,
}

fn saturating_u32(value: usize) -> u32 {
    u32::try_from(value).unwrap_or(u32::MAX)
}

/// Per-edge inclusion probabilities of a structure prior.
type EdgeProbabilities = Arc<[(VariableId, VariableId, f64)]>;
/// Soft tier order of a structure prior, earliest tier first.
type TierOrder = Arc<[Arc<[VariableId]>]>;

/// The per-edge factors of a graph prior as the query's declared structure prior, or `None` for
/// a prior with neither a global edge probability, a per-edge map nor soft tiers.
///
/// Hard background constraints are not part of it: they enter through the configuration digest.
/// Because the query is built from the very parameters the engines run, the declared prior and
/// the executed prior cannot differ.
fn structure_prior_of(prior: &crate::discovery::GraphPrior) -> Option<StructurePriorSpec> {
    let (edges, default_edge): (EdgeProbabilities, Option<f64>) = match &prior.edge_priors {
        Some(map) => (Arc::clone(&map.edges), map.default),
        None => (Arc::from(Vec::new()), None),
    };
    let (soft_tiers, soft_tier_log_penalty): (TierOrder, Option<f64>) = match &prior.soft_tiers {
        Some(soft) if !soft.tiers.is_empty() => (Arc::clone(&soft.tiers), Some(soft.log_penalty)),
        _ => (Arc::from(Vec::new()), None),
    };
    let spec = StructurePriorSpec {
        edge_inclusion: prior.edge_inclusion,
        edges,
        default_edge,
        soft_tiers,
        soft_tier_log_penalty,
    };
    (!spec.is_empty()).then_some(spec)
}

impl DiscoverySpec {
    fn new(method: DiscoveryMethod, search: SearchParams, ci_label: impl Into<Arc<str>>) -> Self {
        let max_lag = match &search {
            SearchParams::Temporal(params) => params.max_lag,
            SearchParams::Selective(selective) => selective.max_lag(),
            SearchParams::Static(_) | SearchParams::Bayesian(_) | SearchParams::Screened { .. } => {
                0
            }
        };
        Self {
            method,
            search,
            ci_label: ci_label.into(),
            max_lag,
            schedule: None,
            regimes: None,
            regime_learning: None,
            min_regime_len: None,
            missing: None,
            observed_draws: None,
        }
    }

    /// Static PC over tabular data; returns a CPDAG.
    #[must_use]
    pub fn pc(params: StaticDiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::Pc, SearchParams::Static(params), ci_label)
    }

    /// Static FCI over tabular data; returns a PAG.
    #[must_use]
    pub fn fci(params: StaticDiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::Fci, SearchParams::Static(params), ci_label)
    }

    /// Static RFCI over tabular data; returns a PAG.
    #[must_use]
    pub fn rfci(params: StaticDiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::Rfci, SearchParams::Static(params), ci_label)
    }

    /// Greedy equivalence search (Gaussian BIC); returns a CPDAG. The screening
    /// and subset options are read from `params`.
    #[must_use]
    pub fn ges(params: StaticDiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        let method = DiscoveryMethod::Ges {
            screen_pc: params.screen_pc,
            max_subset: params.max_subset.map(saturating_u32),
        };
        Self::new(method, SearchParams::Static(params), ci_label)
    }

    /// `DirectLiNGAM`; returns a DAG.
    #[must_use]
    pub fn lingam(
        params: StaticDiscoverParams,
        prune_threshold: f64,
        ci_label: impl Into<Arc<str>>,
    ) -> Self {
        Self::new(
            DiscoveryMethod::DirectLingam { prune_threshold },
            SearchParams::Static(params),
            ci_label,
        )
    }

    /// NOTEARS continuous structure search; returns a DAG. `missing` declares
    /// the missing-value policy (`None` refuses a missing value).
    #[must_use]
    pub fn notears(
        params: StaticDiscoverParams,
        lambda: f64,
        threshold: f64,
        standardize: bool,
        missing: Option<MissingPolicy>,
        ci_label: impl Into<Arc<str>>,
    ) -> Self {
        let mut spec = Self::new(
            DiscoveryMethod::Notears { lambda, threshold, standardize },
            SearchParams::Static(params),
            ci_label,
        );
        spec.missing = missing;
        spec
    }

    /// Lagged PCMCI; returns a temporal DAG.
    #[must_use]
    pub fn pcmci(params: DiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::Pcmci, SearchParams::Temporal(params), ci_label)
    }

    /// PCMCI+; returns a temporal CPDAG.
    #[must_use]
    pub fn pcmci_plus(params: DiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::PcmciPlus, SearchParams::Temporal(params), ci_label)
    }

    /// LPCMCI; returns a temporal PAG.
    #[must_use]
    pub fn lpcmci(params: DiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::Lpcmci, SearchParams::Temporal(params), ci_label)
    }

    /// J-PCMCI+ over several environments; returns a temporal CPDAG.
    #[must_use]
    pub fn jpcmci_plus(params: DiscoverParams, ci_label: impl Into<Arc<str>>) -> Self {
        Self::new(DiscoveryMethod::JpcmciPlus, SearchParams::Temporal(params), ci_label)
    }

    /// Regime PCMCI over a supplied regime assignment; returns one temporal
    /// CPDAG per regime.
    #[must_use]
    pub fn rpcmci(
        params: DiscoverParams,
        regimes: RegimeAssignment,
        min_regime_len: Option<usize>,
        ci_label: impl Into<Arc<str>>,
    ) -> Self {
        let mut spec = Self::new(
            DiscoveryMethod::Rpcmci { min_regime_len: min_regime_len.map(saturating_u32) },
            SearchParams::Temporal(params),
            ci_label,
        );
        spec.regimes = Some(regimes);
        spec.min_regime_len = min_regime_len;
        spec
    }

    /// Learn persistent regimes from one complete series and report a temporal CPDAG
    /// per learned regime. The execution seed controls the initial partitions.
    ///
    /// # Errors
    ///
    /// Invalid count policy or search controls.
    pub fn rpcmci_learn(
        params: DiscoverParams,
        min_regime_len: Option<usize>,
        options: RpcmciLearning,
        ci_label: impl Into<Arc<str>>,
    ) -> Result<Self, CausalError> {
        options.validate()?;
        let mut spec = Self::new(
            DiscoveryMethod::Rpcmci { min_regime_len: min_regime_len.map(saturating_u32) },
            SearchParams::Temporal(params),
            ci_label,
        );
        spec.regime_learning = Some(options);
        spec.min_regime_len = min_regime_len;
        Ok(spec)
    }

    /// Exact DAG posterior by enumeration.
    #[must_use]
    pub fn exact_dag_posterior(params: BayesianDiscoverParams) -> Self {
        let prior = structure_prior_of(&params.prior);
        Self::new(
            DiscoveryMethod::ExactDagPosterior { prior },
            SearchParams::Bayesian(params),
            "none",
        )
    }

    /// Exact posterior over PAG classes of the Gaussian maximal ancestral graphs of at most four
    /// variables (latent confounding allowed), the Bayesian counterpart of FCI and RFCI.
    #[must_use]
    pub fn exact_pag_posterior(params: BayesianDiscoverParams) -> Self {
        Self::new(DiscoveryMethod::ExactPagPosterior, SearchParams::Bayesian(params), "none")
    }

    /// Metropolis posterior over PAG classes of the Gaussian maximal ancestral graphs of two to
    /// eight variables, by single-pair link moves.
    #[must_use]
    pub fn pag_mcmc(params: BayesianDiscoverParams, schedule: GraphMcmcSchedule) -> Self {
        let mut spec = Self::new(DiscoveryMethod::PagMcmc, SearchParams::Bayesian(params), "none");
        spec.schedule = Some(schedule);
        spec
    }

    /// Exact DAG posterior edge marginals.
    #[must_use]
    pub fn exact_dag_marginals(params: BayesianDiscoverParams) -> Self {
        let prior = structure_prior_of(&params.prior);
        Self::new(
            DiscoveryMethod::ExactDagMarginals { prior },
            SearchParams::Bayesian(params),
            "none",
        )
    }

    /// Exact signed-uniform edge marginals over a table whose last searched column may be
    /// partially observed.
    ///
    /// The missing cells of the last column are integrated by importance sampling of completed
    /// tables (`antecedent_discovery::observed_marginals::signed_uniform_observed_marginals`):
    /// the schedule starts at 64 completions and quadruples until the effective sample size
    /// reaches 16 and the largest edge Monte Carlo standard error is at most 0.01, up to
    /// `draws` completions. The completions are seeded by the run's master seed. The other
    /// columns must be complete and the missingness ignorable for the structural model. A
    /// fully observed table returns the exact marginals with no completion drawn.
    ///
    /// Only the exact edge marginals under the Gaussian signed-uniform score take a draw limit;
    /// any other search refuses it when it runs. A search without it is unchanged.
    #[must_use]
    pub fn with_observed_marginal_draws(mut self, draws: usize) -> Self {
        self.observed_draws = Some(draws);
        self
    }

    /// Order MCMC DAG posterior.
    #[must_use]
    pub fn order_mcmc(
        params: BayesianDiscoverParams,
        schedule: GraphMcmcSchedule,
        diagnostics_gate: bool,
    ) -> Self {
        let prior = structure_prior_of(&params.prior);
        let mut spec = Self::new(
            DiscoveryMethod::OrderMcmc { diagnostics_gate, prior },
            SearchParams::Bayesian(params),
            "none",
        );
        spec.schedule = Some(schedule);
        spec
    }

    /// Structure MCMC DAG posterior.
    #[must_use]
    pub fn structure_mcmc(params: BayesianDiscoverParams, schedule: GraphMcmcSchedule) -> Self {
        let prior = structure_prior_of(&params.prior);
        let mut spec = Self::new(
            DiscoveryMethod::StructureMcmc { prior },
            SearchParams::Bayesian(params),
            "none",
        );
        spec.schedule = Some(schedule);
        spec
    }

    /// PC-skeleton screening followed by structure MCMC.
    #[must_use]
    pub fn ci_screened_posterior(
        params: BayesianDiscoverParams,
        screen: StaticDiscoverParams,
        schedule: GraphMcmcSchedule,
        soft_weight: CiSoftWeight,
        ci_label: impl Into<Arc<str>>,
    ) -> Self {
        let weight = match soft_weight {
            CiSoftWeight::None => ScreenWeight::None,
            CiSoftWeight::BayesFactor => ScreenWeight::BayesFactor,
            CiSoftWeight::PosteriorDependence => ScreenWeight::PosteriorDependence,
        };
        let prior = structure_prior_of(&params.prior);
        let mut spec = Self::new(
            DiscoveryMethod::CiScreenedPosterior { weight, prior },
            SearchParams::Screened { bayesian: params, screen },
            ci_label,
        );
        spec.schedule = Some(schedule);
        spec
    }

    /// CI screen of every variable, then exact edge marginals of the `focus` variables'
    /// skeleton neighbourhood (at most `max_variables`) with the screen as a per-edge prior.
    /// The marginals are conditional on the screen.
    #[must_use]
    pub fn screened_exact_marginals(
        params: BayesianDiscoverParams,
        screen: StaticDiscoverParams,
        focus: impl Into<Arc<[VariableId]>>,
        max_variables: u32,
        in_probability: f64,
        out_probability: f64,
        ci_label: impl Into<Arc<str>>,
    ) -> Self {
        let prior = structure_prior_of(&params.prior);
        Self::new(
            DiscoveryMethod::ScreenedExactMarginals {
                focus: focus.into(),
                max_variables,
                in_probability,
                out_probability,
                prior,
            },
            SearchParams::Screened { bayesian: params, screen },
            ci_label,
        )
    }

    /// Bounded-lag DBN template posterior.
    #[must_use]
    pub fn dbn_posterior(
        params: BayesianDiscoverParams,
        max_lag: u32,
        force_mcmc: bool,
        schedule: GraphMcmcSchedule,
    ) -> Self {
        let prior = structure_prior_of(&params.prior);
        let mut spec = Self::new(
            DiscoveryMethod::DbnPosterior { force_mcmc, prior },
            SearchParams::Bayesian(params),
            "none",
        );
        spec.max_lag = max_lag;
        spec.schedule = Some(schedule);
        spec
    }

    /// The posterior over Markov equivalence classes this DAG-posterior search induces.
    ///
    /// The search runs unchanged; every DAG it lists is replaced by its CPDAG and the mass
    /// of the DAGs that share one is summed, so the answer is a posterior whose atoms are
    /// classes. The base must list its graphs: an exact, order-MCMC, structure-MCMC or
    /// CI-screened posterior. Any other base is refused when the study compiles.
    #[must_use]
    pub fn equivalence_classes(self) -> Self {
        let method = DiscoveryMethod::ClassPosterior { base: Box::new(self.method.clone()) };
        Self { method, ..self }
    }

    /// The sampling distribution of this frequentist search over `replicates` resamples.
    ///
    /// The search is re-run on resamples drawn under the study's declared sampling design
    /// (independent subjects: rows; a dependent series: circular blocks; a panel: whole
    /// units), and the answer tabulates how often each node pair was adjacent, carried each
    /// pair of endpoint marks, and how often each whole structure came back. The base is PC,
    /// FCI, RFCI, GES, `DirectLiNGAM`, NOTEARS, PCMCI or PCMCI+; any other base is refused
    /// when the study compiles.
    #[must_use]
    pub fn bootstrap_stability(self, replicates: u32) -> Self {
        let method =
            DiscoveryMethod::BootstrapStability { base: Box::new(self.method.clone()), replicates };
        Self { method, ..self }
    }

    /// The search method.
    #[must_use]
    pub const fn method(&self) -> &DiscoveryMethod {
        &self.method
    }

    /// The same configuration with the wrapper removed: the search a class posterior
    /// collapses or a stability search re-runs.
    pub(crate) fn unwrapped(&self) -> Option<Self> {
        match &self.method {
            DiscoveryMethod::ClassPosterior { base }
            | DiscoveryMethod::BootstrapStability { base, .. } => {
                Some(Self { method: (**base).clone(), ..self.clone() })
            }
            _ => None,
        }
    }

    /// The regime labels of a regime-PCMCI search.
    pub(crate) fn regime_assignment(&self) -> Option<&RegimeAssignment> {
        self.regimes.as_ref()
    }

    /// The same search over other regime labels.
    pub(crate) fn with_regime_assignment(&self, regimes: RegimeAssignment) -> Self {
        Self { regimes: Some(regimes), ..self.clone() }
    }

    /// The parameters of a PCMCI-family temporal search, or `None` for any other search.
    pub(crate) const fn temporal_params(&self) -> Option<&DiscoverParams> {
        match &self.search {
            SearchParams::Temporal(params) => Some(params),
            SearchParams::Static(_)
            | SearchParams::Bayesian(_)
            | SearchParams::Screened { .. }
            | SearchParams::Selective(_) => None,
        }
    }

    /// The minimum regime length a regime-PCMCI search declared.
    pub(crate) const fn min_regime_len(&self) -> Option<usize> {
        self.min_regime_len
    }

    /// Resamples a stability search draws, or `None` for any other search.
    pub(crate) const fn stability_replicates(&self) -> Option<u32> {
        match &self.method {
            DiscoveryMethod::BootstrapStability { replicates, .. } => Some(*replicates),
            _ => None,
        }
    }

    /// The marginal-likelihood name a Bayesian search's program declares: the Gaussian BIC
    /// score unless the posterior was built under the Laplace-noise score.
    pub(crate) fn score_label(&self) -> &'static str {
        let family = match &self.search {
            SearchParams::Bayesian(params) | SearchParams::Screened { bayesian: params, .. } => {
                Some(params.score_family)
            }
            _ => None,
        };
        if matches!(self.method, DiscoveryMethod::ExactPagPosterior | DiscoveryMethod::PagMcmc) {
            return "discovery.gaussian_mag_bic_marginal";
        }
        match family {
            Some(antecedent_state::GraphScoreFamily::GaussianSignedUniform) => SIGNED_UNIFORM_SCORE,
            Some(antecedent_state::GraphScoreFamily::LaplaceBic) => {
                "discovery.laplace_bic_marginal"
            }
            _ => "discovery.gaussian_bic_marginal",
        }
    }

    /// The label of the conditional-independence test (`none` for a search that tests nothing).
    #[must_use]
    pub fn ci_label(&self) -> &str {
        &self.ci_label
    }

    /// The checked query this search answers over `variables`.
    ///
    /// # Errors
    ///
    /// Returns a typed query error when the variables, method, or bounds are invalid.
    /// No configuration identity is produced for an invalid declaration.
    pub fn query(
        &self,
        variables: impl Into<Arc<[VariableId]>>,
    ) -> Result<DiscoverQuery, antecedent_core::QueryError> {
        let mut query = DiscoverQuery::new(variables, self.method.clone(), self.bounds());
        query.validate()?;
        if let SearchParams::Bayesian(params) | SearchParams::Screened { bayesian: params, .. } =
            &self.search
            && params.score_family == antecedent_state::GraphScoreFamily::GaussianSignedUniform
        {
            let method = match &self.method {
                DiscoveryMethod::ClassPosterior { base } => base.as_ref(),
                method => method,
            };
            let possible = query.variables.len() - 1;
            if !matches!(
                method,
                DiscoveryMethod::ExactDagPosterior { .. }
                    | DiscoveryMethod::ExactDagMarginals { .. }
            ) || params.prior.constraints.max_parents.unwrap_or(possible).min(possible) > 3
            {
                return Err(antecedent_core::QueryError::InvalidDiscover(
                    antecedent_core::DiscoverFault::SignedUniformScope,
                ));
            }
        }
        query.bounds.configuration = self.configuration();
        Ok(query)
    }

    fn bounds(&self) -> SearchBounds {
        let (alpha, max_cond_size) = match &self.search {
            SearchParams::Static(params) => (params.alpha, saturating_u32(params.max_cond_size)),
            SearchParams::Temporal(params) => (params.alpha, saturating_u32(params.max_cond_size)),
            SearchParams::Screened { screen, .. } => {
                (screen.alpha, saturating_u32(screen.max_cond_size))
            }
            SearchParams::Selective(selective) => {
                let constraints = selective.constraints();
                (constraints.alpha, saturating_u32(constraints.max_cond_size))
            }
            // A posterior that tests nothing has no significance level; zero states it.
            SearchParams::Bayesian(_) => (0.0, 0),
        };
        SearchBounds {
            alpha,
            max_cond_size,
            max_lag: self.max_lag,
            schedule: self.schedule.map(|schedule| SearchSchedule {
                chains: schedule.n_chains,
                warmup: schedule.n_warmup,
                draws: schedule.n_draws,
                thin: schedule.thin,
            }),
            configuration: [0; 32],
        }
    }

    /// Digest of everything the search runs that the method and bounds do not
    /// state by value.
    ///
    /// The fdr, prior, score-family and multi-dataset settings are written as their `Debug`
    /// text. That text is part of the identities already issued: the historical-identity tests
    /// in this file pin the digests and fail on any drift in it, so they guard it. Changing it
    /// needs an identity migration.
    #[allow(clippy::too_many_lines, reason = "one field per search setting, in a fixed order")]
    fn configuration(&self) -> [u8; 32] {
        fn knowledge(
            writer: &mut CanonicalWriter,
            knowledge: &crate::discovery::BackgroundKnowledge,
        ) {
            if knowledge.is_empty() {
                writer.word(0);
            } else {
                writer.word(1).bytes(&knowledge.identity());
            }
        }
        fn static_params(writer: &mut CanonicalWriter, params: &StaticDiscoverParams) {
            writer
                .text("static")
                .text(&format!("{:?}", params.fdr))
                .word(u64::from(params.screen_pc))
                .opt_word(params.max_subset.map(|value| value as u64));
            knowledge(writer, &params.knowledge);
        }
        fn uses_ges(method: &DiscoveryMethod) -> bool {
            match method {
                DiscoveryMethod::Ges { .. } => true,
                DiscoveryMethod::BootstrapStability { base, .. } => uses_ges(base),
                _ => false,
            }
        }
        fn uses_dag_bic(method: &DiscoveryMethod) -> bool {
            match method {
                DiscoveryMethod::Ges { .. }
                | DiscoveryMethod::ExactDagPosterior { .. }
                | DiscoveryMethod::ExactDagMarginals { .. }
                | DiscoveryMethod::OrderMcmc { .. }
                | DiscoveryMethod::StructureMcmc { .. }
                | DiscoveryMethod::CiScreenedPosterior { .. }
                | DiscoveryMethod::ScreenedExactMarginals { .. }
                | DiscoveryMethod::DbnPosterior { .. } => true,
                DiscoveryMethod::ClassPosterior { base }
                | DiscoveryMethod::BootstrapStability { base, .. } => uses_dag_bic(base),
                _ => false,
            }
        }
        let mut writer = CanonicalWriter::new("antecedent.discovery_configuration");
        writer.text(&self.ci_label);
        match &self.search {
            SearchParams::Static(params) => static_params(&mut writer, params),
            SearchParams::Temporal(params) => {
                writer
                    .text("temporal")
                    .text(&format!("{:?}", params.fdr))
                    .text(&format!("{:?}", params.multi_dataset));
                knowledge(&mut writer, &params.knowledge);
            }
            SearchParams::Bayesian(params) => {
                writer
                    .text("bayesian")
                    .text(&format!("{:?}", params.prior))
                    .text(&format!("{:?}", params.score_family));
            }
            SearchParams::Screened { bayesian, screen } => {
                writer
                    .text("screened")
                    .text(&format!("{:?}", bayesian.prior))
                    .text(&format!("{:?}", bayesian.score_family));
                static_params(&mut writer, screen);
            }
            SearchParams::Selective(selective) => selective.write(&mut writer),
        }
        // The historical Insert-Turn-Delete search is a different program.
        if uses_ges(&self.method) {
            writer.text("ges.schedule.insert-delete.v2");
        }
        let gaussian_score = match &self.search {
            SearchParams::Static(_) => uses_ges(&self.method),
            SearchParams::Bayesian(params) => {
                params.score_family == antecedent_state::GraphScoreFamily::GaussianBic
            }
            SearchParams::Screened { bayesian, .. } => {
                bayesian.score_family == antecedent_state::GraphScoreFamily::GaussianBic
            }
            SearchParams::Temporal(_) | SearchParams::Selective(_) => false,
        };
        if gaussian_score && uses_dag_bic(&self.method) {
            writer.text("antecedent.discovery.gaussian_bic.coefficients_and_variance.v2");
        }
        if matches!(&self.search, SearchParams::Bayesian(params)
            if params.score_family == antecedent_state::GraphScoreFamily::GaussianSignedUniform)
        {
            writer.text("antecedent.discovery.gaussian_signed_uniform.zero_intercept.unit_noise.independent_signed_half_to_one.v1");
        }
        match &self.regimes {
            Some(assignment) => {
                writer.word(1).word(assignment.regimes.len() as u64);
                for regime in assignment.regimes.iter() {
                    writer.word(u64::from(regime.raw()));
                }
            }
            None => {
                writer.word(0);
            }
        }
        writer.opt_word(self.min_regime_len.map(|value| value as u64));
        if let Some(options) = self.regime_learning {
            writer.text("rpcmci.learn.duration.classification_bic.v1");
            match options.count {
                RegimeCountPolicy::Fixed(count) => writer.text("fixed").word(u64::from(count)),
                RegimeCountPolicy::Bic { max_regimes } => {
                    writer.text("bic").word(u64::from(max_regimes))
                }
            };
            writer
                .word(u64::from(options.starts))
                .word(u64::from(options.max_iterations))
                .word(options.switch_penalty.to_bits());
        }
        writer.opt_text(self.missing.map(MissingPolicy::name));
        // Written only when declared: a search without it keeps the digest it always had.
        if let Some(draws) = self.observed_draws {
            writer.text("observed_marginals.signed_uniform.importance").word(draws as u64);
        }
        writer.finish()
    }

    /// Refuse a spec that does not state `query`.
    pub(crate) fn check_query(&self, query: &DiscoverQuery) -> Result<(), CausalError> {
        query.validate().map_err(CausalError::from)?;
        if self.query(Arc::clone(&query.variables)).map_err(CausalError::from)? != *query {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "the discovery specification does not state the study's {} query: the method, \
                 bounds or configuration differ",
                query.method.id()
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Mechanism program
// ---------------------------------------------------------------------------

/// How a fitted-model route obtains its mechanisms: the candidate families,
/// the per-node constraints and validation splits of the held-out selection,
/// and optionally a fit already made on the same rows.
///
/// The route fits through the compiler: every node's family is selected by its
/// held-out score on the declared splits, and the selection record of every
/// node is published on the result. A supplied fit is reused only on the rows
/// it was fitted on (by content digest); any other rows are refitted under the
/// same program.
#[derive(Clone, Debug)]
pub struct MechanismProgram {
    registry: MechanismRegistry,
    options: SelectionOptions,
    candidates: Option<Arc<[Arc<str>]>>,
    prefit: Option<(Arc<FittedGcm>, [u8; 32])>,
    /// Variables whose fitted mechanism the caller replaced with its own code.
    wrapped: Option<Arc<[Arc<str>]>>,
}

// A user-supplied mechanism is only ever called through a boundary that contains its panic and
// publishes no partially updated state, so the program may be shared across an unwind boundary.
impl std::panic::RefUnwindSafe for MechanismProgram {}

// The fitted mechanisms a payload may carry include user-supplied ones. They are only called
// through a boundary that contains a panic and publishes no partially updated state, so a
// payload may be shared across an unwind boundary.
impl std::panic::RefUnwindSafe for DiscoveryPayload {}
impl std::panic::RefUnwindSafe for AttributionPayload {}
impl std::panic::RefUnwindSafe for SimulationPayload {}
impl std::panic::UnwindSafe for DiscoveryPayload {}
impl std::panic::UnwindSafe for AttributionPayload {}
impl std::panic::UnwindSafe for SimulationPayload {}

impl Default for MechanismProgram {
    fn default() -> Self {
        Self::standard()
    }
}

/// Canonical encoding of the selection options that shape a mechanism program's label.
trait EncodeSelectionOptions {
    fn encode_canonical(&self, writer: &mut CanonicalWriter);
}

impl EncodeSelectionOptions for antecedent_model::SelectionOptions {
    fn encode_canonical(&self, writer: &mut CanonicalWriter) {
        use antecedent_core::CanonicalEncode;
        let constraints: Vec<_> = self
            .constraints
            .iter()
            .map(|(variable, constraint)| {
                (
                    *variable,
                    constraint.allowed.as_ref().map(|allowed| {
                        antecedent_core::canonical_order::set(
                            allowed.iter().map(|family| family.id()).collect::<Vec<&str>>(),
                        )
                    }),
                    antecedent_core::canonical_order::set(
                        constraint.excluded.iter().map(|family| family.id()).collect::<Vec<&str>>(),
                    ),
                    constraint.required.map(antecedent_model::MechanismFamily::id),
                )
            })
            .collect();
        writer.sorted_set(constraints, |writer, (variable, allowed, excluded, required)| {
            variable.encode(writer);
            match allowed {
                Some(allowed) => {
                    writer.word(1).text_set(allowed);
                }
                None => {
                    writer.word(0);
                }
            }
            writer.text_set(excluded);
            writer.opt_text(*required);
        });
        writer.text(self.splits.id());
        if let antecedent_model::ValidationSplits::TimeOrdered { purge } = self.splits {
            writer.word(purge as u64);
        }
    }
}

impl MechanismProgram {
    /// The standard candidate registry, selected by best held-out score on shuffled folds.
    #[must_use]
    pub fn standard() -> Self {
        Self {
            registry: MechanismRegistry::standard(),
            options: SelectionOptions::default(),
            candidates: None,
            prefit: None,
            wrapped: None,
        }
    }

    /// The families `candidates` name (see [`crate::gcm::candidate_families`]),
    /// narrowed per node and scored on the splits `options` declares.
    ///
    /// # Errors
    ///
    /// An unknown token or an empty list (`mechanism_candidates_invalid`).
    pub fn from_candidates(
        candidates: &[&str],
        options: SelectionOptions,
    ) -> Result<Self, CausalError> {
        Ok(Self {
            registry: crate::gcm::registry_from_candidates(candidates)?,
            options,
            candidates: Some(candidates.iter().map(|token| Arc::from(*token)).collect()),
            prefit: None,
            wrapped: None,
        })
    }

    /// The standard registry under `options`.
    #[must_use]
    pub fn with_options(mut self, options: SelectionOptions) -> Self {
        self.options = options;
        self
    }

    /// Reuse `fitted`, made under this program on `rows`, whenever the route
    /// executes on those same rows.
    #[must_use]
    pub fn with_prefit(mut self, fitted: Arc<FittedGcm>, rows: &TabularData) -> Self {
        self.prefit = Some((fitted, rows.storage().content_digest()));
        self
    }

    /// Reuse `fitted`, made under this program on `rows` and then with the
    /// mechanisms of `wrapped` replaced by caller code. The route never
    /// refits such a model: on any other rows it refuses. The wrapped
    /// variables enter the program's label, so the program identity says that
    /// caller code, not a fitted family, produced those mechanisms.
    #[must_use]
    pub fn with_wrapped_prefit(
        mut self,
        fitted: Arc<FittedGcm>,
        rows: &TabularData,
        wrapped: &[&str],
    ) -> Self {
        let names: Vec<Arc<str>> = antecedent_core::canonical_order::set(
            wrapped.iter().map(|name| Arc::from(*name)).collect(),
        );
        self.prefit = Some((fitted, rows.storage().content_digest()));
        self.wrapped = Some(Arc::from(names));
        self
    }

    /// Whether the program is the standard registry with default selection.
    fn is_standard(&self) -> bool {
        self.candidates.is_none()
            && self.wrapped.is_none()
            && self.options == SelectionOptions::default()
    }

    /// Whether the program selects from the candidate set the compiled counterfactual route
    /// fits (the standard families plus the heterogeneity-capable ones) under the default
    /// selection rule, with no caller-wrapped mechanism.
    #[doc(hidden)]
    #[must_use]
    pub fn matches_counterfactual_route(&self) -> bool {
        let route = MechanismRegistry::with_heterogeneity_families();
        self.wrapped.is_none()
            && self.options == SelectionOptions::default()
            && self.registry.continuous == route.continuous
            && self.registry.discrete == route.discrete
    }

    /// Stable label of the candidate set and selection rule, for the
    /// statistical program's mechanism slots.
    #[must_use]
    pub fn label(&self) -> String {
        if self.is_standard() {
            return "gcm.registry.standard.best_score".to_owned();
        }
        let mut writer = CanonicalWriter::new("antecedent.mechanism_program");
        match &self.candidates {
            Some(tokens) => {
                writer.word(tokens.len() as u64);
                for token in tokens.iter() {
                    writer.text(token);
                }
            }
            None => {
                writer.word(0);
            }
        }
        self.options.encode_canonical(&mut writer);
        if let Some(wrapped) = &self.wrapped {
            writer.texts(&wrapped[..]);
            return format!("gcm.registry.wrapped.{}", &writer.finish_hex()[..16]);
        }
        format!("gcm.registry.declared.{}", &writer.finish_hex()[..16])
    }

    /// Whether the retained fit implements the destination's mechanism declaration.
    pub(super) fn permits_fit_reuse(&self, destination: &Self) -> bool {
        if self.label() != destination.label() {
            return false;
        }
        if self.wrapped.is_none() && destination.wrapped.is_none() {
            return true;
        }
        match (&self.prefit, &destination.prefit) {
            (Some((source, source_rows)), Some((target, target_rows))) => {
                source_rows == target_rows && Arc::ptr_eq(source, target)
            }
            _ => false,
        }
    }

    /// Fit the program's mechanisms to `data` on `graph`, reusing the supplied
    /// fit on the rows it was made on.
    pub(crate) fn fit(
        &self,
        graph: &Dag,
        data: &TabularData,
    ) -> Result<Arc<FittedGcm>, CausalError> {
        if let Some((fitted, rows)) = &self.prefit
            && *rows == data.storage().content_digest()
        {
            return Ok(Arc::clone(fitted));
        }
        if self.wrapped.is_some() {
            return Err(crate::compile_reason!(
                "invalid_argument",
                "a model with caller-wrapped mechanisms runs only on the rows it was fitted on; \
                 refit and wrap it on these rows"
            ));
        }
        let fitted = if self.is_standard() {
            crate::gcm::fit_gcm_internal(graph.clone(), data)?
        } else {
            crate::gcm::fit_gcm_with_internal(graph.clone(), data, &self.registry, &self.options)?
        };
        Ok(Arc::new(fitted))
    }
}

// ---------------------------------------------------------------------------
// Typed answers
// ---------------------------------------------------------------------------

/// What a compiled structure search returned: the search engine's own result.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum DiscoveredStructure {
    /// PC or GES: a static CPDAG and its review.
    StaticCpdag(StaticCpdagDiscoveryResult),
    /// FCI or RFCI: a static PAG and its review.
    StaticPag(StaticPagDiscoveryResult),
    /// `DirectLiNGAM`: a static DAG and its review.
    StaticDag(StaticDagDiscoveryResult),
    /// NOTEARS: a static DAG review with its soft weights and row accounting.
    Notears(NotearsDiscoveryResult),
    /// PCMCI: a temporal DAG and its review.
    TemporalDag(DagDiscoveryResult),
    /// PCMCI+ or J-PCMCI+: a temporal CPDAG and its review.
    TemporalCpdag(CpdagDiscoveryResult),
    /// LPCMCI: a temporal PAG and its review.
    TemporalPag(PagDiscoveryResult),
    /// RPCMCI: one temporal CPDAG per regime.
    Regimes(RpcmciDiscoveryResult),
    /// A posterior over structures.
    Posterior(GraphPosterior),
    /// Exact posterior edge marginals.
    EdgeMarginals(ExactDagMarginals),
    /// The sampling distribution of a frequentist search over resamples.
    Stability(StructureStability),
    /// The sampling distribution of regime PCMCI: one table per labelled regime.
    RegimeStability(Vec<(antecedent_core::RegimeId, StructureStability)>),
    /// Exact signed-uniform edge marginals with a partially observed last column integrated
    /// out ([`DiscoverySpec::with_observed_marginal_draws`]).
    ObservedMarginals(antecedent_discovery::observed_marginals::ObservedMarginals),
    /// A selective search: the outcome its adapter retained, what the request reused, and the
    /// portable state to resume from ([`DiscoverySpec::selective_static`],
    /// [`DiscoverySpec::selective_temporal`]).
    Selective(Box<SelectiveSearchResult>),
}

impl DiscoveredStructure {
    /// Algorithm id the engine recorded.
    #[must_use]
    pub fn algorithm_id(&self) -> Option<&str> {
        match self {
            Self::StaticCpdag(result) => Some(&*result.algorithm.id),
            Self::StaticPag(result) => Some(&*result.algorithm.id),
            Self::StaticDag(result) => Some(&*result.algorithm.id),
            Self::Notears(result) => Some(&*result.discovery.algorithm.id),
            Self::TemporalDag(result) => Some(&*result.algorithm.id),
            Self::TemporalCpdag(result) => Some(&*result.algorithm.id),
            Self::TemporalPag(result) => Some(&*result.algorithm.id),
            Self::Regimes(result) => Some(&*result.algorithm.id),
            Self::Posterior(posterior) => posterior.algorithm().map(|algorithm| &**algorithm),
            Self::EdgeMarginals(marginals) => Some(if marginals.conditional_on_screen.is_some() {
                "screened_exact_marginals"
            } else {
                "exact_dag_marginals"
            }),
            Self::Stability(_) | Self::RegimeStability(_) => Some("bootstrap_stability"),
            Self::ObservedMarginals(_) => Some("signed_uniform_observed_marginals"),
            Self::Selective(_) => Some("selective_discovery"),
        }
    }

    /// Pending marks the review artifact lists before acceptance.
    #[must_use]
    pub fn pending_marks(&self) -> u64 {
        let count = match self {
            Self::StaticCpdag(result) => result.review.pending_edges.len(),
            Self::StaticPag(result) => result.review.pending_circles.len(),
            Self::StaticDag(result) => result.review.pending_edges.len(),
            Self::Notears(result) => result.discovery.review.pending_edges.len(),
            Self::TemporalDag(result) => result.review.pending_edges.len(),
            Self::TemporalCpdag(result) => result.review.pending_edges.len(),
            Self::TemporalPag(result) => result.review.pending_circles.len(),
            Self::Regimes(_)
            | Self::Posterior(_)
            | Self::EdgeMarginals(_)
            | Self::Stability(_)
            | Self::RegimeStability(_)
            | Self::ObservedMarginals(_)
            | Self::Selective(_) => 0,
        };
        count as u64
    }

    /// Accept one structure through its review gate.
    ///
    /// `accept_discovered` auto-accepts what the review allows: pending
    /// directed edges are accepted, and the undirected marks of a CPDAG and the
    /// circle marks of a PAG stay class information. `false` refuses with
    /// `ReviewRequired` while anything is pending.
    ///
    /// # Errors
    ///
    /// `ReviewRequired` for pending marks; `route_not_supported` for a regime
    /// collection, a structure posterior or edge marginals, which are not one structure.
    pub fn accept(&self, accept_discovered: bool) -> Result<AcceptedGraph, CausalError> {
        let accepted = match self {
            Self::StaticDag(result) => {
                let review = result.review.clone();
                let review = if accept_discovered { review.accept_all() } else { review };
                AcceptedGraph::accept(review)?
            }
            Self::Notears(result) => {
                let review = result.discovery.review.clone();
                let review = if accept_discovered { review.accept_all() } else { review };
                AcceptedGraph::accept(review)?
            }
            Self::StaticCpdag(result) => {
                let mut review = result.review.clone();
                if accept_discovered {
                    review.pending_edges = Arc::from([]);
                }
                AcceptedGraph::accept(review)?
            }
            Self::StaticPag(result) => {
                if accept_discovered {
                    AcceptedGraph::pag(result.evidence.graph.clone())
                } else {
                    AcceptedGraph::accept(result.review.clone())?
                }
            }
            Self::TemporalDag(result) => {
                let pending = crate::review::PendingGraphReview::new(result.review.clone());
                let pending = if accept_discovered { pending.accept_all() } else { pending };
                pending.finish()?
            }
            Self::TemporalCpdag(result) => {
                let pending = crate::review::PendingCpdagReview::new(result.review.clone());
                let pending =
                    if accept_discovered { pending.accept_all_directed() } else { pending };
                pending.finish()?
            }
            Self::TemporalPag(result) => {
                if accept_discovered {
                    AcceptedGraph::temporal_pag(result.evidence.graph.clone())
                } else {
                    AcceptedGraph::accept(result.review.clone())?
                }
            }
            Self::Regimes(_)
            | Self::Posterior(_)
            | Self::EdgeMarginals(_)
            | Self::ObservedMarginals(_) => {
                return Err(crate::unsupported_reason!(
                    "route_not_supported",
                    "a regime collection, structure posterior or edge marginals is not one \
                     structure; analyse a posterior with StudyBuilder::graph_posterior, or \
                     accept one regime's graph"
                ));
            }
            Self::Selective(_) => {
                return Err(crate::unsupported_reason!(
                    "route_not_supported",
                    "a selective outcome becomes a graph through its own acceptance: declare \
                     the acceptance and any completion with \
                     analysis::selective_discovery::accepted_graph_stage_identity"
                ));
            }
            Self::Stability(_) | Self::RegimeStability(_) => {
                return Err(crate::unsupported_reason!(
                    "route_not_supported",
                    "a stability table is the sampling distribution of a search, not one \
                     structure; accept the structure the search returns on the full sample by \
                     running that search itself, and read this table beside it"
                ));
            }
        };
        Ok(match self.algorithm_id() {
            Some(algorithm) => accepted.with_discovery_algorithm(algorithm),
            None => accepted,
        })
    }
}

pub(crate) const SIGNED_UNIFORM_SCORE: &str =
    "discovery.gaussian_signed_uniform_unit_noise_marginal";

/// The answer of a compiled structure search.
#[derive(Clone, Debug)]
pub struct DiscoveryPayload {
    /// The search engine's result.
    pub structure: DiscoveredStructure,
    /// The query the search answered.
    pub query: DiscoverQuery,
}

/// What a compiled attribution returned.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AttributionOutcome {
    /// Intrinsic causal influence of the upstream noise terms.
    IntrinsicInfluence(IntrinsicInfluenceResult),
    /// Distribution-change attribution with its components ranked as root causes.
    RootCauses {
        /// The change attribution.
        attribution: ChangeAttributionResult,
        /// Components ranked by their contribution.
        ranks: Vec<RootCauseRank>,
    },
    /// Distribution-change attribution or path decomposition.
    Change(ChangeAttributionResult),
    /// Interventional feature relevance.
    FeatureRelevance(Vec<FeatureRelevance>),
    /// Anomaly scores per target.
    Anomaly(Vec<AnomalyScores>),
    /// Per-unit change attribution.
    UnitChange(UnitChangeResult),
    /// Mechanism-change detections.
    MechanismChange(Vec<MechanismChangeDetection>),
    /// Population do-contrast of one parent on one child with its paired Monte Carlo error.
    PopulationDoContrast(crate::gcm::PopulationDoContrast),
}

/// The answer of a compiled attribution and the mechanisms it ran on.
#[derive(Clone, Debug)]
pub struct AttributionPayload {
    /// The attribution.
    pub outcome: AttributionOutcome,
    /// Per-node mechanism selection record of the fit the attribution ran on.
    pub mechanisms: Arc<[MechanismAssignment]>,
}

/// What a compiled simulation returned.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum SimulationOutcome {
    /// Interventional draws.
    Sample(ValueBatch),
    /// Model-based policy value with its Monte Carlo error.
    PolicyValue(PolicyValue),
    /// Unit-level effects after abduction.
    UnitEffects(IteResult),
    /// Interventional draws with the exogenous noise that produced them.
    NoiseSample {
        /// The draws.
        draws: ValueBatch,
        /// The noise, replayable through [`SimulationTarget::NoiseReplay`].
        noise: crate::gcm::NoiseTable,
    },
    /// Counterfactual values of the factual rows (world × node × unit).
    Counterfactual(crate::gcm::CounterfactualResult),
    /// Realised values of every step of a rollout or panel replay.
    Temporal(crate::gcm::TemporalPath),
    /// The nested counterfactual mean over the study's rows.
    NestedCounterfactual(f64),
}

/// The answer of a compiled simulation and the mechanisms it ran on.
#[derive(Clone, Debug)]
pub struct SimulationPayload {
    /// The simulation.
    pub outcome: SimulationOutcome,
    /// Per-node mechanism selection record of the fit the simulation ran on.
    pub mechanisms: Arc<[MechanismAssignment]>,
}

/// The terminal step of a rollout as a declared law.
///
/// Rows of the step are the draws and nodes are the coordinates. An empty schedule is the
/// observed regime. A schedule is part of the regime. `None` when the terminal step is empty
/// or not finite.
#[must_use]
pub fn declared_temporal_law(
    path: &crate::gcm::TemporalPath,
    schedule: Option<&antecedent_core::InterventionSequence>,
) -> Option<antecedent_stats::result_law::DeclaredLaw> {
    use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};
    use antecedent_stats::result_law::{
        AlignmentKey, Basis, ColumnCoordinate, Coordinates, DeclaredLaw, DrawsLaw, LawDeclaration,
        LawEvidence, LawParts, OperationOrigin, ProviderSource, QuantityCoordinates, Reading,
        Regime, ResultLaw, Subject, VariableRole,
    };

    let step = path.steps.last()?;
    if step.n_rows == 0 || step.n_nodes == 0 {
        return None;
    }
    let mut values = Vec::with_capacity(step.n_rows.saturating_mul(step.n_nodes));
    for row in 0..step.n_rows {
        for node in 0..step.n_nodes {
            let value = *step.column(node).ok()?.get(row)?;
            if !value.is_finite() {
                return None;
            }
            values.push(value);
        }
    }
    let draws = DrawsLaw::new(values, step.n_nodes, None, AlignmentKey::Unaligned).ok()?;
    let schedule_digest = schedule.filter(|schedule| !schedule.is_empty()).map(|schedule| {
        let mut writer = CanonicalWriter::new("antecedent.temporal_rollout.schedule.v1");
        writer.word(schedule.steps.len() as u64);
        for step in schedule.steps.iter() {
            step.intervention.encode(&mut writer);
            step.temporal.encode(&mut writer);
        }
        SemanticDigest::from_bytes(writer.finish())
    });
    let regime = match schedule_digest {
        Some(digest) => Regime::with_schedule(digest),
        None => Regime::observed(),
    };
    let tag = |name: &str, word: u64| {
        let mut writer = CanonicalWriter::new(name);
        writer.word(word);
        SemanticDigest::from_bytes(writer.finish())
    };
    let quantity = QuantityCoordinates {
        population: tag("antecedent.temporal_rollout.population.v1", 1),
        regime,
        horizon: tag("antecedent.temporal_rollout.horizon.v1", path.steps.len() as u64),
        functional: tag("antecedent.temporal_rollout.functional.v1", 1),
        units: tag("antecedent.temporal_rollout.units.v1", 1),
    };
    let columns = (0..step.n_nodes)
        .map(|node| {
            ColumnCoordinate::new(quantity)
                .with_variable(format!("node{node}"))
                .with_role(VariableRole::Outcome)
        })
        .collect();
    let coordinates = Coordinates::per_column(columns).ok()?;
    let identity = {
        let mut writer = CanonicalWriter::new("antecedent.temporal_rollout.law.v1");
        writer.word(path.n_rows as u64).word(path.n_nodes as u64).word(path.steps.len() as u64);
        if let Some(digest) = schedule_digest {
            writer.presence(true).bytes(digest.as_bytes());
        } else {
            writer.presence(false);
        }
        SemanticDigest::from_bytes(writer.finish())
    };
    let mechanism = tag("antecedent.temporal_rollout.mechanism.v1", 1);
    let declaration = LawDeclaration::new(LawParts {
        declaration: identity,
        coordinates,
        provider: mechanism,
        source: ProviderSource::Native { mechanism_version: mechanism },
        reading: if regime.is_observed() {
            Reading::Observational
        } else {
            Reading::Interventional
        },
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence: LawEvidence::undeclared(),
    })
    .ok()?;
    DeclaredLaw::new(ResultLaw::Draws(draws), declaration, OperationOrigin::Form).ok()
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

/// The data a structure search reads.
pub(crate) enum DiscoverData<'a> {
    /// Static rows.
    Tabular(&'a TabularData),
    /// One time series.
    Series(&'a TimeSeriesData),
    /// The units of a panel, each its own series.
    Panel(&'a PanelData),
    /// Several environments' series.
    MultiEnv(&'a MultiEnvironmentData),
}

impl<'a> From<&'a super::builder::DataInput> for DiscoverData<'a> {
    fn from(input: &'a super::builder::DataInput) -> Self {
        use super::builder::DataInput;
        match input {
            DataInput::Tabular(data) => Self::Tabular(data),
            DataInput::Temporal(series) | DataInput::Event(series) => Self::Series(series),
            DataInput::Panel(panel) => Self::Panel(panel),
            DataInput::MultiEnv(multi) => Self::MultiEnv(multi),
        }
    }
}

impl DiscoverData<'_> {
    pub(crate) fn admit_search(
        &self,
        query: &DiscoverQuery,
        spec: &DiscoverySpec,
        ctx: &ExecutionContext,
        stage: &'static str,
    ) -> Result<antecedent_core::execution::AdmissionLease, CausalError> {
        let rows = self.rows();
        let base = discovery_route::discovery_quote(query, rows);
        let bytes = spec.regime_learning.map_or(base, |options| {
            let (_, max_regimes) = options.count.bounds();
            let count = u64::from(max_regimes);
            let retained = u64::from(options.starts).saturating_mul(2).saturating_mul(count);
            let duration = rows.saturating_add(1).saturating_mul(count).saturating_mul(32);
            base.saturating_mul(retained.saturating_add(2)).saturating_add(duration)
        });
        admit(ctx, bytes, stage)
    }

    fn modality(&self) -> &'static str {
        match self {
            Self::Tabular(_) => "tabular",
            Self::Series(_) => "series",
            Self::Panel(_) => "panel",
            Self::MultiEnv(_) => "multi-environment",
        }
    }

    /// Rows the search reads, for its quote.
    pub(crate) fn rows(&self) -> u64 {
        match self {
            Self::Tabular(data) => data.row_count() as u64,
            Self::Series(data) => data.row_count() as u64,
            Self::Panel(panel) => panel.total_rows() as u64,
            Self::MultiEnv(multi) => {
                multi.environments().iter().map(|env| env.row_count() as u64).sum()
            }
        }
    }
}

mod discovery_route;
mod selective_route;
mod selective_session;

pub use selective_route::{SelectiveSearchResult, check_scope_independence, scoped_static_search};
pub use selective_session::{PreparedSelectiveSearch, SelectiveDiscoverySession};

pub use discovery_route::panel_of_units;
pub(crate) use discovery_route::{admit, run_discovery};

pub(crate) mod model_operations;
mod model_routes;

pub(crate) use model_routes::{
    AttributionFit, ChangeReading, attribution_quantities_weighted, change_quantities,
    difference_measure, model_quote, run_attribute_with_fit, run_mechanism_change, run_simulate,
    simulated_path_quantities, simulated_rows, simulation_quantities, structure_comparison_model,
};
pub use model_routes::{RolloutQuantity, attribution_quantities};

/// Steps before time zero, most recent first, as one batch per step over every model node.
fn history_batches(
    fitted: &FittedGcm,
    history: &[f64],
    n_rows: usize,
) -> Result<Vec<ValueBatch>, CausalError> {
    let n_nodes = fitted.model.n_nodes();
    let width = n_nodes.saturating_mul(n_rows);
    if width == 0 || !history.len().is_multiple_of(width) {
        return Err(crate::compile_reason!(
            "invalid_argument",
            "rollout history needs {n_rows} values for each of the model's {n_nodes} variables \
             at every step"
        ));
    }
    Ok(history
        .chunks(width)
        .map(|step| ValueBatch { n_rows, n_nodes, values: Arc::from(step) })
        .collect())
}

/// The factual panel as one table per step, columns named as the study's schema.
fn panel_tables(
    data: &TabularData,
    panel: &[f64],
    n_rows: usize,
    n_steps: usize,
) -> Result<Vec<TabularData>, CausalError> {
    let names: Vec<String> =
        data.schema().variables().iter().map(|variable| variable.name.to_string()).collect();
    let width = names.len().saturating_mul(n_rows);
    if width == 0 || panel.len() != width.saturating_mul(n_steps) {
        return Err(crate::compile_reason!(
            "invalid_argument",
            "the panel needs {n_rows} values for each of the {} schema variables at each of \
             {n_steps} steps",
            names.len()
        ));
    }
    panel
        .chunks(width)
        .map(|step| {
            TabularData::from_f64_columns(
                names.iter().zip(step.chunks(n_rows)).map(|(name, column)| (name.as_str(), column)),
            )
            .map_err(CausalError::from)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Review gate and provenance
// ---------------------------------------------------------------------------

/// The search bounds of `query` as a stable label.
mod acceptance;
mod discovery_admission;

pub(crate) use acceptance::attach_specifications;
pub use acceptance::{AcceptedPosterior, accept_discovered, accept_discovered_posterior};
pub(crate) use discovery_admission::admit_finished_discovery;

// ---------------------------------------------------------------------------
// One-call execution
// ---------------------------------------------------------------------------

/// Stage a cancelled structure search reports, as the search engines report it.
const DISCOVER_CANCELLED_STAGE: &str = "discover";

/// A compiled route prepared and executed once on its retained data: the
/// prepared handle and the result it stamped.
///
/// Language bindings and one-call entry points run a discovery, attribution
/// or simulation through this, so every answer they return keeps the handle
/// that can state its contract, its claim and its inspection record.
#[derive(Clone, Debug)]
pub struct CompiledExecution {
    prepared: Arc<crate::PreparedStudy>,
    result: Arc<StudyResult>,
}

impl CompiledExecution {
    /// Compile and prepare `study`, then estimate it once on its retained data.
    ///
    /// # Errors
    ///
    /// The refusals of [`crate::Study::prepare`] and
    /// [`crate::PreparedStudy::estimate_retained`].
    pub fn run(study: &crate::Study, ctx: &ExecutionContext) -> Result<Self, CausalError> {
        // A structure search is one stage to its caller: cancellation anywhere in its
        // preparation or execution is reported as cancelled during the search, as the
        // search engines report it.
        let searching = matches!(study.query, CausalQuery::Discover(_));
        if searching && ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: DISCOVER_CANCELLED_STAGE });
        }
        let prepared = study.prepare(ctx).map_err(|error| Self::stage_error(error, searching))?;
        Self::run_prepared(Arc::new(prepared), ctx)
    }

    /// Run a fresh execution on the retained data of an already prepared study.
    ///
    /// The execution retains the same plan for contract construction and review.
    /// A discovery result still requires explicit acceptance before downstream use.
    ///
    /// # Errors
    ///
    /// Propagates the refusals of [`crate::PreparedStudy::estimate_retained`].
    pub fn run_prepared(
        prepared: Arc<crate::PreparedStudy>,
        ctx: &ExecutionContext,
    ) -> Result<Self, CausalError> {
        let searching = matches!(prepared.query(), CausalQuery::Discover(_));
        if searching && ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: DISCOVER_CANCELLED_STAGE });
        }
        let result =
            prepared.estimate_retained(ctx).map_err(|error| Self::stage_error(error, searching))?;
        Ok(Self { prepared, result: Arc::new(result) })
    }

    fn stage_error(error: CausalError, searching: bool) -> CausalError {
        match error {
            CausalError::Cancelled { .. } if searching => {
                CausalError::Cancelled { stage: DISCOVER_CANCELLED_STAGE }
            }
            other => other,
        }
    }

    /// The prepared handle.
    #[must_use]
    pub fn prepared(&self) -> &crate::PreparedStudy {
        &self.prepared
    }

    /// The stamped result.
    #[must_use]
    pub fn result(&self) -> &StudyResult {
        &self.result
    }

    /// Identity of the lowered program the result executed.
    #[must_use]
    pub fn lowered_identity(&self) -> Option<antecedent_core::SemanticDigest> {
        self.result.lowered_identity
    }

    /// The contract the result executed under and the claim sealed over it.
    ///
    /// # Errors
    ///
    /// The refusals of [`crate::PreparedStudy::execution_contract`].
    pub fn contract_and_claim(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<(crate::CausalContract, ClaimEnvelope), CausalError> {
        self.prepared.execution_contract(&self.result, ctx)
    }

    /// The cheap inspection record of the study, without identification products.
    ///
    /// # Errors
    ///
    /// Canonical-encoding failures.
    pub fn inspect(&self) -> Result<crate::CausalContract, CausalError> {
        self.prepared.inspect()
    }

    /// Accept the discovered structure through its review gate, recording its provenance.
    ///
    /// # Errors
    ///
    /// The refusals of [`accept_discovered`] and of the contract and claim.
    pub fn accept(
        &self,
        accept_discovered_marks: bool,
        ctx: &ExecutionContext,
    ) -> Result<AcceptedGraph, CausalError> {
        let (_, claim) = self.contract_and_claim(ctx)?;
        accept_discovered(&self.result, &claim, accept_discovered_marks)
    }
}

impl CompiledExecution {
    /// Accept the discovered structure posterior, recording its provenance.
    ///
    /// # Errors
    ///
    /// The refusals of [`accept_discovered_posterior`] and of the contract and claim.
    pub fn accept_posterior(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<AcceptedPosterior, CausalError> {
        let (_, claim) = self.contract_and_claim(ctx)?;
        accept_discovered_posterior(&self.result, &claim)
    }

    /// Accept the discovered structure as a fully oriented static DAG, the
    /// structure a mechanism fit needs, keeping its algorithm id and provenance.
    ///
    /// Pending directed edges are accepted; a CPDAG with no undirected mark is
    /// read as the DAG it states. Undirected or circle marks are never oriented
    /// here.
    ///
    /// # Errors
    ///
    /// The refusals of [`Self::accept`], and `route_not_supported` for a
    /// structure that keeps undirected or circle marks or is temporal.
    pub fn accept_dag(&self, ctx: &ExecutionContext) -> Result<AcceptedGraph, CausalError> {
        let accepted = self.accept(true, ctx)?;
        let dag = match accepted.graph_ref() {
            crate::accepted::GraphRef::Dag(_) => return Ok(accepted),
            crate::accepted::GraphRef::Cpdag(cpdag) => cpdag.try_into_dag().map_err(|_| {
                crate::compile_reason!(
                    "route_not_supported",
                    "cannot coerce the discovered CPDAG into a DAG: undirected marks remain; \
                     orient them (or supply a DAG) before fitting mechanisms"
                )
            })?,
            _ => {
                return Err(crate::compile_reason!(
                    "route_not_supported",
                    "a fitted model needs a fully oriented static DAG; the discovered {} keeps \
                     marks a DAG cannot state",
                    accepted.class().as_str()
                ));
            }
        };
        let mut oriented = AcceptedGraph::dag(dag);
        if let Some(algorithm) = accepted.algorithm_id() {
            oriented = oriented.with_discovery_algorithm(algorithm);
        }
        if let Some(provenance) = accepted.provenance_shared() {
            oriented = oriented.with_provenance(provenance);
        }
        Ok(oriented)
    }
}

#[cfg(test)]
mod ges_schedule_identity_tests {
    use super::*;

    fn params() -> StaticDiscoverParams {
        StaticDiscoverParams {
            alpha: 0.05,
            max_cond_size: 2,
            fdr: None,
            ci: crate::discovery_defaults::resolve_ci("parcorr", None).unwrap(),
            screen_pc: false,
            max_subset: None,
            knowledge: antecedent_discovery::BackgroundKnowledge::default(),
        }
    }

    fn historical_bayesian_configuration(params: &BayesianDiscoverParams) -> [u8; 32] {
        let mut writer = CanonicalWriter::new("antecedent.discovery_configuration");
        writer
            .text("none")
            .text("bayesian")
            .text(&format!("{:?}", params.prior))
            .text(&format!("{:?}", params.score_family))
            .word(0)
            .opt_word(None)
            .opt_text(None);
        writer.finish()
    }

    #[test]
    fn gaussian_score_revision_changes_only_affected_configuration_identities() {
        let gaussian = BayesianDiscoverParams::default();
        let old = historical_bayesian_configuration(&gaussian);
        let dag = DiscoverySpec::exact_dag_posterior(gaussian.clone());
        let current = dag.configuration();
        assert_ne!(current, old);
        let variables: Arc<[VariableId]> =
            Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]);
        let query = dag.query(variables).unwrap();
        assert!(dag.check_query(&query).is_ok());
        let mut historical = query;
        historical.bounds.configuration = old;
        assert!(dag.check_query(&historical).is_err());
        assert_eq!(dag.clone().equivalence_classes().configuration(), current);
        assert_eq!(DiscoverySpec::exact_dag_marginals(gaussian.clone()).configuration(), current);
        let mut laplace = gaussian.clone();
        laplace.score_family = antecedent_state::GraphScoreFamily::LaplaceBic;
        let laplace_old = historical_bayesian_configuration(&laplace);
        assert_eq!(
            DiscoverySpec::order_mcmc(laplace, GraphMcmcSchedule::default(), false).configuration(),
            laplace_old
        );
        // The PAG score uses a distinct multivariate implementation.
        assert_eq!(DiscoverySpec::exact_pag_posterior(gaussian).configuration(), old);
        let ges_params = params();
        let mut old_ges = CanonicalWriter::new("antecedent.discovery_configuration");
        old_ges
            .text("parcorr")
            .text("static")
            .text(&format!("{:?}", ges_params.fdr))
            .word(u64::from(ges_params.screen_pc))
            .opt_word(ges_params.max_subset.map(|value| value as u64))
            .word(0) // empty background knowledge
            .text("ges.schedule.insert-delete.v2")
            .word(0) // no regime assignment
            .opt_word(None)
            .opt_text(None);
        let ges = DiscoverySpec::ges(ges_params, "parcorr");
        assert_ne!(ges.configuration(), old_ges.finish());
        assert_eq!(ges.clone().bootstrap_stability(5).configuration(), ges.configuration());
    }

    #[test]
    fn fa7_regime_and_family_roles() {
        use antecedent_model::{MechanismFamily as F, NodeFamilyConstraint, SelectionOptions};
        crate::identity_laws::ordered_laws(&[0_u32, 1, 2], |ids| {
            let mut s = DiscoverySpec::ges(params(), "parcorr");
            s.regimes = Some(RegimeAssignment {
                regimes: ids.iter().copied().map(antecedent_core::RegimeId::from_raw).collect(),
            });
            Some(s.configuration())
        });
        let mut cases = Vec::new();
        for m in 0..32 {
            let mut allowed = vec![F::Constant, F::LinearGaussian];
            if m & 1 != 0 {
                allowed.reverse();
            }
            if m & 2 != 0 {
                allowed.push(F::Constant);
            }
            let mut node = NodeFamilyConstraint {
                allowed: Some(allowed.into()),
                excluded: Arc::from([]),
                required: None,
            };
            if m & 4 != 0 {
                node.excluded = Arc::from([F::Discrete]);
            }
            let mut options = SelectionOptions::default();
            let a = VariableId::from_raw(0);
            let b = VariableId::from_raw(1);
            options.constraints = vec![(a, node), (b, NodeFamilyConstraint::default())];
            if m & 8 != 0 {
                options.constraints.reverse();
            }
            if m & 16 != 0 {
                for (v, _) in &mut options.constraints {
                    *v = if *v == a { b } else { a };
                }
            }
            let mut writer = CanonicalWriter::new("test");
            options.encode_canonical(&mut writer);
            cases.push((m & 0b1_0100, writer.finish()));
        }
        for (a, x) in &cases {
            for (b, y) in &cases {
                assert_eq!(a == b, x == y);
            }
        }
    }

    #[test]
    fn ges_schedule_changes_identity_and_refuses_a_historical_query() {
        // Captured from the previous compiled implementation with these options.
        let historical_hex = "db511fe8b5b11e0f1cfc943df8ab15ded030b27fdf976f5b00e38492192570fe";
        let mut historical = [0_u8; 32];
        for (index, byte) in historical.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&historical_hex[index * 2..index * 2 + 2], 16).unwrap();
        }
        let variables: Arc<[VariableId]> =
            Arc::from([VariableId::from_raw(0), VariableId::from_raw(1)]);
        let ges = DiscoverySpec::ges(params(), "parcorr");
        let query = ges.query(Arc::clone(&variables)).unwrap();
        assert_ne!(query.bounds.configuration, historical);
        assert!(ges.check_query(&query).is_ok());
        let mut legacy = query.clone();
        legacy.bounds.configuration = historical;
        assert!(ges.check_query(&legacy).is_err());
        let wrapped = ges.clone().bootstrap_stability(5).query(Arc::clone(&variables)).unwrap();
        assert_eq!(wrapped.bounds.configuration, query.bounds.configuration);
        for spec in [
            DiscoverySpec::pc(params(), "parcorr"),
            DiscoverySpec::pc(params(), "parcorr").bootstrap_stability(5),
        ] {
            assert_eq!(
                spec.query(Arc::clone(&variables)).unwrap().bounds.configuration,
                historical
            );
        }
    }
}

#[cfg(test)]
mod sequence_program_label_review {
    use super::*;
    use antecedent_model::ValidationSplits;

    #[test]
    fn candidate_tokens_and_selection_split_bind_the_program_label() {
        let lists: &[&[&str]] = &[
            &["linear", "additive_spline"],
            &["additive_spline", "linear"],
            &["linear", "linear"],
            &["linear"],
        ];
        let mut cases = Vec::new();
        for tokens in lists {
            for purge in [0, 1] {
                let options = SelectionOptions {
                    splits: ValidationSplits::TimeOrdered { purge },
                    ..SelectionOptions::default()
                };
                let program = MechanismProgram::from_candidates(tokens, options).unwrap();
                cases.push(((tokens.to_vec(), purge), program.label()));
            }
        }
        for (key, label) in &cases {
            for (other_key, other_label) in &cases {
                assert_eq!(key == other_key, label == other_label);
            }
        }
        assert!(MechanismProgram::from_candidates(&[], SelectionOptions::default()).is_err());
        assert!(
            MechanismProgram::from_candidates(&["unknown_family"], SelectionOptions::default())
                .is_err()
        );
        assert_eq!(MechanismProgram::standard().label(), "gcm.registry.standard.best_score");
    }
}
