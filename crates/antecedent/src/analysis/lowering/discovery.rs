//! Lowering of the structure-discovery cells: a static search over tabular data
//! and a temporal search over series, event, panel or multi-environment data.
//!
//! The scientific problem is the structure-search functional keyed by the
//! query's canonical digest (variables, method, bounds and the digest of the
//! executable configuration), so two searches that differ in any of them are
//! different programs. Identification retains the search's premises (the
//! observational law it reads and the assumptions it is correct under). The
//! statistical program declares the inference mode the method declares: a
//! frequentist search is an exact evaluation of its decision rule with no
//! sampling law, a structure posterior is a posterior under the declared prior
//! and score, computed by enumeration or by MCMC with the schedule's draw count.
//!
//! Two methods wrap another search. A stability search declares the sampling law it
//! tabulates: the wrapped search re-run on resamples drawn under the study's sampling
//! design, at the method's replicate count. A class posterior is the posterior of the
//! DAG search it collapses, read over Markov equivalence classes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ClaimKind;
use antecedent_core::{
    CausalQuery, DiscoveryInference, DiscoveryMethod, LikelihoodModel, OrdinaryBayesianLikelihood,
    Prior, ScoreFrequentist, ScoreModel,
};

use super::LoweringContext;
use super::static_response::{
    CellProgram, RealizationChoice, Resampling, assemble, retain_or_defer, slot,
};
use crate::analysis::builder::DataInput;
use crate::analysis::execute::RouteInput;
use crate::error::CausalError;
use crate::planner::lowered::{ClaimDemand, FunctionalKind, LoweredProgram, UncertaintyReading};
use crate::planner::statistical::{
    ModelRole, PosteriorAlgorithm, PosteriorPlan, Realization, ResampleUnit, ResamplingMethod,
    ResamplingPlan,
};

/// Why a structure search quotes no adjustment-design width.
const SEARCH_WIDTH: &str = "a structure search reads the observational law of its variables \
                            through its own engine; it fits no adjustment design";

/// Lower one cell of this family.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    match cx.input {
        Some(
            RouteInput::DiscoverStatic { query, .. } | RouteInput::DiscoverTemporal { query, .. },
        ) => {
            let CausalQuery::Discover(study_query) = &cx.study.query else {
                return Err(super::not_lowered_by("discovery", cx));
            };
            if study_query != query {
                return Err(super::not_lowered_by("discovery", cx));
            }
            lower_search(cx)
        }
        _ => Err(super::not_lowered_by("discovery", cx)),
    }
}

fn declaration_error(error: antecedent_core::DeclarationError) -> CausalError {
    CausalError::Compile { message: error.to_string() }
}

/// The method's id with the ids of the searches it wraps: `bootstrap_stability.pc`.
fn method_label(method: &DiscoveryMethod) -> String {
    match method {
        DiscoveryMethod::ClassPosterior { base }
        | DiscoveryMethod::BootstrapStability { base, .. } => {
            format!("{}.{}", method.id(), method_label(base))
        }
        _ => method.id().to_owned(),
    }
}

/// The posterior computation of a Bayesian search, with the draws it publishes.
#[allow(
    clippy::match_same_arms,
    reason = "exact routes enumerate even when a schedule is supplied, so they precede the scheduled arm"
)]
fn posterior_algorithm(
    method: &DiscoveryMethod,
    schedule: Option<antecedent_core::SearchSchedule>,
) -> (PosteriorAlgorithm, usize) {
    match (method, schedule) {
        (DiscoveryMethod::ClassPosterior { base }, schedule) => posterior_algorithm(base, schedule),
        (
            DiscoveryMethod::ExactDagPosterior { .. }
            | DiscoveryMethod::ExactDagMarginals { .. }
            | DiscoveryMethod::ScreenedExactMarginals { .. },
            _,
        ) => (PosteriorAlgorithm::Enumeration, 0),
        (_, Some(schedule)) => (
            PosteriorAlgorithm::DiscreteMcmc,
            (schedule.chains as usize)
                .saturating_mul(schedule.draws as usize)
                .checked_div(schedule.thin.max(1) as usize)
                .unwrap_or(0),
        ),
        (_, None) => (PosteriorAlgorithm::Enumeration, 0),
    }
}

/// The resampling a stability search draws from the study's data: rows of a table, whole
/// units of a panel, circular blocks of a series.
fn stability_resampling(cx: &LoweringContext<'_>, replicates: u32) -> Resampling {
    let (method, unit) = match &cx.study.data {
        DataInput::Tabular(_) => (ResamplingMethod::Bootstrap, ResampleUnit::Row),
        DataInput::Panel(_) => (ResamplingMethod::Bootstrap, ResampleUnit::Subject),
        DataInput::Temporal(_) | DataInput::Event(_) | DataInput::MultiEnv(_) => {
            (ResamplingMethod::BlockBootstrap, ResampleUnit::CalendarBlock)
        }
    };
    Resampling::Plan(ResamplingPlan { method, replicates, unit })
}

fn lower_search(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let study = cx.study;
    let CausalQuery::Discover(query) = &study.query else {
        return Err(super::not_lowered_by("discovery", cx));
    };
    let id = method_label(&query.method);
    let identification = retain_or_defer(cx)?;
    let mut resampling = Resampling::Off;
    let (realization, posterior, uncertainty) = match query.inference() {
        DiscoveryInference::Frequentist => {
            let mut uncertainty = UncertaintyReading::None;
            if let DiscoveryMethod::BootstrapStability { replicates, .. } = &query.method {
                resampling = stability_resampling(cx, *replicates);
                uncertainty = UncertaintyReading::Sampling;
            }
            (
                Realization::Frequentist(ScoreFrequentist::new(
                    ScoreModel::new(format!("discovery.{id}")).map_err(declaration_error)?,
                )),
                None,
                uncertainty,
            )
        }
        DiscoveryInference::Bayesian => {
            // A declared per-edge prior and soft tiers are part of what the posterior is a
            // posterior under, so the prior's name states them; a search without one keeps
            // the name it always had.
            let prior_name = match query.method.structure_prior() {
                Some(declared) => {
                    format!("discovery.structural_prior.{id}[{}]", declared.statement())
                }
                None => format!("discovery.structural_prior.{id}"),
            };
            let prior = Prior::new(prior_name).map_err(declaration_error)?;
            let likelihood = LikelihoodModel::new(
                study
                    .discovery
                    .as_deref()
                    .map_or("discovery.gaussian_bic_marginal", |spec| spec.score_label()),
            )
            .map_err(declaration_error)?;
            let (algorithm, draws) = posterior_algorithm(&query.method, query.bounds.schedule);
            (
                Realization::Bayesian(OrdinaryBayesianLikelihood::new(likelihood, prior.clone())),
                Some(PosteriorPlan { algorithm, draws, prior }),
                UncertaintyReading::Posterior,
            )
        }
    };
    let family = format!("discovery.{id}");
    let models = vec![slot(ModelRole::Nuisance, &family, &query.variables, None)];
    assemble(
        cx,
        CellProgram {
            target: super::query_functional(study, FunctionalKind::StructureSearch, None),
            identification,
            realization: RealizationChoice::Override { realization, posterior },
            models,
            folds: None,
            resampling,
            intervenes: false,
            width: SEARCH_WIDTH,
            claim: ClaimDemand { uncertainty, kind: Some(ClaimKind::Point) },
        },
    )
}

/// The candidate label the structural lowering names for a fitted-model study.
pub(super) fn mechanism_label(study: &crate::Study) -> String {
    study.mechanisms.as_deref().map_or_else(
        || crate::analysis::structure_route::MechanismProgram::standard().label(),
        crate::analysis::structure_route::MechanismProgram::label,
    )
}

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_LEARNED_RPCMCI_REPLAY,
    estimand: "Assignments, per-regime lagged graphs, and initialization agreement under the \
        declared learning procedure.",
    applies: "Regime scope is a subset of the original source series. Each retained window \
        contains only rows assigned to that regime.",
    states: "Agreement records variability across initializations. Neither replay nor graph \
        acceptance issues a post-selection sampling claim.",
    theorem: "Replay rebuilds the compiled discovery from one complete regularly spaced series \
        and the retained seed, then compares the complete diagnostic report and artifact \
        identity. Reviewing a regime returns its temporal CPDAG, original rows and endpoints of \
        contiguous lag windows.",
    reference: "assurance/verification/provenance/discovery.rpcmci.toml",
    guarantee: "source_and_seed_replay_of_learned_labels_graphs_and_regime_windows",
    graph_class: "One temporal CPDAG for each learned regime.",
    question: "Can I replay a learned RPCMCI result from its original observations and inspect or \
        accept a particular regime graph?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_PER_POPULATION,
    estimand: "Per-population discovered structures and an edge-by-edge comparison report.",
    applies: "Two or more distinct named populations, each with its own rows; content-identical \
        rows under two labels are refused as a pooled table.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "One declared contract is run on each population's own rows through its own \
        statistic store, data identity and stage inputs, with nothing pooled. Each run keeps its \
        own algorithmic guarantee. Differences between the structures are descriptive: no \
        function turns them into selection targets, a selection diagram or an invariance test, \
        and no error rate for cross-population agreement is claimed. A pooled search (stacked \
        rows or context variables) is refused because its cross-population invariance assumptions \
        are declarations that belong to the transport contract and cannot be inferred from the \
        data.",
    reference: "assurance/verification/provenance/discovery.per_population.toml",
    guarantee: "independent_per_population_runs_of_one_contract_no_pooling_differences_descriptive_only",
    graph_class: "The contract's declared structure class per population (static); no \
        cross-population graph is estimated.",
    question: "What structure does one discovery contract return on each of several populations \
        searched separately, and where do the structures differ?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_SAMPLE_SPLIT_ANALYSIS,
    estimand: "A disjoint discovery table and analysis table with a receipt; no estimate is \
        computed here.",
    applies: "One population, rows exchangeable by declaration; the discovery and analysis parts \
        are disjoint subsets of it.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "Rows are split into a discovery part and an analysis part by an explicit row set or \
        a seeded permutation with a discovery fraction; rows outside the analysis mask or \
        incomplete in a declared variable are excluded first and recorded; the parts are disjoint \
        and non-empty and the split receipt re-derives the partition from the rule, the row count \
        and the recorded exclusions. An interval computed on the analysis rows is then an \
        interval given the graph selected on the discovery rows, not for the whole method: miss \
        probability is bounded by alpha_n plus the probability that the selected graph is not in \
        the true equivalence class, and the cost of a split scales as 1/sqrt(1 - f). Reusing the \
        same rows has no tractable truncated law for CI-test PC/FCI selection and no correction \
        is implemented. No coverage claim is made.",
    reference: "assurance/verification/provenance/discovery.sample_split_analysis.toml",
    guarantee: "disjoint_row_split_with_rederivable_receipt_interval_conditional_on_selected_graph_no_coverage_claim",
    graph_class: "A static tabular float64 table, optionally with an analysis mask, missing cells \
        and observation weights (filtered, then split, weights carried unnormalized); dependent \
        rows are not covered.",
    question: "Can discovery and estimation use disjoint rows of one static table with a \
        recorded, re-derivable split, so an analysis interval is at least conditional on the \
        selected graph?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DISCOVERY_STRUCTURE_POSTERIOR,
    estimand: "the Markov equivalence class of the generating DAG; the bounded-lag template of \
        the generating series",
    applies: "Independent rows, or one dependent series; the search states its own premises.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "A frequentist search is the exact evaluation of its decision rule on the data and \
        publishes no interval; wrapped by bootstrap_stability it tabulates selection frequencies \
        over resamples drawn under the declared sampling design, a bootstrap distribution of the \
        search with no nominal level. A Bayesian search publishes a structure posterior under a \
        declared prior and the Gaussian BIC score. For the exact DAG posterior collapsed onto \
        Markov equivalence classes and for the bounded-lag template posterior, the smallest set \
        of atoms holding at least a stated mass is a credible set; a set of whole atoms holds at \
        least its stated mass. Not inherited: no recovery or error-rate statement about one \
        discovered graph (faithfulness and sufficiency are untestable on the data searched), and \
        no coverage of any other posterior search.",
    reference: "assurance/verification/provenance/discovery.class_posterior.toml; \
        assurance/verification/provenance/discovery.dbn_posterior.toml; \
        assurance/verification/provenance/discovery.bootstrap_stability.toml",
    guarantee: "structure_posterior_credible_set_at_least_nominal_two_measured_searches_other_searches_no_statement",
    graph_class: "Searched: a DAG, CPDAG or PAG over tabular columns, or a temporal DAG, CPDAG or \
        PAG over a series, panel or environments.",
    question: "Which structures does a compiled structure search return, and how much posterior \
        mass does a Bayesian search put on the true one?",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_GRAPH_SELECTION_PER_IMPUTATION,
    estimand: "The equal-weight average of the fitted effect means over completed tables and \
        their selected graph laws.",
    applies: "The population and contrast of the caller-selected compatible compiled effect study.",
    states: "This composition still needs independent known-truth and repeated-sampling evidence \
        for the pooled result.",
    theorem: "The equal-weight mixture averages effect-posterior means over completed-table graph \
        searches. This describes the implemented calculation. A total causal accuracy guarantee \
        requires a design that independently verifies the observation, imputation, graph \
        selection and response assumptions together.",
    reference: "crates/antecedent/src/analysis/imputed_graph_selection.rs and \
        estimate.randomized_missing_outcomes",
    guarantee: "stacked_point_requiring_independent_truth",
    graph_class: "A posterior over candidate DAGs is recomputed separately on each completed \
        table.",
    question: "What is the point contrast when causal structure selection is rerun separately on \
        every imputed table?",
}

crate::support::statement! {
    operation: crate::support::units_generated::VALIDATE_DISCOVERY_STABILITY,
    estimand: "the selection frequencies, false-positive rates and holdout agreement of the \
        study's temporal search",
    applies: "One stationary dependent series, environments of one law, or a series with declared \
        regime labels; the search states its own premises.",
    states: "Inference claim none; nothing beyond the estimand and scope is claimed.",
    theorem: "Each check reruns the study's own PCMCI-family search with the engine the compiled \
        search runs, configured from the study's parameters, and tabulates what it selects: link \
        frequencies over fixed-length moving-block resamples (PCMCI; PCMCI+ orientations; \
        per-regime frequencies of regime PCMCI under the declared labels held fixed), the \
        selection over a grid of significance levels, maximum lags or tests, the empirical \
        false-positive rate on permuted or phase-randomized surrogates and on simulated \
        independent Gaussian series judged by a band at the study's level, and the link agreement \
        between discovery and held-out environments (J-PCMCI+). The reported frequencies, rates \
        and agreements are exact tabulations of the search's decisions on the perturbed data. Not \
        inherited: no recovery or error-rate statement about the discovered graph, no nominal \
        level for the frequencies, and no coverage of them as estimates of the search's sampling \
        law.",
    reference: "assurance/verification/provenance/validate.discovery_stability.toml",
    guarantee: "discovery_check_tabulations_equal_exact_counting_no_coverage_claim",
    graph_class: "Searched: a temporal DAG (PCMCI), a temporal CPDAG (PCMCI+, J-PCMCI+) or \
        per-regime temporal CPDAGs (regime PCMCI) over one series or environments.",
    question: "How stable is a temporal structure search on the study's own data: under block \
        resampling, surrogate and simulated nulls, its significance level, maximum lag and test, \
        across environments and within declared regimes?",
}
