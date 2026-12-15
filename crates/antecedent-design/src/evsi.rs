//! Per-candidate expected value of sample information with declared integration,
//! cost mapping, rank uncertainty, provider trust and source-overlap diagnostics.
//!
//! Every candidate's signal comes from its [`SignalProvider`]. A provider that supplies
//! an observation law (native or external likelihood) is scored through the existing
//! [`DesignObjective::ReduceDecisionRegret`] path of [`crate::ranker::DesignRanker`] (one
//! preposterior analysis per candidate, scheduled with `map_indexed`), with EVPI and the current
//! Bayes action read from [`PreposteriorAnalysis`]. A provider that supplies externally
//! computed per-branch decision values is evaluated as
//! `EVSI = Σ_y P(y)·max_{a∈F} V_y(a) − max_{a∈F} E[U(a,θ)]`, after the supplied values
//! are checked against the prior (`Σ_y P(y)·V_y(a) = E[U(a,θ)]` for every action),
//! each branch's actions agree on a common posterior mean on the affine prior support,
//! and the branch mean distribution is dominated by that prior in convex order.
//! The terminal action set `F` is the
//! same before and after the information; a changed action set is a different problem
//! and refuses.
//!
//! `NetValueOfInformation = EVSI − StudyCostUtility` is reported only when the caller
//! supplies a [`CostToUtilityMap`] whose utility unit equals the decision's and whose
//! cost unit equals every candidate's; otherwise value and cost are reported
//! separately and incompatible units refuse.
//!
//! A [`FutureStudyProgram`] is the same definition assembled from a state belief, a
//! future-data generator, an update operator, terminal actions and an affine utility.
//! Gross EVSI does not read the study cost. Net value is gross EVSI minus that cost
//! only when a cost is declared; an absent cost is left absent.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod future;
mod values;
pub use future::{
    AffineStateUtility, FutureStudyError, FutureStudyProgram, FutureStudyValue,
    NormalMeanFutureData, NormalMeanKnownVarianceUpdate, NormalPosterior, NormalStateBelief,
    StudyAction, UpdatedDecision,
};
pub(crate) use values::{coherent_action_means, coherent_affine_branches};

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use antecedent_contract::ExternalRefusal;
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, Overlap, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_core::{CancellationToken, ExecutionContext, is_blank};

use crate::candidate::CandidateDesign;
use crate::decision::{DecisionProblem, DecisionTable, evaluate_decision};
use crate::error::DesignError;
use crate::preposterior::{DecisionPrior, DecisionSignal, EvsiMonteCarlo, PreposteriorAnalysis};
use crate::rank_rows::{AdjacentRank, evsi_bound_violation, rank_rows};
use crate::ranker::DesignRankConfig;
use crate::signal::{
    ExternalDecisionValues, ExternalPosteriorRows, PreparedLaw, RefusalBuilder, SignalError,
    SignalProvider, SignalReceipt, SignalTrustLabel, SignalUpdateMode, state_key,
};

/// Positive linear map from the caller's cost unit to the decision's utility unit:
/// `StudyCostUtility = utility_per_cost · cost`.
#[derive(Clone, Debug, PartialEq)]
pub struct CostToUtilityMap {
    /// Unit the study costs are declared in.
    pub cost_unit: String,
    /// Utility unit of the decision this maps into.
    pub utility_unit: String,
    /// Utility per unit cost (finite, > 0).
    pub utility_per_cost: f64,
}

/// Declared cost of a candidate study.
#[derive(Clone, Debug, PartialEq)]
pub struct StudyCostSpec {
    /// Amount (finite, >= 0).
    pub amount: f64,
    /// Unit of the amount.
    pub unit: String,
}

/// One candidate study and the provider of its signal.
#[derive(Clone)]
pub struct EvsiCandidate {
    /// Stable semantic identity of the candidate.
    pub semantic_id: String,
    /// Candidate design (its declared sample size must equal the signal request's).
    pub design: CandidateDesign,
    /// Exact signal request for this candidate.
    pub signal_request: crate::signal::SignalRequest,
    /// Provider answering the request.
    pub provider: Arc<dyn SignalProvider>,
    /// Declared study cost.
    pub cost: StudyCostSpec,
    /// Identities of existing observations the study would reuse.
    pub reused_observation_ids: Vec<String>,
}

/// One EVSI evaluation request over a finite candidate catalog.
#[derive(Clone)]
pub struct EvsiRequest {
    /// Identity of the decision contract the problem implements.
    pub decision_contract_identity: String,
    /// Utility unit of the decision.
    pub utility_unit: String,
    /// Action identities aligned with the problem's actions.
    pub action_ids: Vec<String>,
    /// Candidates (any order; evaluation is canonical by semantic id).
    pub candidates: Vec<EvsiCandidate>,
    /// Cost-to-utility mapping, if one is supported.
    pub cost_map: Option<CostToUtilityMap>,
    /// Refuse (instead of reporting value and cost separately) when no map is supplied.
    pub require_net_value: bool,
    /// Identities of observations already summarized by the prior.
    pub prior_observation_ids: Vec<String>,
    /// Monte Carlo configuration of the ranker.
    pub rank_config: DesignRankConfig,
    /// RNG seed of the evaluation.
    pub rng_seed: u64,
    /// Standard error at or below which a Monte Carlo estimate is called converged.
    pub mc_error_tolerance: f64,
    /// Absolute gap at or below which two candidates are tied.
    pub tie_tolerance: f64,
    /// Search bound: at most this many candidates (canonical order) are evaluated.
    pub max_candidates: usize,
}

/// How the EVSI integral was evaluated.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IntegrationMethod {
    /// Finite enumeration or conjugate closed form.
    Exact,
    /// Monte Carlo over states and data.
    MonteCarlo,
    /// Computed by the provider; Antecedent only combined the supplied branches.
    ExternallyComputed,
}

impl IntegrationMethod {
    /// Stable lowercase label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::MonteCarlo => "monte_carlo",
            Self::ExternallyComputed => "externally_computed",
        }
    }
}

/// Integration error and convergence of one candidate's EVSI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntegrationReport {
    /// Method.
    pub method: IntegrationMethod,
    /// Monte Carlo replicates (zero when not Monte Carlo).
    pub replicates: u64,
    /// Standard error of the EVSI estimate (zero when not Monte Carlo).
    pub stderr: f64,
    /// Effective sample size; replicates are independent draws, so it equals the
    /// replicate count. `None` when not Monte Carlo.
    pub ess: Option<f64>,
    /// Exact methods always; Monte Carlo when `stderr` is within the tolerance.
    pub converged: bool,
    /// The ranker stopped before its batch cap.
    pub early_stopped: bool,
}

/// Overlap between the observations behind the prior and those a study reuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceOverlapDiagnostics {
    /// Distinct observation identities compared.
    pub observations_checked: usize,
    /// Shared identities; empty for every successful evaluation.
    pub overlapping: Vec<String>,
}

/// Report for one candidate.
#[derive(Clone, Debug, PartialEq)]
pub struct EvsiCandidateRow {
    /// Semantic identity.
    pub semantic_id: String,
    /// Expected value of sample information.
    pub evsi: f64,
    /// Integration report.
    pub integration: IntegrationReport,
    /// Expected value of perfect information (an upper bound on EVSI).
    pub evpi: f64,
    /// Sample size.
    pub sample_size: u64,
    /// Declared study cost.
    pub study_cost: StudyCostSpec,
    /// Study cost in utility units, only with a valid cost map.
    pub study_cost_utility: Option<f64>,
    /// `EVSI − StudyCostUtility`, only with a valid cost map.
    pub net_value: Option<f64>,
    /// Rank position (0 best); ties share the canonical semantic-id order.
    pub rank: usize,
    /// The gap to a neighbouring candidate is within integration error or the tie
    /// tolerance.
    pub rank_uncertain: bool,
    /// Provider trust label.
    pub provider_trust: SignalTrustLabel,
    /// Update mode.
    pub update_mode: SignalUpdateMode,
    /// Provider receipt for the exact request.
    pub signal_receipt: SignalReceipt,
    /// Source-overlap diagnostics.
    pub source_overlap: SourceOverlapDiagnostics,
    /// Assumptions the value rests on.
    pub assumptions: Vec<String>,
}

/// What the ranking is sorted by.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RankingBasis {
    /// EVSI (no cost mapping supplied).
    Evsi,
    /// Net value of information (valid cost mapping supplied).
    NetValue,
}

/// How much of the catalog was evaluated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SearchReceipt {
    /// Candidates supplied.
    pub supplied: usize,
    /// Candidates evaluated.
    pub evaluated: usize,
    /// The bound cut the catalog; the ranking covers only the evaluated candidates.
    pub truncated: bool,
    /// Semantic ids not evaluated.
    pub unevaluated_ids: Vec<String>,
}

/// EVSI/preposterior receipt over the evaluated candidates.
#[derive(Clone, Debug, PartialEq)]
pub struct EvsiReport {
    /// Decision contract identity.
    pub decision_contract_identity: String,
    /// Utility unit.
    pub utility_unit: String,
    /// Terminal action identities in problem order; identical before and after information.
    pub action_ids: Vec<String>,
    /// Index of the Bayes action under the current belief, in problem order.
    pub bayes_action: usize,
    /// Expected utility of the Bayes action under the current belief.
    pub prior_expected_utility: f64,
    /// Expected value of perfect information.
    pub evpi: f64,
    /// RNG seed.
    pub rng_seed: u64,
    /// Cost mapping used, if any.
    pub cost_map: Option<CostToUtilityMap>,
    /// What the candidates are sorted by.
    pub basis: RankingBasis,
    /// Candidates, best first.
    pub candidates: Vec<EvsiCandidateRow>,
    /// Adjacent pairs tied within the tie tolerance.
    pub ties: Vec<(String, String)>,
    /// Search receipt.
    pub search: SearchReceipt,
}

/// One contextual evaluation with the exact provider laws that produced it.
/// Laws remain owned by this run until artifact publication; they are not a
/// process cache and are never recovered by re-preparing the provider.
#[derive(Debug)]
pub struct EvaluatedEvsi {
    report: EvsiReport,
    pub(crate) laws: Vec<crate::signal::PreparedSignal>,
}

impl EvaluatedEvsi {
    /// The evaluated ranking and its original receipts.
    #[must_use]
    pub const fn report(&self) -> &EvsiReport {
        &self.report
    }

    /// Keep the report and release this run's prepared laws.
    #[must_use]
    pub fn into_report(self) -> EvsiReport {
        self.report
    }
}

/// Why an EVSI evaluation refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvsiError {
    /// A signal request or provider answer was refused.
    Signal(SignalError),
    /// The underlying decision analysis failed.
    Design(DesignError),
    /// A request field is invalid.
    InvalidRequest(&'static str),
    /// Two candidates share a semantic id.
    DuplicateCandidate(String),
    /// A study reuses observations the prior already summarizes.
    SourceOverlap(Vec<String>),
    /// Whether a study reuses observations the prior summarizes cannot be computed:
    /// an undeclared observation set, an unbound candidate or an unknown source.
    /// Unknown dependence is never treated as independence.
    SourceOverlapUnknown {
        /// Candidate.
        candidate: String,
        /// Why the overlap is not computable.
        reason: String,
    },
    /// A candidate's declared sample size differs from its signal request's.
    SampleSizeMismatch(String),
    /// A provider's receipt answers a different request.
    ReceiptMismatch(String),
    /// An external law is defined on different prior draws than the decision's.
    PriorStatesMismatch(String),
    /// Externally computed decision values name a different terminal action set.
    ActionSetChanged,
    /// Externally computed decision values need a prior of draws.
    DecisionValuesNeedDraws,
    /// Externally computed decision values do not average to the prior values.
    DecisionValuesIncoherent(String),
    /// Net value was required without a cost-to-utility map.
    CostMapRequired,
    /// A cost unit is incompatible with the cost map or the map with the decision.
    CostUnitsMismatch(String),
    /// A declared study cost or map is not finite and nonnegative.
    InvalidCost(String),
    /// EVSI violates `0 <= EVSI <= EVPI` beyond its error.
    BoundViolation(&'static str),
    /// Cancellation was requested.
    Cancelled,
    /// The ranker produced no score for a candidate.
    Unscored(String),
}

impl From<antecedent_core::execution::MapExecutionError<EvsiError>> for EvsiError {
    fn from(error: antecedent_core::execution::MapExecutionError<EvsiError>) -> Self {
        match error {
            antecedent_core::execution::MapExecutionError::Work(error) => error,
            antecedent_core::execution::MapExecutionError::Admission(
                antecedent_core::execution::AdmissionError::Cancelled,
            ) => Self::Cancelled,
            antecedent_core::execution::MapExecutionError::Admission(error) => {
                Self::Design(DesignError::Resource(error.to_string()))
            }
        }
    }
}

impl From<DesignError> for EvsiError {
    fn from(error: DesignError) -> Self {
        match error {
            DesignError::Cancelled => Self::Cancelled,
            other => Self::Design(other),
        }
    }
}

impl From<SignalError> for EvsiError {
    fn from(error: SignalError) -> Self {
        Self::Signal(error)
    }
}

/// Write a refusal as `detail` plus its offending coordinate, the text an error built from it
/// shows (never a `Debug` rendering).
pub(crate) fn write_refusal(
    f: &mut std::fmt::Formatter<'_>,
    refusal: &ExternalRefusal,
) -> std::fmt::Result {
    f.write_str(&refusal.detail)?;
    match &refusal.offending {
        Some(offending) => write!(f, ": {offending}"),
        None => Ok(()),
    }
}

impl std::fmt::Display for EvsiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write_refusal(f, &self.to_refusal())
    }
}

impl std::error::Error for EvsiError {}

impl EvsiError {
    /// Structured refusal under the `evsi` namespace (signal refusals keep
    /// `signal_provider`).
    #[must_use]
    pub fn to_refusal(&self) -> ExternalRefusal {
        let signal = antecedent_core::reason_code!("design_signal_invalid");
        let units = antecedent_core::reason_code!("design_cost_units_mismatch");
        let at = |code, detail: &str| RefusalBuilder::new(code, "evaluate", detail);
        match self {
            Self::Signal(error) => error.to_refusal(),
            Self::Design(DesignError::Resource(message)) => {
                at("execution_resource_limit", antecedent_core::reason_details::evsi::EXECUTION_RESOURCE_LIMIT).expected(message.clone()).build()
            }
            Self::Design(DesignError::NoAdmissibleAction(message)) => {
                at(signal, antecedent_core::reason_details::evsi::NO_FEASIBLE_ACTION).expected(message.clone()).build()
            }
            Self::Design(error) => {
                at(signal, antecedent_core::reason_details::evsi::DESIGN_ERROR).expected(error.to_string()).build()
            }
            Self::InvalidRequest(what) => at(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::evsi::INVALID_REQUEST,
            )
            .offending(*what)
            .build(),
            Self::DuplicateCandidate(id) => {
                at(signal, antecedent_core::reason_details::evsi::DUPLICATE_CANDIDATE).offending(id.clone()).build()
            }
            Self::SourceOverlap(ids) => at(signal, antecedent_core::reason_details::evsi::SOURCE_OVERLAP)
                .offending(ids.join(","))
                .remedy("use only data not already summarized by the prior")
                .build(),
            Self::SourceOverlapUnknown { candidate, reason } => at(
                antecedent_core::reason_code!("evidence_overlap_unknown"),
                antecedent_core::reason_details::evsi::SOURCE_OVERLAP_UNKNOWN,
            )
            .offending(candidate.clone())
            .expected(reason.clone())
            .remedy("declare the observations behind the prior and the study in the evidence ledger")
            .build(),
            Self::SampleSizeMismatch(id) => {
                at(signal, antecedent_core::reason_details::evsi::SAMPLE_SIZE_MISMATCH).offending(id.clone()).build()
            }
            Self::ReceiptMismatch(id) => {
                at(signal, antecedent_core::reason_details::evsi::RECEIPT_MISMATCH).offending(id.clone()).build()
            }
            Self::PriorStatesMismatch(id) => {
                at(signal, antecedent_core::reason_details::evsi::PRIOR_STATES_MISMATCH).offending(id.clone()).build()
            }
            Self::ActionSetChanged => at(
                antecedent_core::reason_code!("decision_contract_unsatisfied"),
                antecedent_core::reason_details::evsi::ACTION_SET_CHANGED,
            )
            .remedy("an action-set change is a separate decision problem")
            .build(),
            Self::DecisionValuesNeedDraws => at(signal, antecedent_core::reason_details::evsi::DECISION_VALUES_NEED_DRAWS).build(),
            Self::DecisionValuesIncoherent(id) => {
                at(signal, antecedent_core::reason_details::evsi::DECISION_VALUES_INCOHERENT).offending(id.clone()).build()
            }
            Self::CostMapRequired => at(units, antecedent_core::reason_details::evsi::COST_MAP_REQUIRED)
                .remedy("supply a cost-to-utility mapping or report value and cost separately")
                .build(),
            Self::CostUnitsMismatch(what) => at(units, antecedent_core::reason_details::evsi::COST_UNITS_MISMATCH)
                .offending(what.clone())
                .remedy(
                    "declare each study cost in the cost map's cost unit and map it into the decision's utility unit",
                )
                .build(),
            Self::InvalidCost(what) => at(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::evsi::INVALID_COST,
            )
            .offending(what.clone())
            .build(),
            Self::BoundViolation(which) => {
                at(signal, antecedent_core::reason_details::evsi::BOUND_VIOLATION).offending(*which).build()
            }
            Self::Cancelled => {
                at(antecedent_core::reason_code!("cancelled_no_claim"), antecedent_core::reason_details::evsi::CANCELLED).build()
            }
            Self::Unscored(id) => at(signal, antecedent_core::reason_details::evsi::UNSCORED_CANDIDATE).offending(id.clone()).build(),
        }
    }
}

fn validate_costs(request: &EvsiRequest) -> Result<(), EvsiError> {
    if let Some(map) = &request.cost_map {
        if is_blank(&map.cost_unit)
            || is_blank(&map.utility_unit)
            || !(map.utility_per_cost.is_finite() && map.utility_per_cost > 0.0)
        {
            return Err(EvsiError::InvalidCost("cost_map".into()));
        }
        if map.utility_unit != request.utility_unit {
            return Err(EvsiError::CostUnitsMismatch(format!(
                "map utility unit {} differs from decision utility unit {}",
                map.utility_unit, request.utility_unit
            )));
        }
    } else if request.require_net_value {
        return Err(EvsiError::CostMapRequired);
    }
    for candidate in &request.candidates {
        let cost = &candidate.cost;
        if !(cost.amount.is_finite() && cost.amount >= 0.0) || is_blank(&cost.unit) {
            return Err(EvsiError::InvalidCost(candidate.semantic_id.clone()));
        }
        if let Some(map) = &request.cost_map
            && cost.unit != map.cost_unit
        {
            return Err(EvsiError::CostUnitsMismatch(format!(
                "candidate {} cost unit {} differs from map cost unit {}",
                candidate.semantic_id, cost.unit, map.cost_unit
            )));
        }
    }
    Ok(())
}

fn validate_request<A>(
    problem: &DecisionProblem<A, f64>,
    request: &EvsiRequest,
) -> Result<(), EvsiError> {
    if is_blank(&request.decision_contract_identity) || is_blank(&request.utility_unit) {
        return Err(EvsiError::InvalidRequest("decision identity and utility unit"));
    }
    if request.action_ids.len() != problem.actions.len()
        || request.action_ids.iter().any(|id| is_blank(id))
    {
        return Err(EvsiError::InvalidRequest("action_ids must align with the problem actions"));
    }
    let mut ids: Vec<&String> = request.action_ids.iter().collect();
    ids.sort();
    if ids.windows(2).any(|w| w[0] == w[1]) {
        return Err(EvsiError::InvalidRequest("duplicate action id"));
    }
    if request.candidates.is_empty() || request.max_candidates == 0 {
        return Err(EvsiError::InvalidRequest("candidates and max_candidates"));
    }
    if !(request.mc_error_tolerance.is_finite()
        && request.mc_error_tolerance >= 0.0
        && request.tie_tolerance.is_finite()
        && request.tie_tolerance >= 0.0)
    {
        return Err(EvsiError::InvalidRequest("tolerances"));
    }
    let mut seen: Vec<&String> = request.candidates.iter().map(|c| &c.semantic_id).collect();
    seen.sort();
    if let Some(pair) = seen.windows(2).find(|w| w[0] == w[1]) {
        return Err(EvsiError::DuplicateCandidate(pair[0].clone()));
    }
    if request.candidates.iter().any(|c| is_blank(&c.semantic_id)) {
        return Err(EvsiError::InvalidRequest("blank candidate id"));
    }
    validate_costs(request)
}

/// Domain under which declared observation identities become ledger observations.
const OBSERVATION_DOMAIN: &str = "antecedent.design.declared_observation";

/// One side of an overlap check: the observation identities the producer declared.
#[derive(Clone, Copy, Debug)]
pub(crate) enum DeclaredObservations<'a> {
    /// Identities the source rests on (an empty set declares no data origin).
    Declared(&'a [String]),
}

/// Result of resolving the overlap of two declared observation sets through the
/// evidence ledger.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ObservationOverlap {
    /// Known and disjoint.
    Independent {
        /// Distinct identities compared.
        checked: usize,
    },
    /// Known and sharing identities.
    Shared {
        /// Distinct identities compared.
        checked: usize,
        /// Shared identities, sorted.
        ids: Vec<String>,
    },
    /// Not computable. Never independence.
    Unknown {
        /// Why.
        reason: String,
    },
}

pub(crate) fn observation_id(id: &str) -> ObservationId {
    ObservationId::from_key(OBSERVATION_DOMAIN, id.as_bytes())
}

/// Resolve the overlap of a prior's observations and a study's reused observations
/// through one [`EvidenceLedger`] query. Duplicate identities within a side collapse
/// (a set); any ledger refusal is `Unknown`.
pub(crate) fn declared_overlap(
    prior: DeclaredObservations<'_>,
    reused: DeclaredObservations<'_>,
) -> ObservationOverlap {
    let mut ledger = EvidenceLedger::new();
    let mut names: BTreeMap<ObservationId, String> = BTreeMap::new();
    let mut register = |label: &str,
                        kind: SourceKind,
                        side: DeclaredObservations<'_>|
     -> Result<SourceId, String> {
        let mut declaration = SourceDeclaration::new(label, kind);
        let DeclaredObservations::Declared(ids) = side;
        let unique: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
        for id in &unique {
            names.insert(observation_id(id), (*id).to_owned());
        }
        declaration = declaration.with_observations(unique.iter().map(|id| observation_id(id)));
        ledger.add_source(declaration).map_err(|error| error.message)
    };
    let ids = match (
        register("prior", SourceKind::Prior, prior),
        register("study", SourceKind::ObservationSet, reused),
    ) {
        (Ok(p), Ok(s)) => (p, s),
        (Err(reason), _) | (_, Err(reason)) => return ObservationOverlap::Unknown { reason },
    };
    match ledger.overlap(ids.0, ids.1) {
        Ok(Overlap::Independent) => ObservationOverlap::Independent { checked: names.len() },
        Ok(Overlap::SharedObservations { .. }) => {
            let shared = ledger.shared_observations(ids.0, ids.1).unwrap_or_default();
            ObservationOverlap::Shared {
                checked: names.len(),
                ids: shared
                    .iter()
                    .map(|id| names.get(id).map_or_else(|| id.to_hex(), Clone::clone))
                    .collect(),
            }
        }
        Ok(Overlap::Unknown { reason }) => {
            ObservationOverlap::Unknown { reason: reason.to_owned() }
        }
        Ok(_) => ObservationOverlap::Unknown { reason: "overlap_state_not_recognised".to_owned() },
        Err(error) => ObservationOverlap::Unknown { reason: error.message },
    }
}

/// Evidence-ledger bindings for an EVSI evaluation: the ledger that holds the prior's
/// and each study's observations (lineage resolved), the prior's source, and the
/// source of each candidate by semantic id.
///
/// With bindings, overlap is the ledger's: a study derived from, a subset of, or a
/// duplicate of data the prior rests on is `Shared`, and an undeclared source or
/// unbound candidate is `Unknown`; both refuse. The request's observation-id lists
/// are not consulted and must be empty.
#[derive(Clone, Copy)]
pub struct EvsiEvidence<'a> {
    ledger: &'a EvidenceLedger,
    prior: SourceId,
    candidates: &'a BTreeMap<String, SourceId>,
}

impl<'a> EvsiEvidence<'a> {
    /// Bind a ledger, the prior's source and each candidate's source.
    #[must_use]
    pub const fn new(
        ledger: &'a EvidenceLedger,
        prior: SourceId,
        candidates: &'a BTreeMap<String, SourceId>,
    ) -> Self {
        Self { ledger, prior, candidates }
    }

    fn overlap(&self, candidate: &str) -> ObservationOverlap {
        let Some(&study) = self.candidates.get(candidate) else {
            return ObservationOverlap::Unknown { reason: "candidate_source_unbound".to_owned() };
        };
        let size = |id: SourceId| -> Option<usize> {
            self.ledger.source(id).and_then(|s| s.effective.known()).map(<[_]>::len)
        };
        match self.ledger.overlap(self.prior, study) {
            Ok(Overlap::Independent) => ObservationOverlap::Independent {
                checked: size(self.prior).unwrap_or(0) + size(study).unwrap_or(0),
            },
            Ok(Overlap::SharedObservations { .. }) => ObservationOverlap::Shared {
                checked: size(self.prior).unwrap_or(0) + size(study).unwrap_or(0),
                ids: self
                    .ledger
                    .shared_observations(self.prior, study)
                    .unwrap_or_default()
                    .iter()
                    .map(ObservationId::to_hex)
                    .collect(),
            },
            Ok(Overlap::Unknown { reason }) => {
                ObservationOverlap::Unknown { reason: reason.to_owned() }
            }
            Ok(_) => {
                ObservationOverlap::Unknown { reason: "overlap_state_not_recognised".to_owned() }
            }
            Err(error) => ObservationOverlap::Unknown { reason: error.message },
        }
    }
}

/// Overlap of the prior's observations and one candidate's, from the ledger when
/// bound and from the request's declared identities otherwise (one ledger query
/// either way).
fn candidate_overlap(
    request: &EvsiRequest,
    candidate: &EvsiCandidate,
    evidence: Option<&EvsiEvidence<'_>>,
) -> Result<SourceOverlapDiagnostics, EvsiError> {
    let found = match evidence {
        Some(bound) => bound.overlap(&candidate.semantic_id),
        None => declared_overlap(
            DeclaredObservations::Declared(&request.prior_observation_ids),
            DeclaredObservations::Declared(&candidate.reused_observation_ids),
        ),
    };
    match found {
        ObservationOverlap::Independent { checked } => {
            Ok(SourceOverlapDiagnostics { observations_checked: checked, overlapping: Vec::new() })
        }
        ObservationOverlap::Shared { ids, .. } => Err(EvsiError::SourceOverlap(ids)),
        ObservationOverlap::Unknown { reason } => Err(EvsiError::SourceOverlapUnknown {
            candidate: candidate.semantic_id.clone(),
            reason,
        }),
    }
}

/// Numbers one candidate's evaluation produced.
#[doc(hidden)]
pub struct Evaluated {
    prepared: crate::signal::PreparedSignal,
    evsi: f64,
    integration: IntegrationReport,
    evpi: f64,
    prior_expected_utility: f64,
    bayes_action: usize,
    receipt: SignalReceipt,
    overlap: SourceOverlapDiagnostics,
    /// Digest of the Monte Carlo replicate-stream coordinates, when sampled.
    stream_digest: Option<String>,
}

impl Evaluated {
    /// One row whose value and Bayes-action index are the identity-relevant numbers.
    #[doc(hidden)]
    #[must_use]
    pub fn ranking_row(evsi: f64, bayes_action: usize) -> Self {
        let receipt = SignalReceipt {
            request_fingerprint: "fingerprint".into(),
            candidate_id: "cand".into(),
            prior_id: "prior".into(),
            sample_size: 2,
            rng_seed: 1,
            family: "binomial".into(),
            update_mode: SignalUpdateMode::NativeUpdate,
            trust: SignalTrustLabel::NativeSupported,
            attestor: None,
            provider_identity: None,
            evidence_lineage: vec!["lineage".into()],
            conditional_independence: "iid_given_state".into(),
            limits: crate::signal::SignalLimits::default(),
            law_digest: "law".into(),
        };
        Self {
            prepared: crate::signal::PreparedSignal {
                law: PreparedLaw::DecisionValues(ExternalDecisionValues {
                    branch_probabilities: vec![1.0],
                    action_ids: vec!["abstain".into(), "bet".into()],
                    values: vec![vec![0.0, evsi]],
                }),
                receipt: receipt.clone(),
                bound_states: None,
            },
            evsi,
            integration: IntegrationReport {
                method: IntegrationMethod::Exact,
                replicates: 0,
                stderr: 0.0,
                ess: None,
                converged: true,
                early_stopped: false,
            },
            evpi: 0.125,
            prior_expected_utility: 0.0,
            bayes_action,
            receipt,
            overlap: SourceOverlapDiagnostics { observations_checked: 0, overlapping: Vec::new() },
            stream_digest: None,
        }
    }
}

/// A candidate's value and the numbers it is compared against.
struct Valued {
    evsi: f64,
    integration: IntegrationReport,
    evpi: f64,
    prior_expected_utility: f64,
    bayes_action: usize,
    stream_digest: Option<String>,
}

fn likelihood_value<A>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    signal: &Arc<dyn DecisionSignal<f64>>,
    candidate: &EvsiCandidate,
    request: &EvsiRequest,
    ctx: &ExecutionContext,
) -> Result<Valued, EvsiError> {
    let analysis = PreposteriorAnalysis::new(problem, prior, signal.as_ref())?;
    let n = signal
        .sample_size(&candidate.design)
        .ok_or_else(|| EvsiError::Unscored(candidate.semantic_id.clone()))?;
    if ctx.cancellation.is_cancelled() {
        return Err(EvsiError::Cancelled);
    }
    // One candidate has no pair to resolve, so the adaptive loop always stops on its own
    // minimum-batch test: `min_batches` batches of `batch_size` replicates. Replicates are
    // keyed by (seed, purpose, replicate ordinal), shared across candidates, never by how many draws came before.
    let (evsi, integration, stream_digest) = if let Some(exact) = analysis.exact_evsi(n)? {
        let exact_report = IntegrationReport {
            method: IntegrationMethod::Exact,
            replicates: 0,
            stderr: 0.0,
            ess: None,
            converged: true,
            early_stopped: true,
        };
        (exact, exact_report, None)
    } else {
        let batches = request.rank_config.min_batches.max(1);
        // A constrained value is retained with its standard error and replayed from the
        // replicate count, so it needs two replicates to have one.
        if !problem.statewise_constraints.is_empty()
            && u64::from(batches) * u64::from(request.rank_config.batch_size) < 2
        {
            return Err(EvsiError::InvalidRequest(
                "a constrained Monte Carlo value needs at least two replicates",
            ));
        }
        let EvsiMonteCarlo { mean, stderr, replicates, stream_digest } =
            analysis.monte_carlo_evsi(n, batches, request.rank_config.batch_size, ctx)?;
        let report = IntegrationReport {
            method: IntegrationMethod::MonteCarlo,
            replicates,
            stderr,
            ess: Some(replicates as f64),
            converged: stderr <= request.mc_error_tolerance,
            early_stopped: true,
        };
        (mean, report, Some(stream_digest))
    };
    Ok(Valued {
        evsi,
        integration,
        evpi: analysis.expected_value_of_perfect_information(),
        prior_expected_utility: analysis.prior_expected_utility(),
        bayes_action: analysis.bayes_action(),
        stream_digest,
    })
}

fn values_value<A>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    values: &ExternalDecisionValues,
    request: &EvsiRequest,
    evpi: Option<f64>,
    id: &str,
) -> Result<Valued, EvsiError> {
    let DecisionPrior::Draws(states) = prior else {
        return Err(EvsiError::DecisionValuesNeedDraws);
    };
    let columns: Vec<usize> = request
        .action_ids
        .iter()
        .map(|action| values.action_ids.iter().position(|v| v == action))
        .collect::<Option<Vec<_>>>()
        .ok_or(EvsiError::ActionSetChanged)?;
    if values.action_ids.len() != request.action_ids.len() {
        return Err(EvsiError::ActionSetChanged);
    }
    let table = DecisionTable::build(problem, states)?;
    let n_actions = problem.actions.len();
    // Center both prior and externally supplied branch values at a common
    // represented utility before summing. Coherence is an absolute error in
    // these utility differences, not relative to an arbitrary utility origin.
    // A common anchor cancels only for a normalized branch law. Refuse
    // substantive missing mass rather than silently renormalizing it away.
    let anchor = table.utility(table.admissible[0], 0);
    let branch_value =
        |branch: usize, action: usize| values.values[branch][columns[action]] - anchor;
    let prior_eu = coherent_action_means(
        table.n_outcomes,
        n_actions,
        |action, draw| table.utility(action, draw) - anchor,
        &values.branch_probabilities,
        branch_value,
    )
    .ok_or_else(|| EvsiError::DecisionValuesIncoherent(id.to_owned()))?;
    if !coherent_affine_branches(
        states,
        n_actions,
        |action, draw| table.utility(action, draw),
        &values.branch_probabilities,
        |branch, action| values.values[branch][columns[action]],
    ) {
        return Err(EvsiError::DecisionValuesIncoherent(id.to_owned()));
    }
    let mut bayes_action = table.admissible[0];
    let mut centered_best = prior_eu[bayes_action];
    for &action in &table.admissible[1..] {
        if prior_eu[action] > centered_best {
            bayes_action = action;
            centered_best = prior_eu[action];
        }
    }
    let after = antecedent_kernels::numeric::CompensatedSum::of(
        values.branch_probabilities.iter().enumerate().filter(|(_, p)| **p > 0.0).map(|(y, p)| {
            let best = table
                .admissible
                .iter()
                .map(|&a| branch_value(y, a))
                .fold(f64::NEG_INFINITY, f64::max);
            p * best
        }),
    );
    if !after.is_finite() {
        return Err(EvsiError::DecisionValuesIncoherent(id.to_owned()));
    }
    let prior_best = anchor + centered_best;
    let integration = IntegrationReport {
        method: IntegrationMethod::ExternallyComputed,
        replicates: 0,
        stderr: 0.0,
        ess: None,
        converged: true,
        early_stopped: false,
    };
    // The per-request value of perfect information, shared by every candidate.
    let evpi = evpi.ok_or(EvsiError::DecisionValuesNeedDraws)?;
    Ok(Valued {
        evsi: after - centered_best,
        integration,
        evpi,
        prior_expected_utility: prior_best,
        bayes_action,
        stream_digest: None,
    })
}

/// Prior mass of every row, normalized.
fn prior_masses(prior: &DecisionPrior<f64>) -> Option<Vec<f64>> {
    match prior {
        DecisionPrior::Draws(states) => Some(vec![1.0 / states.len() as f64; states.len()]),
        DecisionPrior::WeightedDraws { weights, .. } => {
            let total: f64 = weights.iter().sum();
            Some(weights.iter().map(|w| w / total).collect())
        }
        DecisionPrior::Normal { .. } => None,
    }
}

fn posterior_rows_value<A>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    rows: &ExternalPosteriorRows,
    candidate: &EvsiCandidate,
    request: &EvsiRequest,
) -> Result<Valued, EvsiError> {
    let id = &candidate.semantic_id;
    // The provider updated these prior masses; a different belief is a different problem.
    let masses = prior_masses(prior).ok_or_else(|| EvsiError::PriorStatesMismatch(id.clone()))?;
    if masses.len() != rows.weights.len()
        || masses.iter().zip(&rows.weights).any(|(a, b)| (a - b).abs() > 1e-9)
    {
        return Err(EvsiError::PriorStatesMismatch(id.clone()));
    }
    let analysis = PreposteriorAnalysis::for_supplied_posteriors(problem, prior)?;
    let value =
        analysis.supplied_posterior_value(rows.branch_masses.as_deref(), &rows.posterior)?;
    let integration = if rows.branch_masses.is_some() {
        IntegrationReport {
            method: IntegrationMethod::Exact,
            replicates: 0,
            stderr: 0.0,
            ess: None,
            converged: true,
            early_stopped: true,
        }
    } else {
        IntegrationReport {
            method: IntegrationMethod::MonteCarlo,
            replicates: value.replicates,
            stderr: value.stderr,
            ess: Some(value.replicates as f64),
            converged: value.stderr <= request.mc_error_tolerance,
            early_stopped: true,
        }
    };
    Ok(Valued {
        evsi: value.mean,
        integration,
        evpi: analysis.expected_value_of_perfect_information(),
        prior_expected_utility: analysis.prior_expected_utility(),
        bayes_action: analysis.bayes_action(),
        stream_digest: None,
    })
}

fn evaluate_candidate<A: Clone>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    candidate: &EvsiCandidate,
    evidence: Option<&EvsiEvidence<'_>>,
    prior_evpi: Option<f64>,
    ctx: &ExecutionContext,
) -> Result<Evaluated, EvsiError> {
    let id = &candidate.semantic_id;
    let overlap = candidate_overlap(request, candidate, evidence)?;
    let prepared = candidate.provider.prepare(&candidate.signal_request)?;
    if prepared.receipt.request_fingerprint != candidate.signal_request.fingerprint() {
        return Err(EvsiError::ReceiptMismatch(id.clone()));
    }
    if let Some(bound) = &prepared.bound_states {
        let aligned = match prior {
            DecisionPrior::Draws(states) | DecisionPrior::WeightedDraws { states, .. } => {
                states.len() == bound.len()
                    && states.iter().zip(bound).all(|(a, b)| state_key(*a) == state_key(*b))
            }
            DecisionPrior::Normal { .. } => false,
        };
        if !aligned {
            return Err(EvsiError::PriorStatesMismatch(id.clone()));
        }
    }
    // External posterior tables are currently validated against uniform prior
    // masses. They cannot represent an update of an unequal-weight prior.
    if matches!(prior, DecisionPrior::WeightedDraws { .. })
        && prepared.receipt.update_mode == SignalUpdateMode::ExternalPosterior
        && matches!(prepared.law, PreparedLaw::Likelihood(_))
    {
        return Err(EvsiError::Design(DesignError::Config(
            "external posterior tables require an equally weighted prior".into(),
        )));
    }
    let valued = match &prepared.law {
        PreparedLaw::Likelihood(signal) => {
            // The prepared signal's own sample-size rule is authoritative. A copy of
            // the default design-field rule refused an overriding signal (one that
            // answers the request's `n`) whenever the design's row count differed.
            if signal.sample_size(&candidate.design) != Some(candidate.signal_request.sample_size) {
                return Err(EvsiError::SampleSizeMismatch(id.clone()));
            }
            likelihood_value(problem, prior, signal, candidate, request, ctx)?
        }
        PreparedLaw::PosteriorRows(rows) => {
            posterior_rows_value(problem, prior, rows, candidate, request)?
        }
        PreparedLaw::DecisionValues(values) => {
            if !problem.statewise_constraints.is_empty() {
                return Err(EvsiError::DecisionValuesNeedDraws);
            }
            values_value(problem, prior, values, request, prior_evpi, id)?
        }
    };
    let Valued { evsi, integration, evpi, prior_expected_utility, bayes_action, stream_digest } =
        valued;
    if problem.statewise_constraints.is_empty()
        && let Some(which) = evsi_bound_violation(evsi, evpi, integration.stderr)
    {
        return Err(EvsiError::BoundViolation(which));
    }
    // The law travels with the evaluation (`EvaluatedEvsi`), so sealing needs no memo.
    if ctx.cancellation.is_cancelled() {
        return Err(EvsiError::Cancelled);
    }
    Ok(Evaluated {
        receipt: prepared.receipt.clone(),
        prepared,
        evsi,
        integration,
        evpi,
        prior_expected_utility,
        bayes_action,
        overlap,
        stream_digest,
    })
}

fn assumptions(
    request: &EvsiRequest,
    prior: &DecisionPrior<f64>,
    evaluated: &Evaluated,
) -> Vec<String> {
    let mut out = vec![
        format!("conditional_independence:{}", evaluated.receipt.conditional_independence),
        "terminal_action_set_identical_before_and_after_information".to_owned(),
        format!("utility_units:{}", request.utility_unit),
        format!("provider_trust:{}", evaluated.receipt.trust.as_str()),
        format!("update_mode:{}", evaluated.receipt.update_mode.as_str()),
        format!("integration:{}", evaluated.integration.method.as_str()),
        match prior {
            DecisionPrior::Draws(_) => "prior:equally_weighted_draws".to_owned(),
            DecisionPrior::WeightedDraws { .. } => "prior:weighted_draws".to_owned(),
            DecisionPrior::Normal { .. } => "prior:normal_conjugate".to_owned(),
        },
    ];
    if evaluated.receipt.update_mode.externally_computed() {
        out.push("update_computed_externally_not_verified_by_antecedent".to_owned());
    }
    if let Some(digest) = &evaluated.stream_digest {
        out.push(format!("monte_carlo_streams:{digest}"));
    }
    out
}

/// Evaluate EVSI for every candidate (canonical semantic-id order, bounded by
/// `max_candidates`) and rank them by net value when a valid cost mapping is
/// supplied, otherwise by EVSI.
///
/// The ranking depends only on the candidate set, not the order it was supplied in.
///
/// # Errors
///
/// Invalid requests, signal refusals, source overlap, sample-size or action-set
/// mismatches, incoherent external values, cost-unit mismatches, bound violations,
/// cancellation, and decision-analysis failures.
pub fn evaluate_evsi<A: Clone + Sync>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    cancellation: &CancellationToken,
) -> Result<EvsiReport, EvsiError> {
    evaluate(problem, prior, request, None, cancellation)
}

/// [`evaluate_evsi`] with the prior's and each study's observations resolved through
/// an [`EvidenceLedger`] (lineage included), so derived, subset or duplicate data is
/// refused as shared and an undeclared source or unbound candidate is refused as
/// unknown rather than treated as independent.
///
/// # Errors
///
/// As [`evaluate_evsi`], plus [`EvsiError::SourceOverlapUnknown`], and an invalid
/// request when the request's own observation-id lists are non-empty (the ledger is
/// the only overlap model on this path).
pub fn evaluate_evsi_with_evidence<A: Clone + Sync>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    evidence: &EvsiEvidence<'_>,
    cancellation: &CancellationToken,
) -> Result<EvsiReport, EvsiError> {
    if !request.prior_observation_ids.is_empty()
        || request.candidates.iter().any(|c| !c.reused_observation_ids.is_empty())
    {
        return Err(EvsiError::InvalidRequest(
            "observation id lists must be empty when overlap is read from the ledger",
        ));
    }
    evaluate(problem, prior, request, Some(evidence), cancellation)
}

fn evaluate<A: Clone + Sync>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    evidence: Option<&EvsiEvidence<'_>>,
    cancellation: &CancellationToken,
) -> Result<EvsiReport, EvsiError> {
    let mut ctx =
        ExecutionContext::production(request.rng_seed, antecedent_core::default_user_threads());
    ctx.cancellation = cancellation.clone();
    evaluate_in_context(problem, prior, request, evidence, &ctx).map(EvaluatedEvsi::into_report)
}

/// Evaluate EVSI using the caller's admission pool, parallelism, cancellation
/// and cache policy. The request's declared seed still defines all draw streams.
///
/// # Errors
/// As [`evaluate_evsi`], including caller cancellation or refused integration.
pub fn evaluate_evsi_with_context<A: Clone + Sync>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    ctx: &ExecutionContext,
) -> Result<EvaluatedEvsi, EvsiError> {
    evaluate_in_context(problem, prior, request, None, ctx)
}

#[doc(hidden)]
pub fn evaluate_in_context<A: Clone + Sync>(
    problem: &DecisionProblem<A, f64>,
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    evidence: Option<&EvsiEvidence<'_>>,
    ctx: &ExecutionContext,
) -> Result<EvaluatedEvsi, EvsiError> {
    if ctx.cancellation.is_cancelled() {
        return Err(EvsiError::Cancelled);
    }
    // Keep scientific stream identity tied to the request, while cloning shares
    // the caller's live pool and cancellation rather than resetting either.
    let mut ctx = ctx.clone();
    ctx.rng = antecedent_core::RngFactory::from_seed(request.rng_seed);
    validate_request(problem, request)?;
    request.rank_config.validate()?;
    // The value of perfect information depends on the problem and the prior draws alone.
    let prior_evpi = if problem.statewise_constraints.is_empty() {
        match prior {
            DecisionPrior::Draws(states) => {
                Some(evaluate_decision(problem, states)?.posterior_regret)
            }
            DecisionPrior::WeightedDraws { .. } | DecisionPrior::Normal { .. } => None,
        }
    } else {
        None
    };
    let mut ordered: Vec<&EvsiCandidate> = request.candidates.iter().collect();
    ordered.sort_by(|a, b| a.semantic_id.cmp(&b.semantic_id));
    let supplied = ordered.len();
    let unevaluated_ids: Vec<String> =
        ordered.iter().skip(request.max_candidates).map(|c| c.semantic_id.clone()).collect();
    ordered.truncate(request.max_candidates);
    // Replicate streams are keyed by (seed, purpose, replicate) and shared by every
    // candidate (common random numbers), so neither the index order of `map_indexed` nor
    // the catalog moves them.
    let evaluated = ctx.map_indexed(ordered.len(), |index, ctx| {
        if ctx.cancellation.is_cancelled() {
            return Err(EvsiError::Cancelled);
        }
        evaluate_candidate(problem, prior, request, ordered[index], evidence, prior_evpi, ctx)
    })?;
    let search = SearchReceipt {
        supplied,
        evaluated: ordered.len(),
        truncated: !unevaluated_ids.is_empty(),
        unevaluated_ids,
    };
    if ctx.cancellation.is_cancelled() {
        return Err(EvsiError::Cancelled);
    }
    let report = assemble(prior, request, &ordered, &evaluated, search);
    let laws = evaluated.into_iter().map(|value| value.prepared).collect();
    Ok(EvaluatedEvsi { report, laws })
}

#[doc(hidden)]
pub fn assemble(
    prior: &DecisionPrior<f64>,
    request: &EvsiRequest,
    ordered: &[&EvsiCandidate],
    evaluated: &[Evaluated],
    search: SearchReceipt,
) -> EvsiReport {
    let map = request.cost_map.as_ref();
    let mut rows: Vec<EvsiCandidateRow> = ordered
        .iter()
        .zip(evaluated)
        .map(|(candidate, e)| {
            let cost_utility = map.map(|m| m.utility_per_cost * candidate.cost.amount);
            EvsiCandidateRow {
                semantic_id: candidate.semantic_id.clone(),
                evsi: e.evsi,
                integration: e.integration,
                evpi: e.evpi,
                sample_size: candidate.signal_request.sample_size,
                study_cost: candidate.cost.clone(),
                study_cost_utility: cost_utility,
                net_value: cost_utility.map(|c| e.evsi - c),
                rank: 0,
                rank_uncertain: false,
                provider_trust: e.receipt.trust,
                update_mode: e.receipt.update_mode,
                signal_receipt: e.receipt.clone(),
                source_overlap: e.overlap.clone(),
                assumptions: assumptions(request, prior, e),
            }
        })
        .collect();
    let key = |row: &EvsiCandidateRow| row.net_value.unwrap_or(row.evsi);
    rows.sort_by(|a, b| key(b).total_cmp(&key(a)).then_with(|| a.semantic_id.cmp(&b.semantic_id)));
    let ranked = rank_rows(
        &rows
            .iter()
            .map(|row| AdjacentRank {
                key: key(row),
                stderr: row.integration.stderr,
                id: row.semantic_id.as_str(),
            })
            .collect::<Vec<_>>(),
        request.tie_tolerance,
    );
    let ties = ranked.ties;
    for (i, row) in rows.iter_mut().enumerate() {
        row.rank = i;
        row.rank_uncertain = ranked.uncertain[i];
    }
    let first = evaluated.first();
    EvsiReport {
        decision_contract_identity: request.decision_contract_identity.clone(),
        utility_unit: request.utility_unit.clone(),
        action_ids: request.action_ids.clone(),
        bayes_action: first.map_or(0, |e| e.bayes_action),
        prior_expected_utility: first.map_or(0.0, |e| e.prior_expected_utility),
        evpi: first.map_or(0.0, |e| e.evpi),
        rng_seed: request.rng_seed,
        cost_map: request.cost_map.clone(),
        basis: if map.is_some() { RankingBasis::NetValue } else { RankingBasis::Evsi },
        candidates: rows,
        ties,
        search,
    }
}

#[cfg(test)]
mod future_study_tests {
    use antecedent_kernels::{norm_pdf, norm_sf};

    use super::{
        AffineStateUtility, FutureStudyError, FutureStudyProgram, IntegrationMethod,
        NormalMeanFutureData, NormalMeanKnownVarianceUpdate, NormalStateBelief, StudyAction,
    };

    const TOL: f64 = 1e-12;
    const PRIOR_VARIANCE: f64 = 1.0;
    const SAMPLE_SIZE: u64 = 4;
    const NOISE_VARIANCE: f64 = 12.0;
    /// `0.5 * (φ(1) − (1 − Φ(1)))` for `s = 1/2` and `z = 1`.
    const EVSI_AT_HALF: f64 = 0.041_657_735_293_843_15;

    const fn near(left: f64, right: f64) -> bool {
        (left - right).abs() <= TOL
    }

    fn program(mean: f64, study_cost: Option<f64>) -> FutureStudyProgram {
        FutureStudyProgram::try_new(
            NormalStateBelief::try_new(mean, PRIOR_VARIANCE).expect("belief"),
            NormalMeanFutureData::try_new(SAMPLE_SIZE, NOISE_VARIANCE).expect("data"),
            NormalMeanKnownVarianceUpdate,
            vec![
                StudyAction::try_new("stay").expect("stay"),
                StudyAction::try_new("treat").expect("treat"),
            ],
            AffineStateUtility::try_new(vec![0.0, 0.0], vec![0.0, 1.0]).expect("utility"),
            study_cost,
        )
        .expect("program")
    }

    /// `s² = τ² n τ² / (n τ² + σ²)`, `z = |μ₀| / s`, `EVSI = s (φ(z) − z (1 − Φ(z)))`.
    ///
    /// Stay pays 0 and treat pays `θ`, so the actions are indifferent at 0 and the
    /// slope gap is 1. This is the normal linear-loss integral, not a sample.
    fn closed_form_evsi(mean: f64) -> f64 {
        let n = SAMPLE_SIZE as f64;
        let spread_sq = PRIOR_VARIANCE * n * PRIOR_VARIANCE / (n * PRIOR_VARIANCE + NOISE_VARIANCE);
        let spread = spread_sq.sqrt();
        let z = mean.abs() / spread;
        spread * (norm_pdf(z) - z * norm_sf(z))
    }

    const fn conjugate_posterior(sample_mean: f64) -> (f64, f64) {
        let n = SAMPLE_SIZE as f64;
        let prior_precision = 1.0 / PRIOR_VARIANCE;
        let data_precision = n / NOISE_VARIANCE;
        let posterior_precision = prior_precision + data_precision;
        let mean = (prior_precision * 0.5 + data_precision * sample_mean) / posterior_precision;
        (mean, 1.0 / posterior_precision)
    }

    #[test]
    fn conjugate_normal_mean_update_and_decision_matches_closed_form_evsi() {
        let analytic = closed_form_evsi(0.5);
        assert!(
            near(analytic, EVSI_AT_HALF),
            "closed form {analytic} left the normal linear-loss constant"
        );

        let (mean_at_two, variance_at_two) = conjugate_posterior(2.0);
        assert!(near(mean_at_two, 7.0 / 8.0));
        assert!(near(variance_at_two, 3.0 / 4.0));
        let decided = program(0.5, None).updated_decision(2.0).expect("posterior decision");
        assert!(near(decided.posterior_mean, mean_at_two));
        assert!(near(decided.posterior_variance, variance_at_two));
        let treat_if_positive = usize::from(mean_at_two > 0.0);
        assert_eq!(decided.action_index, treat_if_positive);
        assert!(near(decided.expected_utility, mean_at_two));

        let (mean_at_minus_three, _) = conjugate_posterior(-3.0);
        assert!(near(mean_at_minus_three, -3.0 / 8.0));
        let abstain = program(0.5, None).updated_decision(-3.0).expect("posterior decision");
        assert_eq!(abstain.action_index, 0);
        assert!(near(abstain.expected_utility, 0.0));
        assert!(near(abstain.posterior_variance, variance_at_two));

        let (_, variance_at_prior) = conjugate_posterior(0.5);
        let spread = (PRIOR_VARIANCE - variance_at_prior).sqrt();
        let z = 0.5 / spread;
        let from_update = spread * (norm_pdf(z) - z * norm_sf(z));
        assert!(near(from_update, analytic));

        for mean in [-0.5_f64, 0.0, 0.5] {
            let value = program(mean, None).evaluate_future_study().expect("evsi");
            assert_eq!(value.integration, IntegrationMethod::Exact);
            assert!(near(value.gross_evsi, closed_form_evsi(mean)));
            assert!(near(value.prior_expected_utility, mean.max(0.0)));
            assert!(near(
                value.preposterior_expected_utility,
                value.prior_expected_utility + value.gross_evsi
            ));
            assert!(value.study_cost.is_none());
            assert!(value.net_value.is_none());
            let z_perfect = mean.abs() / PRIOR_VARIANCE.sqrt();
            let evpi =
                PRIOR_VARIANCE.sqrt() * (norm_pdf(z_perfect) - z_perfect * norm_sf(z_perfect));
            assert!(value.gross_evsi <= evpi + TOL);
            assert!(value.gross_evsi >= -TOL);
        }
        assert!(near(program(0.5, None).gross_evsi().expect("gross"), analytic));
        assert!(near(from_update, program(0.5, None).gross_evsi().expect("gross")));
    }

    #[test]
    fn small_information_is_not_lost_to_cancellation() {
        // tau^2 = 1, sigma^2 = 1e12, n = 1: the preposterior variance is
        // 1 * 1 / (1 + 1e12) ~ 1e-12, and the two actions pay 1e9 and 1e9 + theta, so
        // they are indifferent at the prior mean 0 with slope gap 1.
        // EVSI = s * phi(0) = s / sqrt(2 pi), s = 1e-6 / sqrt(1 + 1e-12).
        let program = FutureStudyProgram::try_new(
            NormalStateBelief::try_new(0.0, 1.0).expect("belief"),
            NormalMeanFutureData::try_new(1, 1e12).expect("data"),
            NormalMeanKnownVarianceUpdate,
            vec![
                StudyAction::try_new("stay").expect("stay"),
                StudyAction::try_new("treat").expect("treat"),
            ],
            AffineStateUtility::try_new(vec![1e9, 1e9], vec![0.0, 1.0]).expect("utility"),
            None,
        )
        .expect("program");
        let spread = 1e-6 / (1.0_f64 + 1e-12).sqrt();
        let expected = spread / (2.0 * std::f64::consts::PI).sqrt();
        let got = program.evaluate_future_study().expect("evsi");
        assert!(
            (got.gross_evsi - expected).abs() <= 1e-12 * expected,
            "{} vs {expected}",
            got.gross_evsi
        );
        assert_eq!(got.prior_expected_utility.to_bits(), 1e9_f64.to_bits());
    }

    #[test]
    fn gross_evsi_ignores_study_cost_and_absent_cost_is_not_netted() {
        let bare = program(0.5, None).evaluate_future_study().expect("bare");
        let priced = program(0.5, Some(0.01));
        let priced_value = priced.evaluate_future_study().expect("priced");
        let declared_zero = program(0.5, Some(0.0)).evaluate_future_study().expect("zero");

        assert!(bare.net_value.is_none());
        assert!(bare.study_cost.is_none());
        assert!(priced.study_cost().is_some());
        assert!(near(priced.gross_evsi().expect("gross ignores cost"), bare.gross_evsi));
        assert!(near(priced_value.gross_evsi, bare.gross_evsi));
        assert!(near(priced_value.study_cost.expect("declared cost"), 0.01));
        assert!(near(
            priced_value.net_value.expect("declared cost has a net"),
            bare.gross_evsi - 0.01
        ));
        assert!(near(declared_zero.gross_evsi, bare.gross_evsi));
        assert!(declared_zero.study_cost.is_some());
        assert!(near(declared_zero.study_cost.expect("zero is declared"), 0.0));
        assert!(near(declared_zero.net_value.expect("zero cost is subtracted"), bare.gross_evsi));
        assert_eq!(priced.actions().len(), 2);
        assert_eq!(priced.actions().first().expect("stay").id(), "stay");
        assert_eq!(priced.actions().get(1).expect("treat").id(), "treat");
    }

    #[test]
    fn future_study_program_rejects_invalid_belief_data_utility_and_cost() {
        assert!(matches!(
            NormalStateBelief::try_new(0.0, 0.0),
            Err(FutureStudyError::InvalidBelief)
        ));
        assert!(matches!(
            NormalStateBelief::try_new(f64::NAN, 1.0),
            Err(FutureStudyError::InvalidBelief)
        ));
        assert!(matches!(
            NormalStateBelief::try_new(0.0, f64::INFINITY),
            Err(FutureStudyError::InvalidBelief)
        ));
        assert!(matches!(
            NormalMeanFutureData::try_new(0, 1.0),
            Err(FutureStudyError::InvalidFutureData)
        ));
        assert!(matches!(
            NormalMeanFutureData::try_new(4, 0.0),
            Err(FutureStudyError::InvalidFutureData)
        ));
        assert!(matches!(StudyAction::try_new(" "), Err(FutureStudyError::BlankAction)));
        assert!(matches!(
            AffineStateUtility::try_new(vec![0.0], vec![0.0, 1.0]),
            Err(FutureStudyError::InvalidUtility)
        ));
        assert!(matches!(
            AffineStateUtility::try_new(vec![f64::NAN], vec![1.0]),
            Err(FutureStudyError::InvalidUtility)
        ));

        let belief = NormalStateBelief::try_new(0.5, 1.0).expect("belief");
        let data = NormalMeanFutureData::try_new(4, 12.0).expect("data");
        let stay = StudyAction::try_new("stay").expect("stay");
        let treat = StudyAction::try_new("treat").expect("treat");
        let utility = AffineStateUtility::try_new(vec![0.0, 0.0], vec![0.0, 1.0]).expect("utility");
        let one = AffineStateUtility::try_new(vec![0.0], vec![1.0]).expect("one");
        assert!(matches!(
            FutureStudyProgram::try_new(
                belief,
                data,
                NormalMeanKnownVarianceUpdate,
                vec![],
                one.clone(),
                None,
            ),
            Err(FutureStudyError::EmptyActions)
        ));
        assert!(matches!(
            FutureStudyProgram::try_new(
                belief,
                data,
                NormalMeanKnownVarianceUpdate,
                vec![stay.clone(), treat.clone()],
                one,
                None,
            ),
            Err(FutureStudyError::InvalidUtility)
        ));
        assert!(matches!(
            FutureStudyProgram::try_new(
                belief,
                data,
                NormalMeanKnownVarianceUpdate,
                vec![stay.clone(), StudyAction::try_new("stay").expect("dup")],
                utility.clone(),
                None,
            ),
            Err(FutureStudyError::DuplicateAction)
        ));
        for cost in [Some(-1.0), Some(f64::NAN), Some(f64::INFINITY)] {
            assert!(matches!(
                FutureStudyProgram::try_new(
                    belief,
                    data,
                    NormalMeanKnownVarianceUpdate,
                    vec![stay.clone(), treat.clone()],
                    utility.clone(),
                    cost,
                ),
                Err(FutureStudyError::InvalidCost)
            ));
        }
        assert!(matches!(
            program(0.5, None).updated_decision(f64::NAN),
            Err(FutureStudyError::InvalidObservation)
        ));
    }
}

#[cfg(test)]
mod direct_identity_tests {
    use std::sync::Arc;

    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_core::ExecutionContext;

    use super::{
        CostToUtilityMap, DecisionPrior, Evaluated, EvsiCandidate, EvsiRequest, IntegrationMethod,
        IntegrationReport, PreparedLaw, SearchReceipt, SignalReceipt, SignalTrustLabel,
        SignalUpdateMode, SourceOverlapDiagnostics, StudyCostSpec, assemble, evaluate_in_context,
    };
    use crate::candidate::{CandidateDesign, DesignCost, SamplingPlan};
    use crate::decision::{AffineUtility, DecisionProblem};
    use crate::ranker::DesignRankConfig;
    use crate::signal::{
        ExternalDecisionValues, NativeBinomialSignal, SignalLimits, SignalProvider, SignalRequest,
    };

    fn quantity(id: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "1".into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn receipt() -> SignalReceipt {
        SignalReceipt {
            request_fingerprint: "fingerprint".into(),
            candidate_id: "cand".into(),
            prior_id: "prior".into(),
            sample_size: 2,
            rng_seed: 1,
            family: "binomial".into(),
            update_mode: SignalUpdateMode::NativeUpdate,
            trust: SignalTrustLabel::NativeSupported,
            attestor: None,
            provider_identity: None,
            evidence_lineage: vec!["lineage".into()],
            conditional_independence: "iid_given_state".into(),
            limits: SignalLimits::default(),
            law_digest: "law".into(),
        }
    }

    fn evaluated(evsi: f64, bayes_action: usize) -> Evaluated {
        let receipt = receipt();
        Evaluated {
            prepared: crate::signal::PreparedSignal {
                law: PreparedLaw::DecisionValues(ExternalDecisionValues {
                    branch_probabilities: vec![1.0],
                    action_ids: vec!["abstain".into(), "bet".into()],
                    values: vec![vec![0.0, evsi]],
                }),
                receipt: receipt.clone(),
                bound_states: None,
            },
            evsi,
            integration: IntegrationReport {
                method: IntegrationMethod::Exact,
                replicates: 0,
                stderr: 0.0,
                ess: None,
                converged: true,
                early_stopped: false,
            },
            evpi: 0.125,
            prior_expected_utility: 0.0,
            bayes_action,
            receipt,
            overlap: SourceOverlapDiagnostics { observations_checked: 0, overlapping: Vec::new() },
            stream_digest: None,
        }
    }

    fn study(id: &str, evsi_unused: f64) -> EvsiCandidate {
        let _ = evsi_unused;
        let request = SignalRequest {
            candidate_id: id.into(),
            prior_id: "prior".into(),
            state_quantity: quantity("theta"),
            observation_quantity: quantity("signal"),
            sample_size: 2,
            rng_seed: 11,
            evidence_lineage: vec!["snapshot:a".into()],
            conditional_independence: "iid_given_state".into(),
            limits: SignalLimits::default(),
        };
        EvsiCandidate {
            semantic_id: id.into(),
            design: CandidateDesign::IncreaseSamplingRate(SamplingPlan {
                additional_samples: 2,
                cost: DesignCost::zero(),
                tag: 0,
            }),
            signal_request: request,
            provider: Arc::new(NativeBinomialSignal) as Arc<dyn SignalProvider>,
            cost: StudyCostSpec { amount: 0.0, unit: "utility".into() },
            reused_observation_ids: Vec::new(),
        }
    }

    fn request(action_ids: &[&str], candidates: Vec<EvsiCandidate>) -> EvsiRequest {
        EvsiRequest {
            decision_contract_identity: "contract".into(),
            utility_unit: "utility".into(),
            action_ids: action_ids.iter().map(|id| (*id).to_owned()).collect(),
            candidates,
            cost_map: None::<CostToUtilityMap>,
            require_net_value: false,
            prior_observation_ids: Vec::new(),
            rank_config: DesignRankConfig {
                min_batches: 1,
                max_batches: 1,
                batch_size: 1,
                rank_uncertainty_threshold: 0.0,
            },
            rng_seed: 5,
            mc_error_tolerance: 1e-3,
            tie_tolerance: 1e-12,
            max_candidates: 16,
        }
    }

    #[test]
    fn assemble_ranks_by_value_and_copies_action_ids_in_request_order() {
        let prior = DecisionPrior::Draws(vec![0.5]);
        let low = study("low", 0.0);
        let high = study("high", 0.0);
        let search = SearchReceipt {
            supplied: 2,
            evaluated: 2,
            truncated: false,
            unevaluated_ids: Vec::new(),
        };
        let forward = assemble(
            &prior,
            &request(&["z-stay", "a-treat"], vec![low.clone(), high.clone()]),
            &[&low, &high],
            &[evaluated(0.1, 1), evaluated(0.4, 0)],
            search.clone(),
        );
        let backward = assemble(
            &prior,
            &request(&["z-stay", "a-treat"], vec![low.clone(), high.clone()]),
            &[&high, &low],
            &[evaluated(0.4, 0), evaluated(0.1, 1)],
            search,
        );
        assert_eq!(forward.candidates[0].semantic_id, "high");
        assert_eq!(backward.candidates[0].semantic_id, "high");
        assert_eq!(forward.action_ids[forward.bayes_action], "a-treat");
        let swapped_ids = assemble(
            &prior,
            &request(&["a-treat", "z-stay"], vec![low, high]),
            &[],
            &[evaluated(0.1, 1)],
            SearchReceipt {
                supplied: 1,
                evaluated: 1,
                truncated: false,
                unevaluated_ids: Vec::new(),
            },
        );
        assert_eq!(swapped_ids.bayes_action, 1);
        assert_ne!(swapped_ids.action_ids[swapped_ids.bayes_action], "a-treat");
    }

    #[test]
    fn evaluate_in_context_orders_tied_candidates_by_semantic_id() {
        let utility = AffineUtility::new(vec![0.0, -0.5], vec![0.0, 1.0]).unwrap();
        let problem = DecisionProblem::new(vec![0, 1], Arc::new(utility), vec![]);
        let prior = DecisionPrior::Draws(vec![0.25, 0.75]);
        let ctx = ExecutionContext::for_tests(1);
        let make = |id: &str| study(id, 0.0);
        let ids = ["b".to_owned(), "a".to_owned(), "c".to_owned()];
        crate::identity_laws::set_laws(&ids, |items| {
            if items
                .iter()
                .enumerate()
                .any(|(i, id)| items[..i].iter().any(|earlier| earlier == id))
            {
                return None;
            }
            let candidates: Vec<_> = items.iter().map(|id| make(id)).collect();
            evaluate_in_context(
                &problem,
                &prior,
                &request(&["abstain", "bet"], candidates),
                None,
                &ctx,
            )
            .ok()
            .map(|evaluated| {
                evaluated
                    .report
                    .candidates
                    .into_iter()
                    .map(|row| row.semantic_id)
                    .collect::<Vec<_>>()
            })
        });
        let mut bounded = request(&["abstain", "bet"], vec![make("c"), make("a"), make("b")]);
        bounded.max_candidates = 2;
        let report = evaluate_in_context(&problem, &prior, &bounded, None, &ctx).unwrap().report;
        assert!(report.search.truncated);
        assert_eq!(report.search.unevaluated_ids, vec!["c".to_owned()]);
    }
}

#[cfg(test)]
#[path = "evsi_worker_tests.rs"]
mod worker_admission_tests;
