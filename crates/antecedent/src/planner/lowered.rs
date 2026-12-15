//! The lowered program `Study::compile` attaches to every physical plan.
//!
//! One value per compiled route holds the six compiler layers: the scientific
//! problem, the identification product, the statistical program, the evidence and
//! decision program, the physical layer, and the claim the execution must publish.
//! Dispatch refuses a plan that carries none. The physical record itself stays on
//! [`crate::planner::PhysicalExecutionPlan`]; this value carries the operators and
//! design shape that record was planned from.
//!
//! The identity covers layers one to four and six. Layer five is execution
//! accounting: a data refresh may re-plan it without changing what was compiled.
//! Every finish writes that fingerprint through `encode_invariant`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod chain;
mod decision;

#[cfg(test)]
pub(crate) use decision::child_codec::round_trip;
mod linear_gaussian;
mod planning;
#[cfg(test)]
mod site_tests;

use std::sync::Arc;

use antecedent_contract::{ClaimKind, DataClassification};
use antecedent_core::{
    CanonicalWriter, PhysicalOperator, ScientificTarget, SemanticDigest, VariableId,
};
use antecedent_expr::IdentifiedEstimand;
use antecedent_identify::{
    CompiledIdentificationProduct, Consumption, ConsumptionFacts, IdentificationResult,
    TargetStructure, consumption_decision,
};

use crate::analysis::IdentificationCache;
use crate::analysis::lowering::program_families::program_families;
use crate::analysis::lowering::{PlanRoute, RouteCell};
use crate::planner::statistical::StatisticalProgram;

pub use chain::ChainProgram;
pub use decision::UtilityForm;
pub use decision::{
    CarrierDemand, Composition, DecisionProgram, EvidenceDecisionProgram, EvidenceRole,
    EvidenceSourceRef, EvsiProgram,
};
pub use decision::{
    PreferenceChainInputFact, PreferenceDesignLawFact, PreferenceJointLawFact,
    PreferenceParameterFact, PreferenceQuantityFact, PreferenceValueFacts,
};
pub(crate) use linear_gaussian::{
    linear_gaussian_physical_operators, linear_gaussian_program_operators,
    linear_gaussian_scientific_problem, linear_gaussian_scientific_problem_in_units,
};
pub use planning::canon::CanonPut;
pub use planning::{PlanningProgram, SIMULATION_RECORD_BYTES, SimulationQuote};

const LOWERED_PROGRAM_TAG: &str = "antecedent.lowered_program";
const ATTACHED_DECISION_TAG: &str = "antecedent.lowered_program.attached_decision.v1";
const DECISION_FREE_TAG: &str = "antecedent.lowered_program.decision_free.v1";

/// How far a route's lowering has been carried. Every registered route cell lowers
/// each layer from its own scientific problem, except the atom operations a program
/// names as deferred: those are lowered and identified per posterior atom at execution.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum LoweringDepth {
    /// The route lowers each layer from its own scientific problem.
    Complete,
    /// The outer program is lowered; the named per-atom operations (their identification,
    /// estimator and executor) are chosen from each atom's structure at every execution
    /// and are not retained in this program.
    AtomOperationsDeferred {
        /// The deferred per-atom operations, in words.
        operations: &'static str,
    },
}

impl LoweringDepth {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Complete => "complete",
            Self::AtomOperationsDeferred { .. } => "atom_operations_deferred",
        }
    }

    /// The per-atom operations this lowering defers to execution, when it defers any.
    #[must_use]
    pub const fn deferred_operations(self) -> Option<&'static str> {
        match self {
            Self::Complete => None,
            Self::AtomOperationsDeferred { operations } => Some(operations),
        }
    }
}

/// Non-world-indexed functional a scientific problem asks for.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FunctionalKind {
    /// Law of an outcome under an intervention.
    InterventionalDistribution,
    /// Conditional outcome law given recorded evidence, optionally after an intervention.
    ConditionalObservation,
    /// Effect transmitted along a declared set of paths.
    PathSpecific,
    /// Unit-level counterfactual.
    Counterfactual,
    /// Attribution of an anomalous value to upstream mechanisms.
    AnomalyAttribution,
    /// Attribution of a distribution change to mechanism changes.
    ChangeAttribution,
    /// Detection of changed mechanisms.
    MechanismChange,
    /// Attribution of one unit's change.
    UnitChange,
    /// Matching on histories.
    HistoryMatch,
    /// Identified set rather than a point functional.
    IdentifiedSet,
    /// Contrast of randomized assignment arms (ITT, complier or treated-recipient effect).
    AssignmentContrast,
    /// Contrast of mean outcomes between two network exposure levels.
    ExposureContrast,
    /// Value of a fixed treatment policy against its reference policy.
    PolicyValue,
    /// Effect on the treated units or unit of a panel design.
    EffectOnTreated,
    /// Contrast of arm event-time laws: survival, restricted mean or cumulative incidence.
    SurvivalContrast,
    /// Value of a prescribed sequential treatment regime.
    RegimeValue,
    /// Derivative, average derivative, directional derivative or Jacobian of a response curve.
    ResponseDerivative,
    /// Contrast of an outcome functional between intervention worlds the world algebra
    /// cannot state (a callback action, or a schedule outside the horizon).
    InterventionContrast,
    /// A causal structure, structure class or structure posterior searched from the
    /// observational law.
    StructureSearch,
    /// An attribution computed under fitted mechanisms (intrinsic influence, root
    /// causes, distribution change, paths, feature relevance).
    Attribution,
    /// A simulation of fitted mechanisms (interventional draws, policy value, unit effects).
    Simulation,
    /// A quantity propagated through a chain of transformations: a measurement
    /// mapping, a transport, a pool, a derived quantity, a decision utility and a
    /// preposterior update.
    PropagatedChain,
    /// A graph-selected effect pooled across completed imputation tables.
    GraphImputationEffect,
    /// A noncausal association of an outcome with predictors in the observed law: a
    /// conditional law, regression coefficients, an association measure or a scored
    /// predictive model. It states no intervention.
    Association,
}

impl FunctionalKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InterventionalDistribution => "interventional_distribution",
            Self::ConditionalObservation => "conditional_observation",
            Self::PathSpecific => "path_specific",
            Self::Counterfactual => "counterfactual",
            Self::AnomalyAttribution => "anomaly_attribution",
            Self::ChangeAttribution => "change_attribution",
            Self::MechanismChange => "mechanism_change",
            Self::UnitChange => "unit_change",
            Self::HistoryMatch => "history_match",
            Self::IdentifiedSet => "identified_set",
            Self::AssignmentContrast => "assignment_contrast",
            Self::ExposureContrast => "exposure_contrast",
            Self::PolicyValue => "policy_value",
            Self::EffectOnTreated => "effect_on_treated",
            Self::SurvivalContrast => "survival_contrast",
            Self::RegimeValue => "regime_value",
            Self::ResponseDerivative => "response_derivative",
            Self::InterventionContrast => "intervention_contrast",
            Self::StructureSearch => "structure_search",
            Self::Attribution => "attribution",
            Self::Simulation => "simulation",
            Self::PropagatedChain => "propagated_chain",
            Self::GraphImputationEffect => "graph_imputation_effect",
            Self::Association => "association",
        }
    }
}

/// Authority of a lowered program fingerprint.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProgramIdentityScope {
    /// The fingerprint identifies the portable semantic program.
    Semantic,
    /// A runtime callback is identified only by its declaration, not its binding or state.
    RuntimeCallbackDeclarationOnly,
}

impl ProgramIdentityScope {
    /// Stable scope name in plan views.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Semantic => "semantic",
            Self::RuntimeCallbackDeclarationOnly => "runtime_callback_declaration_only",
        }
    }
}

/// What the scientific problem asks for.
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "public enum built once per problem; boxing a variant would change its public API"
)]
pub enum ProblemTarget {
    /// World-indexed target: worlds, a contrast, a dose-time surface, or mediation.
    Target(ScientificTarget),
    /// One world-indexed target per requested horizon, in request order: a
    /// multi-horizon mediation or a per-horizon family the query answers jointly.
    Targets(Arc<[ScientificTarget]>),
    /// A functional that is not indexed by intervention worlds, with the digest of the query
    /// (interventions, levels, conditioning, evaluation points) that defines it, so two queries of
    /// one kind have different identities for semantic-scope programs. Runtime callbacks
    /// identify their declaration only; see [`ProgramIdentityScope`].
    QueryFunctional {
        /// Kind of functional.
        kind: FunctionalKind,
        /// Outcome the functional reads, when it has one.
        outcome: Option<VariableId>,
        /// Canonical digest of the query the functional answers.
        query: [u8; 32],
    },
}

/// Layer one: the scientific problem.
#[derive(Clone, Debug)]
pub struct ScientificProblem {
    pub(crate) target: ProblemTarget,
    pub(crate) identity_scope: ProgramIdentityScope,
    // Live callback bindings belong to the compiled plan; never encoded into its fingerprint.
    pub(crate) runtime_query: Option<antecedent_core::CausalQuery>,
    pub(crate) plan_id: Arc<str>,
    pub(crate) data: DataClassification,
    pub(crate) graph_class: &'static str,
    pub(crate) query_variables: Arc<[VariableId]>,
    pub(crate) source_digest: Option<[u8; 32]>,
    pub(crate) support_coordinate: Option<Arc<str>>,
    pub(crate) supported: bool,
    /// Evidence status of the coordinate, read from the study at lowering. Not part of the
    /// program identity: the identity binds the coordinate and whether it is supported.
    pub(crate) support_status: Option<crate::support::CellStatus>,
}

impl ScientificProblem {
    /// What the problem asks for.
    #[must_use]
    pub const fn target(&self) -> &ProblemTarget {
        &self.target
    }

    /// Route record plan id.
    #[must_use]
    pub fn plan_id(&self) -> &str {
        &self.plan_id
    }

    /// Data modality the problem reads.
    #[must_use]
    pub const fn data(&self) -> DataClassification {
        self.data
    }

    /// Graph class of the supplied structure.
    #[must_use]
    pub const fn graph_class(&self) -> &'static str {
        self.graph_class
    }

    /// Variables the query names.
    #[must_use]
    pub fn query_variables(&self) -> &[VariableId] {
        &self.query_variables
    }

    /// Content digest of the source rows, when the lowering bound one.
    #[must_use]
    pub const fn source_digest(&self) -> Option<[u8; 32]> {
        self.source_digest
    }

    /// Support-matrix coordinate of the study, when the query is on the matrix axis.
    #[must_use]
    pub fn support_coordinate(&self) -> Option<&str> {
        self.support_coordinate.as_deref()
    }

    /// Whether the study's coordinate is a supported cell.
    #[must_use]
    pub const fn supported(&self) -> bool {
        self.supported
    }

    /// Evidence status of the study's support-matrix cell.
    #[must_use]
    pub const fn support_status(&self) -> Option<crate::support::CellStatus> {
        self.support_status
    }

    fn write(&self, writer: &mut CanonicalWriter) {
        match &self.target {
            ProblemTarget::Target(target) => {
                writer.text("target").bytes(target.identity().as_bytes());
            }
            ProblemTarget::Targets(targets) => {
                writer.text("targets").word(targets.len() as u64);
                for target in targets.iter() {
                    writer.bytes(target.identity().as_bytes());
                }
            }
            ProblemTarget::QueryFunctional { kind, outcome, query } => {
                writer
                    .text("query_functional")
                    .text(kind.as_str())
                    .opt_word(outcome.map(|id| u64::from(id.raw())))
                    .bytes(query);
            }
        }
        writer
            .text(&self.plan_id)
            .text(data_classification_name(self.data))
            .text(self.graph_class)
            .word(self.query_variables.len() as u64);
        for variable in &*self.query_variables {
            writer.word(u64::from(variable.raw()));
        }
        writer
            .opt_text(self.source_digest.as_ref().map(hex).as_deref())
            .opt_text(self.support_coordinate.as_deref())
            .word(u64::from(self.supported));
    }
}

/// Layer two: what identification the program carries.
#[derive(Clone, Debug)]
pub(crate) enum IdentificationLayer {
    /// Identification is left to preparation, which identifies and reports what it
    /// finds; the reason says why compile retained nothing.
    Deferred {
        /// Why compile retained no identification.
        reason: &'static str,
        /// The not-identified product the refusal came from, when the route reads one: its
        /// status, derivation and query. It is the record the evidence needs derive from;
        /// it is not an identification claim and preparation still raises the refusal.
        /// Not part of the program's identity: the declared graph and query already are.
        failure: Option<Arc<IdentificationResult>>,
    },
    /// Identified at compile and retained with the program; preparation installs
    /// these products and does not identify again.
    Retained(Arc<RetainedIdentification>),
    /// The route identifies on each execution.
    PerExecution {
        /// Why the route cannot retain one identification.
        reason: &'static str,
    },
    /// Identification of a feedback model that is not a graphical identification
    /// product of an acyclic model.
    NonGraphical(Arc<NonGraphicalIdentification>),
    /// The program claims no identification: it describes the observed law and states no
    /// causal contrast. When it follows a causal query that was refused, the refusal's
    /// reason code is retained.
    NotClaimed {
        /// Reason code of the refused causal query this program follows.
        refusal: Option<Arc<str>>,
    },
}

/// Identification a feedback program carries in place of a graphical product.
///
/// None of these is upgraded to graphical identification: a specified or fitted
/// model stays conditional on that model, a clamp-experiment recovery keeps the
/// directions its design leaves unresolved, and a cyclic input/output SCM
/// identification stays scoped to its theorem and premises.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) enum NonGraphicalIdentification {
    /// Conditional on the specified or fitted model whose digest is `model`.
    SpecifiedModelConditional {
        /// Digest of the model the answer is conditional on.
        model: [u8; 32],
    },
    /// Linear law recovered from declared clamp experiments.
    ExperimentalRecovery {
        /// Digest of the declared clamp design.
        design: [u8; 32],
        /// Directions the design leaves unresolved, as `(target, missing clamps)`.
        unresolved: Arc<[(VariableId, Arc<[VariableId]>)]>,
    },
    /// Theorem-scoped identification of an input/output SCM on a cyclic graph.
    CyclicIoScm {
        /// Digest of the graphical source and its premises.
        source: [u8; 32],
    },
    /// The overlap of the evidence a chain combines, from its dependence
    /// contract: which stages share rows, clusters, models, priors,
    /// disturbances or periods. Nothing is identified from observations.
    SharedEvidenceContract {
        /// Digest of the declared chain, which carries the declared factors.
        contract: [u8; 32],
    },
    /// Observational policy adjustment and row-splitting are declared; the
    /// graph-based exchangeability assumption is not verified by this route.
    DeclaredPolicyEvaluation {
        /// Digest of the complete rows, policy rule and evaluation split.
        request: [u8; 32],
    },
    /// Backdoor separation and pre-treatment information were checked on the
    /// caller's declared causal DAG before policy learning or scoring.
    GraphCheckedPolicyEvaluation {
        /// Digest of the rows, graph, information set and split.
        request: [u8; 32],
    },
}

impl NonGraphicalIdentification {
    /// Stable `snake_case` name.
    pub(crate) const fn as_str(&self) -> &'static str {
        match self {
            Self::SpecifiedModelConditional { .. } => "specified_model_conditional",
            Self::ExperimentalRecovery { .. } => "experimental_recovery",
            Self::CyclicIoScm { .. } => "cyclic_ioscm",
            Self::SharedEvidenceContract { .. } => "shared_evidence_contract",
            Self::DeclaredPolicyEvaluation { .. } => "declared_policy_evaluation",
            Self::GraphCheckedPolicyEvaluation { .. } => "graph_checked_policy_evaluation",
        }
    }

    fn write(&self, writer: &mut CanonicalWriter) {
        writer.text(self.as_str());
        match self {
            Self::SpecifiedModelConditional { model } => {
                writer.bytes(model);
            }
            Self::ExperimentalRecovery { design, unresolved } => {
                writer.bytes(design).word(unresolved.len() as u64);
                for (target, missing) in unresolved.iter() {
                    writer.word(u64::from(target.raw())).word(missing.len() as u64);
                    for source in missing.iter() {
                        writer.word(u64::from(source.raw()));
                    }
                }
            }
            Self::CyclicIoScm { source } => {
                writer.bytes(source);
            }
            Self::SharedEvidenceContract { contract } => {
                writer.bytes(contract);
            }
            Self::DeclaredPolicyEvaluation { request }
            | Self::GraphCheckedPolicyEvaluation { request } => {
                writer.bytes(request);
            }
        }
    }
}

/// Identification products compiled with a lowered program.
#[derive(Clone, Debug)]
pub(crate) struct RetainedIdentification {
    /// Checked product bound to the scientific target, when the route builds one.
    pub(crate) product: Option<CompiledIdentificationProduct>,
    /// Products preparation installs, in install order.
    pub(crate) caches: Arc<[IdentificationCache]>,
    /// Digest of the study inputs these products were identified from (query,
    /// structure and the options identification reads). Dispatch installs a retained
    /// product only into a study with the same key; `None` (an input with no
    /// canonical encoding) matches no study.
    pub(crate) key: Option<[u8; 32]>,
    /// Seal of each product in [`Self::caches`], index-aligned, computed when compile
    /// retained it: a digest over the full identification result. A checked operation
    /// verifies the product it holds against this instead of identifying again.
    seals: Arc<[Option<[u8; 32]>]>,
    /// An identification no study slot holds, which the execution reads from the program: a
    /// mediation on a temporal window, or the probe of a temporal cross-world query.
    execution: Option<RetainedExecutionProof>,
}

/// Identification retained with the program for an execution that identifies on a window or
/// probe derived from its query and structure, so that it is identified once.
#[derive(Clone, Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "retained once per program; boxing a variant would add indirection to every proof access"
)]
pub(crate) enum RetainedExecutionProof {
    /// One proof per component (total, direct, indirect) on the unrolled ADMG window;
    /// `None` where a component the query did not request is not identified.
    Admg(Vec<Option<(IdentificationResult, IdentifiedEstimand)>>),
    /// One class certificate per component on the unfolded PAG window.
    Pag {
        /// Certificates in component order; `None` where not fully identified.
        envelopes: Vec<Option<antecedent_identify::TemporalClassEnvelope>>,
    },
    /// The one-step pulse probe of a temporal cross-world query on a temporal DAG.
    CrossWorld {
        /// The probe's identification.
        identification: IdentificationResult,
        /// The lag indexer of its unfolding.
        indexer: antecedent_core::TemporalIndexer,
    },
    /// The class certificate of the cross-world probe on a temporal CPDAG or PAG.
    CrossWorldClass {
        /// Completions of the class and their identification.
        envelope: Arc<antecedent_identify::TemporalClassEnvelope>,
    },
}

impl RetainedIdentification {
    /// Retain `caches`, sealing each product a checked operation proves from.
    ///
    /// # Errors
    ///
    /// A product cannot be encoded for its seal.
    pub(crate) fn new(
        product: Option<CompiledIdentificationProduct>,
        caches: Vec<IdentificationCache>,
        key: Option<[u8; 32]>,
    ) -> Result<Self, crate::error::CausalError> {
        let seals = caches
            .iter()
            .map(crate::analysis::identification_seal::seal_cache)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            product,
            caches: Arc::from(caches),
            key,
            seals: Arc::from(seals),
            execution: None,
        })
    }

    /// The same retained products with an execution proof.
    pub(crate) fn with_execution_proof(mut self, proof: RetainedExecutionProof) -> Self {
        self.execution = Some(proof);
        self
    }

    /// The execution proof, when the program retained one.
    pub(crate) const fn execution_proof(&self) -> Option<&RetainedExecutionProof> {
        self.execution.as_ref()
    }

    /// Products preparation installs.
    pub(crate) fn caches(&self) -> &[IdentificationCache] {
        &self.caches
    }

    /// The compile-time seal of the static identification, when one was retained.
    pub(crate) fn static_seal(&self) -> Option<[u8; 32]> {
        self.sealed_where(|cache| matches!(cache, IdentificationCache::Static(_)))
    }

    /// The compile-time seal of the temporal identification, when one was retained.
    pub(crate) fn temporal_seal(&self) -> Option<[u8; 32]> {
        self.sealed_where(|cache| matches!(cache, IdentificationCache::Temporal(_)))
    }

    fn sealed_where(&self, pick: impl Fn(&IdentificationCache) -> bool) -> Option<[u8; 32]> {
        self.caches
            .iter()
            .zip(self.seals.iter())
            .find(|(cache, _)| pick(cache))
            .and_then(|(_, seal)| *seal)
    }
}

impl IdentificationLayer {
    fn write(&self, writer: &mut CanonicalWriter) {
        encode_identification(writer, self);
    }
}

/// Where a physical design width came from.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum WidthSource {
    /// Encoded from the selected roles and their contrast codings.
    Quoted,
    /// The route fits no single quoted adjustment design; the reason says what it
    /// fits instead and when that is sized.
    NotDesignBased(&'static str),
}

impl WidthSource {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Quoted => "quoted",
            Self::NotDesignBased(_) => "not_design_based",
        }
    }
}

/// The design a program fits: the rows and encoded columns of a quoted design, or
/// the reason the route fits no single design. A route that is not design based
/// carries no rows or columns at all: the planner's sizing of the physical record
/// stays on that record and is not restated here as a design.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct DesignShape(DesignExtent);

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
enum DesignExtent {
    Quoted { rows: u64, columns: u64, direct: bool },
    NotDesignBased(&'static str),
}

impl DesignShape {
    /// A quoted design of `rows` by `columns` encoded columns, including the intercept.
    pub(crate) const fn quoted(rows: u64, columns: u64, direct: bool) -> Self {
        Self(DesignExtent::Quoted { rows, columns, direct })
    }

    /// A route that fits no single quoted design; `reason` says what it fits instead.
    pub(crate) const fn not_design_based(reason: &'static str) -> Self {
        Self(DesignExtent::NotDesignBased(reason))
    }

    /// The same design gathered through a materialized contrast expansion.
    pub(crate) const fn materialized(self) -> Self {
        match self.0 {
            DesignExtent::Quoted { rows, columns, .. } => Self::quoted(rows, columns, false),
            DesignExtent::NotDesignBased(_) => self,
        }
    }

    /// Rows a quoted design was sized for. `None` when the route is not design based.
    #[must_use]
    pub const fn rows(&self) -> Option<u64> {
        match self.0 {
            DesignExtent::Quoted { rows, .. } => Some(rows),
            DesignExtent::NotDesignBased(_) => None,
        }
    }

    /// Encoded columns of a quoted design, including the intercept. `None` when the
    /// route is not design based.
    #[must_use]
    pub const fn columns(&self) -> Option<u64> {
        match self.0 {
            DesignExtent::Quoted { columns, .. } => Some(columns),
            DesignExtent::NotDesignBased(_) => None,
        }
    }

    /// Where the column count came from.
    #[must_use]
    pub const fn source(&self) -> WidthSource {
        match self.0 {
            DesignExtent::Quoted { .. } => WidthSource::Quoted,
            DesignExtent::NotDesignBased(reason) => WidthSource::NotDesignBased(reason),
        }
    }

    /// Whether every design column is numeric, so the design is gathered directly
    /// from borrowed source columns instead of a materialized contrast expansion.
    /// A route that is not design based gathers no design.
    #[must_use]
    pub const fn direct(&self) -> bool {
        match self.0 {
            DesignExtent::Quoted { direct, .. } => direct,
            DesignExtent::NotDesignBased(_) => false,
        }
    }
}

/// Layer five: the physical operators and design shape the plan record was sized from.
#[derive(Clone, Debug)]
pub struct PhysicalLayer {
    pub(crate) operators: Arc<[PhysicalOperator]>,
    pub(crate) design: DesignShape,
}

impl PhysicalLayer {
    /// Physical operator contracts.
    #[must_use]
    pub fn operators(&self) -> &[PhysicalOperator] {
        &self.operators
    }

    /// Design shape.
    #[must_use]
    pub const fn design(&self) -> DesignShape {
        self.design
    }
}

/// How the published uncertainty must be read.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum UncertaintyReading {
    /// Sampling law of a frequentist estimate.
    Sampling,
    /// Posterior law under a declared likelihood and prior.
    Posterior,
    /// Predictive law of a future outcome under a declared model.
    Predictive,
    /// Monte Carlo variation conditional on a known, declared model law.
    MonteCarlo,
    /// Draw-indexed bounds under an interval-valued assumption, without coverage.
    AssumptionEnvelope,
    /// Identified set or envelope.
    Envelope,
    /// A paired empirical law of observed outcomes.
    Empirical,
    /// Point claim with no uncertainty.
    None,
}

impl UncertaintyReading {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sampling => "sampling",
            Self::Posterior => "posterior",
            Self::Predictive => "predictive",
            Self::MonteCarlo => "monte_carlo",
            Self::AssumptionEnvelope => "assumption_envelope",
            Self::Empirical => "empirical",
            Self::Envelope => "envelope",
            Self::None => "none",
        }
    }
}

/// Layer six: the claim an execution must publish. The measured receipt stays on the result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ClaimDemand {
    pub(crate) uncertainty: UncertaintyReading,
    pub(crate) kind: Option<ClaimKind>,
}

impl ClaimDemand {
    /// How the published uncertainty must be read.
    #[must_use]
    pub const fn uncertainty(&self) -> UncertaintyReading {
        self.uncertainty
    }

    /// Claim kind the route publishes, when its lowering states one.
    #[must_use]
    pub const fn kind(&self) -> Option<ClaimKind> {
        self.kind
    }
}

/// Cell prefix the sixteen finishes write ahead of the shared layer tail.
///
/// A new prefix does not compile until [`encode_invariant`] has an arm. Program-family
/// cells share one arm: finishes pass the stable name, so a new [`ProgramCell`] family
/// does not need an arm of its own. Route, cyclic, planning and chain prefixes are the
/// other layouts those finishes write.
#[derive(Clone, Copy)]
enum EncodedCell {
    /// Route-cell name, the depth name, and the deferred operations when the depth defers them.
    Route { cell: RouteCell, depth: LoweringDepth },
    /// `CyclicFamily`, the family name, then a complete depth.
    CyclicFamily(&'static str),
    /// `ExperimentPlanning`, the design name, then a complete depth.
    Planning(&'static str),
    /// `PropagationChain`, the reading, then a complete depth.
    PropagationChain(&'static str),
    /// A program-family cell's stable name, then a complete depth. No payload.
    ///
    /// The name is [`ProgramCell::as_str`], which drops a route, family, design or reading
    /// payload. The finishes that carry a payload use the variants above.
    ProgramFamily(&'static str),
}

/// How a finish writes the scientific problem into the fingerprint.
#[derive(Clone, Copy)]
enum ScientificEncoding<'a> {
    /// The problem as the finish stored it.
    Stored(&'a ScientificProblem),
    /// The same problem with `supported` cleared, so promoting the capability annotates
    /// the same program.
    Unsupported(&'a ScientificProblem),
}

/// Fingerprint of one lowered program under [`LOWERED_PROGRAM_TAG`].
///
/// [`CanonicalWriter`] is the byte sink. It frames every field with the production framing
/// kernels and hashes that stream. This function is the only place in this crate that opens
/// the tag `antecedent.lowered_program` with no further suffix.
///
/// The stream is the cell prefix, the scientific problem, the identification layer, the
/// statistical layer's lowered digest (`lowered_layer_digest`, not the v3 program identity),
/// the evidence layer's identity, and the claim's uncertainty reading. The decision is inside
/// the evidence identity. Layer five, live callbacks, arena handles, execution budgets and
/// the claim kind are not written.
#[must_use]
fn encode_invariant(
    cell: EncodedCell,
    scientific: ScientificEncoding<'_>,
    identification: &IdentificationLayer,
    statistical: &StatisticalProgram,
    evidence: &EvidenceDecisionProgram,
    uncertainty: UncertaintyReading,
) -> SemanticDigest {
    let mut writer = CanonicalWriter::new(LOWERED_PROGRAM_TAG);
    match cell {
        EncodedCell::Route { cell, depth } => {
            writer.text(cell.as_str());
            match depth {
                LoweringDepth::Complete => {
                    writer.text(LoweringDepth::Complete.as_str());
                }
                LoweringDepth::AtomOperationsDeferred { operations } => {
                    writer.text(LoweringDepth::AtomOperationsDeferred { operations }.as_str());
                    writer.text(operations);
                }
            }
        }
        EncodedCell::CyclicFamily(family) => {
            writer
                .text(ProgramCell::CyclicFamily(family).as_str())
                .text(family)
                .text(LoweringDepth::Complete.as_str());
        }
        EncodedCell::Planning(design) => {
            writer
                .text(ProgramCell::Planning(design).as_str())
                .text(design)
                .text(LoweringDepth::Complete.as_str());
        }
        EncodedCell::PropagationChain(reading) => {
            writer
                .text(ProgramCell::PropagationChain(reading).as_str())
                .text(reading)
                .text(LoweringDepth::Complete.as_str());
        }
        EncodedCell::ProgramFamily(name) => {
            writer.text(name).text(LoweringDepth::Complete.as_str());
        }
    }
    match scientific {
        ScientificEncoding::Stored(problem) => problem.write(&mut writer),
        ScientificEncoding::Unsupported(problem) => {
            ScientificProblem { supported: false, ..problem.clone() }.write(&mut writer);
        }
    }
    encode_identification(&mut writer, identification);
    writer.bytes(statistical.lowered_layer_digest().as_bytes());
    writer.bytes(evidence.identity().as_bytes());
    writer.text(uncertainty.as_str());
    SemanticDigest::from_bytes(writer.finish())
}

/// Identification bytes of [`encode_invariant`]. A new [`IdentificationLayer`] variant does
/// not compile until it has an arm here. A deferred failure, a retained key, its seals and
/// its execution proof are not part of the fingerprint.
fn encode_identification(writer: &mut CanonicalWriter, identification: &IdentificationLayer) {
    match identification {
        IdentificationLayer::Deferred { reason, failure: _ } => {
            writer.text("deferred").text(reason);
        }
        IdentificationLayer::Retained(retained) => {
            let RetainedIdentification { product, caches, key: _, seals: _, execution: _ } =
                retained.as_ref();
            writer.text("retained");
            match product {
                Some(product) => writer.word(1).bytes(product.identity().as_bytes()),
                None => writer.word(0),
            };
            writer.word(caches.len() as u64);
            for cache in caches.iter() {
                writer.text(cache.kind());
            }
        }
        IdentificationLayer::PerExecution { reason } => {
            writer.text("per_execution").text(reason);
        }
        IdentificationLayer::NonGraphical(non_graphical) => {
            writer.text("non_graphical");
            // `NonGraphicalIdentification::write` matches every variant.
            non_graphical.write(writer);
        }
        IdentificationLayer::NotClaimed { refusal } => {
            writer.text("not_claimed").opt_text(refusal.as_deref());
        }
    }
}

/// The layers a route lowering assembles. [`Self::finish`] computes the identity.
pub(crate) struct LoweredParts {
    pub(crate) cell: RouteCell,
    pub(crate) depth: LoweringDepth,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl LoweredParts {
    /// Seal the parts into a lowered program.
    pub(crate) fn finish(self) -> LoweredProgram {
        let identity = encode_invariant(
            EncodedCell::Route { cell: self.cell, depth: self.depth },
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell: ProgramCell::Route(self.cell),
            depth: self.depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The parts a cyclic family lowering assembles. The program is always
/// [`LoweringDepth::Complete`]; [`Self::finish`] computes the identity.
pub(crate) struct CyclicLoweredParts {
    /// Stable family name the program was lowered for.
    pub(crate) family: &'static str,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl CyclicLoweredParts {
    /// Seal the parts into a lowered program for the cyclic family.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::CyclicFamily(self.family);
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::CyclicFamily(self.family),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The parts a standalone planning lowering assembles: a future trial of a
/// declared design, with no data bound. [`Self::finish`] computes the identity.
pub(crate) struct PlanningLoweredParts {
    /// Stable name of the planned design.
    pub(crate) design: &'static str,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl PlanningLoweredParts {
    /// Seal the parts into a lowered program for the planned design.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::Planning(self.design);
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::Planning(self.design),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The parts a propagation-chain lowering assembles: a chain of transformations
/// over declared sources, with no study bound. [`Self::finish`] computes the
/// identity.
pub(crate) struct ChainLoweredParts {
    /// Stable name of the reading the chain answers (`spread`, `enclosure`, ...).
    pub(crate) reading: &'static str,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl ChainLoweredParts {
    /// Seal the parts into a lowered program for the chain.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::PropagationChain(self.reading);
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::PropagationChain(self.reading),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// Six-layer compilation of a standalone typed composition route. The cell
/// selects the scientific family; each route supplies its own complete layers.
pub(crate) struct StandaloneCompositionLoweredParts {
    pub(crate) cell: ProgramCell,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl StandaloneCompositionLoweredParts {
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = self.cell;
        let depth = LoweringDepth::Complete;
        // Retain the v1 identity for already serialized plans. The route above
        // still determines the newly separated scientific admission and publication.
        let identity_family = match cell {
            ProgramCell::StratifiedClusterSamplingAssumptionUnion => {
                ProgramCell::ClusterSamplingAssumptionUnion
            }
            ProgramCell::StratifiedMovingBlockSamplingAssumptionUnion
            | ProgramCell::PanelBlockSamplingAssumptionUnion => {
                ProgramCell::MovingBlockSamplingAssumptionUnion
            }
            ProgramCell::SampledTemporalPathTransport | ProgramCell::ContinuousChainTransport => {
                ProgramCell::TemporalPathTransport
            }
            ProgramCell::AssessedBridgeRobustDecision
            | ProgramCell::AssessedBridgePosteriorDecision => {
                ProgramCell::AssessedBridgeTransportDecision
            }
            _ => cell,
        };
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(identity_family.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a bounded graph-selection imputation operation.
pub(crate) struct GraphImputationLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl GraphImputationLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::GraphImputation;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a bounded categorical posterior candidate.
pub(crate) struct CategoricalPosteriorLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl CategoricalPosteriorLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::CategoricalPosteriorCandidate;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a graph falsification of a study's declared DAG.
pub(crate) struct GraphFalsificationLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl GraphFalsificationLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::GraphFalsification;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a transported static path-specific counterfactual.
pub(crate) struct TransportedPathSpecificLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl TransportedPathSpecificLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::TransportedPathSpecific;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a fitted-model operation of a prepared study: the attribution family for
/// edge strengths and the do-contrast, the simulation family otherwise.
pub(crate) struct ModelOperationLoweredParts {
    pub(crate) attribution: bool,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl ModelOperationLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = if self.attribution {
            ProgramCell::FittedModelAttribution
        } else {
            ProgramCell::FittedModelSimulation
        };
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a process-local feedback system of declared callback mechanisms.
pub(crate) struct LocalCyclicCallbackLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl LocalCyclicCallbackLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::LocalCyclicCallback;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a bounded fixed-shift MNAR candidate.
pub(crate) struct MnarFixedShiftLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl MnarFixedShiftLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::MnarFixedShift;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a validation check of a compiled temporal structure search.
pub(crate) struct DiscoveryValidationLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl DiscoveryValidationLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::DiscoveryValidation;
        let depth = LoweringDepth::Complete;
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Stored(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The six layers of a bounded latent soft-intervention program.
pub(crate) struct LatentSoftInterventionLoweredParts {
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl LatentSoftInterventionLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = ProgramCell::LatentSoftIntervention;
        let depth = LoweringDepth::Complete;
        // Promotion of this capability annotates the same scientific program.
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Unsupported(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The compiled route of an event-process program. Every event-process family lowers through
/// [`EventProcessLoweredParts`], which names the program cell by this route.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum EventProcessRoute {
    /// Forecasts, likelihoods, worlds, assessments, updates and future studies of a catalog
    /// Hawkes process.
    Forecast,
    /// Likelihood, fit and conditional draws of a finite-rank marked Hawkes kernel.
    Marked,
    /// Offspring functionals, immigrant-trend challenges and release-time comparisons of a
    /// Hawkes excitation kernel.
    Excitation,
    /// An agreed direct mass carried by the parameter-intervention bridge, and the intervened
    /// continuations, shock handoff and release study composed on it.
    ParameterBridge,
}

impl EventProcessRoute {
    /// The program cell a program of this route is lowered for.
    pub(crate) const fn cell(self) -> ProgramCell {
        match self {
            Self::Forecast => ProgramCell::EventProcess,
            Self::Marked => ProgramCell::MarkedEventProcess,
            Self::Excitation => ProgramCell::HawkesExcitation,
            Self::ParameterBridge => ProgramCell::HawkesParameterBridge,
        }
    }
}

/// The six layers of a compiled event-process program, for the route it was lowered for.
pub(crate) struct EventProcessLoweredParts {
    /// The event-process route the program is lowered for; it names the program cell.
    pub(crate) route: EventProcessRoute,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl EventProcessLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = self.route.cell();
        let depth = LoweringDepth::Complete;
        // Promotion of this capability annotates the same scientific program.
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Unsupported(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

/// The compiled route of a joint-panel program. Every joint-panel family lowers through
/// [`JointPanelLoweredParts`], which names the program cell by this route.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) enum JointPanelRoute {
    /// A fitted joint multi-channel panel response over its declared program worlds.
    Response,
    /// A fitted joint panel response under a piecewise or smooth time-varying mechanism.
    TimeVarying,
    /// A joint panel response pooled over multiply imputed completed panels.
    Imputation,
    /// A search for the best program over a fitted joint panel response.
    ProgramSearch,
    /// Held-out selection of a program from randomized or instrumented candidates.
    ProgramSelection,
    /// An independent experiment conditioning a joint panel or design law, and the decision
    /// and next-study value read from the conditioned law.
    Experiment,
    /// A design-native joint functional with its retained design proof.
    Design,
}

impl JointPanelRoute {
    /// Every joint-panel route, in declaration order.
    #[cfg(test)]
    pub(crate) const ALL: [Self; 7] = [
        Self::Response,
        Self::TimeVarying,
        Self::Imputation,
        Self::ProgramSearch,
        Self::ProgramSelection,
        Self::Experiment,
        Self::Design,
    ];

    /// The program cell a program of this route is lowered for.
    pub(crate) const fn cell(self) -> ProgramCell {
        match self {
            Self::Response => ProgramCell::JointPanelResponse,
            Self::TimeVarying => ProgramCell::JointPanelTimeVarying,
            Self::Imputation => ProgramCell::JointPanelImputation,
            Self::ProgramSearch => ProgramCell::JointPanelProgramSearch,
            Self::ProgramSelection => ProgramCell::JointPanelProgramSelection,
            Self::Experiment => ProgramCell::JointPanelExperiment,
            Self::Design => ProgramCell::JointDesign,
        }
    }
}

/// The six layers of a compiled joint-panel program, for the route it was lowered for.
pub(crate) struct JointPanelLoweredParts {
    /// The joint-panel route the program is lowered for; it names the program cell.
    pub(crate) route: JointPanelRoute,
    pub(crate) scientific: ScientificProblem,
    pub(crate) identification: IdentificationLayer,
    pub(crate) statistical: StatisticalProgram,
    pub(crate) evidence: EvidenceDecisionProgram,
    pub(crate) physical: PhysicalLayer,
    pub(crate) claim: ClaimDemand,
}

impl JointPanelLoweredParts {
    /// Bind all semantic layers; physical quotes do not alter scientific identity.
    pub(crate) fn finish(self) -> LoweredProgram {
        let cell = self.route.cell();
        let depth = LoweringDepth::Complete;
        // Promotion of this capability annotates the same scientific program.
        let identity = encode_invariant(
            EncodedCell::ProgramFamily(cell.as_str()),
            ScientificEncoding::Unsupported(&self.scientific),
            &self.identification,
            &self.statistical,
            &self.evidence,
            self.claim.uncertainty,
        );
        LoweredProgram {
            cell,
            depth,
            scientific: self.scientific,
            identification: self.identification,
            statistical: Arc::new(self.statistical),
            evidence: self.evidence,
            physical: self.physical,
            claim: self.claim,
            identity,
            binding: None,
            publication_capabilities: Vec::new(),
            graphless_routes: Arc::from([]),
        }
    }
}

macro_rules! program_cells {
    ([] $($(#[$doc:meta])* $program:ident => $kind:ident;)+) => {
        /// The compiled cell a lowered program was lowered for: a route cell of
        /// `Study::compile`, a cyclic family that prepares through its own entry, a
        /// standalone experiment plan, a propagation chain, or a program family of the
        /// `program_families` table.
        #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
        pub(crate) enum ProgramCell {
            /// A registered route cell.
            Route(RouteCell),
            /// A cyclic family, by its stable family name.
            CyclicFamily(&'static str),
            /// A standalone experiment plan, by its design name.
            Planning(&'static str),
            /// A chain of transformations, by the reading it answers.
            PropagationChain(&'static str),
            $(
                $(#[$doc])*
                $program,
            )+
        }

        impl ProgramCell {
            /// Every program family with its support unit key, empty until the family
            /// is keyed to a unit, in table order.
            #[cfg_attr(
                not(test),
                allow(dead_code, reason = "the unit column is read by the conformance tests")
            )]
            #[allow(clippy::large_stack_arrays, reason = "The table is a promoted constant slice and uses no runtime stack storage.")]
            pub(crate) const FAMILIES: &'static [(Self, &'static str)] =
                &[$((
                    Self::$program,
                    crate::analysis::lowering::canonical_unit!(
                        crate::planner::plan_view::RouteFamily::$kind,
                        stringify!($program)
                    ),
                ),)+];

            /// Stable name, written to the supported-route record.
            pub(crate) const fn as_str(self) -> &'static str {
                match self {
                    Self::Route(cell) => cell.as_str(),
                    Self::CyclicFamily(_) => "CyclicFamily",
                    Self::Planning(_) => "ExperimentPlanning",
                    Self::PropagationChain(_) => "PropagationChain",
                    $(Self::$program => stringify!($program),)+
                }
            }

            /// The route a plan view names this cell by.
            pub(crate) const fn plan_route(self) -> PlanRoute {
                match self {
                    Self::Route(cell) => cell.plan_route(),
                    Self::CyclicFamily(family) => PlanRoute::CyclicFamily(family),
                    Self::Planning(design) => PlanRoute::Planning(design),
                    Self::PropagationChain(reading) => PlanRoute::PropagationChain(reading),
                    $(Self::$program => PlanRoute::$program,)+
                }
            }

            /// Stable family name when this is a cyclic family.
            pub(crate) const fn cyclic_family(self) -> Option<&'static str> {
                match self {
                    Self::CyclicFamily(family) => Some(family),
                    Self::Route(_) | Self::Planning(_) | Self::PropagationChain(_)
                    $(| Self::$program)+ => None,
                }
            }

            /// Stable design name when this is a standalone experiment plan.
            pub(crate) const fn planned_design(self) -> Option<&'static str> {
                match self {
                    Self::Planning(design) => Some(design),
                    Self::Route(_) | Self::CyclicFamily(_) | Self::PropagationChain(_)
                    $(| Self::$program)+ => None,
                }
            }

            /// The reading a propagation chain answers when this is one.
            pub(crate) const fn chain_reading(self) -> Option<&'static str> {
                match self {
                    Self::PropagationChain(reading) => Some(reading),
                    Self::Route(_) | Self::CyclicFamily(_) | Self::Planning(_)
                    $(| Self::$program)+ => None,
                }
            }
        }
    };
}

program_families! { program_cells }

impl PartialEq<ProgramCell> for RouteCell {
    fn eq(&self, other: &ProgramCell) -> bool {
        matches!(other, ProgramCell::Route(cell) if cell == self)
    }
}

impl PartialEq<RouteCell> for ProgramCell {
    fn eq(&self, other: &RouteCell) -> bool {
        matches!(self, ProgramCell::Route(cell) if cell == other)
    }
}

/// The program one route lowers to. Every plan `Study::compile` returns carries one.
#[derive(Clone, Debug)]
pub struct LoweredProgram {
    cell: ProgramCell,
    depth: LoweringDepth,
    scientific: ScientificProblem,
    identification: IdentificationLayer,
    statistical: Arc<StatisticalProgram>,
    evidence: EvidenceDecisionProgram,
    physical: PhysicalLayer,
    claim: ClaimDemand,
    identity: SemanticDigest,
    /// Key of the study inputs identification reads, recorded when compile attached the
    /// program; `None` when the program was not attached to a study or an input has no
    /// canonical encoding. Not part of the identity.
    binding: Option<[u8; 32]>,
    /// Capabilities selected by the checked declarations of the attached study.
    publication_capabilities: Vec<(crate::support::unit::UnitId, &'static str)>,
    /// The graphless routes the selector of a design-based or associational cell picked for
    /// the study: the routes its published outputs run under, each with its run-time
    /// thresholds. Empty for every other program. A function of the query and declarations
    /// the identity already binds, so not part of the identity.
    graphless_routes: Arc<[crate::analysis::lowering::GraphlessRoute]>,
}

const _: () = {
    const fn shared_across_workers<T: Send + Sync>() {}
    shared_across_workers::<LoweredProgram>();
};

impl LoweredProgram {
    fn linear_inference_matches(&self) -> bool {
        use crate::planner::statistical::Realization;
        use antecedent_core::InferenceSelection;

        let ProblemTarget::Target(target) = self.scientific.target() else {
            return false;
        };
        matches!(
            (target.inference(), self.statistical.realization()),
            (InferenceSelection::Frequentist, Realization::Frequentist(_))
                | (InferenceSelection::Bayesian, Realization::Bayesian(_))
        )
    }

    /// Method records for the methods resolved at lowering, without running the program.
    #[deprecated(since = "3.1.0", note = "use citations()")]
    #[must_use]
    pub fn method_provenance(&self) -> antecedent_io::method_provenance::MethodProvenanceWire {
        self.method_records()
    }

    /// The sources to cite for the methods resolved at lowering, de-duplicated, each with the
    /// caveats of the records citing it, without running the program.
    #[must_use = "the citations are computed on each call"]
    pub fn citations(&self) -> Vec<antecedent_io::method_provenance::CitationWire> {
        self.method_records().citations()
    }

    /// The method records resolved at lowering: the data behind [`Self::citations`].
    pub(crate) fn method_records(&self) -> antecedent_io::method_provenance::MethodProvenanceWire {
        self.resolve_method_provenance(
            self.statistical.identifier().as_ref().map(crate::IdentifierId::as_str),
            self.statistical.estimator().as_ref().map(crate::EstimatorId::as_str),
        )
    }

    pub(crate) fn resolve_method_provenance(
        &self,
        identifier: Option<&str>,
        estimator: Option<&str>,
    ) -> antecedent_io::method_provenance::MethodProvenanceWire {
        use antecedent_io::method_provenance::{ProvenanceRole, route_provenance};

        let unit = crate::support::units_generated::unit_of(self.route());
        let components = [
            (ProvenanceRole::Identifier, identifier),
            (ProvenanceRole::Estimator, estimator),
            (ProvenanceRole::Capability, unit.map(crate::support::unit::UnitId::as_str)),
        ];
        let resolved: Vec<_> =
            components.into_iter().filter_map(|(role, key)| key.map(|key| (role, key))).collect();
        route_provenance(&resolved)
    }

    /// Name of the compiled route cell this program was lowered for.
    #[must_use]
    pub const fn route(&self) -> &'static str {
        self.cell.as_str()
    }

    /// Stable family name when this program was lowered for a cyclic family.
    #[must_use]
    pub const fn cyclic_family(&self) -> Option<&'static str> {
        self.cell.cyclic_family()
    }

    /// Stable design name when this program was lowered for a standalone experiment plan.
    #[must_use]
    pub const fn planned_design(&self) -> Option<&'static str> {
        self.cell.planned_design()
    }

    /// The reading a propagation chain answers when this program was lowered for one.
    #[must_use]
    pub const fn chain_reading(&self) -> Option<&'static str> {
        self.cell.chain_reading()
    }

    /// The propagation chain this program was lowered from, when it was lowered
    /// for one.
    #[must_use]
    pub fn propagation_chain(&self) -> Option<&ChainProgram> {
        self.evidence.chain()
    }

    /// How far this route's lowering has been carried.
    #[must_use]
    pub const fn depth(&self) -> LoweringDepth {
        self.depth
    }

    /// Layer one.
    #[must_use]
    pub const fn scientific(&self) -> &ScientificProblem {
        &self.scientific
    }

    /// Whether layer two retains an identification product compiled with the program.
    #[must_use]
    pub const fn identification_retained(&self) -> bool {
        matches!(self.identification, IdentificationLayer::Retained(_))
    }

    /// Identification retained at compile, for preparation to install.
    pub(crate) fn retained_identification(&self) -> Option<&RetainedIdentification> {
        match &self.identification {
            IdentificationLayer::Retained(retained) => Some(retained),
            IdentificationLayer::Deferred { .. }
            | IdentificationLayer::PerExecution { .. }
            | IdentificationLayer::NotClaimed { .. }
            | IdentificationLayer::NonGraphical(_) => None,
        }
    }

    /// The not-identified product a deferred layer two retained, when the refusal came from
    /// a route that reads one.
    pub(crate) fn refused_identification(&self) -> Option<&IdentificationResult> {
        match &self.identification {
            IdentificationLayer::Deferred { failure, .. } => failure.as_deref(),
            IdentificationLayer::Retained(_)
            | IdentificationLayer::PerExecution { .. }
            | IdentificationLayer::NotClaimed { .. }
            | IdentificationLayer::NonGraphical(_) => None,
        }
    }

    /// Layer two as compile lowered it.
    pub(crate) const fn identification_layer(&self) -> &IdentificationLayer {
        &self.identification
    }

    /// Validate a target-bound product before installing the program for execution.
    pub(crate) fn validate_identification_target(&self) -> Result<(), crate::error::CausalError> {
        let Some(product) = self
            .retained_identification()
            .and_then(|retained| retained.product.as_ref())
            .filter(|product| product.target_identity().is_some())
        else {
            return Ok(());
        };
        let ProblemTarget::Target(target) = self.scientific.target() else {
            return Err(crate::compile_reason!(
                "quantity_semantics_mismatch",
                "a target-bound identification product requires a single scientific target"
            ));
        };
        match product.target_structure(target) {
            TargetStructure::Ready => Ok(()),
            _ => {
                let Err(error) = product.validate_target(target) else {
                    unreachable!("target_structure agrees with validate_target");
                };
                Err(crate::compile_reason!("quantity_semantics_mismatch", "{error}"))
            }
        }
    }

    /// Compare the sealed product to the identifier and checked estimator independently.
    /// Two identical copies of an incomplete product cannot authorize execution.
    pub(crate) fn require_linear_admission(
        &self,
        plan: &crate::planner::PhysicalExecutionPlan,
        consumed: &CompiledIdentificationProduct,
    ) -> Result<(), crate::error::CausalError> {
        self.decide_consumption(consumed, Some(plan))?;
        if plan.linear.is_none() {
            return Err(crate::compile_reason!(
                "quantity_semantics_mismatch",
                "missing checked linear operation"
            ));
        }
        Ok(())
    }

    /// Validate the complete product a sealed consumer was built from.
    pub(crate) fn require_consumed_identification(
        &self,
        consumed: &CompiledIdentificationProduct,
    ) -> Result<(), crate::error::CausalError> {
        self.decide_consumption(consumed, None)
    }

    fn decide_consumption(
        &self,
        consumed: &CompiledIdentificationProduct,
        plan: Option<&crate::planner::PhysicalExecutionPlan>,
    ) -> Result<(), crate::error::CausalError> {
        match consumption_decision(self.consumption_facts(consumed, plan)) {
            Consumption::Accepted => Ok(()),
            verdict => Err(consumption_error(verdict)),
        }
    }

    fn consumption_facts(
        &self,
        consumed: &CompiledIdentificationProduct,
        plan: Option<&crate::planner::PhysicalExecutionPlan>,
    ) -> ConsumptionFacts {
        let bound = consumed.target_identity().is_some();
        let structure = match (bound, self.scientific.target()) {
            (true, ProblemTarget::Target(target)) => consumed.target_structure(target),
            (true, _) => TargetStructure::Target,
            (false, _) => TargetStructure::Unbound,
        };
        let (target, form_supported, worlds, assembled) = match structure {
            TargetStructure::Ready => (true, true, true, true),
            TargetStructure::Unbound | TargetStructure::Target => (false, true, false, false),
            TargetStructure::World => (true, true, false, true),
            TargetStructure::Assembled => (true, true, true, false),
            TargetStructure::Unsupported => (true, false, true, true),
        };
        let assembled_obligation = consumed.assembled_obligation();
        let licensed = plan.and_then(|plan| {
            plan.linear.as_deref().map(|linear| Self::licensed_facts(self, plan, linear, consumed))
        });
        let (
            premises,
            factors,
            functional,
            licensed_nonparametric,
            estimator_matches,
            estimator_eligible,
        ) = licensed.unwrap_or((true, true, true, true, true, true));
        ConsumptionFacts {
            bound,
            target,
            form_supported,
            worlds,
            assembled,
            handoff: self.retained_identification().and_then(|retained| retained.product.as_ref())
                == Some(consumed),
            outcome: consumed.outcome(),
            class: consumed.claim_class(),
            assembled_outcome: assembled_obligation.map_or(
                antecedent_identify::IdentificationOutcome::Unsupported,
                antecedent_identify::IdentificationObligation::outcome,
            ),
            assembled_class: assembled_obligation.map_or(
                antecedent_identify::IdentificationClaimClass::UnsupportedExtrapolation,
                antecedent_identify::IdentificationObligation::claim_class,
            ),
            assembled_present: assembled_obligation.is_some(),
            bounded_search: !consumed.bounded_search_diagnostics().is_empty(),
            licensed_nonparametric,
            premises,
            factors,
            functional,
            estimator_matches,
            estimator_eligible,
        }
    }

    fn licensed_facts(
        program: &Self,
        plan: &crate::planner::PhysicalExecutionPlan,
        linear: &crate::analysis::compiled_linear::CompiledLinearExecution,
        consumed: &CompiledIdentificationProduct,
    ) -> (bool, bool, bool, bool, bool, bool) {
        let original = &linear.identification.identification;
        let checked = &linear.preparation;
        let factors = checked.factor_requirements();
        let method = &plan.logical.record;
        let premises = consumed.assumptions() == &original.required_assumptions
            && consumed.assumptions() == checked.required_assumptions();
        let factors_match = consumed.required_factors().len() == factors.len()
            && consumed.required_factors().iter().zip(factors).enumerate().all(
                |(index, (actual, expected))| {
                    actual.name() == format!("factor.{index}")
                        && actual.variables() == expected.variables.as_ref()
                },
            );
        let functional = consumed.arena() == &original.arena
            && consumed.derivation() == &original.derivation
            && consumed.identified().iter().any(|estimand| {
                estimand.method == checked.target().method
                    && estimand.adjustment_set == checked.target().adjustment_set
                    && estimand.functional == checked.target().functional
            });
        let estimator_matches =
            program.statistical.identifier().as_ref().map(crate::IdentifierId::as_str)
                == method.identifier.as_deref()
                && program.statistical.estimator().as_ref().map(crate::EstimatorId::as_str)
                    == method.estimator.as_deref()
                && program.linear_inference_matches();
        let estimator_eligible =
            program.statistical.estimator() == Some(crate::EstimatorId::LinearAdjustmentAte);
        (
            premises,
            factors_match,
            functional,
            original.status == antecedent_core::IdentificationStatus::NonparametricallyIdentified,
            estimator_matches,
            estimator_eligible,
        )
    }

    /// Identification of a feedback program, when layer two carries one.
    pub(crate) fn non_graphical_identification(&self) -> Option<&NonGraphicalIdentification> {
        match &self.identification {
            IdentificationLayer::NonGraphical(identification) => Some(identification),
            IdentificationLayer::Deferred { .. }
            | IdentificationLayer::PerExecution { .. }
            | IdentificationLayer::NotClaimed { .. }
            | IdentificationLayer::Retained(_) => None,
        }
    }

    /// Layer three.
    #[must_use]
    pub fn statistical(&self) -> &StatisticalProgram {
        &self.statistical
    }

    /// Layer four.
    #[must_use]
    pub const fn evidence(&self) -> &EvidenceDecisionProgram {
        &self.evidence
    }

    /// Layer five.
    #[must_use]
    pub const fn physical(&self) -> &PhysicalLayer {
        &self.physical
    }

    /// The program with `operators` appended to its physical layer. The physical layer
    /// stays out of the identity, so the program's identity does not move.
    pub(crate) fn with_physical_operators(self, operators: Vec<PhysicalOperator>) -> Self {
        let mut all = self.physical.operators.to_vec();
        all.extend(operators);
        self.with_physical_schedule(all)
    }

    /// Set the physical schedule without changing the program's semantic identity.
    pub(crate) fn with_physical_schedule(mut self, operators: Vec<PhysicalOperator>) -> Self {
        self.physical.operators = Arc::from(operators);
        self
    }

    /// The program with the key of the study it was compiled for.
    pub(crate) fn with_binding(
        mut self,
        binding: Option<[u8; 32]>,
        publication_capabilities: Vec<(crate::support::unit::UnitId, &'static str)>,
    ) -> Self {
        self.binding = binding;
        self.publication_capabilities = publication_capabilities;
        self
    }

    pub(crate) fn publication_capabilities(
        &self,
    ) -> &[(crate::support::unit::UnitId, &'static str)] {
        &self.publication_capabilities
    }

    /// The program with the graphless routes its cell's selector picked.
    pub(crate) fn with_graphless_routes(
        mut self,
        routes: Vec<crate::analysis::lowering::GraphlessRoute>,
    ) -> Self {
        self.graphless_routes = Arc::from(routes);
        self
    }

    /// The one graphless route the study runs under whose key `output` accepts: the route of
    /// one published output (a pointwise interval, a band, a posterior).
    pub(crate) fn graphless_route(
        &self,
        output: impl Fn(antecedent_io::graphless_support::GraphlessSupportKey<'static>) -> bool,
    ) -> Option<crate::analysis::lowering::GraphlessRoute> {
        self.graphless_routes.iter().copied().find(|route| output(route.key()))
    }

    /// The program with `decision` attached to layer four after lowering, for a compiled
    /// program whose own lowering carries no decision (a compiled joint design). Every other
    /// layer is kept. The identity binds this program's identity and the new layer four, so
    /// it differs from this program's exactly by the decision and this program's identity is
    /// unchanged. `None` when layer four already carries a decision.
    pub(crate) fn with_decision(&self, decision: DecisionProgram) -> Option<Self> {
        if self.evidence.decision.is_some() {
            return None;
        }
        let mut evidence = self.evidence.clone();
        evidence.decision = Some(decision);
        let mut writer = CanonicalWriter::new(ATTACHED_DECISION_TAG);
        writer.bytes(self.identity.as_bytes()).bytes(evidence.identity().as_bytes());
        let identity = SemanticDigest::from_bytes(writer.finish());
        Some(Self { evidence, identity, ..self.clone() })
    }

    /// Whether this program is `estimate` with a decision added to layer four: this program
    /// carries a decision, `estimate` carries none, and every other part they are identified
    /// by (route cell, depth, scientific problem, identification, statistical program, the
    /// rest of layer four and the claim) is the same.
    pub(crate) fn decides_over(&self, estimate: &Self) -> bool {
        self.evidence.decision.is_some()
            && estimate.evidence.decision.is_none()
            && self.claim == estimate.claim
            && self.identity_without_decision() == estimate.identity_without_decision()
    }

    /// Digest of every part the identity binds, with layer four's decision left out.
    fn identity_without_decision(&self) -> SemanticDigest {
        let mut evidence = self.evidence.clone();
        evidence.decision = None;
        let mut writer = CanonicalWriter::new(DECISION_FREE_TAG);
        writer.text(self.cell.as_str());
        // A named cell's name leaves out the family, design or reading it was lowered for,
        // which its own identity writes; each is written here with a presence word, so two
        // programs of one kind of named cell never compare as one program.
        for named in
            [self.cell.cyclic_family(), self.cell.planned_design(), self.cell.chain_reading()]
        {
            match named {
                Some(name) => {
                    writer.word(1).text(name);
                }
                None => {
                    writer.word(0);
                }
            }
        }
        writer.text(self.depth.as_str());
        if let Some(operations) = self.depth.deferred_operations() {
            writer.text(operations);
        }
        self.scientific.write(&mut writer);
        self.identification.write(&mut writer);
        // The full layer-three identity (operator content included): this digest is never
        // stored, so it binds more than the released lowered identity does.
        writer.bytes(self.statistical.identity().as_bytes());
        writer.bytes(evidence.identity().as_bytes());
        writer.text(self.claim.uncertainty.as_str());
        SemanticDigest::from_bytes(writer.finish())
    }

    /// Key of the study this program was compiled for, when it recorded one.
    pub(crate) const fn binding(&self) -> Option<[u8; 32]> {
        self.binding
    }

    /// Layer six.
    #[must_use]
    pub const fn claim(&self) -> &ClaimDemand {
        &self.claim
    }

    /// Fingerprint over layers one to four and six. For a runtime callback this
    /// identifies only the declaration, not the callback binding, state or behavior.
    #[must_use]
    pub const fn identity_scope(&self) -> ProgramIdentityScope {
        self.scientific.identity_scope
    }

    /// Whether this plan belongs to the query's live callback bindings.
    pub(crate) fn accepts_live_query(&self, query: &antecedent_core::CausalQuery) -> bool {
        match &self.scientific.runtime_query {
            Some(original) => original == query,
            None => !crate::analysis::lowering::has_runtime_callback(query),
        }
    }

    /// Authoritative semantic identity, absent for runtime callback declarations.
    #[must_use]
    pub const fn semantic_identity(&self) -> Option<SemanticDigest> {
        match self.identity_scope() {
            ProgramIdentityScope::Semantic => Some(self.identity),
            ProgramIdentityScope::RuntimeCallbackDeclarationOnly => None,
        }
    }

    /// Fingerprint over layers one to four and six; see [`Self::identity_scope`].
    #[must_use]
    pub const fn identity(&self) -> SemanticDigest {
        self.identity
    }

    /// Program cell, for dispatch verification. A cyclic family's program never
    /// equals a route cell, so route dispatch refuses it.
    pub(crate) const fn cell(&self) -> ProgramCell {
        self.cell
    }

    /// Replace the retained product. The layer must already be retained.
    #[cfg(test)]
    pub(crate) fn with_retained_product(
        mut self,
        product: Option<CompiledIdentificationProduct>,
    ) -> Self {
        let IdentificationLayer::Retained(retained) = &mut self.identification else {
            panic!("the linear route retains its identification");
        };
        Arc::make_mut(retained).product = product;
        self
    }

    /// Replace the single scientific target.
    #[cfg(test)]
    pub(crate) fn with_target(mut self, target: ScientificTarget) -> Self {
        self.scientific.target = ProblemTarget::Target(target);
        self
    }

    /// Replace the resolved estimator.
    #[cfg(test)]
    pub(crate) fn with_estimator(mut self, estimator: Option<crate::EstimatorId>) -> Self {
        Arc::make_mut(&mut self.statistical).estimator = estimator;
        self
    }
}

fn consumption_error(verdict: Consumption) -> crate::error::CausalError {
    let detail = match verdict {
        Consumption::Handoff => {
            "the retained identification differs from the estimator's checked functional, factors or premises"
        }
        Consumption::Accepted => "accepted identification consumption",
        other => {
            return crate::compile_reason!(
                "quantity_semantics_mismatch",
                "linear admission mismatch: {}",
                other.label()
            );
        }
    };
    crate::compile_reason!("quantity_semantics_mismatch", "{detail}")
}

/// Stable `snake_case` name of a data classification.
pub(crate) const fn data_classification_name(data: DataClassification) -> &'static str {
    match data {
        DataClassification::Tabular => "tabular",
        DataClassification::Temporal => "temporal",
        DataClassification::Panel => "panel",
        DataClassification::MultiEnvironment => "multi_environment",
        DataClassification::Event => "event",
    }
}

fn hex(digest: &[u8; 32]) -> String {
    SemanticDigest::from_bytes(*digest).to_hex()
}

#[cfg(test)]
mod identification_identity_tests {
    use super::*;
    #[test]
    fn fa7_retained_identification_counts_cache_slots() {
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        let (study, _) = crate::planner::statistical::identity_study_fixture();
        let prepared = study.prepare(&ctx).unwrap();
        let layer = prepared.plan().lowered().unwrap().retained_identification().unwrap();
        let cache = layer.caches()[0].clone();
        let digest = |value| {
            let mut writer = CanonicalWriter::new("test");
            encode_identification(&mut writer, &value);
            writer.finish()
        };
        let mut cases = vec![
            digest(IdentificationLayer::PerExecution { reason: "same" }),
            digest(IdentificationLayer::NotClaimed { refusal: Some("same".into()) }),
        ];
        for count in 0..=3 {
            let retained =
                RetainedIdentification::new(None, vec![cache.clone(); count], None).unwrap();
            cases.push(digest(IdentificationLayer::Retained(Arc::new(retained))));
        }
        crate::identity_laws::all_distinct(&cases);
    }
}
