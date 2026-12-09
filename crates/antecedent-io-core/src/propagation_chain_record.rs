//! The retained propagation record of a chain of transformations, and the
//! independent consumer that re-derives it.
//!
//! Format version 1, feature `propagation_chain_v1`; law-bearing version 2,
//! feature `propagation_chain_law_v2`; or draw-indexed assumption version 3,
//! feature `propagation_chain_assumption_v3`; or joint-output version 4,
//! feature `propagation_chain_joint_law_v4`, carried as the optional
//! `analysis_result.propagation` section of a composite artifact or as a
//! standalone CBOR payload. The record binds, in one sealed identity:
//!
//! * the **sources**: how each carries its uncertainty (a point, an interval,
//!   or one column of an aligned draw table), what its draws are a law of, the
//!   alignment identity of the table, and the rows, clusters, models, priors,
//!   disturbances and periods it uses (the dependence contract);
//! * the **stages**: for each, what it does, the operator and its parameters
//!   as IEEE bit patterns, the nodes it reads, and the factors it brings itself;
//! * the future-study draws of any preposterior update;
//! * the **changes**, appended in order: a source withdrawn, or the rows of a
//!   source re-weighted because an assumption about it changed;
//! * the stored **results** of every stage and the label of the answer;
//! * in version 2, the output column and its row weights, replayed bit for bit;
//! * in version 3, draw-indexed lower and upper assumption bounds, replayed
//!   bit for bit without a coverage claim.
//! * in version 4, several aligned law output columns and one common row-weight
//!   vector, replayed bit for bit.
//!
//! The identity covers everything except the results, through a
//! [`antecedent_core::CanonicalWriter`] stream under a versioned tag. Numeric tags of the kinds,
//! classes, representations and operators live next to their enums in
//! exhaustive matches and are append-only.
//!
//! # What a consumer does
//!
//! A consumer trusts none of it. It recomputes the identity, runs the chain
//! rule on the stored declaration (`check_propagation_chain`) and requires the
//! stored label to be the one the rule yields, replays every stage with the
//! chain arithmetic of `antecedent-stats` and accepts only results that equal
//! the stored bits. A stage that depends on a withdrawn source is stored as
//! invalidated, with the withdrawn sources named, and carries no number. A
//! stage that depends on a re-weighted source is summarized under the
//! row weights its sources' changes imply, and every other stage is summarized
//! exactly as it was before the change.
//!
//! What this protects against: corruption, edits that are not resealed, and
//! resealed edits that change an operator, a parameter, a declared factor, a
//! draw or the label. It does not protect against a producer that seals wrong
//! but coherent draws, or a bug shared by producer and consumer; the oracles
//! are in the test suites.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod bounds;
mod identity;
mod wire;

use bounds::check_bounds;
pub use identity::{propagation_chain_draft_identity, propagation_chain_identity};
pub use wire::{
    ChainChangeWire, ChainCoefficientWire, ChainDeclaredBlockWire, ChainDeferredTableWire,
    ChainExprTermWire, ChainFactorWire, ChainJointOutputWire, ChainOpWire, ChainSourceWire,
    ChainStageResultWire, ChainStageWire, ChainUnaryWire, ConsumedPropagationChain,
    PropagationChainDraftWire, PropagationChainRecordWire,
};

use std::collections::{BTreeMap, BTreeSet};

use antecedent_contract::dependence::SharedFactorKind;
use antecedent_contract::propagation_chain::{
    ChainDecl, ChainPlan, ChainReading, ChainRefusal, ChainSourceDecl, ChainStageDecl,
    DROP_DUPLICATED_SOURCE, FIX_CHAIN_DECLARATION, FactorDecl, LawMeaning, NodeRepresentation,
    OperatorClass, RAISE_BUDGET_OR_THIN_DRAWS, RAISE_DRAWS_OR_WIDEN_STUDY, Representation,
    SUPPLY_DRAWS_FOR_INTERVAL, StageKind, TableConstruction, check_propagation_chain,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
#[cfg(test)]
use antecedent_core::CanonicalWriter;
use antecedent_core::ExecutionContext;
use antecedent_stats::propagation_chain::{
    ChainError, Coefficient, Combine, Enclosure, Evaluated, ExprTerm, MixedSource, Preposterior,
    StageOp, StageSpec, UnaryFn, decide, evaluate_columns_in, evaluate_enclosures,
    evaluate_mixed_enclosures, preposterior_in, summarize, weights_from_log,
};

use crate::IoError;
use crate::container::{CompressPolicy, EncodedArtifact, pack_section_shared};
use crate::joint_law_propagation_artifact::verdict_code;
use crate::quantity_wire::ScientificQuantityWire;

/// The section id of the retained record on a composite artifact.
pub const PROPAGATION_CHAIN_SECTION: &str = "analysis_result.propagation";
/// The record format this reader writes and accepts.
pub const PROPAGATION_CHAIN_VERSION: u32 = 1;
/// Version that retains and independently replays an output law.
pub const PROPAGATION_CHAIN_LAW_VERSION: u32 = 2;
/// Version that keeps draw and interval-assumption axes distinct.
pub const PROPAGATION_CHAIN_ASSUMPTION_VERSION: u32 = 3;
/// Version that retains several aligned law coordinates under one row axis.
pub const PROPAGATION_CHAIN_JOINT_LAW_VERSION: u32 = 4;
/// The feature marker of the accepted format.
pub const PROPAGATION_CHAIN_FEATURE: &str = "propagation_chain_v1";
/// Required feature marker of a law-bearing record.
pub const PROPAGATION_CHAIN_LAW_FEATURE: &str = "propagation_chain_law_v2";
/// Required feature marker of a draw-indexed assumption envelope.
pub const PROPAGATION_CHAIN_ASSUMPTION_FEATURE: &str = "propagation_chain_assumption_v3";
/// Required feature marker of a joint output law.
pub const PROPAGATION_CHAIN_JOINT_LAW_FEATURE: &str = "propagation_chain_joint_law_v4";
/// Domain tag of the record identity.
pub const PROPAGATION_CHAIN_TAG: &str = "antecedent.propagation_chain.v1";
/// Domain tag of a law-bearing record identity.
pub const PROPAGATION_CHAIN_LAW_TAG: &str = "antecedent.propagation_chain_law.v2";
/// Domain tag of a draw-indexed assumption envelope.
pub const PROPAGATION_CHAIN_ASSUMPTION_TAG: &str = "antecedent.propagation_chain_assumption.v3";
/// Domain tag of a joint output law.
pub const PROPAGATION_CHAIN_JOINT_LAW_TAG: &str = "antecedent.propagation_chain_joint_law.v4";
/// Required feature marker a compiled draft carries beside its format's marker while its
/// family table is deferred: a reader that does not bind deferred tables refuses it.
pub const PROPAGATION_CHAIN_DEFERRED_FEATURE: &str = "propagation_chain_deferred_sources_v1";
/// Domain tag of the identity of a draft whose family table is deferred.
pub const PROPAGATION_CHAIN_DEFERRED_TAG: &str = "antecedent.propagation_chain.deferred_sources.v1";
/// The construction of a deferred family table: normal columns matched exactly to the bound
/// means and the assembled covariance.
pub const DEFERRED_MOMENT_MATCHED_NORMAL: &str = "moment_matched_normal";
/// Reason detail of a deferred draft asked to seal, export or be consumed before its table is
/// bound.
pub const DEFERRED_SOURCE_UNBOUND: &str =
    antecedent_core::reason_details::propagation_chain::DEFERRED_SOURCE_UNBOUND;
/// The default most bytes an encoded record may occupy when it is decoded without an execution
/// context; larger input is refused before any CBOR is parsed. A caller with a context decodes
/// through [`PropagationChainRecordWire::decode_in`], which takes the ceiling from the
/// context's memory limit.
#[deprecated(
    since = "3.1.0",
    note = "the default readers are bounded by the ambient memory limit; removed in 4.0"
)]
pub const MAX_PROPAGATION_CHAIN_BYTES: usize = 64 * 1024 * 1024;
/// Most changes one record may append.
pub const MAX_PROPAGATION_CHAIN_CHANGES: usize = 256;
/// Longest identity or name in the record, in bytes.
pub const MAX_PROPAGATION_CHAIN_TEXT_BYTES: usize = 4096;
/// Most named values one stage result may hold.
pub const MAX_STAGE_VALUES: usize = 64;
/// Most cells (`rows × (sources + stages)`) a record may evaluate. Point sources are
/// replicated down every row of the table, so the cells, not the wire bytes, set the memory
/// an execution needs; the check runs before any column is built.
/// Historical cell count of a retained chain record. Not enforced: evaluation quotes the
/// cells against the execution.
pub const MAX_PROPAGATION_CHAIN_CELLS: usize = 1 << 26;

/// Intake bounds for a propagation chain record. The defaults are
/// the ambient memory limit, [`MAX_PROPAGATION_CHAIN_CHANGES`],
/// [`MAX_PROPAGATION_CHAIN_TEXT_BYTES`] and [`MAX_STAGE_VALUES`]; a consumer with a larger
/// budget passes its own to [`PropagationChainRecordWire::decode_within`] and
/// [`PropagationChainRecordWire::consume_within`]. The chain rule's node, row and term bounds
/// belong to the rule itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PropagationChainLimits {
    /// Most encoded bytes.
    pub max_bytes: usize,
    /// Most changes one record may append.
    pub max_changes: usize,
    /// Longest identity or name, in bytes.
    pub max_text_bytes: usize,
    /// Most named values one stage result may hold.
    pub max_stage_values: usize,
}

impl Default for PropagationChainLimits {
    fn default() -> Self {
        Self {
            max_bytes: crate::artifact_admission::artifact_byte_ceiling_ambient(),
            max_changes: MAX_PROPAGATION_CHAIN_CHANGES,
            max_text_bytes: MAX_PROPAGATION_CHAIN_TEXT_BYTES,
            max_stage_values: MAX_STAGE_VALUES,
        }
    }
}

/// A stage that depends on no changed source keeps its stored numbers.
pub const STATUS_CURRENT: &str = "current";
/// A stage summarized under the row weights its sources' changes imply.
pub const STATUS_REWEIGHTED: &str = "reweighted";
/// A stage that depends on a withdrawn source and carries no number.
pub const STATUS_INVALIDATED: &str = "invalidated";

/// Why a propagation record was refused.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum PropagationChainError {
    /// The bytes do not decode as this format.
    #[error("propagation record does not decode: {0}")]
    Decode(String),
    /// The feature marker is not this format's.
    #[error("unsupported semantics: {0}")]
    UnsupportedSemantics(&'static str),
    /// Another format version, refused before the payload is interpreted.
    #[error("unsupported record version {version}")]
    UnsupportedVersion {
        /// The stored version.
        version: u32,
    },
    /// A stored collection exceeds the consumer's bound.
    #[error("consumer limit exceeded: {0}")]
    LimitsExceeded(&'static str),
    /// The identity does not match the stored content, or the caller's
    /// expected identity.
    #[error("identity mismatch")]
    IdentityMismatch,
    /// The record could not be encoded.
    #[error("propagation record does not encode: {0}")]
    Encode(String),
    /// A stored field is not a well formed declaration.
    #[error("malformed declaration: {0}")]
    Malformed(String),
    /// The chain is refused: the refusal carries a registered code, a
    /// namespaced detail and the next attempt.
    #[error("propagation chain refused: {0}")]
    Refused(ChainRefusal),
    /// The replayed results differ from the stored ones.
    #[error("results do not replay")]
    ResultMismatch,
    /// Cancellation was observed at a work boundary.
    #[error("propagation chain cancelled")]
    Cancelled,
}

type Error = PropagationChainError;

impl From<IoError> for PropagationChainError {
    fn from(error: IoError) -> Self {
        Self::Decode(error.to_string())
    }
}

impl From<ChainRefusal> for PropagationChainError {
    fn from(refusal: ChainRefusal) -> Self {
        Self::Refused(refusal)
    }
}

impl PropagationChainError {
    /// The error as a typed refusal. A refused chain keeps its own refusal; a
    /// malformed or edited record is `invalid_argument` with the attempt to
    /// supply an intact record.
    #[must_use]
    pub fn to_refusal(&self) -> ChainRefusal {
        let invalid = antecedent_core::reason_code!("invalid_argument");
        match self {
            Self::Refused(refusal) => refusal.clone(),
            Self::Cancelled => ChainRefusal::new(
                antecedent_core::reason_code!("cancelled_no_claim"),
                antecedent_core::reason_details::propagation_chain::CANCELLED,
                "cancellation is not a verdict on the chain",
                None,
                FIX_CHAIN_DECLARATION,
            ),
            Self::IdentityMismatch | Self::ResultMismatch => ChainRefusal::new(
                invalid,
                antecedent_core::reason_details::propagation_chain::RECORD_REFUSED,
                self.to_string(),
                None,
                FIX_CHAIN_DECLARATION,
            ),
            other => ChainRefusal::new(
                invalid,
                antecedent_core::reason_details::propagation_chain::RECORD_INVALID,
                other.to_string(),
                None,
                FIX_CHAIN_DECLARATION,
            ),
        }
    }
}

fn refused(
    code: &'static str,
    detail: &'static str,
    message: impl Into<String>,
    stage: Option<&str>,
    next: antecedent_core::NextAttempt,
) -> Error {
    Error::Refused(ChainRefusal::new(code, detail, message, stage, next))
}

fn malformed(message: impl Into<String>) -> Error {
    Error::Malformed(message.into())
}

fn map_chain_error(error: ChainError) -> Error {
    let invalid = antecedent_core::reason_code!("invalid_argument");
    match error {
        ChainError::Cancelled => Error::Cancelled,
        ChainError::SingularPool => refused(
            antecedent_core::reason_code!("evidence_double_counted"),
            antecedent_core::reason_details::propagation_chain::POOL_INPUTS_DUPLICATED,
            "the pooled inputs are perfectly correlated, so they carry the same evidence and no weights exist",
            None,
            DROP_DUPLICATED_SOURCE,
        ),
        ChainError::LowEffectiveSize { effective, minimum } => refused(
            antecedent_core::reason_code!("posterior_draws_below_supported"),
            antecedent_core::reason_details::propagation_chain::UPDATE_EFFECTIVE_SIZE,
            format!(
                "the updated draws have effective size {effective:.3}, below the minimum {minimum}"
            ),
            None,
            RAISE_DRAWS_OR_WIDEN_STUDY,
        ),
        ChainError::Budget(what) => refused(
            invalid,
            antecedent_core::reason_details::propagation_chain::BUDGET_EXCEEDED,
            format!("the chain exceeds the declared budget of {what}"),
            None,
            RAISE_BUDGET_OR_THIN_DRAWS,
        ),
        ChainError::Search { stop, summary, .. } => refused(
            if stop == antecedent_core::SearchStop::Cancelled.code() {
                antecedent_core::reason_code!("cancelled_no_claim")
            } else {
                antecedent_core::reason_code!("execution_resource_limit")
            },
            stop,
            summary,
            None,
            RAISE_BUDGET_OR_THIN_DRAWS,
        ),
        ChainError::Denominator(what) => refused(
            invalid,
            antecedent_core::reason_details::propagation_chain::DENOMINATOR_NOT_BOUNDED,
            what,
            None,
            FIX_CHAIN_DECLARATION,
        ),
        ChainError::EnclosureUnbounded(what) => refused(
            antecedent_core::reason_code!("route_not_supported"),
            antecedent_core::reason_details::propagation_chain::ENCLOSURE_UNBOUNDED,
            format!("the enclosure is unbounded: {what}"),
            None,
            FIX_CHAIN_DECLARATION,
        ),
        ChainError::Domain(what) => refused(
            invalid,
            antecedent_core::reason_details::propagation_chain::STAGE_LEFT_DOMAIN,
            what,
            None,
            FIX_CHAIN_DECLARATION,
        ),
        ChainError::PoolCovariance(inner) => refused(
            invalid,
            antecedent_core::reason_details::propagation_chain::POOL_REFUSED,
            inner.to_string(),
            None,
            FIX_CHAIN_DECLARATION,
        ),
        other => Error::Malformed(other.to_string()),
    }
}

fn parse<T>(found: Option<T>, what: &str, name: &str) -> Result<T, Error> {
    found.ok_or_else(|| malformed(format!("unknown {what} `{name}`")))
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn floats(values: &[u64]) -> Vec<f64> {
    values.iter().map(|b| f64::from_bits(*b)).collect()
}

/// Bit patterns of a float slice, for building record wires.
#[must_use]
pub fn chain_float_bits(values: &[f64]) -> Vec<u64> {
    bits(values)
}

fn factor_decl(factor: &ChainFactorWire) -> Result<FactorDecl, Error> {
    Ok(FactorDecl {
        kind: parse(SharedFactorKind::from_name(&factor.kind), "factor kind", &factor.kind)?,
        id: factor.id.clone(),
    })
}

fn factor_decls(factors: &[ChainFactorWire]) -> Result<Vec<FactorDecl>, Error> {
    factors.iter().map(factor_decl).collect()
}

fn coefficient(wire: &ChainCoefficientWire) -> Result<Coefficient, Error> {
    Ok(match wire {
        ChainCoefficientWire::Fixed { value } => Coefficient::Fixed(f64::from_bits(*value)),
        ChainCoefficientWire::Input { position } => Coefficient::Input(
            usize::try_from(*position)
                .map_err(|_| malformed("a coefficient position is too large"))?,
        ),
    })
}

fn unary(wire: &ChainUnaryWire) -> UnaryFn {
    let f = f64::from_bits;
    match wire {
        ChainUnaryWire::Exp => UnaryFn::Exp,
        ChainUnaryWire::Log => UnaryFn::Log,
        ChainUnaryWire::Square => UnaryFn::Square,
        ChainUnaryWire::Reciprocal => UnaryFn::Reciprocal,
        ChainUnaryWire::Logistic => UnaryFn::Logistic,
        ChainUnaryWire::ExponentialUtility { risk_aversion } => {
            UnaryFn::ExponentialUtility { risk_aversion: f(*risk_aversion) }
        }
        ChainUnaryWire::PiecewiseLinear { kink, below_slope, above_slope } => {
            UnaryFn::PiecewiseLinear {
                kink: f(*kink),
                below_slope: f(*below_slope),
                above_slope: f(*above_slope),
            }
        }
        ChainUnaryWire::Threshold { cutoff, below, above } => {
            UnaryFn::Threshold { cutoff: f(*cutoff), below: f(*below), above: f(*above) }
        }
    }
}

fn expr_term(wire: &ChainExprTermWire) -> Result<ExprTerm, Error> {
    let f = f64::from_bits;
    Ok(match wire {
        ChainExprTermWire::Input { position } => ExprTerm::Input(
            usize::try_from(*position)
                .map_err(|_| malformed("an expression input position is too large"))?,
        ),
        ChainExprTermWire::Constant { value } => ExprTerm::Constant(f(*value)),
        ChainExprTermWire::Add => ExprTerm::Add,
        ChainExprTermWire::Subtract => ExprTerm::Subtract,
        ChainExprTermWire::Multiply => ExprTerm::Multiply,
        ChainExprTermWire::Divide { min_magnitude } => {
            ExprTerm::Divide { min_magnitude: f(*min_magnitude) }
        }
        ChainExprTermWire::RequireRange { low, high } => {
            ExprTerm::RequireRange { low: f(*low), high: f(*high) }
        }
    })
}

fn stage_op(wire: &ChainOpWire) -> Result<StageOp, Error> {
    Ok(match wire {
        ChainOpWire::Affine { scale, shift } => {
            StageOp::Affine { scale: coefficient(scale)?, shift: coefficient(shift)? }
        }
        ChainOpWire::Reweight { weights } => StageOp::Reweight { weights: floats(weights) },
        ChainOpWire::Pool { dependent } => StageOp::Pool { dependent: *dependent },
        ChainOpWire::Binary { combine } => {
            StageOp::Binary(parse(Combine::from_name(combine), "combination", combine)?)
        }
        ChainOpWire::Unary { function } => StageOp::Unary(unary(function)),
        ChainOpWire::Expression { terms } => {
            StageOp::Expression(terms.iter().map(expr_term).collect::<Result<Vec<_>, _>>()?)
        }
        ChainOpWire::Preposterior { noise_sd, sample_size, reference_utility, noise } => {
            StageOp::Preposterior(Preposterior {
                noise_sd: f64::from_bits(*noise_sd),
                sample_size: f64::from_bits(*sample_size),
                reference_utility: f64::from_bits(*reference_utility),
                noise: floats(noise),
            })
        }
    })
}

fn operator_class(wire: &ChainOpWire) -> OperatorClass {
    match wire {
        ChainOpWire::Affine { .. } => OperatorClass::Affine,
        ChainOpWire::Reweight { .. } => OperatorClass::Reweight,
        ChainOpWire::Pool { dependent: true } => OperatorClass::DependentPool,
        ChainOpWire::Pool { dependent: false } => OperatorClass::IndependentPool,
        ChainOpWire::Binary { .. } | ChainOpWire::Unary { .. } | ChainOpWire::Expression { .. } => {
            OperatorClass::Nonlinear
        }
        ChainOpWire::Preposterior { .. } => OperatorClass::Update,
    }
}

fn word_of(len: usize) -> u64 {
    u64::try_from(len).unwrap_or(u64::MAX)
}

// ------------------------------------------------------------------ identity

// ----------------------------------------------------------------- execution

struct Executed {
    plan: ChainPlan,
    results: Vec<ChainStageResultWire>,
    output_draws: Option<Vec<u64>>,
    output_weights: Option<Vec<u64>>,
    output_lower_bounds: Option<Vec<u64>>,
    output_upper_bounds: Option<Vec<u64>>,
    joint_output_draws: Option<Vec<Vec<u64>>>,
    joint_output_weights: Option<Vec<u64>>,
}

fn law_record(reading: &str) -> bool {
    matches!(reading, "posterior" | "predictive")
}

fn format_for(reading: &str, joint: bool) -> (u32, &'static str) {
    if joint {
        (PROPAGATION_CHAIN_JOINT_LAW_VERSION, PROPAGATION_CHAIN_JOINT_LAW_FEATURE)
    } else if reading == ChainReading::AssumptionEnvelope.as_str() {
        (PROPAGATION_CHAIN_ASSUMPTION_VERSION, PROPAGATION_CHAIN_ASSUMPTION_FEATURE)
    } else if law_record(reading) {
        (PROPAGATION_CHAIN_LAW_VERSION, PROPAGATION_CHAIN_LAW_FEATURE)
    } else {
        (PROPAGATION_CHAIN_VERSION, PROPAGATION_CHAIN_FEATURE)
    }
}

fn expected_feature(version: u32) -> Result<&'static str, Error> {
    match version {
        PROPAGATION_CHAIN_VERSION => Ok(PROPAGATION_CHAIN_FEATURE),
        PROPAGATION_CHAIN_LAW_VERSION => Ok(PROPAGATION_CHAIN_LAW_FEATURE),
        PROPAGATION_CHAIN_ASSUMPTION_VERSION => Ok(PROPAGATION_CHAIN_ASSUMPTION_FEATURE),
        PROPAGATION_CHAIN_JOINT_LAW_VERSION => Ok(PROPAGATION_CHAIN_JOINT_LAW_FEATURE),
        _ => Err(Error::UnsupportedVersion { version }),
    }
}

struct ChangeState {
    withdrawn: BTreeSet<String>,
    log_weights: BTreeMap<String, Vec<f64>>,
}

fn push_float(values: &mut Vec<(String, u64)>, name: &str, value: f64) {
    values.push((name.to_owned(), value.to_bits()));
}

fn push_count(values: &mut Vec<(String, u64)>, name: &str, value: u64) {
    values.push((name.to_owned(), value));
}

impl PropagationChainRecordWire {
    /// A draft record: the declaration with no changes, results or identity.
    /// [`Self::seal`] checks it, computes the results and the identity.
    #[must_use]
    pub fn draft(
        construction: TableConstruction,
        reading: ChainReading,
        output: &str,
        sources: Vec<ChainSourceWire>,
        stages: Vec<ChainStageWire>,
    ) -> Self {
        let (version, feature) = format_for(reading.as_str(), false);
        Self {
            version,
            required_features: vec![feature.to_owned()],
            construction: construction.as_str().to_owned(),
            reading: reading.as_str().to_owned(),
            output: output.to_owned(),
            output_quantity: None,
            joint_outputs: Vec::new(),
            sources,
            stages,
            changes: Vec::new(),
            label: String::new(),
            results: Vec::new(),
            output_draws: None,
            output_weights: None,
            output_lower_bounds: None,
            output_upper_bounds: None,
            joint_output_draws: None,
            joint_output_weights: None,
            identity: String::new(),
        }
    }

    /// Declare the scientific coordinate of the chain's output. Predictive
    /// readings require this before compilation; it does not certify a causal
    /// regime or calibrate the draws.
    #[must_use]
    pub fn with_output_quantity(mut self, quantity: ScientificQuantityWire) -> Self {
        self.output_quantity = Some(quantity);
        self
    }

    /// Publish several aligned stage laws as one joint output carrier. The
    /// primary output stage and its `output_quantity` must be included.
    #[must_use]
    pub fn with_joint_outputs(mut self, outputs: Vec<ChainJointOutputWire>) -> Self {
        self.joint_outputs = outputs;
        self
    }

    /// Refuse the record of a draft whose family table is still deferred (it carries the
    /// deferred feature marker): its slot sources carry no draws, so it has no results to seal,
    /// encode or replay.
    fn refuse_deferred(&self, what: &str) -> Result<(), Error> {
        if self
            .required_features
            .iter()
            .any(|feature| feature == PROPAGATION_CHAIN_DEFERRED_FEATURE)
        {
            return Err(refused(
                antecedent_core::reason_code!("invalid_argument"),
                DEFERRED_SOURCE_UNBOUND,
                format!(
                    "a chain whose family table is deferred cannot be {what}; bind the table's \
                     moments first"
                ),
                None,
                FIX_CHAIN_DECLARATION,
            ));
        }
        Ok(())
    }

    fn check_joint_outputs(&self, plan: &ChainPlan) -> Result<(), Error> {
        if self.joint_outputs.is_empty() {
            return Ok(());
        }
        if self.joint_outputs.len() < 2
            || !matches!(plan.reading, ChainReading::Posterior | ChainReading::Predictive)
        {
            return Err(malformed(
                "a joint output law needs at least two posterior or predictive stage coordinates",
            ));
        }
        let primary = self
            .output_quantity
            .as_ref()
            .ok_or_else(|| malformed("a joint output law declares the primary output quantity"))?;
        let expected = if plan.reading == ChainReading::Predictive {
            LawMeaning::Predictive
        } else {
            LawMeaning::Posterior
        };
        let mut stages = BTreeSet::new();
        let mut coordinates = BTreeSet::new();
        let mut primary_seen = false;
        for output in &self.joint_outputs {
            if !stages.insert(output.stage.as_str()) {
                return Err(malformed("a joint output stage is declared twice"));
            }
            let quantity: ScientificQuantity = output
                .quantity
                .clone()
                .try_into()
                .map_err(|message| malformed(format!("joint output quantity: {message}")))?;
            if plan.reading == ChainReading::Predictive
                && !matches!(quantity.role, QuantityRole::Outcome | QuantityRole::Utility)
            {
                return Err(malformed(
                    "every predictive joint output quantity has the outcome or utility role",
                ));
            }
            if !coordinates.insert(quantity.canonical_identity()) {
                return Err(malformed("joint output quantities must be distinct"));
            }
            let stage = plan.stage(&output.stage).ok_or_else(|| {
                malformed(format!("joint output stage `{}` does not exist", output.stage))
            })?;
            if stage.representation != NodeRepresentation::Draws || stage.meaning != Some(expected)
            {
                return Err(malformed(format!(
                    "joint output stage `{}` does not carry the declared law meaning",
                    output.stage
                )));
            }
            if stage.kind == StageKind::PreposteriorUpdate {
                return Err(malformed(
                    "a preposterior update is a value of information, not a law column",
                ));
            }
            if output.stage == self.output {
                primary_seen = output.quantity == *primary;
            }
        }
        if !primary_seen {
            return Err(malformed(
                "joint outputs must include the primary stage with its output quantity",
            ));
        }
        Ok(())
    }

    fn check_output_quantity(&self) -> Result<(), Error> {
        if !law_record(&self.reading)
            && self.reading != ChainReading::AssumptionEnvelope.as_str()
            && self.output_quantity.is_some()
        {
            return Err(malformed(
                "an output quantity is retained only by a law or assumption-envelope reading",
            ));
        }
        if matches!(self.reading.as_str(), "predictive" | "assumption_envelope")
            && self.output_quantity.is_none()
        {
            return Err(malformed(
                "a predictive law or assumption envelope declares its scientific quantity",
            ));
        }
        if matches!(
            self.version,
            PROPAGATION_CHAIN_LAW_VERSION | PROPAGATION_CHAIN_JOINT_LAW_VERSION
        ) && self
            .stages
            .iter()
            .any(|stage| stage.id == self.output && stage.decision_reference.is_some())
            && self.output_quantity.is_none()
        {
            return Err(malformed("a retained output-law decision declares its utility quantity"));
        }
        if let Some(wire) = &self.output_quantity {
            let quantity: ScientificQuantity = wire
                .clone()
                .try_into()
                .map_err(|message| malformed(format!("output quantity: {message}")))?;
            if self.reading == ChainReading::Predictive.as_str()
                && !matches!(quantity.role, QuantityRole::Outcome | QuantityRole::Utility)
            {
                return Err(malformed(
                    "a predictive output quantity has the outcome or utility role",
                ));
            }
            if self.stages.iter().any(|stage| {
                stage.id == self.output && stage.kind == StageKind::DecisionUtility.as_str()
            }) && quantity.role != QuantityRole::Utility
            {
                return Err(malformed(
                    "an output decision utility stage declares a utility quantity",
                ));
            }
        }
        Ok(())
    }

    fn check_decision_references(&self) -> Result<(), Error> {
        if !matches!(
            self.version,
            PROPAGATION_CHAIN_LAW_VERSION
                | PROPAGATION_CHAIN_ASSUMPTION_VERSION
                | PROPAGATION_CHAIN_JOINT_LAW_VERSION
        ) {
            return Ok(());
        }
        for stage in &self.stages {
            if let Some(bits) = stage.decision_reference {
                if stage.kind != StageKind::DecisionUtility.as_str() {
                    return Err(malformed(format!(
                        "decision reference on `{}` requires a decision utility stage",
                        stage.id
                    )));
                }
                if stage.id != self.output {
                    return Err(malformed(format!(
                        "retained-chain decision reference on `{}` must be the output stage",
                        stage.id
                    )));
                }
                if !f64::from_bits(bits).is_finite() {
                    return Err(malformed(format!(
                        "decision reference on `{}` must be finite",
                        stage.id
                    )));
                }
            }
        }
        Ok(())
    }

    fn declaration(&self) -> Result<ChainDecl, Error> {
        let mut sources = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            sources.push(ChainSourceDecl {
                id: source.id.clone(),
                representation: parse(
                    Representation::from_name(&source.representation),
                    "representation",
                    &source.representation,
                )?,
                meaning: match &source.meaning {
                    Some(name) => Some(parse(LawMeaning::from_name(name), "law meaning", name)?),
                    None => None,
                },
                alignment: source.alignment.clone(),
                complete_disclosure: source.complete_disclosure,
                factors: factor_decls(&source.factors)?,
            });
        }
        let mut stages = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            stages.push(ChainStageDecl {
                id: stage.id.clone(),
                kind: parse(StageKind::from_name(&stage.kind), "stage kind", &stage.kind)?,
                class: operator_class(&stage.op),
                inputs: stage.inputs.clone(),
                own_factors: factor_decls(&stage.own_factors)?,
            });
        }
        Ok(ChainDecl {
            construction: parse(
                TableConstruction::from_name(&self.construction),
                "construction",
                &self.construction,
            )?,
            sources,
            stages,
            output: self.output.clone(),
            reading: parse(ChainReading::from_name(&self.reading), "reading", &self.reading)?,
        })
    }

    /// Run the chain rule on the stored declaration.
    ///
    /// # Errors
    /// A malformed declaration or a refusal of the rule, with its next attempt.
    pub fn plan(&self) -> Result<ChainPlan, Error> {
        self.plan_within(&PropagationChainLimits::default())
    }

    /// [`Self::plan`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::plan`]; a bound of `limits` exceeded is `LimitsExceeded`.
    pub fn plan_within(&self, limits: &PropagationChainLimits) -> Result<ChainPlan, Error> {
        check_bounds(self, limits)?;
        // A decision reference is checked as a finite utility comparison before
        // the record-level rule that an output-law decision declares its quantity.
        self.check_decision_references()?;
        self.check_output_quantity()?;
        let plan = check_propagation_chain(&self.declaration()?)?;
        self.check_joint_outputs(&plan)?;
        Ok(plan)
    }

    fn change_state(&self, rows: Option<usize>) -> Result<ChangeState, Error> {
        let mut state = ChangeState { withdrawn: BTreeSet::new(), log_weights: BTreeMap::new() };
        for change in &self.changes {
            match change {
                ChainChangeWire::Withdraw { source } => {
                    self.known_source(source)?;
                    if !state.withdrawn.insert(source.clone()) {
                        return Err(malformed(format!("source `{source}` is withdrawn twice")));
                    }
                }
                ChainChangeWire::Reweight { source, log_weights } => {
                    let declared = self.known_source(source)?;
                    if declared.representation != Representation::Draws.as_str() {
                        return Err(refused(
                            antecedent_core::reason_code!(
                                "uncertainty_representation_insufficient"
                            ),
                            antecedent_core::reason_details::propagation_chain::REWEIGHT_NEEDS_DRAWS,
                            format!(
                                "source `{source}` is not draws, so its rows cannot be re-weighted"
                            ),
                            Some(source),
                            SUPPLY_DRAWS_FOR_INTERVAL,
                        ));
                    }
                    if state.withdrawn.contains(source) {
                        return Err(malformed(format!("source `{source}` is withdrawn")));
                    }
                    let log = floats(log_weights);
                    if Some(log.len()) != rows || log.iter().any(|v| !v.is_finite()) {
                        return Err(malformed(
                            "a re-weighting has one finite log weight per row of the draw table",
                        ));
                    }
                    let slot = state
                        .log_weights
                        .entry(source.clone())
                        .or_insert_with(|| vec![0.0; log.len()]);
                    for (total, extra) in slot.iter_mut().zip(&log) {
                        *total += extra;
                    }
                }
            }
        }
        Ok(state)
    }

    fn known_source(&self, id: &str) -> Result<&ChainSourceWire, Error> {
        self.sources
            .iter()
            .find(|source| source.id == id)
            .ok_or_else(|| malformed(format!("a change names `{id}`, which is not a source")))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one linear pass: build the table, evaluate, summarize each stage"
    )]
    fn execute(
        &self,
        ctx: &ExecutionContext,
        limits: &PropagationChainLimits,
    ) -> Result<Executed, Error> {
        check_bounds(self, limits)?;
        let plan = self.plan_within(limits)?;
        let positions: BTreeMap<&str, usize> = self
            .sources
            .iter()
            .map(|s| s.id.as_str())
            .chain(self.stages.iter().map(|s| s.id.as_str()))
            .enumerate()
            .map(|(index, id)| (id, index))
            .collect();
        let n_sources = self.sources.len();
        let mut specs = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            let inputs = stage
                .inputs
                .iter()
                .map(|id| {
                    positions.get(id.as_str()).copied().ok_or_else(|| {
                        malformed(format!("stage `{}` reads unknown `{id}`", stage.id))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            specs.push(StageSpec { inputs, op: stage_op(&stage.op)? });
        }
        let enclosure_mode =
            self.sources.iter().any(|s| s.representation == Representation::Interval.as_str());
        let rows = self
            .sources
            .iter()
            .find(|s| s.representation == Representation::Draws.as_str())
            .map(|s| s.values.len());
        for source in &self.sources {
            let expected = match source.representation.as_str() {
                "draws" => rows.unwrap_or(0),
                "point" => 1,
                _ => 2,
            };
            if source.values.len() != expected || expected == 0 {
                return Err(malformed(format!(
                    "source `{}` carries {} values, not the {} its representation needs",
                    source.id,
                    source.values.len(),
                    expected
                )));
            }
        }
        let state = self.change_state(rows)?;
        let stage_status = |stage: &str| -> (&'static str, Vec<String>) {
            let sources = plan.stage(stage).map(|p| p.sources.as_slice()).unwrap_or_default();
            let hit: Vec<String> =
                sources.iter().filter(|s| state.withdrawn.contains(*s)).cloned().collect();
            if !hit.is_empty() {
                return (STATUS_INVALIDATED, hit);
            }
            if sources.iter().any(|s| state.log_weights.contains_key(s)) {
                return (STATUS_REWEIGHTED, Vec::new());
            }
            (STATUS_CURRENT, Vec::new())
        };
        let mut results = Vec::with_capacity(self.stages.len());
        if enclosure_mode && rows.is_some() {
            let draw_columns: Vec<Option<Vec<f64>>> = self
                .sources
                .iter()
                .map(|source| {
                    (source.representation == Representation::Draws.as_str())
                        .then(|| floats(&source.values))
                })
                .collect();
            let mixed = self
                .sources
                .iter()
                .zip(&draw_columns)
                .map(|(source, draws)| {
                    if let Some(draws) = draws {
                        Ok(MixedSource::Draws(draws.as_slice()))
                    } else {
                        let values = floats(&source.values);
                        let upper = *values.last().ok_or_else(|| malformed("empty source"))?;
                        Ok(MixedSource::Fixed(
                            Enclosure::new(values[0], upper).map_err(map_chain_error)?,
                        ))
                    }
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let evaluated = evaluate_mixed_enclosures(&mixed, &specs, &ctx.cancellation)
                .map_err(map_chain_error)?;
            let mut output_lower_bounds = None;
            let mut output_upper_bounds = None;
            let mut output_weights = None;
            for (position, stage) in self.stages.iter().enumerate() {
                let (status, invalidated_by) = stage_status(&stage.id);
                let mut values = Vec::new();
                if status != STATUS_INVALIDATED {
                    let sources =
                        plan.stage(&stage.id).map(|p| p.sources.clone()).unwrap_or_default();
                    let weights = stage_weights(&state, &sources)?;
                    let lower: Vec<f64> = evaluated[position].iter().map(|e| e.lower).collect();
                    let upper: Vec<f64> = evaluated[position].iter().map(|e| e.upper).collect();
                    let lower_summary =
                        summarize(&lower, weights.as_deref()).map_err(map_chain_error)?;
                    let upper_summary =
                        summarize(&upper, weights.as_deref()).map_err(map_chain_error)?;
                    push_float(&mut values, "lower", lower_summary.mean);
                    push_float(&mut values, "upper", upper_summary.mean);
                    push_float(&mut values, "effective_size", lower_summary.effective_size);
                    push_count(
                        &mut values,
                        "n_rows",
                        u64::try_from(lower_summary.n).unwrap_or(u64::MAX),
                    );
                    if let Some(reference_bits) = stage.decision_reference {
                        let reference = f64::from_bits(reference_bits);
                        let lower_gap = lower_summary.mean - reference;
                        let upper_gap = upper_summary.mean - reference;
                        let verdict = if lower_gap > 0.0 {
                            0
                        } else if upper_gap < 0.0 {
                            1
                        } else {
                            2
                        };
                        push_float(&mut values, "reference_utility", reference);
                        push_float(&mut values, "robust_gap_lower", lower_gap);
                        push_float(&mut values, "robust_gap_upper", upper_gap);
                        push_count(&mut values, "robust_verdict_code", verdict);
                    }
                    if stage.id == self.output {
                        output_lower_bounds = Some(lower.into_iter().map(f64::to_bits).collect());
                        output_upper_bounds = Some(upper.into_iter().map(f64::to_bits).collect());
                        output_weights = weights.map(|w| w.into_iter().map(f64::to_bits).collect());
                    }
                }
                results.push(ChainStageResultWire {
                    stage: stage.id.clone(),
                    status: status.to_owned(),
                    invalidated_by,
                    values,
                });
            }
            return Ok(Executed {
                plan,
                results,
                output_draws: None,
                output_weights,
                output_lower_bounds,
                output_upper_bounds,
                joint_output_draws: None,
                joint_output_weights: None,
            });
        }
        if enclosure_mode {
            let boxes = self
                .sources
                .iter()
                .map(|source| {
                    let values = floats(&source.values);
                    if values.len() == 2 {
                        Enclosure::new(values[0], values[1])
                    } else {
                        Enclosure::new(values[0], values[0])
                    }
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(map_chain_error)?;
            let evaluated = evaluate_enclosures(&boxes, &specs).map_err(map_chain_error)?;
            for (stage, enclosure) in self.stages.iter().zip(&evaluated) {
                let (status, invalidated_by) = stage_status(&stage.id);
                let mut values = Vec::new();
                if status != STATUS_INVALIDATED {
                    push_float(&mut values, "lower", enclosure.lower);
                    push_float(&mut values, "upper", enclosure.upper);
                }
                results.push(ChainStageResultWire {
                    stage: stage.id.clone(),
                    status: status.to_owned(),
                    invalidated_by,
                    values,
                });
            }
            return Ok(Executed {
                plan,
                results,
                output_draws: None,
                output_weights: None,
                output_lower_bounds: None,
                output_upper_bounds: None,
                joint_output_draws: None,
                joint_output_weights: None,
            });
        }
        let table_rows = rows.unwrap_or(1);
        if table_rows.checked_mul(n_sources.saturating_add(self.stages.len())).is_none() {
            return Err(map_chain_error(ChainError::Search {
                stop: antecedent_core::SearchStop::Operations.code(),
                summary: "receipt: stop search.operations; operations not entered; depth not entered; memory 0 bytes; explored []; unevaluated [chain table cells]".into(),
                receipt: Box::new(antecedent_core::SearchReceipt {
                    stop: antecedent_core::SearchStop::Operations,
                    operations_limit: 1,
                    depth_limit: 1,
                    memory_limit_bytes: Some(0),
                    operations_consumed: None,
                    depth_reached: None,
                    explored: Vec::new(),
                    unevaluated: vec!["chain table cells".into()],
                }),
            }));
        }
        let columns: Vec<Vec<f64>> = self
            .sources
            .iter()
            .map(|source| {
                if source.representation == Representation::Point.as_str() {
                    vec![f64::from_bits(source.values[0]); table_rows]
                } else {
                    floats(&source.values)
                }
            })
            .collect();
        let evaluated = evaluate_columns_in(&columns, &specs, &ctx.cancellation, ctx)
            .map_err(map_chain_error)?;
        for (position, stage) in self.stages.iter().enumerate() {
            let (status, invalidated_by) = stage_status(&stage.id);
            let mut values = Vec::new();
            if status != STATUS_INVALIDATED {
                let sources = plan.stage(&stage.id).map(|p| p.sources.clone()).unwrap_or_default();
                let weights = stage_weights(&state, &sources)?;
                Self::summarize_stage(
                    position,
                    stage,
                    &specs[position],
                    (&columns, &evaluated, n_sources),
                    weights.as_deref(),
                    ctx,
                    &mut values,
                )?;
            }
            results.push(ChainStageResultWire {
                stage: stage.id.clone(),
                status: status.to_owned(),
                invalidated_by,
                values,
            });
        }
        let (output_draws, output_weights) = if matches!(
            self.version,
            PROPAGATION_CHAIN_LAW_VERSION | PROPAGATION_CHAIN_JOINT_LAW_VERSION
        ) && law_record(&self.reading)
            && stage_status(&self.output).0 != STATUS_INVALIDATED
        {
            let position = self
                .stages
                .iter()
                .position(|stage| stage.id == self.output)
                .ok_or_else(|| malformed("the output stage does not exist"))?;
            let draws = evaluated.columns[position]
                .as_ref()
                .ok_or_else(|| malformed("the output stage has no draw column"))?
                .iter()
                .map(|value| value.to_bits())
                .collect();
            let sources = plan.stage(&self.output).map(|p| p.sources.clone()).unwrap_or_default();
            let weights = stage_weights(&state, &sources)?
                .map(|values| values.into_iter().map(f64::to_bits).collect());
            (Some(draws), weights)
        } else {
            (None, None)
        };
        let (joint_output_draws, joint_output_weights) = if self.version
            == PROPAGATION_CHAIN_JOINT_LAW_VERSION
            && self
                .joint_outputs
                .iter()
                .all(|output| stage_status(&output.stage).0 != STATUS_INVALIDATED)
        {
            let mut shared_sources = BTreeSet::new();
            let mut columns = Vec::with_capacity(self.joint_outputs.len());
            for output in &self.joint_outputs {
                let position = self
                    .stages
                    .iter()
                    .position(|stage| stage.id == output.stage)
                    .ok_or_else(|| malformed("a joint output stage does not exist"))?;
                let column = evaluated.columns[position]
                    .as_ref()
                    .ok_or_else(|| malformed("a joint output stage has no draw column"))?;
                columns.push(column.iter().map(|value| value.to_bits()).collect());
                for source in &plan
                    .stage(&output.stage)
                    .ok_or_else(|| malformed("a joint output stage has no plan"))?
                    .sources
                {
                    shared_sources.insert(source.clone());
                }
            }
            let sources: Vec<String> = shared_sources.into_iter().collect();
            let weights = stage_weights(&state, &sources)?
                .map(|values| values.into_iter().map(f64::to_bits).collect());
            (Some(columns), weights)
        } else {
            (None, None)
        };
        Ok(Executed {
            plan,
            results,
            output_draws,
            output_weights,
            output_lower_bounds: None,
            output_upper_bounds: None,
            joint_output_draws,
            joint_output_weights,
        })
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "the stage, its spec, the evaluated table, its weights and the output slot are separate facts"
    )]
    fn summarize_stage(
        position: usize,
        stage: &ChainStageWire,
        spec: &StageSpec,
        table: (&[Vec<f64>], &Evaluated, usize),
        weights: Option<&[f64]>,
        ctx: &ExecutionContext,
        values: &mut Vec<(String, u64)>,
    ) -> Result<(), Error> {
        let (sources, evaluated, n_sources) = table;
        if let StageOp::Preposterior(study) = &spec.op {
            let (Some(parameter), Some(utility)) = (
                node_column(sources, evaluated, n_sources, spec.inputs[0]),
                node_column(sources, evaluated, n_sources, spec.inputs[1]),
            ) else {
                return Err(malformed("an update reads two columns"));
            };
            let outcome =
                preposterior_in(parameter, utility, weights, study, &ctx.cancellation, ctx)
                    .map_err(map_chain_error)?;
            push_float(values, "current_expected_utility", outcome.current_expected_utility);
            push_float(values, "expected_value_with_study", outcome.expected_value_with_study);
            push_float(values, "value_of_information", outcome.value_of_information);
            push_float(
                values,
                "mean_updated_expected_utility",
                outcome.mean_updated_expected_utility,
            );
            push_float(
                values,
                "probability_decision_changes",
                outcome.probability_decision_changes,
            );
            push_float(values, "mean_effective_size", outcome.mean_effective_size);
            push_float(values, "min_effective_size", outcome.min_effective_size);
            push_float(values, "reference_utility", study.reference_utility);
            return Ok(());
        }
        let Some(column) = evaluated.columns[position].as_deref() else {
            return Err(malformed("a stage has no column"));
        };
        let summary = summarize(column, weights).map_err(map_chain_error)?;
        push_float(values, "mean", summary.mean);
        push_float(values, "variance", summary.variance);
        push_float(values, "effective_size", summary.effective_size);
        push_float(values, "mean_standard_error", summary.mean_standard_error);
        push_count(values, "n_rows", u64::try_from(summary.n).unwrap_or(u64::MAX));
        if let Some(pool) = evaluated.pools[position].as_ref() {
            for (index, weight) in pool.weights.iter().enumerate() {
                push_float(values, &format!("weight_{index}"), *weight);
            }
            push_float(values, "independent_variance", pool.independent_variance);
            push_float(values, "joint_variance", pool.joint_variance);
        }
        if let Some(reference) = stage.decision_reference {
            let decision = decide(&summary, f64::from_bits(reference));
            push_float(values, "reference_utility", decision.reference_utility);
            push_float(values, "utility_gap", decision.gap);
            push_float(values, "decision_band", decision.band);
            push_count(values, "verdict_code", verdict_code(decision.verdict));
        }
        Ok(())
    }

    /// Check the declaration, compute every stage's result and seal the
    /// identity. The draft's changes, if any, are applied.
    ///
    /// # Errors
    /// A malformed declaration, a refusal of the chain rule (each carries its
    /// registered code and next attempt), a refusal of the arithmetic,
    /// cancellation or an encoding failure.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled PropagationChain route, which runs this kernel function with the same inputs"
    )]
    pub fn seal(draft: Self, ctx: &ExecutionContext) -> Result<Self, Error> {
        Self::seal_kernel(draft, ctx)
    }

    #[doc(hidden)]
    pub fn seal_kernel(draft: Self, ctx: &ExecutionContext) -> Result<Self, Error> {
        Self::seal_within(draft, ctx, &PropagationChainLimits::default())
    }

    /// [`Self::seal`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::seal`]; a bound of `limits` exceeded is `LimitsExceeded`.
    #[doc(hidden)]
    pub fn seal_within(
        mut draft: Self,
        ctx: &ExecutionContext,
        limits: &PropagationChainLimits,
    ) -> Result<Self, Error> {
        draft.refuse_deferred("sealed")?;
        let (version, feature) = format_for(&draft.reading, !draft.joint_outputs.is_empty());
        draft.version = version;
        draft.required_features = vec![feature.to_owned()];
        let executed = draft.execute(ctx, limits)?;
        executed.plan.label.clone_into(&mut draft.label);
        draft.results = executed.results;
        draft.output_draws = executed.output_draws;
        draft.output_weights = executed.output_weights;
        draft.output_lower_bounds = executed.output_lower_bounds;
        draft.output_upper_bounds = executed.output_upper_bounds;
        draft.joint_output_draws = executed.joint_output_draws;
        draft.joint_output_weights = executed.joint_output_weights;
        draft.identity = propagation_chain_identity(&draft)?;
        check_bounds(&draft, limits)?;
        Ok(draft)
    }

    /// Append `change` and return the resealed record. This record is not
    /// modified. Stages that depend on no changed source keep their stored
    /// numbers bit for bit.
    ///
    /// # Errors
    /// A change naming no source, a withdrawn source, a re-weighting whose
    /// length differs from the draw table, a re-weighting of a source that is
    /// not draws, or any refusal of [`Self::seal`].
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled PropagationChain route, which runs this kernel function with the same inputs"
    )]
    pub fn with_change(
        &self,
        change: ChainChangeWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        self.with_change_kernel(change, ctx)
    }

    #[doc(hidden)]
    pub fn with_change_kernel(
        &self,
        change: ChainChangeWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        self.with_change_within(change, ctx, &PropagationChainLimits::default())
    }

    /// [`Self::with_change`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::with_change`]; more changes than `limits.max_changes` is `LimitsExceeded`.
    #[doc(hidden)]
    pub fn with_change_within(
        &self,
        change: ChainChangeWire,
        ctx: &ExecutionContext,
        limits: &PropagationChainLimits,
    ) -> Result<Self, Error> {
        let mut next = self.clone();
        next.changes.push(change);
        Self::seal_within(next, ctx, limits)
    }

    /// The stages a change would invalidate or re-weight: the plan's
    /// dependents of `source`.
    ///
    /// # Errors
    /// Any refusal of the chain rule.
    pub fn dependents_of(&self, source: &str) -> Result<Vec<String>, Error> {
        Ok(self.plan()?.dependents_of(source).into_iter().map(str::to_owned).collect())
    }

    /// Encode as CBOR.
    ///
    /// # Errors
    /// A bound exceeded or an encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, Error> {
        self.export_within(&PropagationChainLimits::default())
    }

    /// [`Self::export`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::export`].
    pub fn export_within(&self, limits: &PropagationChainLimits) -> Result<Vec<u8>, Error> {
        self.refuse_deferred("exported")?;
        check_bounds(self, limits)?;
        crate::to_cbor(self).map_err(|error| Error::Encode(error.to_string()))
    }

    /// Decode, refusing any other version or feature before the payload is
    /// interpreted.
    ///
    /// The byte ceiling is the ambient memory limit (the active workflow's, or the untrusted-bytes default outside one) for bytes read without an execution context;
    /// a caller with a context decodes through [`Self::decode_in`], which raises it to the
    /// context's memory limit.
    ///
    /// # Errors
    /// A decoding failure, another version or a foreign feature.
    pub fn decode(bytes: &[u8]) -> Result<Self, Error> {
        Self::decode_within(bytes, &PropagationChainLimits::default())
    }

    /// [`Self::decode`] under the execution context: the byte ceiling is the context's memory
    /// limit, and the bytes are admitted against it for the decode.
    ///
    /// # Errors
    /// As [`Self::decode`]; a decode refusal when the context cannot admit the bytes.
    pub fn decode_in(bytes: &[u8], ctx: &ExecutionContext) -> Result<Self, Error> {
        let _lease = crate::artifact_admission::admit_artifact(ctx, bytes)?;
        let limits = PropagationChainLimits {
            max_bytes: crate::artifact_admission::artifact_byte_ceiling(ctx),
            ..PropagationChainLimits::default()
        };
        Self::decode_within(bytes, &limits)
    }

    /// [`Self::decode_in`], admitting only the artifact the consumer retained: the bytes bind to
    /// `retained` before they are read.
    ///
    /// # Errors
    /// As [`Self::decode_in`], and `external_binding_mismatch` when the bytes are not the retained
    /// artifact.
    pub fn decode_expecting_in(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
        ctx: &ExecutionContext,
    ) -> Result<Self, Error> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::decode_in(bytes, ctx)
        })
    }

    /// As [`Self::decode`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn decode_expecting(
        bytes: &[u8],
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, Error> {
        crate::retained_artifact::load_expecting(bytes, retained, Self::decode)
    }

    /// [`Self::decode`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::decode`]; a bound of `limits` exceeded is `LimitsExceeded`.
    pub fn decode_within(bytes: &[u8], limits: &PropagationChainLimits) -> Result<Self, Error> {
        if bytes.len() > limits.max_bytes {
            return Err(Error::LimitsExceeded("record bytes"));
        }
        let wire: Self = crate::decode_with_version(bytes, |version: u32| {
            expected_feature(version).map(|_| ())
        })?;
        if wire.required_features != [expected_feature(wire.version)?] {
            return Err(Error::UnsupportedSemantics("required features"));
        }
        check_bounds(&wire, limits)?;
        Ok(wire)
    }

    /// As [`Self::decode_within`], admitting only the artifact the consumer retained.
    ///
    /// The bytes bind to `retained`
    /// ([`crate::retained_artifact::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_within`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn decode_within_expecting(
        bytes: &[u8],
        limits: &PropagationChainLimits,
        retained: &crate::retained_artifact::RetainedArtifactIdentity,
    ) -> Result<Self, Error> {
        crate::retained_artifact::load_expecting(bytes, retained, |bytes| {
            Self::decode_within(bytes, limits)
        })
    }

    /// Verify and replay.
    ///
    /// `expected_identity`, when given, is the identity the caller holds
    /// independently of the record.
    ///
    /// # Errors
    /// Any of the refusals of [`PropagationChainError`].
    pub fn consume(
        &self,
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<ConsumedPropagationChain, Error> {
        self.consume_within(expected_identity, ctx, &PropagationChainLimits::default())
    }

    /// [`Self::consume`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::consume`]; a bound of `limits` exceeded is `LimitsExceeded`.
    pub fn consume_within(
        &self,
        expected_identity: Option<&str>,
        ctx: &ExecutionContext,
        limits: &PropagationChainLimits,
    ) -> Result<ConsumedPropagationChain, Error> {
        self.refuse_deferred("consumed")?;
        if self.required_features != [expected_feature(self.version)?] {
            return Err(Error::UnsupportedSemantics("required features"));
        }
        if self.version == PROPAGATION_CHAIN_VERSION
            && (self.reading == ChainReading::Predictive.as_str()
                || self.reading == ChainReading::AssumptionEnvelope.as_str()
                || self.output_quantity.is_some()
                || self.output_draws.is_some()
                || self.output_weights.is_some()
                || self.output_lower_bounds.is_some()
                || self.output_upper_bounds.is_some()
                || !self.joint_outputs.is_empty()
                || self.joint_output_draws.is_some()
                || self.joint_output_weights.is_some())
        {
            return Err(Error::UnsupportedSemantics(
                "version 1 does not publish a law or assumption envelope",
            ));
        }
        if self.version == PROPAGATION_CHAIN_LAW_VERSION && !law_record(&self.reading) {
            return Err(Error::UnsupportedSemantics("version 2 requires a law reading"));
        }
        if self.version == PROPAGATION_CHAIN_LAW_VERSION
            && (self.output_lower_bounds.is_some()
                || self.output_upper_bounds.is_some()
                || !self.joint_outputs.is_empty()
                || self.joint_output_draws.is_some()
                || self.joint_output_weights.is_some())
        {
            return Err(Error::UnsupportedSemantics(
                "version 2 does not publish an assumption envelope",
            ));
        }
        if self.version == PROPAGATION_CHAIN_ASSUMPTION_VERSION
            && (self.reading != ChainReading::AssumptionEnvelope.as_str()
                || self.output_draws.is_some()
                || !self.joint_outputs.is_empty()
                || self.joint_output_draws.is_some()
                || self.joint_output_weights.is_some())
        {
            return Err(Error::UnsupportedSemantics(
                "version 3 requires an assumption-envelope reading",
            ));
        }
        if self.version == PROPAGATION_CHAIN_JOINT_LAW_VERSION
            && (!law_record(&self.reading)
                || self.joint_outputs.len() < 2
                || self.output_lower_bounds.is_some()
                || self.output_upper_bounds.is_some())
        {
            return Err(Error::UnsupportedSemantics(
                "version 4 requires a joint posterior or predictive law",
            ));
        }
        check_bounds(self, limits)?;
        let recomputed = propagation_chain_identity(self)?;
        if recomputed != self.identity {
            return Err(Error::IdentityMismatch);
        }
        if let Some(expected) = expected_identity
            && expected != recomputed
        {
            return Err(Error::IdentityMismatch);
        }
        // The rule decides again from the stored declaration, and the arithmetic
        // runs again from the stored draws: a resealed edit that changes an
        // operator, a declared factor, a draw or the label no longer matches.
        let executed = self.execute(ctx, limits)?;
        if executed.plan.label != self.label {
            return Err(Error::IdentityMismatch);
        }
        if executed.results != self.results {
            return Err(Error::ResultMismatch);
        }
        if executed.output_draws != self.output_draws
            || executed.output_weights != self.output_weights
            || executed.output_lower_bounds != self.output_lower_bounds
            || executed.output_upper_bounds != self.output_upper_bounds
            || executed.joint_output_draws != self.joint_output_draws
            || executed.joint_output_weights != self.joint_output_weights
        {
            return Err(Error::ResultMismatch);
        }
        Ok(ConsumedPropagationChain {
            identity: recomputed,
            label: self.label.clone(),
            output: self.output.clone(),
            construction: self.construction.clone(),
            output_quantity: self.output_quantity.clone(),
            results: executed.results,
            output_draws: executed.output_draws,
            output_weights: executed.output_weights,
            output_lower_bounds: executed.output_lower_bounds,
            output_upper_bounds: executed.output_upper_bounds,
            joint_outputs: self.joint_outputs.clone(),
            joint_output_draws: executed.joint_output_draws,
            joint_output_weights: executed.joint_output_weights,
            plan: executed.plan,
        })
    }

    /// Carry the record as the optional propagation section of a composite
    /// artifact. The section is not required: a reader that does not know it
    /// reads the artifact as before.
    ///
    /// # Errors
    /// An encoding failure.
    pub fn attach_to(&self, artifact: &mut EncodedArtifact) -> Result<(), Error> {
        let bytes = self.export()?;
        let (mut descriptor, section) = pack_section_shared(
            PROPAGATION_CHAIN_SECTION,
            crate::CONTENT_CBOR,
            bytes.into(),
            CompressPolicy::Auto,
        );
        descriptor.required = false;
        artifact.manifest.sections.retain(|d| d.id != PROPAGATION_CHAIN_SECTION);
        artifact.sections.retain(|s| s.id != PROPAGATION_CHAIN_SECTION);
        artifact.manifest.sections.push(descriptor);
        artifact.sections.push(section);
        Ok(())
    }

    /// The record carried by an artifact, if it has the section.
    ///
    /// # Errors
    /// A present section that does not decode.
    pub fn from_artifact(artifact: &EncodedArtifact) -> Result<Option<Self>, Error> {
        let Some(section) =
            artifact.sections.iter().find(|section| section.id == PROPAGATION_CHAIN_SECTION)
        else {
            return Ok(None);
        };
        Self::decode(&section.data).map(Some)
    }
}

fn node_column<'a>(
    sources: &'a [Vec<f64>],
    evaluated: &'a Evaluated,
    n_sources: usize,
    index: usize,
) -> Option<&'a [f64]> {
    if index < n_sources {
        sources.get(index).map(Vec::as_slice)
    } else {
        evaluated.columns.get(index - n_sources).and_then(|column| column.as_deref())
    }
}

/// Row weights a stage is summarized under: the sum of the log weights of the
/// re-weighted sources it depends on, normalized. `None` when it depends on
/// none.
fn stage_weights(state: &ChangeState, sources: &[String]) -> Result<Option<Vec<f64>>, Error> {
    let mut total: Option<Vec<f64>> = None;
    for source in sources {
        let Some(log) = state.log_weights.get(source) else {
            continue;
        };
        match &mut total {
            None => total = Some(log.clone()),
            Some(sum) => {
                for (slot, extra) in sum.iter_mut().zip(log) {
                    *slot += extra;
                }
            }
        }
    }
    match total {
        None => Ok(None),
        Some(log) => Ok(Some(weights_from_log(&log).map_err(map_chain_error)?)),
    }
}

impl PropagationChainDraftWire {
    /// Run the chain rule on the draft's declaration, after checking its deferred table.
    ///
    /// # Errors
    /// A malformed table or declaration, or a refusal of the rule, with its next attempt.
    pub fn plan(&self) -> Result<ChainPlan, Error> {
        self.plan_within(&PropagationChainLimits::default())
    }

    /// [`Self::plan`] under the caller's bounds instead of the defaults.
    ///
    /// # Errors
    /// As [`Self::plan`]; a bound of `limits` exceeded is `LimitsExceeded`.
    pub fn plan_within(&self, limits: &PropagationChainLimits) -> Result<ChainPlan, Error> {
        bounds::check_deferred_bounds(&self.deferred, limits)?;
        self.check_table()?;
        self.record.plan_within(limits)
    }

    /// A deferred table names distinct draw sources that carry no values yet, every one of them
    /// in exactly one group, and declares well-shaped blocks between distinct groups.
    fn check_table(&self) -> Result<(), Error> {
        let deferred = &self.deferred;
        if deferred.construction != DEFERRED_MOMENT_MATCHED_NORMAL {
            return Err(malformed(format!(
                "unknown deferred table construction `{}`",
                deferred.construction
            )));
        }
        if deferred.rows < 2 || deferred.slots.is_empty() {
            return Err(malformed("a deferred table has at least two rows and one slot"));
        }
        let mut slots = BTreeSet::new();
        for slot in &deferred.slots {
            if !slots.insert(slot.as_str()) {
                return Err(malformed(format!("deferred slot `{slot}` is named twice")));
            }
            let source =
                self.record.sources.iter().find(|source| source.id == *slot).ok_or_else(|| {
                    malformed(format!("deferred slot `{slot}` is not a source of the chain"))
                })?;
            if source.representation != Representation::Draws.as_str() || !source.values.is_empty()
            {
                return Err(malformed(format!(
                    "deferred slot `{slot}` is a draw source with no values until it is bound"
                )));
            }
        }
        if self.record.sources.iter().any(|source| {
            source.representation == Representation::Draws.as_str()
                && !slots.contains(source.id.as_str())
        }) {
            return Err(malformed(
                "every draw source of a chain with a deferred table is one of its slots",
            ));
        }
        let mut grouped = BTreeSet::new();
        for group in &deferred.within_blocks {
            if group.is_empty() {
                return Err(malformed("a deferred group names at least one slot"));
            }
            for slot in group {
                if !slots.contains(slot.as_str()) || !grouped.insert(slot.as_str()) {
                    return Err(malformed(format!(
                        "deferred group member `{slot}` is not a slot in exactly one group"
                    )));
                }
            }
        }
        if grouped.len() != slots.len() {
            return Err(malformed("every deferred slot belongs to a group"));
        }
        let groups = deferred.within_blocks.len();
        let mut seen = BTreeSet::new();
        for block in &deferred.declared_cross {
            let (Ok(first), Ok(second)) =
                (usize::try_from(block.first), usize::try_from(block.second))
            else {
                return Err(malformed("a declared block names a group out of range"));
            };
            if first >= second || second >= groups || !seen.insert((first, second)) {
                return Err(malformed(
                    "a declared block names two distinct groups, first before second, once",
                ));
            }
            let cells = deferred.within_blocks[first].len() * deferred.within_blocks[second].len();
            if block.terms.len() != cells
                || block.terms.iter().any(|bits| !f64::from_bits(*bits).is_finite())
            {
                return Err(malformed(
                    "a declared block holds one finite term per pair of the two groups' slots",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "propagation_chain_record_tests.rs"]
mod tests;

#[cfg(test)]
mod memory_limit_tests {
    use super::*;

    #[test]
    fn a_small_memory_limit_refuses_an_oversized_record() {
        let ctx = ExecutionContext::production_default(0).with_memory_limit(Some(1024));
        assert!(PropagationChainRecordWire::decode_in(&[0_u8; 4096], &ctx).is_err());
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use crate::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};

    #[test]
    fn propagation_chain_record_expecting_binds_the_retained_bytes() {
        let bytes: &[u8] = b"not an artifact";
        let retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        // PropagationChainRecordWire::decode_expecting
        assert_eq!(
            format!("{:?}", PropagationChainRecordWire::decode_expecting(bytes, &retained).err()),
            format!("{:?}", PropagationChainRecordWire::decode(bytes).err()),
        );
        let refused =
            format!("{:?}", PropagationChainRecordWire::decode_expecting(bytes, &other).err());
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        // PropagationChainRecordWire::decode_within_expecting
        assert_eq!(
            format!(
                "{:?}",
                PropagationChainRecordWire::decode_within_expecting(
                    bytes,
                    &PropagationChainLimits::default(),
                    &retained
                )
                .err()
            ),
            format!(
                "{:?}",
                PropagationChainRecordWire::decode_within(
                    bytes,
                    &PropagationChainLimits::default()
                )
                .err()
            ),
        );
        let refused = format!(
            "{:?}",
            PropagationChainRecordWire::decode_within_expecting(
                bytes,
                &PropagationChainLimits::default(),
                &other
            )
            .err()
        );
        assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
    }

    #[test]
    fn propagation_chain_record_expecting_binds_the_retained_bytes_with_a_context_refuses_other_bytes()
     {
        let bytes: &[u8] = b"not an artifact";
        let _retained = RetainedArtifactIdentity::of_bytes(bytes);
        let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
        let ctx = antecedent_core::ExecutionContext::production_default(0);
        for refused in [PropagationChainRecordWire::decode_expecting_in(bytes, &other, &ctx)
            .err()
            .map(|error| format!("{error:?}"))]
        {
            let refused = refused.expect("other bytes are refused");
            assert!(refused.contains(RETAINED_ARTIFACT_REFUSAL), "{refused}");
        }
    }
}
