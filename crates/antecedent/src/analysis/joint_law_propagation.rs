//! Composition-aware uncertainty: propagate uncertain inputs through a
//! combination only under the dependence information the combination needs.
//!
//! One rule decides every composition (`antecedent_contract::check_propagation`)
//! and this module routes a request through it and adds none of its own:
//!
//! 1. **Check** the declared operation, inputs and dependence. Linear
//!    operations (a transform, contrast, sum, weighted sum) take a covariance
//!    or distinct evidence; products, nonlinear functionals and chained
//!    transformations need an aligned joint law (draws that carry one
//!    alignment identity); mixtures need known weights; a transported interval
//!    composed with another claim needs an aligned law or a covariance.
//!    Unrelated marginal draws are never paired by index.
//! 2. **Execute** the supported route in `antecedent_stats::joint_law`: the
//!    delta method for a linear map, the aligned expectation, the law of total
//!    variance for a mixture, or a dependence envelope.
//! 3. **Export** seals the declaration, the numbers and the result into
//!    `joint_law_propagation_v1`; **consume** re-runs the rule and replays the
//!    result to identical bits.
//!
//! A **spread** (a variance, a Monte Carlo standard error, or an exceedance
//! probability with its Monte Carlo band and verdict) is requested through the
//! `*_spread` and `*_exceedance` functions; it is labelled
//! `uncalibrated_spread` and carries no coverage statement. An **interval** at
//! a composed coordinate is supported only by
//! [`PropagationClaim::check_composed_interval`] with a measured coverage
//! record for exactly that coordinate and construction.
//!
//! # What a value means
//!
//! A value computed under a supported dependence route is a labelled point
//! value (`point_only`): no interval and no posterior is produced. A
//! dependence envelope is a `structural_envelope` (the set of values no
//! coupling of the marginals could exceed) or, for a declared correlation
//! range, an `assumption_range`. It is never a point, interval or posterior,
//! and it never stands in for an aligned joint law.
//! [`PropagationClaim::interval`] and [`PropagationClaim::posterior`] refuse
//! with the stated remedy.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{
    ComposedCoordinate, ExternalRefusal, InputAlignment, InputRole, JOINT_LAW_STAGE,
    PropagationDependence, PropagationInput, PropagationOperation, PropagationRequest,
    RequestedReading, check_propagation,
};
use antecedent_core::{ExecutionContext, IdentityDomain};
use antecedent_io::distribution_artifact::{DistributionArtifact, DrawAlignment};
use antecedent_io::joint_law_propagation_artifact::{
    ConsumedJointLawPropagation, JointLawPropagationArtifactError, JointLawPropagationArtifactWire,
    PropagationRequestWire, float_bits,
};

pub use antecedent_contract::CoverageRecord;
pub use antecedent_io::joint_law_propagation_artifact::{EnvelopeQueryWire, MarginalWire};
pub use antecedent_stats::ValueFunctional;
use antecedent_stats::{
    DecisionVerdict, NORMAL_APPROXIMATION_CONSTRUCTION, normal_interval_candidate,
};

use crate::analysis::supplied_identity::{Canonical, Declaration, Wire};
use crate::analysis::supplied_terminal::{
    Reading, TerminalError, TerminalSpec, admit_compile, compiled_terminal, enter_family, lower,
    nested_family,
};
use crate::error::CausalError;
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};

/// The refusals of a propagation request: each with a registered reason code,
/// a namespaced `joint_law_propagation.*` detail, the offending subject and a
/// remedy that names the dependence information that would support it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JointLawPropagationRefusal {
    /// Every refusal. Never empty.
    pub refusals: Vec<ExternalRefusal>,
}

impl JointLawPropagationRefusal {
    fn one(refusal: ExternalRefusal) -> Self {
        Self { refusals: vec![refusal] }
    }

    fn invalid(offending: &str, remedy: &'static str) -> Self {
        Self::one(
            ExternalRefusal::new(
                antecedent_core::reason_code!("invalid_argument"),
                JOINT_LAW_STAGE,
                antecedent_core::reason_details::joint_law_propagation::INVALID_REQUEST,
            )
            .with_offending(offending.to_owned())
            .with_remedy(remedy),
        )
    }

    /// The code of the first refusal.
    #[must_use]
    pub fn code(&self) -> &'static str {
        self.refusals.first().map_or(antecedent_core::reason_code!("invalid_argument"), |r| r.code)
    }

    /// The namespaced detail of every refusal.
    #[must_use]
    pub fn details(&self) -> Vec<&str> {
        self.refusals.iter().map(|r| r.detail.as_str()).collect()
    }
}

impl std::fmt::Display for JointLawPropagationRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.refusals.first() {
            Some(first) => {
                write!(
                    f,
                    "{}{}: {}",
                    antecedent_core::reason_code::PREFIX,
                    first.code,
                    first.detail
                )?;
                if let Some(subject) = &first.offending {
                    write!(f, " ({subject})")?;
                }
                if let Some(remedy) = first.remedy {
                    write!(f, "; {remedy}")?;
                }
                Ok(())
            }
            None => write!(f, "joint-law propagation refused"),
        }
    }
}

impl std::error::Error for JointLawPropagationRefusal {}

impl From<JointLawPropagationArtifactError> for JointLawPropagationRefusal {
    fn from(error: JointLawPropagationArtifactError) -> Self {
        Self { refusals: error.to_refusals() }
    }
}

type Refusal = JointLawPropagationRefusal;

// ------------------------------------------------------------------ inputs

/// The draws of one uncertain input with the identities the rule reads: the
/// evidence it rests on, its role in the composition and how its rows are
/// aligned with other inputs'.
#[derive(Clone, Debug, PartialEq)]
pub struct PropagationDraws {
    id: String,
    evidence_id: String,
    role: InputRole,
    alignment: InputAlignment,
    values: Vec<f64>,
}

/// The alignment identity of a joint-law artifact: a digest of the study,
/// provider, random stream, snapshot, checked contract and draw count. Two
/// columns of one artifact share it; two artifacts never do, so rows of
/// different artifacts are never paired.
///
/// # Errors
/// An artifact whose draws are independent marginals has no alignment
/// identity: its rows are not realizations of one joint law.
pub fn alignment_identity(artifact: &DistributionArtifact) -> Result<String, Refusal> {
    let identity = &artifact.metadata().identity;
    if identity.alignment != DrawAlignment::Joint {
        return Err(Refusal::one(
            ExternalRefusal::new(
                antecedent_core::reason_code!("joint_law_required"),
                JOINT_LAW_STAGE,
                antecedent_core::reason_details::joint_law_propagation::INDEX_PAIRING_REFUSED,
            )
            .with_offending(identity.source_id.clone())
            .with_remedy(
                "the artifact holds independently sampled marginals whose rows are not paired; supply the draws of one joint law, or ask for the dependence envelope",
            ),
        ));
    }
    antecedent_io::digest_hex(
        IdentityDomain::Program,
        &(
            "joint_law_alignment_v1",
            &identity.source_id,
            &identity.provider_id,
            &identity.rng_id,
            &identity.snapshot_id,
            &identity.causal_contract_id,
            artifact.n_draws() as u64,
        ),
    )
    .map_err(|e| Refusal::invalid(&e.to_string(), "the alignment identity could not be encoded"))
}

mod summary;
pub use summary::PreparedDistributionSummary;

/// Means, covariance and `E[XY]` of an aligned joint artifact, published as
/// `propagation_chain.joint_distribution_moments`.
///
/// # Errors
/// The support refusal of that unit, or a moment the artifact cannot supply.
pub fn published_joint_moments(
    artifact: &DistributionArtifact,
    ctx: &ExecutionContext,
) -> Result<[f64; 4], antecedent_io::IoError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::JointDistributionMoments,
        "joint_moments",
        draws_question("antecedent.joint_distribution_moments.v2", artifact, &[]),
    )
    .map_err(|error| antecedent_io::IoError::Refused {
        code: error.code(),
        message: error.to_string(),
    })?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        summary::moments(artifact)
    }))
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
fn distribution_publication_refusal(
    error: antecedent_core::NotSupported,
) -> antecedent_io::IoError {
    antecedent_io::IoError::Refused { code: error.code(), message: error.to_string() }
}

/// Means, covariance, `E[XY]` and `P(column > threshold)` of a weighted aligned joint
/// artifact, published under `propagation_chain.aligned_draw_moments`.
///
/// `exceedance` names the column and the threshold of the last value. The artifact's
/// weights, when it has them, enter every moment.
///
/// # Errors
/// The support refusal of that unit, or a moment the artifact cannot supply (a wrong
/// distribution meaning, a masked coordinate or independent marginals).
pub fn published_aligned_draw_moments(
    artifact: &DistributionArtifact,
    exceedance: (usize, f64),
    ctx: &ExecutionContext,
) -> Result<[f64; 5], antecedent_io::IoError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::AlignedDrawMoments,
        "aligned_draw_moments",
        draws_question(
            "antecedent.aligned_draw_moments.v2",
            artifact,
            &[("column", &exceedance.0), ("threshold", &exceedance.1)],
        ),
    )
    .map_err(distribution_publication_refusal)?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        summary::aligned(artifact, exceedance)
    }))
}

/// Means, covariance and `E[XY]` of an aligned joint artifact loaded from bytes under the
/// identity the consumer built itself, published as `propagation_chain.loaded_joint_moments`.
///
/// The bytes may have been written by either language surface; the identity is the
/// consumer's own, so a changed semantic ID or distribution meaning refuses.
///
/// # Errors
/// The support refusal of that unit, an artifact that differs from `expected`, or a moment
/// the artifact cannot supply.
pub fn published_loaded_joint_moments(
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
    ctx: &ExecutionContext,
) -> Result<[f64; 4], antecedent_io::IoError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::LoadedJointMoments,
        "loaded_joint_moments",
        bytes_question("antecedent.loaded_joint_moments.v2", bytes, expected),
    )
    .map_err(distribution_publication_refusal)?;
    let artifact = DistributionArtifact::from_bytes_in(bytes, expected, &scoped)?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        summary::moments(&artifact)
    }))
}

/// Consume an aligned joint distribution artifact under the identity the consumer built
/// itself, published as `propagation_chain.joint_distribution_moments`: the typed joint law over named causal
/// quantities, whose axes say which quantity each column means and whether the draws are one
/// aligned joint realization.
///
/// # Errors
/// The support refusal of that unit in a release build, or an artifact that is damaged, over
/// its bounds, or differs from `expected`.
#[deprecated(since = "3.1.0", note = "use consume_joint_distribution_in; removed in 4.0")]
pub fn consume_joint_distribution(
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
) -> Result<DistributionArtifact, antecedent_io::IoError> {
    consume_joint_distribution_in(bytes, expected, &super::supplied_terminal::ambient_context())
}

/// [`consume_joint_distribution`] under the caller's `ctx`: its budgets and cancellation govern
/// the read.
///
/// # Errors
/// As [`consume_joint_distribution`].
pub fn consume_joint_distribution_in(
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
    ctx: &ExecutionContext,
) -> Result<DistributionArtifact, antecedent_io::IoError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::JointDistributionMoments,
        "antecedent_io.JointDistributionArtifact.consume",
        bytes_question("antecedent.consume_joint_distribution.v2", bytes, expected),
    )
    .map_err(distribution_publication_refusal)?;
    publication.finish(DistributionArtifact::from_bytes_in(bytes, expected, &scoped))
}

/// [`published_loaded_joint_moments`], admitting only the artifact the consumer retained: the
/// bytes bind to `retained` before they are read.
///
/// # Errors
/// As [`published_loaded_joint_moments`], and `external_binding_mismatch` when the bytes are not
/// the retained artifact.
pub fn published_loaded_joint_moments_expecting(
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
    ctx: &ExecutionContext,
) -> Result<[f64; 4], antecedent_io::IoError> {
    antecedent_io_core::load_expecting(bytes, retained, |bound| {
        published_loaded_joint_moments(bound, expected, ctx)
    })
}

/// [`consume_joint_distribution`], admitting only the artifact the consumer retained: the bytes
/// bind to `retained` before they are read.
///
/// # Errors
/// As [`consume_joint_distribution`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
#[deprecated(since = "3.1.0", note = "use consume_joint_distribution_expecting_in; removed in 4.0")]
pub fn consume_joint_distribution_expecting(
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<DistributionArtifact, antecedent_io::IoError> {
    consume_joint_distribution_expecting_in(
        bytes,
        expected,
        retained,
        &super::supplied_terminal::ambient_context(),
    )
}

/// [`consume_joint_distribution_expecting`] under the caller's `ctx`.
///
/// # Errors
/// As [`consume_joint_distribution_expecting`].
pub fn consume_joint_distribution_expecting_in(
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
    ctx: &ExecutionContext,
) -> Result<DistributionArtifact, antecedent_io::IoError> {
    antecedent_io_core::load_expecting(bytes, retained, |bound| {
        consume_joint_distribution_in(bound, expected, ctx)
    })
}

/// The probability that `column` of an interventional predictive law exceeds `threshold`,
/// published under `propagation_chain.interventional_probability_above`.
///
/// # Errors
/// The support refusal of that unit, or an artifact whose meaning is not an interventional
/// outcome law (a posterior or an observational law is refused before it is evaluated).
pub fn published_interventional_probability_above(
    artifact: &DistributionArtifact,
    column: usize,
    threshold: f64,
    ctx: &ExecutionContext,
) -> Result<f64, antecedent_io::IoError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::InterventionalProbabilityAbove,
        "interventional_probability_above",
        draws_question(
            "antecedent.interventional_probability_above.v2",
            artifact,
            &[("column", &column), ("threshold", &threshold)],
        ),
    )
    .map_err(distribution_publication_refusal)?;
    publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
        artifact.interventional_probability_above(column, threshold)
    }))
}

/// The equal-tailed interval of mass `mass` of one posterior-draw coordinate.
///
/// A causal-functional posterior publishes `propagation_chain.posterior_interval_aligned_draws`; every other
/// meaning publishes `propagation_chain.posterior_interval_meaning`. The interval is a diagnostic of the draws, not
/// an interval claim of the unit.
///
/// # Errors
/// The support refusal of the unit, or an artifact that does not hold posterior draws.
pub fn published_posterior_interval(
    artifact: &DistributionArtifact,
    column: usize,
    mass: f64,
    ctx: &ExecutionContext,
) -> Result<(f64, f64), antecedent_io::IoError> {
    if artifact.metadata().identity.semantic
        == antecedent_io::quantity_wire::DistributionMeaningWire::CausalFunctionalPosterior
    {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::PosteriorIntervalAlignedDraws,
            "posterior_equal_tailed_interval",
            draws_question(
                "antecedent.posterior_interval_aligned_draws.v2",
                artifact,
                &[("column", &column), ("mass", &mass)],
            ),
        )
        .map_err(distribution_publication_refusal)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            artifact.posterior_equal_tailed_interval(column, mass)
        }))
    } else {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::PosteriorIntervalMeaning,
            "posterior_equal_tailed_interval",
            draws_question(
                "antecedent.posterior_interval_meaning.v2",
                artifact,
                &[("column", &column), ("mass", &mass)],
            ),
        )
        .map_err(distribution_publication_refusal)?;
        publication.finish(antecedent_core::numerical_admission::with_context(&scoped, || {
            artifact.posterior_equal_tailed_interval(column, mass)
        }))
    }
}

/// The alignment of an artifact's draws as the propagation rule reads it: the
/// artifact's pairing identity ([`alignment_identity`]) for draws of one joint
/// law, and independent marginals otherwise.
///
/// This is the one mapping from an artifact's declared alignment to the rule's
/// input alignment; callers that pair draws of several artifacts compare these
/// values (through `check_rows_pairable_across`) rather than a constant.
///
/// # Errors
/// A joint artifact whose pairing identity cannot be encoded.
pub fn input_alignment(artifact: &DistributionArtifact) -> Result<InputAlignment, Refusal> {
    match artifact.metadata().identity.alignment {
        DrawAlignment::Joint => {
            Ok(InputAlignment::Aligned { alignment_id: alignment_identity(artifact)? })
        }
        DrawAlignment::IndependentMarginals => Ok(InputAlignment::IndependentMarginals),
    }
}

impl PropagationDraws {
    /// One column of a distribution artifact. The evidence identity is the
    /// artifact's data snapshot; the alignment follows the artifact's declared
    /// alignment.
    ///
    /// # Errors
    /// A column outside the artifact, a weighted artifact or a masked
    /// (unsupported) coordinate.
    pub fn from_artifact_column(
        id: impl Into<String>,
        artifact: &DistributionArtifact,
        column: usize,
    ) -> Result<Self, Refusal> {
        let id = id.into();
        let [_, width] = artifact.shape();
        if column >= width {
            return Err(Refusal::invalid(&id, "name a column of the artifact"));
        }
        let metadata = artifact.metadata();
        if metadata.weights.is_some() {
            return Err(Refusal::invalid(
                &id,
                "weighted draws have no equal-row alignment in this route; supply equal-weight draws",
            ));
        }
        if metadata
            .supported
            .as_ref()
            .is_some_and(|mask| !mask.get(column).copied().unwrap_or(false))
        {
            return Err(Refusal::invalid(&id, "the coordinate is unsupported in the artifact"));
        }
        let alignment = input_alignment(artifact)?;
        let values = artifact.draws().iter().skip(column).step_by(width).copied().collect();
        Ok(Self {
            id,
            evidence_id: metadata.identity.snapshot_id.clone(),
            role: InputRole::Estimate,
            alignment,
            values,
        })
    }

    /// Independently produced draws of one marginal with no joint law.
    #[must_use]
    pub fn independent_marginal(
        id: impl Into<String>,
        evidence_id: impl Into<String>,
        values: Vec<f64>,
    ) -> Self {
        Self {
            id: id.into(),
            evidence_id: evidence_id.into(),
            role: InputRole::Estimate,
            alignment: InputAlignment::IndependentMarginals,
            values,
        }
    }

    /// Draws that the caller states are rows of the joint law with this
    /// alignment identity (obtained from [`alignment_identity`] or supplied by
    /// the provider of the joint law).
    #[must_use]
    pub fn aligned(
        id: impl Into<String>,
        evidence_id: impl Into<String>,
        alignment_id: impl Into<String>,
        values: Vec<f64>,
    ) -> Self {
        Self {
            id: id.into(),
            evidence_id: evidence_id.into(),
            role: InputRole::Estimate,
            alignment: InputAlignment::Aligned { alignment_id: alignment_id.into() },
            values,
        }
    }

    /// The same input resting on the evidence-ledger source `source`, so a
    /// check that has the ledger (`check_propagation_with_ledger`) decides its
    /// overlap with other inputs from their observations rather than from the
    /// equality of snapshot identities.
    #[must_use]
    pub fn with_evidence_source(
        mut self,
        source: antecedent_contract::evidence_ledger::SourceId,
    ) -> Self {
        self.evidence_id = source.to_hex();
        self
    }

    /// The same input with another role in the composition (for the pieces of
    /// a transported claim).
    #[must_use]
    pub fn with_role(mut self, role: InputRole) -> Self {
        self.role = role;
        self
    }

    /// The input's identity.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.id
    }

    /// The draws.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The input as the propagation rule sees it: identity, evidence, role and alignment,
    /// without the draws. Pass it to `check_propagation_with_ledger` to have an evidence
    /// ledger decide its overlap with other inputs.
    #[must_use]
    pub fn input(&self) -> PropagationInput {
        PropagationInput {
            id: self.id.clone(),
            evidence_id: self.evidence_id.clone(),
            role: self.role,
            alignment: self.alignment.clone(),
        }
    }
}

/// A summary-only input: a mean (its variance is on the covariance diagonal).
#[derive(Clone, Debug, PartialEq)]
pub struct MomentInput {
    /// Input identity.
    pub id: String,
    /// Identity of the evidence the input rests on.
    pub evidence_id: String,
    /// Role in the composition.
    pub role: InputRole,
    /// The mean.
    pub mean: f64,
}

/// A component of a finite mixture.
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureComponent {
    /// Component identity.
    pub id: String,
    /// Identity of the evidence the component rests on.
    pub evidence_id: String,
    /// The component's known weight.
    pub weight: f64,
    /// The component's mean.
    pub mean: f64,
    /// The component's variance.
    pub variance: f64,
}

/// The dependence information of a linear combination of summaries.
#[derive(Clone, Debug, PartialEq)]
pub enum LinearDependence {
    /// Declared independent: the supplied covariance must be diagonal and the
    /// inputs' evidence distinct.
    DeclaredIndependent,
    /// An explicit joint moment: the supplied covariance includes the cross
    /// terms; `id` names the declaration or the shared evidence behind it.
    Covariance {
        /// Identity of the covariance declaration.
        id: String,
    },
}

// ------------------------------------------------------------------ claims

/// A composed uncertain quantity: the supported route, the labelled value and
/// the sealed artifact that replays it.
#[derive(Clone, Debug, PartialEq)]
pub struct PropagationClaim {
    declared: PropagationRequest,
    artifact: JointLawPropagationArtifactWire,
}

impl PropagationClaim {
    /// The identity of the declaration, numbers and plan.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.artifact.identity
    }

    /// The operation's stable name.
    #[must_use]
    pub fn operation(&self) -> &str {
        &self.artifact.rule.operation
    }

    /// The route that ran.
    #[must_use]
    pub fn route(&self) -> &str {
        &self.artifact.route
    }

    /// The label of the result: `point_only`, `structural_envelope` or
    /// `assumption_range`.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.artifact.label
    }

    /// Whether the result is an envelope and therefore not a point.
    #[must_use]
    pub fn is_envelope(&self) -> bool {
        self.artifact.label != antecedent_contract::POINT_ONLY_LABEL
            && self.artifact.label != antecedent_contract::UNCALIBRATED_SPREAD_LABEL
    }

    /// The alignment identity the rows share, for an aligned route.
    #[must_use]
    pub fn alignment_id(&self) -> Option<&str> {
        self.artifact.alignment_id.as_deref()
    }

    /// A named float value (`mean`, `variance`, `lower`/`upper` pairs ...).
    #[must_use]
    pub fn value(&self, name: &str) -> Option<f64> {
        self.artifact.result.value(name)
    }

    /// The number of aligned rows, for an aligned route.
    #[must_use]
    pub fn n_rows(&self) -> Option<u64> {
        self.artifact.result.n_rows()
    }

    /// Every named float value in stored order.
    pub fn values(&self) -> impl Iterator<Item = (&'static str, f64)> {
        self.artifact
            .result
            .float_entries()
            .into_iter()
            .map(|(name, stored)| (name, f64::from_bits(stored)))
    }

    /// The decision verdict (`act`, `withhold` or `unresolved`) of a composed
    /// exceedance decision. The verdict is about the Monte Carlo band of the
    /// stated probability only; it is not a coverage statement.
    #[must_use]
    pub fn verdict(&self) -> Option<&'static str> {
        self.decision_verdict().map(DecisionVerdict::as_str)
    }

    /// The typed decision verdict of a composed exceedance decision.
    #[must_use]
    pub fn decision_verdict(&self) -> Option<DecisionVerdict> {
        self.artifact.result.verdict()
    }

    /// The composed coordinate a coverage record for this claim must be
    /// measured at: `operation|route|role,role,...`.
    ///
    /// # Errors
    /// A declaration whose dependence route does not support a spread (an
    /// envelope has no composed coordinate with a spread).
    pub fn coordinate_id(&self) -> Result<String, Refusal> {
        let request =
            PropagationRequest { reading: RequestedReading::Spread, ..self.declared.clone() };
        let plan = check_propagation(&request).map_err(Refusal::one)?;
        Ok(ComposedCoordinate::of(&request, &plan).id())
    }

    /// The calibration key of this claim's composed interval: the composed
    /// coordinate, the route, the dependence declaration, the construction and
    /// the declared sample size of the least-supported input's evidence.
    ///
    /// # Errors
    /// A declaration whose dependence route supports no spread, or a sample
    /// size of zero.
    pub fn composed_interval_basis(
        &self,
        construction: &str,
        evidence_rows: u64,
    ) -> Result<antecedent_core::CalibrationBasis, Refusal> {
        if evidence_rows == 0 {
            return Err(Refusal::invalid(
                "evidence_rows",
                "declare the number of observations behind the least-supported input",
            ));
        }
        let request =
            PropagationRequest { reading: RequestedReading::Spread, ..self.declared.clone() };
        let plan = check_propagation(&request).map_err(Refusal::one)?;
        let coordinate = ComposedCoordinate::of(&request, &plan);
        Ok(super::joint_law_composed_basis::composed_basis(
            &coordinate.id(),
            plan.route.as_str(),
            &self.declared.dependence,
            construction,
            evidence_rows,
        ))
    }

    /// The interval reading of the composed quantity, with the calibration
    /// slot the registry resolves for exactly this composed coordinate,
    /// construction, nominal level and evidence size: `calibrated` under a
    /// currently attesting record, otherwise the status that names why not.
    /// The caller supplies no record. A component interval does not cover the
    /// composition, so the interval is always built for the named construction.
    ///
    /// A supported `normal_approximation` interval is built from this claim's
    /// mean and variance at the record's nominal level. For another
    /// construction the support is returned without bounds: the caller builds
    /// the interval from the aligned draws with the construction the record
    /// was measured for.
    ///
    /// `evidence_rows` is declared, not authenticated: the number of
    /// observations behind the least-supported input.
    ///
    /// # Errors
    /// The refusals of `antecedent_contract::check_composed_interval`: an
    /// unsupported dependence route or a nominal level outside `(0, 1)`.
    #[deprecated(since = "3.1.0", note = "use check_composed_interval_in; removed in 4.0")]
    pub fn check_composed_interval(
        &self,
        construction: &str,
        evidence_rows: u64,
    ) -> Result<ComposedInterval, Refusal> {
        self.check_composed_interval_in(
            construction,
            evidence_rows,
            &super::supplied_terminal::ambient_context(),
        )
    }

    /// [`Self::check_composed_interval`] under the caller's `ctx`.
    ///
    /// # Errors
    /// As [`Self::check_composed_interval`].
    pub fn check_composed_interval_in(
        &self,
        construction: &str,
        evidence_rows: u64,
        ctx: &ExecutionContext,
    ) -> Result<ComposedInterval, Refusal> {
        self.publish_composed_interval(construction, evidence_rows, None, ctx)
    }

    /// [`Self::check_composed_interval_in`] using `record` instead of the shipped registry.
    ///
    /// The record is about one coordinate and one construction. A record for another coordinate
    /// or construction is refused. The registry still annotates calibration; `record` decides
    /// the record id and the nominal level the interval is built at.
    ///
    /// # Errors
    /// As [`Self::check_composed_interval_in`], and a coverage-record mismatch.
    pub fn check_composed_interval_for_record_in(
        &self,
        construction: &str,
        evidence_rows: u64,
        record: CoverageRecord,
        ctx: &ExecutionContext,
    ) -> Result<ComposedInterval, Refusal> {
        self.publish_composed_interval(construction, evidence_rows, Some(record), ctx)
    }

    fn publish_composed_interval(
        &self,
        construction: &str,
        evidence_rows: u64,
        supplied: Option<CoverageRecord>,
        ctx: &ExecutionContext,
    ) -> Result<ComposedInterval, Refusal> {
        // The route is the composed interval's (`propagation_chain.joint_law_composed_interval`) and its
        // not-measured-coordinate check (`propagation_chain.joint_law_composed_interval_check`); both own the
        // returned interval. Calibration annotates the slot below and never gates the return.
        let (scoped, interval) = enter_family(
            ctx,
            ProgramCell::JointLawComposedInterval,
            "antecedent.joint_law_propagation.PropagationClaim.check_composed_interval",
            composed_interval_question(&self.declared, construction, evidence_rows),
        )
        .map_err(|refusal| Refusal::one(publication_refusal(refusal)))?;
        let check = nested_family(Some(&scoped), ProgramCell::JointLawComposedIntervalCheck)
            .map_err(|refusal| Refusal::one(publication_refusal(refusal)))?;
        let reported = antecedent_core::numerical_admission::with_context(&scoped, || {
            self.composed_interval_unpublished(construction, evidence_rows, supplied)
        })?;
        let method = reported.construction.clone();
        interval.returned_interval(&method);
        check.returned_interval(&method);
        Ok(reported)
    }

    fn composed_interval_unpublished(
        &self,
        construction: &str,
        evidence_rows: u64,
        supplied: Option<CoverageRecord>,
    ) -> Result<ComposedInterval, Refusal> {
        let request =
            PropagationRequest { reading: RequestedReading::Interval, ..self.declared.clone() };
        let basis = self.composed_interval_basis(construction, evidence_rows)?;
        let coordinate_id = basis.functional.to_string();
        let record = if let Some(record) = supplied {
            Some(record)
        } else {
            match super::joint_law_composed_basis::resolve_for(
                "propagation_chain.joint_law_composed_interval_check",
                &basis,
            ) {
                super::joint_law_composed_basis::Resolution::NoRecord => None,
                super::joint_law_composed_basis::Resolution::NotAttesting { record_id, .. } => {
                    Some(CoverageRecord {
                        record_id,
                        coordinate_id,
                        construction: construction.to_owned(),
                        nominal_level: super::joint_law_composed_basis::COMPOSED_LEVEL,
                        measured: false,
                    })
                }
                super::joint_law_composed_basis::Resolution::Calibrated { record_id } => {
                    Some(CoverageRecord {
                        record_id,
                        coordinate_id,
                        construction: construction.to_owned(),
                        nominal_level: super::joint_law_composed_basis::COMPOSED_LEVEL,
                        measured: true,
                    })
                }
            }
        };
        let plan =
            antecedent_contract::check_composed_interval(&request, record.as_ref(), construction)
                .map_err(Refusal::one)?;
        let bounds = if construction == NORMAL_APPROXIMATION_CONSTRUCTION {
            let (Some(mean), Some(variance)) = (self.value("mean"), self.value("variance")) else {
                return Err(Refusal::invalid(
                    construction,
                    "the claim carries no mean and variance to build a normal approximation from; build the interval from the aligned draws",
                ));
            };
            let candidate = normal_interval_candidate(mean, variance, plan.nominal_level)
                .map_err(|e| {
                    Refusal::invalid(
                        &e.to_string(),
                        "the interval needs a finite mean, a non-negative variance and a level in (0, 1)",
                    )
                })?;
            Some((candidate.lower, candidate.upper))
        } else {
            None
        };
        let calibration = super::joint_law_composed_basis::slot_for(
            "propagation_chain.joint_law_composed_interval_check",
            &basis,
        );
        Ok(ComposedInterval {
            coordinate_id: plan.coordinate.id(),
            record_id: plan.record_id,
            calibration,
            construction: plan.construction,
            nominal_level: plan.nominal_level,
            label: plan.label,
            bounds,
            declared_evidence_rows: evidence_rows,
        })
    }

    /// Encode the sealed artifact.
    ///
    /// # Errors
    /// A bound exceeded or an encoding failure.
    pub fn export(&self) -> Result<Vec<u8>, Refusal> {
        self.artifact.export().map_err(Refusal::from)
    }

    /// An interval for the composed quantity without a named construction. Always
    /// refused: a component interval does not cover the composition.
    ///
    /// # Errors
    /// Always `uncertainty_representation_insufficient` with the stated remedy; ask
    /// for [`Self::check_composed_interval`] naming a construction.
    pub fn interval(&self) -> Result<(), Refusal> {
        self.closed(RequestedReading::Interval)
    }

    /// A posterior statement for the composed quantity. Always refused.
    ///
    /// # Errors
    /// Always `uncertainty_representation_insufficient` with the stated remedy.
    pub fn posterior(&self) -> Result<(), Refusal> {
        self.closed(RequestedReading::Posterior)
    }

    fn closed(&self, reading: RequestedReading) -> Result<(), Refusal> {
        let request = PropagationRequest { reading, ..self.declared.clone() };
        match check_propagation(&request) {
            Err(refusal) => Err(Refusal::one(refusal)),
            Ok(_) => Err(Refusal::invalid(
                reading.as_str(),
                "the interval and posterior readings of a composed quantity are closed",
            )),
        }
    }
}

/// A composed interval supported by a measured coverage record at its composed
/// coordinate. The record, not this value, carries the coverage evidence.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedInterval {
    coordinate_id: String,
    record_id: Option<String>,
    calibration: antecedent_io::contract_section::CalibrationSlotWire,
    construction: String,
    nominal_level: f64,
    label: &'static str,
    bounds: Option<(f64, f64)>,
    declared_evidence_rows: u64,
}

impl ComposedInterval {
    /// The evidence size the record was resolved at. It is the caller's
    /// declaration, not something the sealed claim authenticates: the support
    /// holds only as far as that declaration is true.
    #[must_use]
    pub fn declared_evidence_rows(&self) -> u64 {
        self.declared_evidence_rows
    }

    /// The composed coordinate the record was matched against.
    #[must_use]
    pub fn coordinate_id(&self) -> &str {
        &self.coordinate_id
    }

    /// The identity of the governing coverage record, when one matched.
    #[must_use]
    pub fn record_id(&self) -> Option<&str> {
        self.record_id.as_deref()
    }

    /// The calibration of this interval.
    #[deprecated(since = "3.1.0", note = "use measurement()")]
    #[must_use]
    pub const fn calibration(&self) -> &antecedent_io::contract_section::CalibrationSlotWire {
        &self.calibration
    }

    /// What the measurement records say about the products of the unit this ran under.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> crate::support::Measurement {
        crate::support::capability_measurement(
            crate::support::units_generated::PROPAGATION_CHAIN_JOINT_LAW_COMPOSED_INTERVAL_CHECK,
        )
    }

    /// The construction the interval is built with.
    #[must_use]
    pub fn construction(&self) -> &str {
        &self.construction
    }

    /// The nominal level, the record's.
    #[must_use]
    pub fn nominal_level(&self) -> f64 {
        self.nominal_level
    }

    /// The label of the result (`measured_interval`).
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.label
    }

    /// The interval ends, when the facade builds the construction from the
    /// claim's own mean and variance.
    #[must_use]
    pub fn bounds(&self) -> Option<(f64, f64)> {
        self.bounds
    }
}

// ------------------------------------------------------------- execution

/// The program family a propagation compiles to, and the entry its publication names: one
/// family per operation, reading and dependence the propagation rule admits.
fn propagation_cell(
    declared: &PropagationRequest,
    numbers: &PropagationRequestWire,
) -> (ProgramCell, &'static str) {
    use PropagationRequestWire as Wire;

    let spread = declared.reading == RequestedReading::Spread;
    let transported = declared.operation == PropagationOperation::TransportedComposition;
    match numbers {
        Wire::LinearCombination { .. } | Wire::AlignedLinearCombination { .. }
            if transported && spread =>
        {
            (
                ProgramCell::JointLawTransportedSpread,
                "antecedent.joint_law_propagation.propagate_transported_spread",
            )
        }
        Wire::LinearCombination { .. }
        | Wire::AlignedLinearCombination { .. }
        | Wire::AlignedFunctional { .. }
            if transported =>
        {
            (
                ProgramCell::JointLawTransported,
                "antecedent.joint_law_propagation.propagate_transported",
            )
        }
        Wire::LinearCombination { .. } if spread => (
            ProgramCell::JointLawLinearSpread,
            "antecedent.joint_law_propagation.propagate_linear_moments_spread",
        ),
        Wire::AlignedLinearCombination { .. } if spread => (
            ProgramCell::JointLawLinearSpread,
            "antecedent.joint_law_propagation.propagate_aligned_linear_spread",
        ),
        Wire::LinearCombination { .. } | Wire::AlignedLinearCombination { .. } => {
            (ProgramCell::JointLawLinearMoments, "antecedent.joint_law_propagation.propagate")
        }
        Wire::AlignedFunctional { .. } => (
            ProgramCell::JointLawAlignedFunctional,
            "antecedent.joint_law_propagation.propagate_aligned_functional",
        ),
        Wire::AlignedFunctionalSpread { .. } => (
            ProgramCell::JointLawFunctionalSpread,
            "antecedent.joint_law_propagation.propagate_spread",
        ),
        Wire::AlignedExceedance { .. } => (
            ProgramCell::JointLawExceedance,
            "antecedent.joint_law_propagation.propagate_composed_exceedance",
        ),
        Wire::MixtureExceedance { .. } => (
            ProgramCell::JointLawExceedance,
            "antecedent.joint_law_propagation.propagate_mixture_exceedance",
        ),
        Wire::Mixture { .. } => {
            (ProgramCell::JointLawMixture, "antecedent.joint_law_propagation.propagate_mixture")
        }
        Wire::FrechetEnvelope { .. } => (
            ProgramCell::JointLawDependenceEnvelope,
            "antecedent.joint_law_propagation.propagate_dependence_envelope",
        ),
        Wire::CorrelationRange { .. } | Wire::PooledCorrelationRange { .. } => (
            ProgramCell::JointLawDependenceEnvelope,
            "antecedent.joint_law_propagation.propagate_correlation_range",
        ),
    }
}

/// Check `declared` against the propagation rule, execute `numbers` and seal
/// the claim, through the compiled program of the propagation's family. Inside a lowered
/// dispatch the propagation is one step of the enclosing program and publishes under its
/// family's unit.
///
/// # Errors
/// A refusal of the rule (with its registered code and remedy), numbers that do
/// not fit the supported route, a failed computation, a release build's refusal of a family
/// whose unit is not supported, or cancellation.
pub fn propagate(
    declared: &PropagationRequest,
    numbers: PropagationRequestWire,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    if ctx.lowered_dispatch().is_some() {
        let (cell, _) = propagation_cell(declared, &numbers);
        let publication = nested_family(Some(ctx), cell)
            .map_err(|refusal| Refusal::one(publication_refusal(refusal)))?;
        let artifact = JointLawPropagationArtifactWire::seal(declared, numbers, ctx)?;
        return publication.finish(Ok(PropagationClaim { declared: declared.clone(), artifact }));
    }
    JointLawInputs::new(declared.clone(), numbers).compile(ctx)?.run(ctx)
}

/// A propagation declaration paired with the exact input bits its rule consumes.
/// Construction never evaluates a functional or seals a claim.
#[derive(Clone, Debug)]
pub struct JointLawInputs {
    declared: PropagationRequest,
    numbers: PropagationRequestWire,
}

impl JointLawInputs {
    /// Supply the low-level pair used by [`propagate`]. The kernel checks their agreement.
    #[must_use]
    pub fn new(declared: PropagationRequest, numbers: PropagationRequestWire) -> Self {
        Self { declared, numbers }
    }

    /// Retain the checked program without running the propagation kernel.
    ///
    /// # Errors
    /// The compiler's refusal, expressed as a joint-law stage refusal.
    pub fn compile(self, ctx: &ExecutionContext) -> Result<CompiledJointLawPropagation, Refusal> {
        compile_joint_law_propagation(self.declared, self.numbers, ctx)
            .map_err(|error| compiler_refusal(&error))
    }

    fn evaluate(self, ctx: &ExecutionContext) -> Result<PropagationClaim, Refusal> {
        propagate(&self.declared, self.numbers, ctx)
    }
}

impl CompiledJointLawPropagation {
    /// Execute with the same refusal vocabulary as [`propagate`].
    ///
    /// # Errors
    /// As [`propagate`].
    pub fn run(&self, ctx: &ExecutionContext) -> Result<PropagationClaim, Refusal> {
        self.execute(ctx).map_err(|error| match error {
            TerminalError::Kernel(refusal) => refusal,
            TerminalError::Refused(error) => compiler_refusal(&error),
        })
    }
}

compiled_terminal! {
    /// A compiled joint-law propagation: a declared composition checked against the
    /// propagation rule and its numbers sealed into a claim.
    #[derive(Clone, Debug)]
    CompiledJointLawPropagation {
        declared: PropagationRequest,
        numbers: PropagationRequestWire,
    }
}

/// Compile the propagation of `numbers` under the declared composition `declared`. The family
/// is the one the operation, reading and dependence select.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch, with the joint-law stage's code.
pub fn compile_joint_law_propagation(
    declared: PropagationRequest,
    numbers: PropagationRequestWire,
    ctx: &ExecutionContext,
) -> Result<CompiledJointLawPropagation, CausalError> {
    admit_compile(ctx)?;
    let (cell, _) = propagation_cell(&declared, &numbers);
    let question = propagation_question(&declared, &numbers);
    let lowered = lower(TerminalSpec {
        cell,
        plan_id: "joint_law.propagation.v1",
        functional: FunctionalKind::PropagatedChain,
        graph_class: "supplied_joint_law",
        question,
        evaluator: "joint_law_propagation_artifact::JointLawPropagationArtifactWire::seal",
        reading: Reading::Exact,
        role: EvidenceRole::ChainSource,
        composition: Composition::Single,
        decision: None,
        claim: None,
    })?;
    Ok(CompiledJointLawPropagation { lowered, declared, numbers })
}

impl CompiledJointLawPropagation {
    /// Check the composition, execute the numbers and seal the claim.
    ///
    /// # Errors
    /// As [`propagate`], the compiler's refusal kept as the joint-law stage's refusal.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<PropagationClaim, TerminalError<Refusal>> {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(
            JointLawPropagationArtifactWire::seal(&self.declared, self.numbers.clone(), &scoped)
                .map(|artifact| PropagationClaim { declared: self.declared.clone(), artifact })
                .map_err(|error| TerminalError::Kernel(Refusal::from(error))),
        )
    }
}

/// A compiler refusal of a joint-law program as the joint-law stage's refusal: a release
/// build's support refusal keeps the code of the support gate's refusal.
fn compiler_refusal(error: &CausalError) -> Refusal {
    let code = if let CausalError::Support { id, .. } = error {
        id.as_str()
    } else {
        antecedent_core::reason_code!("invalid_argument")
    };
    Refusal::one(
        ExternalRefusal::new(
            code,
            JOINT_LAW_STAGE,
            antecedent_core::reason_details::joint_law_propagation::PUBLICATION_NOT_SUPPORTED,
        )
        .with_offending(error.to_string()),
    )
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "Result::map_err passes the owned refusal to this adapter."
)]
pub(super) fn publication_refusal(refusal: antecedent_core::NotSupported) -> ExternalRefusal {
    ExternalRefusal::new(
        refusal.code(),
        JOINT_LAW_STAGE,
        antecedent_core::reason_details::joint_law_propagation::PUBLICATION_NOT_SUPPORTED,
    )
    .with_offending(refusal.to_string())
}

fn paired(x: &PropagationDraws, y: &PropagationDraws) -> Result<(), Refusal> {
    if x.values.len() == y.values.len() {
        Ok(())
    } else {
        Err(Refusal::invalid(
            &x.id,
            "aligned columns have one value per joint realization; the draw counts differ",
        ))
    }
}

/// `E[g(X, Y)]` of a closed value functional under the aligned joint law of
/// two inputs. A product or a nonlinear functional needs the aligned law; the
/// draws of independent or unrelated marginals are refused.
///
/// # Errors
/// As [`propagate`].
pub fn propagate_aligned_functional(
    operation: PropagationOperation,
    x: &PropagationDraws,
    y: &PropagationDraws,
    functional: ValueFunctional,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::aligned_functional(operation, x, y, functional)?.evaluate(ctx)
}

/// Mean and variance of `a X + b Y` from aligned draws (covariance from the
/// joint law).
///
/// # Errors
/// As [`propagate`].
pub fn propagate_aligned_linear(
    operation: PropagationOperation,
    coefficients: (f64, f64),
    x: &PropagationDraws,
    y: &PropagationDraws,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::aligned_linear(operation, coefficients, x, y)?.evaluate(ctx)
}

/// Mean and variance of `sum a_i X_i` from means and a covariance (the delta
/// method, exact for a linear map).
///
/// `covariance` is the row-major covariance including cross terms.
///
/// # Errors
/// As [`propagate`]; also a declared independence over a covariance with
/// nonzero cross terms.
pub fn propagate_linear_moments(
    operation: PropagationOperation,
    inputs: &[MomentInput],
    coefficients: &[f64],
    covariance: &[f64],
    dependence: &LinearDependence,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::linear_moments(operation, inputs, coefficients, covariance, dependence)?
        .evaluate(ctx)
}

/// The spread (a variance under the supported dependence route) of
/// `sum a_i X_i` from means and a covariance, labelled `uncalibrated_spread`.
/// The variance is what the route determines; it carries no coverage statement.
///
/// # Errors
/// As [`propagate_linear_moments`].
pub fn propagate_linear_moments_spread(
    operation: PropagationOperation,
    inputs: &[MomentInput],
    coefficients: &[f64],
    covariance: &[f64],
    dependence: &LinearDependence,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::linear_moments_spread(operation, inputs, coefficients, covariance, dependence)?
        .evaluate(ctx)
}

/// Mean and variance of a finite mixture with known weights, by the law of
/// total variance. The components need no joint law.
///
/// # Errors
/// As [`propagate`].
pub fn propagate_mixture(
    components: &[MixtureComponent],
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::mixture(components)?.evaluate(ctx)
}

/// The structural envelope of a functional of two unpaired marginals: the
/// extremes over every coupling (Fréchet-Hoeffding). Labelled
/// `structural_envelope`; never a point, an interval or a posterior.
///
/// # Errors
/// As [`propagate`]; also a value function whose mixed-difference sign is not
/// verified on the marginals' support.
pub fn propagate_dependence_envelope(
    operation: PropagationOperation,
    query: EnvelopeQueryWire,
    x: &PropagationDraws,
    y: &PropagationDraws,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::dependence_envelope(operation, query, x, y)?.evaluate(ctx)
}

/// Moment summaries and a coefficient pair for a declared correlation range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorrelationRangeSummary {
    /// Mean of `X`.
    pub x_mean: f64,
    /// Standard deviation of `X`.
    pub x_sd: f64,
    /// Mean of `Y`.
    pub y_mean: f64,
    /// Standard deviation of `Y`.
    pub y_sd: f64,
    /// Coefficient of `X`.
    pub a: f64,
    /// Coefficient of `Y`.
    pub b: f64,
}

/// Ranges of `E[XY]`, `Cov(X, Y)` and `Var(aX + bY)` over a declared
/// correlation range. Labelled `assumption_range`.
///
/// # Errors
/// As [`propagate`]; also a degenerate or out-of-range correlation range.
pub fn propagate_correlation_range(
    operation: PropagationOperation,
    x: (&str, &str),
    y: (&str, &str),
    summary: CorrelationRangeSummary,
    rho_lo: f64,
    rho_hi: f64,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::correlation_range(operation, x, y, summary, rho_lo, rho_hi)?.evaluate(ctx)
}

// ------------------------------------------------------- spread readings

/// The spread of `g(X, Y)` under the aligned joint law of two inputs: the
/// mean, the variance of the composed rows and the Monte Carlo standard error
/// of the mean, labelled `uncalibrated_spread`. It carries no coverage
/// statement; an interval needs [`PropagationClaim::check_composed_interval`].
///
/// # Errors
/// As [`propagate_aligned_functional`].
pub fn propagate_spread(
    operation: PropagationOperation,
    x: &PropagationDraws,
    y: &PropagationDraws,
    functional: ValueFunctional,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::spread(operation, x, y, functional)?.evaluate(ctx)
}

/// The spread (variance and covariance) of `a X + b Y` from aligned draws,
/// labelled `uncalibrated_spread`.
///
/// # Errors
/// As [`propagate_aligned_linear`].
pub fn propagate_aligned_linear_spread(
    operation: PropagationOperation,
    coefficients: (f64, f64),
    x: &PropagationDraws,
    y: &PropagationDraws,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::aligned_linear_spread(operation, coefficients, x, y)?.evaluate(ctx)
}

fn aligned_declared(
    operation: PropagationOperation,
    x: &PropagationDraws,
    y: &PropagationDraws,
    reading: RequestedReading,
) -> PropagationRequest {
    PropagationRequest {
        operation,
        inputs: vec![x.input(), y.input()],
        dependence: PropagationDependence::AlignedJointLaw,
        reading,
    }
}

/// The threshold, probability cutoff and Monte Carlo band level of an
/// exceedance decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExceedanceQuery {
    /// The composed value the probability is of exceeding.
    pub threshold: f64,
    /// The probability cutoff the verdict compares against, in `(0, 1)`.
    pub cutoff: f64,
    /// The level of the Monte Carlo band, in `(0, 1)`.
    pub band_level: f64,
}

/// `P(g(X, Y) > threshold)` from aligned draws with its Monte Carlo band and
/// the verdict (`act`, `withhold` or `unresolved`) against the cutoff, labelled
/// `uncalibrated_spread`. The verdict is about the Monte Carlo error of the
/// stated probability only; it says nothing about the law's calibration.
///
/// # Errors
/// As [`propagate_aligned_functional`]; also a cutoff or band level outside
/// `(0, 1)` or a non-finite threshold.
pub fn propagate_composed_exceedance(
    operation: PropagationOperation,
    x: &PropagationDraws,
    y: &PropagationDraws,
    functional: ValueFunctional,
    query: ExceedanceQuery,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::composed_exceedance(operation, x, y, functional, query)?.evaluate(ctx)
}

/// A component of a finite mixture given as draws, with its known weight.
#[derive(Clone, Debug, PartialEq)]
pub struct MixtureDraws {
    /// Component identity.
    pub id: String,
    /// Identity of the evidence the component rests on.
    pub evidence_id: String,
    /// The component's known weight.
    pub weight: f64,
    /// The component's draws.
    pub draws: Vec<f64>,
}

/// `P(X > threshold)` of a finite mixture of draw sets with known weights, with
/// a Monte Carlo standard error that treats each component's draws as
/// independently produced, labelled `uncalibrated_spread`. The components need
/// no joint law and are never paired.
///
/// # Errors
/// As [`propagate`]; also weights that are not a probability vector or an empty
/// or non-finite component.
pub fn propagate_mixture_exceedance(
    components: &[MixtureDraws],
    threshold: f64,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::mixture_exceedance(components, threshold)?.evaluate(ctx)
}

// ------------------------------------------------- transported uncertainty

/// The spread of a transported claim from its three pieces (source sampling,
/// target sampling, transport functional) and their covariance, labelled
/// `uncalibrated_spread`.
///
/// `pieces` carry their roles (`InputRole::SourceSampling`,
/// `InputRole::TargetSampling`, `InputRole::TransportFunctional`); the rule
/// refuses a spread whose pieces are incomplete, and a declared independence of
/// the pieces, because the pieces are dependent when evidence is shared.
/// `covariance_id` names the declaration or the shared evidence that supplies
/// the covariance.
///
/// # Errors
/// As [`propagate_linear_moments`], plus the transported-composition refusals
/// (`joint_law_propagation.transport_pieces_incomplete`,
/// `joint_law_propagation.transported_dependence_required`).
pub fn propagate_transported_spread(
    pieces: &[MomentInput],
    coefficients: &[f64],
    covariance: &[f64],
    covariance_id: &str,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::transported_spread(pieces, coefficients, covariance, covariance_id)?
        .evaluate(ctx)
}

/// The spread of a transported claim from the aligned draws of its three
/// pieces: the rows must share one alignment identity (columns of one joint
/// law). The covariance is the population covariance of the aligned rows, and
/// its declaration names the alignment identity, so a refusal for a mismatched
/// or unpaired piece comes from the rule before any number is formed.
///
/// `coefficients` weight (source sampling, target sampling, transport
/// functional) in that order.
///
/// # Errors
/// As [`propagate_transported_spread`]; also `joint_law_required` when the
/// pieces' alignment identities differ or a piece has no aligned draws.
pub fn propagate_transported_spread_aligned(
    source_sampling: &PropagationDraws,
    target_sampling: &PropagationDraws,
    transport_functional: &PropagationDraws,
    coefficients: [f64; 3],
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    JointLawInputs::transported_spread_aligned(
        source_sampling,
        target_sampling,
        transport_functional,
        coefficients,
    )?
    .evaluate(ctx)
}

impl JointLawInputs {
    /// Bind the inputs of [`propagate_aligned_functional`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_aligned_functional`] for invalid declarations and input shapes.
    pub fn aligned_functional(
        operation: PropagationOperation,
        x: &PropagationDraws,
        y: &PropagationDraws,
        functional: ValueFunctional,
    ) -> Result<Self, Refusal> {
        let declared = PropagationRequest {
            operation,
            inputs: vec![x.input(), y.input()],
            dependence: PropagationDependence::AlignedJointLaw,
            reading: RequestedReading::Point,
        };
        check_propagation(&declared).map_err(Refusal::one)?;
        paired(x, y)?;
        Ok(Self::new(
            declared,
            PropagationRequestWire::AlignedFunctional {
                functional: functional.as_str().to_owned(),
                x: float_bits(&x.values),
                y: float_bits(&y.values),
            },
        ))
    }

    /// Bind the inputs of [`propagate_aligned_linear`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_aligned_linear`] for invalid declarations and input shapes.
    pub fn aligned_linear(
        operation: PropagationOperation,
        coefficients: (f64, f64),
        x: &PropagationDraws,
        y: &PropagationDraws,
    ) -> Result<Self, Refusal> {
        let declared = PropagationRequest {
            operation,
            inputs: vec![x.input(), y.input()],
            dependence: PropagationDependence::AlignedJointLaw,
            reading: RequestedReading::Point,
        };
        check_propagation(&declared).map_err(Refusal::one)?;
        paired(x, y)?;
        Ok(Self::new(
            declared,
            PropagationRequestWire::AlignedLinearCombination {
                a: coefficients.0.to_bits(),
                b: coefficients.1.to_bits(),
                x: float_bits(&x.values),
                y: float_bits(&y.values),
            },
        ))
    }

    /// Bind the inputs of [`propagate_linear_moments`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_linear_moments`] for invalid declarations and input shapes.
    pub fn linear_moments(
        operation: PropagationOperation,
        inputs: &[MomentInput],
        coefficients: &[f64],
        covariance: &[f64],
        dependence: &LinearDependence,
    ) -> Result<Self, Refusal> {
        Self::linear_moments_reading(
            RequestedReading::Point,
            operation,
            inputs,
            coefficients,
            covariance,
            dependence,
        )
    }

    /// Bind the inputs of [`propagate_linear_moments_spread`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_linear_moments_spread`] for invalid declarations and input shapes.
    pub fn linear_moments_spread(
        operation: PropagationOperation,
        inputs: &[MomentInput],
        coefficients: &[f64],
        covariance: &[f64],
        dependence: &LinearDependence,
    ) -> Result<Self, Refusal> {
        Self::linear_moments_reading(
            RequestedReading::Spread,
            operation,
            inputs,
            coefficients,
            covariance,
            dependence,
        )
    }

    fn linear_moments_reading(
        reading: RequestedReading,
        operation: PropagationOperation,
        inputs: &[MomentInput],
        coefficients: &[f64],
        covariance: &[f64],
        dependence: &LinearDependence,
    ) -> Result<Self, Refusal> {
        let k = inputs.len();
        if coefficients.len() != k || covariance.len() != k * k {
            return Err(Refusal::invalid(
                operation.as_str(),
                "give one coefficient per input and a k by k covariance",
            ));
        }
        if matches!(dependence, LinearDependence::DeclaredIndependent) {
            let cross = (0..k).any(|i| (0..k).any(|j| i != j && covariance[i * k + j] != 0.0));
            if cross {
                return Err(Refusal::invalid(
                    "covariance",
                    "the covariance has cross terms but the inputs are declared independent; declare the covariance",
                ));
            }
        }
        let declared = PropagationRequest {
            operation,
            inputs: inputs
                .iter()
                .map(|m| PropagationInput {
                    id: m.id.clone(),
                    evidence_id: m.evidence_id.clone(),
                    role: m.role,
                    alignment: InputAlignment::MomentsOnly,
                })
                .collect(),
            dependence: match dependence {
                LinearDependence::DeclaredIndependent => PropagationDependence::DeclaredIndependent,
                LinearDependence::Covariance { id } => {
                    PropagationDependence::Covariance { id: id.clone() }
                }
            },
            reading,
        };
        let means: Vec<f64> = inputs.iter().map(|m| m.mean).collect();
        Ok(Self::new(
            declared,
            PropagationRequestWire::LinearCombination {
                coefficients: float_bits(coefficients),
                means: float_bits(&means),
                covariance: float_bits(covariance),
            },
        ))
    }

    /// Bind the inputs of [`propagate_mixture`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_mixture`] for invalid declarations and input shapes.
    pub fn mixture(components: &[MixtureComponent]) -> Result<Self, Refusal> {
        let declared = PropagationRequest {
            operation: PropagationOperation::Mixture,
            inputs: components
                .iter()
                .map(|c| PropagationInput {
                    id: c.id.clone(),
                    evidence_id: c.evidence_id.clone(),
                    role: InputRole::Estimate,
                    alignment: InputAlignment::MomentsOnly,
                })
                .collect(),
            dependence: PropagationDependence::KnownWeights,
            reading: RequestedReading::Point,
        };
        let weights: Vec<f64> = components.iter().map(|c| c.weight).collect();
        let means: Vec<f64> = components.iter().map(|c| c.mean).collect();
        let variances: Vec<f64> = components.iter().map(|c| c.variance).collect();
        Ok(Self::new(
            declared,
            PropagationRequestWire::Mixture {
                weights: float_bits(&weights),
                means: float_bits(&means),
                variances: float_bits(&variances),
            },
        ))
    }

    /// Bind the inputs of [`propagate_dependence_envelope`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_dependence_envelope`] for invalid declarations and input shapes.
    pub fn dependence_envelope(
        operation: PropagationOperation,
        query: EnvelopeQueryWire,
        x: &PropagationDraws,
        y: &PropagationDraws,
    ) -> Result<Self, Refusal> {
        let declared = PropagationRequest {
            operation,
            inputs: vec![x.input(), y.input()],
            dependence: PropagationDependence::MarginalsOnly,
            reading: RequestedReading::Envelope,
        };
        Ok(Self::new(
            declared,
            PropagationRequestWire::FrechetEnvelope {
                query,
                x: MarginalWire::from_draws(&x.values),
                y: MarginalWire::from_draws(&y.values),
            },
        ))
    }

    /// Bind the inputs of [`propagate_correlation_range`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_correlation_range`] for invalid declarations and input shapes.
    pub fn correlation_range(
        operation: PropagationOperation,
        x: (&str, &str),
        y: (&str, &str),
        summary: CorrelationRangeSummary,
        rho_lo: f64,
        rho_hi: f64,
    ) -> Result<Self, Refusal> {
        let input = |(id, evidence): (&str, &str)| PropagationInput {
            id: id.to_owned(),
            evidence_id: evidence.to_owned(),
            role: InputRole::Estimate,
            alignment: InputAlignment::MomentsOnly,
        };
        let declared = PropagationRequest {
            operation,
            inputs: vec![input(x), input(y)],
            dependence: PropagationDependence::CorrelationRange { rho_lo, rho_hi },
            reading: RequestedReading::Envelope,
        };
        Ok(Self::new(
            declared,
            PropagationRequestWire::CorrelationRange {
                x_mean: summary.x_mean.to_bits(),
                x_sd: summary.x_sd.to_bits(),
                y_mean: summary.y_mean.to_bits(),
                y_sd: summary.y_sd.to_bits(),
                a: summary.a.to_bits(),
                b: summary.b.to_bits(),
            },
        ))
    }

    /// Bind the inputs of [`propagate_spread`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_spread`] for invalid declarations and input shapes.
    pub fn spread(
        operation: PropagationOperation,
        x: &PropagationDraws,
        y: &PropagationDraws,
        functional: ValueFunctional,
    ) -> Result<Self, Refusal> {
        let declared = aligned_declared(operation, x, y, RequestedReading::Spread);
        check_propagation(&declared).map_err(Refusal::one)?;
        paired(x, y)?;
        Ok(Self::new(
            declared,
            PropagationRequestWire::AlignedFunctionalSpread {
                functional: functional.as_str().to_owned(),
                x: float_bits(&x.values),
                y: float_bits(&y.values),
            },
        ))
    }

    /// Bind the inputs of [`propagate_aligned_linear_spread`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_aligned_linear_spread`] for invalid declarations and input shapes.
    pub fn aligned_linear_spread(
        operation: PropagationOperation,
        coefficients: (f64, f64),
        x: &PropagationDraws,
        y: &PropagationDraws,
    ) -> Result<Self, Refusal> {
        let declared = aligned_declared(operation, x, y, RequestedReading::Spread);
        check_propagation(&declared).map_err(Refusal::one)?;
        paired(x, y)?;
        Ok(Self::new(
            declared,
            PropagationRequestWire::AlignedLinearCombination {
                a: coefficients.0.to_bits(),
                b: coefficients.1.to_bits(),
                x: float_bits(&x.values),
                y: float_bits(&y.values),
            },
        ))
    }

    /// Bind the inputs of [`propagate_composed_exceedance`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_composed_exceedance`] for invalid declarations and input shapes.
    pub fn composed_exceedance(
        operation: PropagationOperation,
        x: &PropagationDraws,
        y: &PropagationDraws,
        functional: ValueFunctional,
        query: ExceedanceQuery,
    ) -> Result<Self, Refusal> {
        let declared = aligned_declared(operation, x, y, RequestedReading::Spread);
        check_propagation(&declared).map_err(Refusal::one)?;
        paired(x, y)?;
        Ok(Self::new(
            declared,
            PropagationRequestWire::AlignedExceedance {
                functional: functional.as_str().to_owned(),
                x: float_bits(&x.values),
                y: float_bits(&y.values),
                threshold: query.threshold.to_bits(),
                cutoff: query.cutoff.to_bits(),
                band_level: query.band_level.to_bits(),
            },
        ))
    }

    /// Bind the inputs of [`propagate_mixture_exceedance`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_mixture_exceedance`] for invalid declarations and input shapes.
    pub fn mixture_exceedance(
        components: &[MixtureDraws],
        threshold: f64,
    ) -> Result<Self, Refusal> {
        let declared = PropagationRequest {
            operation: PropagationOperation::Mixture,
            inputs: components
                .iter()
                .map(|c| PropagationInput {
                    id: c.id.clone(),
                    evidence_id: c.evidence_id.clone(),
                    role: InputRole::Estimate,
                    alignment: InputAlignment::MomentsOnly,
                })
                .collect(),
            dependence: PropagationDependence::KnownWeights,
            reading: RequestedReading::Spread,
        };
        let weights: Vec<f64> = components.iter().map(|c| c.weight).collect();
        Ok(Self::new(
            declared,
            PropagationRequestWire::MixtureExceedance {
                weights: float_bits(&weights),
                components: components.iter().map(|c| float_bits(&c.draws)).collect(),
                threshold: threshold.to_bits(),
            },
        ))
    }

    /// Bind the inputs of [`propagate_transported_spread`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_transported_spread`] for invalid declarations and input shapes.
    pub fn transported_spread(
        pieces: &[MomentInput],
        coefficients: &[f64],
        covariance: &[f64],
        covariance_id: &str,
    ) -> Result<Self, Refusal> {
        Self::linear_moments_reading(
            RequestedReading::Spread,
            PropagationOperation::TransportedComposition,
            pieces,
            coefficients,
            covariance,
            &LinearDependence::Covariance { id: covariance_id.to_owned() },
        )
    }

    /// Bind the inputs of [`propagate_transported_spread_aligned`] for repeated execution.
    ///
    /// # Errors
    /// As [`propagate_transported_spread_aligned`] for invalid declarations and input shapes.
    pub fn transported_spread_aligned(
        source_sampling: &PropagationDraws,
        target_sampling: &PropagationDraws,
        transport_functional: &PropagationDraws,
        coefficients: [f64; 3],
    ) -> Result<Self, Refusal> {
        let pieces = [
            source_sampling.clone().with_role(InputRole::SourceSampling),
            target_sampling.clone().with_role(InputRole::TargetSampling),
            transport_functional.clone().with_role(InputRole::TransportFunctional),
        ];
        let declared = PropagationRequest {
            operation: PropagationOperation::TransportedComposition,
            inputs: pieces.iter().map(PropagationDraws::input).collect(),
            dependence: PropagationDependence::AlignedJointLaw,
            reading: RequestedReading::Spread,
        };
        let plan = check_propagation(&declared).map_err(Refusal::one)?;
        let n = pieces[0].values.len();
        if pieces.iter().any(|p| p.values.len() != n) {
            return Err(Refusal::invalid(
                &pieces[0].id,
                "aligned columns have one value per joint realization; the draw counts differ",
            ));
        }
        if n < 2 || pieces.iter().any(|p| p.values.iter().any(|v| !v.is_finite())) {
            return Err(Refusal::invalid(
                &pieces[0].id,
                "a spread needs at least two finite aligned rows",
            ));
        }
        let nf = n as f64;
        let means: Vec<f64> = pieces.iter().map(|p| p.values.iter().sum::<f64>() / nf).collect();
        let mut covariance = vec![0.0; 9];
        for i in 0..3 {
            for j in i..3 {
                let total: f64 = pieces[i]
                    .values
                    .iter()
                    .zip(&pieces[j].values)
                    .map(|(a, b)| (a - means[i]) * (b - means[j]))
                    .sum();
                covariance[i * 3 + j] = total / nf;
                covariance[j * 3 + i] = total / nf;
            }
        }
        let alignment = plan.alignment_id.unwrap_or_default();
        let moment_inputs: Vec<MomentInput> = pieces
            .iter()
            .zip(&means)
            .map(|(p, mean)| MomentInput {
                id: p.id.clone(),
                evidence_id: p.evidence_id.clone(),
                role: p.role,
                mean: *mean,
            })
            .collect();
        Self::linear_moments_reading(
            RequestedReading::Spread,
            PropagationOperation::TransportedComposition,
            &moment_inputs,
            &coefficients,
            &covariance,
            &LinearDependence::Covariance { id: format!("aligned_draw_covariance:{alignment}") },
        )
    }
}

/// Rebuild a claim from a sealed artifact for a further reading (the interval
/// check). The artifact is verified and replayed first (a consumer re-derives,
/// it does not trust), so an edited artifact is refused.
///
/// # Errors
/// As [`consume_joint_law_propagation_artifact`].
pub fn claim_from_artifact(
    bytes: &[u8],
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<PropagationClaim, Refusal> {
    let wire = JointLawPropagationArtifactWire::decode_in(bytes, ctx)?;
    wire.consume(expected_identity, ctx)?;
    let malformed =
        |what: &str| Refusal::invalid(what, "supply an intact joint_law_propagation_v1 artifact");
    let operation = PropagationOperation::from_name(&wire.rule.operation)
        .ok_or_else(|| malformed("operation"))?;
    let reading =
        RequestedReading::from_name(&wire.rule.reading).ok_or_else(|| malformed("reading"))?;
    let dependence = match wire.rule.dependence.as_str() {
        "unknown" => PropagationDependence::Unknown,
        "declared_independent" => PropagationDependence::DeclaredIndependent,
        "covariance" => PropagationDependence::Covariance {
            id: wire.rule.covariance_id.clone().ok_or_else(|| malformed("covariance id"))?,
        },
        "aligned_joint_law" => PropagationDependence::AlignedJointLaw,
        "known_weights" => PropagationDependence::KnownWeights,
        "correlation_range" => {
            let (Some(lo), Some(hi)) = (wire.rule.rho_lo, wire.rule.rho_hi) else {
                return Err(malformed("correlation range"));
            };
            PropagationDependence::CorrelationRange {
                rho_lo: f64::from_bits(lo),
                rho_hi: f64::from_bits(hi),
            }
        }
        "marginals_only" => PropagationDependence::MarginalsOnly,
        _ => return Err(malformed("dependence")),
    };
    let mut inputs = Vec::with_capacity(wire.inputs.len());
    for input in &wire.inputs {
        let alignment = match (input.alignment.as_str(), &input.alignment_id) {
            ("aligned", Some(id)) => InputAlignment::Aligned { alignment_id: id.clone() },
            ("independent_marginals", None) => InputAlignment::IndependentMarginals,
            ("moments_only", None) => InputAlignment::MomentsOnly,
            _ => return Err(malformed("input alignment")),
        };
        inputs.push(PropagationInput {
            id: input.input_id.clone(),
            evidence_id: input.evidence_id.clone(),
            role: InputRole::from_name(&input.role).ok_or_else(|| malformed("input role"))?,
            alignment,
        });
    }
    let declared = PropagationRequest { operation, inputs, dependence, reading };
    Ok(PropagationClaim { declared, artifact: wire })
}

/// Verify a sealed artifact and replay it to identical result bits.
///
/// `expected_identity`, when given, is the identity the caller retained
/// independently of the artifact.
///
/// # Errors
/// A malformed or edited artifact, a retained identity that differs, a result
/// that does not replay, or a stored declaration the rule no longer supports.
pub fn consume_joint_law_propagation_artifact(
    bytes: &[u8],
    expected_identity: Option<&str>,
    ctx: &ExecutionContext,
) -> Result<ConsumedJointLawPropagation, Refusal> {
    let wire = JointLawPropagationArtifactWire::decode_in(bytes, ctx)?;
    wire.consume(expected_identity, ctx).map_err(Refusal::from)
}

/// The question of a computation over an artifact's draws: the artifact's scientific
/// identity and draw count, then the `extra` named inputs.
fn draws_question(
    tag: &str,
    artifact: &DistributionArtifact,
    extra: &[(&str, &dyn Canonical)],
) -> [u8; 32] {
    draws_identity_question(tag, &artifact.metadata().identity, artifact.n_draws(), extra)
}

fn draws_identity_question(
    tag: &str,
    identity: &antecedent_io::distribution_artifact::DistributionIdentity,
    n_draws: usize,
    extra: &[(&str, &dyn Canonical)],
) -> [u8; 32] {
    let mut d = Declaration::new(tag);
    d.field("identity", &Wire(identity)).field("draws", &n_draws);
    for (name, value) in extra {
        d.field(name, *value);
    }
    d.finish()
}

/// Bytes, written as length-prefixed content.
struct Bytes<'a>(&'a [u8]);

impl Canonical for Bytes<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        out.bytes(self.0);
    }
}

/// The question of a consumption of an artifact's bytes under the consumer's own identity.
fn bytes_question(
    tag: &str,
    bytes: &[u8],
    expected: &antecedent_io::distribution_artifact::DistributionIdentity,
) -> [u8; 32] {
    let mut d = Declaration::new(tag);
    d.field("bytes", &Bytes(bytes)).field("expected", &Wire(expected));
    d.finish()
}

/// A declared composition: the operation, each input, the dependence and the reading.
struct DeclaredIdentity<'a>(&'a PropagationRequest);

impl Canonical for DeclaredIdentity<'_> {
    fn encode(&self, out: &mut antecedent_core::CanonicalWriter) {
        let request = self.0;
        out.text(request.operation.as_str()).word(request.inputs.len() as u64);
        for input in &request.inputs {
            out.text(&input.id).text(&input.evidence_id).text(input.role.as_str());
            match &input.alignment {
                InputAlignment::Aligned { alignment_id } => {
                    out.text("aligned").text(alignment_id);
                }
                InputAlignment::IndependentMarginals => {
                    out.text("independent_marginals");
                }
                InputAlignment::MomentsOnly => {
                    out.text("moments_only");
                }
            }
        }
        match &request.dependence {
            PropagationDependence::Unknown => {
                out.text("unknown");
            }
            PropagationDependence::DeclaredIndependent => {
                out.text("declared_independent");
            }
            PropagationDependence::Covariance { id } => {
                out.text("covariance").text(id);
            }
            PropagationDependence::AlignedJointLaw => {
                out.text("aligned_joint_law");
            }
            PropagationDependence::KnownWeights => {
                out.text("known_weights");
            }
            PropagationDependence::CorrelationRange { rho_lo, rho_hi } => {
                out.text("correlation_range").real(*rho_lo).real(*rho_hi);
            }
            PropagationDependence::MarginalsOnly => {
                out.text("marginals_only");
            }
        }
        out.text(request.reading.as_str());
    }
}

/// The question of a composed-interval check.
fn composed_interval_question(
    declared: &PropagationRequest,
    construction: &str,
    evidence_rows: u64,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.joint_law_propagation.check_composed_interval.v2");
    d.field("declared", &DeclaredIdentity(declared))
        .field("construction", construction)
        .field("evidence_rows", &evidence_rows);
    d.finish()
}

/// The question of a propagation: the declared composition and the numbers (bit patterns) it
/// is computed from.
fn propagation_question(
    declared: &PropagationRequest,
    numbers: &PropagationRequestWire,
) -> [u8; 32] {
    let mut d = Declaration::new("antecedent.joint_law.propagation.v2");
    d.field("declared", &DeclaredIdentity(declared)).field("numbers", &Wire(numbers));
    d.finish()
}

#[cfg(test)]
mod question_tests {
    use super::*;
    use antecedent_io::distribution_artifact::DistributionIdentity;

    fn identity(source: &str) -> DistributionIdentity {
        DistributionIdentity {
            semantic:
                antecedent_io::quantity_wire::DistributionMeaningWire::CausalFunctionalPosterior,
            quantities: Vec::new(),
            alignment: DrawAlignment::Joint,
            source_id: source.into(),
            provider_id: "p".into(),
            rng_id: "r".into(),
            snapshot_id: "s".into(),
            causal_contract_id: "c".into(),
        }
    }

    fn declared(rho: f64) -> PropagationRequest {
        PropagationRequest {
            operation: PropagationOperation::Sum,
            inputs: vec![PropagationInput {
                id: "x".into(),
                evidence_id: "e".into(),
                role: InputRole::Estimate,
                alignment: InputAlignment::MomentsOnly,
            }],
            dependence: PropagationDependence::CorrelationRange { rho_lo: 0.0, rho_hi: rho },
            reading: RequestedReading::Point,
        }
    }

    #[test]
    fn the_draw_questions_bind_identity_count_and_inputs() {
        let tag = "antecedent.aligned_draw_moments.v2";
        let question = |source: &str, n: usize, column: usize, threshold: f64| {
            draws_identity_question(
                tag,
                &identity(source),
                n,
                &[("column", &column), ("threshold", &threshold)],
            )
        };
        let base = question("a", 10, 0, 1.0);
        assert_eq!(base, question("a", 10, 0, 1.0));
        assert_ne!(base, question("b", 10, 0, 1.0));
        assert_ne!(base, question("a", 11, 0, 1.0));
        assert_ne!(base, question("a", 10, 1, 1.0));
        assert_ne!(base, question("a", 10, 0, 1.5));
    }

    #[test]
    fn the_byte_question_binds_bytes_and_identity() {
        let tag = "antecedent.loaded_joint_moments.v2";
        let base = bytes_question(tag, &[1, 2, 3], &identity("a"));
        assert_eq!(base, bytes_question(tag, &[1, 2, 3], &identity("a")));
        assert_ne!(base, bytes_question(tag, &[1, 2, 4], &identity("a")));
        assert_ne!(base, bytes_question(tag, &[1, 2, 3], &identity("b")));
    }

    #[test]
    fn the_composition_questions_bind_the_declaration() {
        let interval = |rho: f64, construction: &str, rows: u64| {
            composed_interval_question(&declared(rho), construction, rows)
        };
        let base = interval(0.5, "normal", 10);
        assert_eq!(base, interval(0.5, "normal", 10));
        assert_ne!(base, interval(0.6, "normal", 10));
        assert_ne!(base, interval(0.5, "bootstrap", 10));
        assert_ne!(base, interval(0.5, "normal", 11));
        let numbers = |mean: f64| PropagationRequestWire::LinearCombination {
            coefficients: vec![1.0_f64.to_bits()],
            means: vec![mean.to_bits()],
            covariance: vec![1.0_f64.to_bits()],
        };
        let propagation =
            |rho: f64, mean: f64| propagation_question(&declared(rho), &numbers(mean));
        assert_eq!(propagation(0.5, 1.0), propagation(0.5, 1.0));
        assert_ne!(propagation(0.5, 1.0), propagation(0.6, 1.0));
        assert_ne!(propagation(0.5, 1.0), propagation(0.5, 2.0));
    }
    #[test]
    fn fa7_declared_inputs_keep_evidence_role_alignment_and_order() {
        let cases = [
            vec![
                ("x", "e1", InputRole::SourceSampling, "a"),
                ("y", "e2", InputRole::TargetSampling, "a"),
            ],
            vec![
                ("y", "e2", InputRole::TargetSampling, "a"),
                ("x", "e1", InputRole::SourceSampling, "a"),
            ],
            vec![
                ("x", "e2", InputRole::SourceSampling, "a"),
                ("y", "e1", InputRole::TargetSampling, "a"),
            ],
            vec![
                ("x", "e1", InputRole::TargetSampling, "a"),
                ("y", "e2", InputRole::SourceSampling, "a"),
            ],
            vec![
                ("x", "e1", InputRole::SourceSampling, "b"),
                ("y", "e2", InputRole::TargetSampling, "a"),
            ],
            vec![
                ("x", "e1", InputRole::SourceSampling, "a"),
                ("x", "e1", InputRole::SourceSampling, "a"),
            ],
        ];
        let digest = |rows: &Vec<(&str, &str, InputRole, &str)>| {
            let mut r = declared(0.5);
            r.inputs = rows
                .iter()
                .map(|(id, evidence, role, alignment)| PropagationInput {
                    id: (*id).into(),
                    evidence_id: (*evidence).into(),
                    role: *role,
                    alignment: InputAlignment::Aligned { alignment_id: (*alignment).into() },
                })
                .collect();
            composed_interval_question(&r, "normal", 10)
        };
        for a in &cases {
            for b in &cases {
                assert_eq!(a == b, digest(a) == digest(b));
            }
        }
        let a = declared(0.5);
        let mut b = a.clone();
        b.inputs[0].alignment = InputAlignment::IndependentMarginals;
        assert_ne!(
            composed_interval_question(&a, "normal", 10),
            composed_interval_question(&b, "normal", 10)
        );
    }
}
