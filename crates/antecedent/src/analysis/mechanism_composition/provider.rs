//! A verified provider-supplied conditional law as a mechanism of a composed model.
//!
//! [`StudyBuilder::provider_composition`] composes linear-Gaussian mechanisms with one or more
//! [`VerifiedProviderLaw`] values into one executable model. The model runs through the
//! compiled path: every linear mechanism is a closed-form slot, and every provider law is a
//! dynamic slot running the provider's executor under its declaration.
//!
//! # What a provider law is here
//!
//! * A law runs only when its trust is exact-request verification by a library run of this
//!   declaration, and only for the provider object, version, snapshot and request the
//!   composition names ([`ProviderLawInput::expected_identity`]). The composed plan records the
//!   declaration digest and the receipt digest of every law, so the plan identity changes when
//!   either changes and not otherwise.
//! * Only the operations the declaration lists are called, under observation and under an
//!   intervention. An operation the declaration omits is a typed refusal that names the law and
//!   the operation; no operation is built from another one.
//! * The parents of a law are read in the order the declaration states, whatever order the
//!   model gathers them in. A parent value outside its declared domain, a produced value outside
//!   the declared output support and an observed value outside it are typed refusals.
//! * A counterfactual through a law needs its declared disturbance coupling and the operations
//!   that coupling needs.
//! * Provider calls are admitted against the execution context: the number of evaluations
//!   against its composition work limit and the buffers against its memory limit, and
//!   cancellation is polled before every call.
//!
//! # What a provider law is not
//!
//! An executed law exposes no parameters. A declared parameter law, a joint or cross-parameter
//! dependence and shared latent causes are therefore refused rather than ignored, and the
//! interval of a contrast ([`PreparedProviderComposition::interval_in`]) is model-based: the
//! central interval of the law of the contrast, taking each law as the law of its quantity and
//! representing no estimation uncertainty of the laws' parameters; the simulation error of its
//! quantiles is reported apart. The closed form a law was verified against is
//! available as
//! [`PreparedProviderComposition::closed_form`], and rebuilding the composition from closed
//! forms alone is refused, because a closed-form composition carries no provider identity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    reason = "row and level counts are far below 2^53 and are converted only for statistics"
)]

use std::sync::Arc;

use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, DisturbanceCoupling, ExternalCapability, ExternalRefusal,
    ExternalTrustState, MechanismCompositionDeclaration, MechanismCompositionPlan,
    MechanismDeclaration, MechanismOriginKind, ProviderObjectIdentity, TransportAdmission,
    capability_from_name, capability_name, check_mechanism_composition,
};
use antecedent_core::execution::{AdmissionError, AdmissionLease};
use antecedent_core::{
    CancellationToken, CanonicalWriter, CausalRng, ExecutionContext, IntervalMethod, Intervention,
    SemanticDigest, StreamDomain, Value, VariableId,
};
use antecedent_design::operation_vocabulary::{capability_of, operation_of};
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_model::compose::{Domain, MeanContrast, MechanismForm, SampleTable};
use antecedent_model::provider_law::ProviderLawMechanism;
use antecedent_model::{
    CompiledCausalModel, CompiledMechanismStore, DeclaredRegionKind, DynamicMechanism,
    DynamicNoiseMeaning, InterventionOverlay, MechanismSlot, MechanismWorkspace, ModelError,
    ModelView, NoiseInferenceMode, NoiseReplayer, NoiseSource, NoiseTable, ParentBatch, ValueBatch,
    infer_noise_column_rng, sample_interventional, sample_observational,
};
use antecedent_stats::result_law::{
    AlignmentKey, DrawsLaw, EmpiricalSettings, LinearFunctional, ObligationRef, Operation,
    QuantileBracket, QuantileStatement, ResultLawError,
};

use super::{
    DependenceInput, MechanismCompositionRefusal, MechanismInput, MechanismSource,
    PreparedMechanismComposition, check_cancelled, declaration_of,
};
use crate::analysis::StudyBuilder;
use crate::analysis::provider_law::{VerifiedProviderLaw, hull_gap, support_gap};
use crate::analysis::supplied_identity::{Declaration, SetOf};
use crate::analysis::supplied_terminal::{FamilyPublication, enter_family};
use crate::planner::lowered::ProgramCell;

const IDENTITY_TAG: &str = "antecedent.provider_composition.v1";

/// Tag of the question one operation of the composition asks.
const QUESTION_TAG: &str = "antecedent.provider_composition.operation.v1";

/// Tag of the question the interval of a contrast asks.
const INTERVAL_QUESTION_TAG: &str = "antecedent.provider_composition.interval.v1";

/// The premise of a provider interval: each provider law is the law of its quantity.
pub const PROVIDER_INTERVAL_PREMISE: &str = "provider_law_is_the_law_of_its_quantity";

/// Stream key of the draws of a composed run.
const DRAW_STREAM: u64 = 0x5052_4f56_4452_4157;

/// Stream key of the abduction of a counterfactual.
const ABDUCTION_STREAM: u64 = 0x5052_4f56_4142_4455;

fn word(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

// ---------------------------------------------------------------------------
// The request.
// ---------------------------------------------------------------------------

/// One provider-supplied law placed in a composition.
#[derive(Clone, Debug)]
pub struct ProviderLawInput {
    /// The mechanism in semantic coordinates: the quantity produced and the quantities
    /// consumed, declared shared latent causes. Its origin, artifact and evidence identities are
    /// not read: the plan builds the mechanism it plans from these coordinates and the law, as
    /// an external binding whose artifact is the declaration digest and whose evidence is the
    /// receipt digest.
    pub declaration: MechanismDeclaration,
    /// The law with the receipt of its verification.
    pub law: VerifiedProviderLaw,
    /// The provider object, version, snapshot and exact request the composition was made for.
    /// A law verified for another identity is refused.
    pub expected_identity: ProviderObjectIdentity,
}

impl ProviderLawInput {
    /// A law placed under the identity it was verified at.
    #[must_use]
    pub fn for_law(declaration: MechanismDeclaration, law: VerifiedProviderLaw) -> Self {
        let expected_identity = law.provider_identity().clone();
        Self { declaration, law, expected_identity }
    }

    /// The mechanism the plan holds for this law, built from the declared coordinates and the
    /// law: its identity is a function of the law's declaration and receipt digests and of
    /// nothing a caller wrote into the declaration's own identity fields.
    fn plan_declaration(&self) -> MechanismDeclaration {
        MechanismDeclaration {
            output: self.declaration.output.clone(),
            parents: self.declaration.parents.clone(),
            conditioning_variable_ids: self.declaration.conditioning_variable_ids.clone(),
            origin: MechanismOriginKind::ExternalBinding,
            artifact_id: format!("provider_law:{}", self.law.declaration_digest()),
            evidence_id: format!("provider_receipt:{}", self.law.receipt_digest()),
            latent_causes: self.declaration.latent_causes.clone(),
        }
    }
}

/// A declared composition of linear-Gaussian mechanisms and provider-supplied laws.
#[derive(Clone, Debug)]
pub struct ProviderCompositionRequest {
    /// Target population identity.
    pub target_population_id: String,
    /// Target regime identity.
    pub target_regime_id: String,
    /// The linear-Gaussian mechanisms. A finite table, a declared parameter law and shared
    /// latent causes are not honoured beside an executed law and are refused.
    pub mechanisms: Vec<MechanismInput>,
    /// The provider-supplied laws; at least one.
    pub provider_laws: Vec<ProviderLawInput>,
    /// Declared causal graph as `(parent variable, child variable)`.
    pub edges: Vec<(String, String)>,
    /// Declared admissions of mechanisms from other contexts.
    pub admissions: Vec<TransportAdmission>,
    /// Declared dependence between the mechanisms' estimates. An aligned joint law and a
    /// cross-covariance describe parameters an executed law does not have and are refused.
    pub dependence: DependenceInput,
    /// Acknowledge mechanisms that were declared, not estimated.
    pub admit_declared_mechanisms: bool,
}

/// An operation a provider law can be asked to evaluate at stated parent values.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ProviderLawOperation {
    /// The conditional mean.
    Mean,
    /// The conditional distribution function at stated values.
    Cdf,
    /// The conditional quantile at stated probabilities.
    Quantile,
    /// The log probability or log density at stated values.
    LogProbability,
}

impl ProviderLawOperation {
    /// The result-law operation this request is.
    const fn law_operation(self) -> Operation {
        match self {
            Self::Mean => Operation::Mean,
            Self::Cdf => Operation::Cdf,
            Self::Quantile => Operation::Quantile,
            Self::LogProbability => Operation::Density,
        }
    }

    /// The provider capability this request is: the law operation, mapped back.
    const fn capability(self) -> ExternalCapability {
        match (self.law_operation(), capability_of(self.law_operation())) {
            (Operation::Mean, Some(ExternalCapability::Mean)) => ExternalCapability::Mean,
            (Operation::Cdf, Some(ExternalCapability::Cdf)) => ExternalCapability::Cdf,
            (Operation::Quantile, Some(ExternalCapability::Quantile)) => {
                ExternalCapability::Quantile
            }
            (Operation::Density, Some(ExternalCapability::LogProbability)) => {
                ExternalCapability::LogProbability
            }
            _ => panic!("a provider-law operation is one provider capability"),
        }
    }

    const fn name(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Cdf => "cdf",
            Self::Quantile => "quantile",
            Self::LogProbability => "log_probability",
        }
    }
}

// ---------------------------------------------------------------------------
// Results.
// ---------------------------------------------------------------------------

/// What a result of a composed run says about one provider law it ran.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderLawOrigin {
    /// The variable the law produces.
    pub variable: String,
    /// The provider object, version, snapshot and request identity.
    pub identity: ProviderObjectIdentity,
    /// The digest of the declaration the law was verified for.
    pub declaration_digest: String,
    /// The digest of the verification receipt.
    pub receipt_digest: String,
    /// The trust the law holds: exact-request verification by a library run.
    pub trust: ExternalTrustState,
    /// What one draw of the law means.
    pub meaning: DistributionMeaning,
    /// The operations the declaration lists.
    pub operations: Vec<&'static str>,
}

/// Draws from a composed model with provider laws.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderComposedSample {
    /// One column per variable, in canonical variable order.
    pub table: SampleTable,
    /// Every provider law the draws ran through; the result is not native to this library.
    pub providers: Vec<ProviderLawOrigin>,
    /// Identity of the plan, which includes every declaration and receipt digest.
    pub plan_identity: String,
}

/// An interventional mean estimated by drawing through the composed model.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderMonteCarloMean {
    /// The sample mean of the outcome.
    pub mean: f64,
    /// The Monte Carlo standard error of the mean.
    pub standard_error: f64,
    /// The number of draws.
    pub draws: usize,
    /// Every provider law the draws ran through.
    pub providers: Vec<ProviderLawOrigin>,
    /// Identity of the plan, which includes every declaration and receipt digest.
    pub plan_identity: String,
}

// ---------------------------------------------------------------------------
// Refusals.
// ---------------------------------------------------------------------------

fn one(refusal: ExternalRefusal) -> MechanismCompositionRefusal {
    MechanismCompositionRefusal::one(refusal)
}

fn not_honoured(what: impl Into<String>) -> MechanismCompositionRefusal {
    one(ExternalRefusal::new(
        antecedent_core::reason_code!("route_not_supported"),
        "compose",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_INPUT_NOT_HONOURED,
    )
    .with_offending(what)
    .with_remedy(
        "remove the declaration, or compose the mechanisms through their closed forms, which \
         carry parameters",
    ))
}

fn unsupported(stage: &'static str, what: impl Into<String>) -> MechanismCompositionRefusal {
    MechanismCompositionRefusal::of(
        antecedent_core::reason_code!("route_not_supported"),
        stage,
        antecedent_core::reason_details::mechanism_composition::REQUEST_UNSUPPORTED,
        what,
    )
}

fn unknown_variable(name: &str) -> MechanismCompositionRefusal {
    MechanismCompositionRefusal::of(
        antecedent_core::reason_code!("quantity_semantics_mismatch"),
        "execute",
        antecedent_core::reason_details::mechanism_composition::IDENTITY_DECLARATION_UNKNOWN_VARIABLE,
        format!("`{name}` has no mechanism in this composition"),
    )
}

fn operation_undeclared(mechanism: &str, operation: &str) -> MechanismCompositionRefusal {
    let mut refusal = ExternalRefusal::new(
        antecedent_core::reason_code!("external_capability_missing"),
        "execute",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_OPERATION_UNDECLARED,
    )
    .with_offending(format!("{mechanism}: {operation}"))
    .with_expected(format!("`{operation}` among the operations the declaration lists"))
    .with_remedy(
        "declare the operation in the provider's declaration and verify the law again; no other \
         operation substitutes for it",
    );
    refusal.capability = capability_named(operation);
    one(refusal)
}

/// The confidence of the order-statistic brackets that state the simulation error of a
/// simulated quantile: the conventional 95 percent.
const SIMULATION_ERROR_CONFIDENCE: f64 = 0.95;

/// The simulation error of the quantiles of a provider interval: how precisely the draws
/// located the median and the two bounds of the law, as distribution-free order-statistic
/// brackets at [`Self::confidence`]. It says nothing about the law's own spread, which is the
/// interval, nor about the provider laws' parameters, which the interval does not represent.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderIntervalSimulation {
    draws: usize,
    confidence: f64,
    exact: bool,
    point: Option<(f64, f64)>,
    lower: Option<(f64, f64)>,
    upper: Option<(f64, f64)>,
}

impl ProviderIntervalSimulation {
    fn exact(draws: usize) -> Self {
        Self { draws, confidence: 1.0, exact: true, point: None, lower: None, upper: None }
    }

    /// Whether the bounds are a provider law's declared quantiles, so that no draw was taken
    /// and there is no simulation error.
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.exact
    }

    /// The rows per arm the context asked for.
    #[must_use]
    pub const fn draws(&self) -> usize {
        self.draws
    }

    /// The confidence of the brackets.
    #[must_use]
    pub const fn confidence(&self) -> f64 {
        self.confidence
    }

    /// The bracket of the median (the interval's point), when the bounds came from draws.
    #[must_use]
    pub const fn point_bracket(&self) -> Option<(f64, f64)> {
        self.point
    }

    /// The bracket of the lower bound, when the bounds came from draws.
    #[must_use]
    pub const fn lower_bracket(&self) -> Option<(f64, f64)> {
        self.lower
    }

    /// The bracket of the upper bound, when the bounds came from draws.
    #[must_use]
    pub const fn upper_bracket(&self) -> Option<(f64, f64)> {
        self.upper
    }
}

/// The result of a provider interval.
///
/// [`Self::interval`] is the released [`super::FirstOrderInterval`]. The premise and the method
/// are named here because that struct has no field for either. Field access on this result
/// reads the released interval.
#[derive(Clone, Debug, PartialEq)]
pub struct ProviderInterval {
    /// The released interval: median, zero parameter standard error, bounds, level, calibration.
    pub interval: super::FirstOrderInterval,
    /// `declared_law_quantile`: the central interval of a declared law.
    pub method: IntervalMethod,
    /// Each provider law is the law of its quantity. The verification receipt does not test it.
    pub premise: ObligationRef,
    /// Simulation error of the quantiles. Exact when the bounds are a declared quantile.
    pub simulation: ProviderIntervalSimulation,
}

impl std::ops::Deref for ProviderInterval {
    type Target = super::FirstOrderInterval;

    fn deref(&self) -> &Self::Target {
        &self.interval
    }
}

fn interval_premise() -> ObligationRef {
    ObligationRef::new(
        SemanticDigest::from_bytes(
            CanonicalWriter::new("antecedent.provider_interval.premise")
                .text(PROVIDER_INTERVAL_PREMISE)
                .finish(),
        ),
        PROVIDER_INTERVAL_PREMISE,
    )
}

/// The interval of a model-based central interval: no parameter variance is represented, so the
/// first-order standard error is zero.
fn interval_of(point: f64, lower: f64, upper: f64, level: f64) -> super::FirstOrderInterval {
    super::FirstOrderInterval {
        point,
        standard_error: 0.0,
        lower,
        upper,
        level,
        calibration: antecedent_io_core::contract_section::CalibrationSlotWire::not_measured(
            antecedent_io_core::calibration::CONSTRUCTION_NOT_MEASURED,
        ),
    }
}

/// The bracket of a quantile statement, or the refusal that the draws are too few to form one.
fn bracketed(
    statement: &QuantileStatement,
) -> Result<QuantileBracket, MechanismCompositionRefusal> {
    match statement {
        QuantileStatement::Bracketed(bracket) => Ok(*bracket),
        _ => Err(unsupported(
            "uncertainty",
            "too few draws to bracket a tail quantile of the interval; raise the interval's \
             draw count",
        )),
    }
}

/// A provider law that declares none of the operations a draw needs (the sample, or under a
/// rank-preserving coupling the quantile) has no draws to form an interval of a contrast from.
/// A mean and a variance declare no distribution, so none is assumed from them: the remedy of
/// that refusal says what supplies one.
fn interval_basis_remedy(mut refusal: MechanismCompositionRefusal) -> MechanismCompositionRefusal {
    for each in &mut refusal.refusals {
        if each.detail
            == antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_OPERATION_UNDECLARED
        {
            each.remedy = Some(
                "declare the operation the law's draws need and verify the law again, or state                  the distribution the law's moments stand on as an assumption by supplying a                  law that samples it; an interval is never formed from a mean and a variance                  alone",
            );
        }
    }
    refusal
}

/// The refusal of a failure of the draws law the interval's mean is read from.
fn interval_law_refusal(error: ResultLawError) -> MechanismCompositionRefusal {
    match error {
        ResultLawError::Cancelled => super::cancelled(),
        ResultLawError::Admission { summary } => resource_refused(
            "draws of the interval",
            "buffers admitted by the execution context",
            summary,
        ),
        other => unsupported("uncertainty", other.to_string()),
    }
}

fn capability_named(name: &str) -> Option<ExternalCapability> {
    let capability = capability_from_name(name)?;
    let operation = operation_of(capability)?;
    (capability_of(operation) == Some(capability)).then_some(capability)
}

/// The capabilities an intervention evaluates on a provider law that the intervention does
/// not replace. Each is a law operation. An uncoupled law is sampled; a coupling evaluates
/// the operations it declares.
fn intervention_capabilities(
    coupling: DisturbanceCoupling,
) -> impl Iterator<Item = ExternalCapability> {
    let sampled =
        matches!(coupling, DisturbanceCoupling::None).then_some(ExternalCapability::Sample);
    coupling.required_operations().iter().copied().chain(sampled)
}

fn region_violated(
    kind: DeclaredRegionKind,
    mechanism: &str,
    value: &str,
) -> MechanismCompositionRefusal {
    let code = match kind {
        DeclaredRegionKind::OutputSupport | DeclaredRegionKind::ObservedSupport => {
            antecedent_core::reason_code!("callback_output_invalid")
        }
        _ => antecedent_core::reason_code!("route_not_supported"),
    };
    one(ExternalRefusal::new(
        code,
        "execute",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_REGION_VIOLATED,
    )
    .with_offending(format!("{mechanism}: {kind}"))
    .with_supplied(value.to_owned())
    .with_remedy(
        "the law is valid only over its declared region; intervene inside it or declare a wider \
         region and verify the law again",
    ))
}

fn resource_refused(
    what: impl Into<String>,
    expected: impl Into<String>,
    supplied: impl Into<String>,
) -> MechanismCompositionRefusal {
    one(ExternalRefusal::new(
        antecedent_core::reason_code!("execution_resource_limit"),
        "execute",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_RESOURCE_REFUSED,
    )
    .with_offending(what)
    .with_expected(expected)
    .with_supplied(supplied)
    .with_remedy("raise the context's work or memory limit, or draw fewer rows"))
}

fn admission_refusal(error: AdmissionError, what: &str) -> MechanismCompositionRefusal {
    if matches!(error, AdmissionError::Cancelled) {
        return super::cancelled();
    }
    resource_refused(what, "buffers admitted by the execution context", error.to_string())
}

/// The refusal of a model-level failure met while running a composed model.
fn execution_refusal(error: ModelError) -> MechanismCompositionRefusal {
    use antecedent_core::reason_details::{callback_protocol, mechanism_composition as detail};
    match error {
        ModelError::Cancelled => super::cancelled(),
        ModelError::ResourceLimit { message, required_bytes, limit_bytes } => resource_refused(
            message,
            format!("at most {limit_bytes} bytes"),
            format!("{required_bytes} bytes"),
        ),
        ModelError::WorkLimit { message, required_work, limit_work } => resource_refused(
            message,
            format!("at most {limit_work} operations"),
            format!("{required_work} operations"),
        ),
        ModelError::OperationNotDeclared { mechanism, operation } => {
            operation_undeclared(&mechanism, &operation)
        }
        ModelError::CounterfactualCouplingUnavailable {
            mechanism,
            coupling,
            missing_operation,
        } => match missing_operation {
            Some(operation) => operation_undeclared(&mechanism, &operation),
            None => one(ExternalRefusal::new(
                antecedent_core::reason_code!("route_not_supported"),
                "execute",
                detail::PROVIDER_LAW_COUPLING_UNDECLARED,
            )
            .with_offending(mechanism)
            .with_supplied(format!("disturbance coupling `{coupling}`"))
            .with_expected("a declared additive-residual or rank-preserving coupling")
            .with_remedy(
                "declare how the law's disturbance couples across worlds and verify the law \
                 again; a coupling is never inferred from the operations the law supplies",
            )),
        },
        ModelError::DeclaredRegionViolated { mechanism, kind, value } => {
            region_violated(kind, &mechanism, &value)
        }
        ModelError::ProviderLawFailed { mechanism, operation, invalid_output, message } => {
            let (code, why) = if invalid_output {
                (
                    antecedent_core::reason_code!("callback_output_invalid"),
                    callback_protocol::OUTPUT_NOT_FINITE,
                )
            } else {
                (
                    antecedent_core::reason_code!("callback_provider_unavailable"),
                    callback_protocol::PROVIDER_FAILED,
                )
            };
            one(ExternalRefusal::new(code, "execute", why)
                .with_offending(format!("{mechanism}: {operation}"))
                .with_supplied(message))
        }
        ModelError::Numerical { message } => MechanismCompositionRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "execute",
            detail::NUMERICAL_FAILURE,
            message,
        ),
        other => unsupported("execute", other.to_string()),
    }
}

// ---------------------------------------------------------------------------
// The placed law: the declared parent order over the gathered parents.
// ---------------------------------------------------------------------------

/// A provider law run as a dynamic mechanism. The model gathers the parents of a node in its
/// own order; the law reads them in the order its declaration states. Cancellation is polled
/// before every call into the provider.
struct PlacedLaw {
    inner: ProviderLawMechanism,
    /// `order[k]` is the position, among the gathered parents, of the `k`-th declared parent.
    order: Vec<usize>,
    cancel: CancellationToken,
}

impl PlacedLaw {
    fn poll(&self) -> Result<(), ModelError> {
        if self.cancel.is_cancelled() { Err(ModelError::Cancelled) } else { Ok(()) }
    }

    fn declared_order(&self, parents: &ParentBatch<'_>) -> Result<Vec<f64>, ModelError> {
        if parents.n_parents != self.order.len() {
            return Err(ModelError::Shape {
                message: format!(
                    "a provider law reads {} parents and the model gathered {}",
                    self.order.len(),
                    parents.n_parents
                ),
            });
        }
        let mut flat = Vec::with_capacity(parents.n_rows.saturating_mul(self.order.len()));
        for &position in &self.order {
            flat.extend_from_slice(parents.column(position)?);
        }
        Ok(flat)
    }
}

impl DynamicMechanism for PlacedLaw {
    fn sample_noise_column(
        &self,
        n_rows: usize,
        rng: &mut CausalRng,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        self.poll()?;
        self.inner.sample_noise_column(n_rows, rng, output)
    }

    fn evaluate_column(
        &self,
        parents: ParentBatch<'_>,
        noise: &[f64],
        output: &mut [f64],
        workspace: &mut MechanismWorkspace,
    ) -> Result<(), ModelError> {
        self.poll()?;
        let flat = self.declared_order(&parents)?;
        let declared =
            ParentBatch { n_rows: parents.n_rows, n_parents: self.order.len(), values: &flat };
        self.inner.evaluate_column(declared, noise, output, workspace)
    }

    fn infer_noise_column(
        &self,
        value: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        self.poll()?;
        let flat = self.declared_order(&parents)?;
        let declared =
            ParentBatch { n_rows: parents.n_rows, n_parents: self.order.len(), values: &flat };
        self.inner.infer_noise_column(value, declared, output)
    }

    fn infer_noise_column_rng(
        &self,
        value: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
        rng: &mut CausalRng,
    ) -> Result<NoiseInferenceMode, ModelError> {
        self.poll()?;
        let flat = self.declared_order(&parents)?;
        let declared =
            ParentBatch { n_rows: parents.n_rows, n_parents: self.order.len(), values: &flat };
        self.inner.infer_noise_column_rng(value, declared, output, rng)
    }

    fn noise_inference_mode(&self) -> NoiseInferenceMode {
        self.inner.noise_inference_mode()
    }

    fn noise_meaning(&self) -> DynamicNoiseMeaning {
        self.inner.noise_meaning()
    }

    fn log_prob_column(
        &self,
        values: &[f64],
        parents: ParentBatch<'_>,
        output: &mut [f64],
    ) -> Result<(), ModelError> {
        self.poll()?;
        let flat = self.declared_order(&parents)?;
        let declared =
            ParentBatch { n_rows: parents.n_rows, n_parents: self.order.len(), values: &flat };
        self.inner.log_prob_column(values, declared, output)
    }
}

// ---------------------------------------------------------------------------
// The prepared composition.
// ---------------------------------------------------------------------------

#[derive(Clone)]
enum Node {
    Linear { intercept: f64, sigma: f64, coefficients: Vec<(String, f64)> },
    Provider { law: Box<VerifiedProviderLaw>, order: Vec<usize> },
}

/// A composition with provider-supplied laws that compiled: one executable model and the plan
/// it was compiled under.
#[derive(Clone)]
pub struct PreparedProviderComposition {
    plan: MechanismCompositionPlan,
    variables: Vec<String>,
    nodes: Vec<Node>,
    /// The compiled model with the linear slots filled; the provider slots are placed per run,
    /// under that run's cancellation token.
    model: CompiledCausalModel,
    identity: String,
}

impl std::fmt::Debug for PreparedProviderComposition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedProviderComposition")
            .field("plan_identity", &self.plan.identity_hex())
            .field("identity", &self.identity)
            .field("variables", &self.variables)
            .finish_non_exhaustive()
    }
}

fn identity_text(identity: &ProviderObjectIdentity) -> String {
    format!(
        "{}/{}/{}/{}/{}",
        identity.provider_id,
        identity.object_id,
        identity.version_id,
        identity.snapshot_id,
        identity.request_id
    )
}

/// The refusals a law owes before it is placed: its standing, the identity it was verified at
/// and the coordinates it declares.
fn check_law(input: &ProviderLawInput) -> Result<(), MechanismCompositionRefusal> {
    use antecedent_core::reason_details::{mechanism_composition as detail, provider_transport};
    let law = &input.law;
    let declaration = law.declaration();
    if !law.trust().verifies_conditional_law(declaration)
        || !law.receipt().covers_library_run_conditional_law(declaration)
    {
        return Err(one(ExternalRefusal::new(
            antecedent_core::reason_code!("external_verification_failed"),
            "compose",
            provider_transport::VERIFICATION_REQUIRED,
        )
        .with_offending(identity_text(law.provider_identity()))
        .with_expected("exact-request verification of this declaration by a library run")
        .with_remedy("verify the law with verify_provider_law before composing it")));
    }
    if &input.expected_identity != law.provider_identity() {
        return Err(one(ExternalRefusal::new(
            antecedent_core::reason_code!("external_verification_failed"),
            "compose",
            provider_transport::RECEIPT_DOES_NOT_COVER,
        )
        .with_offending("provider identity")
        .with_expected(identity_text(&input.expected_identity))
        .with_supplied(identity_text(law.provider_identity()))
        .with_remedy(
            "verify the provider object, version, snapshot and request the composition names",
        )));
    }
    if declaration.contract.quantities.first() != Some(&input.declaration.output) {
        return Err(one(ExternalRefusal::new(
            antecedent_core::reason_code!("external_binding_mismatch"),
            "compose",
            provider_transport::QUANTITY_NOT_DECLARED,
        )
        .with_offending(input.declaration.output.variable_id.clone())
        .with_expected("the quantity the provider's declaration states")
        .with_supplied(format!("{:?}", input.declaration.output))));
    }
    let mut declared: Vec<&str> =
        input.declaration.parents.iter().map(|p| p.variable_id.as_str()).collect();
    declared.sort_unstable();
    let mut supplied: Vec<&str> = declaration.parents.iter().map(String::as_str).collect();
    supplied.sort_unstable();
    if declared != supplied {
        return Err(one(ExternalRefusal::new(
            antecedent_core::reason_code!("graph_invalid"),
            "compose",
            detail::PARENTS_DECLARED_GRAPH_MISMATCH,
        )
        .with_offending(input.declaration.output.variable_id.clone())
        .with_expected(supplied.join(", "))
        .with_supplied(declared.join(", "))));
    }
    Ok(())
}

fn support_bounds(domain: &SupportDomain) -> (f64, f64) {
    match domain {
        SupportDomain::Real => (f64::NEG_INFINITY, f64::INFINITY),
        SupportDomain::NonNegative => (0.0, f64::INFINITY),
        SupportDomain::Binary => (0.0, 1.0),
        SupportDomain::Interval { lower_bits, upper_bits } => {
            (f64::from_bits(*lower_bits), f64::from_bits(*upper_bits))
        }
        SupportDomain::Categorical { levels } => (0.0, levels.len().saturating_sub(1) as f64),
    }
}

/// Whether every value a law can produce lies in the domain its consumer was fitted on.
fn produced_inside(output: &SupportDomain, fitted: &Domain) -> bool {
    let (lower, upper) = support_bounds(output);
    match fitted {
        Domain::Real => true,
        Domain::Interval { lo, hi } => lower >= *lo && upper <= *hi,
        Domain::Levels(_) => false,
    }
}

fn linear_slot(
    variable: &str,
    intercept: f64,
    sigma: f64,
    coefficients: &[(String, f64)],
    gathered: &[&str],
) -> Result<MechanismSlot, MechanismCompositionRefusal> {
    use antecedent_core::reason_details::mechanism_composition as detail;
    let invalid = |why: &str, subject: String| {
        MechanismCompositionRefusal::of(
            antecedent_core::reason_code!("invalid_argument"),
            "compose",
            why,
            subject,
        )
    };
    if !intercept.is_finite() || coefficients.iter().any(|(_, c)| !c.is_finite()) {
        return Err(invalid(detail::SHAPE_NON_FINITE_PARAMETER, variable.to_owned()));
    }
    if !sigma.is_finite() || sigma < 0.0 {
        return Err(invalid(detail::SHAPE_NEGATIVE_SCALE, variable.to_owned()));
    }
    if coefficients.iter().any(|(name, _)| !gathered.contains(&name.as_str())) {
        return Err(invalid(detail::SHAPE_COEFFICIENT_PARENT_MISMATCH, variable.to_owned()));
    }
    let mut coeffs = Vec::with_capacity(gathered.len());
    for parent in gathered {
        match coefficients.iter().find(|(name, _)| name == parent) {
            Some((_, coefficient)) => coeffs.push(*coefficient),
            None => {
                return Err(invalid(
                    detail::NUMBERS_UNBOUND,
                    format!("`{variable}` has no coefficient for its parent `{parent}`"),
                ));
            }
        }
    }
    Ok(MechanismSlot::LinearGaussian { intercept, coeffs: Arc::from(coeffs), sigma })
}

fn dense(index: usize) -> Result<DenseNodeId, MechanismCompositionRefusal> {
    u32::try_from(index).map(DenseNodeId::from_raw).map_err(|_| {
        unsupported("compose", "the composition has more variables than a model can index")
    })
}

#[allow(clippy::too_many_lines, reason = "one pass checks the request and then places each node")]
fn build(
    request: &ProviderCompositionRequest,
) -> Result<PreparedProviderComposition, MechanismCompositionRefusal> {
    if request.provider_laws.is_empty() {
        return Err(unsupported(
            "compose",
            "a provider composition names at least one provider law; compose fitted mechanisms \
             with StudyBuilder::mechanism_composition",
        ));
    }
    if matches!(
        request.dependence,
        DependenceInput::AlignedJointLaw { .. } | DependenceInput::CrossCovariance { .. }
    ) {
        return Err(not_honoured(
            "a joint parameter law or cross-covariance between the mechanisms' estimates",
        ));
    }
    for input in &request.mechanisms {
        let variable = &input.declaration.output.variable_id;
        if input.uncertainty.is_some() {
            return Err(not_honoured(format!("a parameter law declared for `{variable}`")));
        }
        if !input.latent_loadings.is_empty() || !input.declaration.latent_causes.is_empty() {
            return Err(not_honoured(format!("shared latent causes declared for `{variable}`")));
        }
        if !matches!(
            input.source,
            MechanismSource::FittedLinear { .. } | MechanismSource::DeclaredLinear { .. }
        ) {
            return Err(unsupported(
                "compose",
                format!(
                    "`{variable}` is not linear-Gaussian; only linear-Gaussian mechanisms \
                     compose beside a provider law"
                ),
            ));
        }
    }
    for input in &request.provider_laws {
        check_law(input)?;
    }
    check_one_law_per_variable(&request.provider_laws)?;

    let declaration = MechanismCompositionDeclaration {
        target_population_id: request.target_population_id.clone(),
        target_regime_id: request.target_regime_id.clone(),
        mechanisms: request
            .mechanisms
            .iter()
            .map(declaration_of)
            .chain(request.provider_laws.iter().map(ProviderLawInput::plan_declaration))
            .collect(),
        edges: request.edges.clone(),
        admissions: request.admissions.clone(),
        dependence: request.dependence.declaration(),
        admit_declared_mechanisms: request.admit_declared_mechanisms,
    };
    let plan = check_mechanism_composition(&declaration)
        .map_err(|refusals| MechanismCompositionRefusal { refusals })?;

    let mut variables: Vec<String> =
        declaration.mechanisms.iter().map(|m| m.output.variable_id.clone()).collect();
    variables.sort_unstable();
    variables.dedup();
    let index = |name: &str| variables.binary_search_by(|v| v.as_str().cmp(name)).ok();

    let count = u32::try_from(variables.len()).map_err(|_| {
        unsupported("compose", "the composition has more variables than a model can index")
    })?;
    let mut dag = Dag::with_variables(count);
    for (parent, child) in &plan.edges {
        let (Some(from), Some(to)) = (index(parent), index(child)) else {
            return Err(MechanismCompositionRefusal::of(
                antecedent_core::reason_code!("graph_invalid"),
                "compose",
                antecedent_core::reason_details::mechanism_composition::IDENTITY_EDGE_UNKNOWN_VARIABLE,
                format!("{parent}->{child}"),
            ));
        };
        dag.insert_directed(dense(from)?, dense(to)?).map_err(|_| {
            MechanismCompositionRefusal::of(
                antecedent_core::reason_code!("mechanism_composition_incoherent"),
                "compose",
                antecedent_core::reason_details::mechanism_composition::CYCLE_DIRECTED_CYCLE,
                format!("{parent}->{child}"),
            )
        })?;
    }
    let mut model = CompiledCausalModel::compile(dag).map_err(execution_refusal)?;

    let mut slots = vec![MechanismSlot::Vacant; variables.len()];
    let mut nodes: Vec<Option<Node>> = vec![None; variables.len()];
    for (position, name) in variables.iter().enumerate() {
        let gather = model.gather_for(dense(position)?).ok_or_else(|| {
            unsupported("compose", format!("the model has no parent plan for `{name}`"))
        })?;
        let gathered: Vec<&str> =
            gather.parents.iter().map(|p| variables[p.as_usize()].as_str()).collect();
        if let Some(input) =
            request.mechanisms.iter().find(|m| m.declaration.output.variable_id == *name)
        {
            let (MechanismSource::FittedLinear { intercept, sigma, coefficients }
            | MechanismSource::DeclaredLinear { intercept, sigma, coefficients }) = &input.source
            else {
                continue;
            };
            slots[position] = linear_slot(name, *intercept, *sigma, coefficients, &gathered)?;
            for (parent, domain) in &input.parent_domains {
                let produced = request
                    .provider_laws
                    .iter()
                    .find(|p| p.declaration.output.variable_id == *parent);
                if let Some(provider) = produced
                    && !produced_inside(&provider.law.declaration().output_support, domain)
                {
                    return Err(region_violated(
                        DeclaredRegionKind::ParentDomain,
                        name,
                        &format!(
                            "`{parent}` can take values outside the domain `{name}` was fitted on"
                        ),
                    ));
                }
            }
            nodes[position] = Some(Node::Linear {
                intercept: *intercept,
                sigma: *sigma,
                coefficients: coefficients.clone(),
            });
        } else if let Some(input) =
            request.provider_laws.iter().find(|p| p.declaration.output.variable_id == *name)
        {
            let mut order = Vec::with_capacity(input.law.declaration().parents.len());
            for parent in &input.law.declaration().parents {
                let slot = gathered.iter().position(|g| *g == parent.as_str()).ok_or_else(|| {
                    MechanismCompositionRefusal::of(
                        antecedent_core::reason_code!("graph_invalid"),
                        "compose",
                        antecedent_core::reason_details::mechanism_composition::PARENTS_DECLARED_GRAPH_MISMATCH,
                        format!("`{parent}` is not a parent of `{name}` in the declared graph"),
                    )
                })?;
                order.push(slot);
            }
            if let Some(shared) = input.declaration.latent_causes.first() {
                return Err(not_honoured(format!(
                    "the shared latent cause `{}` of `{name}`",
                    shared.latent_id
                )));
            }
            nodes[position] = Some(Node::Provider { law: Box::new(input.law.clone()), order });
        }
    }
    let nodes: Vec<Node> = nodes
        .into_iter()
        .zip(&variables)
        .map(|(node, name)| {
            node.ok_or_else(|| {
                MechanismCompositionRefusal::of(
                    antecedent_core::reason_code!("invalid_argument"),
                    "compose",
                    antecedent_core::reason_details::mechanism_composition::NUMBERS_UNBOUND,
                    format!("`{name}` has no numbers"),
                )
            })
        })
        .collect::<Result<_, _>>()?;
    model = model.with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) });

    let mut writer = CanonicalWriter::new(IDENTITY_TAG);
    writer.text(&plan.identity_hex());
    for (name, node) in variables.iter().zip(&nodes) {
        writer.text(name);
        match node {
            Node::Linear { intercept, sigma, coefficients } => {
                writer.word(1).real(*intercept).real(*sigma);
                // A parent may be named twice, and each named coefficient counts.
                writer.sorted_multiset(
                    coefficients
                        .iter()
                        .map(|(parent, coefficient)| (parent.as_str(), coefficient.to_bits()))
                        .collect(),
                    |writer, &(parent, coefficient)| {
                        writer.text(parent).real(f64::from_bits(coefficient));
                    },
                );
            }
            Node::Provider { law, .. } => {
                writer.word(2).text(law.declaration_digest()).text(law.receipt_digest());
            }
        }
    }
    let identity = writer.finish_hex();
    Ok(PreparedProviderComposition { plan, variables, nodes, model, identity })
}

/// A variable has one mechanism: two provider laws for it are refused.
fn check_one_law_per_variable(
    laws: &[ProviderLawInput],
) -> Result<(), MechanismCompositionRefusal> {
    for (index, input) in laws.iter().enumerate() {
        let variable = &input.declaration.output.variable_id;
        if laws[..index].iter().any(|other| other.declaration.output.variable_id == *variable) {
            return Err(unsupported(
                "compose",
                format!(
                    "`{variable}` has more than one provider law; a variable has one mechanism"
                ),
            ));
        }
    }
    Ok(())
}

/// The question the interval of a contrast asks: the plan's identity and the interval's
/// declared inputs, so a different plan, contrast, level or draw count is a different program.
/// The arms are ordered (the i-th weight belongs to the i-th arm); the interventions of one arm
/// are a set.
fn interval_question(
    plan_identity: &str,
    contrast: &MeanContrast,
    level: f64,
    draws: usize,
) -> [u8; 32] {
    let mut declaration = Declaration::new(INTERVAL_QUESTION_TAG);
    declaration
        .field("plan", plan_identity)
        .field("outcome", contrast.outcome.as_str())
        .field("level", &level)
        .field("draws", &draws);
    for arm in &contrast.arms {
        declaration
            .field("arm_weight", &arm.weight)
            .field("arm_interventions", &SetOf(&arm.interventions));
    }
    declaration.finish()
}

impl StudyBuilder {
    /// Prepare a declared composition of linear-Gaussian mechanisms and verified
    /// provider-supplied laws.
    ///
    /// # Errors
    /// A law that is not exact-request verified, or was verified for another provider
    /// identity, quantity or parents; every semantic refusal of the declared coordinates; a
    /// declared parameter law, joint dependence or shared latent cause, which an executed law
    /// cannot honour; a consumer fitted on a domain the law's output can leave; or
    /// cancellation.
    pub fn provider_composition(
        request: &ProviderCompositionRequest,
        ctx: &ExecutionContext,
    ) -> Result<PreparedProviderComposition, MechanismCompositionRefusal> {
        check_cancelled(ctx)?;
        build(request)
    }
}

fn declare_sample(declaration: &mut Declaration, interventions: &[(&str, f64)], n_rows: usize) {
    declaration.field("interventions", &SetOf(interventions)).field("rows", &n_rows);
}

fn operation_question(
    identity: &str,
    operation: &str,
    declared: impl FnOnce(&mut Declaration),
) -> [u8; 32] {
    let mut declaration = Declaration::new(QUESTION_TAG);
    declaration.field("operation", operation).field("plan", identity);
    declared(&mut declaration);
    declaration.finish()
}

impl PreparedProviderComposition {
    /// Enter the provider composition unit for one operation: the question is the plan's
    /// identity and the operation's declared inputs, so a different plan or request is a
    /// different program.
    fn enter(
        &self,
        operation: &'static str,
        declared: impl FnOnce(&mut Declaration),
        ctx: &ExecutionContext,
    ) -> Result<(ExecutionContext, FamilyPublication), MechanismCompositionRefusal> {
        let question = operation_question(&self.identity, operation, declared);
        enter_family(ctx, ProgramCell::ProviderComposition, operation, question)
            .map_err(|refusal| unsupported("execute", refusal.to_string()))
    }

    /// The semantically checked plan, in canonical order. Its identity includes the
    /// declaration digest and the receipt digest of every provider law.
    #[must_use]
    pub const fn plan(&self) -> &MechanismCompositionPlan {
        &self.plan
    }

    /// Canonical identity of the plan.
    #[must_use]
    pub fn plan_identity_hex(&self) -> String {
        self.plan.identity_hex()
    }

    /// Identity of the whole composition: the plan identity, the numbers of every linear
    /// mechanism and the declaration and receipt digests of every provider law.
    #[must_use]
    pub fn identity_hex(&self) -> &str {
        &self.identity
    }

    /// Variables of the model, in canonical order.
    #[must_use]
    pub fn variables(&self) -> &[String] {
        &self.variables
    }

    /// The variables produced by a provider-supplied law.
    #[must_use]
    pub fn provider_variables(&self) -> Vec<&str> {
        self.variables
            .iter()
            .zip(&self.nodes)
            .filter(|(_, node)| matches!(node, Node::Provider { .. }))
            .map(|(name, _)| name.as_str())
            .collect()
    }

    /// What a result says about each provider law of the composition.
    #[must_use]
    pub fn provider_origins(&self) -> Vec<ProviderLawOrigin> {
        self.variables
            .iter()
            .zip(&self.nodes)
            .filter_map(|(name, node)| match node {
                Node::Provider { law, .. } => Some(ProviderLawOrigin {
                    variable: name.clone(),
                    identity: law.provider_identity().clone(),
                    declaration_digest: law.declaration_digest().to_owned(),
                    receipt_digest: law.receipt_digest().to_owned(),
                    trust: law.trust().clone(),
                    meaning: law.declaration().contract.meaning,
                    operations: law.declaration().operation_names(),
                }),
                Node::Linear { .. } => None,
            })
            .collect()
    }

    fn law_of(&self, variable: &str) -> Result<&VerifiedProviderLaw, MechanismCompositionRefusal> {
        let position = self
            .variables
            .binary_search_by(|v| v.as_str().cmp(variable))
            .map_err(|_| unknown_variable(variable))?;
        match &self.nodes[position] {
            Node::Provider { law, .. } => Ok(law.as_ref()),
            Node::Linear { .. } => Err(unsupported(
                "execute",
                format!("`{variable}` is a linear-Gaussian mechanism, not a provider law"),
            )),
        }
    }

    /// The model with every provider law placed under this run's cancellation token.
    fn model_for(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<CompiledCausalModel, MechanismCompositionRefusal> {
        let mut slots = self.model.mechanisms.slots.to_vec();
        for ((slot, name), node) in slots.iter_mut().zip(&self.variables).zip(&self.nodes) {
            if let Node::Provider { law, order } = node {
                let inner = law.mechanism().map_err(execution_refusal)?;
                *slot = MechanismSlot::Dynamic {
                    id: Arc::from(name.as_str()),
                    mechanism: Arc::new(PlacedLaw {
                        inner,
                        order: order.clone(),
                        cancel: ctx.cancellation.clone(),
                    }),
                };
            }
        }
        Ok(self.model.clone().with_mechanisms(CompiledMechanismStore { slots: Arc::from(slots) }))
    }

    fn resolve(
        &self,
        interventions: &[(&str, f64)],
    ) -> Result<Vec<Intervention>, MechanismCompositionRefusal> {
        let mut resolved = Vec::with_capacity(interventions.len());
        let mut seen: Vec<usize> = Vec::with_capacity(interventions.len());
        for (name, value) in interventions {
            let position = self
                .variables
                .binary_search_by(|v| v.as_str().cmp(name))
                .map_err(|_| unknown_variable(name))?;
            if seen.contains(&position) {
                return Err(unsupported("execute", format!("`{name}` is intervened on twice")));
            }
            if !value.is_finite() {
                return Err(unsupported(
                    "execute",
                    format!("the level of the intervention on `{name}` is not finite"),
                ));
            }
            seen.push(position);
            let raw = u32::try_from(position).map_err(|_| unknown_variable(name))?;
            resolved.push(Intervention::set(VariableId::from_raw(raw), Value::f64(*value)));
        }
        Ok(resolved)
    }

    /// Admit a run of `n_rows` rows: the provider evaluations against the context's work
    /// limit and the model's buffers against its memory limit. Hold the lease for the run.
    fn admit(
        &self,
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<AdmissionLease, MechanismCompositionRefusal> {
        if n_rows == 0 {
            return Err(unsupported("execute", "a composed run needs at least one row"));
        }
        let providers = word(self.provider_variables().len()).max(1);
        let work = word(n_rows).saturating_mul(providers).saturating_mul(2);
        let limit = ctx.composition_work_limit();
        if work > limit {
            return Err(resource_refused(
                "provider law evaluations of the composed run",
                format!("at most {limit} evaluations of the declared operations"),
                format!("{work} evaluations"),
            ));
        }
        let widest = self
            .nodes
            .iter()
            .map(|node| match node {
                Node::Linear { coefficients, .. } => coefficients.len(),
                Node::Provider { order, .. } => order.len(),
            })
            .max()
            .unwrap_or(0);
        let cells = word(self.variables.len()).saturating_mul(2).saturating_add(word(widest) + 2);
        let bytes = word(n_rows).saturating_mul(cells).saturating_mul(8);
        ctx.acquire_admission(0, bytes)
            .map_err(|error| admission_refusal(error, "buffers of the composed run"))
    }

    fn draw(
        &self,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<ValueBatch, MechanismCompositionRefusal> {
        check_cancelled(ctx)?;
        if !interventions.is_empty() {
            self.require_declared_intervention_operations(interventions)?;
        }
        let interventions = self.resolve(interventions)?;
        let _lease = self.admit(n_rows, ctx)?;
        let model = self.model_for(ctx)?;
        let mut rng = ctx.rng.stream_for(StreamDomain::Execute, DRAW_STREAM);
        let mut workspace = MechanismWorkspace::default();
        let drawn = if interventions.is_empty() {
            sample_observational(&model, n_rows, &mut rng, &mut workspace, ctx)
        } else {
            sample_interventional(&model, &interventions, n_rows, &mut rng, &mut workspace, ctx)
        };
        let batch = drawn.map_err(execution_refusal)?;
        check_cancelled(ctx)?;
        Ok(batch)
    }

    /// An intervention evaluates a provider law only for operations the declaration lists.
    /// A law the intervention replaces is not evaluated, so it is not asked.
    fn require_declared_intervention_operations(
        &self,
        interventions: &[(&str, f64)],
    ) -> Result<(), MechanismCompositionRefusal> {
        for (name, node) in self.variables.iter().zip(&self.nodes) {
            if interventions.iter().any(|(target, _)| *target == name.as_str()) {
                continue;
            }
            let Node::Provider { law, .. } = node else { continue };
            let declaration = law.declaration();
            for capability in intervention_capabilities(declaration.coupling) {
                let declared = operation_of(capability)
                    .is_some_and(|operation| capability_of(operation) == Some(capability))
                    && declaration.declares(capability);
                if !declared {
                    return Err(operation_undeclared(name, capability_name(capability)));
                }
            }
        }
        Ok(())
    }

    /// Draw `n_rows` units from the composed model under hard interventions. An empty list is
    /// the observational law. Each provider law is called only for the operations its
    /// declaration lists, with its parents in its declared order.
    ///
    /// # Errors
    /// An unknown or repeated variable; a law asked for an operation it did not declare; a
    /// parent value or produced value outside a declared region; a provider failure; a run
    /// the context's work or memory limit refuses; or cancellation.
    pub fn sample_in(
        &self,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<ProviderComposedSample, MechanismCompositionRefusal> {
        let (scoped, publication) = self.enter(
            "sample_in",
            |declaration| declare_sample(declaration, interventions, n_rows),
            ctx,
        )?;
        publication.finish(self.sample_run(interventions, n_rows, &scoped))
    }

    fn sample_run(
        &self,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<ProviderComposedSample, MechanismCompositionRefusal> {
        let batch = self.draw(interventions, n_rows, ctx)?;
        let columns = (0..self.variables.len())
            .map(|node| batch.column(node).map(<[f64]>::to_vec))
            .collect::<Result<Vec<_>, _>>()
            .map_err(execution_refusal)?;
        Ok(ProviderComposedSample {
            table: SampleTable { variables: self.variables.clone(), columns },
            providers: self.provider_origins(),
            plan_identity: self.plan_identity_hex(),
        })
    }

    /// The mean of `outcome` under hard interventions, estimated by `n_rows` draws through the
    /// composed model, with its Monte Carlo standard error and draw count.
    ///
    /// # Errors
    /// As [`Self::sample_in`], an unknown outcome, or fewer than two rows.
    pub fn interventional_mean_in(
        &self,
        outcome: &str,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<ProviderMonteCarloMean, MechanismCompositionRefusal> {
        let (scoped, publication) = self.enter(
            "interventional_mean_in",
            |declaration| {
                declaration
                    .field("outcome", outcome)
                    .field("interventions", &SetOf(interventions))
                    .field("rows", &n_rows);
            },
            ctx,
        )?;
        publication.finish(self.interventional_mean_run(outcome, interventions, n_rows, &scoped))
    }

    fn interventional_mean_run(
        &self,
        outcome: &str,
        interventions: &[(&str, f64)],
        n_rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<ProviderMonteCarloMean, MechanismCompositionRefusal> {
        let position = self
            .variables
            .binary_search_by(|v| v.as_str().cmp(outcome))
            .map_err(|_| unknown_variable(outcome))?;
        if n_rows < 2 {
            return Err(unsupported(
                "execute",
                "a Monte Carlo mean needs at least two draws for a standard error",
            ));
        }
        let batch = self.draw(interventions, n_rows, ctx)?;
        let column = batch.column(position).map_err(execution_refusal)?;
        let n = column.len() as f64;
        let mean = column.iter().sum::<f64>() / n;
        let variance = column.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0);
        Ok(ProviderMonteCarloMean {
            mean,
            standard_error: (variance / n).sqrt(),
            draws: column.len(),
            providers: self.provider_origins(),
            plan_identity: self.plan_identity_hex(),
        })
    }

    /// Evaluate one declared operation of the law that produces `variable`, at stated parent
    /// values. `parents` names every declared parent once, in any order; the law reads them in
    /// the order its declaration states. `arguments` are the values (for a distribution
    /// function or a log probability) or probabilities (for a quantile) the operation is
    /// evaluated at; a mean takes none.
    ///
    /// # Errors
    /// A variable that is not a provider law; an operation the declaration does not list; a
    /// parent set that is not the declared one; a parent or argument outside its declared
    /// region; a provider failure or an output outside the declared support; a request the
    /// context's work or memory limit refuses; or cancellation.
    pub fn conditional_in(
        &self,
        variable: &str,
        operation: ProviderLawOperation,
        parents: &[(&str, f64)],
        arguments: &[f64],
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, MechanismCompositionRefusal> {
        let (scoped, publication) = self.enter(
            "conditional_in",
            |declaration| {
                declaration
                    .field("variable", variable)
                    .field("law_operation", operation.name())
                    .field("parents", &SetOf(parents))
                    .field("arguments", arguments);
            },
            ctx,
        )?;
        publication.finish(self.conditional_run(variable, operation, parents, arguments, &scoped))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one request is checked against the declaration, evaluated and checked again"
    )]
    fn conditional_run(
        &self,
        variable: &str,
        operation: ProviderLawOperation,
        parents: &[(&str, f64)],
        arguments: &[f64],
        ctx: &ExecutionContext,
    ) -> Result<Vec<f64>, MechanismCompositionRefusal> {
        check_cancelled(ctx)?;
        let law = self.law_of(variable)?;
        let operations = law.description().operations;
        let declared = match operation {
            ProviderLawOperation::Mean => operations.mean,
            ProviderLawOperation::Cdf => operations.cdf,
            ProviderLawOperation::Quantile => operations.quantile,
            ProviderLawOperation::LogProbability => operations.log_probability,
        };
        if !declared || !law.declaration().declares(operation.capability()) {
            return Err(operation_undeclared(variable, operation.name()));
        }
        let declaration = law.declaration();
        if parents.len() != declaration.parents.len() {
            return Err(parents_mismatch(variable, declaration.parents.as_slice(), parents));
        }
        let mut stated = Vec::with_capacity(declaration.parents.len());
        for (name, domain) in declaration.parents.iter().zip(&declaration.parent_domains) {
            let mut matching = parents.iter().filter(|(given, _)| given == name);
            let (Some((_, value)), None) = (matching.next(), matching.next()) else {
                return Err(parents_mismatch(variable, declaration.parents.as_slice(), parents));
            };
            if !value.is_finite() || support_gap(domain, false, *value) > 0.0 {
                return Err(region_violated(
                    DeclaredRegionKind::ParentDomain,
                    variable,
                    &value.to_string(),
                ));
            }
            stated.push(*value);
        }
        let rows = if operation == ProviderLawOperation::Mean {
            if !arguments.is_empty() {
                return Err(unsupported("execute", "the mean takes no arguments"));
            }
            1
        } else {
            if arguments.is_empty() {
                return Err(unsupported(
                    "execute",
                    format!("`{}` needs at least one argument", operation.name()),
                ));
            }
            arguments.len()
        };
        let tolerance = law.description().round_trip_tolerance;
        for &argument in arguments {
            match operation {
                ProviderLawOperation::Quantile => {
                    if !(argument.is_finite() && (0.0..=1.0).contains(&argument)) {
                        return Err(unsupported(
                            "execute",
                            format!("{argument} is not a probability in [0, 1]"),
                        ));
                    }
                }
                _ => {
                    if !argument.is_finite()
                        || support_gap(
                            &declaration.output_support,
                            declaration.integer_valued,
                            argument,
                        ) > tolerance
                    {
                        return Err(region_violated(
                            DeclaredRegionKind::ObservedSupport,
                            variable,
                            &argument.to_string(),
                        ));
                    }
                }
            }
        }
        let work = word(rows);
        if work > ctx.composition_work_limit() {
            return Err(resource_refused(
                "provider law evaluations",
                format!("at most {} evaluations", ctx.composition_work_limit()),
                format!("{work} evaluations"),
            ));
        }
        let cells = word(declaration.parents.len()).saturating_add(2);
        let _lease = ctx
            .acquire_admission(0, work.saturating_mul(cells).saturating_mul(8))
            .map_err(|error| admission_refusal(error, "buffers of the provider law evaluation"))?;
        let columns: Vec<Vec<f64>> = stated.iter().map(|&v| vec![v; rows]).collect();
        let views: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let mut output = vec![0.0; rows];
        let executor = law.executor();
        check_cancelled(ctx)?;
        let result = match operation {
            ProviderLawOperation::Mean => executor.mean(&views, &mut output),
            ProviderLawOperation::Cdf => executor.cdf(&views, arguments, &mut output),
            ProviderLawOperation::Quantile => executor.quantile(&views, arguments, &mut output),
            ProviderLawOperation::LogProbability => {
                executor.log_probability(&views, arguments, &mut output)
            }
        };
        if let Err(failure) = result {
            return Err(execution_refusal(ModelError::ProviderLawFailed {
                mechanism: variable.to_owned(),
                operation: operation.name().to_owned(),
                invalid_output: false,
                message: failure.message().to_owned(),
            }));
        }
        for &value in &output {
            let invalid = |message: String| {
                execution_refusal(ModelError::ProviderLawFailed {
                    mechanism: variable.to_owned(),
                    operation: operation.name().to_owned(),
                    invalid_output: true,
                    message,
                })
            };
            match operation {
                ProviderLawOperation::Mean => {
                    if !value.is_finite() {
                        return Err(invalid(format!("returned {value}")));
                    }
                    if hull_gap(&declaration.output_support, value) > tolerance {
                        return Err(region_violated(
                            DeclaredRegionKind::OutputSupport,
                            variable,
                            &value.to_string(),
                        ));
                    }
                }
                ProviderLawOperation::Cdf => {
                    if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
                        return Err(invalid(format!(
                            "returned {value}, which is not a probability in [0, 1]"
                        )));
                    }
                }
                ProviderLawOperation::Quantile => {
                    if !value.is_finite() {
                        return Err(invalid(format!("returned {value}")));
                    }
                    if support_gap(&declaration.output_support, declaration.integer_valued, value)
                        > tolerance
                    {
                        return Err(region_violated(
                            DeclaredRegionKind::OutputSupport,
                            variable,
                            &value.to_string(),
                        ));
                    }
                }
                ProviderLawOperation::LogProbability => {
                    if value.is_nan() {
                        return Err(invalid("returned NaN".to_owned()));
                    }
                }
            }
        }
        Ok(output)
    }

    /// The counterfactual values of every variable: the noise of each mechanism is abduced
    /// from the factual row `factual` (every variable, once) and replayed under hard
    /// interventions. A provider law abduces only through its declared disturbance coupling
    /// and the operations that coupling needs.
    ///
    /// # Errors
    /// A factual row that does not name every variable once with a finite value; a law with no
    /// declared coupling (`provider_law_coupling_undeclared`) or one whose coupling needs an
    /// operation the declaration omits; a value outside a declared region; a run the context
    /// refuses; or cancellation.
    pub fn counterfactual_in(
        &self,
        factual: &[(&str, f64)],
        interventions: &[(&str, f64)],
        ctx: &ExecutionContext,
    ) -> Result<Vec<(String, f64)>, MechanismCompositionRefusal> {
        let (scoped, publication) = self.enter(
            "counterfactual_in",
            |declaration| {
                declaration
                    .field("factual", &SetOf(factual))
                    .field("interventions", &SetOf(interventions));
            },
            ctx,
        )?;
        publication.finish(self.counterfactual_run(factual, interventions, &scoped))
    }

    fn counterfactual_run(
        &self,
        factual: &[(&str, f64)],
        interventions: &[(&str, f64)],
        ctx: &ExecutionContext,
    ) -> Result<Vec<(String, f64)>, MechanismCompositionRefusal> {
        check_cancelled(ctx)?;
        let n = self.variables.len();
        let mut row = vec![f64::NAN; n];
        for (name, value) in factual {
            let position = self
                .variables
                .binary_search_by(|v| v.as_str().cmp(name))
                .map_err(|_| unknown_variable(name))?;
            if !row[position].is_nan() || !value.is_finite() {
                return Err(unsupported(
                    "execute",
                    format!("`{name}` is repeated or not finite in the factual row"),
                ));
            }
            row[position] = *value;
        }
        if let Some(missing) = row.iter().position(|v| v.is_nan()) {
            return Err(unsupported(
                "execute",
                format!("the factual row does not name `{}`", self.variables[missing]),
            ));
        }
        let ivs = self.resolve(interventions)?;
        let _lease = self.admit(1, ctx)?;
        let model = self.model_for(ctx)?;
        let mut rng = ctx.rng.stream_for(StreamDomain::Execute, ABDUCTION_STREAM);
        let mut noise = vec![0.0; n];
        let mut gathered = vec![0.0; n.max(1)];
        for &node in model.node_order.iter() {
            check_cancelled(ctx)?;
            let gather = model.gather_for(node).ok_or_else(|| {
                unsupported("execute", "the model has no parent plan for a variable")
            })?;
            gather.gather(&row, 1, &mut gathered);
            let parents = ParentBatch {
                n_rows: 1,
                n_parents: gather.n_parents(),
                values: &gathered[..gather.n_parents()],
            };
            let position = node.as_usize();
            let mut out = [0.0];
            infer_noise_column_rng(
                model.mechanisms.get(node),
                &row[position..=position],
                parents,
                &mut out,
                &mut rng,
            )
            .map_err(execution_refusal)?;
            noise[position] = out[0];
        }
        let table = NoiseTable::from_abducted(&model, 1, noise, &vec![false; n])
            .map_err(execution_refusal)?;
        let overlay =
            InterventionOverlay::from_interventions(&model, &ivs).map_err(execution_refusal)?;
        let view = ModelView::with_overlay(&model, overlay);
        let replayed = NoiseReplayer::new()
            .replay(&view, NoiseSource::Table(&table), 0, ctx)
            .map_err(execution_refusal)?;
        (0..n)
            .map(|node| {
                replayed
                    .column(node)
                    .map(|column| (self.variables[node].clone(), column[0]))
                    .map_err(execution_refusal)
            })
            .collect()
    }

    /// The central interval of the composed law of a contrast, `sum_k weight_k outcome_k`,
    /// at `level`, under the composed model with every provider law taken as the law of its
    /// quantity.
    ///
    /// The statement is about the quantity: the interval holds the middle `level` of the law of
    /// the contrast under the model, and `point` is the median of that law. The law of a
    /// contrast is that of the row contrasts of draws formed together under every arm
    /// ([`ExecutionContext::composition_interval_draws`] rows, all arms sharing one seeded
    /// stream, so rows are paired). Where the contrast is the outcome of one arm of weight one
    /// and the provider law that produces the outcome declares its quantile operation and every
    /// parent of the law is set by the arm, the bounds are that law's declared quantiles at the
    /// two tail levels and no draw is taken. Otherwise they are the empirical quantiles of the
    /// paired draws, through the draws law of the result-law module.
    ///
    /// The interval is model-based: it is the law's own spread. It represents no estimation
    /// uncertainty of the provider laws' parameters (an executed law exposes none), so
    /// `standard_error`, the first-order parameter standard error, is zero, and it carries no
    /// coverage claim (the calibration slot is `not_measured`). The premise that each law is the
    /// law of its quantity is the provider's and is not tested by the verification receipt,
    /// which shows the law coherent with its declaration only. The result names that premise,
    /// the method `declared_law_quantile`, and the simulation error of the quantiles. The
    /// released interval is [`ProviderInterval::interval`].
    ///
    /// # Errors
    /// `invalid_argument` for a level outside `(0, 1)`; a contrast with no arm; an unknown
    /// outcome or intervention; a provider law that declares none of the operations a draw needs
    /// and no quantile (`provider_law_operation_undeclared`): declare the operation, or state
    /// the distribution its moments stand on; too few draws to bracket a tail quantile; a run
    /// the context's work or memory limit refuses; or cancellation.
    pub fn interval_in(
        &self,
        contrast: &MeanContrast,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<ProviderInterval, MechanismCompositionRefusal> {
        self.interval_with_simulation_error_in(contrast, level, ctx).map(
            |(interval, simulation)| ProviderInterval {
                interval,
                method: IntervalMethod::DeclaredLawQuantile,
                premise: interval_premise(),
                simulation,
            },
        )
    }

    /// The interval of [`Self::interval_in`] with the simulation error of its quantiles: the
    /// distribution-free order-statistic brackets of the median and of both bounds when they
    /// came from draws, or the statement that they are exact when they came from a declared
    /// quantile.
    ///
    /// # Errors
    /// As [`Self::interval_in`].
    pub fn interval_with_simulation_error_in(
        &self,
        contrast: &MeanContrast,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(super::FirstOrderInterval, ProviderIntervalSimulation), MechanismCompositionRefusal>
    {
        let question = interval_question(
            self.identity.as_str(),
            contrast,
            level,
            ctx.composition_interval_draws(),
        );
        let (scoped, publication) =
            enter_family(ctx, ProgramCell::ProviderCompositionInterval, "interval_in", question)
                .map_err(|refusal| unsupported("execute", refusal.to_string()))?;
        match self.interval_run(contrast, level, &scoped) {
            Ok(interval) => {
                publication.returned_interval(
                    antecedent_core::IntervalMethod::DeclaredLawQuantile.as_str(),
                );
                Ok(interval)
            }
            Err(refusal) => publication.finish(Err(refusal)),
        }
    }

    fn interval_run(
        &self,
        contrast: &MeanContrast,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(super::FirstOrderInterval, ProviderIntervalSimulation), MechanismCompositionRefusal>
    {
        check_cancelled(ctx)?;
        if !(level > 0.0 && level < 1.0) {
            return Err(MechanismCompositionRefusal::of(
                antecedent_core::reason_code!("invalid_argument"),
                "uncertainty",
                antecedent_core::reason_details::mechanism_composition::INTERVAL_INVALID,
                "the interval needs a level strictly between 0 and 1",
            ));
        }
        if contrast.arms.is_empty() {
            return Err(unsupported(
                "uncertainty",
                "a contrast of interventional means needs at least one arm",
            ));
        }
        let position = self
            .variables
            .binary_search_by(|v| v.as_str().cmp(contrast.outcome.as_str()))
            .map_err(|_| unknown_variable(&contrast.outcome))?;
        let tails = [0.5 * (1.0 - level), 0.5, 0.5 * (1.0 + level)];
        if let Some(values) = self.declared_quantiles(contrast, &tails, ctx)? {
            let interval = interval_of(values[1], values[0], values[2], level);
            return Ok((
                interval,
                ProviderIntervalSimulation::exact(ctx.composition_interval_draws()),
            ));
        }
        let arms = contrast.arms.len();
        let draws = ctx.composition_interval_draws();
        // The draws of every arm, one row per draw and one column per arm.
        let held = word(draws).saturating_mul(word(arms)).saturating_mul(16);
        let _lease = ctx
            .acquire_admission(0, held)
            .map_err(|error| admission_refusal(error, "draws of the interval"))?;
        let mut rows = vec![0.0; draws.saturating_mul(arms)];
        for (arm_index, arm) in contrast.arms.iter().enumerate() {
            check_cancelled(ctx)?;
            let interventions: Vec<(&str, f64)> =
                arm.interventions.iter().map(|(name, value)| (name.as_str(), *value)).collect();
            let batch = self.draw(&interventions, draws, ctx).map_err(interval_basis_remedy)?;
            let column = batch.column(position).map_err(execution_refusal)?;
            for (row, value) in column.iter().enumerate() {
                rows[row * arms + arm_index] = *value;
            }
        }
        let law = DrawsLaw::new(rows, arms, None, AlignmentKey::Unaligned)
            .map_err(interval_law_refusal)?;
        let functional =
            LinearFunctional::new(contrast.arms.iter().map(|arm| arm.weight).collect(), 0.0)
                .map_err(interval_law_refusal)?;
        let settings =
            EmpiricalSettings::new(SIMULATION_ERROR_CONFIDENCE).map_err(interval_law_refusal)?;
        let central = law
            .central_interval(&functional, level, &settings, ctx)
            .map_err(interval_law_refusal)?;
        let median = law
            .quantile_statement(&functional, 0.5, &settings, ctx)
            .map_err(interval_law_refusal)?;
        let (lower, median, upper) =
            (bracketed(central.lower())?, bracketed(&median)?, bracketed(central.upper())?);
        let interval = interval_of(median.point(), lower.point(), upper.point(), level);
        let simulation = ProviderIntervalSimulation {
            draws,
            confidence: SIMULATION_ERROR_CONFIDENCE,
            exact: false,
            point: Some((median.lower(), median.upper())),
            lower: Some((lower.lower(), lower.upper())),
            upper: Some((upper.lower(), upper.upper())),
        };
        Ok((interval, simulation))
    }

    /// The declared quantiles of the one law the contrast is, at `probabilities`, when the
    /// contrast is the outcome of a single arm of weight one, the law that produces the outcome
    /// declares its quantile operation and the arm sets every parent of that law. `None` when
    /// any of those fails: the draws then answer.
    #[allow(clippy::float_cmp, reason = "one arm of the contrast has weight exactly one")]
    fn declared_quantiles(
        &self,
        contrast: &MeanContrast,
        probabilities: &[f64],
        ctx: &ExecutionContext,
    ) -> Result<Option<Vec<f64>>, MechanismCompositionRefusal> {
        let [arm] = contrast.arms.as_slice() else { return Ok(None) };
        if arm.weight != 1.0 {
            return Ok(None);
        }
        let Ok(law) = self.law_of(&contrast.outcome) else { return Ok(None) };
        if !law.description().operations.quantile {
            return Ok(None);
        }
        let mut parents = Vec::new();
        for parent in &law.declaration().parents {
            let Some((_, value)) = arm.interventions.iter().find(|(name, _)| name == parent) else {
                return Ok(None);
            };
            parents.push((parent.as_str(), *value));
        }
        // An intervention on the outcome itself replaces the law.
        if arm.interventions.iter().any(|(name, _)| *name == contrast.outcome) {
            return Ok(None);
        }
        self.conditional_run(
            &contrast.outcome,
            ProviderLawOperation::Quantile,
            &parents,
            probabilities,
            ctx,
        )
        .map(Some)
    }

    /// The closed form the law that produces `variable` was verified against, as the closed
    /// form composition describes it. The form belongs to the law only when its verification
    /// presented it and the executor agreed with it at the probe points.
    ///
    /// # Errors
    /// A variable that is not a provider law, or a law whose declaration carries no closed
    /// form (`provider_law_closed_form_absent`): the law is reached through its own
    /// operations, and no form is fitted to its draws.
    pub fn closed_form(
        &self,
        variable: &str,
    ) -> Result<MechanismForm, MechanismCompositionRefusal> {
        let law = self.law_of(variable)?;
        law.closed_form_model().map_err(one)?.ok_or_else(|| closed_form_absent(variable))
    }

    /// Rebuild the composition from closed forms alone.
    ///
    /// # Errors
    /// Always a refusal. A provider law without a verified closed form is
    /// `provider_law_closed_form_absent`; when every law has one, a closed-form composition
    /// carries no provider, version, snapshot or request identity, so its results would read as
    /// native, and the request is `provider_law_origin_not_preserved`.
    pub fn into_closed_form_composition(
        &self,
    ) -> Result<PreparedMechanismComposition, MechanismCompositionRefusal> {
        for variable in self.provider_variables() {
            self.closed_form(variable)?;
        }
        Err(one(ExternalRefusal::new(
            antecedent_core::reason_code!("mechanism_composition_incoherent"),
            "compose",
            antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_ORIGIN_NOT_PRESERVED,
        )
        .with_offending(self.provider_variables().join(", "))
        .with_expected("the provider, version, snapshot and request identity of each law")
        .with_supplied("a closed-form composition, which names none of them")
        .with_remedy(
            "keep the composition as a provider composition, or declare the mechanisms as \
             analyst-written closed forms and acknowledge them as declared",
        )))
    }
}

fn closed_form_absent(variable: &str) -> MechanismCompositionRefusal {
    one(ExternalRefusal::new(
        antecedent_core::reason_code!("route_not_supported"),
        "compose",
        antecedent_core::reason_details::mechanism_composition::PROVIDER_LAW_CLOSED_FORM_ABSENT,
    )
    .with_offending(variable.to_owned())
    .with_expected("a closed form in the declaration, presented when the law was verified")
    .with_remedy(
        "declare the closed form's digest and verify the law with verify_provider_law_with_closed_form",
    ))
}

fn parents_mismatch(
    variable: &str,
    declared: &[String],
    stated: &[(&str, f64)],
) -> MechanismCompositionRefusal {
    one(ExternalRefusal::new(
        antecedent_core::reason_code!("graph_invalid"),
        "execute",
        antecedent_core::reason_details::mechanism_composition::PARENTS_DECLARED_GRAPH_MISMATCH,
    )
    .with_offending(variable.to_owned())
    .with_expected(declared.join(", "))
    .with_supplied(stated.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(", ")))
}

#[cfg(test)]
mod tests {
    use antecedent_model::compose::ContrastArm;

    use super::*;

    #[test]
    fn operation_question_canonicalizes_declared_pair_sets() {
        // A mask over whole (variable, value) pairs distinguishes reassignments.
        // This is the question before evaluation, which refuses repeated variables.
        let alphabet = [("A", 1.0), ("A", 2.0), ("B", 1.0), ("B", 2.0)];
        let mut cases = Vec::new();
        for length in 0..=3 {
            for mut word in 0..4_usize.pow(length) {
                let mut pairs = Vec::new();
                let mut mask = 0_u8;
                for _ in 0..length {
                    mask |= 1 << (word % 4);
                    pairs.push(alphabet[word % 4]);
                    word /= 4;
                }
                for rows in [9, 10] {
                    let digest = operation_question("plan", "sample_in", |d| {
                        declare_sample(d, &pairs, rows);
                    });
                    cases.push(((mask, rows), digest));
                }
            }
        }
        assert_eq!(cases.len(), 170);
        crate::identity_laws::injective(&cases, |case| case.0, |case| Some(case.1));
    }

    fn arm(weight: f64, interventions: &[(&str, f64)]) -> ContrastArm {
        ContrastArm {
            weight,
            interventions: interventions.iter().map(|(n, v)| ((*n).to_owned(), *v)).collect(),
        }
    }

    fn contrast(outcome: &str, arms: Vec<ContrastArm>) -> MeanContrast {
        MeanContrast { outcome: outcome.to_owned(), arms }
    }

    #[test]
    fn the_interval_question_follows_the_plan_the_contrast_the_level_and_the_draws() {
        let base =
            contrast("Y", vec![arm(1.0, &[("A", 1.0), ("B", 2.0)]), arm(-1.0, &[("A", 0.0)])]);
        let question = interval_question("plan", &base, 0.95, 100);
        assert_eq!(question, interval_question("plan", &base, 0.95, 100));

        // The interventions of one arm are a set: their listing order is not part of the question.
        let listed_again =
            contrast("Y", vec![arm(1.0, &[("B", 2.0), ("A", 1.0)]), arm(-1.0, &[("A", 0.0)])]);
        assert_eq!(question, interval_question("plan", &listed_again, 0.95, 100));

        // The arms are ordered: the i-th weight belongs to the i-th arm.
        let swapped =
            contrast("Y", vec![arm(-1.0, &[("A", 0.0)]), arm(1.0, &[("A", 1.0), ("B", 2.0)])]);
        assert_ne!(question, interval_question("plan", &swapped, 0.95, 100));

        // Arms are ordered. Interventions of one arm are a set. The level is a bit pattern.
        crate::identity_laws::ordered_laws(
            &[
                arm(1.0, &[("A", 1.0)]),
                arm(-1.0, &[("B", 2.0)]),
                arm(0.5, &[("A", 0.0), ("C", 3.0)]),
            ],
            |arms| Some(interval_question("plan", &contrast("Y", arms.to_vec()), 0.95, 100)),
        );
        crate::identity_laws::set_laws(&[("A", 1.0), ("B", 2.0), ("C", 0.5)], |pairs| {
            let interventions: Vec<(String, f64)> =
                pairs.iter().map(|(name, value)| ((*name).to_owned(), *value)).collect();
            Some(interval_question(
                "plan",
                &contrast("Y", vec![arm_owned(1.0, interventions)]),
                0.95,
                100,
            ))
        });
        crate::identity_laws::bit_exact(|level| Some(interval_question("plan", &base, level, 100)));
        crate::identity_laws::injective(
            &crate::identity_laws::ADVERSARIAL_TEXT,
            |parts| *parts,
            |(plan, outcome)| {
                Some(interval_question(plan, &contrast(outcome, base.arms.clone()), 0.95, 100))
            },
        );
    }

    fn arm_owned(weight: f64, interventions: Vec<(String, f64)>) -> ContrastArm {
        ContrastArm { weight, interventions }
    }

    #[test]
    fn the_draw_count_is_part_of_the_interval_program_and_nothing_else_is_moved() {
        let base = contrast("Y", vec![arm(1.0, &[("A", 1.0)])]);
        let program = |draws: usize| {
            crate::analysis::supplied_terminal::lower_family(
                ProgramCell::ProviderCompositionInterval,
                "interval_in",
                interval_question("plan", &base, 0.95, draws),
            )
            .expect("the interval program declares its operators")
            .identity()
        };
        assert_eq!(program(100), program(100));
        assert_ne!(program(100), program(200), "two draw counts, two programs");
        // The provider composition family's own question does not take the setting.
        let operation = |plan: &str| {
            let mut declaration = Declaration::new(QUESTION_TAG);
            declaration.field("operation", "sample_in").field("plan", plan);
            declaration.finish()
        };
        assert_eq!(operation("plan"), operation("plan"));
    }

    fn composition_shell(identity: &str) -> PreparedProviderComposition {
        use antecedent_contract::mechanism_composition::{
            DependenceDeclaration, MechanismCompositionPlan,
        };
        PreparedProviderComposition {
            plan: MechanismCompositionPlan {
                target_population_id: "target".into(),
                target_regime_id: "regime".into(),
                mechanisms: Vec::new(),
                edges: Vec::new(),
                admissions: Vec::new(),
                dependence: DependenceDeclaration::Unknown,
                admit_declared_mechanisms: false,
            },
            variables: Vec::new(),
            nodes: Vec::new(),
            model: antecedent_model::compile::CompiledCausalModel::compile(
                crate::Dag::with_variables(1),
            )
            .expect("an empty model"),
            identity: identity.to_owned(),
        }
    }

    /// `enter`: the question is the plan identity and the operation's declared inputs.
    #[test]
    fn site_provider_composition_enter_binds_the_plan_and_the_declared_inputs() {
        let ctx = ExecutionContext::for_tests(1);
        let operation_id = |operation: &'static str| {
            composition_shell("plan").enter(operation, |_| {}, &ctx).unwrap().1.identity().unwrap()
        };
        assert_eq!(operation_id("sample_in"), operation_id("sample_in"));
        assert_ne!(operation_id("sample_in"), operation_id("mean_in"));
        let entered = |plan: &str, pairs: &[(&str, f64)], rows: usize| {
            composition_shell(plan)
                .enter("sample_in", |declaration| declare_sample(declaration, pairs, rows), &ctx)
                .ok()
                .and_then(|(_, publication)| publication.identity())
        };
        crate::identity_laws::set_laws(&[("A", 1.0), ("B", 2.0), ("C", 0.5)], |pairs| {
            entered("plan", pairs, 4)
        });
        // Plan text and the intervention name are separate fields. Pairs that collide
        // when concatenated, plus a repeated base, must agree exactly when both fields agree.
        let framed = [("ab", "c"), ("a", "bc"), ("a:b", "c"), ("a", ":bc"), ("ab", "c")];
        crate::identity_laws::injective(
            &framed,
            |parts| *parts,
            |(plan, name)| entered(plan, &[(name, 1.0)], 4),
        );
        crate::identity_laws::ordered_laws(&[4_usize, 5, 6], |rows| {
            let draws = rows.iter().fold(0, |acc, row| acc * 10 + row);
            entered("plan", &[("A", 1.0)], draws)
        });
    }
}
