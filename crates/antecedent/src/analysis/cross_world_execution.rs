//! General cross-world selective execution through the analysis facade.
//!
//! One staged pipeline (mechanism fitting, factual abduction, exogenous draws,
//! action-specific prediction, summary) executes a fully declared static SCM
//! over finite variables (an exogenous term may feed several mechanisms) and,
//! as its fixed-population temporal row, the two-slice additive linear SCM.
//! Which quantities are executed, which keep their own
//! theorem-scoped route and which are closed is the checked capability matrix
//! ([`capability_matrix`], [`decide_capability`]); a request outside it is a
//! scientific refusal that names the unmet prerequisite, never a cache miss.
//!
//! * **Execute / seal** ([`CrossWorldExecution::seal`]) enumerates each unit's
//!   exogenous posterior exactly and evaluates every named world under the
//!   same posterior states, so natural and path-specific contrasts and joint
//!   events are computed from coupled worlds only. Independent per-world noise
//!   is never paired as a counterfactual joint law: that decision is the one
//!   joint-law rule, `antecedent_contract::check_propagation`.
//! * **Reuse** ([`FiniteScmExecutor`]) keeps each unit's abduction under its
//!   canonical dependency identity: an action-only change reuses it, a changed
//!   evidence, mechanism parameter, structure, population or history rebuilds
//!   it. Observed work counters name what ran.
//! * **Export / consume** seal the declarations, the shared exogenous states
//!   and the numbers into `cross_world_execution_v1`; consume replays them with
//!   a fresh executor and returns it warm for a supported resume.
//!
//! # What a value means
//!
//! A value is a `point_only` result of exact enumeration under a declared
//! model. Mechanism adequacy is a named premise, not a check. Interval and
//! posterior readings are not supported ([`CrossWorldExecution::interval`] and
//! [`CrossWorldExecution::posterior`] refuse): the whole abduction-action-
//! prediction path has no measured coverage record, and the calibration design
//! that would open it is recorded in `docs/cross-world-execution.md`.
//!
//! # Whole-path uncertainty
//!
//! [`CrossWorldExecution::whole_path_uncertainty`] derives, from the executed
//! row, which uncertainty sources the abduction-action-prediction path has, which
//! it propagates and how: the structural premise (declared, not propagated), the
//! exogenous posterior (exact by enumeration; the predictive variance of each
//! unit's quantity under it), the sampling of units (a declared
//! [`UnitSampling`], refused when undeclared) and the enumeration arithmetic.
//! The two spreads are for two estimands and are never added. The account is a
//! sealed sibling of the execution artifact, not a field of its wire: it is a
//! pure function of the execution's request and result and the declared unit
//! sampling, so a fresh consumer consumes the execution artifact and derives it
//! again ([`WholePathAccount::verify_against`]), refusing a stored account that
//! does not match.
//!
//! **Refresh.** New factual evidence is new units: the execution is sealed
//! again, and the account is **recomputed** (every unit's spread, the standard
//! errors and the identity); the declared [`UnitSampling`] is **kept** by being
//! passed again; an account is **refused** for a sampled or transported request
//! and for units with shared evidence declared independent.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub use super::mechanism_exports::counterfactual_crate::selective::whole_path_uncertainty::{
    SourceAccount, SourceTreatment, UncertaintySource, UnitSampling, UnitSpread,
    WHOLE_PATH_UNCERTAINTY_VERSION, WholePathUncertainty, derive_whole_path_uncertainty,
};
pub use super::mechanism_exports::counterfactual_crate::selective::{
    CapabilityStatus, ConditioningKind, CouplingKind, CrossWorldExecutionError, CrossWorldRefusal,
    EnvelopeMember, EvidenceKind, ExecutionReceipt, ExecutionStage, ExogenousInference,
    ExogenousVariable, FactualUnit, FiniteEnvelopeResult, FiniteExecutionRequest,
    FiniteExecutionResult, FiniteQuantity, FiniteScm, FiniteScmExecutor, FiniteVariable,
    FiniteWorld, HistoryKind, InterventionKind, MatrixDecision, MatrixRefusal, MatrixRequest,
    MatrixRow, ModelClass, NoiseCoupling, PopulationKind, QuantityClass, RetainedAbduction,
    StageReceipt, StageStatus, TemporalExecution, TemporalExecutor, UnitAnswer, UnitEnvelope,
    WorkCounters, WorldAtom, WorldRoute, decide as decide_capability, rows as capability_matrix,
    stream_identity,
};
pub use antecedent_io::cross_world_execution_artifact::{
    CROSS_WORLD_EXECUTION_ARTIFACT_VERSION, CrossWorldExecutionArtifact,
    CrossWorldExecutionArtifactError, CrossWorldExecutionIdentity, CrossWorldExecutionMeta,
    CrossWorldExecutionRefusalWire,
};

use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::ExecutionContext;

/// The question of one resume: the sealed receipt and the request by its wire (units as a set,
/// worlds in order).
fn resume_question(receipt_digest: &str, request: &FiniteExecutionRequest) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.cross_world_execution.resume.v2");
    declaration.field("receipt", receipt_digest).field(
        "request",
        &Wire(&antecedent_io::cross_world_execution_artifact::request_wire(request)),
    );
    declaration.finish()
}

/// The question of one whole-path derivation: the sealed receipt and the declared unit sampling.
fn whole_path_question(receipt_digest: &str, unit_sampling: UnitSampling) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.cross_world_execution.whole_path.v2");
    declaration.field("receipt", receipt_digest).field("unit_sampling", unit_sampling.name());
    declaration.finish()
}

pub(super) fn support_refusal(error: antecedent_core::NotSupported) -> CrossWorldExecutionError {
    CrossWorldExecutionError::Refused(Box::new(CrossWorldRefusal {
        refusal: antecedent_contract::StructuredRefusal::new(error.code(), "execute", error.detail),
        missing: error.missing,
    }))
}

/// A sealed or consumed cross-world execution.
#[derive(Debug)]
pub struct CrossWorldExecution {
    artifact: CrossWorldExecutionArtifact,
}

fn closed_reading(
    code: &'static str,
    reading: &'static str,
    detail: &'static str,
) -> CrossWorldExecutionRefusalWire {
    CrossWorldExecutionRefusalWire {
        code: code.to_owned(),
        stage: "execute".to_owned(),
        detail: detail.to_owned(),
        offending: Some(reading.to_owned()),
        remedy: Some(
            "an interval needs the declared unit sampling (the fixed units or an independent \
             sample of a population): read it with measured_interval, which reports the \
             interval with its calibration status. A posterior statement has no parameter \
             uncertainty to describe: with declared mechanisms the exogenous posterior is \
             exact (docs/cross-world-execution.md)"
                .to_owned(),
        ),
        missing: Vec::new(),
    }
}

impl CrossWorldExecution {
    /// The answer an artifact holds.
    pub(crate) const fn from_artifact(artifact: CrossWorldExecutionArtifact) -> Self {
        Self { artifact }
    }

    /// Execute `request` with a fresh executor and seal the answer.
    ///
    /// # Errors
    /// A typed refusal (matrix, coupling, readings, population, history,
    /// refuted evidence), cancellation or a format bound.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_cross_world_execution(request.into(), ctx)?.seal(ctx) for the CrossWorldFiniteExecution route"
    )]
    pub fn seal(
        request: &FiniteExecutionRequest,
        ctx: &ExecutionContext,
    ) -> Result<Self, CrossWorldExecutionArtifactError> {
        CrossWorldExecutionArtifact::seal_kernel(request, ctx).map(|artifact| Self { artifact })
    }

    /// Consume exported bytes by replaying them with a fresh executor.
    ///
    /// # Errors
    /// Corruption, another version, a changed identity, numbers or states that
    /// do not replay, a refusal or cancellation.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&CrossWorldExecutionIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, CrossWorldExecutionArtifactError> {
        CrossWorldExecutionArtifact::from_bytes_in(bytes, expected, ctx)
            .map(|artifact| Self { artifact })
    }

    /// The answer.
    #[must_use]
    pub fn result(&self) -> &FiniteExecutionResult {
        self.artifact.result()
    }

    /// The identity digests of the declarations and stages.
    #[must_use]
    pub fn identity(&self) -> &CrossWorldExecutionIdentity {
        self.artifact.identity()
    }

    /// The sealed artifact.
    #[must_use]
    pub fn artifact(&self) -> &CrossWorldExecutionArtifact {
        &self.artifact
    }

    /// The sealed artifact, by value.
    #[must_use]
    pub fn into_artifact(self) -> CrossWorldExecutionArtifact {
        self.artifact
    }

    /// Serialize through the checksummed container.
    ///
    /// # Errors
    /// An empty id, an encoding failure or an oversized payload.
    pub fn to_bytes(&self, artifact_id: &str) -> Result<Vec<u8>, CrossWorldExecutionArtifactError> {
        self.artifact.to_bytes(artifact_id)
    }

    /// Run a further request through the verified executor: an action-only
    /// change reuses the abduction this execution verified.
    ///
    /// # Errors
    /// As [`FiniteScmExecutor::execute`].
    pub fn resume(
        &mut self,
        request: &FiniteExecutionRequest,
        ctx: &ExecutionContext,
    ) -> Result<FiniteExecutionResult, CrossWorldExecutionError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::CrossWorldFiniteScmResume,
            "CrossWorldExecution::resume",
            resume_question(&self.artifact.identity().receipt_digest, request),
        )
        .map_err(support_refusal)?;
        publication.finish(self.artifact.executor_mut().execute_kernel(request, &scoped))
    }

    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    /// An interval for the quantity without a declared unit sampling.
    ///
    /// # Errors
    /// Always: `sampling_dependence_unknown`
    /// (`cross_world_execution.no_interval_method`); read the interval of a named
    /// unit sampling with `measured_interval`.
    pub fn interval(&self) -> Result<(f64, f64), CrossWorldExecutionRefusalWire> {
        Err(closed_reading(
            antecedent_core::reason_code!("sampling_dependence_unknown"),
            "interval",
            antecedent_core::reason_details::cross_world_execution::NO_INTERVAL_METHOD,
        ))
    }

    #[allow(
        clippy::result_large_err,
        reason = "a refusal is the cold path of a once-per-call check; boxing the error would change the public error type"
    )]
    /// A posterior statement for the quantity. Refused.
    ///
    /// # Errors
    /// Always: `uncertainty_representation_insufficient`
    /// (`cross_world_execution.no_posterior_method`).
    pub fn posterior(&self) -> Result<(f64, f64), CrossWorldExecutionRefusalWire> {
        Err(closed_reading(
            antecedent_core::reason_code!("uncertainty_representation_insufficient"),
            "posterior",
            antecedent_core::reason_details::cross_world_execution::NO_POSTERIOR_METHOD,
        ))
    }
}

/// What an inspection of a whole-path account shows.
#[derive(Clone, Debug, PartialEq)]
pub struct WholePathInspection {
    /// Always `uncalibrated_spread`: no interval or posterior reading is supported.
    pub label: &'static str,
    /// The declared unit sampling.
    pub unit_sampling: &'static str,
    /// Mean of the unit values.
    pub value: f64,
    /// `(source, treatment)` in the fixed source order.
    pub sources: Vec<(&'static str, String)>,
    /// Standard error of the realized-outcome mean about the mean of the unit
    /// probabilities.
    pub realized_mean_standard_error: f64,
    /// Standard error of the mean unit probability as a population-mean
    /// estimate, when determined.
    pub unit_mean_standard_error: Option<f64>,
    /// Identity of the account.
    pub identity: String,
}

/// The whole-path uncertainty of an executed cross-world row, bound to the
/// execution it was derived from.
#[derive(Clone, Debug, PartialEq)]
pub struct WholePathAccount {
    uncertainty: WholePathUncertainty,
    execution_receipt_digest: String,
}

impl WholePathAccount {
    /// The derived account.
    #[must_use]
    pub const fn uncertainty(&self) -> &WholePathUncertainty {
        &self.uncertainty
    }

    /// The receipt digest of the execution the account stands on.
    #[must_use]
    pub fn execution_receipt_digest(&self) -> &str {
        &self.execution_receipt_digest
    }

    /// Derive the account again from `execution` and require it to equal this
    /// one: a stored account of other units, mechanisms, quantity or unit
    /// sampling is refused, never annotated.
    ///
    /// # Errors
    /// Every refusal of [`CrossWorldExecution::whole_path_uncertainty`] and a
    /// `cross_world_uncertainty.account_mismatch` refusal for an account that
    /// differs from the derivation.
    pub fn verify_against(
        &self,
        execution: &CrossWorldExecution,
        ctx: &ExecutionContext,
    ) -> Result<(), CrossWorldExecutionError> {
        let fresh = execution.derive_path_account(self.uncertainty.unit_sampling, ctx)?;
        if fresh != *self {
            return Err(CrossWorldExecutionError::Refused(Box::new(CrossWorldRefusal {
                refusal: antecedent_contract::StructuredRefusal::new(
                    antecedent_core::reason_code!("invalid_argument"),
                    "cross_world_uncertainty",
                    antecedent_core::reason_details::cross_world_uncertainty::ACCOUNT_MISMATCH,
                )
                .with_remedy(
                    "derive the account from the consumed execution; a stored account is \
                     never trusted",
                ),
                missing: Vec::new(),
            })));
        }
        Ok(())
    }

    /// Plain-data summary for inspection.
    #[must_use]
    pub fn inspect(&self) -> WholePathInspection {
        let u = &self.uncertainty;
        WholePathInspection {
            label: u.label,
            unit_sampling: u.unit_sampling.name(),
            value: u.value,
            sources: u
                .sources
                .iter()
                .map(|a| (a.source.name(), format!("{:?}", a.treatment)))
                .collect(),
            realized_mean_standard_error: u.realized_mean_standard_error(),
            unit_mean_standard_error: u.unit_mean_standard_error(),
            identity: u.identity.clone(),
        }
    }
}

impl CrossWorldExecution {
    /// Derive the whole-path uncertainty of this execution under a declared unit
    /// sampling.
    ///
    /// The derivation re-abduces and re-predicts every unit from the sealed
    /// request and requires every unit value and the mean to equal the executed
    /// result bit for bit. Every spread carries the label `uncalibrated_spread`;
    /// [`Self::interval`] and [`Self::posterior`] stay closed.
    ///
    /// # Errors
    /// Undeclared unit sampling, a sampled or transported request, a coupling the
    /// joint-law rule does not support, units with shared evidence declared
    /// independent, an exceeded bound, or cancellation.
    pub fn whole_path_uncertainty(
        &self,
        unit_sampling: UnitSampling,
        ctx: &ExecutionContext,
    ) -> Result<WholePathAccount, CrossWorldExecutionError> {
        let (scoped, publication) = enter_family(
            ctx,
            ProgramCell::CrossWorldWholePathSpread,
            "CrossWorldExecution::whole_path_uncertainty",
            whole_path_question(&self.artifact.identity().receipt_digest, unit_sampling),
        )
        .map_err(support_refusal)?;
        publication.finish(self.derive_path_account(unit_sampling, &scoped))
    }

    pub(super) fn derive_path_account(
        &self,
        unit_sampling: UnitSampling,
        ctx: &ExecutionContext,
    ) -> Result<WholePathAccount, CrossWorldExecutionError> {
        let uncertainty = derive_whole_path_uncertainty(
            self.artifact.request(),
            self.artifact.result(),
            unit_sampling,
            ctx,
        )?;
        Ok(WholePathAccount {
            uncertainty,
            execution_receipt_digest: self.artifact.identity().receipt_digest.clone(),
        })
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(level: u8, unit_names: [&str; 2]) -> FiniteExecutionRequest {
        let scm = FiniteScm {
            population: "pop-a".to_owned(),
            history: "regime-1".to_owned(),
            exogenous: vec![ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.6, 0.4] }],
            variables: vec![FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            }],
        };
        FiniteExecutionRequest {
            evidence_history: scm.history.clone(),
            scm,
            units: unit_names
                .iter()
                .map(|name| FactualUnit { unit: (*name).to_owned(), observed: vec![(0, 1)] })
                .collect(),
            worlds: vec![FiniteWorld {
                name: "do_x".to_owned(),
                interventions: vec![(0, level)],
                routes: vec![],
            }],
            quantity: FiniteQuantity::Probability(WorldAtom { world: 0, variable: 0, level: 0 }),
            coupling: NoiseCoupling::SharedAbducedExogenous,
            exogenous: ExogenousInference::ExactEnumeration,
            target_population: None,
            reading: antecedent_contract::RequestedReading::Point,
        }
    }

    #[test]
    fn the_resume_question_reads_the_receipt_and_the_request() {
        let base = resume_question("r1", &request(0, ["a", "b"]));
        assert_eq!(base, resume_question("r1", &request(0, ["a", "b"])));
        assert_ne!(base, resume_question("r2", &request(0, ["a", "b"])));
        assert_ne!(base, resume_question("r1", &request(1, ["a", "b"])));
        assert_ne!(base, resume_question("r1", &request(0, ["a", "c"])));
    }

    #[test]
    fn the_whole_path_question_reads_the_receipt_and_the_sampling() {
        let base = whole_path_question("r1", UnitSampling::FixedUnits);
        assert_eq!(base, whole_path_question("r1", UnitSampling::FixedUnits));
        assert_ne!(base, whole_path_question("r2", UnitSampling::FixedUnits));
        assert_ne!(base, whole_path_question("r1", UnitSampling::IndependentSample));
    }
}
