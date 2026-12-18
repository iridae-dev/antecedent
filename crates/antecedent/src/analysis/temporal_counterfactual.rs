//! Fixed-population temporal counterfactual and the unsupported transported route.
//!
//! One cell is supported: on a fixed, fully observed, Markovian two-slice DAG with
//! linear-Gaussian additive-noise mechanisms, each unit's exogenous history is abduced once from
//! its factual trajectory and **both** named two-step action histories are replayed against that
//! same history ([`TemporalCounterfactual::evaluate`]). The answer is a point: per-unit final
//! outcomes in both worlds and their sample mean contrast, with a shared-abduction receipt that
//! an independent consumer replays ([`TemporalCounterfactual::consume`]).
//!
//! The transported path-specific counterfactual is **not supported**:
//! [`transported_path_specific`] never evaluates, it reports exactly which prerequisite gate is
//! missing and which regime factors are absent. Neither a transported mean nor a source
//! counterfactual alone supports their composition.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::convert::Infallible;

use antecedent_core::ExecutionContext;
#[allow(deprecated, reason = "the retired ceiling stays exported until it is removed")]
pub use antecedent_counterfactual::temporal_cross_world::MAX_UNITS;
pub use antecedent_counterfactual::temporal_cross_world::{
    MAX_HORIZON, MAX_WORLDS, MECHANISM_CLASS, SharedAbductionReceipt, TemporalCounterfactualResult,
    TemporalNode,
};
pub use antecedent_counterfactual::transported_gate::{
    PopulationRole, RegimeFactorKey, TransportedCounterfactualGate,
    TransportedCounterfactualPrerequisites, TransportedCounterfactualRefusal,
    refuse_transported_counterfactual,
};
use antecedent_io::temporal_counterfactual_artifact as temporal_counterfactual_wire;
pub use temporal_counterfactual_wire::{
    ActionHistoryWire, FactualUnitWire, FitWire, MechanismWire, ReceiptWire, RefusalWire,
    SelectiveTemporalReport, TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION,
    TemporalCounterfactualArtifact, TemporalCounterfactualArtifactError,
    TemporalCounterfactualIdentity, TemporalCounterfactualReportWire,
    TemporalCounterfactualRequestWire, TemporalGraphWire, UnitOutcomeWire, WitnessWire,
};

pub use antecedent_counterfactual::temporal_cross_world::general::{
    GeneralAbductionReceipt, GeneralTemporalResult,
};
pub use antecedent_io::temporal_counterfactual_general_artifact::{
    GENERAL_TEMPORAL_COUNTERFACTUAL_ARTIFACT_VERSION, GeneralFactualUnitWire, GeneralFitWire,
    GeneralMechanismWire, GeneralTemporalCounterfactualArtifact,
    GeneralTemporalCounterfactualArtifactError, GeneralTemporalIdentity, GeneralTemporalReportWire,
    GeneralTemporalRequestWire, GeneralWorldWire,
};

use crate::analysis::supplied_identity::{Declaration, Wire};
use crate::analysis::supplied_terminal::enter_family;
use crate::error::CausalError;
use crate::planner::lowered::ProgramCell;

/// Kind of the study-container node that holds the encoding.
const FAMILY_KIND: &str = "temporal-counterfactual";

/// Kind of the study-container node that holds a general temporal counterfactual.
const GENERAL_KIND: &str = "general-temporal-counterfactual";

/// The question of one temporal request under the family `tag`: the request by its wire.
fn request_question(tag: &str, request: &TemporalCounterfactualRequestWire) -> [u8; 32] {
    let mut declaration = Declaration::new(tag);
    declaration.field("request", &Wire(request));
    declaration.finish()
}

/// Execute a request through a selective temporal executor, reusing a retained abduction whose
/// key matches, and report it as the one-shot evaluator would.
///
/// Published as `temporal.temporal_selective_execution`: the per-unit final outcomes under
/// both named action histories and their mean contrast, bit-identical to the one-shot evaluator.
///
/// # Errors
/// The support refusal of the unit in a release build; the limits of the request; the one-shot
/// evaluator's refusals or cancellation.
pub fn execute_selective(
    executor: &mut antecedent_counterfactual::selective::TemporalExecutor,
    request: &TemporalCounterfactualRequestWire,
    ctx: &ExecutionContext,
) -> Result<SelectiveTemporalReport, TemporalCounterfactualArtifactError> {
    let (scoped, publication) = enter_family(
        ctx,
        ProgramCell::TemporalSelectiveExecution,
        "temporal_counterfactual::execute_selective",
        request_question("antecedent.temporal_selective_execution.v2", request),
    )
    .map_err(|error| {
        TemporalCounterfactualArtifactError::Refused(Box::new(RefusalWire {
            code: error.code().to_owned(),
            stage: "execute".to_owned(),
            detail: antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED.to_owned(),
            offending: None,
            remedy: Some(error.to_string()),
            witness: None,
        }))
    })?;
    publication.finish(temporal_counterfactual_wire::execute_selective(executor, request, &scoped))
}

/// Stage id reported on a cancellation raised by this cell.
pub const STAGE_TEMPORAL_COUNTERFACTUAL: &str = "temporal_counterfactual";

/// A sealed or consumed temporal counterfactual answer.
#[derive(Clone, Debug, PartialEq)]
pub struct TemporalCounterfactual {
    artifact: TemporalCounterfactualArtifact,
}

/// The immutable request and its lowered program. No numerical result is cached.
pub struct PreparedTemporalCounterfactual {
    request: TemporalCounterfactualRequestWire,
    family: crate::analysis::supplied_terminal::PreparedFamily,
}

impl PreparedTemporalCounterfactual {
    /// Inspect the program without fitting.
    #[must_use]
    pub fn lowered(&self) -> &crate::planner::lowered::LoweredProgram {
        self.family.lowered()
    }

    /// Execute the retained request under the current support and resource limits.
    ///
    /// # Errors
    /// The same scientific and operational refusals as [`TemporalCounterfactual::evaluate`].
    pub fn run(
        &self,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<TemporalCounterfactual, TemporalCounterfactualArtifactError> {
        TemporalCounterfactual::run_request(&self.request, ctx, Some(&self.family))
    }
}

impl TemporalCounterfactual {
    /// Bind one request and its program identity without executing it.
    ///
    /// # Errors
    /// Re-entry from a lowered dispatch, or a program that cannot be declared.
    pub fn prepare(
        request: TemporalCounterfactualRequestWire,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<PreparedTemporalCounterfactual, crate::CausalError> {
        crate::analysis::supplied_terminal::admit_compile(ctx)?;
        let family = crate::analysis::supplied_terminal::PreparedFamily::new(
            ProgramCell::TemporalFixedPopulation,
            "TemporalCounterfactual::evaluate",
            request_question("antecedent.temporal_fixed_population.v2", &request),
        )?;
        Ok(PreparedTemporalCounterfactual { request, family })
    }

    /// Abduce each unit once, replay both action histories against that history, and seal the
    /// answer with its shared-abduction receipt.
    ///
    /// # Errors
    /// `route_not_supported` (`temporal_counterfactual.unpaired_histories`, `.time_misaligned`,
    /// `.shared_history_missing`, `.latent_confounding`, `.refuting_history`), `invalid_argument`
    /// (`.horizon_exceeded`, `.invalid_graph`, `.fit_mismatch`, `.history_name_invalid`,
    /// `.non_finite_history`), `execution_resource_limit` (`.execution_budget_exceeded`: the units' work or
    /// memory exceeds the context's composition work limit or memory limit; the number of units
    /// has no fixed limit) or cancellation. A refusal retains its witness in
    /// [`RefusalWire::witness`].
    pub fn evaluate(
        request: &TemporalCounterfactualRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        Self::run_request(request, ctx, None)
    }

    fn run_request(
        request: &TemporalCounterfactualRequestWire,
        ctx: &ExecutionContext,
        prepared: Option<&crate::analysis::supplied_terminal::PreparedFamily>,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        let (scoped, publication) = match prepared {
            Some(family) => family.enter(ctx),
            None => enter_family(
                ctx,
                ProgramCell::TemporalFixedPopulation,
                "TemporalCounterfactual::evaluate",
                request_question("antecedent.temporal_fixed_population.v2", request),
            ),
        }
        .map_err(|error| {
            TemporalCounterfactualArtifactError::Refused(Box::new(RefusalWire {
                code: error.code().to_owned(),
                stage: "evaluate".to_owned(),
                detail: antecedent_core::reason_details::evidence_ledger::SUPPORT_NOT_EARNED
                    .to_owned(),
                offending: None,
                remedy: Some(error.to_string()),
                witness: None,
            }))
        })?;
        publication.finish(
            TemporalCounterfactualArtifact::seal(request, &scoped)
                .map(|artifact| Self { artifact }),
        )
    }

    /// Consume an exported artifact by recomputing both worlds.
    ///
    /// `expected` is an identity the consumer retained independently; a changed action time,
    /// unit history, snapshot or mechanism fit is refused even when the artifact was resealed.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, a stored outcome or receipt
    /// that does not replay, cancellation or a core refusal.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&TemporalCounterfactualIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, TemporalCounterfactualArtifactError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, FAMILY_KIND)?;
        Ok(Self { artifact: TemporalCounterfactualArtifact::from_bytes_in(bytes, expected, ctx)? })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, TemporalCounterfactualArtifactError> {
        let bytes = self.artifact.to_bytes(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(FAMILY_KIND, &bytes)?)
    }

    /// The core result.
    #[must_use]
    pub fn result(&self) -> &TemporalCounterfactualResult {
        self.artifact.result()
    }

    /// The shared-abduction receipt.
    #[must_use]
    pub fn receipt(&self) -> &SharedAbductionReceipt {
        &self.artifact.result().receipt
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &TemporalCounterfactualIdentity {
        self.artifact.identity()
    }

    /// The self-describing report.
    #[must_use]
    pub fn report(&self) -> TemporalCounterfactualReportWire {
        self.artifact.report()
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &TemporalCounterfactualArtifact {
        &self.artifact
    }
}

/// A sealed or consumed temporal counterfactual answer for any horizon and any number of named
/// action histories (the general counterpart of [`TemporalCounterfactual`]).
#[derive(Clone, Debug, PartialEq)]
pub struct GeneralTemporalCounterfactual {
    artifact: GeneralTemporalCounterfactualArtifact,
}

impl GeneralTemporalCounterfactual {
    /// The answer an artifact holds.
    pub(crate) const fn from_artifact(artifact: GeneralTemporalCounterfactualArtifact) -> Self {
        Self { artifact }
    }

    /// Abduce each unit once, replay every named action history against that history, and seal
    /// the answer with its shared-abduction receipt.
    ///
    /// # Errors
    /// The refusals of [`TemporalCounterfactual::evaluate`] for the general layout, or
    /// cancellation. A refusal retains its witness in the refusal wire.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_general_temporal_counterfactual and evaluate the compiled program (the GeneralTemporalCounterfactual route), which calls this kernel function with the same request"
    )]
    pub fn evaluate(
        request: &GeneralTemporalRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<Self, GeneralTemporalCounterfactualArtifactError> {
        Ok(Self { artifact: GeneralTemporalCounterfactualArtifact::seal_kernel(request, ctx)? })
    }

    /// Consume an exported artifact by recomputing every world.
    ///
    /// # Errors
    /// Corruption, an unknown major version, a changed identity, a stored outcome or receipt
    /// that does not replay, cancellation or a core refusal.
    pub fn consume(
        bytes: &[u8],
        expected: Option<&GeneralTemporalIdentity>,
        ctx: &ExecutionContext,
    ) -> Result<Self, GeneralTemporalCounterfactualArtifactError> {
        let bytes = &crate::analysis::family_container::unwrap(bytes, GENERAL_KIND)?;
        Ok(Self {
            artifact: GeneralTemporalCounterfactualArtifact::from_bytes_in(bytes, expected, ctx)?,
        })
    }

    /// Export the checksummed artifact.
    ///
    /// # Errors
    /// An empty id or an oversized payload.
    pub fn export(
        &self,
        artifact_id: &str,
    ) -> Result<Vec<u8>, GeneralTemporalCounterfactualArtifactError> {
        let bytes = self.artifact.to_bytes(artifact_id)?;
        Ok(crate::analysis::family_container::wrap(GENERAL_KIND, &bytes)?)
    }

    /// The core result.
    #[must_use]
    pub fn result(&self) -> &GeneralTemporalResult {
        self.artifact.result()
    }

    /// The shared-abduction receipt.
    #[must_use]
    pub fn receipt(&self) -> &GeneralAbductionReceipt {
        &self.artifact.result().receipt
    }

    /// The identity digests.
    #[must_use]
    pub fn identity(&self) -> &GeneralTemporalIdentity {
        self.artifact.identity()
    }

    /// The self-describing report.
    #[must_use]
    pub fn report(&self) -> GeneralTemporalReportWire {
        self.artifact.report()
    }

    /// The underlying artifact.
    #[must_use]
    pub fn artifact(&self) -> &GeneralTemporalCounterfactualArtifact {
        &self.artifact
    }
}

/// The transported path-specific counterfactual route, which has no method: no joint theorem
/// composes a transport theorem with a fixed-population cross-world theorem.
///
/// Always refuses: `transported_counterfactual.prerequisite_missing`
/// (`transport_missing_evidence`) while a prerequisite gate is missing,
/// `transported_counterfactual.factor_missing` (`transport_missing_evidence`) when every gate
/// passes but a required source or target regime factor is absent from `supplied`, and
/// `transported_counterfactual.joint_theorem_not_derived` (`route_not_supported`) when every
/// gate passes and every required regime factor is present. The missing gates and factors are
/// retained on the refusal.
///
/// # Errors
/// Always: the typed [`TransportedCounterfactualRefusal`].
#[allow(
    clippy::result_large_err,
    reason = "the typed refusal retains the missing gates and factors by value on an always-refusing cold path; boxing would only complicate the public error contract"
)]
pub fn transported_path_specific(
    prerequisites: &TransportedCounterfactualPrerequisites,
    required_factors: &[RegimeFactorKey],
    supplied: &BTreeMap<RegimeFactorKey, String>,
) -> Result<Infallible, TransportedCounterfactualRefusal> {
    Err(refuse_transported_counterfactual(prerequisites, required_factors, supplied))
}

impl From<TemporalCounterfactualArtifactError> for CausalError {
    fn from(error: TemporalCounterfactualArtifactError) -> Self {
        if matches!(error, TemporalCounterfactualArtifactError::Cancelled) {
            return CausalError::Cancelled { stage: STAGE_TEMPORAL_COUNTERFACTUAL };
        }
        match error.refusal() {
            Some(refusal) => {
                let mut message =
                    format!("{}{}: {}", crate::error::REASON_PREFIX, refusal.code, refusal.detail);
                if let Some(offending) = &refusal.offending {
                    message.push_str(": ");
                    message.push_str(offending);
                }
                CausalError::Compile { message }
            }
            None => match error {
                TemporalCounterfactualArtifactError::LimitsExceeded(_) => {
                    CausalError::Compile { message: error.to_string() }
                }
                other => {
                    CausalError::Serialization(antecedent_io::IoError::Convert(other.to_string()))
                }
            },
        }
    }
}

impl From<GeneralTemporalCounterfactualArtifactError> for CausalError {
    fn from(error: GeneralTemporalCounterfactualArtifactError) -> Self {
        if matches!(error, GeneralTemporalCounterfactualArtifactError::Cancelled) {
            return CausalError::Cancelled { stage: STAGE_TEMPORAL_COUNTERFACTUAL };
        }
        match error.refusal() {
            Some(refusal) => {
                let mut message =
                    format!("{}{}: {}", crate::error::REASON_PREFIX, refusal.code, refusal.detail);
                if let Some(offending) = &refusal.offending {
                    message.push_str(": ");
                    message.push_str(offending);
                }
                CausalError::Compile { message }
            }
            None => match error {
                GeneralTemporalCounterfactualArtifactError::LimitsExceeded(_) => {
                    CausalError::Compile { message: error.to_string() }
                }
                other => {
                    CausalError::Serialization(antecedent_io::IoError::Convert(other.to_string()))
                }
            },
        }
    }
}

#[cfg(test)]
mod question_tests {
    use super::*;

    fn request(snapshot: &str, action: f64) -> TemporalCounterfactualRequestWire {
        let history = |name: &str, action: f64| ActionHistoryWire {
            name: name.to_owned(),
            times: [0, 1],
            actions: [action, 0.0],
            units: vec!["u0".to_owned()],
        };
        TemporalCounterfactualRequestWire {
            graph: TemporalGraphWire {
                horizon: 2,
                edges: vec![("action_0".to_owned(), "outcome".to_owned())],
                latent_confounding: false,
            },
            fit: FitWire { fit_id: "fit".to_owned(), mechanisms: Vec::new() },
            snapshot: snapshot.to_owned(),
            factual: Vec::new(),
            plus: history("plus", action),
            minus: history("minus", 0.0),
        }
    }

    #[test]
    fn the_temporal_questions_read_the_whole_request() {
        for tag in [
            "antecedent.temporal_selective_execution.v2",
            "antecedent.temporal_fixed_population.v2",
        ] {
            let base = request_question(tag, &request("s1", 1.0));
            assert_eq!(base, request_question(tag, &request("s1", 1.0)));
            assert_ne!(base, request_question(tag, &request("s2", 1.0)));
            assert_ne!(base, request_question(tag, &request("s1", 1.5)));
        }
        assert_ne!(
            request_question("antecedent.temporal_selective_execution.v2", &request("s1", 1.0)),
            request_question("antecedent.temporal_fixed_population.v2", &request("s1", 1.0)),
        );
    }
}
