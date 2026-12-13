//! The transported static path-specific counterfactual as a compiled program.
//!
//! [`TransportedCounterfactual::compile`] seals the request exactly as
//! [`TransportedCounterfactual::evaluate`] does (the same
//! `evaluate_transported_path_specific` call on the same canonical input), lowers it to a program
//! of its own (program family `TransportedPathSpecific`, support unit
//! `structural.transported_path_specific`) keyed by the sealed request's canonical identity, and
//! gates the result on that unit. The answer, artifact and refusals are those of the direct
//! entry; the program adds the contract-facing layers and the support decision.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::ExecutionContext;

use antecedent_io::transported_counterfactual_artifact::{
    PreparedTransportedCounterfactual, TransportedCounterfactualLimits,
};

use crate::analysis::program_handle::{CompiledProgramHandle, gate_named_program};
use crate::analysis::transported_counterfactual::{
    TransportedCounterfactual, TransportedCounterfactualArtifactError,
    TransportedCounterfactualRequestWire,
};
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{LoweredProgram, ProgramCell};

/// Why a compiled transported counterfactual did not return an answer.
#[derive(Debug)]
#[non_exhaustive]
pub enum TransportedCompileError {
    /// The evaluation refused or failed, exactly as the direct entry would: a typed refusal
    /// (with its witness and missing factors) or a bound.
    Evaluation(TransportedCounterfactualArtifactError),
    /// The compiled program refused: a reentrant call, cancellation, a lowering failure or an
    /// unsupported unit in a release build.
    Program(CausalError),
}

impl std::fmt::Display for TransportedCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Evaluation(error) => write!(f, "{error}"),
            Self::Program(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for TransportedCompileError {}

impl From<TransportedCompileError> for CausalError {
    fn from(error: TransportedCompileError) -> Self {
        match error {
            TransportedCompileError::Evaluation(error) => Self::from(error),
            TransportedCompileError::Program(error) => error,
        }
    }
}

/// A transported counterfactual run through its compiled program.
#[derive(Clone, Debug)]
pub struct CompiledTransportedCounterfactual {
    counterfactual: TransportedCounterfactual,
    lowered: Arc<LoweredProgram>,
}

impl CompiledProgramHandle for CompiledTransportedCounterfactual {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledTransportedCounterfactual {
    /// The sealed answer: contrasts, per-unit contrasts, derivation, identity and artifact.
    #[must_use]
    pub const fn counterfactual(&self) -> &TransportedCounterfactual {
        &self.counterfactual
    }

    /// The sealed answer, taking it out of the run.
    #[must_use]
    pub fn into_counterfactual(self) -> TransportedCounterfactual {
        self.counterfactual
    }

    /// The target contrast `sum_z P_T(z) G(z)`.
    #[must_use]
    pub const fn target_contrast(&self) -> f64 {
        self.counterfactual.target_contrast()
    }

    /// The program the answer ran under.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// Every layer of the program, with the support decision of the unit its route runs under.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }
}

impl TransportedCounterfactual {
    /// Evaluate and seal the transported contrast through its compiled program.
    ///
    /// The numbers, artifact and refusals are those of [`Self::evaluate`]; the program is keyed
    /// by the sealed request's canonical identity and gated on the support unit
    /// `structural.transported_path_specific`.
    ///
    /// # Errors
    ///
    /// [`TransportedCompileError::Evaluation`] for every refusal [`Self::evaluate`] returns;
    /// [`TransportedCompileError::Program`] for a reentrant call, cancellation, a lowering failure
    /// or an unsupported unit in a release build.
    pub fn compile(
        request: &TransportedCounterfactualRequestWire,
        ctx: &ExecutionContext,
    ) -> Result<CompiledTransportedCounterfactual, TransportedCompileError> {
        crate::analysis::lowering::refuse_reentry(ctx).map_err(TransportedCompileError::Program)?;
        if ctx.cancellation.is_cancelled() {
            return Err(TransportedCompileError::Program(CausalError::Cancelled {
                stage: "transported counterfactual",
            }));
        }
        let publication = gate_named_program(ctx, ProgramCell::TransportedPathSpecific.as_str())
            .map_err(|refusal| TransportedCompileError::Program(CausalError::from(refusal)))?;
        let limits = TransportedCounterfactualLimits::default();
        let prepared = PreparedTransportedCounterfactual::prepare(request, &limits)
            .map_err(TransportedCompileError::Evaluation)?;
        let lowered = crate::analysis::lowering::transported_path_specific::lower(
            prepared.request(),
            prepared.identity(),
        )
        .map_err(TransportedCompileError::Program)?;
        let scoped = ctx.enter_lowered_dispatch(lowered.identity());
        if scoped.cancellation.is_cancelled() {
            return Err(TransportedCompileError::Program(CausalError::Cancelled {
                stage: "transported counterfactual",
            }));
        }
        let artifact = prepared.execute(&limits).map_err(TransportedCompileError::Evaluation)?;
        let counterfactual = Self { artifact };
        let compiled =
            CompiledTransportedCounterfactual { counterfactual, lowered: Arc::new(lowered) };
        publication.finish(Ok(compiled))
    }
}
