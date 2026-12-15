//! Compile and execute the native linear conditional-effect fit.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use std::{borrow::Cow, sync::Arc};

use antecedent_contract::{ClaimKind, ScientificQuantity};
use antecedent_core::{
    CanonicalWriter, ExecutionContext, SemanticDigest, execution::AdmissionError,
};
use antecedent_estimate::EstimationError;
use antecedent_estimate::cohort_linear_effect::{
    FIT_PROCEDURE_ID, NativeCohortFit, native_fit_working_bytes,
};
use antecedent_io::artifact_codec::CanonicalSize;
use antecedent_io::quantity_wire::ScientificQuantityWire;

use super::compiled_measured_interval::{MeasuredIntervalProgram, frequentist};
use super::execute::Study;
use super::program_handle::{CompiledProgramHandle, gate_program};
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const PLAN_ID: &str = "native_cohort_fit.v1";

/// A native OLS/HC3 model produced by the bound program.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct CohortModelFitRun {
    /// The fitted model, including its compact export and the retained training rows.
    pub fit: NativeCohortFit,
    /// The exact lowered program that produced this fit.
    pub lowered_program_identity: SemanticDigest,
}

/// The ordered training columns and quantity declarations bound to a native fit program.
#[derive(Clone, Debug)]
pub struct CompiledNativeCohortFit<'a> {
    input: FitInput<'a>,
    working_bytes: u64,
    lowered: Arc<LoweredProgram>,
}

/// Ordered training columns and quantity declarations bound into a native fit program.
#[derive(Clone, Debug)]
pub struct FitInput<'a> {
    outcome: Cow<'a, [f64]>,
    treatment: Cow<'a, [f64]>,
    features: Vec<Cow<'a, [f64]>>,
    response: Cow<'a, ScientificQuantityWire>,
    feature_quantities: Cow<'a, [ScientificQuantityWire]>,
}

pub(super) fn working_bytes(
    outcome: usize,
    treatment: usize,
    features: impl ExactSizeIterator<Item = usize>,
) -> Result<u64, AdmissionError> {
    let mut values = u64::try_from(outcome).map_err(|_| AdmissionError::Overflow)?;
    values = values
        .checked_add(u64::try_from(treatment).map_err(|_| AdmissionError::Overflow)?)
        .ok_or(AdmissionError::Overflow)?;
    for length in features {
        values = values
            .checked_add(u64::try_from(length).map_err(|_| AdmissionError::Overflow)?)
            .ok_or(AdmissionError::Overflow)?;
    }
    native_fit_working_bytes(values)
}

/// Both model routes use the same fit operator and do not request a sampling interval.
pub(crate) fn lower_fit(
    cell: ProgramCell,
    plan_id: &'static str,
    question: [u8; 32],
    source: [u8; 32],
    rows: usize,
    features: usize,
) -> Result<Arc<LoweredProgram>, CausalError> {
    MeasuredIntervalProgram {
        cell,
        plan_id,
        kind: FunctionalKind::AssignmentContrast,
        graph_class: "linear_conditional_effect_under_declared_basis",
        question,
        source,
        source_role: EvidenceRole::Observations,
        realization: frequentist(FIT_PROCEDURE_ID, plan_id)?,
        uncertainty: UncertaintyReading::None,
        rows: rows as u64,
        columns: 2 + features as u64,
        claim: ClaimKind::Point,
    }
    .lower()
}

impl Study {
    /// Bind the ordered training columns and quantity declarations to a native fit plan.
    ///
    /// # Errors
    /// A quote that does not fit in `u64`, mismatched columns or quantity declarations, or an
    /// invalid quantity. The execution pool admits the working set when the plan runs.
    pub fn compile_native_cohort_fit<'a>(
        outcome: &'a [f64],
        treatment: &'a [f64],
        features: &'a [&'a [f64]],
        response: &'a ScientificQuantityWire,
        feature_quantities: &'a [ScientificQuantityWire],
    ) -> Result<CompiledNativeCohortFit<'a>, EstimationError> {
        FitInput {
            outcome: Cow::Borrowed(outcome),
            treatment: Cow::Borrowed(treatment),
            features: features.iter().map(|&column| Cow::Borrowed(column)).collect(),
            response: Cow::Borrowed(response),
            feature_quantities: Cow::Borrowed(feature_quantities),
        }
        .compile()
    }

    /// Move owned training columns into the same inspectable fit plan.
    ///
    /// # Errors
    /// The same input errors as [`Study::compile_native_cohort_fit`].
    pub fn compile_owned_native_cohort_fit(
        outcome: Vec<f64>,
        treatment: Vec<f64>,
        features: Vec<Vec<f64>>,
        response: ScientificQuantityWire,
        feature_quantities: Vec<ScientificQuantityWire>,
    ) -> Result<CompiledNativeCohortFit<'static>, EstimationError> {
        FitInput {
            outcome: Cow::Owned(outcome),
            treatment: Cow::Owned(treatment),
            features: features.into_iter().map(Cow::Owned).collect(),
            response: Cow::Owned(response),
            feature_quantities: Cow::Owned(feature_quantities),
        }
        .compile()
    }
}

impl<'a> FitInput<'a> {
    /// Borrow the columns and quantity wires a native fit compiles.
    #[must_use]
    pub fn from_borrowed(
        outcome: &'a [f64],
        treatment: &'a [f64],
        features: &'a [&'a [f64]],
        response: &'a ScientificQuantityWire,
        feature_quantities: &'a [ScientificQuantityWire],
    ) -> Self {
        Self {
            outcome: Cow::Borrowed(outcome),
            treatment: Cow::Borrowed(treatment),
            features: features.iter().map(|&column| Cow::Borrowed(column)).collect(),
            response: Cow::Borrowed(response),
            feature_quantities: Cow::Borrowed(feature_quantities),
        }
    }

    /// Lower the question and the source from these columns and quantity wires.
    ///
    /// # Errors
    /// The same input errors as [`Study::compile_native_cohort_fit`].
    pub fn compile(self) -> Result<CompiledNativeCohortFit<'a>, EstimationError> {
        let Self { outcome, treatment, features, response, feature_quantities } = &self;
        let working_bytes = working_bytes(
            outcome.len(),
            treatment.len(),
            features.iter().map(|column| column.len()),
        )?;
        if outcome.len() != treatment.len()
            || features.iter().any(|column| column.len() != outcome.len())
            || features.len() != feature_quantities.len()
        {
            return Err(EstimationError::Unsupported {
                message: "cohort linear effect: column lengths or declarations differ",
            });
        }
        let mut question = CanonicalWriter::new("antecedent.native_cohort_fit.question.v1");
        question.text(FIT_PROCEDURE_ID).size(feature_quantities.len());
        for wire in std::iter::once(response.as_ref()).chain(feature_quantities.iter()) {
            let quantity = ScientificQuantity::try_from(wire.clone()).map_err(|_| {
                EstimationError::Unsupported {
                    message: "cohort linear effect: invalid scientific quantity",
                }
            })?;
            quantity.write_canonical(&mut question);
        }
        let mut source = CanonicalWriter::new("antecedent.native_cohort_fit.source.v1");
        source.reals(outcome).reals(treatment).size(features.len());
        for column in features {
            source.reals(column);
        }
        let lowered = lower_fit(
            ProgramCell::NativeCohortFit,
            PLAN_ID,
            question.finish(),
            source.finish(),
            outcome.len(),
            features.len(),
        )
        .map_err(|_| EstimationError::Unsupported {
            message: "cohort linear effect: the native fit program could not be lowered",
        })?;
        Ok(CompiledNativeCohortFit { input: self, working_bytes, lowered })
    }
}

impl CompiledProgramHandle for CompiledNativeCohortFit<'_> {
    fn program(&self) -> &Arc<LoweredProgram> {
        &self.lowered
    }
}

impl CompiledNativeCohortFit<'_> {
    /// Inspect all six compiler layers.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        &self.lowered
    }

    /// View the compiled plan without fitting.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        CompiledProgramHandle::plan_view(self)
    }

    /// Execute the admitted native fit and return its program identity.
    ///
    /// # Errors
    /// Unsupported fit, resource admission or cancellation.
    pub fn execute(&self, ctx: &ExecutionContext) -> Result<CohortModelFitRun, EstimationError> {
        let scoped = ctx.enter_lowered_dispatch(self.lowered.identity());
        let publication =
            gate_program(&scoped, self).map_err(|_| EstimationError::Unsupported {
                message: "cohort linear effect: native fit route is not supported",
            })?;
        let _lease = scoped.acquire_serial_numerical_admission(self.working_bytes)?;
        let input = &self.input;
        let columns: Vec<&[f64]> = input.features.iter().map(Cow::as_ref).collect();
        let fit = NativeCohortFit::fit_controlled(
            &input.outcome,
            &input.treatment,
            &columns,
            &input.response,
            &input.feature_quantities,
            || scoped.cancellation.is_cancelled(),
        );
        if scoped.cancellation.is_cancelled() {
            return Err(AdmissionError::Cancelled.into());
        }
        publication.finish(Ok(CohortModelFitRun {
            fit: fit?,
            lowered_program_identity: self.lowered.identity(),
        }))
    }
}

#[cfg(test)]
mod site_tests {
    use super::*;
    use crate::identity_laws::{bit_exact, ordered_laws};

    fn wire(id: &str, role: &str, functional: &str) -> ScientificQuantityWire {
        ScientificQuantityWire {
            version: 1,
            variable_id: id.into(),
            variable_name: id.into(),
            role: role.into(),
            units: "unit".into(),
            population_id: "target".into(),
            regime_id: "observed".into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn identity(
        outcome: &[f64],
        features: &[Vec<f64>],
        feature_ids: &[&str],
    ) -> Option<SemanticDigest> {
        let modifiers: Vec<_> =
            feature_ids.iter().map(|id| wire(id, "covariate", "mean")).collect();
        Study::compile_owned_native_cohort_fit(
            outcome.to_vec(),
            vec![0.0; outcome.len()],
            features.to_vec(),
            wire("y", "outcome", "conditional_mean_difference"),
            modifiers,
        )
        .ok()
        .map(|plan| plan.lowered().identity())
    }

    #[test]
    fn site_native_cohort_fit_question_and_source_bind_quantities_and_rows() {
        // Source rows: the outcome stays aligned with a fixed treatment and one feature column.
        ordered_laws(&[1.0, 2.0, 3.0], |outcome| {
            identity(outcome, &[outcome.iter().map(|value| value / 2.0).collect()], &["m"])
        });
        // Question quantities: feature ids move and the feature columns stay put.
        let columns = [vec![1.0, 0.0, 0.0], vec![0.0, 1.0, 0.0], vec![0.0, 0.0, 1.0]];
        ordered_laws(&["m1", "m2", "m3"], |ids| identity(&[1.0, 2.0, 3.0], &columns, ids));
        bit_exact(|first| identity(&[first, 1.0, 2.0], &[vec![0.0, 1.0, 2.0]], &["m"]));
    }
}
