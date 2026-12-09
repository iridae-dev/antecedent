//! The observation-mechanism pseudo-outcomes of a response query as a compiled program.
//!
//! The response route averages these row-level values into its curve. Compiling the response
//! query, the observation options and the declared delayed-entry column binds their digest
//! into a six-layer program under the `StaticResponseDag` route. Running passes the support
//! gate of the route's unit and then builds the pseudo-outcomes with
//! `ObservationMechanismEstimator::adjusted_outcome_kernel`, the call the direct entry makes, so
//! the values, weights and method are the direct path's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::query::ResponseQuery;
use antecedent_core::{CanonicalEncode, CanonicalWriter, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::{
    ObservationAdjustedOutcome, ObservationEstimatorOptions, ObservationMechanismEstimator,
    SelectedOutcomeCorrection,
};

use super::{KernelProgram, KernelProgramShape, KernelRealization};
use crate::analysis::Study;
use crate::analysis::lowering::RouteCell;
use crate::analysis::supplied_terminal::table_identity;
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const ADJUSTED_OUTCOME: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::Route(RouteCell::StaticResponseDag),
    plan_id: "observation.adjusted_outcome",
    functional: FunctionalKind::InterventionalDistribution,
    evaluator: "observation_mechanism_pseudo_outcomes",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::Observations,
    graph_class: "none",
    data: DataClassification::Tabular,
    design: "cross-fitted pseudo-outcomes of one table under its declared observation mechanism",
};

/// The declared pseudo-outcome construction over the rows it reads.
#[derive(Clone, Debug)]
struct AdjustedOutcomeInput<'a> {
    data: &'a TabularData,
    query: ResponseQuery,
    delayed_entry: Option<VariableId>,
    options: ObservationEstimatorOptions,
}

/// A compiled pseudo-outcome construction: the declaration and the program that binds it.
#[derive(Clone, Debug)]
pub struct CompiledObservationAdjustedOutcome<'a> {
    program: KernelProgram<AdjustedOutcomeInput<'a>>,
}

/// The canonical bytes of the declaration: the identity of the rows it reads, the query (its
/// own canonical encoding), the delayed-entry column and each option field by name and value.
fn canonical(
    data: &TabularData,
    query: &ResponseQuery,
    delayed_entry: Option<VariableId>,
    options: &ObservationEstimatorOptions,
) -> Vec<u8> {
    let mut writer = CanonicalWriter::new("antecedent.observation.adjusted_outcome.v2");
    // The rows the pseudo-outcomes are built from: a different table is a different program.
    writer.bytes(&table_identity(data));
    CanonicalEncode::encode(query, &mut writer);
    match delayed_entry {
        None => writer.word(0),
        Some(id) => writer.word(1).word(u64::from(id.raw())),
    };
    writer.word(match options.selected_correction {
        SelectedOutcomeCorrection::Ipw => 0,
        SelectedOutcomeCorrection::Aipw => 1,
    });
    // The resolved floor and whether it was declared: a declared floor governs saturated
    // probabilities that an undeclared one refuses.
    writer.real(options.observation_floor());
    writer.word(u64::from(options.observation_floor_declared()));
    writer.real(options.censoring_survival_floor);
    writer.word(options.crossfit_folds as u64);
    writer.finish().to_vec()
}

impl Study {
    /// Compile the pseudo-outcome construction of `query` on `data` under the
    /// `StaticResponseDag` route. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_observation_adjusted_outcome<'a>(
        data: &'a TabularData,
        query: &ResponseQuery,
        delayed_entry: Option<VariableId>,
        options: ObservationEstimatorOptions,
        ctx: &ExecutionContext,
    ) -> Result<CompiledObservationAdjustedOutcome<'a>, CausalError> {
        let bytes = canonical(data, query, delayed_entry, &options);
        let program = KernelProgram::compile(
            &ADJUSTED_OUTCOME,
            AdjustedOutcomeInput { data, query: query.clone(), delayed_entry, options },
            &bytes,
            ctx,
        )?;
        Ok(CompiledObservationAdjustedOutcome { program })
    }
}

impl CompiledObservationAdjustedOutcome<'_> {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate and build the row-level pseudo-outcomes the response route
    /// averages into its curve.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not
    /// supported, and the refusals of the observation mechanism: unsupported mechanism or
    /// assumption combinations, malformed columns, positivity failure, nuisance failure.
    pub fn adjust(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<ObservationAdjustedOutcome, CausalError> {
        let publication = self.program.gate(ctx).map_err(CausalError::from)?;
        let input = self.program.input();
        // The nuisance fits draw their scratch from the execution's admission policy.
        publication.finish(antecedent_core::numerical_admission::with_context(ctx, || {
            ObservationMechanismEstimator::new(input.options)
                .adjusted_outcome_kernel(input.data, &input.query, input.delayed_entry)
                .map_err(CausalError::from)
        }))
    }
}
