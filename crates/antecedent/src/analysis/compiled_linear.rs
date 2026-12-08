// SPDX-License-Identifier: MIT OR Apache-2.0
//! Production scientific, identification and operator binding of checked linear execution.
use crate::{CausalError, planner::PhysicalExecutionPlan};
use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionSet, AssumptionStatus, AverageEffectQuery, Operator,
    PhysicalOperator, ScientificTarget,
};
use antecedent_data::TableView;
use antecedent_estimate::CheckedLinearAdjustmentAte;
use antecedent_identify::compiled_product::IdentificationObligation;
use antecedent_identify::{
    CompiledIdentificationProduct, CompiledProductParts, IdentificationClaimClass,
    IdentificationOutcome, IdentificationResult, RequiredFactor, UnresolvedObligation,
};
use std::sync::Arc;
#[path = "linear_resources.rs"]
pub(crate) mod resources;

const CONTROL_WORLD: u32 = 0;
const ACTIVE_WORLD: u32 = 1;

/// The single checked compilation product consumed by physical inspection and execution.
#[derive(Clone, Debug)]
pub(crate) struct CompiledLinearExecution {
    pub(crate) program: Arc<CompiledLinearProgram>,
    pub(crate) identification: Arc<super::prepared::CachedStaticIdentification>,
    pub(crate) fitter: antecedent_estimate::LinearAdjustmentAte,
    pub(crate) preparation: CheckedLinearAdjustmentAte,
    pub(crate) default_id: bool,
    pub(crate) retention: Arc<antecedent_core::execution::AdmissionLease>,
    pub(crate) resource_context: super::resource_policy::CompiledResourcePolicy,
}

struct LinearRecipe {
    identification: Arc<super::prepared::CachedStaticIdentification>,
    fitter: antecedent_estimate::LinearAdjustmentAte,
    default_id: bool,
}
impl CompiledLinearExecution {
    pub(crate) fn compile(
        source: &crate::Study,
        data: &antecedent_data::TabularData,
        query: &AverageEffectQuery,
        plan: &mut PhysicalExecutionPlan,
        retained: Option<Arc<super::prepared::CachedStaticIdentification>>,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Option<Self>, CausalError> {
        let identification = match retained {
            Some(cache) => cache,
            None => Arc::new(source.prepare_static_identification(plan)?.ok_or_else(|| {
                CausalError::Compile { message: "linear compilation omitted identification".into() }
            })?),
        };
        let (mut fitter, default_id) = match source.declared.estimator_spec.as_deref() {
            Some(crate::estimator_spec::EstimatorSpec::LinearAdjustmentAte(config)) => {
                ((**config).clone(), false)
            }
            _ => (
                antecedent_estimate::LinearAdjustmentAte::new()
                    .with_bootstrap_replicates(source.settings.bootstrap_replicates),
                true,
            ),
        };
        if default_id {
            fitter.inference.sampling_design =
                crate::estimator_spec::declared_sampling(source.declared.sampling_design);
        }
        if fitter.population_registry.is_none() {
            fitter.population_registry.clone_from(&source.declared.population_registry);
        }
        Self::lower(
            data,
            query,
            plan,
            ctx,
            LinearRecipe { identification, fitter, default_id },
            None,
        )
    }

    pub(crate) fn rebind(
        &self,
        data: &antecedent_data::TabularData,
        query: &AverageEffectQuery,
        plan: &mut PhysicalExecutionPlan,
        ctx: &antecedent_core::ExecutionContext,
    ) -> Result<Self, CausalError> {
        Self::lower(
            data,
            query,
            plan,
            ctx,
            LinearRecipe {
                identification: Arc::clone(&self.identification),
                fitter: self.fitter.clone(),
                default_id: self.default_id,
            },
            Some(&self.preparation),
        )?
        .ok_or_else(|| CausalError::Resource {
            message: "the refreshed rows no longer fit the resident design budget; the \
                      streamed reduction retains no operation to rebind. Next attempt: \
                      compile the study again on the new rows"
                .into(),
        })
    }

    fn lower(
        data: &antecedent_data::TabularData,
        query: &AverageEffectQuery,
        plan: &mut PhysicalExecutionPlan,
        ctx: &antecedent_core::ExecutionContext,
        recipe: LinearRecipe,
        previous: Option<&CheckedLinearAdjustmentAte>,
    ) -> Result<Option<Self>, CausalError> {
        let LinearRecipe { identification, fitter, default_id } = recipe;
        // Preparation is metered against the plan's byte limit, so its receipt reports the
        // admitted payload bytes and the budget instead of an unmetered rows-only bound.
        let fitter = fitter.with_preparation_budget(PhysicalExecutionPlan::preparation_budget(ctx));
        // Compile observes cancellation before it quotes, before it prepares and before it
        // retains, so a request never waits on a later stage.
        refuse_if_cancelled(ctx)?;
        let layout =
            resources::source_layout(data, &identification.estimand.adjustment_set, &fitter, ctx);
        let (quoted, preparation_bytes, direct) = match layout {
            Ok(layout) => layout,
            // The resident design does not fit. When the fit is a closed-form reduction over
            // float64 columns the plan streams it: no operation is retained, the plan's
            // choice is the streamed reduction, and execution reads the rows in batches.
            Err(CausalError::Resource { .. })
                if previous.is_none()
                    && streams_linear(
                        &fitter,
                        data,
                        query,
                        &identification.estimand.adjustment_set,
                    ) =>
            {
                plan.bind_streamed_linear_views(
                    identification.estimand.adjustment_set.len() as u64 + 2,
                    data.row_count() as u64,
                    ctx,
                )?;
                return Ok(None);
            }
            Err(error) => return Err(error),
        };
        plan.record.estimated_peak_memory_bytes = Some(quoted.peak()?);
        plan.record.estimated_copy_bytes = Some(quoted.resident);
        plan.bind_prepared_linear_views(
            direct,
            quoted.rows,
            quoted.columns,
            fitter.inference.bootstrap_replicates,
            ctx,
        )?;
        let backend = plan.choice.selected();
        let reservation = ctx
            .acquire_admission(0, preparation_bytes)
            .map_err(|error| CausalError::Resource { message: error.to_string() })?;
        refuse_if_cancelled(ctx)?;
        let preparation =
            antecedent_core::numerical_admission::with_context(ctx, || match previous {
                Some(previous) => fitter.rebind_checked_with_backend(previous, data, backend),
                None => fitter.prepare_checked_with_backend(
                    data,
                    &identification.identification,
                    0,
                    backend,
                ),
            })?;
        refuse_if_cancelled(ctx)?;
        let geometry = resources::LinearResources::prepared(&preparation, &fitter, ctx)?;
        let retention = Arc::new(
            reservation
                .acquire_child(0, geometry.resident)
                .map_err(|error| CausalError::Resource { message: error.to_string() })?,
        );
        plan.logical.row_count_hint = geometry.rows;
        plan.logical.design_columns_hint = geometry.columns;
        plan.record.batch_size = Some(preparation.problem().design.nrows);
        plan.record.workspace_bytes = Some(geometry.workspace);
        plan.record.estimated_peak_memory_bytes = Some(geometry.peak()?.max(preparation_bytes));
        plan.record.estimated_copy_bytes = Some(geometry.resident);
        let program = Arc::new(CompiledLinearProgram::compile(
            query,
            &identification.identification,
            &preparation,
            plan,
            fitter.inference.bootstrap_replicates > 0,
            data,
        )?);
        Ok(Some(Self {
            program,
            identification,
            fitter,
            preparation,
            default_id,
            retention,
            resource_context: super::resource_policy::CompiledResourcePolicy::retain(ctx),
        }))
    }
}

/// Whether the closed-form reduction can run this fit: the estimator streams (least squares,
/// unit weights, no bootstrap) and the treatment, outcome and adjustment columns are float64.
fn streams_linear(
    fitter: &antecedent_estimate::LinearAdjustmentAte,
    data: &antecedent_data::TabularData,
    query: &AverageEffectQuery,
    adjustment: &[antecedent_core::VariableId],
) -> bool {
    use antecedent_data::{ColumnView, TableView};
    fitter.supports_streamed_reduction()
        && std::iter::once(query.treatment)
            .chain(std::iter::once(query.outcome))
            .chain(adjustment.iter().copied())
            .all(|id| matches!(data.column(id), Ok(ColumnView::Float64(_))))
}

fn refuse_if_cancelled(ctx: &antecedent_core::ExecutionContext) -> Result<(), CausalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CausalError::Cancelled { stage: "compile" });
    }
    Ok(())
}

/// The scientific and execution contracts retained with a production linear operation.
///
/// The plan's lowered program is built from this value: its scientific target,
/// its identification product (retained with the caches preparation installs),
/// and its operators. These accessors and the lowered program's layers read the
/// same compilation.
#[derive(Clone, Debug)]
pub struct CompiledLinearProgram {
    source_digest: [u8; 32],
    target: ScientificTarget,
    identification: CompiledIdentificationProduct,
    operators: Vec<Operator>,
    physical: Vec<PhysicalOperator>,
}
impl CompiledLinearProgram {
    pub(crate) fn compile(
        query: &AverageEffectQuery,
        identification: &IdentificationResult,
        checked: &CheckedLinearAdjustmentAte,
        physical: &PhysicalExecutionPlan,
        resample: bool,
        data: &antecedent_data::TabularData,
    ) -> Result<Self, CausalError> {
        let target =
            crate::planner::linear_gaussian_scientific_problem(query, false, data.schema())?;
        let identification = retain_linear_gaussian(identification, checked, &target)?;
        Ok(Self {
            source_digest: data.storage().content_digest(),
            target,
            identification,
            operators: crate::planner::linear_gaussian_program_operators()?,
            physical: crate::planner::linear_gaussian_physical_operators(physical, resample)?,
        })
    }
    /// Identity of the immutable source rows used to compile this statistical operation.
    #[must_use]
    pub fn source_digest(&self) -> [u8; 32] {
        self.source_digest
    }
    /// The inference-independent target executed by this operation.
    #[must_use]
    pub fn target(&self) -> &ScientificTarget {
        &self.target
    }
    /// Original derivation, world obligations and required factors.
    pub fn identification(&self) -> &CompiledIdentificationProduct {
        &self.identification
    }
    /// Scientific/evidence effects retained by execution.
    #[must_use]
    pub fn operators(&self) -> &[Operator] {
        &self.operators
    }
    /// Actual physical operator contracts for this route.
    #[must_use]
    pub fn physical_operators(&self) -> &[PhysicalOperator] {
        &self.physical
    }
}
/// The product of an identification made from a structure alone, for the average effect of
/// `target`: no program supplies required factors, so none are listed.
pub(crate) fn retain_from_structure(
    identification: &IdentificationResult,
    target: &ScientificTarget,
) -> Result<CompiledIdentificationProduct, CausalError> {
    let unresolved = unresolved_obligations(&identification.required_assumptions);
    let (outcome, claim_class) = identification_claim(identification.status);
    let worlds = world_obligations(outcome, claim_class, &unresolved);
    let assembled =
        IdentificationObligation::assembled(outcome, claim_class, unresolved.clone(), None);
    let mut parts = CompiledProductParts::new(outcome, claim_class);
    parts.unresolved_obligations = unresolved;
    parts.world_obligations = worlds;
    parts.assembled = Some(assembled);
    CompiledIdentificationProduct::retain_for_target(identification, parts, target)
        .map_err(|refusal| CausalError::Compile { message: refusal.to_string() })
}

fn retain_linear_gaussian(
    identification: &IdentificationResult,
    program: &CheckedLinearAdjustmentAte,
    target: &ScientificTarget,
) -> Result<CompiledIdentificationProduct, CausalError> {
    if program.required_assumptions() != &identification.required_assumptions {
        return Err(CausalError::Compile {
            message: "checked linear program dropped an identification assumption".into(),
        });
    }
    let unresolved = unresolved_obligations(&identification.required_assumptions);
    let factors = required_factors(program);
    let (outcome, claim_class) = identification_claim(identification.status);
    let worlds = world_obligations(outcome, claim_class, &unresolved);
    let assembled =
        IdentificationObligation::assembled(outcome, claim_class, unresolved.clone(), None);
    let mut parts = CompiledProductParts::new(outcome, claim_class);
    parts.required_factors = factors;
    parts.unresolved_obligations = unresolved;
    parts.world_obligations = worlds;
    parts.assembled = Some(assembled);
    CompiledIdentificationProduct::retain_for_target(identification, parts, target)
        .map_err(|refusal| CausalError::Compile { message: refusal.to_string() })
}

fn required_factors(program: &CheckedLinearAdjustmentAte) -> Vec<RequiredFactor> {
    program
        .factor_requirements()
        .iter()
        .enumerate()
        .map(|(index, factor)| {
            RequiredFactor::new(format!("factor.{index}"), Arc::clone(&factor.variables))
        })
        .collect()
}

fn world_obligations(
    outcome: IdentificationOutcome,
    claim_class: IdentificationClaimClass,
    unresolved: &[UnresolvedObligation],
) -> Vec<IdentificationObligation> {
    [CONTROL_WORLD, ACTIVE_WORLD]
        .into_iter()
        .map(|raw| {
            IdentificationObligation::for_world(
                antecedent_core::ScientificWorldId::from_raw(raw),
                outcome,
                claim_class,
                unresolved.to_vec(),
                None,
            )
        })
        .collect()
}

/// Identified by the graph alone is an identified claim; under a parametric model or a prior
/// it is evaluated inside that model, as for the design-based lowering. The retained linear
/// operation is reached only through a back-door adjustment estimand, which the identifier
/// lists as nonparametric, so every released linear program keeps the identified-claim class.
const fn identification_claim(
    status: antecedent_core::IdentificationStatus,
) -> (IdentificationOutcome, IdentificationClaimClass) {
    match status {
        antecedent_core::IdentificationStatus::NonparametricallyIdentified => {
            (IdentificationOutcome::Identified, IdentificationClaimClass::IdentifiedClaim)
        }
        antecedent_core::IdentificationStatus::IdentifiedUnderParametricRestrictions
        | antecedent_core::IdentificationStatus::IdentifiedUnderPriorRestrictions => {
            (IdentificationOutcome::Identified, IdentificationClaimClass::ModelConditional)
        }
        antecedent_core::IdentificationStatus::PartiallyIdentified
        | antecedent_core::IdentificationStatus::GraphDependent
        | antecedent_core::IdentificationStatus::NotIdentified => {
            (IdentificationOutcome::Unidentified, IdentificationClaimClass::ModelConditional)
        }
    }
}

/// Contradicted assumptions remain open. Declared assumptions are premises of the
/// identification and are not copied into unresolved obligations.
fn unresolved_obligations(assumptions: &AssumptionSet) -> Vec<UnresolvedObligation> {
    assumptions
        .entries
        .iter()
        .enumerate()
        .filter(|(_, record)| matches!(record.status, AssumptionStatus::Contradicted))
        .map(|(index, record)| {
            UnresolvedObligation::new(
                obligation_code(&record.assumption, index),
                obligation_detail(record),
            )
        })
        .collect()
}

fn obligation_code(assumption: &Assumption, index: usize) -> String {
    let stem = match assumption {
        Assumption::CausalMarkov => "causal_markov",
        Assumption::Faithfulness => "faithfulness",
        Assumption::CausalSufficiency => "causal_sufficiency",
        Assumption::Consistency => "consistency",
        Assumption::Positivity => "positivity",
        Assumption::NoInterference => "no_interference",
        Assumption::Stationarity => "stationarity",
        Assumption::PiecewiseStationarity => "piecewise_stationarity",
        Assumption::NoSelectionBias => "no_selection_bias",
        Assumption::ExclusionRestriction { .. } => "exclusion_restriction",
        Assumption::Monotonicity => "monotonicity",
        Assumption::ParametricRestriction(_) => "parametric_restriction",
        Assumption::PriorRestriction(_) => "prior_restriction",
        Assumption::Custom { .. } => "custom",
    };
    format!("{stem}.{index}")
}

fn obligation_detail(record: &AssumptionRecord) -> String {
    match &record.assumption {
        Assumption::ParametricRestriction(restriction) => {
            format!("{}: {}", record.status.as_str(), restriction.id)
        }
        Assumption::PriorRestriction(restriction) => {
            format!("{}: {}", record.status.as_str(), restriction.id)
        }
        Assumption::Custom { id, .. } => format!("{}: {id}", record.status.as_str()),
        _ => record.status.as_str().to_string(),
    }
}

/// Scientific eligibility shared by public planning and checked preparation.
pub(crate) fn can_retain(source: &crate::Study, query: &AverageEffectQuery) -> bool {
    source.graph_posterior.is_none()
        && source.declared.tiered.is_none()
        && source.settings.inference.is_frequentist()
        && source.declared.custom_validators.is_empty()
        && matches!(query.outcome_functional, antecedent_core::OutcomeFunctional::Mean)
        && matches!(query.target_population, antecedent_core::TargetPopulation::AllObserved)
}

#[cfg(test)]
mod standing_tests {
    use super::{IdentificationClaimClass, IdentificationOutcome, identification_claim};
    use antecedent_core::IdentificationStatus;

    #[test]
    fn site_only_graph_identification_is_an_identified_linear_claim() {
        // The retained product's class never says more than the identification result:
        // a parametric or prior restriction is model-conditional, which retain admits.
        let identified =
            (IdentificationOutcome::Identified, IdentificationClaimClass::IdentifiedClaim);
        let conditional =
            (IdentificationOutcome::Identified, IdentificationClaimClass::ModelConditional);
        let unidentified =
            (IdentificationOutcome::Unidentified, IdentificationClaimClass::ModelConditional);
        let cases = [
            (IdentificationStatus::NonparametricallyIdentified, identified),
            (IdentificationStatus::IdentifiedUnderParametricRestrictions, conditional),
            (IdentificationStatus::IdentifiedUnderPriorRestrictions, conditional),
            (IdentificationStatus::PartiallyIdentified, unidentified),
            (IdentificationStatus::GraphDependent, unidentified),
            (IdentificationStatus::NotIdentified, unidentified),
        ];
        for (status, expected) in cases {
            assert_eq!(identification_claim(status), expected, "{status:?}");
        }
    }
}
