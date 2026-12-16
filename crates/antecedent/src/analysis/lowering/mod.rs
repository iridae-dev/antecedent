//! Route lowering: every plan `Study::compile` returns carries a lowered program.
//!
//! [`attach`] lowers one parsed route; [`attach_graph_posterior`] lowers a study
//! that carries a graph posterior. Each cell is registered to a family lowering
//! in `registry`, and every family lowers each layer from its own scientific
//! problem: a query the world algebra cannot state lowers to its typed functional
//! keyed by the query's canonical digest, and an identification that refuses at
//! compile is deferred with a recorded reason. The only partial depth is a graph
//! posterior whose per-atom operations are chosen at execution; it names them.
//!
//! Dispatch refuses a plan without a lowered program (`route_not_lowered`), and
//! compile and one-shot run refuse a context already inside a lowered dispatch
//! (`public_builder_reentry`).
//!
//! The thirteen operations of the predictive-law table are specified once, as
//! [`antecedent_stats::result_law::TableOperation`]. Admission reads that specification.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) mod associational;
pub(crate) mod categorical_posterior_candidate;
pub(crate) mod chain;
pub(crate) mod cyclic;
mod decision;
mod design_based;
mod discovery;
pub(crate) mod discovery_validation;
pub(crate) mod events;
pub(crate) mod graph_falsification;
pub(crate) mod graph_imputation;
mod graph_posterior;
mod graphless_routes;
pub(crate) mod joint_panel;
pub(crate) mod latent_soft_intervention;
pub(crate) mod local_cyclic_callback;
pub(crate) mod mnar_fixed_shift;
pub(crate) mod model_operation;
pub(crate) mod program_families;
mod query_digest;
mod registry;
#[cfg(test)]
#[path = "remaining_cells_tests.rs"]
mod remaining_cells_tests;
pub(crate) mod scan;
mod static_effect;
mod static_response;
mod structural;
mod temporal;
#[cfg(test)]
mod tests;
pub(crate) mod transported_path_specific;

use std::sync::Arc;

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::{Contrast, TableView};
use antecedent_expr::IdentifiedEstimand;
use antecedent_identify::{
    CompiledIdentificationProduct, IdentificationResult, TransportIdentification,
};

pub(crate) use decision::CompileGoal;
pub use graphless_routes::GraphlessRoute;
pub(crate) use graphless_routes::{
    interference_estimator_design, runs_under_graphless_interference,
};
#[cfg(test)]
pub(crate) use registry::REGISTERED;
pub(crate) use registry::RouteCell;
pub use registry::{GraphPosteriorCell, PlanRoute};
pub(crate) use registry::{
    canonical_unit, canonical_unit_bytes, canonical_unit_len, capability_route_identities,
    capability_route_units,
};
pub(crate) use static_response::{response_world, response_world_binding};
pub(crate) use structural::theorem_mediation_target;
pub(crate) use temporal::history_window;
#[cfg(test)]
pub(crate) use temporal::{contrast_frame, contrast_outcome, target_contrast};

#[cfg(feature = "fuzzing")]
pub use design_based::fuzz_design_based_lowering;
#[cfg(feature = "fuzzing")]
pub use query_digest::fuzz_query_digest_identities;
#[cfg(test)]
use query_digest::query_digest;
use query_digest::retention_key;
pub(crate) use query_digest::{CompileIdentity, has_runtime_callback};

use crate::Study;
use crate::analysis::IdentificationCache;
use crate::analysis::builder::DataInput;
use crate::analysis::execute::RouteInput;
use crate::analysis::prepared::{
    CachedCpdagIdentification, CachedDbnPosteriorIdentification,
    CachedGraphPosteriorIdentification, CachedPagIdentification, CachedStaticIdentification,
    CachedTemporalClassIdentification, CachedTemporalClassPosteriorIdentification,
    CachedTemporalIdentification,
};
use crate::error::CausalError;
use crate::planner::PhysicalExecutionPlan;
use crate::planner::lowered::{
    DesignShape, FunctionalKind, IdentificationLayer, LoweredProgram, ProblemTarget,
    RetainedIdentification, WidthSource,
};

/// Why a sharp regression-discontinuity route retains no identification.
const RD_IDENTIFIES_PER_EXECUTION: &str =
    "sharp regression discontinuity identifies on each execution";
/// Why a program whose identification refused at compile retains none.
const IDENTIFICATION_REFUSED_AT_COMPILE: &str = "identification refused at compile; preparation \
                                                  identifies and reports the same refusal";

/// An identification source available before physical planning.
#[derive(Clone, Copy, Default)]
pub(crate) enum CompileReuse<'a> {
    #[default]
    Fresh,
    Previous(&'a PhysicalExecutionPlan),
    Swapped(&'a RetainedIdentification),
    Batch(&'a super::batch::BatchIdentification),
}

/// Checked identification supplied by a caller in the same compile attempt.
pub(crate) enum CompileProof<'a> {
    /// Identify for the current route or reuse an offered compatible plan.
    Route,
    /// Reuse a proof authorized by estimator-swap admission.
    Swapped(&'a RetainedIdentification),
    /// The checked static claim already selected before physical design compilation.
    Static(Arc<CachedStaticIdentification>),
}

/// Everything a route lowering reads.
pub(crate) struct LoweringContext<'a> {
    /// The study being compiled.
    pub(crate) study: &'a Study,
    identity: &'a CompileIdentity<'a>,
    /// The cell the study compiles as.
    pub(crate) cell: RouteCell,
    /// The parsed route. `None` for a graph-posterior study.
    pub(crate) input: Option<RouteInput<'a>>,
    /// The physical plan compile built for the route record.
    pub(crate) plan: &'a PhysicalExecutionPlan,
    /// What compile was asked to produce.
    pub(crate) goal: &'a CompileGoal,
    proof: CompileProof<'a>,
    /// Compile context.
    pub(crate) ctx: &'a ExecutionContext,
}

/// Lower the parsed route `input` for `goal` and return the completed plan.
/// A failed lowering drops the owned candidate without exposing partial changes.
///
/// # Errors
///
/// The route's lowering refuses, the statistical program cannot supply the
/// carrier a decision goal demands, or compile was cancelled.
pub(crate) fn attach(
    identity: &CompileIdentity<'_>,
    input: RouteInput<'_>,
    plan: PhysicalExecutionPlan,
    goal: &CompileGoal,
    proof: CompileProof<'_>,
    ctx: &ExecutionContext,
) -> Result<PhysicalExecutionPlan, CausalError> {
    let study = identity.study;
    let lowered = lower(&LoweringContext {
        study,
        identity,
        cell: RouteCell::of(&input),
        input: Some(input),
        plan: &plan,
        goal,
        proof,
        ctx,
    })?;
    install(identity, plan, lowered, ctx)
}

/// Offer only the old lowered carrier to a freshly quoted plan. Lowering rebuilds
/// its statistical and physical layers; its existing retention-key and product
/// identity checks decide whether the proof can be reused. No old linear state,
/// scores, physical admission, or fitted operation is transferred.
pub(crate) fn offer_retained_identification(
    identity: &CompileIdentity<'_>,
    previous: Option<&PhysicalExecutionPlan>,
    fresh: &mut PhysicalExecutionPlan,
) {
    let Some(previous) = previous else {
        return;
    };
    let Some(lowered) = previous.lowered() else {
        return;
    };
    let Some(retained) = lowered.retained_identification() else {
        return;
    };
    if retained.key.is_some() && retained.key == identity.retention_key() {
        fresh.lowered.clone_from(&previous.lowered);
    }
}

/// Re-lower compatible numerical options without deriving a new causal proof.
pub(crate) fn reconfigure_retained(
    study: &Study,
    plan: PhysicalExecutionPlan,
    ctx: &ExecutionContext,
) -> Result<PhysicalExecutionPlan, CausalError> {
    let retained = plan.lowered().and_then(LoweredProgram::retained_identification).ok_or(
        CausalError::Unsupported { message: "configured refresh requires retained identification" },
    )?;
    let identity = CompileIdentity::new(study);
    if retained.key.is_none()
        || retained.key != identity.retention_key()
        || retained.product.is_some()
    {
        return Err(CausalError::Unsupported {
            message: "configured refresh cannot change retained identification inputs",
        });
    }
    let cache = study.static_cache().ok_or(CausalError::Unsupported {
        message: "configured refresh requires its retained static proof",
    })?;
    let seal =
        crate::analysis::identification_seal::seal_static(&cache.identification, &cache.estimand)?;
    if retained.static_seal() != Some(seal) {
        return Err(CausalError::Unsupported {
            message: "configured refresh static proof differs from its lowered program",
        });
    }
    let input = study.route_input_classified().ok_or(CausalError::Unsupported {
        message: "configured refresh requires a retained static route",
    })?;
    let mut requoted = study.compile_with_route(&input, ctx)?;
    requoted.lowered = plan.lowered;
    attach(&identity, input, requoted, &CompileGoal::Estimate, CompileProof::Route, ctx)
}

/// Lower a graph-posterior study for `goal` and attach the program to `plan`. The program
/// carries the graphless routes of the route its atoms run, so an atom's design-based output
/// is admitted and stated against the same route as on an explicit structure.
///
/// # Errors
///
/// Graph-posterior compile has no cell for the study's data and query, the
/// lowering refuses, the statistical program cannot supply the carrier a
/// decision goal demands, or compile was cancelled.
pub(crate) fn attach_graph_posterior(
    identity: &CompileIdentity<'_>,
    plan: PhysicalExecutionPlan,
    goal: &CompileGoal,
    ctx: &ExecutionContext,
) -> Result<PhysicalExecutionPlan, CausalError> {
    let study = identity.study;
    let cell = GraphPosteriorCell::classify(study).ok_or(CausalError::Unsupported {
        message: "graph-posterior compile has no route cell for this data and query",
    })?;
    let lowered = lower(&LoweringContext {
        study,
        identity,
        cell: RouteCell::GraphPosterior(cell),
        input: None,
        plan: &plan,
        goal,
        proof: CompileProof::Route,
        ctx,
    })?;
    let lowered = match study.one_shot_route_input() {
        Some(input) => lowered.with_graphless_routes(graphless_routes::select(study, input)),
        None => lowered,
    };
    install(identity, plan, lowered, ctx)
}

/// The cell `study` executes as now, when it classifies as one.
pub(crate) fn expected_cell(study: &Study) -> Option<RouteCell> {
    if study.graph_posterior.is_some() {
        return GraphPosteriorCell::classify(study).map(RouteCell::GraphPosterior);
    }
    study.route_input_classified().map(|input| RouteCell::of(&input))
}

/// Whether `program` was compiled for `study`: the key of every input identification
/// reads (query, graph, data schema, declarations, inference) agrees. A program that
/// recorded no key (an input without a canonical encoding) is bound only to a study
/// that has none either.
pub(crate) fn program_is_bound_to(program: &LoweredProgram, study: &Study) -> bool {
    program.binding() == retention_key(study)
}

/// The numeric and data-policy declarations checked separately from proof reuse.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StudyExecutionBinding {
    plan: Arc<str>,
    identifier: Option<Arc<str>>,
    estimator: Option<Arc<str>>,
    inference: antecedent_io::InferenceBindingWire,
    modality: &'static str,
    schema: [u8; 32],
    missing: Option<antecedent_data::MissingDeclaration>,
    sampling: Option<String>,
    population: Option<antecedent_core::PopulationRegistry>,
    live_owner: Option<LiveStudyOwner>,
    curve_replicates: u32,
    stability_replicates: u32,
    rerandomization_replicates: u32,
}

#[derive(Clone, Debug)]
struct LiveStudyOwner(Arc<()>);

impl PartialEq for LiveStudyOwner {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl StudyExecutionBinding {
    /// Transfer the live callback identity after an explicitly checked validator rebind.
    pub(crate) fn rebind_live_owner(&mut self, previous: &Arc<()>, next: Arc<()>) {
        if let Some(owner) = &mut self.live_owner
            && Arc::ptr_eq(&owner.0, previous)
        {
            *owner = LiveStudyOwner(next);
        }
    }

    /// Transfer only the suite on an admitted second click. An already mismatched
    /// seal cannot be repaired by asking for validation again.
    pub(crate) fn for_refutation(
        &self,
        original: crate::RefuteSuite,
        requested: crate::RefuteSuite,
    ) -> Result<Self, CausalError> {
        if self.inference.validation_suite.as_deref() != original.validation_suite_id() {
            return Err(crate::compile_reason!(
                "route_not_lowered",
                "the sealed validation differs from the original study"
            ));
        }
        let mut next = self.clone();
        next.inference.validation_suite = requested.validation_suite_id().map(str::to_owned);
        Ok(next)
    }

    pub(crate) fn of(
        study: &Study,
        live_only: bool,
        record: &antecedent_contract::LogicalAnalysisPlanRecord,
    ) -> Self {
        use crate::analysis::contract::{
            declared_inference, inference_binding_wire, sampling_identity,
        };

        let (modality, schema) = query_digest::data_schema(&study.data);
        let mut inference = inference_binding_wire(study, declared_inference(study).into());
        // The sealed estimator already names the resolved strategy. An explicit
        // request for that same default adds no settings. Keep mismatched names
        // and configured estimators distinct, and leave the artifact wire intact.
        if let Some(antecedent_io::EstimatorSpecWire::Default(name)) = &inference.estimator_spec
            && record.estimator.as_deref() == Some(name.as_str())
        {
            inference.estimator_spec = None;
        }
        Self {
            plan: Arc::clone(&record.plan_id),
            identifier: record.identifier.clone(),
            estimator: record.estimator.clone(),
            inference,
            modality,
            schema: antecedent_data::source::schema_digest(schema),
            missing: study.declared.missing.clone(),
            sampling: sampling_identity(
                study.declared.sampling_design,
                study.declared.score_dependence.as_ref(),
            ),
            population: study.declared.population_registry.clone(),
            live_owner: (live_only
                || !study.declared.custom_validators.is_empty()
                || study.declared.learner_factories.is_some())
            .then(|| LiveStudyOwner(Arc::clone(&study.live_binding))),
            curve_replicates: study.settings.curve_replicates,
            stability_replicates: study.settings.stability_replicates,
            rerandomization_replicates: study.settings.rerandomization_replicates,
        }
    }

    /// The first sealed choice on which `self` and `executed` disagree.
    ///
    /// Identifier, estimator, inference, missingness, validation, folds and resampling are
    /// frozen in the binding. A per-atom identifier or estimator is not one of these fields:
    /// a program that defers atom operations chooses those when the atom is concrete, and
    /// this comparison does not see them.
    pub(crate) fn differing_choice(&self, executed: &Self) -> Option<&'static str> {
        if self.identifier != executed.identifier {
            return Some("identifier");
        }
        if self.estimator != executed.estimator {
            return Some("estimator");
        }
        if self.inference.inference != executed.inference.inference
            || self.inference.bayesian != executed.inference.bayesian
            || self.inference.estimator_spec != executed.inference.estimator_spec
            || self.inference.overlap_policy != executed.inference.overlap_policy
            || self.inference.observation_options != executed.inference.observation_options
            || self.inference.split != executed.inference.split
            || self.inference.response_options != executed.inference.response_options
            || self.inference.joint_horizons != executed.inference.joint_horizons
            || self.inference.format != executed.inference.format
        {
            return Some("inference");
        }
        if self.missing != executed.missing {
            return Some("missingness");
        }
        if self.inference.validation_suite != executed.inference.validation_suite
            || self.live_owner != executed.live_owner
        {
            return Some("validation");
        }
        if self.sampling != executed.sampling {
            return Some("folds");
        }
        if self.curve_replicates != executed.curve_replicates
            || self.stability_replicates != executed.stability_replicates
            || self.rerandomization_replicates != executed.rerandomization_replicates
            || self.inference.bootstrap_replicates != executed.inference.bootstrap_replicates
        {
            return Some("resampling");
        }
        if self != executed {
            return Some("sealed_binding");
        }
        None
    }

    /// A binding that differs from `self` in exactly `choice`.
    #[cfg(test)]
    pub(crate) fn substitute(&self, choice: &str) -> Self {
        let mut substituted = self.clone();
        match choice {
            "identifier" => substituted.identifier = Some(Arc::from("substituted-identifier")),
            "estimator" => substituted.estimator = Some(Arc::from("substituted-estimator")),
            "inference" => substituted.inference.inference.push_str("-substituted"),
            "missingness" => {
                substituted.missing = match substituted.missing.take() {
                    Some(_) => None,
                    None => Some(antecedent_data::MissingDeclaration::new(
                        antecedent_data::MissingPolicy::ErrorOnMissing,
                    )),
                };
            }
            "validation" => {
                substituted.inference.validation_suite = Some("substituted-validation".to_owned());
            }
            "folds" => substituted.sampling = Some("substituted-folds".to_owned()),
            "resampling" => {
                substituted.curve_replicates = substituted.curve_replicates.saturating_add(1);
            }
            _ => {}
        }
        substituted
    }
}

/// Refuse compile and one-shot run inside the dispatch of a lowered program.
///
/// # Errors
///
/// `public_builder_reentry` when `ctx` carries a lowered-dispatch scope.
pub(crate) fn refuse_reentry(ctx: &ExecutionContext) -> Result<(), CausalError> {
    if ctx.lowered_dispatch().is_some() {
        return Err(crate::unsupported_reason!(
            "public_builder_reentry",
            "a lowered dispatch executes its retained program; it does not compile, prepare or \
             run another study"
        ));
    }
    Ok(())
}

/// Attach `lowered` to `plan`. A quoted design re-plans the physical record from
/// the real width; the retained linear operation has already sized its own plan, and a plan
/// that streams its design holds no resident design to re-quote (the streamed reduction was
/// admitted against the limit when it was chosen).
/// Every route that reads a table also declares its projection and scan, sized from
/// the rows, the columns the route projects and the real design width.
fn install(
    identity: &CompileIdentity<'_>,
    mut plan: PhysicalExecutionPlan,
    lowered: LoweredProgram,
    ctx: &ExecutionContext,
) -> Result<PhysicalExecutionPlan, CausalError> {
    let study = identity.study;
    if let Some(linear) = plan.compiled_linear_program() {
        lowered.require_linear_admission(&plan, linear.identification())?;
    } else {
        lowered.validate_identification_target()?;
    }
    let design = lowered.physical().design();
    let resident = if design.source() == WidthSource::Quoted
        && plan.linear.is_none()
        && !plan.streams_design()
    {
        plan.requote(design, ctx).and_then(|()| plan.quote_route_memory(&lowered, ctx))
    } else {
        plan.quote_route_memory(&lowered, ctx)
    };
    match resident {
        Err(error @ CausalError::Resource { .. }) => {
            let Some(cache) = lowered
                .retained_identification()
                .into_iter()
                .flat_map(RetainedIdentification::caches)
                .find_map(IdentificationCache::static_cache)
            else {
                return Err(error);
            };
            let (Some((estimator, passes, columns)), Some(rows)) = (
                crate::analysis::streamed_route::streamed_estimator(study, &plan, &cache.estimand),
                design.rows(),
            ) else {
                return Err(error);
            };
            plan.bind_streamed_nuisance_views(estimator, passes, columns.max(1), rows.max(1), ctx)?;
        }
        other => other?,
    }
    let mut demand = scan_demand(study, &lowered);
    // A plan that streams its design reads batches and keeps the Gram; it never holds the
    // dense copies the resident scan declares.
    let scan = if let Some(schedule) = plan.streamed_schedule() {
        demand.design_columns = Some(plan.logical.design_columns_hint);
        demand.passes = schedule.passes;
        scan::ScanPlan::streamed(demand, schedule.batch_rows as u64)?
    } else {
        scan::ScanPlan::resident(demand)?
    };
    let operators = scan.operators()?;
    let capabilities = study.declared_capabilities().collect();
    let lowered = lowered
        .with_physical_operators(operators)
        .with_binding(identity.retention_key(), capabilities);
    plan.lowered = Some(Arc::new(lowered));
    plan.execution_binding = Some(Arc::new(StudyExecutionBinding::of(
        study,
        identity.retention_key().is_none(),
        &plan.logical.record,
    )));
    Ok(plan)
}

/// Run [`install`] again. The consumption decision is the first check inside it.
#[cfg(test)]
pub(crate) fn reinstall_for_consumption(
    study: &Study,
    plan: PhysicalExecutionPlan,
    lowered: LoweredProgram,
    ctx: &ExecutionContext,
) -> Result<PhysicalExecutionPlan, CausalError> {
    install(&CompileIdentity::new(study), plan, lowered, ctx)
}

/// What the route reads from the study's data: its rows, the distinct columns the query
/// and the retained adjustment set project, the real design width when the route quotes
/// one, and the passes the statistical program makes over the rows.
fn scan_demand(study: &Study, lowered: &LoweredProgram) -> scan::ScanDemand {
    let rows = match &study.data {
        DataInput::Tabular(data) => data.row_count(),
        DataInput::Temporal(data) | DataInput::Event(data) => data.row_count(),
        DataInput::Panel(data) => data.total_rows(),
        DataInput::MultiEnv(data) => data.environments().iter().map(TableView::row_count).sum(),
    };
    let mut projected: std::collections::HashSet<VariableId> =
        lowered.scientific().query_variables().iter().copied().collect();
    if let Some(retained) = lowered.retained_identification() {
        for cache in retained.caches() {
            if let IdentificationCache::Static(cache) = cache {
                projected.extend(cache.estimand.adjustment_set.iter().copied());
                projected.extend(cache.estimand.instruments.iter().copied());
            }
        }
    }
    let design = lowered.physical().design();
    let replicates =
        lowered.statistical().resampling().map_or(0, |plan| u64::from(plan.replicates()));
    let rescans = u64::from(design.source() == WidthSource::Quoted);
    scan::ScanDemand {
        rows: rows as u64,
        projected_columns: projected.len() as u64,
        design_columns: design.columns(),
        passes: 1 + rescans + replicates,
    }
}

/// Identify at compile what preparation would identify, and retain it with the
/// program, so preparation installs it instead of identifying again.
///
/// `product` is the route's checked identification product bound to its
/// scientific target, when the route builds one.
///
/// # Errors
///
/// Identification refuses, as preparation would have.
pub(crate) fn retain_identification(
    cx: &LoweringContext<'_>,
    product: Option<CompiledIdentificationProduct>,
) -> Result<IdentificationLayer, CausalError> {
    // A compatible numerical reconfiguration lowers its statistical program
    // again, but retains the scientific proof. The key covers every input
    // identification reads; a compiled product must agree independently too.
    if cx.ctx.cancellation.is_cancelled() {
        return Err(CausalError::Cancelled { stage: crate::analysis::stage::STAGE_IDENTIFY });
    }
    if let CompileProof::Swapped(swapped) = cx.proof {
        let mut rebound = swapped.clone();
        rebound.key = cx.identity.retention_key();
        rebound.product = product;
        return Ok(IdentificationLayer::Retained(Arc::new(rebound)));
    }
    if let Some(retained) = cx.plan.lowered().and_then(LoweredProgram::retained_identification)
        && retained.key.is_some()
        && retained.key == cx.identity.retention_key()
        && retained.product.as_ref().map(CompiledIdentificationProduct::identity)
            == product.as_ref().map(CompiledIdentificationProduct::identity)
    {
        return Ok(IdentificationLayer::Retained(Arc::new(retained.clone())));
    }
    let caches = match &cx.proof {
        CompileProof::Static(cache) => vec![IdentificationCache::Static(Arc::clone(cache))],
        _ => cx.study.identify_caches(cx.plan, cx.ctx)?,
    };
    Ok(IdentificationLayer::Retained(Arc::new(RetainedIdentification::new(
        product,
        caches,
        cx.identity.retention_key(),
    )?)))
}

/// The deferred layer of a program whose identification refused at compile.
pub(crate) const fn identification_refused_at_compile() -> IdentificationLayer {
    IdentificationLayer::Deferred { reason: IDENTIFICATION_REFUSED_AT_COMPILE, failure: None }
}

/// The deferred layer of a program whose identification refused at compile because the
/// effect is not identified, retaining the not-identified product so the evidence needs
/// derive from it. The refusal itself is still raised by the stage that consumes the
/// identification.
pub(crate) fn identification_refused_with(failure: IdentificationResult) -> IdentificationLayer {
    IdentificationLayer::Deferred {
        reason: IDENTIFICATION_REFUSED_AT_COMPILE,
        failure: Some(Arc::new(failure)),
    }
}

/// The typed functional `kind` of the study's query on `outcome`, keyed by the
/// query's canonical digest so two queries of one kind lower to different programs.
fn query_functional(
    identity: &CompileIdentity<'_>,
    kind: FunctionalKind,
    outcome: Option<VariableId>,
) -> ProblemTarget {
    ProblemTarget::QueryFunctional { kind, outcome, query: identity.query_digest() }
}

/// The identification product `plan`'s lowered program retained for `study`, picked
/// by `pick`. `None` when the program retained none, or retained it for a study whose
/// query, structure or identification options differ from `study`'s.
fn retained_cache<T>(
    study: &Study,
    plan: &PhysicalExecutionPlan,
    pick: impl Fn(&IdentificationCache) -> Option<&Arc<T>>,
) -> Option<Arc<T>> {
    let retained = plan.lowered()?.retained_identification()?;
    if Some(retained.key?) != retention_key(study) {
        return None;
    }
    retained.caches().iter().find_map(pick).map(Arc::clone)
}

/// The execution proof `plan` retained for `study`: the components of a mediation on the
/// window of a temporal ADMG or PAG, or the probe of a temporal cross-world query.
pub(crate) fn plan_retained_execution_proof<'plan>(
    study: &Study,
    plan: &'plan PhysicalExecutionPlan,
) -> Option<&'plan crate::planner::lowered::RetainedExecutionProof> {
    retained_execution_proof(plan, || retention_key(study))
}

fn retained_execution_proof(
    plan: &PhysicalExecutionPlan,
    retention_key: impl FnOnce() -> Option<[u8; 32]>,
) -> Option<&crate::planner::lowered::RetainedExecutionProof> {
    let retained = plan.lowered()?.retained_identification()?;
    if Some(retained.key?) != retention_key() {
        return None;
    }
    retained.execution_proof()
}

/// The static identification `plan` retained for `study`.
pub(crate) fn plan_retained_static(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedStaticIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::Static(cache) => Some(cache),
        _ => None,
    })
}

/// The PAG envelope `plan` retained for `study`.
pub(crate) fn plan_retained_pag(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedPagIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::Pag(cache) => Some(cache),
        _ => None,
    })
}

/// The CPDAG envelope `plan` retained for `study`.
pub(crate) fn plan_retained_cpdag(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedCpdagIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::Cpdag(cache) => Some(cache),
        _ => None,
    })
}

/// The temporal identification by horizon `plan` retained for `study`.
pub(crate) fn plan_retained_temporal(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedTemporalIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::Temporal(cache) => Some(cache),
        _ => None,
    })
}

/// The temporal class envelope `plan` retained for `study`.
pub(crate) fn plan_retained_temporal_class(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedTemporalClassIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::TemporalClass(cache) => Some(cache),
        _ => None,
    })
}

/// The transport formula and certificate `plan` retained for `study`.
pub(crate) fn plan_retained_transport(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<TransportIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::Transport(cache) => Some(cache),
        _ => None,
    })
}

/// The prepared product when there is one, else the product the plan retained.
/// The flag is `true` only for a prepared product: a compiled plan is not a
/// prepared handle, so it publishes the diagnostics a fresh identification does.
fn prepared_or_retained<T>(
    prepared: Option<&Arc<T>>,
    retained: impl FnOnce() -> Option<Arc<T>>,
) -> Option<(Arc<T>, bool)> {
    match prepared {
        Some(cache) => Some((Arc::clone(cache), true)),
        None => retained().map(|cache| (cache, false)),
    }
}

/// Every single-graph executor takes its identification in one order: the
/// prepared cache, then the product `plan`'s lowered program retained for this
/// study (guarded by the retention key), and only then a fresh identification.
/// Each method returns the first two, with `true` for a prepared cache.
impl Study {
    /// Static identification to reuse.
    pub(crate) fn reuse_static_identification(
        &self,
        plan: &PhysicalExecutionPlan,
    ) -> Option<(Arc<CachedStaticIdentification>, bool)> {
        prepared_or_retained(self.static_cache(), || plan_retained_static(self, plan))
    }

    /// [`Self::reuse_static_identification`] for an executor whose own identifier,
    /// estimator or design inputs can differ from the ones preparation resolves: a
    /// retained product is taken only when `same_inputs` confirms it is the claim
    /// the executor would identify. A prepared cache is taken as before.
    pub(crate) fn reuse_static_identification_if(
        &self,
        plan: &PhysicalExecutionPlan,
        same_inputs: impl FnOnce(&CachedStaticIdentification) -> bool,
    ) -> Option<(Arc<CachedStaticIdentification>, bool)> {
        self.reuse_static_identification(plan)
            .filter(|(cache, prepared)| *prepared || same_inputs(cache))
    }

    /// PAG envelope to reuse.
    pub(crate) fn reuse_pag_identification(
        &self,
        plan: &PhysicalExecutionPlan,
    ) -> Option<(Arc<CachedPagIdentification>, bool)> {
        prepared_or_retained(self.pag_cache(), || plan_retained_pag(self, plan))
    }

    /// CPDAG envelope to reuse.
    pub(crate) fn reuse_cpdag_identification(
        &self,
        plan: &PhysicalExecutionPlan,
    ) -> Option<(Arc<CachedCpdagIdentification>, bool)> {
        prepared_or_retained(self.cpdag_cache(), || plan_retained_cpdag(self, plan))
    }

    /// Temporal identification by horizon to reuse.
    pub(crate) fn reuse_temporal_identification(
        &self,
        plan: &PhysicalExecutionPlan,
    ) -> Option<(Arc<CachedTemporalIdentification>, bool)> {
        prepared_or_retained(self.temporal_cache(), || plan_retained_temporal(self, plan))
    }

    /// Temporal class envelope to reuse.
    pub(crate) fn reuse_temporal_class_identification(
        &self,
        plan: &PhysicalExecutionPlan,
    ) -> Option<(Arc<CachedTemporalClassIdentification>, bool)> {
        prepared_or_retained(self.temporal_class_cache(), || {
            plan_retained_temporal_class(self, plan)
        })
    }

    /// The identification a design operation freezes: the reused static product
    /// (identified from the design query alone), else `fresh`.
    pub(crate) fn design_identification_or(
        &self,
        plan: &PhysicalExecutionPlan,
        fresh: impl FnOnce() -> (IdentificationResult, IdentifiedEstimand),
    ) -> (IdentificationResult, IdentifiedEstimand) {
        match self.reuse_static_identification(plan) {
            Some((cache, _)) => (cache.identification.clone(), cache.estimand.clone()),
            None => fresh(),
        }
    }

    /// Transport formula and certificate to reuse.
    pub(crate) fn reuse_transport_identification(
        &self,
        plan: &PhysicalExecutionPlan,
    ) -> Option<(Arc<TransportIdentification>, bool)> {
        prepared_or_retained(self.transport_cache(), || plan_retained_transport(self, plan))
    }
}

/// The static graph-posterior identification `plan` retained for `study`.
pub(crate) fn plan_retained_graph_posterior(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedGraphPosteriorIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::GraphPosterior(cache) => Some(cache),
        _ => None,
    })
}

/// The DBN-posterior identification `plan` retained for `study`.
pub(crate) fn plan_retained_dbn_posterior(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedDbnPosteriorIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::DbnPosterior(cache) => Some(cache),
        _ => None,
    })
}

/// The temporal class-posterior identification `plan` retained for `study`.
pub(crate) fn plan_retained_temporal_class_posterior(
    study: &Study,
    plan: &PhysicalExecutionPlan,
) -> Option<Arc<CachedTemporalClassPosteriorIdentification>> {
    retained_cache(study, plan, |cache| match cache {
        IdentificationCache::TemporalClassPosterior(cache) => Some(cache),
        _ => None,
    })
}

/// A refusal for a family lowering handed a cell it does not lower.
fn not_lowered_by(family: &str, cx: &LoweringContext<'_>) -> CausalError {
    crate::compile_reason!(
        "route_not_lowered",
        "the {} lowering does not lower {} for this study",
        family,
        cx.cell.as_str()
    )
}

/// The real width of the linear adjustment design `[1 | T | Z…]` over `adjustment`
/// under `contrasts`, quoted from the study's tabular data. The attached program
/// re-plans the physical record from this shape.
///
/// # Errors
///
/// The study's data is not tabular, an adjustment column is missing, or a
/// categorical adjustment variable has no contrast coding.
pub(crate) fn quote_adjustment_width(
    cx: &LoweringContext<'_>,
    adjustment: &[VariableId],
    contrasts: &[(VariableId, Contrast)],
) -> Result<DesignShape, CausalError> {
    let DataInput::Tabular(data) = &cx.study.data else {
        return Err(CausalError::Compile {
            message: "an adjustment design width is quoted from tabular data".into(),
        });
    };
    let quote =
        antecedent_estimate::design_width::quote_adjustment_design(data, adjustment, contrasts)
            .map_err(|error| CausalError::Compile { message: error.to_string() })?;
    Ok(DesignShape::quoted(quote.rows as u64, quote.columns as u64, quote.direct))
}

fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    if cx.ctx.cancellation.is_cancelled() {
        return Err(CausalError::Cancelled { stage: "compile" });
    }
    let parsed = cx.input.as_ref().map(RouteCell::of);
    if let Some(parsed) = parsed.filter(|parsed| *parsed != cx.cell) {
        return Err(crate::compile_reason!(
            "route_not_lowered",
            "the lowering context names {} for a route that parses as {}",
            cx.cell.as_str(),
            parsed.as_str()
        ));
    }
    let lowered = registry::lower_cell(cx)?;
    // The cell's selector picks the graphless routes the study runs under; the program
    // carries them to execution, which reports what it observed against their thresholds.
    Ok(match cx.input {
        Some(input) => lowered.with_graphless_routes(graphless_routes::select(cx.study, input)),
        None => lowered,
    })
}
