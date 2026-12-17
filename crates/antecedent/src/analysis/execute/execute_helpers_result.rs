// SPDX-License-Identifier: MIT OR Apache-2.0

/// Frozen result metadata required to assemble an identified execution without
/// retaining or consulting its mutable `Study` builder.
#[derive(Clone)]
pub(crate) struct IdentifiedResultContext {
    pub(crate) query: CausalQuery,
    pub(crate) graph_class: GraphClass,
    pub(crate) graph_version: u32,
    graph_has_certificate: bool,
    refute_default_downgrade: Option<RefuteSuite>,
    latency_bootstrap_not_applied: Option<(u32, u32)>,
    bootstrap_replicates: u32,
    pub(crate) inference: InferenceMode,
    population_registry: Option<PopulationRegistry>,
    latency_mode: Option<LatencyMode>,
    support_status: Option<crate::support::CellStatus>,
    support_unit: Option<crate::support::UnitRef>,
    structure_source: crate::support::StructureSource,
    tiered: Option<antecedent_graph::TieredBackground>,
    custom_validators: bool,
    /// Declared handling of missing values, frozen with the study.
    pub(crate) missing: Option<antecedent_data::MissingDeclaration>,
}

impl IdentifiedResultContext {
    /// Freeze result metadata from a builder at preparation time.
    #[must_use]
    pub(crate) fn from_study(study: &Study) -> Self {
        Self {
            query: study.query.clone(),
            graph_class: study.graph.class(),
            graph_version: study.graph.version(),
            graph_has_certificate: study.graph_posterior.is_none()
                && (study.graph.as_dag().is_some() || study.graph.as_admg().is_some()),
            refute_default_downgrade: study.refute_default_downgrade,
            latency_bootstrap_not_applied: study.latency_bootstrap_not_applied,
            bootstrap_replicates: study.settings.bootstrap_replicates,
            inference: study.settings.inference.clone(),
            population_registry: study.declared.population_registry.clone(),
            latency_mode: study.latency_mode,
            support_status: study.support_status,
            support_unit: study.support_unit.clone(),
            structure_source: study.structure_source,
            tiered: study.declared.tiered.clone(),
            custom_validators: !study.declared.custom_validators.is_empty(),
            missing: study.declared.missing.clone(),
        }
    }
}

/// Optional finish slots that most identified paths leave at default.
#[derive(Default)]
pub(super) struct IdentifiedExecuteExtras {
    pub certificate: Option<crate::Identification>,
    pub stage_timings_ns: Vec<(Arc<str>, u64)>,
    pub identify_provenance: Option<(Arc<str>, Arc<str>)>,
    pub estimate_provenance: Option<(Arc<str>, Arc<str>)>,
    pub posterior: Option<antecedent_estimate::CausalPosterior>,
    pub mediation_grid: Option<antecedent_estimate::TemporalMediationGrid>,
    pub n_draws: Option<u32>,
    pub predictive_checks: Vec<antecedent_validate::PredictiveCheckReport>,
    /// When set, replaces the identification + overlap + cache diagnostic seed.
    pub diagnostics: Option<Vec<Diagnostic>>,
    pub response: Option<antecedent_core::CausalResponse>,
    pub structural_response: Option<crate::result::StructuralResponseMixture>,
    pub gcm: Option<GcmSlot>,
    pub empty_provenance: bool,
    /// `None` uses the study bootstrap count; `Some(v)` writes `v` (response writes `None`).
    #[allow(
        clippy::option_option,
        reason = "the outer option selects override against the study default, the inner is the written value (response writes None)"
    )]
    pub bootstrap_replicates_requested: Option<Option<u32>>,
}

/// The reused static identification (see `Study::reuse_static_identification`:
/// the prepared cache, then the plan's retained product), else `live`. The flag
/// is `true` only for a prepared cache.
pub(super) fn identification_from_cache_or(
    ctx: &ExecutionContext,
    reused: Option<(Arc<crate::analysis::prepared::CachedStaticIdentification>, bool)>,
    live: impl FnOnce() -> Result<(IdentificationResult, IdentifiedEstimand), CausalError>,
) -> Result<(IdentificationResult, IdentifiedEstimand, bool), CausalError> {
    if let Some((cache, prepared)) = reused {
        return Ok((cache.identification.clone(), cache.estimand.clone(), prepared));
    }
    report_identify_compute(ctx);
    let (identification, estimand) = live()?;
    Ok((identification, estimand, false))
}

/// [`identification_from_cache_or`] for callers that retain the product: a
/// reused product shares its allocation instead of copying it.
pub(super) fn shared_identification_from_cache_or(
    ctx: &ExecutionContext,
    reused: Option<(Arc<crate::analysis::prepared::CachedStaticIdentification>, bool)>,
    live: impl FnOnce() -> Result<(IdentificationResult, IdentifiedEstimand), CausalError>,
) -> Result<(Arc<crate::analysis::prepared::CachedStaticIdentification>, bool), CausalError> {
    if let Some(reused) = reused {
        return Ok(reused);
    }
    report_identify_compute(ctx);
    let (identification, estimand) = live()?;
    Ok((
        Arc::new(crate::analysis::prepared::CachedStaticIdentification {
            identification,
            estimand,
        }),
        false,
    ))
}

/// Tell the progress sink that identification is being computed rather than
/// served from a prepared cache.
///
/// Every compute path (single-graph, PAG envelope, bidirected ADMG, graph and
/// DBN posterior builders, sharp RD) reports this exactly when it identifies,
/// so `exec.identify.cached` on a prepared click is verifiable, not a flag.
pub(crate) fn report_identify_compute(ctx: &ExecutionContext) {
    if let Some(progress) = &ctx.progress {
        progress.report(0.0, crate::analysis::stage::PROGRESS_IDENTIFY_COMPUTE);
    }
}

pub(super) fn nan_effect() -> EffectEstimate {
    EffectEstimate::new(
        f64::NAN,
        f64::NAN,
        antecedent_core::AssumptionSet::default(),
        OverlapPolicy::ExplicitOverride,
    )
}

/// Identified atoms the Interactive latency tier's graph budget left out of the
/// stratified subsample. They were never estimated, so their mass is neither
/// unidentified nor unevaluable; it is reported on its own.
#[derive(Clone, Debug, Default)]
pub(super) struct InteractiveSubsampleDrop {
    /// Graph keys of the dropped identified atoms, in ensemble order.
    pub(super) keys: Vec<u64>,
    /// Absolute weight of the dropped atoms (same units as the ensemble weights).
    pub(super) mass: f64,
}

/// Most dropped keys a subsample diagnostic lists before summarizing the rest.
const SUBSAMPLE_DIAGNOSTIC_KEY_LIMIT: usize = 16;

/// Stratified Interactive subsample returning the dropped identified atoms.
///
/// The returned ensemble has the dropped atoms flagged Unidentified so every
/// downstream mixture excludes them without a fit; callers must report
/// [`InteractiveSubsampleDrop::mass`] as subsampled-out mass rather than as
/// unidentified mass (for an envelope posterior, via
/// [`report_subsampled_out_mass`]). Outside the Interactive tier (or when the
/// identified atoms fit the budget) nothing is dropped.
///
/// A posterior that already fits in [`INTERACTIVE_MAX_ENVELOPE_GRAPHS`] identified
/// atoms is unchanged. A larger posterior keeps as many as the execution budget
/// pays for, highest posterior weight first, by the same stratified subsample.
/// The bytes of those atoms are quoted and compared with the execution memory
/// limit before that subsample allocates. A quote that does not fit stops with
/// a search receipt and does not allocate.
///
/// Call this **after** resolving the shared envelope prior from the first
/// identified atom in original order ([`resolve_envelope_prior_anchor`]), and
/// **before** per-graph estimation so dropped atoms never pay a fit. Subsample
/// must not move the prior anchor.
pub(super) fn interactive_subsample_graphs_accounted(
    latency_mode: Option<LatencyMode>,
    graphs: WeightedGraphSamples,
    ctx: &ExecutionContext,
    diagnostics: &mut Vec<Diagnostic>,
) -> Result<(WeightedGraphSamples, InteractiveSubsampleDrop), CausalError> {
    if latency_mode != Some(LatencyMode::Interactive) {
        return Ok((graphs, InteractiveSubsampleDrop::default()));
    }
    let n_identified =
        graphs.identified.iter().filter(|flag| **flag == GraphIdentFlag::Identified).count();
    // A posterior this small already fit. Passing the historical count takes the
    // subsample's early return, which allocates nothing and keeps every atom.
    let admitted = if n_identified <= INTERACTIVE_MAX_ENVELOPE_GRAPHS {
        INTERACTIVE_MAX_ENVELOPE_GRAPHS
    } else {
        quote_interactive_atoms(&graphs, n_identified, ctx)?
    };
    let mut rng = ctx.rng.stream_for(StreamDomain::Execute, 0xE11E_u64);
    let sub = graphs.stratified_interactive_subsample(admitted, &mut rng)?;
    let keys: Vec<u64> = graphs
        .identified
        .iter()
        .zip(sub.graphs.identified.iter())
        .zip(graphs.graph_keys.iter())
        .filter(|((before, after), _)| {
            **before == GraphIdentFlag::Identified && **after != GraphIdentFlag::Identified
        })
        .map(|(_, key)| *key)
        .collect();
    let drop = InteractiveSubsampleDrop { keys, mass: sub.leftover_identified_mass };
    if sub.approximate {
        diagnostics.push(interactive_subsample_diagnostic(&drop, graphs.total_weight(), admitted));
    }
    Ok((sub.graphs, drop))
}

/// Quote the identified atoms a larger posterior will fit, and stop when the
/// quote does not fit the execution memory limit.
///
/// One atom costs [`INTERACTIVE_ENVELOPE_ATOM_BYTES`]. The cap is the context's
/// memory limit, or the default search memory cap when the pool sets none. The
/// admitted count is how many atoms that cap pays for, and the subsample keeps
/// the highest posterior weights. The comparison goes through a search budget
/// before the subsample allocates.
fn quote_interactive_atoms(
    graphs: &WeightedGraphSamples,
    n_identified: usize,
    ctx: &ExecutionContext,
) -> Result<usize, CausalError> {
    use antecedent_core::{SearchBudget, SearchLimits, SearchStop};

    let cap = ctx.memory_limit_bytes().unwrap_or(antecedent_core::DEFAULT_SEARCH_MEMORY_BYTES);
    let limits = SearchLimits { operations: n_identified, depth: 1 };
    let budget = SearchBudget::with_memory(limits, cap, ctx)
        .map_err(|receipt| interactive_budget_stop(&receipt))?;
    let admitted = interactive_admitted_envelope_atoms(n_identified, ctx.memory_limit_bytes());
    let unevaluated =
        format!("identified atoms count={n_identified} mass={}", graphs.identified_mass());
    let refused = |budget: &SearchBudget<'_>, stop: SearchStop| {
        interactive_budget_stop(&budget.receipt(stop, Vec::new(), vec![unevaluated.clone()]))
    };
    let count = match u64::try_from(admitted) {
        Ok(count) if count > 0 => count,
        _ => return Err(refused(&budget, SearchStop::Memory)),
    };
    let Some(quote) = count.checked_mul(INTERACTIVE_ENVELOPE_ATOM_BYTES) else {
        return Err(refused(&budget, SearchStop::Memory));
    };
    if let Err(stop) = budget.admits(1, quote, count) {
        return Err(refused(&budget, stop));
    }
    Ok(admitted)
}

/// A budget stop before the subsample is entered. Cancellation stays a
/// cancellation; every other stop carries the receipt.
fn interactive_budget_stop(receipt: &antecedent_core::SearchReceipt) -> CausalError {
    if receipt.stop == antecedent_core::SearchStop::Cancelled {
        return CausalError::Cancelled { stage: "interactive envelope" };
    }
    CausalError::Resource {
        message: format!("interactive envelope atoms were not entered ({})", receipt.summary()),
    }
}

/// `estimate.envelope.interactive_subsample`: which identified atoms the
/// Interactive tier skipped, why, and where their mass is reported.
///
/// `admitted` is the count the execution budget paid for.
fn interactive_subsample_diagnostic(
    drop: &InteractiveSubsampleDrop,
    total_weight: f64,
    admitted: usize,
) -> Diagnostic {
    let listed = drop
        .keys
        .iter()
        .take(SUBSAMPLE_DIAGNOSTIC_KEY_LIMIT)
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let more = drop.keys.len().saturating_sub(SUBSAMPLE_DIAGNOSTIC_KEY_LIMIT);
    let listed = if more > 0 { format!("{listed}, +{more} more") } else { listed };
    let fraction = if total_weight > 0.0 { drop.mass / total_weight } else { f64::NAN };
    Diagnostic::new(
        "estimate.envelope.interactive_subsample",
        DiagnosticKind::Scientific,
        DiagnosticSeverity::Info,
        format!(
            "approximate=true leftover_identified_mass={} subsampled_out_mass={fraction} \
             subsampled_out_atoms={} admitted_identified={admitted}; the Interactive latency \
             tier admitted {admitted} identified graph atoms under the execution budget, so \
             these identified atoms were left out of the mixture: [{listed}]; their mass is \
             reported as subsampled_out_mass, not as unidentified or unevaluable mass; rerun \
             at the Standard or Report tier to include every identified atom",
            drop.mass,
            drop.keys.len(),
        ),
    )
    .with_fields([
        ("subsampled_out_atoms", drop.keys.len().to_string()),
        ("admitted_identified", admitted.to_string()),
        ("subsampled_out_keys", drop.keys.iter().map(u64::to_string).collect::<Vec<_>>().join(",")),
    ])
}

/// Interactive graph×effect subsample for paths that fit every atom first:
/// stratified Identified selection as in [`interactive_subsample_graphs_accounted`],
/// then `per_graph` draws filtered to keys that remain Identified.
pub(super) fn maybe_interactive_envelope_subsample(
    latency_mode: Option<LatencyMode>,
    graphs: WeightedGraphSamples,
    per_graph: Vec<GraphEffectDraws>,
    ctx: &ExecutionContext,
    diagnostics: &mut Vec<Diagnostic>,
) -> Result<(WeightedGraphSamples, Vec<GraphEffectDraws>, InteractiveSubsampleDrop), CausalError> {
    let (graphs, drop) =
        interactive_subsample_graphs_accounted(latency_mode, graphs, ctx, diagnostics)?;
    // Same trigger as the subsample's own `approximate` flag.
    if drop.mass <= 0.0 {
        return Ok((graphs, per_graph, drop));
    }
    let keep_keys = identified_envelope_keys(&graphs);
    let filtered: Vec<GraphEffectDraws> =
        per_graph.into_iter().filter(|g| keep_keys.contains(&g.graph_key)).collect();
    Ok((graphs, filtered, drop))
}

/// Split the Interactive subsample's skipped mass out of an envelope posterior.
///
/// [`antecedent_estimate::aggregate_effect_envelope`] sees the subsampled
/// ensemble, where dropped atoms carry the Unidentified flag, so its
/// `unidentified_mass` counts them. This restores `unidentified_mass` to the
/// pre-subsample ensemble's share (atoms on which identification, or on paths
/// that demote failed fits, estimation failed) and reports the dropped share as
/// `subsampled_out_mass`. The identified mixture covers the remainder, so the
/// three categories sum to one. Mass the mixture does not cover, of either
/// kind, leaves the posterior graph-dependent.
pub(super) fn report_subsampled_out_mass(
    posterior: &mut CausalPosterior,
    pre_subsample: &WeightedGraphSamples,
    drop: &InteractiveSubsampleDrop,
) {
    let total = pre_subsample.total_weight();
    if !(total.is_finite() && total > 0.0) {
        return;
    }
    let shares = crate::result::StructuralMasses::shares(
        0.0,
        pre_subsample.unidentified_mass(),
        0.0,
        drop.mass,
        total,
    )
    .unwrap_or(crate::result::StructuralMasses::NONE);
    posterior.unidentified_mass = shares.unidentified;
    posterior.subsampled_out_mass = shares.subsampled_out;
    debug_assert!(
        (pre_subsample.identified_mass() - drop.mass) / total
            + posterior.unidentified_mass
            + posterior.subsampled_out_mass
            <= 1.0 + 1e-9
    );
    if posterior.unidentified_mass > antecedent_core::POSTERIOR_MASS_TOLERANCE
        || posterior.subsampled_out_mass > antecedent_core::POSTERIOR_MASS_TOLERANCE
    {
        posterior.identification = IdentificationStatus::GraphDependent;
    }
}

/// Structured identification-mass fields carried beside an envelope message.
///
/// The reasoning slot reads these; `identified` is absent when the emitter
/// knows only the unidentified share.
pub(crate) fn mass_fields(identified: Option<f64>, unidentified: f64) -> Vec<(Arc<str>, Arc<str>)> {
    let mut fields: Vec<(Arc<str>, Arc<str>)> = Vec::with_capacity(2);
    if let Some(identified) = identified {
        fields.push((Arc::from("identified_mass"), Arc::from(identified.to_string())));
    }
    fields.push((Arc::from("unidentified_mass"), Arc::from(unidentified.to_string())));
    fields
}

/// Envelope mass summary for a Bayesian graph envelope: unidentified mass and,
/// when the Interactive tier skipped atoms, their subsampled-out mass as a
/// separate field (the message is unchanged when nothing was skipped).
pub(super) fn envelope_mass_diagnostic(
    code: impl Into<Arc<str>>,
    posterior: &CausalPosterior,
) -> Diagnostic {
    use std::fmt::Write as _;

    let mut message = format!("unidentified_mass={}", posterior.unidentified_mass);
    if posterior.unevaluable_mass > 0.0 {
        // Distinct from unidentified_mass: this mass was identified but its
        // estimation failed, which is a refusal, not a negative proof.
        let _ = write!(message, ", unevaluable_mass={}", posterior.unevaluable_mass);
    }
    if posterior.subsampled_out_mass > 0.0 {
        let _ = write!(message, ", subsampled_out_mass={}", posterior.subsampled_out_mass);
    }
    let mut fields = mass_fields(None, posterior.unidentified_mass);
    if posterior.unevaluable_mass > 0.0
        && let Ok(mass) = antecedent_core::diagnostic::RouteMass::new(posterior.unevaluable_mass)
        && let Some(bits) = mass.bits()
    {
        fields.push((Arc::from("unevaluable_mass_bits"), Arc::from(bits.to_string())));
    }
    if posterior.subsampled_out_mass > 0.0 {
        // The exact bits, so a consumer reads the mass without parsing the message.
        fields.push((
            Arc::from("subsampled_out_mass_bits"),
            Arc::from(posterior.subsampled_out_mass.to_bits().to_string()),
        ));
    }
    Diagnostic::new(code, DiagnosticKind::Scientific, DiagnosticSeverity::Info, message)
        .with_fields(fields)
}

/// Resolve the shared envelope prior from a prepared Bayesian problem.
///
/// Call while preparing identified atoms in **original envelope order**, before
/// Interactive stratified selection. Subsample must not change which design
/// anchors the prior, and prepare eligibility must be established before
/// selection.
pub(super) fn resolve_envelope_prior_anchor(
    cfg: &BayesianConfig,
    prep: &antecedent_estimate::PreparedBayesianProblem,
    ctx: &ExecutionContext,
) -> Result<(Option<PriorSet>, Option<antecedent_prob::ConflictSummary>), CausalError> {
    resolve_bayesian_prior_with_conflict(cfg, prep, Some(ctx))
}

pub(super) fn response_functional_is_derivative(
    functional: &antecedent_core::ResponseFunctional,
) -> bool {
    matches!(
        functional,
        antecedent_core::ResponseFunctional::AverageDerivative { .. }
            | antecedent_core::ResponseFunctional::PointDerivative { .. }
            | antecedent_core::ResponseFunctional::DirectionalDerivative { .. }
            | antecedent_core::ResponseFunctional::Jacobian { .. }
    )
}

pub(super) fn bayesian_draw_count(inference: &InferenceMode) -> Result<usize, CausalError> {
    match inference {
        InferenceMode::Bayesian(cfg) => {
            if cfg.n_draws < 2 {
                return Err(CausalError::Unsupported {
                    message: "Bayesian inference requires n_draws >= 2; refusing silent rewrite of 0 or 1",
                });
            }
            Ok(cfg.n_draws)
        }
        InferenceMode::Frequentist => Ok(0),
    }
}

/// Wording shared with `Study::estimate_functional_effect`. Checked functional
/// routes call this instead of keeping a second sentence.
const FUNCTIONAL_BAYESIAN_PRIOR_REFUSAL: &str = "functional Bayesian prior transfer requires a declared functional mapping; a backdoor coefficient artifact cannot be applied as an isotropic CPT prior";

/// `None` for frequentist inference. Bayesian routes get a draw count, or the
/// shared functional-prior / `n_draws` refusal.
pub(crate) fn functional_bayesian_draws(
    inference: &InferenceMode,
) -> Result<Option<usize>, CausalError> {
    let InferenceMode::Bayesian(config) = inference else {
        return Ok(None);
    };
    if config.has_transfer() {
        return Err(CausalError::Unsupported { message: FUNCTIONAL_BAYESIAN_PRIOR_REFUSAL });
    }
    Ok(Some(bayesian_draw_count(inference)?))
}

/// Frequentist or Bayesian functional-effect fit against an already checked program.
pub(crate) fn run_functional(
    fitter: &FunctionalEffect,
    prepared: &antecedent_estimate::PreparedFunctionalEffect,
    inference: &InferenceMode,
    status: IdentificationStatus,
    ctx: &ExecutionContext,
) -> Result<(EffectEstimate, Option<CausalPosterior>), CausalError> {
    if let Some(n_draws) = functional_bayesian_draws(inference)? {
        let posterior =
            fitter.estimate_bayesian(prepared, n_draws, status, ctx).map_err(CausalError::from)?;
        let estimate = effect_from_posterior(&posterior)?;
        Ok((estimate, Some(posterior)))
    } else {
        let mut workspace = FunctionalDistributionWorkspace::default();
        let estimate = fitter.estimate(prepared, &mut workspace, ctx).map_err(CausalError::from)?;
        Ok((estimate, None))
    }
}

/// The inputs of one functional fit, in the order every functional fit site keys them. The
/// caller adds the numerical settings of its context.
pub(crate) fn functional_fit_key(
    key: &mut crate::analysis::prepared::base_reuse::FitKey,
    fitter: &FunctionalEffect,
    table: &antecedent_data::TabularData,
    (estimand, identification): (&IdentifiedEstimand, &IdentificationResult),
    coordinates: &impl std::fmt::Debug,
    inference: &InferenceMode,
) {
    key.debug("schema", table.schema())
        .bytes("rows", &table.storage().content_digest())
        .debug("estimand", estimand)
        .arena("arena", &identification.arena)
        .debug("assumptions", &identification.required_assumptions)
        .debug("status", &identification.status)
        .debug("coordinates", coordinates)
        .debug("fitter", fitter)
        .debug("inference", inference);
}

/// [`run_functional`] on `prepared`, the program `fitter` prepared on `table` for `estimand`,
/// `identification` and `coordinates`: served from a prepared handle's base fits when that
/// handle already fitted the same inputs (`site` names the caller's fit), computed otherwise.
#[allow(clippy::too_many_arguments, reason = "the key names every input the fit is handed")]
pub(crate) fn run_functional_sharing_base(
    site: &'static str,
    fitter: &FunctionalEffect,
    prepared: &antecedent_estimate::PreparedFunctionalEffect,
    table: &antecedent_data::TabularData,
    (estimand, identification): (&IdentifiedEstimand, &IdentificationResult),
    coordinates: &impl std::fmt::Debug,
    inference: &InferenceMode,
    ctx: &ExecutionContext,
) -> Result<(EffectEstimate, Option<CausalPosterior>), CausalError> {
    crate::analysis::prepared::base_reuse::reuse(
        site,
        |key| {
            functional_fit_key(
                key,
                fitter,
                table,
                (estimand, identification),
                coordinates,
                inference,
            );
            key.context(ctx);
        },
        || run_functional(fitter, prepared, inference, identification.status, ctx),
    )
}

/// [`antecedent_validate::functional::refute_path`] of `original` on `table`, served from a
/// prepared handle's base fits when that handle already refuted the same inputs, computed
/// otherwise. Each slot of the refuter (the 80% subsets, then with the full suite the 50% half
/// samples) is kept under its own site: a slot's report reads the rows, the query, the estimand
/// and the arena and assumptions it prepares from, the original value and the numerical settings
/// of `ctx`, and not the suite, so the cheap suite's report is the full suite's first.
#[allow(clippy::too_many_arguments, reason = "the key names every input the refuter is handed")]
pub(crate) fn refute_path_sharing_base(
    table: &antecedent_data::TabularData,
    query: &antecedent_core::PathSpecificEffectQuery,
    identification: &IdentificationResult,
    estimand: &IdentifiedEstimand,
    original: f64,
    full: bool,
    ctx: &ExecutionContext,
) -> Result<Vec<antecedent_validate::RefutationReport>, CausalError> {
    const SITES: [&str; 2] = ["refute_path.subset", "refute_path.half_sample"];
    antecedent_validate::functional::refute_path_slots(
        table,
        query,
        identification,
        estimand,
        original,
        if full { SITES.len() } else { 1 },
        ctx,
        |slot, compute| {
            crate::analysis::prepared::base_reuse::reuse(
                SITES[slot],
                |key| {
                    key.debug("schema", table.schema())
                        .bytes("rows", &table.storage().content_digest())
                        .debug("query", query)
                        .debug("estimand", estimand)
                        .arena("arena", &identification.arena)
                        .debug("assumptions", &identification.required_assumptions)
                        .bytes("original", &original.to_bits().to_le_bytes())
                        .context(ctx);
                },
                compute,
            )
        },
    )
    .map_err(CausalError::from)
}

/// Tail shared by the checked functional, path, distribution, and ADMG-response executes.
///
/// [`CheckedResultFinish::new`] takes the fields every execute supplies and defaults the rest
/// to the plain point-effect result: no refutations, distribution, posterior, response, or
/// bootstrap accounting, not cancelled, not early-stopped, the refuted E-value mirrored, and the
/// interval left as derived. Each execute states only where it differs through the `with_*`
/// methods. The wall time is read from `started` when the result is assembled.
#[allow(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent switch of the assembled result (cancelled, early-stopped, refutation mirroring, interval rebinding)"
)]
pub(crate) struct CheckedResultFinish<'a> {
    common: &'a CheckedStaticCommon,
    identification: &'a IdentificationResult,
    estimand: &'a IdentifiedEstimand,
    estimate: EffectEstimate,
    estimate_assumptions: antecedent_core::AssumptionSet,
    diagnostics: Vec<Diagnostic>,
    refutations: Vec<antecedent_validate::RefutationReport>,
    distribution: Option<antecedent_estimate::InterventionalDistributionEstimate>,
    posterior: Option<CausalPosterior>,
    treatment: VariableId,
    outcome: VariableId,
    started: Instant,
    bootstrap_replicates_requested: Option<u32>,
    bootstrap_replicates_ok: Option<u32>,
    n_draws: Option<u32>,
    cancelled: bool,
    early_stopped: bool,
    certificate_query: CausalQuery,
    certificate_graph_class: GraphClass,
    response: Option<CausalResponse>,
    mirror_refuted_evalue: bool,
    rebind_bayesian_interval: bool,
}

impl<'a> CheckedResultFinish<'a> {
    /// A point-effect finish whose estimate assumptions are the estimate's own.
    #[must_use]
    pub(crate) fn new(
        common: &'a CheckedStaticCommon,
        identification: &'a IdentificationResult,
        estimand: &'a IdentifiedEstimand,
        estimate: EffectEstimate,
        started: Instant,
        (treatment, outcome): (VariableId, VariableId),
        (certificate_query, certificate_graph_class): (CausalQuery, GraphClass),
    ) -> Self {
        Self {
            common,
            identification,
            estimand,
            estimate_assumptions: estimate.provenance.assumptions.clone(),
            estimate,
            diagnostics: Vec::new(),
            refutations: Vec::new(),
            distribution: None,
            posterior: None,
            treatment,
            outcome,
            started,
            bootstrap_replicates_requested: None,
            bootstrap_replicates_ok: None,
            n_draws: None,
            cancelled: false,
            early_stopped: false,
            certificate_query,
            certificate_graph_class,
            response: None,
            mirror_refuted_evalue: true,
            rebind_bayesian_interval: false,
        }
    }

    /// The diagnostics the result reports, in order.
    #[must_use]
    pub(crate) fn with_diagnostics(mut self, diagnostics: Vec<Diagnostic>) -> Self {
        self.diagnostics = diagnostics;
        self
    }

    /// The refutation reports attached to the result.
    #[must_use]
    pub(crate) fn with_refutations(
        mut self,
        refutations: Vec<antecedent_validate::RefutationReport>,
    ) -> Self {
        self.refutations = refutations;
        self
    }

    /// The joint posterior, with the draw count it carries.
    #[must_use]
    pub(crate) fn with_posterior(mut self, posterior: Option<CausalPosterior>) -> Self {
        self.n_draws =
            posterior.as_ref().map(|p| u32::try_from(p.draws.n_draws).unwrap_or(u32::MAX));
        self.posterior = posterior;
        self
    }

    /// The draw count, when it is not the posterior's own.
    #[must_use]
    pub(crate) fn with_n_draws(mut self, n_draws: Option<u32>) -> Self {
        self.n_draws = n_draws;
        self
    }

    /// The assumptions recorded on the estimate provenance step, when they differ from the
    /// estimate's own.
    #[must_use]
    pub(crate) fn with_estimate_assumptions(
        mut self,
        assumptions: antecedent_core::AssumptionSet,
    ) -> Self {
        self.estimate_assumptions = assumptions;
        self
    }

    /// Bootstrap accounting: the replicates requested and the replicates that succeeded.
    #[must_use]
    pub(crate) fn with_bootstrap(mut self, requested: Option<u32>, ok: Option<u32>) -> Self {
        self.bootstrap_replicates_requested = requested;
        self.bootstrap_replicates_ok = ok;
        self
    }

    /// Mark the result cancelled and/or early-stopped.
    #[must_use]
    pub(crate) fn with_stop_flags(mut self, cancelled: bool, early_stopped: bool) -> Self {
        self.cancelled = cancelled;
        self.early_stopped = early_stopped;
        self
    }

    /// Carry an interventional distribution as the result payload.
    #[must_use]
    pub(crate) fn with_distribution(
        mut self,
        distribution: antecedent_estimate::InterventionalDistributionEstimate,
    ) -> Self {
        self.distribution = Some(distribution);
        self
    }

    /// Carry a causal response as the result payload.
    #[must_use]
    pub(crate) fn with_response(mut self, response: CausalResponse) -> Self {
        self.response = Some(response);
        self
    }

    /// Skip mirroring a refuted E-value onto the estimate.
    #[must_use]
    pub(crate) fn without_evalue_mirror(mut self) -> Self {
        self.mirror_refuted_evalue = false;
        self
    }

    /// Re-derive the interval binding once the payload is attached.
    #[must_use]
    pub(crate) fn with_rebound_interval(mut self) -> Self {
        self.rebind_bayesian_interval = true;
        self
    }

    /// Assemble the result, reading the wall time at this point.
    #[must_use]
    pub(crate) fn finish(self) -> StudyResult {
        finish_checked_result(self)
    }
}

fn finish_checked_result(finish: CheckedResultFinish<'_>) -> StudyResult {
    let (identify_artifact, identify_operation) =
        crate::strategy_table::identify_provenance_step(finish.common.identifier);
    let (estimate_artifact, estimate_operation) =
        crate::strategy_table::estimate_provenance_step(finish.common.estimator);
    let provenance = provenance_pair(
        (identify_artifact, identify_operation, &[], &finish.identification.required_assumptions),
        (estimate_artifact, estimate_operation, &[identify_artifact], &finish.estimate_assumptions),
    );
    let mut result = assemble_result(AssembleArgs {
        logical: &finish.common.physical.logical.record,
        physical: &finish.common.physical.record,
        identification: finish.identification.clone(),
        estimand: finish.estimand.clone(),
        estimate: finish.estimate,
        posterior: finish.posterior,
        payload: finish.distribution.map_or(
            crate::result::ResultPayload::Scalar,
            crate::result::ResultPayload::Distribution,
        ),
        refutations: finish.refutations,
        diagnostics: finish.diagnostics,
        provenance,
        treatment: finish.treatment,
        outcome: finish.outcome,
        wall_time_ns: elapsed_ns(finish.started),
        latency_mode: finish.common.latency_mode.map(|mode| Arc::from(mode.as_str())),
        stage_timings_ns: Vec::new(),
        bootstrap_replicates_requested: finish.bootstrap_replicates_requested,
        bootstrap_replicates_ok: finish.bootstrap_replicates_ok,
        n_draws: finish.n_draws,
        cancelled: finish.cancelled,
        early_stopped: finish.early_stopped,
        bayesian: finish.common.inference.is_bayesian(),
    });
    // The interval binding was derived above without the response; a route that
    // wants it re-derived asks for `rebind_bayesian_interval`.
    if let Some(response) = finish.response {
        debug_assert!(
            matches!(result.payload, crate::result::ResultPayload::Scalar),
            "a result carries one payload family"
        );
        result.payload = crate::result::ResultPayload::Response(response);
    }
    result.certificate = Some(crate::AnalysisIdentification {
        identification: crate::Identification::Point {
            result: finish.identification.clone(),
            temporal_indexer: None,
            strategy: finish.common.identifier,
            structure_version: finish.common.graph_version,
        },
        query: finish.certificate_query,
        graph_class: finish.certificate_graph_class,
    });
    crate::analysis::helpers::stamp_result_context(
        &mut result,
        (finish.common.support_status, finish.common.support_unit.as_ref()),
        finish.common.structure_source,
        finish.common.population_registry.as_ref(),
        &finish.common.custom_validator_names,
    );
    if finish.mirror_refuted_evalue {
        crate::analysis::helpers::mirror_refuted_evalue(
            &mut result.estimate,
            &result.view.refutations,
        );
    }
    if finish.rebind_bayesian_interval {
        result.rebind_interval(finish.common.inference.is_bayesian());
    }
    result
}

#[cfg(test)]
mod subsampled_mass_standing_tests {
    use super::*;

    #[test]
    fn subsampled_mass_reports_distinct_normalized_reasons() {
        let singleton =
            WeightedGraphSamples::new(vec![1.0], vec![GraphIdentFlag::Identified], vec![1])
                .unwrap();
        let draws = [GraphEffectDraws {
            graph_key: 1,
            effect_draws: (0..32).map(f64::from).collect::<Arc<[f64]>>(),
        }];
        let base = aggregate_effect_envelope(
            &singleton,
            &draws,
            InferenceDiagnostics::analytic("standing test"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        for scale in [1e-20, 1.0, 1e20] {
            for skipped in 0..=2 {
                for unidentified in 0..=2 {
                    let graphs = WeightedGraphSamples::new(
                        vec![scale, f64::from(skipped) * scale, f64::from(unidentified) * scale],
                        vec![
                            GraphIdentFlag::Identified,
                            GraphIdentFlag::Identified,
                            GraphIdentFlag::Unidentified,
                        ],
                        vec![1, 2, 3],
                    )
                    .unwrap();
                    let drop = InteractiveSubsampleDrop {
                        keys: if skipped == 0 { vec![] } else { vec![2] },
                        mass: f64::from(skipped) * scale,
                    };
                    let mut posterior = base.clone();
                    report_subsampled_out_mass(&mut posterior, &graphs, &drop);
                    let total = f64::from(1 + skipped + unidentified);
                    assert!(
                        (posterior.unidentified_mass - f64::from(unidentified) / total).abs()
                            < 1e-12
                    );
                    assert!(
                        (posterior.subsampled_out_mass - f64::from(skipped) / total).abs() < 1e-12
                    );
                    let expected = if skipped == 0 && unidentified == 0 {
                        IdentificationStatus::NonparametricallyIdentified
                    } else {
                        IdentificationStatus::GraphDependent
                    };
                    assert_eq!(
                        posterior.identification, expected,
                        "scale={scale}, skipped={skipped}, unidentified={unidentified}"
                    );
                }
            }
        }
    }
}
