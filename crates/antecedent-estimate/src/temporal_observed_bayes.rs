//! Observed-data Bayesian Gaussian temporal mechanisms.
//!
//! Data augmentation samples selected/missing and censored outcomes, conditional
//! on every Gaussian child equation as well as the outcome equation. Stationary
//! coefficients are shared across time. Under the declared observation
//! independence and distinct nuisance parameters/priors, the selection-indicator
//! or censoring-bound likelihood factors out of the outcome posterior. Censoring
//! event inequalities remain in the outcome likelihood; no estimated IPCW weights or
//! corrected pseudo-outcomes are treated as complete Gaussian data.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![cfg_attr(
    test,
    allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "test fixtures index with small literals"
    )
)]

use crate::arm::TreatmentArm;
use crate::{
    BayesianGComputationAte, CausalPosterior, EstimationError, SequentialMechanismOverlay,
    SequentialNodeOverlay, TemporalIdentification, TemporalInterventionKind,
    TemporalInterventionPlan, plan_from_response_query,
};
use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, CausalResponse, CausalRng, Diagnostic, DiagnosticKind, DiagnosticScope,
    DiagnosticSeverity, ExecutionContext, HorizonIdentification, IdentificationStatus,
    ObservationSpec, ParametricAssumption, ResponseFunctional, ResponseIdentification,
    ResponseQuery, ResponseUncertainty, ResponseValue, SupportDiagnostic, SupportRegion,
    SupportReport, SupportStatus, TemporalResponseSpec, VariableId,
};
use antecedent_data::{TableView, TemporalIndexer, TimeSeriesData};
use antecedent_expr::IdentifiedEstimand;
use antecedent_graph::{DenseNodeId, TemporalDag};
use antecedent_kernels::{quantile_type7_sorted, standard_normal};
use antecedent_prob::{
    BayesDesignRef, BayesFitOptions, BayesLikelihood, GaussianCoefficientPrior,
    HessianFactorization, InferenceDiagnostics, LaplaceWorkspace, McmcSummary, PosteriorDraws,
    PosteriorQuantityKind, PosteriorSchema, PosteriorSummary, PriorSet, PriorSpec,
    fit_conjugate_gaussian, mcmc_summary,
};
use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

type ModelColumns<'a> = BTreeMap<VariableId, Cow<'a, [f64]>>;

#[derive(Clone, Copy, Debug)]
enum Observation {
    Exact(f64),
    Missing,
    Lower(f64),
    Upper(f64),
}

struct Mechanism {
    variable: VariableId,
    parents: Vec<(VariableId, usize)>,
    history: usize,
    beta: Vec<f64>,
    variance: f64,
    matrix: Vec<f64>,
    design_initialized: bool,
    design_varies: bool,
    y: Vec<f64>,
    prior: PriorSet,
    workspace: LaplaceWorkspace,
}
impl Mechanism {
    fn mean(&self, data: &ModelColumns<'_>, row: usize) -> f64 {
        self.beta[0]
            + self
                .parents
                .iter()
                .enumerate()
                .map(|(j, (v, lag))| self.beta[j + 1] * data[v][row - lag])
                .sum::<f64>()
    }
    fn draw(
        &mut self,
        data: &ModelColumns<'_>,
        rng: &mut CausalRng,
    ) -> Result<(), EstimationError> {
        let n = self.y.len();
        if !self.design_initialized || self.design_varies {
            self.matrix[..n].fill(1.0);
            for (j, (v, lag)) in self.parents.iter().enumerate() {
                self.matrix[(j + 1) * n..(j + 2) * n]
                    .copy_from_slice(&data[v][self.history - lag..self.history - lag + n]);
            }
            // X changes only when a parent is the augmented latent outcome.
            // The conjugate backend always recomputes X'y and y'y, so its X'X
            // cache remains valid when only the response changes between sweeps.
            self.workspace.invalidate_design();
            self.design_initialized = true;
        }
        self.y.copy_from_slice(&data[&self.variable][self.history..]);
        let fit = fit_conjugate_gaussian(
            BayesDesignRef {
                x_colmajor: &self.matrix,
                nrows: n,
                ncols: self.beta.len(),
                y: &self.y,
                weights: None,
                offsets: None,
            },
            &self.prior,
            &BayesFitOptions { n_draws: 1, seed: rng.next_u64(), ..BayesFitOptions::default() },
            &mut self.workspace,
        )?;
        for j in 0..self.beta.len() {
            self.beta[j] = fit.draws.column(j)?[0];
        }
        self.variance = fit.draws.column(self.beta.len())?[0];
        Ok(())
    }
}

fn read_column(
    data: &TimeSeriesData,
    variable: VariableId,
) -> Result<Cow<'_, [f64]>, EstimationError> {
    Ok(data.float64_cow(variable)?)
}

fn observations(
    data: &TimeSeriesData,
    query: &ResponseQuery,
    outcome: VariableId,
) -> Result<Vec<Observation>, EstimationError> {
    query.require_supported_temporal_observation()?;
    let (latent, observed, indicator, censor) = match query.observation {
        ObservationSpec::Selected { latent, observed, indicator } => {
            (latent, observed, indicator, None)
        }
        ObservationSpec::RightCensored { latent, observed, event, censoring } => {
            (latent, observed, event, Some((censoring, true)))
        }
        ObservationSpec::LeftCensored { latent, observed, event, censoring } => {
            (latent, observed, event, Some((censoring, false)))
        }
        _ => {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "observed temporal posterior needs selection or one-sided censoring",
            ));
        }
    };
    if latent != outcome {
        return Err(EstimationError::unsupported(
            "observation latent must be the response outcome",
        ));
    }
    let y = read_column(data, observed)?;
    let flags = read_column(data, indicator)?;
    let bounds = censor.map(|(v, _)| read_column(data, v)).transpose()?;
    let mut result = Vec::with_capacity(y.len());
    for i in 0..y.len() {
        // The flag column is a 0/1 coding written by the data layer: any other value is refused.
        let Some(arm) = TreatmentArm::exact(flags[i]) else {
            return Err(EstimationError::data_msg(
                "observation indicator must be complete binary data",
            ));
        };
        if arm.is_treated() {
            if !y[i].is_finite() {
                return Err(EstimationError::data_msg("observed outcome must be finite"));
            }
            if let Some((_, right)) = censor {
                let bound = bounds
                    .as_ref()
                    .ok_or_else(|| EstimationError::data_msg("censoring column is missing"))?[i];
                if !bound.is_finite() || (right && y[i] > bound) || (!right && y[i] < bound) {
                    return Err(EstimationError::data_msg(
                        "event outcome contradicts its censoring bound",
                    ));
                }
            }
            result.push(Observation::Exact(y[i]));
        } else if let Some((_, right)) = censor {
            let bound = bounds
                .as_ref()
                .ok_or_else(|| EstimationError::data_msg("censoring column is missing"))?[i];
            if !bound.is_finite() {
                return Err(EstimationError::data_msg("censoring bound must be finite"));
            }
            result.push(if right { Observation::Lower(bound) } else { Observation::Upper(bound) });
        } else {
            result.push(Observation::Missing);
        }
    }
    Ok(result)
}

// Robert's exponential rejection proposal avoids inverse-CDF cancellation in
// the normal tail; ordinary rejection has acceptance at least 1/2 for a <= 0.
fn lower_normal(a: f64, rng: &mut CausalRng) -> Result<f64, EstimationError> {
    if !a.is_finite() {
        return Err(EstimationError::stats_msg("nonfinite standardized censoring bound"));
    }
    for _ in 0..100_000 {
        if a <= 0.0 {
            let z = standard_normal(rng);
            if z >= a {
                return Ok(z);
            }
        } else {
            let rate = 0.5 * a + 0.5 * a.hypot(2.0);
            let z = a - rng.next_f64().max(f64::MIN_POSITIVE).ln() / rate;
            if rng.next_f64() <= (-0.5 * (z - rate).powi(2)).exp() {
                return Ok(z);
            }
        }
    }
    Err(EstimationError::stats_msg("truncated Gaussian sampler failed to accept"))
}
/// Stream salt separating a chain's start draws from its sampling draws.
const CHAIN_START_STREAM: u64 = 0x5EED_57A2_7C4A_1B03;

/// One chain's initial outcome path: exact outcomes as observed, every latent row (missing
/// or censored) drawn from `N(center, spread²)` and, for a censored row, reflected into
/// the admissible side of its bound. Chains started at the same point differ only by RNG
/// stream, so their R-hat could not expose a slow-mixing latent block; `center` and
/// `spread` are the mean and standard deviation of the exact outcomes, wider than the
/// conditional posterior of a latent row.
fn dispersed_latent_start(
    observations: &[Observation],
    center: f64,
    spread: f64,
    rng: &mut CausalRng,
) -> Vec<f64> {
    observations
        .iter()
        .map(|&o| match o {
            Observation::Exact(y) => y,
            Observation::Missing => center + spread * standard_normal(rng),
            Observation::Lower(bound) => {
                bound + (center + spread * standard_normal(rng) - bound).abs()
            }
            Observation::Upper(bound) => {
                bound - (center + spread * standard_normal(rng) - bound).abs()
            }
        })
        .collect()
}

fn latent_draw(
    mean: f64,
    sd: f64,
    observation: Observation,
    rng: &mut CausalRng,
) -> Result<f64, EstimationError> {
    let value = match observation {
        Observation::Exact(value) => value,
        Observation::Missing => mean + sd * standard_normal(rng),
        Observation::Lower(bound) => {
            (mean + sd * lower_normal((bound - mean) / sd, rng)?).max(bound)
        }
        Observation::Upper(bound) => {
            (mean - sd * lower_normal((mean - bound) / sd, rng)?).min(bound)
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(EstimationError::stats_msg("nonfinite latent outcome draw"))
    }
}

type MechanismTemplates = BTreeMap<VariableId, Vec<(VariableId, usize)>>;

// One canonical order for coefficient fitting and compiled response evaluation.
#[allow(
    clippy::cast_possible_truncation,
    reason = "dense node ids and row indices are u32 by construction, so every index below the graph's node count fits"
)]
fn mechanism_templates(
    graph: &TemporalDag,
    outcome: VariableId,
) -> Result<MechanismTemplates, EstimationError> {
    mechanism_templates_inner(graph, outcome, None)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "the value is bounded by the validated estimator input"
)]
fn mechanism_templates_inner(
    graph: &TemporalDag,
    outcome: VariableId,
    ctx: Option<&ExecutionContext>,
) -> Result<MechanismTemplates, EstimationError> {
    let mut parents: BTreeMap<VariableId, Vec<(VariableId, usize)>> = BTreeMap::new();
    parents.insert(outcome, Vec::new());
    for node in 0..graph.node_count() {
        if ctx.is_some_and(|ctx| ctx.cancellation.is_cancelled()) {
            return Err(antecedent_core::TemporalMaterializationError::Cancelled.into());
        }
        let child = graph.temporal_key(DenseNodeId::from_raw(node as u32)).ok_or_else(|| {
            EstimationError::data_msg("temporal node is missing from the unfolded graph")
        })?;
        if child.offset != 0 {
            continue;
        }
        let entry = parents.entry(child.variable).or_default();
        for &p in graph.parents(DenseNodeId::from_raw(node as u32)) {
            if ctx.is_some_and(|ctx| ctx.cancellation.is_cancelled()) {
                return Err(antecedent_core::TemporalMaterializationError::Cancelled.into());
            }
            let parent = graph.temporal_key(p).ok_or_else(|| {
                EstimationError::data_msg("temporal parent is missing from the unfolded graph")
            })?;
            entry.push((
                parent.variable,
                parent.offset.checked_neg().and_then(|lag| usize::try_from(lag).ok()).ok_or_else(
                    || EstimationError::unsupported("invalid parent lag in temporal model"),
                )?,
            ));
        }
        entry.sort();
    }
    parents.retain(|v, p| *v == outcome || !p.is_empty());
    Ok(parents)
}

fn mechanisms(
    data: &TimeSeriesData,
    graph: &TemporalDag,
    outcome: VariableId,
    scale: f64,
) -> Result<Vec<Mechanism>, EstimationError> {
    let parents = mechanism_templates(graph, outcome)?;
    parents
        .into_iter()
        .map(|(variable, parents)| {
            let history = parents.iter().map(|(_, lag)| *lag).max().unwrap_or(0);
            let n = data
                .row_count()
                .checked_sub(history)
                .filter(|&n| n > parents.len() + 2)
                .ok_or_else(|| {
                    EstimationError::data_msg("too few time rows for observed-data mechanism")
                })?;
            let p = parents.len() + 1;
            let mut prior = PriorSet::weakly_informative(p);
            prior.specs.retain(|s| !matches!(s, PriorSpec::GaussianCoefficients(_)));
            prior.specs.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior::isotropic(
                p, scale,
            )));
            let design_varies = parents.iter().any(|(v, _)| *v == outcome);
            Ok(Mechanism {
                variable,
                parents,
                history,
                beta: vec![0.0; p],
                variance: 1.0,
                matrix: vec![0.0; n * p],
                design_initialized: false,
                design_varies,
                y: vec![0.0; n],
                prior,
                workspace: LaplaceWorkspace::default(),
            })
        })
        .collect()
}

struct LatentConditional {
    owner: usize,
    /// (Mechanism, coefficient, lag), in the order used to sum contributions.
    children: Vec<(usize, usize, usize)>,
}

impl LatentConditional {
    fn new(models: &[Mechanism], outcome: VariableId) -> Result<Self, EstimationError> {
        let owner = models
            .iter()
            .position(|model| model.variable == outcome)
            .ok_or_else(|| EstimationError::data_msg("outcome mechanism is missing"))?;
        let children =
            models
                .iter()
                .enumerate()
                .flat_map(|(model, mechanism)| {
                    mechanism.parents.iter().enumerate().filter_map(move |(j, &(v, lag))| {
                        (v == outcome).then_some((model, j + 1, lag))
                    })
                })
                .collect();
        Ok(Self { owner, children })
    }
}

fn sweep(
    data: &mut ModelColumns<'_>,
    outcome: VariableId,
    observations: &[Observation],
    models: &[Mechanism],
    conditional: &LatentConditional,
    initial_variance: f64,
    rng: &mut CausalRng,
) -> Result<(), EstimationError> {
    let owner = &models[conditional.owner];
    for (row, &observation) in observations.iter().enumerate() {
        if matches!(observation, Observation::Exact(_)) {
            continue;
        }
        let (mut precision, mut linear) = if row >= owner.history {
            (1.0 / owner.variance, owner.mean(data, row) / owner.variance)
        } else {
            (1.0 / initial_variance, 0.0)
        };
        // All observed and latent descendants contribute to the conditional.
        for &(mechanism, coefficient, lag) in &conditional.children {
            let model = &models[mechanism];
            let child = row + lag;
            if child < model.history || child >= observations.len() {
                continue;
            }
            let b = model.beta[coefficient];
            let without = model.mean(data, child) - b * data[&outcome][row];
            precision += b * b / model.variance;
            linear += b * (data[&model.variable][child] - without) / model.variance;
        }
        let value = latent_draw(linear / precision, 1.0 / precision.sqrt(), observation, rng)?;
        let column = data
            .get_mut(&outcome)
            .ok_or_else(|| EstimationError::data_msg("latent outcome column is missing"))?;
        column.to_mut()[row] = value;
    }
    Ok(())
}

struct EvaluationNode {
    variable: VariableId,
    // Absent for exogenous variables and copies with any parent outside the
    // finite unfolding: these copies use the empirical boundary distribution.
    mechanism: Option<(usize, Vec<usize>)>,
    overlay: Option<SequentialMechanismOverlay>,
}
struct Evaluation {
    overlay_lease: Option<antecedent_core::execution::AdmissionLease>,
    _evaluation_lease: antecedent_core::execution::AdmissionLease,
    order: Vec<usize>,
    nodes: Vec<EvaluationNode>,
    outcome: usize,
}
fn retain_outcome_dependencies(
    order: &mut Vec<usize>,
    nodes: &[EvaluationNode],
    outcome: usize,
    ctx: &ExecutionContext,
) -> Result<(), EstimationError> {
    use antecedent_core::TemporalMaterializationError as T;
    // Evaluate only dependencies of the requested cell. The indexer can
    // include unrelated schema columns without an empirical model/mean.
    let mut needed = vec![false; nodes.len()];
    let mut pending = vec![outcome];
    while let Some(i) = pending.pop() {
        if ctx.cancellation.is_cancelled() {
            return Err(T::Cancelled.into());
        }
        if needed[i] {
            continue;
        }
        needed[i] = true;
        if nodes[i].overlay.is_some_and(|overlay| overlay.node.level.is_some()) {
            continue;
        }
        if let Some((_, parents)) = &nodes[i].mechanism {
            pending.extend(parents.iter().copied());
        }
    }
    order.retain(|&i| needed[i]);
    Ok(())
}

impl Evaluation {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "dense node ids and row indices are u32 by construction, so every index below the graph's node count fits"
    )]
    #[allow(
        clippy::too_many_lines,
        reason = "the bounded estimation procedure keeps its related calculations together"
    )]
    fn new(
        graph: &TemporalDag,
        indexer: &TemporalIndexer,
        outcome: VariableId,
        horizon: u32,
        overlays: Vec<SequentialMechanismOverlay>,
        budget: &mut antecedent_core::TemporalBudget,
        ctx: &ExecutionContext,
    ) -> Result<Self, EstimationError> {
        use antecedent_core::TemporalMaterializationError as T;
        let unfolded = graph.unfold_within(indexer.clone(), budget, ctx)?;
        let n = u64::try_from(indexer.dense_len())
            .map_err(|_| T::Limit { dimension: "graph nodes" })?;
        budget.charge_work(n)?;
        let mut edges = 0u64;
        for i in 0..indexer.dense_len() {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            edges = edges
                .checked_add(unfolded.dag.children(DenseNodeId::from_index(i)).len() as u64)
                .ok_or(T::Limit { dimension: "graph edges" })?;
        }
        let template_nodes = graph.node_count() as u64;
        budget.charge_work(template_nodes)?;
        let mut template_edges = 0u64;
        for i in 0..graph.node_count() {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            template_edges = template_edges
                .checked_add(graph.parents(DenseNodeId::from_index(i)).len() as u64)
                .ok_or(T::Limit { dimension: "work" })?;
        }
        let slices = u64::from(indexer.history())
            .checked_add(u64::from(indexer.horizon()))
            .ok_or(T::Limit { dimension: "work" })?;
        let parent_steps =
            template_edges.checked_mul(slices).ok_or(T::Limit { dimension: "work" })?;
        let work = n
            .checked_mul(16)
            .and_then(|n| edges.checked_mul(16).and_then(|e| n.checked_add(e)))
            .and_then(|n| parent_steps.checked_mul(32).and_then(|e| n.checked_add(e)))
            .ok_or(T::Limit { dimension: "work" })?;
        budget.charge_work(work)?;
        let bytes = n
            .checked_mul(1024)
            .and_then(|n| edges.checked_mul(512).and_then(|e| n.checked_add(e)))
            .and_then(|n| parent_steps.checked_mul(128).and_then(|e| n.checked_add(e)))
            .and_then(|n| n.checked_add(4096))
            .ok_or(T::Limit { dimension: "bytes" })?;
        if bytes > budget.limits().max_bytes {
            return Err(T::Limit { dimension: "bytes" }.into());
        }
        let evaluation_lease = ctx
            .acquire_admission(0, bytes)
            .map_err(crate::temporal_response::temporal_admission_error)?;
        let mut order = Vec::with_capacity(indexer.dense_len());
        for id in unfolded.topological_order() {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            order.push(id.as_usize());
        }
        let mut keys = Vec::with_capacity(indexer.dense_len());
        let mut positions = BTreeMap::new();
        for i in 0..unfolded.dag.node_count() {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            let key = indexer.key_of(i as u32)?;
            positions.insert((key.variable, key.offset), i);
            keys.push(key);
        }
        let mut templates = BTreeMap::new();
        for (i, (variable, parents)) in
            mechanism_templates_inner(graph, outcome, Some(ctx))?.into_iter().enumerate()
        {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            templates.insert(variable, (i, parents));
        }
        let mut nodes = Vec::with_capacity(keys.len());
        for key in &keys {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            let mechanism = if let Some((model, parents)) = templates.get(&key.variable) {
                let mut positions_for_parents = Vec::with_capacity(parents.len());
                let mut complete = true;
                for (variable, lag) in parents {
                    if ctx.cancellation.is_cancelled() {
                        return Err(T::Cancelled.into());
                    }
                    let position = i32::try_from(*lag)
                        .ok()
                        .and_then(|lag| key.offset.checked_sub(lag))
                        .and_then(|offset| positions.get(&(*variable, offset)).copied());
                    if let Some(position) = position {
                        positions_for_parents.push(position);
                    } else {
                        complete = false;
                        break;
                    }
                }
                complete.then_some((*model, positions_for_parents))
            } else {
                None
            };
            nodes.push(EvaluationNode { variable: key.variable, mechanism, overlay: None });
        }
        for overlay in overlays {
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            let position =
                positions.get(&(overlay.node.variable, overlay.node.offset)).ok_or_else(|| {
                    EstimationError::data_msg("intervention outside temporal unfolding")
                })?;
            if nodes[*position].overlay.replace(overlay).is_some() {
                return Err(EstimationError::data_msg(
                    "duplicate temporal intervention assignment",
                ));
            }
        }
        let offset = i32::try_from(horizon)
            .map_err(|_| EstimationError::data_msg("horizon overflow"))?
            .checked_sub(1)
            .ok_or_else(|| EstimationError::data_msg("horizon overflow"))?;
        let outcome = *positions
            .get(&(outcome, offset))
            .ok_or_else(|| EstimationError::data_msg("outcome outside temporal unfolding"))?;
        retain_outcome_dependencies(&mut order, &nodes, outcome, ctx)?;
        Ok(Self { overlay_lease: None, _evaluation_lease: evaluation_lease, order, nodes, outcome })
    }
    fn value(&self, models: &[Mechanism], means: &BTreeMap<VariableId, f64>) -> f64 {
        crate::temporal_sequential::propagate_linear_level(
            &self.order,
            self.nodes.len(),
            self.outcome,
            |i| self.nodes[i].overlay,
            |i, values| {
                let node = &self.nodes[i];
                node.mechanism.as_ref().map_or_else(
                    || means[&node.variable],
                    |(model, parents)| {
                        crate::temporal_sequential::linear_natural(
                            &models[*model].beta,
                            parents,
                            values,
                        )
                    },
                )
            },
        )
    }
}

/// The resolved response target of a validated request.
struct ResponseTarget {
    outcome: VariableId,
    treatment: VariableId,
    /// The dose grid of a mean curve; `None` for an intervention-response cell.
    doses: Option<Vec<f64>>,
}

/// The identified estimand of each requested horizon with its unfolded-graph indexer.
type Horizons<'a> = &'a [(&'a IdentifiedEstimand, &'a TemporalIndexer)];

/// What the data augmentation starts from: the outcome's observation states, the observed
/// non-outcome columns and the moments of the
/// exact outcomes that disperse each chain's latent start.
struct ObservedInputs<'a> {
    observations: Vec<Observation>,
    base: ModelColumns<'a>,
    center: f64,
    spread: f64,
}

/// The retained draws of every chain: the response cells (cell-major) and, per retained sweep,
/// the mechanism parameters followed by the cell values, as the convergence summary reads them.
struct ChainDraws {
    cells: Vec<f64>,
    parameters: Vec<f64>,
    chains: usize,
    per_chain: usize,
    warmup: usize,
    n_parameters: usize,
    count: usize,
    /// Holds the admitted buffer bytes until the draws are consumed.
    _admission: antecedent_core::execution::AdmissionLease,
}

/// Infer a temporal mean surface from the selected/censored Gaussian likelihood.
///
/// Four data-augmentation chains share each stationary mechanism across time.
/// At least 1024 retained sweeps per chain and 512 warmup sweeps are used; the
/// ordinary R-hat/ESS publication gate applies. Observation nuisance parameters
/// have distinct independent priors. Independence applies to the selection-indicator
/// or censoring-bound trajectory; censoring event inequalities remain in the likelihood.
/// Initial latent history has independent N(0, `prior_scale²`) priors. This is a
/// parametric observed-data model, not a Bayesian IPCW pseudo-likelihood.
///
/// The estimate runs in stages: validate the request and resolve its target, prepare the
/// observed inputs, compile one evaluation per dose and horizon cell, run the Gibbs chains,
/// check their convergence, and assemble the response and posterior from the same draws.
///
/// # Errors
/// Invalid observation data, incompatible priors/likelihood, numerical failure,
/// cancellation, or failure of the MCMC publication gate.
pub fn estimate_observed_temporal_response(
    data: &TimeSeriesData,
    graph: &TemporalDag,
    identified: TemporalIdentification<'_>,
    query: &ResponseQuery,
    estimator: &BayesianGComputationAte,
    ctx: &ExecutionContext,
) -> Result<(CausalResponse, CausalPosterior), EstimationError> {
    let TemporalIdentification { horizons: identifications, status, mut assumptions } = identified;
    let mut temporal_budget =
        antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits());
    let temporal = validate_request(
        query,
        estimator,
        ctx,
        identifications.len(),
        status,
        &mut temporal_budget,
    )?;
    let target = response_target(query)?;
    require_observation_containment(data, query, identifications, &target)?;
    let mut inputs = observed_inputs(data, graph, query, target.outcome)?;
    let planned = plan_from_response_query(query, &mut temporal_budget, ctx)?;
    if planned
        .as_ref()
        .and_then(TemporalInterventionPlan::mechanism_overlays)
        .is_some_and(|mut overlays| overlays.any(|overlay| overlay.bounds.is_some()))
    {
        assumptions.push(SequentialMechanismOverlay::mean_target_assumption());
    }
    let (evaluations, grid) = compile_cells(
        graph,
        temporal,
        planned.as_ref(),
        identifications,
        &target,
        &mut temporal_budget,
        ctx,
    )?;
    let sweeps = run_chains(data, graph, estimator, ctx, &target, &mut inputs, &evaluations)?;
    let (diagnostics, summary) = gibbs_diagnostics(&sweeps)?;
    assumptions.push(observation_assumption(query));
    let cells = evaluations.len();
    let ChainDraws { cells: values, count, .. } = sweeps;
    let schema = PosteriorSchema {
        quantities: (0..cells)
            .map(|cell| PosteriorQuantityKind::Scalar {
                name: format!("response.cell.{cell}").into(),
            })
            .collect::<Vec<_>>()
            .into(),
    };
    let draws = PosteriorDraws::from_column_major(schema, count, values)?;
    let summaries = draws.summarize();
    let response = assemble_response(
        ResponseContext {
            query,
            temporal,
            identifications,
            status,
            assumptions: &assumptions,
            grid,
            dose_axis: target.doses.is_some(),
            cells,
            count,
        },
        &draws,
        &summaries,
        &summary,
    )?;
    let posterior = CausalPosterior {
        subsampled_out_mass: 0.0,
        unevaluable_mass: 0.0,
        draws,
        summaries,
        identification: status,
        prior_sensitivity: None,
        conflict_summary: None,
        diagnostics,
        assumptions,
        unidentified_mass: 0.0,
        early_stopped: false,
        treatment_contrast: None,
        preparation: None,
    };
    Ok((response, posterior))
}

/// Check the estimator, the cancellation state and that every requested horizon is identified;
/// the request's temporal specification.
fn validate_request<'q>(
    query: &'q ResponseQuery,
    estimator: &BayesianGComputationAte,
    ctx: &ExecutionContext,
    horizon_count: usize,
    status: IdentificationStatus,
    budget: &mut antecedent_core::TemporalBudget,
) -> Result<&'q TemporalResponseSpec, EstimationError> {
    crate::validate_temporal_response_within(query, budget, ctx)?;
    if ctx.cancellation.is_cancelled() {
        return Err(EstimationError::data_msg("observed temporal posterior cancelled"));
    }
    if estimator.likelihood != BayesLikelihood::GaussianIdentity || estimator.prior.is_some() {
        return Err(EstimationError::unsupported_coded(
            antecedent_core::reason_code!("route_not_supported"),
            "observed temporal mechanisms require Gaussian likelihood and independent isotropic mechanism priors",
        ));
    }
    if !estimator.prior_scale.is_finite() || estimator.prior_scale <= 0.0 {
        return Err(EstimationError::data_msg("invalid observed-mechanism prior scale"));
    }
    let temporal = query
        .temporal
        .as_ref()
        .ok_or_else(|| EstimationError::unsupported("temporal query required"))?;
    if horizon_count != temporal.horizons.len()
        || !matches!(
            status,
            IdentificationStatus::NonparametricallyIdentified
                | IdentificationStatus::IdentifiedUnderParametricRestrictions
        )
    {
        return Err(EstimationError::unsupported(
            "observed temporal posterior requires every horizon identified",
        ));
    }
    Ok(temporal)
}

/// The outcome, treatment and dose grid of a mean curve or intervention-level response.
fn response_target(query: &ResponseQuery) -> Result<ResponseTarget, EstimationError> {
    let (outcome, treatment, doses) = match &query.functional {
        ResponseFunctional::MeanCurve { outcome, treatment } => {
            (*outcome, treatment.variable, Some(treatment.grid.values()?))
        }
        ResponseFunctional::InterventionResponse { outcome, interventions } => {
            (*outcome, interventions[0].target_variables()[0], None)
        }
        _ => {
            return Err(EstimationError::unsupported_coded(
                antecedent_core::reason_code!("route_not_supported"),
                "observed temporal posterior supports mean curves and intervention levels",
            ));
        }
    };
    Ok(ResponseTarget { outcome, treatment, doses })
}

/// The observation model's conditioning set must be fully observed and exclude the latent
/// outcome, and the adjustment variables must contain it.
fn require_observation_containment(
    data: &TimeSeriesData,
    query: &ResponseQuery,
    identifications: Horizons<'_>,
    target: &ResponseTarget,
) -> Result<(), EstimationError> {
    let mut adjustment = Vec::new();
    for &(estimand, indexer) in identifications {
        for id in estimand.adjustment_set.iter() {
            adjustment.push(indexer.key_of(id.raw())?.variable);
        }
    }
    crate::observation::require_temporal_observation_containment(
        query,
        target.treatment,
        &adjustment,
    )?;
    for assumption in query.observation_assumptions.iter() {
        let (antecedent_core::ObservationAssumption::IndependentGiven(conditioning)
        | antecedent_core::ObservationAssumption::OutcomeIndependentGiven(conditioning)) =
            assumption
        else {
            continue;
        };
        for &v in conditioning.iter() {
            if v == target.outcome || read_column(data, v)?.iter().any(|x| !x.is_finite()) {
                return Err(EstimationError::data_msg(
                    "observation conditioning must be fully observed and exclude the latent outcome",
                ));
            }
        }
    }
    Ok(())
}

/// The observation states of the outcome, the observed non-outcome columns and the moments of
/// the exact outcomes.
#[allow(
    clippy::cast_possible_truncation,
    reason = "dense node ids are u32 by construction, so every index below the graph's node count fits"
)]
fn observed_inputs<'a>(
    data: &'a TimeSeriesData,
    graph: &TemporalDag,
    query: &ResponseQuery,
    outcome: VariableId,
) -> Result<ObservedInputs<'a>, EstimationError> {
    let observations = observations(data, query, outcome)?;
    let mut base = BTreeMap::new();
    for node in 0..graph.node_count() {
        let v = graph
            .temporal_key(DenseNodeId::from_raw(node as u32))
            .ok_or_else(|| {
                EstimationError::data_msg("temporal node is missing from the unfolded graph")
            })?
            .variable;
        if v != outcome && !base.contains_key(&v) {
            let values = read_column(data, v)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(EstimationError::data_msg(
                    "non-outcome model variables must be observed",
                ));
            }
            base.insert(v, values);
        }
    }
    let exact: Vec<_> = observations
        .iter()
        .filter_map(|o| if let Observation::Exact(y) = o { Some(*y) } else { None })
        .collect();
    if exact.len() < 3 {
        return Err(EstimationError::data_msg(
            "at least three observed outcomes required for temporal posterior",
        ));
    }
    let center = exact.iter().sum::<f64>() / exact.len() as f64;
    let spread = match crate::util::sample_std(&exact) {
        sd if sd.is_finite() && sd > 0.0 => sd,
        _ => 1.0,
    };
    Ok(ObservedInputs { observations, base, center, spread })
}

/// The compiled evaluation of every dose-by-horizon cell and the response grid it covers.
fn compile_cells(
    graph: &TemporalDag,
    temporal: &TemporalResponseSpec,
    planned: Option<&TemporalInterventionPlan>,
    identifications: Horizons<'_>,
    target: &ResponseTarget,
    budget: &mut antecedent_core::TemporalBudget,
    ctx: &ExecutionContext,
) -> Result<(Vec<Evaluation>, Vec<f64>), EstimationError> {
    let (outcome, treatment, doses) = (target.outcome, target.treatment, &target.doses);
    let mut evaluations = Vec::new();
    let mut grid = Vec::new();
    for dose in doses.as_deref().unwrap_or(&[0.0]).iter().copied() {
        for (&horizon, &(_, indexer)) in temporal.horizons.iter().zip(identifications) {
            use antecedent_core::TemporalMaterializationError as T;
            if ctx.cancellation.is_cancelled() {
                return Err(T::Cancelled.into());
            }
            let count = match planned.map(TemporalInterventionPlan::kind) {
                Some(TemporalInterventionKind::Sequential { overlays }) => overlays.len() as u64,
                Some(TemporalInterventionKind::Mechanisms { overlays }) => overlays.len() as u64,
                _ => temporal.policy.offset_count()?,
            };
            budget.charge_offsets(count)?;
            budget.charge_work(count)?;
            let bytes = count
                .checked_mul(256)
                .and_then(|n| n.checked_add(512))
                .ok_or(T::Limit { dimension: "bytes" })?;
            if bytes > budget.limits().max_bytes {
                return Err(T::Limit { dimension: "bytes" }.into());
            }
            let overlay_lease = ctx
                .acquire_admission(0, bytes)
                .map_err(crate::temporal_response::temporal_admission_error)?;
            let mut overlays = Vec::new();
            overlays
                .try_reserve_exact(usize::try_from(count).map_err(|_| T::Allocation)?)
                .map_err(|_| T::Allocation)?;
            if let Some(iter) = planned.and_then(TemporalInterventionPlan::mechanism_overlays) {
                for overlay in iter {
                    if ctx.cancellation.is_cancelled() {
                        return Err(T::Cancelled.into());
                    }
                    overlays.push(overlay);
                }
            } else {
                let (variable, level, shift) = match planned.map(TemporalInterventionPlan::kind) {
                    Some(TemporalInterventionKind::Single { treatment, level, shift }) => {
                        (*treatment, *level, *shift)
                    }
                    None => (treatment, Some(dose), 0.0),
                    _ => {
                        return Err(EstimationError::unsupported("invalid temporal response plan"));
                    }
                };
                for offset in temporal.policy.offsets()? {
                    if ctx.cancellation.is_cancelled() {
                        return Err(T::Cancelled.into());
                    }
                    overlays.push(SequentialNodeOverlay { variable, offset, level, shift }.into());
                }
            }
            let mut evaluation =
                Evaluation::new(graph, indexer, outcome, horizon, overlays, budget, ctx)?;
            evaluation.overlay_lease = Some(overlay_lease);
            evaluations.push(evaluation);
            if doses.is_some() {
                grid.push(dose);
            }
            grid.push(f64::from(horizon));
        }
    }
    Ok((evaluations, grid))
}

/// Run the Gibbs chains and retain every sweep after warmup.
///
/// The buffer sizes are inspected and admitted before any mechanism design or workspace is
/// allocated. Chains run sequentially, so only one chain's mechanism buffers are live.
#[allow(
    clippy::cast_possible_truncation,
    reason = "chain, warmup and per-chain iteration counts are sampler settings far below u32::MAX"
)]
fn run_chains(
    data: &TimeSeriesData,
    graph: &TemporalDag,
    estimator: &BayesianGComputationAte,
    ctx: &ExecutionContext,
    target: &ResponseTarget,
    inputs: &mut ObservedInputs<'_>,
    evaluations: &[Evaluation],
) -> Result<ChainDraws, EstimationError> {
    let outcome = target.outcome;
    let ObservedInputs { observations: obs, base, center, spread } = inputs;
    let chains = 4;
    let per_chain = estimator.n_draws.div_ceil(chains).max(1024);
    let warmup = 512;
    let count = chains
        .checked_mul(per_chain)
        .ok_or_else(|| EstimationError::data_msg("posterior draw count overflow"))?;
    let cells = evaluations.len();
    let dimensions = mechanism_templates(graph, outcome)?
        .values()
        .map(|parents| {
            let history = parents.iter().map(|(_, lag)| *lag).max().unwrap_or(0);
            (data.row_count().saturating_sub(history), parents.len().saturating_add(1))
        })
        .collect::<Vec<_>>();
    let (n_parameters, bytes) =
        posterior_buffer_budget(&dimensions, data.row_count(), base.len() + 1, count, cells)?;
    if ctx.memory_limit_bytes().is_some_and(|limit| bytes as u128 > u128::from(limit)) {
        return Err(EstimationError::data_msg("observed temporal posterior exceeds memory budget"));
    }
    let admission =
        ctx.acquire_admission(0, u64::try_from(bytes).unwrap_or(u64::MAX)).map_err(|error| {
            EstimationError::data_msg(format!(
                "observed temporal posterior is not admitted: {error}"
            ))
        })?;
    let mut draws = vec![0.0; count * cells];
    let mut parameters = Vec::with_capacity(count * n_parameters);
    let mut means: BTreeMap<_, _> =
        base.iter().map(|(&v, x)| (v, x.iter().sum::<f64>() / x.len() as f64)).collect();
    let initial_variance = estimator.prior_scale.powi(2);
    for chain in 0..chains {
        let chain_seed = estimator.seed.wrapping_add(chain as u64 * 0x10001);
        let mut rng = CausalRng::from_seed(chain_seed);
        // R-hat detects non-mixing only when the chains start apart: every chain draws
        // its latent outcomes from its own over-dispersed start (its own stream, so the
        // sampling stream is unchanged).
        let mut start_rng = CausalRng::from_seed(chain_seed ^ CHAIN_START_STREAM);
        base.insert(
            outcome,
            Cow::Owned(dispersed_latent_start(obs, *center, *spread, &mut start_rng)),
        );
        let mut models = mechanisms(data, graph, outcome, estimator.prior_scale)?;
        let conditional = LatentConditional::new(&models, outcome)?;
        for iteration in 0..warmup + per_chain {
            if ctx.cancellation.is_cancelled() {
                return Err(EstimationError::data_msg("observed temporal posterior cancelled"));
            }
            for model in &mut models {
                model.draw(base, &mut rng)?;
            }
            sweep(base, outcome, obs, &models, &conditional, initial_variance, &mut rng)?;
            if iteration < warmup {
                continue;
            }
            for model in &models {
                parameters.extend_from_slice(&model.beta);
                parameters.push(model.variance);
            }
            let latent = &base[&outcome];
            means.insert(outcome, latent.iter().sum::<f64>() / latent.len() as f64);
            for (cell, evaluation) in evaluations.iter().enumerate() {
                let value = evaluation.value(&models, &means);
                draws[cell * count + chain * per_chain + iteration - warmup] = value;
                parameters.push(value);
            }
        }
    }
    Ok(ChainDraws {
        cells: draws,
        parameters,
        chains,
        per_chain,
        warmup,
        n_parameters,
        count,
        _admission: admission,
    })
}

/// The convergence record of the chains and its publication gate.
#[allow(
    clippy::cast_possible_truncation,
    reason = "chain, warmup and per-chain iteration counts are sampler settings far below u32::MAX"
)]
fn gibbs_diagnostics(
    sweeps: &ChainDraws,
) -> Result<(InferenceDiagnostics, McmcSummary), EstimationError> {
    let ChainDraws { parameters, chains, per_chain, warmup, n_parameters, .. } = sweeps;
    let (chains, per_chain, warmup, n_parameters) = (*chains, *per_chain, *warmup, *n_parameters);
    let summary = mcmc_summary(parameters, chains, per_chain, n_parameters);
    let mut diagnostics = InferenceDiagnostics::analytic("temporal.observed_gaussian.gibbs");
    diagnostics.factorization = HessianFactorization::Mcmc;
    diagnostics.n_chains = Some(chains as u32);
    diagnostics.n_warmup = Some(warmup as u32);
    diagnostics.iterations = per_chain as u32;
    diagnostics.rhat_max = Some(summary.max_rhat);
    diagnostics.ess_bulk_min = Some(summary.min_bulk_ess);
    diagnostics.ess_tail_min = Some(summary.min_tail_ess);
    diagnostics.n_postwarmup_divergences = Some(0);
    diagnostics.n_divergences = Some(0);
    diagnostics.n_warmup_divergences = Some(0);
    diagnostics.mean_accept_prob = Some(1.0);
    diagnostics.max_abs_delta_h = Some(0.0);
    diagnostics.notes.push("Exact Gibbs conditional updates have unit acceptance; no Hamiltonian integration is performed (zero integration-error convention).".into());
    diagnostics.all_chains_moved =
        Some(antecedent_prob::all_chains_moved(parameters, chains, per_chain, n_parameters));
    diagnostics.converged = diagnostics.mcmc_publication_ok();
    if let Some(error) = diagnostics.publication_error(format!(
        "observed temporal Gibbs publication gate: R-hat={}, bulk ESS={}, tail ESS={}",
        summary.max_rhat, summary.min_bulk_ess, summary.min_tail_ess
    )) {
        return Err(error.into());
    }
    Ok((diagnostics, summary))
}

/// The parametric restriction the observed-data Gaussian model carries.
fn observation_assumption(query: &ResponseQuery) -> AssumptionRecord {
    let observation_independence = if matches!(query.observation, ObservationSpec::Selected { .. })
    {
        "selection-indicator trajectory is independent of the full latent outcome trajectory"
    } else {
        "censoring-bound trajectory is independent of the full latent outcome trajectory; \
         the event indicator is determined by the outcome and censoring bound"
    };
    AssumptionRecord {
        assumption: Assumption::ParametricRestriction(ParametricAssumption {
            id: "temporal.observed_gaussian_sem".into(),
            description: format!(
                "time-homogeneous linear Gaussian mechanisms with independent innovations \
                 and mechanism priors (no AR stability prior); {observation_independence}, \
                 conditional on the declared fully observed conditioning trajectory, with \
                 distinct independent nuisance priors; latent initial history has \
                 independent N(0, prior_scale²) priors; root variables and unfolding \
                 boundary copies enter at their observed sample means, so the band is \
                 conditional on the observed covariate distribution (no uncertainty in \
                 the root means is propagated)"
            )
            .into(),
        }),
        source: AssumptionSource::AlgorithmDefault {
            algorithm: "temporal.observed_gaussian.gibbs".into(),
        },
        scope: AssumptionScope::Estimation,
        status: AssumptionStatus::Declared,
    }
}

/// What the response is assembled from, beside the draws and their summaries.
struct ResponseContext<'a> {
    query: &'a ResponseQuery,
    temporal: &'a TemporalResponseSpec,
    identifications: Horizons<'a>,
    status: IdentificationStatus,
    assumptions: &'a AssumptionSet,
    /// The covered `(dose?, horizon)` points, row-major over cells.
    grid: Vec<f64>,
    /// Whether the grid carries a dose axis before the horizon axis.
    dose_axis: bool,
    /// Response cells and retained draws per cell.
    cells: usize,
    count: usize,
}

/// The response surface: pointwise credible band, the simultaneous band of the joint draws,
/// the identification record per horizon and the support report.
#[allow(
    clippy::too_many_lines,
    reason = "the bounded estimation procedure keeps its related calculations together"
)]
fn assemble_response(
    context: ResponseContext<'_>,
    draws: &PosteriorDraws,
    summaries: &PosteriorSummary,
    summary: &McmcSummary,
) -> Result<CausalResponse, EstimationError> {
    let ResponseContext {
        query,
        temporal,
        identifications,
        status,
        assumptions,
        grid,
        dose_axis,
        cells,
        count,
    } = context;
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    let mut columns = Vec::with_capacity(cells);
    for cell in 0..cells {
        let column = draws.column(cell)?;
        columns.push(column);
        let mut x = column.to_vec();
        x.sort_by(f64::total_cmp);
        lower.push(quantile_type7_sorted(&x, 0.025));
        upper.push(quantile_type7_sorted(&x, 0.975));
    }
    // Every Gibbs iteration evaluates the whole grid, so draw r is one joint draw of
    // the surface and the max-deviation band is a genuine joint credible band.
    let simultaneous =
        crate::temporal_response::max_deviation_band_columns(&summaries.mean, &columns, 0.95);
    let horizon_identification = temporal
        .horizons
        .iter()
        .zip(identifications)
        .map(|(&horizon, &(id, indexer))| {
            Ok(HorizonIdentification {
                horizon,
                status,
                method: id.method.clone(),
                adjustment: id
                    .adjustment_set
                    .iter()
                    .map(|v| indexer.key_of(v.raw()))
                    .collect::<Result<Vec<_>, _>>()?
                    .into(),
            })
        })
        .collect::<Result<Vec<_>, EstimationError>>()?;
    let dimension = if dose_axis { 2 } else { 1 };
    let minima = (0..dimension)
        .map(|axis| grid.chunks(dimension).map(|point| point[axis]).fold(f64::INFINITY, f64::min))
        .collect::<Vec<_>>();
    let maxima = (0..dimension)
        .map(|axis| {
            grid.chunks(dimension).map(|point| point[axis]).fold(f64::NEG_INFINITY, f64::max)
        })
        .collect::<Vec<_>>();
    let mut response = CausalResponse {
        estimand: query.functional.clone(),
        identification_status: status,
        estimate: ResponseIdentification::PointIdentified(if !dose_axis && cells == 1 {
            ResponseValue::Scalar(summaries.mean[0])
        } else {
            ResponseValue::Surface {
                grid: grid.into(),
                dimension,
                mean: Arc::clone(&summaries.mean),
            }
        }),
        uncertainty: ResponseUncertainty::PointwiseBand {
            level: 0.95,
            lower: lower.into(),
            upper: upper.into(),
            interpretation: antecedent_core::IntervalInterpretation::Credible,
            draws: None,
        },
        support: SupportReport {
            status: SupportStatus::Extrapolative,
            query_region: SupportRegion { minima: minima.into(), maxima: maxima.into() },
            point_status: Some(vec![SupportStatus::Extrapolative; cells].into()),
            diagnostics: vec![SupportDiagnostic {
                id: "response.observation_posterior".into(),
                values: Arc::from([
                    count as f64,
                    summary.max_rhat,
                    summary.min_bulk_ess,
                    summary.min_tail_ess,
                ]),
                detail: "retained draws, maximum R-hat, minimum bulk ESS and tail ESS \
                         for observed-data Gaussian mechanism posterior"
                    .into(),
                scope: DiagnosticScope::Global,
            }],
            warnings: vec![Diagnostic::new(
                "response.observation_gaussian_model",
                DiagnosticKind::Scientific,
                DiagnosticSeverity::Info,
                "credible bands integrate censored/missing outcomes and mechanism parameters \
                 under a Gaussian temporal model; the selection-indicator or censoring-bound \
                 nuisance likelihood factors out under the declared independence and distinct \
                 priors, while censoring event inequalities remain in the outcome likelihood; \
                 empirical joint longitudinal support is unassessed",
            )],
        },
        assumptions: assumptions.clone(),
        provenance_id: "estimate.temporal_observed_bayes".into(),
        horizon_identification: Some(horizon_identification.into()),
        interaction_structurally_zero: false,
    };
    crate::temporal_response::publish_simultaneous_band(
        &mut response.support,
        simultaneous,
        "simultaneous CREDIBLE band: max studentized deviation of the joint Gibbs draws of \
         the whole grid around the posterior mean, under the Gaussian SEM, independent \
         innovations and the declared trajectory ignorability",
    );
    Ok(response)
}

// Conservative numeric-buffer peak, excluding caller-owned input. The dense
// allowance covers design, response, cached Gram/Hessian/factor matrices,
// conjugate posterior temporaries, and coefficient/prior/sampling scratch.
fn posterior_buffer_budget(
    dimensions: &[(usize, usize)],
    rows: usize,
    variables: usize,
    draws: usize,
    cells: usize,
) -> Result<(usize, usize), EstimationError> {
    let overflow = || EstimationError::data_msg("observed posterior buffer size overflow");
    let mut parameters = cells;
    let mut work = 0_usize;
    for &(n, p) in dimensions {
        parameters =
            parameters.checked_add(p).and_then(|v| v.checked_add(1)).ok_or_else(overflow)?;
        let dense = p.checked_mul(p).and_then(|v| v.checked_mul(8)).ok_or_else(overflow)?;
        let linear = p.checked_mul(16).ok_or_else(overflow)?;
        let design = p.checked_add(4).and_then(|v| v.checked_mul(n)).ok_or_else(overflow)?;
        work = work
            .checked_add(dense)
            .and_then(|v| v.checked_add(linear))
            .and_then(|v| v.checked_add(design))
            .ok_or_else(overflow)?;
    }
    // Base + chain data, observations/initialization, and diagnostic sorting,
    // ranks, split-chain and autocovariance scratch for one parameter at a time.
    work = variables
        .checked_mul(2)
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_mul(rows))
        .and_then(|v| v.checked_add(work))
        .ok_or_else(overflow)?;
    let bytes = parameters
        .checked_add(cells)
        .and_then(|v| v.checked_add(24))
        .and_then(|v| v.checked_mul(draws))
        .and_then(|v| v.checked_add(work))
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .ok_or_else(overflow)?;
    Ok((parameters, bytes))
}

#[cfg(test)]
mod memory_budget_tests {
    use super::*;
    #[test]
    fn preflight_accounts_for_dense_workspace_and_rejects_overflow() {
        let (parameters, bytes) = posterior_buffer_budget(&[(100, 20)], 100, 3, 4096, 2).unwrap();
        assert_eq!(parameters, 23);
        let posterior_only = 4096 * (parameters + 2) * 8;
        assert!(bytes > posterior_only + (100 * 20 + 8 * 20 * 20) * 8);
        assert!(posterior_buffer_budget(&[(100, usize::MAX)], 100, 3, 4096, 2).is_err());
        assert!(posterior_buffer_budget(&[(100, 20)], 100, 3, usize::MAX, 2).is_err());
    }
}

#[cfg(test)]
mod evaluation_boundary_tests {
    use super::*;
    use antecedent_core::Lag;
    use antecedent_graph::ensure_lagged;

    #[test]
    fn incomplete_history_is_empirical_before_forward_propagation() {
        let variable = VariableId::from_raw(0);
        let mut graph = TemporalDag::empty();
        let lagged = ensure_lagged(&mut graph, variable, Lag::from_raw(1)).unwrap();
        let current = ensure_lagged(&mut graph, variable, Lag::CONTEMPORANEOUS).unwrap();
        graph.insert_directed(lagged, current).unwrap();
        // Extra schema variable 1 has no data/model; it is not an ancestor.
        let indexer = TemporalIndexer::new(2, 1, 1).unwrap();
        let data = TimeSeriesData::from_f64_columns([("y", &[3.0; 10][..])], 1).unwrap();
        let mut models = mechanisms(&data, &graph, variable, 1.0).unwrap();
        models[0].beta = vec![2.0, 0.5];
        let means = BTreeMap::from([(variable, 3.0)]);
        let ctx = ExecutionContext::for_tests(1);
        let mut budget =
            antecedent_core::TemporalBudget::new(ctx.temporal_materialization_limits());
        let natural =
            Evaluation::new(&graph, &indexer, variable, 1, Vec::new(), &mut budget, &ctx).unwrap();
        // Boundary y[-1] is empirical 3, not 2 + .5*3; only y[0] is propagated.
        assert!((natural.value(&models, &means) - 3.5).abs() < 1e-12);
        let intervention = Evaluation::new(
            &graph,
            &indexer,
            variable,
            1,
            vec![
                SequentialNodeOverlay { variable, offset: -1, level: Some(10.0), shift: 0.0 }
                    .into(),
            ],
            &mut budget,
            &ctx,
        )
        .unwrap();
        assert!((intervention.value(&models, &means) - 7.0).abs() < 1e-12);
        let hard_outcome = Evaluation::new(
            &graph,
            &indexer,
            variable,
            1,
            vec![
                SequentialNodeOverlay { variable, offset: 0, level: Some(9.0), shift: 0.0 }.into(),
            ],
            &mut budget,
            &ctx,
        )
        .unwrap();
        // A hard level needs neither its own natural mean nor any ancestors.
        assert_eq!(hard_outcome.order.len(), 1);
        assert!((hard_outcome.value(&[], &BTreeMap::new()) - 9.0).abs() < 1e-12);
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::*;
    #[test]
    fn one_sided_normal_draws_match_half_normal_moments_and_retain_tails() {
        let mut rng = CausalRng::from_seed(79);
        let mut sum = 0.0;
        let mut second = 0.0;
        for _ in 0..40_000 {
            let z = lower_normal(0.0, &mut rng).unwrap();
            assert!(z >= 0.0);
            sum += z;
            second += z * z;
        }
        assert!((sum / 40_000.0 - (2.0 / std::f64::consts::PI).sqrt()).abs() < 0.012);
        assert!((second / 40_000.0 - 1.0).abs() < 0.025);
        let mut tail_mean = 0.0;
        for _ in 0..10_000 {
            let z = lower_normal(10.0, &mut rng).unwrap();
            assert!(z >= 10.0);
            tail_mean += z;
        }
        assert!((tail_mean / 10_000.0 - 10.098_093_234).abs() < 0.008);
    }
    #[test]
    fn latent_markov_blanket_includes_observed_future_child() {
        let outcome = VariableId::from_raw(0);
        let model = Mechanism {
            variable: outcome,
            parents: vec![(outcome, 1)],
            history: 1,
            beta: vec![0.0, 0.5],
            variance: 1.0,
            matrix: vec![],
            design_initialized: false,
            design_varies: true,
            y: vec![],
            prior: PriorSet::weakly_informative(2),
            workspace: LaplaceWorkspace::default(),
        };
        let obs = [Observation::Exact(1.0), Observation::Missing, Observation::Exact(3.0)];
        let mut data = BTreeMap::from([(outcome, Cow::Owned(vec![1.0, 0.0, 3.0]))]);
        let mut rng = CausalRng::from_seed(94);
        let mut sum = 0.0;
        let mut second = 0.0;
        let models = std::slice::from_ref(&model);
        let conditional = LatentConditional::new(models, outcome).unwrap();
        for _ in 0..20_000 {
            sweep(&mut data, outcome, &obs, models, &conditional, 100.0, &mut rng).unwrap();
            let value = data[&outcome][1];
            sum += value;
            second += value * value;
        }
        let mean = sum / 20_000.0;
        assert!((mean - 1.6).abs() < 0.02);
        assert!((second / 20_000.0 - mean * mean - 0.8).abs() < 0.025);
    }

    #[test]
    fn chain_starts_are_dispersed_and_respect_the_observation_model() {
        let n = 6000usize;
        let observations: Vec<Observation> = (0..n)
            .map(|i| match i % 4 {
                0 => Observation::Exact(i as f64 * 0.001),
                1 => Observation::Missing,
                2 => Observation::Lower(0.5),
                _ => Observation::Upper(-0.5),
            })
            .collect();
        let (center, spread) = (1.0, 2.0);
        let a = dispersed_latent_start(&observations, center, spread, &mut CausalRng::from_seed(1));
        let b = dispersed_latent_start(&observations, center, spread, &mut CausalRng::from_seed(2));
        let mut missing = Vec::new();
        for (i, o) in observations.iter().enumerate() {
            match *o {
                Observation::Exact(y) => assert_eq!((a[i], b[i]), (y, y)),
                Observation::Missing => missing.push(a[i]),
                Observation::Lower(bound) => assert!(a[i] >= bound && b[i] >= bound),
                Observation::Upper(bound) => assert!(a[i] <= bound && b[i] <= bound),
            }
        }
        // Missing rows are N(center, spread^2): 1500 draws, so the mean is within
        // 5 standard errors and the standard deviation within 10% of the truth.
        let m = missing.len() as f64;
        let mean = missing.iter().sum::<f64>() / m;
        let sd = crate::util::sample_std(&missing);
        assert!((mean - center).abs() < 5.0 * spread / m.sqrt(), "mean {mean}");
        assert!((sd / spread - 1.0).abs() < 0.1, "sd {sd}");
        // Different chains start at different points.
        assert!((1..n).step_by(4).any(|i| (a[i] - b[i]).abs() > 1e-3));
    }
}

#[cfg(test)]
mod design_cache_tests {
    use super::*;
    use antecedent_core::Lag;
    use antecedent_graph::ensure_lagged;

    #[test]
    fn cache_matches_fresh_fit_when_outcome_and_latent_predictors_change() {
        let id = VariableId::from_raw;
        let x = (0..24).map(f64::from).collect::<Vec<_>>();
        let y = x.iter().map(|x| 1.0 + 2.0 * x).collect::<Vec<_>>();
        let z = x.iter().map(|x| 3.0 - x).collect::<Vec<_>>();
        let data = TimeSeriesData::from_f64_columns(
            [("x", x.as_slice()), ("y", y.as_slice()), ("z", z.as_slice())],
            1,
        )
        .unwrap();
        let mut graph = TemporalDag::empty();
        let nodes = (0..3)
            .map(|v| ensure_lagged(&mut graph, id(v), Lag::CONTEMPORANEOUS).unwrap())
            .collect::<Vec<_>>();
        graph.insert_directed(nodes[0], nodes[1]).unwrap();
        graph.insert_directed(nodes[1], nodes[2]).unwrap();
        let mut cached = mechanisms(&data, &graph, id(1), 2.0).unwrap();
        let mut fresh = mechanisms(&data, &graph, id(1), 2.0).unwrap();
        assert!(!cached[0].design_varies);
        assert!(cached[1].design_varies);
        let observed_x = read_column(&data, id(0)).unwrap();
        assert!(matches!(observed_x, Cow::Borrowed(_)));
        assert_eq!(observed_x.as_ptr(), data.float64_slice(id(0)).unwrap().as_ptr());
        let mut values = BTreeMap::from([
            (id(0), observed_x),
            (id(1), Cow::Owned(y)),
            (id(2), read_column(&data, id(2)).unwrap()),
        ]);
        for iteration in 0..3 {
            for value in values.get_mut(&id(1)).unwrap().to_mut() {
                *value += 0.75;
            }
            for (cached, fresh) in cached.iter_mut().zip(&mut fresh) {
                fresh.design_initialized = false;
                cached.draw(&values, &mut CausalRng::from_seed(iteration)).unwrap();
                fresh.draw(&values, &mut CausalRng::from_seed(iteration)).unwrap();
                assert_eq!(cached.beta, fresh.beta);
                assert_eq!(cached.variance.to_bits(), fresh.variance.to_bits());
            }
        }
    }
}

#[cfg(test)]
mod conditional_reference_tests;
