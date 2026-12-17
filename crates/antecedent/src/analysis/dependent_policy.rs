//! Policy value when a unit's response depends on the policy's treatment of others.
//!
//! The caller declares the clusters, the neighbourhood inside them, how a unit's exposure is
//! summarised from its neighbours' treatment (a count or a fraction of treated neighbours) and
//! which response model maps `(own treatment, exposure)` to an outcome. A policy is a per-unit
//! treatment probability. Each unit's exposure under the policy is the exact law of the
//! number of its treated neighbours (a Poisson-binomial count), so the policy value is the
//! exact mean over units of the fitted exposure-response, not a unit-level plug-in.
//!
//! Uncertainty is a cluster bootstrap: whole clusters are resampled, the response is refitted
//! and every policy is re-evaluated on the same resample, so the resulting law is aligned across
//! policies and feeds the ordinary compiled decision owner. The retained receipt binds the
//! exposure mapping, the cluster and neighbourhood declaration and the response model.
//!
//! Refusals: an undeclared cluster or neighbourhood structure, unit-level resampling under
//! clustering, a no-interference response model for responses declared network-dependent,
//! edges that leave their cluster, and a policy that induces an exposure the data do not
//! support for the fitted response (positivity in exposure space).
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::supplied_identity::{Declaration, Wire};
use super::supplied_terminal::enter_family;
use crate::planner::lowered::ProgramCell;
use antecedent_core::{CanonicalWriter, CausalRng, ExecutionContext};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Level of the reported percentile interval.
pub const INTERVAL_LEVEL: f64 = 0.95;
/// Largest share of cluster resamples that may leave a policy unsupported before the
/// evaluation is refused. Dropped resamples are counted, reported and bound into the law's
/// identity; they are never silent. A fixed design choice, set equal to the 5% of probability a
/// 95% percentile interval leaves outside its bounds; no record measures it.
const MAX_DROPPED_SHARE: f64 = 0.05;
/// Fewest cluster resamples for a percentile interval to be defined at the reported level.
const MIN_RESAMPLES: u32 = 20;

/// A typed refusal naming the declaration or evidence that would support the request.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Refusal {
    code: &'static str,
    detail: String,
}

impl Refusal {
    fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self { code, detail: detail.into() }
    }

    /// Stable machine-readable refusal code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        self.code
    }
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.detail)
    }
}

impl std::error::Error for Refusal {}

fn invalid(detail: impl Into<String>) -> Refusal {
    Refusal::new(antecedent_core::reason_details::dependent_policy::INVALID_DECLARATION, detail)
}

/// How a unit's exposure is summarised from its neighbours' treatment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Exposure {
    /// The number of treated neighbours.
    NeighborCount,
    /// The fraction of treated neighbours; a unit with no neighbours has exposure zero.
    NeighborFraction,
}

/// Who can affect whom. Interference never crosses a declared cluster.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Neighborhood {
    /// Every other member of a unit's cluster is its neighbour.
    WithinCluster,
    /// Directed `[source, target]` pairs: the treatment of `source` affects `target`.
    Edges(Vec<[usize; 2]>),
}

/// Whether responses depend on other units' treatment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dependence {
    /// A unit's response depends on the exposure its neighbours' treatment produces.
    NetworkDependent,
    /// A unit's response depends only on its own treatment.
    NoInterference,
}

/// The response model mapping `(own treatment, exposure)` to an expected outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseModel {
    /// Mean outcome by own treatment only.
    NoInterference,
    /// Mean outcome in every observed `(own treatment, exposure level)` cell.
    ExposureCells,
    /// Within each own-treatment arm, a weighted least-squares line in exposure; supported
    /// only inside the range of exposures observed in that arm.
    LinearExposure,
}

/// The unit of resampling used for uncertainty.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resampling {
    /// Whole clusters are resampled.
    Cluster,
    /// Units are resampled independently; refused whenever clusters are declared.
    Unit,
}

/// One policy: the probability with which each unit is treated.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Policy {
    /// Stable policy identity; also the variable identity of its value coordinate.
    pub id: String,
    /// Treatment probability per unit, in unit order; zero and one are deterministic.
    pub treatment_probability: Vec<f64>,
    /// Scientific coordinate of the policy value: an outcome mean in regime `policy`.
    pub quantity: ScientificQuantityWire,
}

/// Complete declaration and data of one dependent-policy evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    /// Population whose units are evaluated.
    pub population: String,
    /// Outcome units, carried to every policy value.
    pub outcome_units: String,
    /// Observed outcome per unit.
    pub outcome: Vec<f64>,
    /// Observed treatment per unit.
    pub treatment: Vec<bool>,
    /// Cluster label per unit; required.
    #[serde(default)]
    pub clusters: Option<Vec<u32>>,
    /// Who can affect whom; required.
    #[serde(default)]
    pub neighborhood: Option<Neighborhood>,
    /// Exposure mapping from neighbours' treatment.
    pub exposure: Exposure,
    /// Declared dependence of responses on others' treatment.
    pub dependence: Dependence,
    /// Response model fitted to the observed rows.
    pub response_model: ResponseModel,
    /// Why the observed exposures are independent of potential outcomes given the cell.
    pub ignorability_assumption: String,
    /// Unit of resampling.
    pub resampling: Resampling,
    /// Smallest weighted number of units a response cell needs to be supported.
    pub min_cell_units: u32,
    /// Number of cluster resamples.
    pub resamples: u32,
    /// Seed of the resampling stream.
    pub seed: u64,
    /// Policies compared, each with one value coordinate.
    pub policies: Vec<Policy>,
}

/// Everything that fixes how interference is represented; part of every retained identity.
#[derive(Serialize)]
struct Structure<'a> {
    exposure: Exposure,
    clusters: &'a [u32],
    neighborhood: &'a Neighborhood,
    dependence: Dependence,
    response_model: ResponseModel,
    ignorability_assumption: &'a str,
    resampling: Resampling,
}

/// Validated, precomputed view of a request.
struct Frame {
    n: usize,
    cluster_of: Vec<usize>,
    cluster_count: usize,
    observed: Vec<f64>,
    probability: Vec<Vec<f64>>,
    /// Per policy and unit, the exact law of the unit's exposure level.
    induced: Vec<Vec<Vec<(f64, f64)>>>,
    quantities: Vec<antecedent_contract::ScientificQuantity>,
    structure_identity: String,
}

fn level(exposure: Exposure, treated: usize, degree: usize) -> f64 {
    match exposure {
        Exposure::NeighborCount => treated as f64,
        Exposure::NeighborFraction => {
            if degree == 0 {
                0.0
            } else {
                treated as f64 / degree as f64
            }
        }
    }
}

/// Exact law of the number of treated neighbours when neighbour `j` is treated independently
/// with probability `probabilities[j]`.
fn treated_count_law(probabilities: impl Iterator<Item = f64>, degree: usize) -> Vec<f64> {
    let mut law = vec![0.0; degree + 1];
    law[0] = 1.0;
    let mut seen = 0_usize;
    for p in probabilities {
        seen += 1;
        for k in (0..=seen.min(degree)).rev() {
            let stay = law[k] * (1.0 - p);
            let up = if k > 0 { law[k - 1] * p } else { 0.0 };
            law[k] = stay + up;
        }
    }
    law
}

#[allow(
    clippy::too_many_lines,
    reason = "One flat sequence of independent request checks, each returning its own refusal."
)]
fn validate(request: &Request, ctx: &ExecutionContext) -> Result<Frame, Refusal> {
    let Some(clusters) = request.clusters.as_ref() else {
        return Err(Refusal::new(
            antecedent_core::reason_details::dependent_policy::UNDECLARED_CLUSTER_STRUCTURE,
            "a dependent policy needs the cluster label of every unit; none was declared",
        ));
    };
    let Some(neighborhood) = request.neighborhood.as_ref() else {
        return Err(Refusal::new(
            antecedent_core::reason_details::dependent_policy::UNDECLARED_NETWORK_STRUCTURE,
            "a dependent policy needs a declared neighbourhood (within_cluster or edges)",
        ));
    };
    if request.resampling == Resampling::Unit {
        return Err(Refusal::new(
            antecedent_core::reason_details::dependent_policy::UNIT_RESAMPLING_UNDER_CLUSTERING,
            "clusters are declared, so uncertainty must resample whole clusters, not units",
        ));
    }
    if request.dependence == Dependence::NetworkDependent
        && request.response_model == ResponseModel::NoInterference
    {
        return Err(Refusal::new(
            antecedent_core::reason_details::dependent_policy::NO_INTERFERENCE_MODEL_FOR_NETWORK_RESPONSE,
            "responses are declared network-dependent, so a no-interference response model \
             would rank policies by their own-treatment effect alone",
        ));
    }
    if request.dependence == Dependence::NoInterference
        && request.response_model != ResponseModel::NoInterference
    {
        return Err(invalid(
            "an exposure-response model contradicts the declaration that responses do not \
             depend on others' treatment",
        ));
    }
    let n = request.outcome.len();
    if n < 2
        || request.treatment.len() != n
        || clusters.len() != n
        || request.outcome.iter().any(|y| !y.is_finite())
    {
        return Err(invalid("outcome, treatment and clusters must be finite, aligned and bounded"));
    }
    if request.population.trim().is_empty()
        || request.outcome_units.trim().is_empty()
        || request.ignorability_assumption.trim().is_empty()
        || request.min_cell_units == 0
        || request.resamples < MIN_RESAMPLES
        || request.policies.is_empty()
    {
        return Err(invalid("population, units, assumption, cell size, resamples or policies"));
    }
    let mut dense = BTreeMap::new();
    for label in clusters {
        let next = dense.len();
        dense.entry(*label).or_insert(next);
    }
    let cluster_count = dense.len();
    if cluster_count < 2 {
        return Err(invalid("cluster resampling needs at least two clusters"));
    }
    let cluster_of: Vec<usize> = clusters.iter().map(|label| dense[label]).collect();
    let mut members = vec![Vec::new(); cluster_count];
    for (unit, cluster) in cluster_of.iter().enumerate() {
        members[*cluster].push(unit);
    }
    let work_limit = ctx.composition_work_limit();
    let policy_count = request.policies.len() as u128;
    // Neighbour entries the declaration implies, charged before any list is built.
    let neighbor_entries: u128 = match neighborhood {
        Neighborhood::WithinCluster => members
            .iter()
            .map(|group| (group.len() as u128) * (group.len() as u128).saturating_sub(1))
            .sum(),
        Neighborhood::Edges(edges) => edges.len() as u128,
    };
    if neighbor_entries > u128::from(work_limit)
        || ctx
            .memory_limit_bytes()
            .is_some_and(|limit| neighbor_entries.saturating_mul(8) > u128::from(limit))
    {
        return Err(invalid("neighbourhood declaration exceeds the execution resource limits"));
    }
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); n];
    match neighborhood {
        Neighborhood::WithinCluster => {
            for group in &members {
                for &unit in group {
                    neighbors[unit] = group.iter().copied().filter(|j| *j != unit).collect();
                }
            }
        }
        Neighborhood::Edges(edges) => {
            let mut seen = BTreeSet::new();
            for &[source, target] in edges {
                if source >= n || target >= n || source == target {
                    return Err(invalid("an edge names a missing unit or is a self-loop"));
                }
                if cluster_of[source] != cluster_of[target] {
                    return Err(Refusal::new(
                        antecedent_core::reason_details::dependent_policy::EDGE_CROSSES_CLUSTERS,
                        format!(
                            "edge {source}->{target} leaves its cluster; resampling clusters \
                             would cut the network"
                        ),
                    ));
                }
                if !seen.insert((source, target)) {
                    return Err(invalid("duplicate edge"));
                }
                neighbors[target].push(source);
            }
            for list in &mut neighbors {
                list.sort_unstable();
            }
        }
    }
    // Exact exposure laws cost (degree + 1)^2 per unit and policy; every resample re-evaluates
    // each level once.
    let exposure_work: u128 = neighbors
        .iter()
        .map(|list| ((list.len() + 1) as u128).saturating_pow(2))
        .fold(0_u128, u128::saturating_add)
        .saturating_mul(policy_count);
    let level_work: u128 = neighbors
        .iter()
        .map(|list| (list.len() + 1) as u128)
        .fold(0_u128, u128::saturating_add)
        .saturating_mul(policy_count);
    let total_work =
        exposure_work.saturating_add(level_work.saturating_mul(u128::from(request.resamples) + 1));
    if total_work > u128::from(work_limit) {
        return Err(invalid("evaluation exceeds the composition work limit"));
    }
    let uses_exposure = request.response_model != ResponseModel::NoInterference;
    let observed: Vec<f64> = (0..n)
        .map(|unit| {
            if uses_exposure {
                let treated = neighbors[unit].iter().filter(|&&j| request.treatment[j]).count();
                level(request.exposure, treated, neighbors[unit].len())
            } else {
                0.0
            }
        })
        .collect();
    let mut ids = BTreeSet::new();
    let mut probability = Vec::with_capacity(request.policies.len());
    let mut induced = Vec::with_capacity(request.policies.len());
    let mut quantities = Vec::with_capacity(request.policies.len());
    for policy in &request.policies {
        if policy.id.trim().is_empty()
            || !ids.insert(policy.id.as_str())
            || policy.treatment_probability.len() != n
            || policy
                .treatment_probability
                .iter()
                .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
        {
            return Err(invalid("policy identity or treatment probabilities are invalid"));
        }
        let quantity: antecedent_contract::ScientificQuantity =
            policy.quantity.clone().try_into().map_err(|error: &str| invalid(error.to_owned()))?;
        if !matches!(quantity.role, antecedent_contract::QuantityRole::Outcome)
            || quantity.variable_id != policy.id
            || quantity.population_id != request.population
            || quantity.regime_id != "policy"
            || quantity.units != request.outcome_units
            || quantity.functional_id != "mean"
            || quantity.horizon != 0
            || !quantity.conditioning.is_empty()
            || quantity.transform_id != "identity"
        {
            return Err(invalid("policy quantity does not bind the policy value coordinate"));
        }
        quantities.push(quantity);
        let per_unit = (0..n)
            .map(|unit| {
                if uses_exposure {
                    let list = &neighbors[unit];
                    let law = treated_count_law(
                        list.iter().map(|&j| policy.treatment_probability[j]),
                        list.len(),
                    );
                    let mut merged = BTreeMap::<u64, f64>::new();
                    for (treated, mass) in law.into_iter().enumerate() {
                        if mass > 0.0 {
                            let key = level(request.exposure, treated, list.len()).to_bits();
                            *merged.entry(key).or_insert(0.0) += mass;
                        }
                    }
                    merged.into_iter().map(|(bits, mass)| (f64::from_bits(bits), mass)).collect()
                } else {
                    vec![(0.0, 1.0)]
                }
            })
            .collect();
        induced.push(per_unit);
        probability.push(policy.treatment_probability.clone());
    }
    let structure_identity = structure_identity(request, clusters, neighborhood)?;
    Ok(Frame {
        n,
        cluster_of,
        cluster_count,
        observed,
        probability,
        induced,
        quantities,
        structure_identity,
    })
}

/// The identity of the declared interference structure: the edges are a set, so the identity
/// must not depend on the order they were declared in.
fn structure_identity(
    request: &Request,
    clusters: &[u32],
    neighborhood: &Neighborhood,
) -> Result<String, Refusal> {
    let canonical_neighborhood = match neighborhood {
        Neighborhood::WithinCluster => Neighborhood::WithinCluster,
        Neighborhood::Edges(edges) => {
            Neighborhood::Edges(antecedent_core::canonical_order::set(edges.clone()))
        }
    };
    let structure = Structure {
        exposure: request.exposure,
        clusters,
        neighborhood: &canonical_neighborhood,
        dependence: request.dependence,
        response_model: request.response_model,
        ignorability_assumption: &request.ignorability_assumption,
        resampling: request.resampling,
    };
    let structure_bytes = antecedent_io::to_cbor(&structure).map_err(|e| invalid(e.to_string()))?;
    Ok(CanonicalWriter::new("antecedent.dependent_policy_structure.v1")
        .bytes(&structure_bytes)
        .finish_hex())
}

struct Line {
    intercept: f64,
    slope: f64,
    low: f64,
    high: f64,
}

/// A response fitted to weighted observed rows.
struct Fit {
    model: ResponseModel,
    min_units: f64,
    own: [(f64, f64); 2],
    cells: BTreeMap<(bool, u64), (f64, f64)>,
    lines: [Option<Line>; 2],
}

impl Fit {
    fn new(request: &Request, frame: &Frame, weights: &[f64]) -> Self {
        let mut own = [(0.0, 0.0); 2];
        let mut cells = BTreeMap::<(bool, u64), (f64, f64)>::new();
        for unit in 0..frame.n {
            let w = weights[unit];
            if w <= 0.0 {
                continue;
            }
            let arm = request.treatment[unit];
            let y = request.outcome[unit];
            own[usize::from(arm)].0 += w;
            own[usize::from(arm)].1 += w * y;
            if request.response_model != ResponseModel::NoInterference {
                let cell = cells.entry((arm, frame.observed[unit].to_bits())).or_insert((0.0, 0.0));
                cell.0 += w;
                cell.1 += w * y;
            }
        }
        let mut lines = [None, None];
        if request.response_model == ResponseModel::LinearExposure {
            for (slot, arm) in [false, true].into_iter().enumerate() {
                let points: Vec<(f64, f64, f64)> = cells
                    .iter()
                    .filter(|((own_arm, _), _)| *own_arm == arm)
                    .map(|((_, bits), (sw, swy))| (f64::from_bits(*bits), *sw, *swy))
                    .collect();
                let total: f64 = points.iter().map(|p| p.1).sum();
                if points.len() < 2 || total <= 0.0 || total < f64::from(request.min_cell_units) {
                    continue;
                }
                let mean_e = points.iter().map(|p| p.0 * p.1).sum::<f64>() / total;
                let mean_y = points.iter().map(|p| p.2).sum::<f64>() / total;
                let sxx: f64 = points.iter().map(|p| p.1 * (p.0 - mean_e).powi(2)).sum();
                if sxx <= 1e-12 {
                    continue;
                }
                let sxy: f64 = points.iter().map(|p| (p.0 - mean_e) * (p.2 - p.1 * mean_y)).sum();
                let slope = sxy / sxx;
                lines[slot] = Some(Line {
                    intercept: mean_y - slope * mean_e,
                    slope,
                    low: points.iter().map(|p| p.0).fold(f64::INFINITY, f64::min),
                    high: points.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max),
                });
            }
        }
        Self {
            model: request.response_model,
            min_units: f64::from(request.min_cell_units),
            own,
            cells,
            lines,
        }
    }

    /// Expected outcome at `(own, level)`, or `None` when the data do not support it.
    fn predict(&self, own: bool, level: f64) -> Option<f64> {
        match self.model {
            ResponseModel::NoInterference => {
                let (weight, sum) = self.own[usize::from(own)];
                (weight >= self.min_units).then(|| sum / weight)
            }
            ResponseModel::ExposureCells => {
                let (weight, sum) = *self.cells.get(&(own, level.to_bits()))?;
                (weight >= self.min_units).then(|| sum / weight)
            }
            ResponseModel::LinearExposure => {
                let line = self.lines[usize::from(own)].as_ref()?;
                (level >= line.low - 1e-9 && level <= line.high + 1e-9)
                    .then_some(line.intercept + line.slope * level)
            }
        }
    }

    /// Mean over weighted units of the expected outcome under `policy`; the unit, own
    /// treatment and exposure of the first unsupported term otherwise.
    fn value(
        &self,
        frame: &Frame,
        policy: usize,
        weights: &[f64],
    ) -> Result<f64, (usize, bool, f64)> {
        let mut total = 0.0;
        let mut weight = 0.0;
        for unit in 0..frame.n {
            let w = weights[unit];
            if w <= 0.0 {
                continue;
            }
            let p = frame.probability[policy][unit];
            let mut expected = 0.0;
            for (own, mass) in [(true, p), (false, 1.0 - p)] {
                if mass <= 0.0 {
                    continue;
                }
                for &(exposure, share) in &frame.induced[policy][unit] {
                    let mean = self.predict(own, exposure).ok_or((unit, own, exposure))?;
                    expected += mass * share * mean;
                }
            }
            total += w * expected;
            weight += w;
        }
        Ok(total / weight)
    }
}

/// Linear-interpolated percentile of ascending `sorted` values at probability `q`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "The position lies in [0, len - 1] for q in [0, 1], so floor and ceil are valid non-negative indices."
)]
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = position.ceil() as usize;
    sorted[below] + (sorted[above] - sorted[below]) * (position - below as f64)
}

/// Policy values with cluster-bootstrap uncertainty and their aligned law.
pub struct Evaluation {
    /// Policy identities in request order.
    pub policy_ids: Vec<String>,
    /// Policy value fitted to the observed rows.
    pub point: Vec<f64>,
    /// Cluster-bootstrap standard deviation of each value.
    pub standard_error: Vec<f64>,
    /// Resamples whose fitted response supported every policy.
    pub kept_resamples: usize,
    /// Resamples dropped because a policy induced an unsupported exposure.
    pub dropped_resamples: usize,
    /// Percentile cluster-bootstrap interval of each value at `INTERVAL_LEVEL`. It is a
    /// resampling summary with no measured coverage claim of its own.
    pub interval: Vec<(f64, f64)>,
    /// Aligned bootstrap law of the policy values, one coordinate per policy.
    pub law: DistributionArtifact,
    /// Identity of the complete original request.
    pub source_identity: String,
    /// Identity of the exposure mapping, cluster and neighbourhood declaration and response model.
    pub structure_identity: String,
}

/// The question of one evaluation: the whole declared request, by its wire encoding.
fn evaluate_question(request: &Request) -> [u8; 32] {
    let mut declaration = Declaration::new("antecedent.dependent_policy.evaluate.v2");
    declaration.field("request", &Wire(request));
    declaration.finish()
}

/// Evaluate every policy under the declared exposure-response and cluster resampling.
///
/// # Errors
/// A refusal naming the missing declaration, the unsupported exposure, or the bound exceeded.
pub fn evaluate(request: &Request, ctx: &ExecutionContext) -> Result<Evaluation, Refusal> {
    let (ctx, publication) = enter_family(
        ctx,
        ProgramCell::DependentPolicyEvaluation,
        "antecedent.analysis.dependent_policy.evaluate",
        evaluate_question(request),
    )
    .map_err(|refusal| Refusal::new(refusal.code(), refusal.to_string()))?;
    publication.finish(evaluate_rows(request, &ctx))
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential evaluation pass over the frame and its bootstrap replicates that shares its locals."
)]
fn evaluate_rows(request: &Request, ctx: &ExecutionContext) -> Result<Evaluation, Refusal> {
    let frame = validate(request, ctx)?;
    let quote = (frame.n as u64)
        .saturating_mul(64)
        .saturating_mul(request.policies.len() as u64 + 2)
        .saturating_add(u64::from(request.resamples) * request.policies.len() as u64 * 8)
        .saturating_add(64 * 1024);
    if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
        return Err(invalid("dependent policy evaluation exceeds memory limit"));
    }
    let _admission = ctx
        .acquire_admission(0, quote)
        .map_err(|error| invalid(format!("dependent policy admission: {error}")))?;
    let ones = vec![1.0; frame.n];
    let fitted = Fit::new(request, &frame, &ones);
    let mut point = Vec::with_capacity(request.policies.len());
    for (index, policy) in request.policies.iter().enumerate() {
        match fitted.value(&frame, index, &ones) {
            Ok(value) => point.push(value),
            Err((unit, own, exposure)) => {
                return Err(Refusal::new(
                    antecedent_core::reason_details::dependent_policy::EXPOSURE_OUTSIDE_SUPPORT,
                    format!(
                        "policy {} induces own treatment {} at exposure {exposure} for unit \
                         {unit}, which the observed rows do not support for the fitted response",
                        policy.id,
                        u8::from(own)
                    ),
                ));
            }
        }
    }
    let width = request.policies.len();
    let mut rng = CausalRng::from_seed(request.seed);
    let mut draws = Vec::<f64>::new();
    let mut kept = 0_usize;
    let mut dropped = 0_usize;
    for _ in 0..request.resamples {
        if ctx.cancellation.is_cancelled() {
            return Err(invalid("dependent policy evaluation cancelled"));
        }
        let mut multiplicity = vec![0.0_f64; frame.cluster_count];
        for _ in 0..frame.cluster_count {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "A uniform draw in [0, 1) scaled by the cluster count is a non-negative index, clamped below."
            )]
            let pick = (rng.next_f64() * frame.cluster_count as f64) as usize;
            multiplicity[pick.min(frame.cluster_count - 1)] += 1.0;
        }
        let weights: Vec<f64> = frame.cluster_of.iter().map(|c| multiplicity[*c]).collect();
        let refit = Fit::new(request, &frame, &weights);
        let mut row = Vec::with_capacity(width);
        for index in 0..width {
            match refit.value(&frame, index, &weights) {
                Ok(value) => row.push(value),
                Err(_) => break,
            }
        }
        if row.len() == width {
            draws.extend(row);
            kept += 1;
        } else {
            dropped += 1;
        }
    }
    if kept < 2 || dropped as f64 > MAX_DROPPED_SHARE * f64::from(request.resamples) {
        return Err(Refusal::new(
            antecedent_core::reason_details::dependent_policy::EXPOSURE_OUTSIDE_SUPPORT,
            format!(
                "{dropped} of {} cluster resamples left a policy's induced exposure unsupported \
                 (more than {:.0}% would condition the bootstrap); the observed clusters do not \
                 cover the exposures the policies induce",
                request.resamples,
                MAX_DROPPED_SHARE * 100.0
            ),
        ));
    }
    let interval = (0..width)
        .map(|column| {
            let mut column_draws: Vec<f64> =
                (0..kept).map(|row| draws[row * width + column]).collect();
            column_draws.sort_by(f64::total_cmp);
            let tail = (1.0 - INTERVAL_LEVEL) / 2.0;
            (percentile(&column_draws, tail), percentile(&column_draws, 1.0 - tail))
        })
        .collect();
    let standard_error = (0..width)
        .map(|column| {
            let mean = (0..kept).map(|row| draws[row * width + column]).sum::<f64>() / kept as f64;
            let ss: f64 = (0..kept).map(|row| (draws[row * width + column] - mean).powi(2)).sum();
            (ss / (kept - 1) as f64).sqrt()
        })
        .collect();
    let source_bytes = antecedent_io::to_cbor(request).map_err(|e| invalid(e.to_string()))?;
    let source_identity = CanonicalWriter::new("antecedent.dependent_policy_evaluation.v1")
        .bytes(&source_bytes)
        .text(&frame.structure_identity)
        .finish_hex();
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::Bootstrap,
        &frame.quantities,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: source_identity.clone(),
            provider_id: "antecedent.dependent_policy".into(),
            rng_id: format!("cluster_bootstrap:kept={kept}:dropped={dropped}"),
            snapshot_id: source_identity.clone(),
            causal_contract_id: frame.structure_identity.clone(),
        },
    )
    .map_err(|e| invalid(e.to_string()))?;
    let law = DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [kept, width],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::NotMeasured,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .map_err(|e| invalid(e.to_string()))?
    // The bootstrap refits the observed units, carried here as anonymous vectors.
    // The evaluation digest names the whole request, not those units, so it is not
    // their ledger identities. Overlap with a training ledger is undecidable.
    .with_evidence(LawEvidence::undeclared());
    Ok(Evaluation {
        policy_ids: request.policies.iter().map(|p| p.id.clone()).collect(),
        point,
        standard_error,
        interval,
        kept_resamples: kept,
        dropped_resamples: dropped,
        law,
        source_identity,
        structure_identity: frame.structure_identity,
    })
}

/// Portable receipt binding the exposure mapping, the cluster and neighbourhood declaration,
/// the response model, the observed rows, every policy and the original decision.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DecisionReceipt {
    version: u8,
    request: Request,
    contract: Vec<u8>,
    contract_identity: String,
    structure_identity: String,
    source_identity: String,
    program_identity: String,
    result_identity: String,
    digest: String,
}

impl DecisionReceipt {
    /// Original declaration, rows and policies.
    #[must_use]
    pub const fn request(&self) -> &Request {
        &self.request
    }

    /// Identity of the exposure mapping, cluster and neighbourhood declaration and response model.
    #[must_use]
    pub fn structure_identity(&self) -> &str {
        &self.structure_identity
    }

    /// Original decision contract re-read from its bound artifact.
    /// # Errors
    /// The stored decision cannot be decoded or its identity changed.
    pub fn contract(
        &self,
    ) -> Result<antecedent_design::decision_contract::DecisionContract, Refusal> {
        Ok(antecedent_design::decision_artifact::DecisionContractArtifact::from_bytes(
            &self.contract,
            &self.contract_identity,
        )
        .map_err(|error| invalid(error.to_string()))?
        .contract()
        .clone())
    }

    fn identity(&self) -> Result<String, Refusal> {
        let mut copy = self.clone();
        copy.digest.clear();
        let bytes = antecedent_io::to_cbor(&copy).map_err(|e| invalid(e.to_string()))?;
        Ok(CanonicalWriter::new("antecedent.dependent_policy_receipt.v1")
            .bytes(&bytes)
            .finish_hex())
    }

    /// Evaluate the policies and run the ordinary compiled decision owner on their law.
    ///
    /// # Errors
    /// A declaration, support, resource, compilation or execution refusal.
    pub fn produce(
        request: Request,
        contract: antecedent_design::decision_contract::DecisionContract,
        ctx: &ExecutionContext,
    ) -> Result<(Self, antecedent_design::decision_eval::DecisionResult, Evaluation), Refusal> {
        use super::claim_decision_programs::{ContractSource, compile_contract_decision};
        use super::program_handle::CompiledProgramHandle;
        use antecedent_design::decision_artifact::{
            DecisionContractArtifact, decision_result_fingerprint, source_digest,
        };
        if contract.target_population != request.population {
            return Err(invalid(
                "decision target population differs from the evaluated population",
            ));
        }
        let artifact = DecisionContractArtifact::new(contract.clone())
            .map_err(|error| invalid(error.to_string()))?;
        let contract_identity = artifact.identity().to_owned();
        let contract_bytes = artifact
            .to_bytes("dependent-policy-original-decision")
            .map_err(|error| invalid(error.to_string()))?;
        let evaluation = evaluate(&request, ctx)?;
        let program =
            compile_contract_decision(contract, ContractSource::Law(evaluation.law.clone()), ctx)
                .map_err(|error| invalid(error.to_string()))?;
        let program_identity = program.program().identity().to_hex();
        let result = program.execute(ctx).map_err(|error| invalid(error.to_string()))?;
        let result_identity = decision_result_fingerprint(&result, &source_digest(&evaluation.law))
            .map_err(|error| invalid(error.to_string()))?;
        let mut receipt = Self {
            version: 1,
            request,
            contract: contract_bytes,
            contract_identity,
            structure_identity: evaluation.structure_identity.clone(),
            source_identity: evaluation.source_identity.clone(),
            program_identity,
            result_identity,
            digest: String::new(),
        };
        receipt.digest = receipt.identity()?;
        Ok((receipt, result, evaluation))
    }

    /// Encode a bounded receipt; retain the identity of its bytes independently.
    /// # Errors
    /// Encoding or size refusal.
    pub fn to_bytes(&self) -> Result<Vec<u8>, Refusal> {
        antecedent_io::to_cbor(self).map_err(|e| invalid(e.to_string()))
    }

    /// Bind independently retained receipt bytes, optionally the structure identity the
    /// caller retained, and replay every fit, exposure law, resample and decision.
    /// # Errors
    /// Identity, decoding, structure, support or replay mismatch.
    pub fn consume_expecting(
        bytes: &[u8],
        retained: &antecedent_io::RetainedArtifactIdentity,
        expected_structure: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<(Self, antecedent_design::decision_eval::DecisionResult, Evaluation), Refusal> {
        use antecedent_design::decision_artifact::DecisionContractArtifact;
        antecedent_io::bind_retained_artifact(bytes, retained)
            .map_err(|error| invalid(error.to_string()))?;
        let quote = (bytes.len() as u64).saturating_mul(4).saturating_add(64 * 1024);
        if ctx.memory_limit_bytes().is_some_and(|limit| quote > limit) {
            return Err(invalid("dependent policy receipt exceeds memory limit"));
        }
        let _decode_admission = ctx
            .acquire_admission(0, quote)
            .map_err(|error| invalid(format!("dependent policy receipt admission: {error}")))?;
        let receipt: Self =
            antecedent_io::from_cbor(bytes).map_err(|error| invalid(error.to_string()))?;
        if receipt.version != 1 || receipt.digest != receipt.identity()? {
            return Err(invalid("dependent policy receipt identity differs"));
        }
        if expected_structure.is_some_and(|expected| expected != receipt.structure_identity) {
            return Err(invalid(
                "exposure, cluster, neighbourhood or response declaration changed",
            ));
        }
        let contract =
            DecisionContractArtifact::from_bytes(&receipt.contract, &receipt.contract_identity)
                .map_err(|error| invalid(error.to_string()))?
                .contract()
                .clone();
        let (again, result, evaluation) = Self::produce(receipt.request.clone(), contract, ctx)?;
        if again.digest != receipt.digest
            || again.structure_identity != receipt.structure_identity
            || again.source_identity != receipt.source_identity
            || again.program_identity != receipt.program_identity
            || again.result_identity != receipt.result_identity
        {
            return Err(invalid("dependent policy decision replay differs"));
        }
        Ok((receipt, result, evaluation))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_contract::{QuantityRole, ScientificQuantity};

    const A: f64 = 1.0;
    const S: f64 = -2.0;
    const BASE: f64 = 3.0;

    fn quantity(id: &str) -> ScientificQuantityWire {
        ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "points".into(),
            population_id: "wards".into(),
            regime_id: "policy".into(),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    }

    /// Clusters of four; cluster `c` treats its first `c % 5` members; the response is exactly
    /// linear in own treatment and the fraction of treated cluster mates.
    fn request(model: ResponseModel, dependence: Dependence) -> Request {
        let clusters_count = 30_usize;
        let mut clusters = Vec::new();
        let mut treatment = Vec::new();
        for c in 0..clusters_count {
            for member in 0..4 {
                clusters.push(u32::try_from(c).unwrap());
                treatment.push(member < c % 5);
            }
        }
        let n = clusters.len();
        let outcome: Vec<f64> = (0..n)
            .map(|i| {
                let c = i / 4;
                let treated_others =
                    (0..4).filter(|m| (c * 4 + m) != i && treatment[c * 4 + m]).count();
                BASE + A * f64::from(treatment[i]) + S * treated_others as f64 / 3.0
            })
            .collect();
        let policy = |id: &str, p: f64| Policy {
            id: id.into(),
            treatment_probability: vec![p; n],
            quantity: quantity(id),
        };
        Request {
            population: "wards".into(),
            outcome_units: "points".into(),
            outcome,
            treatment,
            clusters: Some(clusters),
            neighborhood: Some(Neighborhood::WithinCluster),
            exposure: Exposure::NeighborFraction,
            dependence,
            response_model: model,
            ignorability_assumption: "saturation was assigned independently of outcomes".into(),
            resampling: Resampling::Cluster,
            min_cell_units: 1,
            resamples: 200,
            seed: 7,
            policies: vec![policy("none", 0.0), policy("half", 0.5), policy("all", 1.0)],
        }
    }

    #[test]
    fn exposure_response_recovers_known_policy_values_and_no_interference_misranks() {
        let ctx = ExecutionContext::for_tests(0);
        let aware =
            evaluate(&request(ResponseModel::ExposureCells, Dependence::NetworkDependent), &ctx)
                .unwrap();
        // Exact truth for the linear response: value(p) = BASE + A p + S p.
        for (value, p) in aware.point.iter().zip([0.0, 0.5, 1.0]) {
            assert!((value - (BASE + (A + S) * p)).abs() < 1e-9, "{value} at {p}");
        }
        assert!(aware.point[0] > aware.point[1] && aware.point[1] > aware.point[2]);
        assert!(aware.standard_error.iter().all(|se| se.is_finite() && *se >= 0.0));
        let linear =
            evaluate(&request(ResponseModel::LinearExposure, Dependence::NetworkDependent), &ctx)
                .unwrap();
        for (a, b) in linear.point.iter().zip(&aware.point) {
            assert!((a - b).abs() < 1e-9);
        }
        // The same rows scored as if there were no interference reverse the ranking.
        let blind =
            evaluate(&request(ResponseModel::NoInterference, Dependence::NoInterference), &ctx)
                .unwrap();
        assert!(blind.point[0] < blind.point[1] && blind.point[1] < blind.point[2]);
    }

    #[test]
    fn dependent_policy_refusals() {
        let ctx = ExecutionContext::for_tests(0);
        let code = |request: &Request| evaluate(request, &ctx).err().map(|r| r.code());
        let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        r.clusters = None;
        assert_eq!(
            code(&r),
            Some(antecedent_core::reason_details::dependent_policy::UNDECLARED_CLUSTER_STRUCTURE)
        );
        let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        r.neighborhood = None;
        assert_eq!(
            code(&r),
            Some(antecedent_core::reason_details::dependent_policy::UNDECLARED_NETWORK_STRUCTURE)
        );
        let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        r.resampling = Resampling::Unit;
        assert_eq!(
            code(&r),
            Some(
                antecedent_core::reason_details::dependent_policy::UNIT_RESAMPLING_UNDER_CLUSTERING
            )
        );
        let r = request(ResponseModel::NoInterference, Dependence::NetworkDependent);
        assert_eq!(code(&r), Some(antecedent_core::reason_details::dependent_policy::NO_INTERFERENCE_MODEL_FOR_NETWORK_RESPONSE));
        let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        r.neighborhood = Some(Neighborhood::Edges(vec![[0, 4]]));
        assert_eq!(
            code(&r),
            Some(antecedent_core::reason_details::dependent_policy::EDGE_CROSSES_CLUSTERS)
        );
        // With nobody treated in the rows, any policy that treats someone induces an own
        // treatment and exposure no row supports.
        let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        for row in &mut r.treatment {
            *row = false;
        }
        for y in &mut r.outcome {
            *y = 0.0;
        }
        assert_eq!(
            code(&r),
            Some(antecedent_core::reason_details::dependent_policy::EXPOSURE_OUTSIDE_SUPPORT)
        );
        // A work ceiling below what the declaration implies refuses before any evaluation.
        let r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        let limited = ctx.with_composition_work_limit(1);
        assert_eq!(
            evaluate(&r, &limited).err().map(|e| e.code()),
            Some(antecedent_core::reason_details::dependent_policy::INVALID_DECLARATION)
        );
    }

    #[test]
    fn receipt_replays_and_binds_structure() {
        use antecedent_design::decision_contract::{
            ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
            UtilityExpr,
        };
        let ctx = ExecutionContext::for_tests(0);
        let request = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
        let actions = request
            .policies
            .iter()
            .map(|p| DecisionAction {
                id: p.id.clone(),
                kind: ActionKind::External,
                inputs: vec![ScientificQuantity::try_from(p.quantity.clone()).expect("coordinate")],
                utility: UtilityExpr::Input(0),
            })
            .collect();
        let contract = DecisionContract {
            actions,
            utility_units: "points".into(),
            criterion: DecisionCriterion::PosteriorExpectedUtility,
            constraints: vec![],
            target_population: "wards".into(),
            horizon: 0,
            structural_policy: StructuralPolicy::Maximin,
        };
        let (receipt, result, _) =
            DecisionReceipt::produce(request, contract, &ctx).expect("decision");
        assert_eq!(
            result.verdict,
            antecedent_design::decision_eval::Verdict::UniquelyOptimal("none".into())
        );
        let bytes = receipt.to_bytes().unwrap();
        let retained = antecedent_io::RetainedArtifactIdentity::of_bytes(&bytes);
        let structure = receipt.structure_identity().to_owned();
        DecisionReceipt::consume_expecting(&bytes, &retained, Some(&structure), &ctx).unwrap();
        assert!(
            DecisionReceipt::consume_expecting(&bytes, &retained, Some("other"), &ctx).is_err()
        );
        let mut changed = bytes.clone();
        changed.push(0);
        assert!(DecisionReceipt::consume_expecting(&changed, &retained, None, &ctx).is_err());
    }

    #[test]
    fn site_structure_identity_edges_are_a_set() {
        let identity = |edges: &[[usize; 2]]| {
            let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
            r.neighborhood = Some(Neighborhood::Edges(edges.to_vec()));
            validate(&r, &ExecutionContext::for_tests(0)).ok().map(|frame| frame.structure_identity)
        };
        // Edges are a set of directed pairs: order is irrelevant, a repeat is refused, a
        // reversed pair is another edge.
        crate::identity_laws::set_laws(&[[0, 1], [1, 2], [4, 5]], identity);
        let forward = identity(&[[0, 1], [1, 2], [4, 5]]).expect("valid edges");
        assert_ne!(Some(forward), identity(&[[0, 1], [1, 2], [5, 4]]));
        // Cluster labels stay in unit order: the i-th label is the i-th unit's cluster.
        crate::identity_laws::ordered_laws(&[40_u32, 41, 42, 43], |prefix| {
            let mut r = request(ResponseModel::ExposureCells, Dependence::NetworkDependent);
            let clusters = r.clusters.as_mut().expect("clusters");
            if prefix.len() > clusters.len() {
                return None;
            }
            clusters[..prefix.len()].copy_from_slice(prefix);
            validate(&r, &ExecutionContext::for_tests(0)).ok().map(|frame| frame.structure_identity)
        });
    }

    #[test]
    fn the_evaluation_question_binds_the_declared_request() {
        let base = request(ResponseModel::LinearExposure, Dependence::NetworkDependent);
        assert_eq!(evaluate_question(&base), evaluate_question(&base.clone()));
        let mut changed = base.clone();
        changed.outcome[0] += 1.0;
        assert_ne!(evaluate_question(&base), evaluate_question(&changed));
        let mut seeded = base.clone();
        seeded.seed += 1;
        assert_ne!(evaluate_question(&base), evaluate_question(&seeded));
    }
}
