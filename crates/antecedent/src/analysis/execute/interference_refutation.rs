// SPDX-License-Identifier: MIT OR Apache-2.0
//! Refuter state of a design-based exposure contrast.
//!
//! The ATE-shaped refuters do not apply to an exposure contrast: its identification is the
//! known assignment mechanism and the exposure mapping on a fixed network, so its `cheap` and
//! `full` suites check that mechanism against the realized assignment and the estimator
//! against the mechanism:
//!
//! * `interference.assignment_calibration` (cheap, full): the realized assignment against the
//!   declared design. Independent Bernoulli: the treated count against the sum of the supplied
//!   probabilities (a Poisson-binomial z test). Complete randomization: the treated count is
//!   the declared one. Cluster randomization: every cluster is wholly treated or wholly
//!   control and the treated-cluster count is the declared one. Designs with realized
//!   saturations or supplied exposure probabilities have no such check and report none.
//! * `interference.exposure_overlap` (cheap, full): the smallest probability of either
//!   requested exposure level; the Horvitz-Thompson weights are its reciprocals, so a
//!   probability under one in a hundred is flagged (descriptive, not a calibrated test).
//! * `interference.randomization_unbiasedness` (full; Bernoulli, complete and cluster
//!   randomization): with the outcomes held fixed, the sharp null of no exposure effect makes
//!   the contrast the route publishes unbiased for zero over re-randomizations of the declared
//!   design, whatever the outcomes are. The published estimator weights each unit realizing a
//!   level by the reciprocal of a probability: the unit-level Horvitz-Thompson contrast by the
//!   exposure probabilities the estimator itself used, the cluster-total Neyman contrast by
//!   its arm fractions. Its re-randomization mean is
//!   `(1/n) sum_i y_i (pi_i(to) / w_i(to) - pi_i(from) / w_i(from))`, with `pi` the exact
//!   exposure probabilities of the design and `w` the estimator's; the check computes it
//!   exactly and passes when it is zero to rounding. A mean away from zero means the
//!   probabilities the estimator uses are not the ones the design implies. Where the design's
//!   exposure law is not exact (a real-weighted neighbourhood beyond the exact law's reach),
//!   the assignment is re-drawn from the design, the published contrast recomputed with the
//!   estimator's probabilities, and the mean of the re-randomized contrasts tested against
//!   zero; the count is the study's `rerandomization_replicates`.
//! * Two-stage saturation: the realized assignment is tested against the realized saturations
//!   (`interference.assignment_calibration`, a Poisson-binomial z test of the treated count),
//!   and `interference.saturation_allocation` checks that the saturations are the declared low
//!   and high values, constant within every cluster, with the declared number of high clusters.
//! * Supplied exposure probabilities (observed exposure): the realized exposure of every unit
//!   is computed from the assignment and the network, and the number of units at the baseline
//!   and at the active level is tested against the sum of the supplied probabilities
//!   (`interference.exposure_calibration_baseline` and `_active`), with the variance taken over
//!   clusters because exposures within a cluster are dependent; the smallest supplied
//!   probability is flagged as `interference.exposure_overlap`.
//!
//! The state executes under both inference modes and is unsupported: its verdicts are checks,
//! not a calibration claim, and no coverage record names it.

use antecedent_core::{
    AssignmentDesign, ExecutionContext, ExposureLevel, InterferenceFunctional, InterferenceQuery,
    StreamDomain,
};
use antecedent_data::{NetworkData, TableView};
use antecedent_estimate::{
    InterferenceEstimate, InterferenceExposureProbabilities, estimate_cluster_interference_total,
    estimate_interference_with_probabilities, interference_exposure_probabilities,
};
use antecedent_kernels::erfc;
use antecedent_validate::RefutationReport;

use super::{CausalError, RefuteSuite};

/// Two-sided level of the tests.
const SIGNIFICANCE: f64 = 0.05;
/// Smallest exposure probability that is not flagged.
const MIN_EXPOSURE_PROBABILITY: f64 = 0.01;
/// Relative size of the exact re-randomization mean, against the sum of the magnitudes of
/// its terms, that is rounding rather than a probability mismatch.
const EXACT_MEAN_TOLERANCE: f64 = 1e-9;
/// Re-randomizations of the check where the design's exposure law is not exact, unless the
/// study sets its own count.
pub(crate) const DEFAULT_RERANDOMIZATIONS: u32 = 199;

/// Admit one complete study operation: the initial probability pair (when
/// used) plus every pair in its Full-suite re-randomization, each priced as the
/// computation that runs on this network: the exact neighbourhood law where the
/// design has one, the Monte Carlo draws only where it falls back. Independent API
/// calls receive independent ceilings even when they reuse the same context.
#[allow(
    clippy::too_many_arguments,
    reason = "the operation keeps its checked inputs and execution context together"
)]
pub(super) fn admit_interference_procedure(
    query: &InterferenceQuery,
    network: &NetworkData,
    initial_pair: bool,
    has_estimate: bool,
    suite: RefuteSuite,
    replicates: u32,
    ctx: &ExecutionContext,
) -> Result<(), CausalError> {
    if ctx.cancellation.is_cancelled() {
        return Err(CausalError::Cancelled { stage: crate::analysis::stage::STAGE_VALIDATE });
    }
    let supported = matches!(
        query.assignment,
        AssignmentDesign::Bernoulli { .. }
            | AssignmentDesign::CompleteRandomization { .. }
            | AssignmentDesign::ClusterRandomization { .. }
    );
    if !supported {
        return Ok(());
    }
    let refutes = has_estimate && suite == RefuteSuite::Full;
    // The refutation computes the design's exposure probabilities once (one pair).
    let pairs = u64::from(initial_pair) + u64::from(refutes);
    if pairs == 0 {
        return Ok(());
    }
    let units = network.units().row_count();
    let bytes = u64::try_from(units).ok().and_then(|n| n.checked_mul(4)).ok_or_else(|| {
        CausalError::Resource { message: "interference work quote size overflow".into() }
    })?;
    let _quote = ctx.acquire_admission(0, bytes).map_err(|error| match error {
        antecedent_core::execution::AdmissionError::Cancelled => {
            CausalError::Cancelled { stage: crate::analysis::stage::STAGE_VALIDATE }
        }
        other => CausalError::Resource { message: format!("interference work quote: {other}") },
    })?;
    let incoming = incoming_sources(network, units)
        .map_err(super::checked_interference::interference_estimation_error)?;
    let (level_work, exact) = antecedent_stats::interference::exposure_probability_level_work(
        &query.assignment,
        &incoming,
        &query.exposure,
        query.probability_draws,
    );
    // Where the law is not exact the check re-draws `replicates` assignments, each recomputing
    // the realized exposures and the published contrast.
    let redraw_work = if refutes && !exact {
        let n = u64::try_from(units).unwrap_or(u64::MAX);
        let log_n = u64::from(64 - n.max(1).leading_zeros());
        let edges: u64 = incoming
            .iter()
            .map(|row| u64::try_from(row.len()).unwrap_or(u64::MAX))
            .fold(0, u64::saturating_add);
        n.saturating_mul(log_n + 4)
            .saturating_add(edges.saturating_mul(2))
            .saturating_mul(u64::from(replicates.max(2)))
    } else {
        0
    };
    antecedent_stats::interference::admit_exposure_level_work(
        level_work,
        2 * pairs,
        redraw_work,
        ctx.exposure_probability_work_limit(),
    )
    .map_err(|error| super::checked_interference::interference_estimation_error(error.into()))
}

/// Each unit's incoming sources and edge weights, in row order.
fn incoming_sources(
    network: &NetworkData,
    units: usize,
) -> Result<Vec<Vec<(usize, f64)>>, antecedent_estimate::EstimationError> {
    (0..units)
        .map(|unit| {
            network
                .incoming(unit)
                .map(|edges| {
                    edges
                        .iter()
                        .map(|edge| {
                            (usize::try_from(edge.from.get()).unwrap_or(usize::MAX), edge.weight)
                        })
                        .collect::<Vec<_>>()
                })
                .map_err(antecedent_estimate::EstimationError::from)
        })
        .collect()
}

/// The design-based estimator a route publishes.
#[derive(Clone, Copy)]
pub(super) enum PublishedEstimator<'a> {
    /// The unit-level Horvitz-Thompson contrast, with the exposure probabilities it used.
    HorvitzThompson(&'a InterferenceExposureProbabilities),
    /// The cluster-total Neyman contrast under complete cluster randomization.
    ClusterTotalNeyman,
}

/// Borrowed inputs of one interference refutation.
pub(super) struct InterferenceRefutationInput<'a> {
    pub(super) query: &'a InterferenceQuery,
    pub(super) network: &'a NetworkData,
    pub(super) assignment: &'a [bool],
    /// The design-based estimate, absent under the model-based Bayesian route.
    pub(super) estimated: Option<&'a InterferenceEstimate>,
    /// The published design-based estimator, absent where the route publishes none the
    /// re-randomization check covers.
    pub(super) published: Option<PublishedEstimator<'a>>,
    pub(super) suite: RefuteSuite,
    /// The study's re-randomization count, used where the design's exposure law is not exact.
    pub(super) rerandomizations: u32,
}

/// The reports of the requested suite; empty for [`RefuteSuite::None`].
///
/// # Errors
///
/// A cancelled run.
pub(super) fn refute_interference(
    input: &InterferenceRefutationInput<'_>,
    ctx: &ExecutionContext,
) -> Result<Vec<RefutationReport>, CausalError> {
    if input.suite == RefuteSuite::None {
        return Ok(Vec::new());
    }
    let mut reports = Vec::new();
    if let Some(report) = assignment_calibration(input.query, input.assignment) {
        reports.push(report);
    }
    if let Some(report) = saturation_allocation(input.query) {
        reports.push(report);
    }
    reports.extend(exposure_calibration(input));
    if let Some(minimum) = input
        .estimated
        .map(|estimated| estimated.minimum_exposure_probability)
        .or_else(|| supplied_minimum_probability(input.query))
    {
        reports.push(exposure_overlap(minimum));
    }
    if let Some(published) = input.published
        && input.suite == RefuteSuite::Full
        && matches!(
            input.query.assignment,
            AssignmentDesign::Bernoulli { .. }
                | AssignmentDesign::CompleteRandomization { .. }
                | AssignmentDesign::ClusterRandomization { .. }
        )
    {
        reports.push(randomization_unbiasedness(input, published, ctx)?);
    }
    Ok(reports)
}

fn z_p_value(total: f64, variance: f64) -> f64 {
    if variance > 0.0 && variance.is_finite() {
        erfc((total / variance.sqrt()).abs() / std::f64::consts::SQRT_2).clamp(0.0, 1.0)
    } else if total.abs() <= 1e-9 {
        1.0
    } else {
        0.0
    }
}

/// Probability of unit `unit` under a scalar-or-per-unit Bernoulli declaration.
fn bernoulli_probability(probabilities: &[f64], unit: usize) -> f64 {
    if probabilities.len() == 1 { probabilities[0] } else { probabilities[unit] }
}

fn assignment_calibration(
    query: &InterferenceQuery,
    assignment: &[bool],
) -> Option<RefutationReport> {
    let treated = assignment.iter().filter(|&&z| z).count();
    match &query.assignment {
        AssignmentDesign::Bernoulli { probabilities } => {
            if probabilities.len() != 1 && probabilities.len() != assignment.len() {
                return None;
            }
            let expected: f64 =
                (0..assignment.len()).map(|u| bernoulli_probability(probabilities, u)).sum();
            let variance: f64 = (0..assignment.len())
                .map(|u| {
                    let p = bernoulli_probability(probabilities, u);
                    p * (1.0 - p)
                })
                .sum();
            let p_value = z_p_value(treated as f64 - expected, variance);
            let passed = p_value >= SIGNIFICANCE;
            Some(RefutationReport::new(
                "interference.assignment_calibration",
                treated as f64,
                expected,
                p_value,
                true,
                passed,
                (!passed).then(|| {
                    std::sync::Arc::from(format!(
                        "{treated} treated units where the declared Bernoulli probabilities \
                         imply {expected:.2} (p = {p_value:.4}); the realized assignment does \
                         not follow the declared design"
                    ))
                }),
                1,
            ))
        }
        AssignmentDesign::CompleteRandomization { treated: declared } => {
            let passed = treated == *declared;
            Some(RefutationReport::new(
                "interference.assignment_calibration",
                treated as f64,
                *declared as f64,
                if passed { 1.0 } else { 0.0 },
                true,
                passed,
                (!passed).then(|| {
                    std::sync::Arc::from(format!(
                        "{treated} treated units where complete randomization assigns exactly \
                         {declared}"
                    ))
                }),
                1,
            ))
        }
        AssignmentDesign::ClusterRandomization { clusters, treated_clusters } => {
            cluster_assignment_calibration(clusters, *treated_clusters, assignment)
        }
        AssignmentDesign::TwoStageSaturation { realized_saturation, .. } => {
            if realized_saturation.len() != assignment.len() {
                return None;
            }
            let expected: f64 = realized_saturation.iter().sum();
            let variance: f64 = realized_saturation.iter().map(|p| p * (1.0 - p)).sum();
            let p_value = z_p_value(treated as f64 - expected, variance);
            let passed = p_value >= SIGNIFICANCE;
            Some(RefutationReport::new(
                "interference.assignment_calibration",
                treated as f64,
                expected,
                p_value,
                true,
                passed,
                (!passed).then(|| {
                    std::sync::Arc::from(format!(
                        "{treated} treated units where the realized saturations imply \
                         {expected:.2} (p = {p_value:.4}); the realized assignment does not \
                         follow the declared second stage"
                    ))
                }),
                1,
            ))
        }
        AssignmentDesign::ObservedExposure { .. } => None,
    }
}

/// Two-stage saturation: the realized saturation of every unit is the declared low or high
/// value, constant within its cluster, and exactly the declared number of clusters is high.
fn saturation_allocation(query: &InterferenceQuery) -> Option<RefutationReport> {
    let AssignmentDesign::TwoStageSaturation {
        clusters,
        low_probability,
        high_probability,
        high_clusters,
        realized_saturation,
    } = &query.assignment
    else {
        return None;
    };
    if clusters.len() != realized_saturation.len() {
        return None;
    }
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-12;
    let mut by_cluster: std::collections::BTreeMap<u32, f64> = std::collections::BTreeMap::new();
    let mut constant = true;
    let mut declared = true;
    for (&cluster, &saturation) in clusters.iter().zip(realized_saturation.iter()) {
        declared &= near(saturation, *low_probability) || near(saturation, *high_probability);
        let first = *by_cluster.entry(cluster).or_insert(saturation);
        constant &= near(first, saturation);
    }
    let high =
        by_cluster.values().filter(|&&saturation| near(saturation, *high_probability)).count();
    let passed = constant && declared && high == *high_clusters;
    Some(RefutationReport::new(
        "interference.saturation_allocation",
        high as f64,
        *high_clusters as f64,
        if passed { 1.0 } else { 0.0 },
        true,
        passed,
        (!passed).then(|| {
            std::sync::Arc::from(format!(
                "{high} high-saturation clusters where {high_clusters} are declared; saturations \
                 constant within clusters: {constant}; every saturation is the declared low or \
                 high value: {declared}"
            ))
        }),
        1,
    ))
}

/// Smallest supplied exposure probability of an observed-exposure design.
fn supplied_minimum_probability(query: &InterferenceQuery) -> Option<f64> {
    let AssignmentDesign::ObservedExposure { propensity_from, propensity_to, .. } =
        &query.assignment
    else {
        return None;
    };
    Some(propensity_from.iter().chain(propensity_to.iter()).copied().fold(f64::INFINITY, f64::min))
}

/// Observed exposure: the units realized at the baseline and the active exposure level against
/// the sum of the supplied probabilities of that level, with the variance over clusters.
fn exposure_calibration(input: &InterferenceRefutationInput<'_>) -> Vec<RefutationReport> {
    let AssignmentDesign::ObservedExposure { clusters, propensity_from, propensity_to, .. } =
        &input.query.assignment
    else {
        return Vec::new();
    };
    let InterferenceFunctional::ExposureContrast { from, to, .. } = input.query.functional;
    let units = input.assignment.len();
    if clusters.len() != units || propensity_from.len() != units || propensity_to.len() != units {
        return Vec::new();
    }
    let incoming: Result<Vec<Vec<(usize, f64)>>, _> = (0..units)
        .map(|unit| {
            input.network.incoming(unit).map(|edges| {
                edges
                    .iter()
                    .filter_map(|edge| {
                        usize::try_from(edge.from.get()).ok().map(|source| (source, edge.weight))
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let Ok(incoming) = incoming else { return Vec::new() };
    let Ok(observed) =
        antecedent_stats::exposures(input.assignment, &incoming, &input.query.exposure)
    else {
        return Vec::new();
    };
    let at = |level: ExposureLevel, unit: usize| {
        (observed[unit].own - level.own).abs() <= 1e-9
            && (observed[unit].neighbors - level.neighbors).abs() <= 1e-9
    };
    [
        ("interference.exposure_calibration_baseline", from, propensity_from, "baseline"),
        ("interference.exposure_calibration_active", to, propensity_to, "active"),
    ]
    .into_iter()
    .map(|(id, level, probabilities, name)| {
        let mut by_cluster: std::collections::BTreeMap<u32, f64> =
            std::collections::BTreeMap::new();
        let (mut observed_units, mut expected) = (0.0, 0.0);
        for unit in 0..units {
            let exposed = f64::from(u8::from(at(level, unit)));
            observed_units += exposed;
            expected += probabilities[unit];
            *by_cluster.entry(clusters[unit]).or_insert(0.0) += exposed - probabilities[unit];
        }
        let variance: f64 = by_cluster.values().map(|total| total * total).sum();
        let p_value = z_p_value(observed_units - expected, variance);
        let passed = p_value >= SIGNIFICANCE;
        RefutationReport::new(
            id,
            observed_units,
            expected,
            p_value,
            true,
            passed,
            (!passed).then(|| {
                std::sync::Arc::from(format!(
                    "{observed_units} units realized the {name} exposure where the supplied \
                     probabilities imply {expected:.2} (p = {p_value:.4}); the supplied exposure \
                     probabilities do not describe the realized exposures"
                ))
            }),
            1,
        )
    })
    .collect()
}

/// Bytes of working memory the prepared re-draw holds per unit: the dense cluster index of
/// each unit and the transient sorted copy of the cluster ids it is built from.
const REDRAW_BYTES_PER_UNIT: u64 = 16;

/// Dense cluster index of every unit, built once so a draw never searches cluster ids.
struct ClusterIndex {
    unit_cluster: Vec<usize>,
    cluster_count: usize,
}

/// The declared assignment design prepared for repeated re-draws. A cluster draw costs
/// O(units + clusters), not O(units x treated clusters).
struct AssignmentRedraw<'a> {
    design: &'a AssignmentDesign,
    units: usize,
    clusters: Option<ClusterIndex>,
}

impl<'a> AssignmentRedraw<'a> {
    fn new(design: &'a AssignmentDesign, units: usize) -> Self {
        let clusters = match design {
            AssignmentDesign::ClusterRandomization { clusters, .. } if clusters.len() == units => {
                let mut ids: Vec<u32> = clusters.to_vec();
                ids.sort_unstable();
                ids.dedup();
                let unit_cluster = clusters
                    .iter()
                    .map(|cluster| match ids.binary_search(cluster) {
                        Ok(index) | Err(index) => index,
                    })
                    .collect();
                Some(ClusterIndex { unit_cluster, cluster_count: ids.len() })
            }
            _ => None,
        };
        Self { design, units, clusters }
    }

    /// One re-draw of the assignment from the declared design; `None` when the design is not
    /// one the re-randomization test covers or its declaration is inconsistent with the units.
    fn draw(&self, rng: &mut antecedent_core::CausalRng) -> Option<Vec<bool>> {
        redraw_assignment(self.design, self.units, self.clusters.as_ref(), rng)
    }
}

fn redraw_assignment(
    design: &AssignmentDesign,
    units: usize,
    clusters: Option<&ClusterIndex>,
    rng: &mut antecedent_core::CausalRng,
) -> Option<Vec<bool>> {
    let mut below = |bound: usize| -> usize {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a uniform in [0, 1) times the bound floors to an index below the bound"
        )]
        let index = ((rng.next_f64() * bound as f64) as usize).min(bound.saturating_sub(1));
        index
    };
    match design {
        AssignmentDesign::Bernoulli { .. } => None,
        AssignmentDesign::CompleteRandomization { treated } => {
            if *treated > units {
                return None;
            }
            let mut order: Vec<usize> = (0..units).collect();
            for position in 0..*treated {
                let other = position + below(units - position);
                order.swap(position, other);
            }
            let mut assignment = vec![false; units];
            for &unit in &order[..*treated] {
                assignment[unit] = true;
            }
            Some(assignment)
        }
        AssignmentDesign::ClusterRandomization { treated_clusters, .. } => {
            let index = clusters?;
            if *treated_clusters > index.cluster_count {
                return None;
            }
            let mut order: Vec<usize> = (0..index.cluster_count).collect();
            for position in 0..*treated_clusters {
                let other = position + below(index.cluster_count - position);
                order.swap(position, other);
            }
            let mut chosen = vec![false; index.cluster_count];
            for &cluster in &order[..*treated_clusters] {
                chosen[cluster] = true;
            }
            Some(index.unit_cluster.iter().map(|&cluster| chosen[cluster]).collect())
        }
        AssignmentDesign::TwoStageSaturation { .. } | AssignmentDesign::ObservedExposure { .. } => {
            None
        }
    }
}

fn exposure_overlap(minimum: f64) -> RefutationReport {
    let passed = minimum.is_finite() && minimum >= MIN_EXPOSURE_PROBABILITY;
    RefutationReport::new(
        "interference.exposure_overlap",
        minimum,
        MIN_EXPOSURE_PROBABILITY,
        if minimum.is_finite() { minimum } else { 0.0 },
        true,
        passed,
        (!passed).then(|| {
            std::sync::Arc::from(format!(
                "the smallest probability of a requested exposure level is {minimum:.4}; the \
                 Horvitz-Thompson weights reach {:.0}",
                1.0 / minimum
            ))
        }),
        1,
    )
}

/// A refusal-shaped report of the re-randomization check.
fn uninformative_unbiasedness(
    message: impl Into<std::sync::Arc<str>>,
    ok: u32,
) -> RefutationReport {
    RefutationReport::new(
        "interference.randomization_unbiasedness",
        0.0,
        0.0,
        0.0,
        false,
        false,
        Some(message.into()),
        ok,
    )
}

/// The probability the published estimator divides a unit realizing the baseline (`from`) or
/// the active (`to`) level by.
fn published_weights(
    query: &InterferenceQuery,
    published: PublishedEstimator<'_>,
    units: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    match published {
        PublishedEstimator::HorvitzThompson(probabilities) => Some((
            probabilities.baseline().probabilities.clone(),
            probabilities.active().probabilities.clone(),
        )),
        PublishedEstimator::ClusterTotalNeyman => {
            // Each arm's mean of the scaled cluster totals is a Horvitz-Thompson mean with the
            // arm fraction as every unit's probability: treated clusters realize the treated
            // level (own treatment one), control clusters the untreated one.
            let AssignmentDesign::ClusterRandomization { clusters, treated_clusters } =
                &query.assignment
            else {
                return None;
            };
            let mut ids = clusters.to_vec();
            ids.sort_unstable();
            ids.dedup();
            let treated = *treated_clusters as f64 / ids.len() as f64;
            let InterferenceFunctional::ExposureContrast { from, to, .. } = query.functional;
            let arm = |level: ExposureLevel| {
                if (level.own - 1.0).abs() <= antecedent_core::EXPOSURE_LEVEL_TOLERANCE {
                    treated
                } else {
                    1.0 - treated
                }
            };
            Some((vec![arm(from); units], vec![arm(to); units]))
        }
    }
}

/// The contrast the route publishes for a re-drawn assignment, under the estimator's own
/// probabilities.
fn published_contrast(
    input: &InterferenceRefutationInput<'_>,
    published: PublishedEstimator<'_>,
    assignment: &[bool],
) -> Result<f64, antecedent_estimate::EstimationError> {
    let estimate = match published {
        PublishedEstimator::HorvitzThompson(probabilities) => {
            estimate_interference_with_probabilities(
                input.query,
                input.network,
                assignment,
                probabilities,
            )?
        }
        PublishedEstimator::ClusterTotalNeyman => {
            estimate_cluster_interference_total(input.query, input.network, assignment)?
        }
    };
    Ok(estimate.contrast.horvitz_thompson)
}

fn is_operational(error: &antecedent_estimate::EstimationError) -> bool {
    matches!(
        error,
        antecedent_estimate::EstimationError::Stats(
            antecedent_stats::StatsError::Cancelled
                | antecedent_stats::StatsError::ResourceLimit { .. }
                | antecedent_stats::StatsError::WorkLimit { .. },
        )
    )
}

fn randomization_unbiasedness(
    input: &InterferenceRefutationInput<'_>,
    published: PublishedEstimator<'_>,
    ctx: &ExecutionContext,
) -> Result<RefutationReport, CausalError> {
    let units = input.assignment.len();
    let design = &input.query.assignment;
    if let AssignmentDesign::Bernoulli { probabilities } = design
        && probabilities.len() != 1
        && probabilities.len() != units
    {
        return Ok(uninformative_unbiasedness(
            "the declared Bernoulli probabilities are neither one value nor one per unit",
            0,
        ));
    }
    // The design's exposure probabilities. Exact, they do not read the seed; otherwise they are
    // a Monte Carlo estimate and only serve to decide that the exact check is out of reach.
    let seed =
        ctx.rng.stream_for(StreamDomain::Resample, 0x1F7E_5EED_u64.wrapping_sub(1)).next_u64();
    let design_probabilities = match antecedent_core::numerical_admission::with_context(ctx, || {
        interference_exposure_probabilities(input.query, input.network, seed)
    }) {
        Ok(probabilities) => probabilities,
        Err(error) if is_operational(&error) => {
            return Err(super::checked_interference::interference_estimation_error(error));
        }
        Err(error) => {
            return Ok(uninformative_unbiasedness(
                format!("the design's exposure probabilities could not be computed: {error}"),
                0,
            ));
        }
    };
    if design_probabilities.is_exact() {
        return exact_unbiasedness(input, published, &design_probabilities);
    }
    rerandomized_unbiasedness(input, published, ctx)
}

/// The exact re-randomization mean of the published contrast under the sharp null.
fn exact_unbiasedness(
    input: &InterferenceRefutationInput<'_>,
    published: PublishedEstimator<'_>,
    design: &InterferenceExposureProbabilities,
) -> Result<RefutationReport, CausalError> {
    let units = input.assignment.len();
    let InterferenceFunctional::ExposureContrast { outcome, .. } = input.query.functional;
    let outcomes =
        input.network.units().float64_values(outcome).map_err(|error| {
            CausalError::from(antecedent_estimate::EstimationError::from(error))
        })?;
    let Some((weight_from, weight_to)) = published_weights(input.query, published, units) else {
        return Ok(uninformative_unbiasedness(
            "the published estimator's probabilities do not match the declared design",
            0,
        ));
    };
    let (pi_from, pi_to) = (&design.baseline().probabilities, &design.active().probabilities);
    if [pi_from.len(), pi_to.len(), weight_from.len(), weight_to.len(), outcomes.len()]
        .iter()
        .any(|&len| len != units)
    {
        return Ok(uninformative_unbiasedness(
            "the exposure probabilities and the units differ in count",
            0,
        ));
    }
    // A unit realizing a level with positive design probability that the estimator gives
    // probability zero has an unbounded weight; one the design never exposes adds nothing.
    let term = |y: f64, pi: f64, weight: f64| {
        if pi == 0.0 {
            0.0
        } else if weight > 0.0 {
            y * pi / weight
        } else {
            f64::INFINITY
        }
    };
    let (mut mean, mut magnitude) = (0.0, 0.0);
    for unit in 0..units {
        let y = outcomes[unit];
        let to = term(y, pi_to[unit], weight_to[unit]);
        let from = term(y, pi_from[unit], weight_from[unit]);
        mean += to - from;
        magnitude += to.abs() + from.abs();
    }
    let n = units as f64;
    let (mean, magnitude) = (mean / n, magnitude / n);
    let passed = mean.is_finite() && mean.abs() <= EXACT_MEAN_TOLERANCE * magnitude;
    Ok(RefutationReport::new(
        "interference.randomization_unbiasedness",
        mean,
        0.0,
        if passed { 1.0 } else { 0.0 },
        true,
        passed,
        (!passed).then(|| {
            std::sync::Arc::from(format!(
                "the exact re-randomization mean of the published contrast is {mean:.6} where \
                 the sharp null makes it zero; the probabilities the estimator weights by do \
                 not follow the declared design"
            ))
        }),
        1,
    ))
}

/// Monte Carlo re-randomization of the published contrast, where the design's exposure law
/// is not exact.
fn rerandomized_unbiasedness(
    input: &InterferenceRefutationInput<'_>,
    published: PublishedEstimator<'_>,
    ctx: &ExecutionContext,
) -> Result<RefutationReport, CausalError> {
    let units = input.assignment.len();
    let design = &input.query.assignment;
    // The request is honoured; a mean test needs two draws, so a smaller request is raised to it.
    let redraws = input.rerandomizations.max(2);
    // The prepared re-draw indexes cluster ids once and keeps that index for every redraw.
    let redraw_bytes =
        u64::try_from(units).ok().and_then(|n| n.checked_mul(REDRAW_BYTES_PER_UNIT)).ok_or_else(
            || CausalError::Resource { message: "interference work quote size overflow".into() },
        )?;
    let _redraw_lease = ctx.acquire_admission(0, redraw_bytes).map_err(|error| match error {
        antecedent_core::execution::AdmissionError::Cancelled => {
            CausalError::Cancelled { stage: crate::analysis::stage::STAGE_VALIDATE }
        }
        other => CausalError::Resource { message: format!("interference work quote: {other}") },
    })?;
    let _admitted = super::gcm_bootstrap::admit_replicates(ctx, redraws, 1, units)?;
    let redraw = AssignmentRedraw::new(design, units);
    let mut contrasts = Vec::with_capacity(redraws as usize);
    let mut failed = 0_u32;
    for draw in 0..redraws {
        if ctx.cancellation.is_cancelled() {
            return Err(CausalError::Cancelled { stage: crate::analysis::stage::STAGE_VALIDATE });
        }
        let mut rng = ctx
            .rng
            .stream_for(StreamDomain::Resample, 0x1F7E_5EED_u64.wrapping_add(u64::from(draw)));
        let assignment: Option<Vec<bool>> = match design {
            AssignmentDesign::Bernoulli { probabilities } => Some(
                (0..units)
                    .map(|unit| rng.next_f64() < bernoulli_probability(probabilities, unit))
                    .collect(),
            ),
            _ => redraw.draw(&mut rng),
        };
        let Some(assignment) = assignment else {
            failed += 1;
            continue;
        };
        match antecedent_core::numerical_admission::with_context(ctx, || {
            published_contrast(input, published, &assignment)
        }) {
            Ok(contrast) if contrast.is_finite() => contrasts.push(contrast),
            Err(error) if is_operational(&error) => {
                return Err(super::checked_interference::interference_estimation_error(error));
            }
            _ => failed += 1,
        }
    }
    let ok = u32::try_from(contrasts.len()).unwrap_or(u32::MAX);
    if contrasts.len() < 2 {
        return Ok(uninformative_unbiasedness(
            format!(
                "only {ok} of {redraws} re-randomizations produced a contrast ({failed} failed)"
            ),
            ok,
        ));
    }
    let n = contrasts.len() as f64;
    let mean = contrasts.iter().sum::<f64>() / n;
    let variance = contrasts.iter().map(|c| (c - mean) * (c - mean)).sum::<f64>() / (n - 1.0);
    let p_value = z_p_value(mean, variance / n);
    let passed = p_value >= SIGNIFICANCE;
    Ok(RefutationReport::new(
        "interference.randomization_unbiasedness",
        mean,
        0.0,
        p_value,
        true,
        passed,
        (!passed).then(|| {
            std::sync::Arc::from(format!(
                "the mean of {ok} re-randomized contrasts is {mean:.4} (p = {p_value:.4}) where \
                 the sharp null makes it zero; the exposure probabilities the estimator uses do \
                 not follow the declared design ({failed} re-randomizations failed)"
            ))
        }),
        ok,
    ))
}

fn cluster_assignment_calibration(
    clusters: &[u32],
    treated_clusters: usize,
    assignment: &[bool],
) -> Option<RefutationReport> {
    if clusters.len() != assignment.len() {
        return None;
    }
    let mut by_cluster: std::collections::BTreeMap<u32, (usize, usize)> =
        std::collections::BTreeMap::new();
    for (cluster, &z) in clusters.iter().zip(assignment) {
        let entry = by_cluster.entry(*cluster).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += usize::from(z);
    }
    let mixed = by_cluster.values().filter(|(n, t)| *t != 0 && t != n).count();
    let whole = by_cluster.values().filter(|(n, t)| t == n).count();
    let passed = mixed == 0 && whole == treated_clusters;
    Some(RefutationReport::new(
        "interference.assignment_calibration",
        whole as f64,
        treated_clusters as f64,
        if passed { 1.0 } else { 0.0 },
        true,
        passed,
        (!passed).then(|| {
            std::sync::Arc::from(format!(
                "{whole} wholly treated clusters and {mixed} partly treated clusters \
                 where cluster randomization treats exactly {treated_clusters} whole \
                 clusters"
            ))
        }),
        1,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_core::{ExposureLevel, ExposureMapping, InterferenceFunctional, VariableId};
    use std::sync::Arc;

    fn query(assignment: AssignmentDesign) -> InterferenceQuery {
        InterferenceQuery::new(
            assignment,
            ExposureMapping::NeighborCount,
            InterferenceFunctional::ExposureContrast {
                outcome: VariableId::from_raw(0),
                from: ExposureLevel { own: 0.0, neighbors: 1.0 },
                to: ExposureLevel { own: 1.0, neighbors: 0.0 },
            },
        )
    }

    #[test]
    fn whole_procedure_admits_initial_pair_plus_full_refutations() {
        let (network, _, mut q) = ring(0.5);
        q.probability_draws = 100;
        let incoming = incoming_sources(&network, 12).unwrap();
        let (level, exact) = antecedent_stats::interference::exposure_probability_level_work(
            &q.assignment,
            &incoming,
            &q.exposure,
            q.probability_draws,
        );
        assert!(exact);
        // The initial pair and the refutation's pair, each two levels of the exact law.
        let needed = 4 * level;
        let base = ExecutionContext::for_tests(3);
        let high = base.with_exposure_probability_work_limit(needed);
        assert!(
            admit_interference_procedure(&q, &network, true, true, RefuteSuite::Full, 2, &high)
                .is_ok()
        );
        let low = base.with_exposure_probability_work_limit(needed - 1);
        assert!(matches!(
            admit_interference_procedure(&q, &network, true, true, RefuteSuite::Full, 2, &low),
            Err(CausalError::Resource { .. })
        ));
        // The refutation alone fits this ceiling: the initial pair must not be free.
        assert!(
            admit_interference_procedure(&q, &network, false, true, RefuteSuite::Full, 2, &low)
                .is_ok()
        );
    }

    /// A network of `units` rows with a unit outcome and the given edges.
    fn network_of(units: usize, edges: Vec<antecedent_data::NetworkEdge>) -> NetworkData {
        let outcomes = vec![1.0; units];
        let table =
            antecedent_data::TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
        NetworkData::try_new(table, edges).unwrap()
    }

    #[test]
    fn a_default_full_analysis_at_measurement_size_is_admitted_at_its_exact_cost() {
        let base = ExecutionContext::for_tests(3);
        // The Bernoulli ring of 800 units: the initial pair and the refutation's pair, four
        // levels of the exact law at 17 operations per unit.
        let n = 800_usize;
        let ring = network_of(
            n,
            (0..n)
                .flat_map(|unit| {
                    [
                        antecedent_data::NetworkEdge::new(
                            ((unit + 1) % n) as u64,
                            unit as u64,
                            1.0,
                        ),
                        antecedent_data::NetworkEdge::new(
                            ((unit + n - 1) % n) as u64,
                            unit as u64,
                            1.0,
                        ),
                    ]
                })
                .collect(),
        );
        let bernoulli = query(AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) });
        assert_eq!(bernoulli.probability_draws, 10_000);
        assert!(
            admit_interference_procedure(
                &bernoulli,
                &ring,
                true,
                true,
                RefuteSuite::Full,
                DEFAULT_RERANDOMIZATIONS,
                &base
            )
            .is_ok()
        );
        let exact = 4 * 17 * n as u64;
        let at = |limit| base.with_exposure_probability_work_limit(limit);
        let admit = |q: &InterferenceQuery, network: &NetworkData, initial, limit| {
            admit_interference_procedure(
                q,
                network,
                initial,
                true,
                RefuteSuite::Full,
                DEFAULT_RERANDOMIZATIONS,
                &at(limit),
            )
        };
        assert!(admit(&bernoulli, &ring, true, exact).is_ok());
        assert!(matches!(
            admit(&bernoulli, &ring, true, exact - 1),
            Err(CausalError::Resource { .. })
        ));
        // Two-unit clusters, half of 400 treated, under the cluster route: no initial pair, the
        // refutation's two levels of the exact law plus one sort of the cluster ids each.
        let pairs = network_of(
            n,
            (0..n)
                .map(|unit| antecedent_data::NetworkEdge::new((unit ^ 1) as u64, unit as u64, 1.0))
                .collect(),
        );
        let mut cluster = query(AssignmentDesign::ClusterRandomization {
            clusters: Arc::from(
                (0..n).map(|unit| u32::try_from(unit / 2).unwrap()).collect::<Vec<_>>(),
            ),
            treated_clusters: n / 4,
        });
        cluster.exposure = ExposureMapping::NeighborFraction;
        assert!(admit(&cluster, &pairs, false, base.exposure_probability_work_limit()).is_ok());
        let incoming = incoming_sources(&pairs, n).unwrap();
        let (level, exact_law) = antecedent_stats::interference::exposure_probability_level_work(
            &cluster.assignment,
            &incoming,
            &cluster.exposure,
            cluster.probability_draws,
        );
        assert!(exact_law);
        assert!(admit(&cluster, &pairs, false, 2 * level).is_ok());
        assert!(matches!(
            admit(&cluster, &pairs, false, 2 * level - 1),
            Err(CausalError::Resource { .. })
        ));
    }

    #[test]
    fn a_bernoulli_treated_count_is_tested_against_the_sum_of_the_probabilities() {
        let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
        // Ten units: five treated is the expectation.
        let balanced = assignment_calibration(
            &query(design.clone()),
            &[true, true, true, true, true, false, false, false, false, false],
        )
        .unwrap();
        assert!(balanced.passed && (balanced.comparison - 1.0).abs() < 1e-12);
        // Nine treated: z = 4 / sqrt(2.5) = 2.5298, two-sided normal tail 0.01141.
        let skewed = assignment_calibration(
            &query(design),
            &[true, true, true, true, true, true, true, true, true, false],
        )
        .unwrap();
        assert!(!skewed.passed);
        assert!((skewed.comparison - 0.011_4).abs() < 1e-3, "{}", skewed.comparison);
    }

    #[test]
    fn complete_and_cluster_randomization_have_exact_checks() {
        let complete = query(AssignmentDesign::CompleteRandomization { treated: 2 });
        assert!(assignment_calibration(&complete, &[true, true, false, false]).unwrap().passed);
        assert!(!assignment_calibration(&complete, &[true, true, true, false]).unwrap().passed);
        let clustered = query(AssignmentDesign::ClusterRandomization {
            clusters: Arc::from([0, 0, 1, 1, 2, 2]),
            treated_clusters: 1,
        });
        // One wholly treated cluster of three: as declared.
        let ok = [true, true, false, false, false, false];
        assert!(assignment_calibration(&clustered, &ok).unwrap().passed);
        // A split cluster is not a cluster assignment.
        let split = [true, false, false, false, false, false];
        assert!(!assignment_calibration(&clustered, &split).unwrap().passed);
    }

    #[test]
    fn a_saturation_assignment_is_tested_against_its_realized_saturations_and_allocation() {
        // Two clusters of four: one at 0.25, one at 0.75.
        let saturations: Vec<f64> = [0.25; 4].into_iter().chain([0.75; 4]).collect();
        let design = |high_clusters, saturation: Vec<f64>| {
            query(AssignmentDesign::TwoStageSaturation {
                clusters: Arc::from([0, 0, 0, 0, 1, 1, 1, 1]),
                low_probability: 0.25,
                high_probability: 0.75,
                high_clusters,
                realized_saturation: Arc::from(saturation),
            })
        };
        let declared = design(1, saturations.clone());
        // Four treated of eight where the saturations sum to four.
        let balanced = [true, false, false, false, true, true, true, false];
        assert!(assignment_calibration(&declared, &balanced).unwrap().passed);
        // Everything treated: seven more than the sum, z = 4 / sqrt(1.5) beyond the level.
        assert!(!assignment_calibration(&declared, &[true; 8]).unwrap().passed);
        assert!(saturation_allocation(&declared).unwrap().passed);
        // Two clusters at the high value where one is declared.
        assert!(!saturation_allocation(&design(1, vec![0.75; 8])).unwrap().passed);
        // A saturation that is neither declared value, and one that varies in its cluster.
        let mut off = saturations.clone();
        off[0] = 0.5;
        assert!(!saturation_allocation(&design(1, off)).unwrap().passed);
        // Other designs have no allocation check.
        assert!(
            saturation_allocation(&query(AssignmentDesign::CompleteRandomization { treated: 1 }))
                .is_none()
        );
    }

    #[test]
    fn redrawn_assignments_follow_their_design_index_sparse_clusters_and_refuse_inconsistent_declarations()
     {
        // redrawn complete and cluster assignments follow their design
        {
            let ctx = ExecutionContext::for_tests(11);
            let complete = AssignmentDesign::CompleteRandomization { treated: 3 };
            let mut seen = std::collections::BTreeSet::new();
            for stream in 0..40 {
                let mut rng = ctx.rng.stream(stream);
                let draw = AssignmentRedraw::new(&complete, 8).draw(&mut rng).unwrap();
                assert_eq!(draw.iter().filter(|&&z| z).count(), 3);
                seen.insert(draw);
            }
            // Forty draws of three out of eight are not one fixed subset.
            assert!(seen.len() > 10);
            let clustered = AssignmentDesign::ClusterRandomization {
                clusters: Arc::from([0, 0, 1, 1, 1, 2, 3, 3]),
                treated_clusters: 2,
            };
            for stream in 0..40 {
                let mut rng = ctx.rng.stream(100 + stream);
                let draw = AssignmentRedraw::new(&clustered, 8).draw(&mut rng).unwrap();
                // Whole clusters only, exactly two of the four.
                let cluster_ids = [0_usize, 0, 1, 1, 1, 2, 3, 3];
                for cluster in 0..4 {
                    let members: Vec<bool> = cluster_ids
                        .iter()
                        .zip(&draw)
                        .filter(|(id, _)| **id == cluster)
                        .map(|(_, z)| *z)
                        .collect();
                    assert!(members.iter().all(|z| *z) || members.iter().all(|z| !*z));
                }
                let treated_clusters = (0..4)
                    .filter(|&cluster| {
                        cluster_ids.iter().zip(&draw).any(|(id, z)| *id == cluster && *z)
                    })
                    .count();
                assert_eq!(treated_clusters, 2);
            }
            // A declaration that cannot be drawn is not a draw.
            let mut rng = ctx.rng.stream(7);
            assert!(
                AssignmentRedraw::new(&AssignmentDesign::CompleteRandomization { treated: 9 }, 8)
                    .draw(&mut rng)
                    .is_none()
            );
        }

        // a cluster redraw indexes sparse ids once and refuses inconsistent declarations
        {
            let ctx = ExecutionContext::for_tests(13);
            let sparse = AssignmentDesign::ClusterRandomization {
                clusters: Arc::from([40, 7, 40, 900, 7, 900, 900]),
                treated_clusters: 2,
            };
            let redraw = AssignmentRedraw::new(&sparse, 7);
            for stream in 0..40 {
                let mut rng = ctx.rng.stream(stream);
                let draw = redraw.draw(&mut rng).unwrap();
                let by_cluster = |id: u32| -> Vec<bool> {
                    [40_u32, 7, 40, 900, 7, 900, 900]
                        .iter()
                        .zip(&draw)
                        .filter(|(cluster, _)| **cluster == id)
                        .map(|(_, z)| *z)
                        .collect()
                };
                let whole: Vec<bool> = [40, 7, 900]
                    .into_iter()
                    .map(|id| {
                        let members = by_cluster(id);
                        assert!(members.iter().all(|z| *z) || members.iter().all(|z| !*z));
                        members[0]
                    })
                    .collect();
                assert_eq!(whole.iter().filter(|z| **z).count(), 2);
            }
            let mut rng = ctx.rng.stream(1);
            assert!(AssignmentRedraw::new(&sparse, 6).draw(&mut rng).is_none());
            let too_many = AssignmentDesign::ClusterRandomization {
                clusters: Arc::from([0, 0, 1]),
                treated_clusters: 3,
            };
            assert!(AssignmentRedraw::new(&too_many, 3).draw(&mut rng).is_none());
        }
    }

    /// Sixty two-unit clusters, every other one treated; the pair of a treated cluster realizes
    /// the active level and the pair of an untreated cluster the baseline level.
    fn paired_clusters(
        propensity_from: f64,
        propensity_to: f64,
    ) -> (antecedent_data::NetworkData, Vec<bool>, InterferenceQuery) {
        let units = 120_usize;
        let assignment: Vec<bool> = (0..units).map(|unit| (unit / 2) % 2 == 1).collect();
        let clusters: Vec<u32> = (0..units).map(|unit| u32::try_from(unit / 2).unwrap()).collect();
        let edges: Vec<antecedent_data::NetworkEdge> = (0..units)
            .map(|unit| antecedent_data::NetworkEdge::new((unit ^ 1) as u64, unit as u64, 1.0))
            .collect();
        let outcomes = vec![1.0; units];
        let table =
            antecedent_data::TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
        let query = InterferenceQuery::new(
            AssignmentDesign::ObservedExposure {
                clusters: Arc::from(clusters),
                propensity_from: Arc::from(vec![propensity_from; units]),
                propensity_to: Arc::from(vec![propensity_to; units]),
                provenance: antecedent_core::ExposurePropensityProvenance::Known,
                assume_network_exchangeability: true,
            },
            ExposureMapping::NeighborCount,
            InterferenceFunctional::ExposureContrast {
                outcome: VariableId::from_raw(0),
                from: ExposureLevel { own: 0.0, neighbors: 0.0 },
                to: ExposureLevel { own: 1.0, neighbors: 1.0 },
            },
        );
        (antecedent_data::NetworkData::try_new(table, edges).unwrap(), assignment, query)
    }

    #[test]
    fn supplied_exposure_probabilities_are_tested_against_the_realized_exposures() {
        let run = |from: f64, to: f64| {
            let (network, assignment, query) = paired_clusters(from, to);
            exposure_calibration(&InterferenceRefutationInput {
                query: &query,
                network: &network,
                assignment: &assignment,
                estimated: None,
                published: None,
                suite: RefuteSuite::Cheap,
                rerandomizations: DEFAULT_RERANDOMIZATIONS,
            })
        };
        // Sixty baseline-exposed and sixty active-exposed units against one half each.
        let honest = run(0.5, 0.5);
        assert_eq!(honest.len(), 2);
        for each in &honest {
            assert!((each.original_ate - 60.0).abs() < 1e-12);
            assert!((each.refuted_ate - 60.0).abs() < 1e-12);
            assert!(each.passed && (each.comparison - 1.0).abs() < 1e-12);
        }
        assert_eq!(honest[0].refuter.as_ref(), "interference.exposure_calibration_baseline");
        assert_eq!(honest[1].refuter.as_ref(), "interference.exposure_calibration_active");
        // Probabilities of 0.9 and 0.05 imply 108 baseline-exposed units; the cluster totals
        // are +0.2 in thirty clusters and -1.8 in thirty, a variance of 98.4, so
        // z = -48 / sqrt(98.4) = -4.84 and the normal tail is 1.3e-6.
        let dishonest = run(0.9, 0.05);
        assert!(!dishonest[0].passed);
        assert!((dishonest[0].refuted_ate - 108.0).abs() < 1e-9);
        assert!(dishonest[0].comparison < 1e-4, "{}", dishonest[0].comparison);
        // The active level implies six units against sixty realized.
        assert!(!dishonest[1].passed);
        assert!((dishonest[1].refuted_ate - 6.0).abs() < 1e-9);
        assert_eq!(supplied_minimum_probability(&paired_clusters(0.9, 0.05).2), Some(0.05));
        // Other designs have neither.
        let (network, assignment, _) = paired_clusters(0.5, 0.5);
        let bernoulli = query(AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) });
        assert!(
            exposure_calibration(&InterferenceRefutationInput {
                query: &bernoulli,
                network: &network,
                assignment: &assignment,
                estimated: None,
                published: None,
                suite: RefuteSuite::Cheap,
                rerandomizations: DEFAULT_RERANDOMIZATIONS,
            })
            .is_empty()
        );
        assert!(supplied_minimum_probability(&bernoulli).is_none());
    }

    #[test]
    fn a_thin_exposure_probability_is_flagged() {
        assert!(exposure_overlap(0.2).passed);
        let thin = exposure_overlap(0.004);
        assert!(!thin.passed);
        assert!((thin.comparison - 0.004).abs() < 1e-12);
        assert!(!exposure_overlap(f64::NAN).passed);
    }

    /// A ring of twelve units, each exposed to its two neighbours, with uneven outcomes.
    fn ring(probability: f64) -> (antecedent_data::NetworkData, Vec<bool>, InterferenceQuery) {
        let units = 12_usize;
        let edges: Vec<antecedent_data::NetworkEdge> = (0..units)
            .flat_map(|unit| {
                [
                    antecedent_data::NetworkEdge::new(
                        ((unit + 1) % units) as u64,
                        unit as u64,
                        1.0,
                    ),
                    antecedent_data::NetworkEdge::new(
                        ((unit + units - 1) % units) as u64,
                        unit as u64,
                        1.0,
                    ),
                ]
            })
            .collect();
        let outcomes: Vec<f64> = (0..units).map(|unit| 1.0 + (unit as f64).sin()).collect();
        let table =
            antecedent_data::TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
        let assignment: Vec<bool> = (0..units).map(|unit| unit % 3 == 0).collect();
        let query = InterferenceQuery::new(
            AssignmentDesign::Bernoulli { probabilities: Arc::from([probability]) },
            ExposureMapping::NeighborCount,
            InterferenceFunctional::ExposureContrast {
                outcome: VariableId::from_raw(0),
                from: ExposureLevel { own: 0.0, neighbors: 0.0 },
                to: ExposureLevel { own: 1.0, neighbors: 0.0 },
            },
        );
        (antecedent_data::NetworkData::try_new(table, edges).unwrap(), assignment, query)
    }

    fn full_input<'a>(
        query: &'a InterferenceQuery,
        network: &'a antecedent_data::NetworkData,
        assignment: &'a [bool],
        published: PublishedEstimator<'a>,
    ) -> InterferenceRefutationInput<'a> {
        InterferenceRefutationInput {
            query,
            network,
            assignment,
            estimated: None,
            published: Some(published),
            suite: RefuteSuite::Full,
            rerandomizations: DEFAULT_RERANDOMIZATIONS,
        }
    }

    #[test]
    fn the_exact_check_reads_the_estimators_own_probabilities() {
        let ctx = ExecutionContext::for_tests(17);
        let (network, assignment, query) = ring(0.5);
        let own = interference_exposure_probabilities(&query, &network, 1).unwrap();
        assert!(own.is_exact());
        let input =
            full_input(&query, &network, &assignment, PublishedEstimator::HorvitzThompson(&own));
        let report = randomization_unbiasedness(&input, input.published.unwrap(), &ctx).unwrap();
        assert!(report.passed && report.informative, "{report:?}");
        assert!(report.original_ate.abs() < 1e-12, "{report:?}");
        assert_eq!(report.replicates, 1);
        // Probabilities of a Bernoulli(0.3) design, handed to the check of the declared
        // Bernoulli(0.5) design: the check divides by them, not by its own.
        let (_, _, other_query) = ring(0.3);
        let other = interference_exposure_probabilities(&other_query, &network, 1).unwrap();
        let input =
            full_input(&query, &network, &assignment, PublishedEstimator::HorvitzThompson(&other));
        let report = randomization_unbiasedness(&input, input.published.unwrap(), &ctx).unwrap();
        assert!(!report.passed, "{report:?}");
        // Both levels need both neighbours untreated: the design gives each 0.5 * 0.25, the
        // estimator 0.3 * 0.49 (active) and 0.7 * 0.49 (baseline).
        let mean_outcome = (0..12).map(|unit| 1.0 + f64::from(unit).sin()).sum::<f64>() / 12.0;
        let expected = mean_outcome * (0.125 / 0.147 - 0.125 / 0.343);
        assert!((report.original_ate - expected).abs() < 1e-12, "{report:?} vs {expected}");
    }

    /// Eight two-unit clusters with mutual edges, four treated.
    fn paired_cluster_route() -> (antecedent_data::NetworkData, Vec<bool>, InterferenceQuery) {
        let clusters = 8_usize;
        let units = 2 * clusters;
        let edges: Vec<antecedent_data::NetworkEdge> = (0..units)
            .map(|unit| antecedent_data::NetworkEdge::new((unit ^ 1) as u64, unit as u64, 1.0))
            .collect();
        let assignment: Vec<bool> = (0..units).map(|unit| (unit / 2) % 2 == 0).collect();
        let outcomes: Vec<f64> = (0..units)
            .map(|unit| (unit as f64 * 0.7).cos() + 3.0 * f64::from(u8::from(assignment[unit])))
            .collect();
        let table =
            antecedent_data::TabularData::from_f64_columns([("y", outcomes.as_slice())]).unwrap();
        let query = InterferenceQuery::new(
            AssignmentDesign::ClusterRandomization {
                clusters: (0..units).map(|unit| u32::try_from(unit / 2).unwrap()).collect(),
                treated_clusters: 4,
            },
            ExposureMapping::NeighborFraction,
            InterferenceFunctional::ExposureContrast {
                outcome: VariableId::from_raw(0),
                from: ExposureLevel { own: 0.0, neighbors: 0.0 },
                to: ExposureLevel { own: 1.0, neighbors: 1.0 },
            },
        );
        (antecedent_data::NetworkData::try_new(table, edges).unwrap(), assignment, query)
    }

    #[test]
    fn the_cluster_route_is_refuted_against_its_neyman_contrast() {
        let ctx = ExecutionContext::for_tests(19);
        let (network, assignment, query) = paired_cluster_route();
        let input =
            full_input(&query, &network, &assignment, PublishedEstimator::ClusterTotalNeyman);
        // The Neyman contrast divides each arm by its arm fraction.
        let (from, to) =
            published_weights(&query, PublishedEstimator::ClusterTotalNeyman, 16).unwrap();
        assert_eq!((from, to), (vec![0.5; 16], vec![0.5; 16]));
        // The contrast re-computed for an assignment is the published Neyman contrast.
        let neyman = estimate_cluster_interference_total(&query, &network, &assignment).unwrap();
        let recomputed =
            published_contrast(&input, PublishedEstimator::ClusterTotalNeyman, &assignment)
                .unwrap();
        assert!((recomputed - neyman.contrast.horvitz_thompson).abs() < 1e-15);
        // Exact: the design's exposure law is exact, the mean is zero.
        let exact =
            randomization_unbiasedness(&input, PublishedEstimator::ClusterTotalNeyman, &ctx)
                .unwrap();
        assert!(exact.passed && exact.original_ate.abs() < 1e-12, "{exact:?}");
        assert_eq!(exact.replicates, 1);
        // Re-drawn: the Neyman contrast of every re-drawn cluster allocation averages to zero.
        let redrawn =
            rerandomized_unbiasedness(&input, PublishedEstimator::ClusterTotalNeyman, &ctx)
                .unwrap();
        assert_eq!(redrawn.replicates, DEFAULT_RERANDOMIZATIONS, "{redrawn:?}");
        assert!(redrawn.passed, "{redrawn:?}");
    }
}
