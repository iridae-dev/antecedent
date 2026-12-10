//! Randomization-based kernels for known network assignment designs.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{
    AssignmentDesign, CausalRng, EXPOSURE_LEVEL_TOLERANCE, ExposureLevel, ExposureMapping,
};

use crate::StatsError;

mod exact;

/// How exposure probabilities were computed.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExposureProbabilityMethod {
    /// The exact law of every unit's exposure, from the assignments of its own neighbourhood.
    Exact,
    /// Assignments were sampled from the design using a deterministic seed.
    MonteCarlo {
        /// Number of sampled assignments.
        draws: u32,
        /// Seed used for the deterministic assignment stream.
        seed: u64,
    },
    /// Caller-supplied probabilities known from the observation process.
    SuppliedKnown,
    /// Caller-supplied probabilities estimated externally; their fitting uncertainty is omitted.
    SuppliedExternallyEstimated,
}

/// Exposure probabilities for one requested level, in unit order.
#[derive(Clone, Debug, PartialEq)]
pub struct ExposureProbabilities {
    /// Probability for each unit.
    pub probabilities: Vec<f64>,
    /// Computation used.
    pub method: ExposureProbabilityMethod,
}

/// Randomization estimate of an exposure-specific mean.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomizationMean {
    /// Horvitz--Thompson mean.
    pub horvitz_thompson: f64,
    /// Self-normalized Hájek mean.
    pub hajek: f64,
    /// Conservative diagonal randomization variance for the HT mean.
    pub conservative_variance: f64,
    /// Units observed at this exposure.
    pub exposed_units: usize,
}

/// Randomization estimate of an exposure contrast (`to - from`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RandomizationContrast {
    /// HT contrast.
    pub horvitz_thompson: f64,
    /// Hájek contrast.
    pub hajek: f64,
    /// Conservative variance using a covariance-free Young bound.
    pub conservative_variance: f64,
}

/// Calculate the exposure of every unit from an assignment vector.
///
/// `incoming[i]` contains `(source_unit, weight)` pairs affecting unit `i`.
pub fn exposures(
    assignment: &[bool],
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
) -> Result<Vec<ExposureLevel>, StatsError> {
    validate_exposure_inputs(assignment.len(), incoming, mapping)?;
    let mut out = Vec::with_capacity(assignment.len());
    exposures_into(assignment, incoming, mapping, &mut out)?;
    Ok(out)
}

/// One-time validation for [`exposures`]; hoisted so per-draw loops skip it.
fn validate_exposure_inputs(
    n: usize,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
) -> Result<(), StatsError> {
    if n != incoming.len() {
        return Err(StatsError::Backend("assignment/network length mismatch".into()));
    }
    if incoming
        .iter()
        .flatten()
        .any(|&(source, weight)| source >= n || !weight.is_finite() || weight < 0.0)
    {
        return Err(StatsError::Backend("invalid incoming network edge".into()));
    }
    if matches!(mapping, ExposureMapping::Custom(_)) {
        return Err(StatsError::Backend(
            "custom exposure mappings require a caller registry".into(),
        ));
    }
    Ok(())
}

/// Exposure computation into a reused buffer; inputs must be pre-validated.
fn exposures_into(
    assignment: &[bool],
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    out: &mut Vec<ExposureLevel>,
) -> Result<(), StatsError> {
    out.clear();
    for edges in incoming {
        let own = f64::from(assignment[out.len()]);
        let neighbors = neighbor_exposure(assignment, edges, mapping)?;
        out.push(ExposureLevel { own, neighbors });
    }
    Ok(())
}

/// Whether each unit's exposure under `assignment` is `level`, accumulated into `counts`.
/// The same values as [`exposures_into`] followed by a level comparison; a unit whose own
/// treatment already differs from the level's is not counted, so its neighbors are not read.
fn count_level_into(
    assignment: &[bool],
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    level: ExposureLevel,
    counts: &mut [u32],
) -> Result<(), StatsError> {
    if let ExposureMapping::Custom(_) = mapping {
        return Err(StatsError::Backend(
            "custom exposure mappings require a caller registry".into(),
        ));
    }
    // Own treatment is 0 or 1, so the level's own value matches at most one of them.
    let matches_own = |own: bool| (f64::from(own) - level.own).abs() <= EXPOSURE_LEVEL_TOLERANCE;
    let wanted_own = match (matches_own(false), matches_own(true)) {
        (true, _) => false,
        (false, true) => true,
        (false, false) => return Ok(()),
    };
    for ((&own, edges), count) in assignment.iter().zip(incoming).zip(counts.iter_mut()) {
        if own != wanted_own {
            continue;
        }
        let neighbors = neighbor_exposure(assignment, edges, mapping)?;
        if same_exposure(ExposureLevel { own: f64::from(own), neighbors }, level) {
            *count = count.saturating_add(1);
        }
    }
    Ok(())
}

/// One unit's neighbor exposure summary under `assignment`; inputs must be pre-validated.
fn neighbor_exposure(
    assignment: &[bool],
    edges: &[(usize, f64)],
    mapping: &ExposureMapping,
) -> Result<f64, StatsError> {
    Ok(match mapping {
        ExposureMapping::OwnTreatment => 0.0,
        // A count of treated neighbors is an exact integer, as the sum of 0/1 floats was.
        ExposureMapping::NeighborCount => treated_neighbors(assignment, edges) as f64,
        ExposureMapping::NeighborFraction => {
            if edges.is_empty() {
                0.0
            } else {
                treated_neighbors(assignment, edges) as f64 / edges.len() as f64
            }
        }
        ExposureMapping::WeightedNeighborExposure => {
            let weight: f64 = edges.iter().map(|edge| edge.1).sum();
            if weight == 0.0 {
                0.0
            } else {
                edges
                    .iter()
                    .map(|&(source, w)| w * assignment.get(source).copied().map_or(0.0, f64::from))
                    .sum::<f64>()
                    / weight
            }
        }
        ExposureMapping::Custom(_) => {
            return Err(StatsError::Backend(
                "custom exposure mappings require a caller registry".into(),
            ));
        }
    })
}

/// The number of `edges` whose source is treated under `assignment`.
fn treated_neighbors(assignment: &[bool], edges: &[(usize, f64)]) -> usize {
    edges.iter().filter(|&&(source, _)| assignment.get(source).copied().unwrap_or(false)).count()
}

/// Default maximum logical operations for one exposure-probability procedure. This is the
/// same total-work policy used by bounded procedure simulation; it does not alter draws.
pub const EXPOSURE_PROBABILITY_MAX_WORK: u64 =
    antecedent_core::ExecutionContext::DEFAULT_EXPOSURE_PROBABILITY_WORK_LIMIT;

/// Admit the combined work of `levels` exposure-probability computations before any draw.
/// Arithmetic overflow is a refusal; callers may quote against a tighter limit.
pub fn admit_exposure_probability_work(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    draws: u32,
    levels: u64,
    limit: u64,
) -> Result<(), StatsError> {
    let edges =
        incoming.iter().try_fold(0_u64, |sum, row| sum.checked_add(u64::try_from(row.len()).ok()?));
    let edges = edges.ok_or(StatsError::WorkLimit {
        message: "exposure probability computation",
        required_work: u64::MAX,
        limit_work: limit,
    })?;
    admit_exposure_probability_work_for_shape(design, incoming.len(), edges, draws, levels, limit)
}

/// Quote exposure work from a network shape without allocating adjacency buffers.
pub fn admit_exposure_probability_work_for_shape(
    design: &AssignmentDesign,
    units: usize,
    edges: u64,
    draws: u32,
    levels: u64,
    limit: u64,
) -> Result<(), StatsError> {
    let n = u64::try_from(units).unwrap_or(u64::MAX);
    let log_n = u64::from(64 - n.max(1).leading_zeros());
    // Cluster quoting itself sorts an n-element copy. Refuse before that sort if
    // even the quote's setup alone cannot fit the requested work ceiling.
    let setup = if matches!(design, AssignmentDesign::ClusterRandomization { .. }) {
        n.checked_mul(log_n).and_then(|v| v.checked_mul(3)).and_then(|v| v.checked_mul(levels))
    } else {
        Some(0)
    };
    if setup.is_none_or(|setup| setup > limit) {
        return Err(StatsError::WorkLimit {
            message: "exposure probability computation",
            required_work: setup.unwrap_or(u64::MAX),
            limit_work: limit,
        });
    }
    // The exact law is computed only when it costs no more than this level budget (see
    // `exposure_probabilities`), so the quote bounds either computation.
    let work = level_work_budget(design, units, edges, draws)?
        .and_then(|per| per.checked_mul(levels))
        .and_then(|work| work.checked_add(setup?));
    match work {
        Some(required_work) if required_work <= limit => Ok(()),
        required => Err(StatsError::WorkLimit {
            message: "exposure probability computation",
            required_work: required.unwrap_or(u64::MAX),
            limit_work: limit,
        }),
    }
}

/// Logical work admitted for one level's probabilities: `draws` assignments, or every
/// assignment of a design of at most twenty units or clusters, each sampled (selection keys
/// can take O(n log n), quoted for every design so the quote stays an upper bound) and mapped
/// to exposures over every edge. `None` on overflow.
fn level_work_budget(
    design: &AssignmentDesign,
    units: usize,
    edges: u64,
    draws: u32,
) -> Result<Option<u64>, StatsError> {
    let support = match design {
        AssignmentDesign::ClusterRandomization { clusters, .. } => {
            if clusters.len() != units {
                return Err(StatsError::Backend("invalid cluster assignment design".into()));
            }
            let mut ids = clusters.to_vec();
            ids.sort_unstable();
            ids.dedup();
            ids.len()
        }
        _ => units,
    };
    let iterations = if support <= 20 { 1_u64 << support } else { u64::from(draws) };
    let n = u64::try_from(units).unwrap_or(u64::MAX);
    let log_n = u64::from(64 - n.max(1).leading_zeros());
    Ok(n.checked_mul(log_n + 4)
        .and_then(|x| x.checked_add(edges.checked_mul(2)?))
        .and_then(|per| per.max(1).checked_mul(iterations)))
}

/// How one level's exposure probabilities will be computed on a network.
struct LevelPlan {
    /// Logical work of the computation that will run; `None` on overflow.
    work: Option<u64>,
    /// The largest neighbourhood law's state bound when the exact law runs.
    exact_states: Option<u64>,
}

/// The computation [`exposure_probabilities`] runs for one level: the exact neighbourhood law
/// when one exists within [`exact::STATE_CAP`] states and costs no more than the Monte Carlo
/// budget, otherwise `draws` Monte Carlo assignments. Inputs the computation would refuse are
/// planned at the Monte Carlo budget; the computation refuses them after admission.
fn level_plan(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    draws: u32,
) -> LevelPlan {
    let units = incoming.len();
    let n = u64::try_from(units).unwrap_or(u64::MAX);
    let log_n = u64::from(64 - n.max(1).leading_zeros());
    let edges: u64 = incoming
        .iter()
        .map(|row| u64::try_from(row.len()).unwrap_or(u64::MAX))
        .fold(0, u64::saturating_add);
    // A cluster design sorts its cluster ids once.
    let setup = if matches!(design, AssignmentDesign::ClusterRandomization { .. }) {
        n.saturating_mul(log_n).saturating_mul(3)
    } else {
        0
    };
    let monte_carlo = level_work_budget(design, units, edges, draws).ok().flatten();
    let computable = !matches!(
        design,
        AssignmentDesign::TwoStageSaturation { .. } | AssignmentDesign::ObservedExposure { .. }
    ) && validate_design(design, units).is_ok()
        && validate_exposure_inputs(units, incoming, mapping).is_ok();
    if computable
        && let Ok(Some((largest, exact_work))) = exact::exact_law_cost(design, incoming, mapping)
        && monte_carlo.is_some_and(|budget| exact_work <= budget)
    {
        return LevelPlan { work: exact_work.checked_add(setup), exact_states: Some(largest) };
    }
    LevelPlan { work: monte_carlo.and_then(|work| work.checked_add(setup)), exact_states: None }
}

/// The logical work of one level's exposure probabilities on this network, as
/// [`exposure_probabilities`] will compute them with `draws` Monte Carlo draws, and whether that
/// computation is the exact neighbourhood law. Overflow reads as `u64::MAX`.
#[must_use]
pub fn exposure_probability_level_work(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    draws: u32,
) -> (u64, bool) {
    let plan = level_plan(design, incoming, mapping, draws);
    (plan.work.unwrap_or(u64::MAX), plan.exact_states.is_some())
}

/// Admit `levels` computations of `level_work` each plus `extra` work against `limit`.
///
/// # Errors
///
/// [`StatsError::WorkLimit`] when the total overflows or exceeds `limit`.
pub fn admit_exposure_level_work(
    level_work: u64,
    levels: u64,
    extra: u64,
    limit: u64,
) -> Result<(), StatsError> {
    match level_work.checked_mul(levels).and_then(|work| work.checked_add(extra)) {
        Some(required_work) if required_work <= limit => Ok(()),
        required => Err(StatsError::WorkLimit {
            message: "exposure probability computation",
            required_work: required.unwrap_or(u64::MAX),
            limit_work: limit,
        }),
    }
}

/// Compute exposure probabilities from their exact law, or by Monte Carlo where the exact law
/// is out of reach.
///
/// A unit's exposure reads only its own assignment and its incoming sources' assignments, so
/// its exact probability is a sum over its neighbourhood's assignments: a Poisson-binomial
/// convolution under independent Bernoulli assignment and a hypergeometric one over the touched
/// units or clusters under complete or cluster randomization (see the `exact` module). Counts
/// and fractions always have an exact law of at most a quadratic number of states in the
/// degree. Monte Carlo remains for real edge weights whose neighbour total is a subset sum of
/// more than `2^20` distinct values, and for a network so dense that the exact law would cost
/// more than the work admitted for the level (`monte_carlo_draws` assignments, or every
/// assignment of a design of at most twenty units or clusters).
pub fn exposure_probabilities(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    level: ExposureLevel,
    monte_carlo_draws: u32,
    seed: u64,
) -> Result<ExposureProbabilities, StatsError> {
    if !antecedent_core::numerical_admission::has_context() {
        let ctx = antecedent_core::ExecutionContext::production_default(seed)
            .with_memory_limit(Some(2 * 1024 * 1024 * 1024));
        return antecedent_core::numerical_admission::with_context(&ctx, || {
            exposure_probabilities(design, incoming, mapping, level, monte_carlo_draws, seed)
        });
    }
    if matches!(
        design,
        AssignmentDesign::TwoStageSaturation { .. } | AssignmentDesign::ObservedExposure { .. }
    ) {
        return Err(StatsError::Backend(
            "two-stage saturation uses the exact saturation estimator, not generic assignment enumeration".into(),
        ));
    }
    check_exposure_cancelled()?;
    let n = incoming.len();
    // Peak local buffers: assignment, levels, counts/probabilities, and sampler
    // tables. The caller owns the network itself. Keep the lease through the run.
    let bytes =
        u64::try_from(n).ok().and_then(|n| n.checked_mul(96)).ok_or(StatsError::ResourceLimit {
            message: "exposure probability workspace",
            required_bytes: u64::MAX,
            limit_bytes: 0,
        })?;
    let _lease = acquire_workspace(bytes)?;
    validate_design(design, n)?;
    validate_exposure_inputs(n, incoming, mapping)?;
    // Admit the computation that will run: the exact law where it is chosen, otherwise the
    // Monte Carlo draws.
    let plan = level_plan(design, incoming, mapping, monte_carlo_draws);
    admit_exposure_level_work(
        plan.work.unwrap_or(u64::MAX),
        1,
        0,
        antecedent_core::numerical_admission::exposure_probability_work_limit(),
    )?;
    if let Some(largest_law) = plan.exact_states {
        // The largest neighbourhood law is held while one unit is computed.
        let _law_lease = acquire_workspace(largest_law.saturating_mul(exact::STATE_BYTES))?;
        if let Some(probabilities) =
            exact::exact_exposure_probabilities(design, incoming, mapping, level)?
        {
            return Ok(ExposureProbabilities {
                probabilities,
                method: ExposureProbabilityMethod::Exact,
            });
        }
    }
    monte_carlo_exposure_probabilities(design, incoming, mapping, level, monte_carlo_draws, seed)
}

/// Monte Carlo exposure probabilities from `monte_carlo_draws` seeded assignments; the inputs
/// must be validated.
fn monte_carlo_exposure_probabilities(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    level: ExposureLevel,
    monte_carlo_draws: u32,
    seed: u64,
) -> Result<ExposureProbabilities, StatsError> {
    let n = incoming.len();
    if monte_carlo_draws == 0 {
        return Err(StatsError::Backend("Monte Carlo exposure draws must be positive".into()));
    }
    let mut rng = CausalRng::from_seed(seed);
    let mut counts = vec![0_u32; n];
    let mut sampler = AssignmentSampler::new(design, n)?;
    let mut assignment = vec![false; n];
    for _ in 0..monte_carlo_draws {
        check_exposure_cancelled()?;
        sampler.sample_into(design, &mut assignment, &mut rng)?;
        count_level_into(&assignment, incoming, mapping, level, &mut counts)?;
    }
    Ok(ExposureProbabilities {
        probabilities: counts
            .into_iter()
            .map(|count| f64::from(count) / f64::from(monte_carlo_draws))
            .collect(),
        method: ExposureProbabilityMethod::MonteCarlo { draws: monte_carlo_draws, seed },
    })
}

/// Lease `bytes` of exposure-probability workspace from the ambient admission context.
fn acquire_workspace(
    bytes: u64,
) -> Result<Option<antecedent_core::execution::AdmissionLease>, StatsError> {
    Ok(match antecedent_core::numerical_admission::acquire(bytes) {
        Some(Ok(lease)) => Some(lease),
        Some(Err(antecedent_core::execution::AdmissionError::Cancelled)) => {
            return Err(StatsError::Cancelled);
        }
        Some(Err(antecedent_core::execution::AdmissionError::ExceedsRemainder {
            remaining_bytes,
            ..
        })) => {
            return Err(StatsError::ResourceLimit {
                message: "exposure probability workspace",
                required_bytes: bytes,
                limit_bytes: remaining_bytes,
            });
        }
        Some(Err(_)) => {
            return Err(StatsError::ResourceLimit {
                message: "exposure probability workspace",
                required_bytes: bytes,
                limit_bytes: 0,
            });
        }
        None => None,
    })
}

/// Compute one probability level with the caller's memory, work and cancellation policy.
/// The requested number of Monte Carlo draws is used in full or the operation is refused.
pub fn exposure_probabilities_with_context(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    level: ExposureLevel,
    monte_carlo_draws: u32,
    seed: u64,
    ctx: &antecedent_core::ExecutionContext,
) -> Result<ExposureProbabilities, StatsError> {
    antecedent_core::numerical_admission::with_context(ctx, || {
        exposure_probabilities(design, incoming, mapping, level, monte_carlo_draws, seed)
    })
}

/// Estimate an exposure-specific mean with HT and Hájek weights.
///
/// Horvitz–Thompson averages over the full unit population (`/n`). Every unit must have
/// strictly positive exposure probability for the requested level: a zero probability means
/// that unit can never realize the exposure, so its potential outcome is undefined and
/// folding it into `/n` would silently attenuate the mean toward zero.
pub fn randomization_mean(
    outcomes: &[f64],
    observed: &[ExposureLevel],
    probabilities: &[f64],
    level: ExposureLevel,
) -> Result<RandomizationMean, StatsError> {
    let n = outcomes.len();
    if n == 0 || observed.len() != n || probabilities.len() != n {
        return Err(StatsError::Backend("outcome/exposure/probability length mismatch".into()));
    }
    let mut weighted_sum = 0.0;
    let mut weight_sum = 0.0;
    let mut diagonal_upper_terms = 0.0;
    let mut exposed_units = 0;
    for i in 0..n {
        if !outcomes[i].is_finite() || !probabilities[i].is_finite() {
            return Err(StatsError::Coded {
                code: antecedent_core::reason_code!("invalid_argument"),
                detail: antecedent_core::reason_details::interference_exposure::NON_FINITE_INPUT,
                explanation: "non-finite outcome or exposure probability",
            });
        }
        // Population HT for an exposure-specific mean is only defined when every unit can
        // realize the exposure. Checking only observed exposures would let πᵢ=0 units dilute
        // the `/n` average with no contribution and no error.
        if probabilities[i] <= 0.0 {
            return Err(StatsError::Coded {
                code: antecedent_core::reason_code!("positivity_violated"),
                detail: antecedent_core::reason_details::interference_exposure::ZERO_EXPOSURE_PROBABILITY,
                explanation: "exposure positivity violation: every unit needs strictly positive probability for the requested exposure",
 });
        }
        if same_exposure(observed[i], level) {
            let weighted = outcomes[i] / probabilities[i];
            weighted_sum += weighted;
            weight_sum += 1.0 / probabilities[i];
            diagonal_upper_terms +=
                (1.0 - probabilities[i]) * outcomes[i].powi(2) / probabilities[i].powi(2);
            exposed_units += 1;
        }
    }
    if exposed_units == 0 || weight_sum == 0.0 {
        return Err(StatsError::Coded {
            code: antecedent_core::reason_code!("invalid_argument"),
            detail: antecedent_core::reason_details::interference_exposure::EXPOSURE_ABSENT,
            explanation: "requested exposure is absent from observed data",
        });
    }
    let ht = weighted_sum / n as f64;
    // Young's inequality bounds every unknown covariance by the corresponding diagonal
    // variances. Summing those pair bounds yields `sum_i Var(X_i) / n` for the mean; the term
    // below is its unbiased HT estimate. This is intentionally conservative and can be loose.
    let variance = diagonal_upper_terms / n as f64;
    Ok(RandomizationMean {
        horvitz_thompson: ht,
        hajek: weighted_sum / weight_sum,
        conservative_variance: variance,
        exposed_units,
    })
}

/// Estimate a `to - from` exposure contrast.
#[must_use]
pub fn randomization_contrast(
    from: RandomizationMean,
    to: RandomizationMean,
) -> RandomizationContrast {
    RandomizationContrast {
        horvitz_thompson: to.horvitz_thompson - from.horvitz_thompson,
        hajek: to.hajek - from.hajek,
        conservative_variance: 2.0 * (from.conservative_variance + to.conservative_variance),
    }
}

/// True when two [`ExposureLevel`] values name the same level.
///
/// This shares [`EXPOSURE_LEVEL_TOLERANCE`] with `InterferenceQuery::validate`, which rejects a
/// `from`/`to` pair this close together before it ever reaches this matcher. If the two
/// tolerances ever diverged, a pair validation calls "distinct" could still collapse onto the
/// same unit set here and produce a zero contrast with no warning.
fn same_exposure(a: ExposureLevel, b: ExposureLevel) -> bool {
    (a.own - b.own).abs() <= EXPOSURE_LEVEL_TOLERANCE
        && (a.neighbors - b.neighbors).abs() <= EXPOSURE_LEVEL_TOLERANCE
}

fn validate_design(design: &AssignmentDesign, n: usize) -> Result<(), StatsError> {
    match design {
        AssignmentDesign::Bernoulli { probabilities }
            if (probabilities.len() != 1 && probabilities.len() != n)
                || probabilities.iter().any(|p| !p.is_finite() || *p <= 0.0 || *p >= 1.0) =>
        {
            Err(StatsError::Backend(
                "Bernoulli design needs one probability or one per unit".into(),
            ))
        }
        AssignmentDesign::CompleteRandomization { treated } if *treated == 0 || *treated > n => {
            Err(StatsError::Backend("treated count must lie in 1..=n".into()))
        }
        AssignmentDesign::ClusterRandomization { clusters, treated_clusters } => {
            let mut ids = clusters.to_vec();
            ids.sort_unstable();
            ids.dedup();
            if clusters.len() != n
                || clusters.is_empty()
                || *treated_clusters == 0
                || *treated_clusters > ids.len()
            {
                Err(StatsError::Backend("invalid cluster assignment design".into()))
            } else {
                Ok(())
            }
        }
        AssignmentDesign::TwoStageSaturation { .. } => {
            Err(StatsError::Backend("use the exact two-stage saturation estimator".into()))
        }
        AssignmentDesign::ObservedExposure { .. } => {
            Err(StatsError::Backend("use the supplied-propensity observational estimator".into()))
        }
        _ => Ok(()),
    }
}

fn check_exposure_cancelled() -> Result<(), StatsError> {
    if antecedent_core::numerical_admission::is_cancelled() {
        return Err(StatsError::Cancelled);
    }
    Ok(())
}

/// Every assignment of the design with its probability mass: the whole-design enumeration the
/// exact neighbourhood law is tested against.
#[cfg(test)]
fn enumerate_assignments(
    design: &AssignmentDesign,
    n: usize,
    mut visit: impl FnMut(&[bool], f64) -> Result<(), StatsError>,
) -> Result<(), StatsError> {
    let mut assignment = vec![false; n];
    match design {
        AssignmentDesign::Bernoulli { probabilities } => {
            for mask in 0..(1_u64 << n) {
                check_exposure_cancelled()?;
                let mut p = 1.0;
                for i in 0..n {
                    assignment[i] = mask & (1_u64 << i) != 0;
                    let pi = probabilities[if probabilities.len() == 1 { 0 } else { i }];
                    p *= if assignment[i] { pi } else { 1.0 - pi };
                }
                visit(&assignment, p)?;
            }
        }
        AssignmentDesign::CompleteRandomization { treated } => {
            for mask in 0..(1_u64 << n) {
                check_exposure_cancelled()?;
                if mask.count_ones() as usize == *treated {
                    for (i, treated) in assignment.iter_mut().enumerate() {
                        *treated = mask & (1_u64 << i) != 0;
                    }
                    visit(&assignment, 1.0)?;
                }
            }
        }
        AssignmentDesign::ClusterRandomization { clusters, treated_clusters } => {
            let mut ids = clusters.to_vec();
            ids.sort_unstable();
            ids.dedup();
            let positions = clusters
                .iter()
                .map(|id| {
                    ids.binary_search(id).map_err(|_| {
                        StatsError::Backend(
                            "cluster id missing from the sorted cluster table".into(),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            for mask in 0..(1_u64 << ids.len()) {
                check_exposure_cancelled()?;
                if mask.count_ones() as usize == *treated_clusters {
                    for (treated, &position) in assignment.iter_mut().zip(&positions) {
                        *treated = mask & (1_u64 << position) != 0;
                    }
                    visit(&assignment, 1.0)?;
                }
            }
        }
        AssignmentDesign::TwoStageSaturation { .. } => {
            return Err(StatsError::Backend("use the exact two-stage saturation estimator".into()));
        }
        AssignmentDesign::ObservedExposure { .. } => {
            return Err(StatsError::Backend(
                "use the supplied-propensity observational estimator".into(),
            ));
        }
    }
    Ok(())
}

/// Reusable per-design scratch for repeated assignment draws.
///
/// Hoists the work that is invariant across Monte Carlo draws — the sorted
/// cluster-id table and each unit's cluster position — and reuses the key and
/// membership buffers, so a draw is O(n) (plus O(k) selection) with no
/// per-draw heap allocation. Draws consume the RNG stream in exactly the same
/// order as the historical one-shot sampler, so results are bit-identical.
struct AssignmentSampler {
    /// Sorted, deduplicated cluster ids (cluster designs only).
    cluster_ids: Vec<u32>,
    /// Each unit's position in `cluster_ids` (cluster designs only).
    unit_cluster_pos: Vec<usize>,
    /// Selection keys, reused across draws.
    keys: Vec<(u64, usize)>,
    /// Chosen-cluster membership by `cluster_ids` position, reused across draws.
    chosen: Vec<bool>,
}

impl AssignmentSampler {
    fn new(design: &AssignmentDesign, n: usize) -> Result<Self, StatsError> {
        let (cluster_ids, unit_cluster_pos) = match design {
            AssignmentDesign::ClusterRandomization { clusters, .. } => {
                let mut ids = clusters.to_vec();
                ids.sort_unstable();
                ids.dedup();
                let pos = clusters
                    .iter()
                    .map(|id| {
                        ids.binary_search(id).map_err(|_| {
                            StatsError::Backend(
                                "cluster id missing from the sorted cluster table".into(),
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, StatsError>>()?;
                (ids, pos)
            }
            _ => (Vec::new(), Vec::new()),
        };
        let key_capacity = match design {
            AssignmentDesign::CompleteRandomization { .. } => n,
            AssignmentDesign::ClusterRandomization { .. } => cluster_ids.len(),
            AssignmentDesign::Bernoulli { .. }
            | AssignmentDesign::TwoStageSaturation { .. }
            | AssignmentDesign::ObservedExposure { .. } => 0,
        };
        let chosen = vec![false; cluster_ids.len()];
        Ok(Self { cluster_ids, unit_cluster_pos, keys: Vec::with_capacity(key_capacity), chosen })
    }

    fn sample_into(
        &mut self,
        design: &AssignmentDesign,
        out: &mut [bool],
        rng: &mut CausalRng,
    ) -> Result<(), StatsError> {
        let n = out.len();
        match design {
            AssignmentDesign::Bernoulli { probabilities } => {
                for (i, slot) in out.iter_mut().enumerate() {
                    let p = probabilities[if probabilities.len() == 1 { 0 } else { i }];
                    *slot = rng.next_f64() < p;
                }
            }
            AssignmentDesign::CompleteRandomization { treated } => {
                self.keys.clear();
                self.keys.extend((0..n).map(|i| (rng.next_u64(), i)));
                if *treated > 0 && *treated < n {
                    // Partial selection: the treated set is the `treated` smallest
                    // keys, identical to a full sort's prefix.
                    self.keys.select_nth_unstable(*treated - 1);
                }
                out.fill(false);
                for &(_, i) in self.keys.iter().take(*treated) {
                    out[i] = true;
                }
            }
            AssignmentDesign::ClusterRandomization { treated_clusters, .. } => {
                let k = self.cluster_ids.len();
                self.keys.clear();
                self.keys.extend((0..k).map(|pos| (rng.next_u64(), pos)));
                if *treated_clusters > 0 && *treated_clusters < k {
                    self.keys.select_nth_unstable(*treated_clusters - 1);
                }
                self.chosen.fill(false);
                for &(_, pos) in self.keys.iter().take(*treated_clusters) {
                    self.chosen[pos] = true;
                }
                for (slot, &pos) in out.iter_mut().zip(&self.unit_cluster_pos) {
                    *slot = self.chosen[pos];
                }
            }
            AssignmentDesign::TwoStageSaturation { .. } => {
                return Err(StatsError::Backend(
                    "use the exact two-stage saturation estimator".into(),
                ));
            }
            AssignmentDesign::ObservedExposure { .. } => {
                return Err(StatsError::Backend(
                    "use the supplied-propensity observational estimator".into(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn combined_work_quote_refuses_tight_budget_and_overflow() {
        let incoming = vec![vec![]; 21];
        let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
        let one = 21 * (5 + 4) * 100;
        assert!(admit_exposure_probability_work(&design, &incoming, 100, 2, one * 2).is_ok());
        assert!(matches!(
            admit_exposure_probability_work(&design, &incoming, 100, 2, one * 2 - 1),
            Err(StatsError::WorkLimit { .. })
        ));
        assert!(matches!(
            admit_exposure_probability_work(&design, &incoming, 100, u64::MAX, u64::MAX),
            Err(StatsError::WorkLimit { required_work: u64::MAX, .. })
        ));
    }

    #[test]
    fn probability_workspace_is_admitted_before_the_exact_law() {
        let incoming = vec![vec![]; 21];
        let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
        let ctx = antecedent_core::ExecutionContext::for_tests(1).with_memory_limit(Some(1));
        let result = antecedent_core::numerical_admission::with_context(&ctx, || {
            exposure_probabilities(
                &design,
                &incoming,
                &ExposureMapping::OwnTreatment,
                ExposureLevel { own: 1.0, neighbors: 0.0 },
                100,
                7,
            )
        });
        assert!(matches!(result, Err(StatsError::ResourceLimit { .. })));
        // The unit buffers and one state of the exact law of a unit without neighbours.
        let ctx = antecedent_core::ExecutionContext::for_tests(1)
            .with_memory_limit(Some(21 * 96 + exact::STATE_BYTES));
        let result = antecedent_core::numerical_admission::with_context(&ctx, || {
            exposure_probabilities(
                &design,
                &incoming,
                &ExposureMapping::OwnTreatment,
                ExposureLevel { own: 1.0, neighbors: 0.0 },
                100,
                7,
            )
        })
        .unwrap();
        assert_eq!(result.method, ExposureProbabilityMethod::Exact);
        assert_eq!(result.probabilities, vec![0.5; 21]);
    }

    #[test]
    fn inherited_cancellation_stops_exact_and_monte_carlo_enumeration() {
        for n in [4, 21] {
            let incoming = vec![vec![]; n];
            let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
            let mut ctx = antecedent_core::ExecutionContext::for_tests(1);
            ctx.cancellation = antecedent_core::CancellationToken::cancel_after_checks(3);
            let result = antecedent_core::numerical_admission::with_context(&ctx, || {
                exposure_probabilities(
                    &design,
                    &incoming,
                    &ExposureMapping::OwnTreatment,
                    ExposureLevel { own: 1.0, neighbors: 0.0 },
                    100,
                    1,
                )
            });
            assert!(matches!(result, Err(StatsError::Cancelled)));
        }
    }

    #[test]
    fn empty_network_collapses_to_own_treatment() {
        let incoming = vec![vec![], vec![]];
        let z = [false, true];
        let levels = exposures(&z, &incoming, &ExposureMapping::NeighborFraction).unwrap();
        assert_eq!(
            levels,
            vec![
                ExposureLevel { own: 0.0, neighbors: 0.0 },
                ExposureLevel { own: 1.0, neighbors: 0.0 }
            ]
        );
    }

    #[test]
    fn exact_complete_and_cluster_assignments_reuse_scratch_without_changing_marginals() {
        let incoming = vec![vec![]; 4];
        let designs = [
            AssignmentDesign::CompleteRandomization { treated: 2 },
            AssignmentDesign::ClusterRandomization {
                clusters: Arc::from([9, 9, 3, 3]),
                treated_clusters: 1,
            },
        ];
        for design in &designs {
            let result = exposure_probabilities(
                design,
                &incoming,
                &ExposureMapping::OwnTreatment,
                ExposureLevel { own: 1.0, neighbors: 0.0 },
                1,
                0,
            )
            .unwrap();
            assert_eq!(result.method, ExposureProbabilityMethod::Exact);
            assert_eq!(result.probabilities, vec![0.5; 4]);
        }
    }

    #[test]
    fn exact_path_propagates_invalid_exposure_mapping_error() {
        // A negative edge weight makes every call to `exposures` fail. Before the fix this
        // error was swallowed by `if let Ok(...)`, and the caller instead saw a misleading
        // "assignment design has empty support" error that hid the real cause.
        let incoming = vec![vec![(0_usize, -1.0)], vec![]];
        let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
        let err = exposure_probabilities(
            &design,
            &incoming,
            &ExposureMapping::NeighborCount,
            ExposureLevel { own: 1.0, neighbors: 0.0 },
            10,
            7,
        )
        .unwrap_err();
        assert!(err.to_string().contains("invalid incoming network edge"));
    }

    #[test]
    fn seeded_monte_carlo_is_deterministic() {
        let incoming = vec![vec![]; 21];
        let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.4]) };
        let a = monte_carlo_exposure_probabilities(
            &design,
            &incoming,
            &ExposureMapping::OwnTreatment,
            ExposureLevel { own: 1.0, neighbors: 0.0 },
            500,
            91,
        )
        .unwrap();
        let b = monte_carlo_exposure_probabilities(
            &design,
            &incoming,
            &ExposureMapping::OwnTreatment,
            ExposureLevel { own: 1.0, neighbors: 0.0 },
            500,
            91,
        )
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn monte_carlo_sampler_reuse_is_bit_identical_to_one_shot_reference() {
        // The buffer-reusing `AssignmentSampler` must replay the historical
        // one-shot sampler exactly: same RNG consumption order, same chosen
        // sets, same assignment vectors — so published MC probabilities do not
        // move. The reference below is the historical per-draw implementation.
        fn reference_draw(design: &AssignmentDesign, n: usize, rng: &mut CausalRng) -> Vec<bool> {
            match design {
                AssignmentDesign::Bernoulli { probabilities } => (0..n)
                    .map(|i| {
                        rng.next_f64() < probabilities[if probabilities.len() == 1 { 0 } else { i }]
                    })
                    .collect(),
                AssignmentDesign::CompleteRandomization { treated } => {
                    let mut keys = (0..n).map(|i| (rng.next_u64(), i)).collect::<Vec<_>>();
                    keys.sort_unstable();
                    let mut assignment = vec![false; n];
                    for &(_, i) in keys.iter().take(*treated) {
                        assignment[i] = true;
                    }
                    assignment
                }
                AssignmentDesign::ClusterRandomization { clusters, treated_clusters } => {
                    let mut ids = clusters.to_vec();
                    ids.sort_unstable();
                    ids.dedup();
                    let mut keys = ids.iter().map(|&id| (rng.next_u64(), id)).collect::<Vec<_>>();
                    keys.sort_unstable();
                    let chosen =
                        keys.iter().take(*treated_clusters).map(|x| x.1).collect::<Vec<_>>();
                    clusters.iter().map(|id| chosen.contains(id)).collect()
                }
                AssignmentDesign::TwoStageSaturation { .. }
                | AssignmentDesign::ObservedExposure { .. } => {
                    unreachable!("reference sampler covers only the three MC-sampled designs")
                }
            }
        }

        let n = 60usize;
        let clusters: Arc<[u32]> = (0..n).map(|i| u32::try_from(i % 30).unwrap()).collect();
        let designs = [
            AssignmentDesign::Bernoulli { probabilities: Arc::from([0.3]) },
            AssignmentDesign::CompleteRandomization { treated: 25 },
            AssignmentDesign::ClusterRandomization { clusters, treated_clusters: 11 },
        ];
        for design in &designs {
            let mut rng_new = CausalRng::from_seed(4242);
            let mut rng_ref = CausalRng::from_seed(4242);
            let mut sampler = AssignmentSampler::new(design, n).unwrap();
            let mut assignment = vec![false; n];
            for draw in 0..50 {
                sampler.sample_into(design, &mut assignment, &mut rng_new).unwrap();
                let expected = reference_draw(design, n, &mut rng_ref);
                assert_eq!(assignment, expected, "design {design:?} draw {draw}");
            }
        }
    }

    #[test]
    fn ht_and_hajek_means_are_reported() {
        let observed = [
            ExposureLevel { own: 0.0, neighbors: 0.0 },
            ExposureLevel { own: 1.0, neighbors: 0.0 },
        ];
        let mean = randomization_mean(&[2.0, 4.0], &observed, &[0.5, 0.5], observed[1]).unwrap();
        assert!((mean.horvitz_thompson - 4.0).abs() < 1e-12);
        assert!((mean.hajek - 4.0).abs() < 1e-12);
    }

    #[test]
    fn ht_refuses_zero_probability_units_that_would_dilute_the_population_mean() {
        // Unit 0 can never realize the requested exposure (π=0). Including it in `/n`
        // would report HT = 2 instead of the undefined-population refusal.
        let observed = [
            ExposureLevel { own: 0.0, neighbors: 0.0 },
            ExposureLevel { own: 1.0, neighbors: 0.0 },
        ];
        let err = randomization_mean(&[2.0, 4.0], &observed, &[0.0, 0.5], observed[1]).unwrap_err();
        assert!(err.to_string().contains("positivity"));
    }

    /// Whole-design enumeration of the probability of `level` for every unit.
    fn enumerated(
        design: &AssignmentDesign,
        incoming: &[Vec<(usize, f64)>],
        mapping: &ExposureMapping,
        level: ExposureLevel,
    ) -> Vec<f64> {
        let n = incoming.len();
        let (mut sums, mut mass, mut levels) = (vec![0.0; n], 0.0, Vec::new());
        enumerate_assignments(design, n, |assignment, p| {
            exposures_into(assignment, incoming, mapping, &mut levels)?;
            for (i, actual) in levels.iter().enumerate() {
                if same_exposure(*actual, level) {
                    sums[i] += p;
                }
            }
            mass += p;
            Ok(())
        })
        .unwrap();
        sums.into_iter().map(|p| p / mass).collect()
    }

    /// A small irregular network: a self-loop, a repeated edge, a hub, an isolated unit and
    /// uneven weights.
    fn irregular_network(n: usize) -> Vec<Vec<(usize, f64)>> {
        let mut incoming = vec![Vec::new(); n];
        for i in 1..n - 1 {
            incoming[i].push((i - 1, 0.5 + 0.25 * (i % 3) as f64));
            incoming[i].push(((i * 3 + 1) % n, 1.0));
        }
        incoming[0].extend([(0, 1.0), (2, 2.0), (2, 2.0), (n - 2, 0.75)]);
        incoming[n / 2].extend((0..n).filter(|&j| j != n / 2).map(|j| (j, 1.0 + j as f64)));
        incoming
    }

    #[test]
    fn exact_neighbourhood_law_matches_whole_design_enumeration() {
        let n = 9;
        let incoming = irregular_network(n);
        let per_unit: Arc<[f64]> = (0..n).map(|i| 0.2 + 0.07 * i as f64).collect();
        let designs = [
            AssignmentDesign::Bernoulli { probabilities: Arc::from([0.35]) },
            AssignmentDesign::Bernoulli { probabilities: per_unit },
            AssignmentDesign::CompleteRandomization { treated: 4 },
            AssignmentDesign::ClusterRandomization {
                clusters: Arc::from([5, 5, 1, 1, 1, 8, 2, 2, 9]),
                treated_clusters: 2,
            },
        ];
        let mappings = [
            ExposureMapping::OwnTreatment,
            ExposureMapping::NeighborCount,
            ExposureMapping::NeighborFraction,
            ExposureMapping::WeightedNeighborExposure,
        ];
        let mut checked = 0;
        for design in &designs {
            for mapping in &mappings {
                // Every level some assignment realizes, plus one none does.
                let mut levels = vec![ExposureLevel { own: 1.0, neighbors: 0.123 }];
                enumerate_assignments(design, n, |assignment, _| {
                    for level in exposures(assignment, &incoming, mapping)? {
                        if !levels.iter().any(|known| same_exposure(*known, level)) {
                            levels.push(level);
                        }
                    }
                    Ok(())
                })
                .unwrap();
                for &level in &levels {
                    let exact =
                        exposure_probabilities(design, &incoming, mapping, level, 10_000, 3)
                            .unwrap();
                    assert_eq!(exact.method, ExposureProbabilityMethod::Exact);
                    let reference = enumerated(design, &incoming, mapping, level);
                    for (unit, (got, want)) in
                        exact.probabilities.iter().zip(&reference).enumerate()
                    {
                        assert!(
                            (got - want).abs() <= 1e-12,
                            "{design:?} {mapping:?} {level:?} unit {unit}: {got} vs {want}"
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 60, "{checked} levels checked");
    }

    #[test]
    fn exact_law_agrees_with_monte_carlo_within_its_error() {
        // A ring with chords: 200 units, beyond any whole-design enumeration.
        let n = 200;
        let incoming: Vec<Vec<(usize, f64)>> = (0..n)
            .map(|i| vec![((i + n - 1) % n, 1.0), ((i + 1) % n, 1.0), ((i * 7 + 3) % n, 2.0)])
            .collect();
        let clusters: Arc<[u32]> = (0..n).map(|i| u32::try_from(i / 4).unwrap()).collect();
        let designs = [
            AssignmentDesign::Bernoulli { probabilities: Arc::from([0.3]) },
            AssignmentDesign::CompleteRandomization { treated: 80 },
            AssignmentDesign::ClusterRandomization { clusters, treated_clusters: 20 },
        ];
        let draws = 20_000;
        for design in &designs {
            for (mapping, level) in [
                (ExposureMapping::NeighborCount, ExposureLevel { own: 0.0, neighbors: 1.0 }),
                (ExposureMapping::NeighborFraction, ExposureLevel { own: 1.0, neighbors: 1.0 }),
                (
                    ExposureMapping::WeightedNeighborExposure,
                    ExposureLevel { own: 1.0, neighbors: 0.5 },
                ),
            ] {
                let exact =
                    exposure_probabilities(design, &incoming, &mapping, level, draws, 5).unwrap();
                assert_eq!(exact.method, ExposureProbabilityMethod::Exact);
                let monte_carlo = monte_carlo_exposure_probabilities(
                    design, &incoming, &mapping, level, draws, 5,
                )
                .unwrap();
                for (unit, (p, estimate)) in
                    exact.probabilities.iter().zip(&monte_carlo.probabilities).enumerate()
                {
                    // Five Monte Carlo standard errors per unit, over 600 unit-levels.
                    let se = (p * (1.0 - p) / f64::from(draws)).sqrt();
                    assert!(
                        (p - estimate).abs() <= 5.0 * se + 1e-12,
                        "{design:?} {mapping:?} unit {unit}: exact {p} vs Monte Carlo {estimate}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_level_quote_is_the_exact_law_cost_where_the_law_is_exact() {
        // A ring of 800 units, each reading its two neighbours, under Bernoulli assignment.
        let n = 800;
        let ring: Vec<Vec<(usize, f64)>> =
            (0..n).map(|unit| vec![((unit + 1) % n, 1.0), ((unit + n - 1) % n, 1.0)]).collect();
        let bernoulli = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
        let (work, exact) = exposure_probability_level_work(
            &bernoulli,
            &ring,
            &ExposureMapping::NeighborCount,
            10_000,
        );
        let (_, exact_cost) =
            exact::exact_law_cost(&bernoulli, &ring, &ExposureMapping::NeighborCount)
                .unwrap()
                .unwrap();
        assert!(exact);
        assert_eq!(work, exact_cost);
        // Per unit: six state updates over at most three totals (two bits each), two grouped
        // edges of two bits each, and the unit's own probability.
        assert_eq!(work, 17 * n as u64);
        // Two-unit clusters, half of 400 treated; each unit reads its partner.
        let pairs: Vec<Vec<(usize, f64)>> = (0..n).map(|unit| vec![(unit ^ 1, 1.0)]).collect();
        let clusters = AssignmentDesign::ClusterRandomization {
            clusters: Arc::from(
                (0..n).map(|unit| u32::try_from(unit / 2).unwrap()).collect::<Vec<_>>(),
            ),
            treated_clusters: n / 4,
        };
        let (work, exact) = exposure_probability_level_work(
            &clusters,
            &pairs,
            &ExposureMapping::NeighborFraction,
            10_000,
        );
        let (_, exact_cost) =
            exact::exact_law_cost(&clusters, &pairs, &ExposureMapping::NeighborFraction)
                .unwrap()
                .unwrap();
        let log_n = u64::from(64 - (n as u64).leading_zeros());
        assert!(exact);
        // The exact law plus the one sort of the cluster ids.
        assert_eq!(work, exact_cost + 3 * n as u64 * log_n);
        // Both levels of both designs fit the default ceiling many times over.
        assert!(
            admit_exposure_level_work(work, 2, 0, EXPOSURE_PROBABILITY_MAX_WORK).is_ok()
                && admit_exposure_level_work(17 * n as u64, 2, 0, EXPOSURE_PROBABILITY_MAX_WORK)
                    .is_ok()
        );
    }

    #[test]
    fn a_real_weighted_subset_sum_beyond_the_state_cap_is_left_to_monte_carlo() {
        // Unit 0 reads 21 sources of distinct weights: 2^21 distinct neighbour totals.
        let n = 22;
        let mut incoming = vec![Vec::new(); n];
        incoming[0] = (1..n).map(|j| (j, 1.0 + 1.0 / j as f64)).collect();
        let design = AssignmentDesign::Bernoulli { probabilities: Arc::from([0.5]) };
        let level = ExposureLevel { own: 1.0, neighbors: 0.0 };
        let weighted = exposure_probabilities(
            &design,
            &incoming,
            &ExposureMapping::WeightedNeighborExposure,
            level,
            100,
            9,
        )
        .unwrap();
        assert_eq!(weighted.method, ExposureProbabilityMethod::MonteCarlo { draws: 100, seed: 9 });
        // The same neighbourhood counted has 22 totals and an exact law.
        let counted = exposure_probabilities(
            &design,
            &incoming,
            &ExposureMapping::NeighborCount,
            level,
            100,
            9,
        )
        .unwrap();
        assert_eq!(counted.method, ExposureProbabilityMethod::Exact);
        assert!((counted.probabilities[0] - 0.5_f64.powi(22)).abs() < 1e-18);
    }
}
