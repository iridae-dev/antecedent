//! Exact exposure probabilities from each unit's own neighbourhood.
//!
//! A unit's exposure under a built-in mapping reads only its own assignment and the
//! assignments of its incoming sources, so its probability is a sum over the assignments of
//! that neighbourhood, never over the whole design. Two properties decide the law:
//!
//! * **The design's block law.** Every design assigns treatment to blocks: a unit under
//!   independent Bernoulli or complete randomization, a cluster under cluster randomization.
//!   Bernoulli blocks are independent, each with its own probability. Complete and cluster
//!   randomization treat exactly `t` of `K` blocks uniformly, so the blocks are exchangeable:
//!   the probability of a configuration of the blocks a neighbourhood touches depends only on
//!   how many of them are treated (a hypergeometric law over the touched blocks).
//! * **The mapping's edge contribution.** Every built-in mapping is the unit's own treatment
//!   and a summary of a neighbour total, the sum over incoming edges of a per-edge
//!   contribution times the source's treatment: one for a count or fraction, the edge weight
//!   for a weighted mean. The edges from one block add up to that block's value; the edges
//!   from the unit's own block are fixed by its own treatment.
//!
//! The law of the neighbour total is then a convolution over the other touched blocks: a
//! Poisson-binomial for independent blocks and a multivariate hypergeometric for exchangeable
//! ones. Integral block values (counts and fractions) keep the support at most one more than
//! the degree. Real edge weights make the total a subset sum whose support can reach
//! `2^blocks` distinct values; that law has no closed form, and a neighbourhood whose exact
//! law exceeds [`STATE_CAP`] states is left to Monte Carlo by the caller.

// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use antecedent_core::{AssignmentDesign, ExposureLevel, ExposureMapping};

use crate::StatsError;

/// Most distinct neighbour totals one unit's exact law may hold. Every network of at most
/// twenty units stays below it whatever its weights, so no design the whole-design
/// enumeration covered loses its exact probabilities.
pub(super) const STATE_CAP: u64 = 1 << 20;

/// Bytes one state of the exact law occupies in its ordered map, with node overhead.
pub(super) const STATE_BYTES: u64 = 64;

/// How a design assigns treatment to the blocks a neighbourhood reads.
enum BlockLaw<'a> {
    /// Independent blocks (units); the scalar or per-unit Bernoulli probabilities.
    Independent(&'a [f64]),
    /// Exactly `treated` of `blocks` blocks treated, every subset equally likely.
    Exchangeable { blocks: usize, treated: usize },
}

impl BlockLaw<'_> {
    fn probability(&self, block: usize) -> f64 {
        match self {
            Self::Independent(probabilities) => {
                probabilities[if probabilities.len() == 1 { 0 } else { block }]
            }
            Self::Exchangeable { blocks, treated } => *treated as f64 / *blocks as f64,
        }
    }
}

/// The blocks of a design: each unit's block and the law of the blocks.
struct Blocks<'a> {
    block_of: Vec<usize>,
    law: BlockLaw<'a>,
}

fn blocks(design: &AssignmentDesign, n: usize) -> Result<Blocks<'_>, StatsError> {
    match design {
        AssignmentDesign::Bernoulli { probabilities } => {
            Ok(Blocks { block_of: (0..n).collect(), law: BlockLaw::Independent(probabilities) })
        }
        AssignmentDesign::CompleteRandomization { treated } => Ok(Blocks {
            block_of: (0..n).collect(),
            law: BlockLaw::Exchangeable { blocks: n, treated: *treated },
        }),
        AssignmentDesign::ClusterRandomization { clusters, treated_clusters } => {
            let mut ids = clusters.to_vec();
            ids.sort_unstable();
            ids.dedup();
            let block_of = clusters
                .iter()
                .map(|id| {
                    ids.binary_search(id).map_err(|_| {
                        StatsError::Backend(
                            "cluster id missing from the sorted cluster table".into(),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Blocks {
                block_of,
                law: BlockLaw::Exchangeable { blocks: ids.len(), treated: *treated_clusters },
            })
        }
        AssignmentDesign::TwoStageSaturation { .. } => {
            Err(StatsError::Backend("use the exact two-stage saturation estimator".into()))
        }
        AssignmentDesign::ObservedExposure { .. } => {
            Err(StatsError::Backend("use the supplied-propensity observational estimator".into()))
        }
    }
}

/// What one incoming edge of weight `weight` adds to the neighbour total.
fn edge_contribution(mapping: &ExposureMapping, weight: f64) -> f64 {
    match mapping {
        ExposureMapping::WeightedNeighborExposure => weight,
        _ => 1.0,
    }
}

/// The mapping's neighbour summary of a neighbour total, as the observed exposure computes it.
fn neighbour_summary(mapping: &ExposureMapping, total: f64, edges: &[(usize, f64)]) -> f64 {
    match mapping {
        ExposureMapping::NeighborCount => total,
        ExposureMapping::NeighborFraction => {
            if edges.is_empty() {
                0.0
            } else {
                total / edges.len() as f64
            }
        }
        ExposureMapping::WeightedNeighborExposure => {
            let weight: f64 = edges.iter().map(|edge| edge.1).sum();
            if weight == 0.0 { 0.0 } else { total / weight }
        }
        ExposureMapping::OwnTreatment | ExposureMapping::Custom(_) => 0.0,
    }
}

/// One unit's neighbourhood: the value of its own block, and the other touched blocks grouped
/// by value (value, blocks of that value, in block order).
struct Neighbourhood {
    own_value: f64,
    others: Vec<(f64, Vec<usize>)>,
}

impl Neighbourhood {
    fn new(
        unit: usize,
        edges: &[(usize, f64)],
        blocks: &Blocks<'_>,
        mapping: &ExposureMapping,
    ) -> Self {
        let own_block = blocks.block_of[unit];
        // For unweighted edges into distinct other blocks, there is
        // exactly one value group. Keep block order for Bernoulli sums.
        if !edges.is_empty() && !matches!(mapping, ExposureMapping::WeightedNeighborExposure) {
            let mut members: Vec<_> =
                edges.iter().map(|&(source, _)| blocks.block_of[source]).collect();
            members.sort_unstable();
            if members.binary_search(&own_block).is_err()
                && members.windows(2).all(|pair| pair[0] != pair[1])
            {
                return Self { own_value: 0.0, others: vec![(1.0, members)] };
            }
        }
        let mut own_value = 0.0;
        // Per-block values, summed in edge order within each block.
        let mut by_block: BTreeMap<usize, f64> = BTreeMap::new();
        for &(source, weight) in edges {
            let block = blocks.block_of[source];
            let contribution = edge_contribution(mapping, weight);
            if block == own_block {
                own_value += contribution;
            } else {
                *by_block.entry(block).or_insert(0.0) += contribution;
            }
        }
        let mut by_value: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (block, value) in by_block {
            by_value.entry(value.to_bits()).or_default().push(block);
        }
        let others =
            by_value.into_iter().map(|(bits, members)| (f64::from_bits(bits), members)).collect();
        Self { own_value, others }
    }

    /// Touched blocks other than the unit's own.
    fn other_blocks(&self) -> usize {
        self.others.iter().map(|(_, members)| members.len()).sum()
    }

    /// Whether every block value is a non-negative integer: a count or a fraction.
    fn integral(&self) -> bool {
        self.others.iter().all(|(value, _)| value.fract() == 0.0 && *value >= 0.0)
    }

    /// The number of distinct integer totals plus one, for integral values.
    fn integer_totals(&self) -> u64 {
        let total = self.others.iter().fold(0_u64, |sum, (value, members)| {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "an integral non-negative block value below 2^53"
            )]
            let value = *value as u64;
            sum.saturating_add(value.saturating_mul(members.len() as u64))
        });
        total.saturating_add(1)
    }

    /// An upper bound on the states of the exact law after the value groups processed so far,
    /// given the product of their `(size + 1)` (every split of treated blocks over them).
    fn states_after(&self, combinations: u64, exchangeable: bool) -> u64 {
        if !self.integral() {
            return combinations;
        }
        let by_total = if exchangeable {
            self.integer_totals()
                .saturating_mul(u64::try_from(self.other_blocks()).unwrap_or(u64::MAX) + 1)
        } else {
            self.integer_totals()
        };
        combinations.min(by_total)
    }

    /// An upper bound on the states of the exact law: every count of treated blocks per value
    /// group; integral values also bound it by the integer totals (and, for exchangeable
    /// blocks, the treated-block counts).
    fn state_bound(&self, exchangeable: bool) -> u64 {
        let combinations = self.others.iter().fold(1_u64, |product, (_, members)| {
            product.saturating_mul(u64::try_from(members.len()).unwrap_or(u64::MAX) + 1)
        });
        self.states_after(combinations, exchangeable)
    }

    /// The state updates of the exact law: independent blocks are convolved one block at a
    /// time, exchangeable ones one value group at a time over every treated count in it.
    fn state_updates(&self, exchangeable: bool) -> u64 {
        let (mut combinations, mut updates) = (1_u64, 0_u64);
        for (_, members) in &self.others {
            let size = u64::try_from(members.len()).unwrap_or(u64::MAX);
            if exchangeable {
                let states = self.states_after(combinations, true);
                updates = updates.saturating_add(states.saturating_mul(size + 1));
                combinations = combinations.saturating_mul(size + 1);
            } else {
                for taken in 0..size {
                    let states = self.states_after(combinations.saturating_mul(taken + 1), false);
                    updates = updates.saturating_add(states.saturating_mul(2));
                }
                combinations = combinations.saturating_mul(size + 1);
            }
        }
        updates
    }
}

/// `ln k!` for `k` in `0..=max`, summed term by term.
fn ln_factorials(max: usize) -> Vec<f64> {
    let mut table = Vec::with_capacity(max + 1);
    let mut sum = 0.0;
    table.push(0.0);
    for k in 1..=max {
        sum += (k as f64).ln();
        table.push(sum);
    }
    table
}

fn ln_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let high = a.max(b);
    high + ((a - high).exp() + (b - high).exp()).ln()
}

/// The hypergeometric law of the treated count among `drawn` blocks when `treated` blocks
/// are chosen from `population`, as `(count, probability)` pairs. The log probability
/// ratios of consecutive counts are accumulated and normalized, so no factorial of the
/// population is formed.
fn hypergeometric(population: usize, drawn: usize, treated: usize) -> Vec<(usize, f64)> {
    let rest = population - drawn;
    let lo = treated.saturating_sub(rest);
    let hi = drawn.min(treated);
    if lo > hi {
        return Vec::new();
    }
    let mut logs = Vec::with_capacity(hi - lo + 1);
    let mut log = 0.0;
    logs.push(0.0);
    for r in lo..hi {
        // P(r + 1) / P(r) = (drawn - r)(treated - r) / ((r + 1)(rest - treated + r + 1)).
        log += ((drawn - r) as f64).ln() + ((treated - r) as f64).ln()
            - ((r + 1) as f64).ln()
            - ((rest + r + 1 - treated) as f64).ln();
        logs.push(log);
    }
    let high = logs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logs.iter().map(|l| (l - high).exp()).collect();
    let sum: f64 = weights.iter().sum();
    weights.into_iter().enumerate().map(|(i, w)| (lo + i, w / sum)).collect()
}

// Within one level call the population and remaining treated count
// are fixed. Keep only the last degree so irregular networks stay bounded.
#[derive(Default)]
struct CountLaw {
    degree: Option<usize>,
    masses: Vec<(usize, f64)>,
    previous: Option<ExchangeableResult>,
}

// Within this one design, mapping and requested level, block identities
// carry no information under exchangeability. Compare every value bit,
// including the edge-order denominator for weighted exposure.
struct ExchangeableResult {
    groups: Vec<(u64, usize)>,
    own: u64,
    denominator: u64,
    probability: f64,
}

// With unit contributions the only keys are consecutive exact counts.
// Walk backwards so each transition reads the previous step. The treated
// contribution precedes the untreated one, just as in ascending key order.
fn independent_counts(members: &[usize], law: &BlockLaw<'_>) -> Vec<f64> {
    let mut masses = vec![0.0; members.len() + 1];
    masses[0] = 1.0;
    for (i, &block) in members.iter().enumerate() {
        let p = law.probability(block);
        let q = 1.0 - p;
        masses[i + 1] = masses[i] * p;
        for r in (1..=i).rev() {
            masses[r] = masses[r - 1] * p + masses[r] * q;
        }
        masses[0] *= q;
    }
    masses
}

fn independent_probability(
    neighbourhood: &Neighbourhood,
    law: &BlockLaw<'_>,
    matches: impl Fn(f64) -> bool,
) -> f64 {
    let mut probability = 0.0;
    if let [(1.0, members)] = neighbourhood.others.as_slice() {
        for (r, mass) in independent_counts(members, law).into_iter().enumerate() {
            if matches(r as f64) {
                probability += mass;
            }
        }
        return probability;
    }
    // Poisson-binomial convolution over the other touched blocks.
    let mut states: BTreeMap<u64, f64> = BTreeMap::new();
    states.insert(0.0_f64.to_bits(), 1.0);
    for (value, members) in &neighbourhood.others {
        for &block in members {
            let p = law.probability(block);
            let mut next: BTreeMap<u64, f64> = BTreeMap::new();
            for (&bits, &mass) in &states {
                let total = f64::from_bits(bits);
                *next.entry(total.to_bits()).or_insert(0.0) += mass * (1.0 - p);
                *next.entry((total + value).to_bits()).or_insert(0.0) += mass * p;
            }
            states = next;
        }
    }
    for (bits, mass) in states {
        if matches(f64::from_bits(bits)) {
            probability += mass;
        }
    }
    probability
}

/// The exact probability that `unit` realizes `level`, or `None` when its law would exceed
/// [`STATE_CAP`] states.
#[allow(
    clippy::too_many_arguments,
    reason = "one unit's neighbourhood, its design blocks and the requested level"
)]
fn unit_probability(
    unit: usize,
    edges: &[(usize, f64)],
    blocks: &Blocks<'_>,
    mapping: &ExposureMapping,
    level: ExposureLevel,
    wanted_own: bool,
    ln_fact: &[f64],
    count_law: &mut CountLaw,
) -> Option<f64> {
    let neighbourhood = Neighbourhood::new(unit, edges, blocks, mapping);
    let exchangeable = matches!(blocks.law, BlockLaw::Exchangeable { .. });
    if neighbourhood.state_bound(exchangeable) > STATE_CAP {
        return None;
    }
    let own = f64::from(wanted_own);
    let own_block = blocks.block_of[unit];
    let p_own = blocks.law.probability(own_block);
    let p_own = if wanted_own { p_own } else { 1.0 - p_own };
    if p_own <= 0.0 {
        return Some(0.0);
    }
    let matches = |total: f64| {
        let neighbors = neighbour_summary(mapping, own * neighbourhood.own_value + total, edges);
        super::same_exposure(ExposureLevel { own, neighbors }, level)
    };
    let mut probability = 0.0;
    match &blocks.law {
        BlockLaw::Independent(_) => {
            probability = independent_probability(&neighbourhood, &blocks.law, matches);
        }
        &BlockLaw::Exchangeable { blocks: count, treated } => {
            // Treated blocks among the others, given the own block: hypergeometric.
            let others = neighbourhood.other_blocks();
            let Some(remaining) = treated.checked_sub(usize::from(wanted_own)) else {
                return Some(0.0);
            };
            if remaining > count - 1 {
                return Some(0.0);
            }
            if count_law.degree != Some(others) {
                count_law.masses = hypergeometric(count - 1, others, remaining);
                count_law.degree = Some(others);
            }
            let by_count = &count_law.masses;
            // A single value group has just one state per count. Its
            // log weight is its own normalizer, so the factor is exp(0).
            if let [(value, _)] = neighbourhood.others.as_slice() {
                for &(r, mass) in by_count {
                    if mass > 0.0 && matches(0.0 + r as f64 * value) {
                        probability += mass;
                    }
                }
                return Some(p_own * probability);
            }
            let denominator = match mapping {
                ExposureMapping::WeightedNeighborExposure => {
                    edges.iter().map(|edge| edge.1).sum::<f64>().to_bits()
                }
                ExposureMapping::NeighborFraction => edges.len() as u64,
                _ => 0,
            };
            let groups =
                || neighbourhood.others.iter().map(|(value, ids)| (value.to_bits(), ids.len()));
            if let Some(last) = &count_law.previous
                && last.own == neighbourhood.own_value.to_bits()
                && last.denominator == denominator
                && last.groups.iter().copied().eq(groups())
            {
                return Some(last.probability);
            }
            // Given `r` treated others, every r-subset is equally likely: the split over value
            // groups has weight prod C(d_g, r_g), normalized within each `r`.
            let ln_choose = |n: usize, k: usize| ln_fact[n] - ln_fact[k] - ln_fact[n - k];
            let mut states: BTreeMap<(usize, u64), f64> = BTreeMap::new();
            states.insert((0, 0.0_f64.to_bits()), 0.0);
            for (value, members) in &neighbourhood.others {
                let size = members.len();
                let mut next: BTreeMap<(usize, u64), f64> = BTreeMap::new();
                for (&(r, bits), &log_weight) in &states {
                    let total = f64::from_bits(bits);
                    for taken in 0..=size {
                        let key = (r + taken, (total + taken as f64 * value).to_bits());
                        let entry = next.entry(key).or_insert(f64::NEG_INFINITY);
                        *entry = ln_add(*entry, log_weight + ln_choose(size, taken));
                    }
                }
                states = next;
            }
            let mut normalizers = vec![f64::NEG_INFINITY; others + 1];
            for (&(r, _), &log_weight) in &states {
                normalizers[r] = ln_add(normalizers[r], log_weight);
            }
            let mut pmf = vec![0.0; others + 1];
            for &(r, mass) in by_count {
                pmf[r] = mass;
            }
            for ((r, bits), log_weight) in states {
                if pmf[r] > 0.0 && matches(f64::from_bits(bits)) {
                    probability += pmf[r] * (log_weight - normalizers[r]).exp();
                }
            }
            count_law.previous = Some(ExchangeableResult {
                groups: groups().collect(),
                own: neighbourhood.own_value.to_bits(),
                denominator,
                probability: p_own * probability,
            });
        }
    }
    Some(p_own * probability)
}

/// The exact probability of `level` for every unit, or `None` when some neighbourhood's law
/// exceeds [`STATE_CAP`] states (real edge weights over too many blocks).
///
/// The design and the network must be validated.
pub(super) fn exact_exposure_probabilities(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
    level: ExposureLevel,
) -> Result<Option<Vec<f64>>, StatsError> {
    let n = incoming.len();
    let blocks = blocks(design, n)?;
    // Own treatment is 0 or 1, so the level's own value matches at most one of them.
    let matches_own =
        |own: bool| (f64::from(own) - level.own).abs() <= antecedent_core::EXPOSURE_LEVEL_TOLERANCE;
    let wanted_own = match (matches_own(false), matches_own(true)) {
        (true, _) => false,
        (false, true) => true,
        (false, false) => return Ok(Some(vec![0.0; n])),
    };
    let max_degree = incoming.iter().map(Vec::len).max().unwrap_or(0);
    let ln_fact = ln_factorials(max_degree);
    let mut count_law = CountLaw::default();
    let mut probabilities = Vec::with_capacity(n);
    for (unit, edges) in incoming.iter().enumerate() {
        super::check_exposure_cancelled()?;
        match unit_probability(
            unit,
            edges,
            &blocks,
            mapping,
            level,
            wanted_own,
            &ln_fact,
            &mut count_law,
        ) {
            Some(probability) => probabilities.push(probability.clamp(0.0, 1.0)),
            None => return Ok(None),
        }
    }
    Ok(Some(probabilities))
}

// Distinct non-own blocks with unit contributions have one group
// of size d. Preserve the existing work quote: d+1 exchangeable splits
// or twice the sum 1..=d for independent assignments.
fn simple_cost(
    unit: usize,
    edges: &[(usize, f64)],
    blocks: &Blocks<'_>,
    mapping: &ExposureMapping,
    exchangeable: bool,
) -> Option<(u64, u64)> {
    let mut ids = [0; 32];
    if edges.is_empty()
        || edges.len() > ids.len()
        || matches!(mapping, ExposureMapping::WeightedNeighborExposure)
    {
        return None;
    }
    let own = blocks.block_of[unit];
    for (i, &(source, _)) in edges.iter().enumerate() {
        let id = blocks.block_of[source];
        if id == own || ids[..i].contains(&id) {
            return None;
        }
        ids[i] = id;
    }
    let d = edges.len() as u64;
    Some((d + 1, if exchangeable { d + 1 } else { d * (d + 1) }))
}

/// The largest exact-law state bound over the units and the logical work of the exact law of
/// every unit; `None` when some neighbourhood exceeds [`STATE_CAP`].
pub(super) fn exact_law_cost(
    design: &AssignmentDesign,
    incoming: &[Vec<(usize, f64)>],
    mapping: &ExposureMapping,
) -> Result<Option<(u64, u64)>, StatsError> {
    let blocks = blocks(design, incoming.len())?;
    let exchangeable = matches!(blocks.law, BlockLaw::Exchangeable { .. });
    let (mut largest, mut work) = (1_u64, 0_u64);
    for (unit, edges) in incoming.iter().enumerate() {
        let (bound, updates) =
            if let Some(cost) = simple_cost(unit, edges, &blocks, mapping, exchangeable) {
                cost
            } else {
                let neighbourhood = Neighbourhood::new(unit, edges, &blocks, mapping);
                let bound = neighbourhood.state_bound(exchangeable);
                if bound > STATE_CAP {
                    return Ok(None);
                }
                (bound, neighbourhood.state_updates(exchangeable))
            };

        largest = largest.max(bound);
        // Every state update is one ordered-map operation of logarithmic cost; the
        // neighbourhood's edges are grouped once.
        let degree = u64::try_from(edges.len()).unwrap_or(u64::MAX);
        let log_states = u64::from(64 - bound.leading_zeros());
        // One more for the unit's own probability.
        let unit_work = updates
            .saturating_mul(log_states)
            .saturating_add(degree.saturating_mul(u64::from(64 - degree.max(1).leading_zeros())))
            .saturating_add(1);
        work = work.saturating_add(unit_work);
    }
    Ok(Some((largest, work)))
}
