//! Exact posterior over PAG classes of Gaussian maximal ancestral graphs, for very small
//! graphs.
//!
//! Every maximal ancestral graph (MAG) on `n ≤ `[`PAG_ENUM_MAX_NODES`] labelled nodes is
//! enumerated: each pair of nodes is non-adjacent, `i -> j`, `j -> i` or `i <-> j`, and a
//! candidate is kept when it is ancestral (no directed cycle, no bidirected edge between a node
//! and its ancestor) and maximal (every non-adjacent pair is m-separated by some set). Each MAG
//! is fitted by residual iterative conditional fitting, the Gaussian maximum likelihood of the
//! model `x = Bx + e`, `Cov(e) = Omega` with `Omega` zero off the bidirected edges, and scored
//! by BIC. MAGs with the same set of m-separation statements are Markov equivalent; their BIC
//! weights are summed and the class is reported as its PAG: an endpoint keeps a tail or an
//! arrowhead only when every MAG of the class agrees, and is a circle otherwise.
//!
//! The weights are `exp(BIC)` under a uniform prior over MAGs, the BIC approximation to the
//! marginal likelihood, so the posterior inherits that approximation. Selection variables are
//! not modelled (no undirected edges). Above four variables the candidate space is no longer
//! enumerated, and [`exact_pag_posterior`] hands the problem to the sampler over MAGs,
//! [`pag_posterior_mcmc`], with its default schedule.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::HashMap;

use antecedent_core::{ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_prob::kish_ess;

use antecedent_graph::completion::mags_markov_equivalent;
use antecedent_graph::{DenseNodeId, Pag};

use crate::adjacency_mask::{AdjacencyMask, set_edge};
use crate::error::DiscoveryError;
use crate::graph_posterior::{
    GraphPosterior, GraphPosteriorAtomKind, SamplingSummary, accumulate_marginals,
    analytic_graph_diagnostics, normalize_log_weights,
};
use crate::pc::collect_float_columns;

/// Most variables whose MAGs are enumerated exactly. This is a method switch, not a size
/// refusal: above it the posterior is sampled by [`pag_posterior_mcmc`] (tagged `pag_mcmc`),
/// because the candidate graphs, `4^(p(p-1)/2)`, cannot all be listed and held.
pub const PAG_ENUM_MAX_NODES: usize = 4;

/// Sweeps of residual iterative conditional fitting before a fit is accepted as it stands.
const RICF_SWEEPS: usize = 500;
/// Relative log-likelihood change at which a fit has converged.
const RICF_TOLERANCE: f64 = 1e-10;

/// Edge between an unordered pair `(i, j)`, `i < j`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Link {
    None,
    /// `i -> j`.
    Forward,
    /// `j -> i`.
    Backward,
    /// `i <-> j`.
    Both,
}

const LINKS: [Link; 4] = [Link::None, Link::Forward, Link::Backward, Link::Both];

/// A candidate mixed graph on `p` nodes.
#[derive(Clone, Debug)]
struct Mixed {
    p: usize,
    /// `links[pair_index(i, j)]` for `i < j`.
    links: Vec<Link>,
}

fn pair_index(p: usize, i: usize, j: usize) -> usize {
    debug_assert!(i < j);
    // Pairs in lexicographic order.
    i * p - i * (i + 1) / 2 + (j - i - 1)
}

impl Mixed {
    fn link(&self, a: usize, b: usize) -> Link {
        if a < b {
            self.links[pair_index(self.p, a, b)]
        } else {
            self.links[pair_index(self.p, b, a)]
        }
    }

    fn adjacent(&self, a: usize, b: usize) -> bool {
        a != b && self.link(a, b) != Link::None
    }

    /// `a -> b`.
    fn directed(&self, a: usize, b: usize) -> bool {
        if a < b { self.link(a, b) == Link::Forward } else { self.link(b, a) == Link::Backward }
    }

    fn bidirected(&self, a: usize, b: usize) -> bool {
        a != b && self.link(a, b) == Link::Both
    }

    /// Arrowhead at `b` on the edge between `a` and `b`.
    fn arrow_at(&self, a: usize, b: usize) -> bool {
        self.directed(a, b) || self.bidirected(a, b)
    }

    /// For each source, the node bits reached by a directed path.
    fn reach(&self) -> [u32; PAG_MCMC_MAX_NODES] {
        let p = self.p;
        let mut reach = [0; PAG_MCMC_MAX_NODES];
        for a in 0..p {
            for b in a + 1..p {
                match self.links[pair_index(p, a, b)] {
                    Link::Forward => reach[a] |= 1 << b,
                    Link::Backward => reach[b] |= 1 << a,
                    Link::None | Link::Both => {}
                }
            }
        }
        for k in 0..p {
            let from_k = reach[k];
            for from_a in &mut reach[..p] {
                if *from_a & (1 << k) != 0 {
                    *from_a |= from_k;
                }
            }
        }
        reach
    }

    fn ancestral(&self, reach: &[u32]) -> bool {
        let p = self.p;
        (0..p).all(|a| reach[a] & (1 << a) == 0)
            && (0..p).all(|a| {
                (a + 1..p).all(|b| {
                    !self.bidirected(a, b) || (reach[a] & (1 << b) == 0 && reach[b] & (1 << a) == 0)
                })
            })
    }

    /// Whether `x` and `y` are m-separated given the set `z` (a bitmask of nodes).
    fn m_separated(&self, reach: &[u32], x: usize, y: usize, z: u32) -> bool {
        let mut path = vec![x];
        !self.connects(reach, y, z, &mut path)
    }

    /// Depth-first search for an m-connecting path from the end of `path` to `y`.
    fn connects(&self, reach: &[u32], y: usize, z: u32, path: &mut Vec<usize>) -> bool {
        let p = self.p;
        let Some(&last) = path.last() else { return false };
        for next in 0..p {
            if next == last || path.contains(&next) || !self.adjacent(last, next) {
                continue;
            }
            // `last` becomes an inner node when the path continues through it.
            if path.len() >= 2 {
                let prev = path[path.len() - 2];
                let collider = self.arrow_at(prev, last) && self.arrow_at(next, last);
                let in_z = (z >> last) & 1 == 1;
                let open = if collider { in_z || z & reach[last] != 0 } else { !in_z };
                if !open {
                    continue;
                }
            }
            if next == y {
                return true;
            }
            path.push(next);
            let found = self.connects(reach, y, z, path);
            path.pop();
            if found {
                return true;
            }
        }
        false
    }

    /// Every non-adjacent pair is m-separated by some set.
    fn maximal(&self, reach: &[u32]) -> bool {
        let p = self.p;
        for a in 0..p {
            for b in a + 1..p {
                if self.adjacent(a, b) {
                    continue;
                }
                let others: Vec<usize> = (0..p).filter(|&c| c != a && c != b).collect();
                let separated = (0..1u32 << others.len()).any(|subset| {
                    let z = others
                        .iter()
                        .enumerate()
                        .filter(|(bit, _)| (subset >> bit) & 1 == 1)
                        .fold(0u32, |acc, (_, &node)| acc | (1 << node));
                    self.m_separated(reach, a, b, z)
                });
                if !separated {
                    return false;
                }
            }
        }
        true
    }

    /// The set of m-separation statements, as a 128-bit commutative hash of the statements.
    ///
    /// Two graphs have the same signature exactly when they have the same statements, up to a
    /// hash collision of probability about 2^-128 per pair of graphs. The test-only oracle of
    /// [`Self::markov_equivalent`].
    #[cfg(test)]
    fn signature(&self, reach: &[u32]) -> u128 {
        let p = self.p;
        let (mut high, mut low) = (0u64, 0u64);
        for a in 0..p {
            for b in a + 1..p {
                for z in 0..1u32 << p {
                    if (z >> a) & 1 == 1 || (z >> b) & 1 == 1 {
                        continue;
                    }
                    if self.m_separated(reach, a, b, z) {
                        let id = ((pair_index(p, a, b) as u64) << 32) | u64::from(z);
                        high ^= mix(id);
                        low ^= mix(id ^ 0xA076_1D64_78BD_642F);
                    }
                }
            }
        }
        (u128::from(high) << 64) | u128::from(low)
    }

    /// The graph as a [`Pag`] of directed and bidirected edges.
    fn to_pag(&self) -> Pag {
        let node = |index: usize| DenseNodeId::from_index(index);
        let mut pag = Pag::with_variables(u32::try_from(self.p).unwrap_or(u32::MAX));
        for a in 0..self.p {
            for b in a + 1..self.p {
                let inserted = match self.link(a, b) {
                    Link::None => Ok(()),
                    Link::Forward => pag.insert_directed(node(a), node(b)),
                    Link::Backward => pag.insert_directed(node(b), node(a)),
                    Link::Both => pag.insert_bidirected(node(a), node(b)),
                };
                debug_assert!(inserted.is_ok(), "a MAG has no directed cycle");
            }
        }
        pag
    }

    /// The adjacencies and the unshielded colliders, one code per pair and per unshielded
    /// triple. Markov equivalent MAGs share it, so it buckets the candidates a class
    /// can hold.
    fn skeleton_and_colliders(&self) -> Vec<u8> {
        let p = self.p;
        let mut key: Vec<u8> =
            self.links.iter().map(|&link| u8::from(link != Link::None)).collect();
        for middle in 0..p {
            for left in 0..p {
                for right in left + 1..p {
                    if left == middle
                        || right == middle
                        || !self.adjacent(left, middle)
                        || !self.adjacent(right, middle)
                        || self.adjacent(left, right)
                    {
                        continue;
                    }
                    key.push(u8::from(self.arrow_at(left, middle) && self.arrow_at(right, middle)));
                }
            }
        }
        key
    }

    /// The links as one code per pair, a key for caches.
    fn code(&self) -> Vec<u8> {
        self.links.iter().map(|&link| link as u8).collect()
    }
}

/// The `SplitMix64` finalizer, a bijective avalanche of one word.
const fn mix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Enumerate the maximal ancestral graphs on `p` nodes.
fn enumerate_mags(p: usize) -> Vec<Mixed> {
    let pairs = p * (p - 1) / 2;
    let mut out = Vec::new();
    for code in 0..4usize.pow(u32::try_from(pairs).unwrap_or(0)) {
        let links: Vec<Link> = (0..pairs).map(|pair| LINKS[(code >> (2 * pair)) & 3]).collect();
        let graph = Mixed { p, links };
        let reach = graph.reach();
        if !graph.ancestral(&reach) {
            continue;
        }
        if graph.maximal(&reach) {
            out.push(graph);
        }
    }
    out
}

/// Cholesky factor (lower, row-major) of a symmetric positive definite matrix.
#[allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "negated comparison is deliberate: a NaN pivot must take the rejecting branch"
)]
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum > 1e-300) {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// Inverse and log-determinant of a symmetric positive definite matrix.
fn invert_spd(a: &[f64], n: usize) -> Option<(Vec<f64>, f64)> {
    let l = cholesky(a, n)?;
    let log_det = 2.0 * (0..n).map(|i| l[i * n + i].ln()).sum::<f64>();
    let mut inverse = vec![0.0; n * n];
    for col in 0..n {
        // Solve L y = e_col, then L' x = y.
        let mut y = vec![0.0; n];
        for i in 0..n {
            let mut sum = f64::from(u8::from(i == col));
            for k in 0..i {
                sum -= l[i * n + k] * y[k];
            }
            y[i] = sum / l[i * n + i];
        }
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in i + 1..n {
                sum -= l[k * n + i] * inverse[k * n + col];
            }
            inverse[i * n + col] = sum / l[i * n + i];
        }
    }
    Some((inverse, log_det))
}

/// Solve `a x = b` (`k × k`, row-major) by elimination with partial pivoting.
fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>, k: usize) -> Option<Vec<f64>> {
    for col in 0..k {
        let pivot =
            (col..k).max_by(|&i, &j| a[i * k + col].abs().total_cmp(&a[j * k + col].abs()))?;
        if a[pivot * k + col].abs() < 1e-13 {
            return None;
        }
        if pivot != col {
            for c in 0..k {
                a.swap(col * k + c, pivot * k + c);
            }
            b.swap(col, pivot);
        }
        for row in col + 1..k {
            let factor = a[row * k + col] / a[col * k + col];
            for c in col..k {
                a[row * k + c] -= factor * a[col * k + c];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; k];
    for row in (0..k).rev() {
        let tail: f64 = (row + 1..k).map(|c| a[row * k + c] * x[c]).sum();
        x[row] = (b[row] - tail) / a[row * k + row];
    }
    Some(x)
}

/// The free coefficients `b_ik` (`k -> i`) grouped by the district of `i`: the connected
/// component of `i` in the bidirected edges. Each group lists indices into `free_b` in
/// increasing order.
fn district_groups(graph: &Mixed, free_b: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let p = graph.p;
    let mut district: Vec<usize> = (0..p).collect();
    // Label each node with the smallest node of its component.
    let mut changed = true;
    while changed {
        changed = false;
        for a in 0..p {
            for b in 0..p {
                if graph.bidirected(a, b) && district[b] < district[a] {
                    district[a] = district[b];
                    changed = true;
                }
            }
        }
    }
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); p];
    for (index, &(i, _)) in free_b.iter().enumerate() {
        groups[district[i]].push(index);
    }
    groups.retain(|group| !group.is_empty());
    groups
}

/// The generalised-least-squares update of the free coefficients given `lambda = Omega^-1`,
/// solved one district at a time.
///
/// `Omega` has no entry between districts, so neither has `lambda`, and the joint normal
/// equations are block diagonal by the district of each coefficient's child. Elimination of
/// the joint system with partial pivoting never pivots or subtracts across a block: every
/// entry outside the block is an exact zero, so its row updates and its back-substitution
/// terms change nothing. Solving each block alone therefore gives the joint solution bit for
/// bit (an exact zero may differ in sign, which `I - B` folds away), and refuses exactly when
/// the joint solve does, at `O(sum of k^3)` for blocks of `k`
/// coefficients instead of `O(m^3)`.
fn gls_coefficients(
    free_b: &[(usize, usize)],
    groups: &[Vec<usize>],
    lambda: &[f64],
    s: &[f64],
    p: usize,
) -> Option<Vec<f64>> {
    let mut solved = vec![0.0; free_b.len()];
    for group in groups {
        let m = group.len();
        let mut system = vec![0.0; m * m];
        let mut rhs = vec![0.0; m];
        for (row, &index) in group.iter().enumerate() {
            let (i, k) = free_b[index];
            rhs[row] = (0..p).map(|j| lambda[i * p + j] * s[k * p + j]).sum();
            for (col, &other) in group.iter().enumerate() {
                let (j, l) = free_b[other];
                system[row * m + col] = lambda[i * p + j] * s[k * p + l];
            }
        }
        for (&index, value) in group.iter().zip(solve_linear(system, rhs, m)?) {
            solved[index] = value;
        }
    }
    Some(solved)
}

/// The joint solve [`gls_coefficients`] replaced, kept as its test-only oracle.
#[cfg(test)]
fn gls_coefficients_joint(
    free_b: &[(usize, usize)],
    lambda: &[f64],
    s: &[f64],
    p: usize,
) -> Option<Vec<f64>> {
    let m = free_b.len();
    let mut system = vec![0.0; m * m];
    let mut rhs = vec![0.0; m];
    for (row, &(i, k)) in free_b.iter().enumerate() {
        rhs[row] = (0..p).map(|j| lambda[i * p + j] * s[k * p + j]).sum();
        for (col, &(j, l)) in free_b.iter().enumerate() {
            system[row * m + col] = lambda[i * p + j] * s[k * p + l];
        }
    }
    solve_linear(system, rhs, m)
}

/// `(I - B) S (I - B)'` for row-major `p × p` matrices.
fn residual_covariance(b: &[f64], s: &[f64], p: usize) -> Vec<f64> {
    let mut m = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            m[i * p + j] = f64::from(u8::from(i == j)) - b[i * p + j];
        }
    }
    let mut ms = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            ms[i * p + j] = (0..p).map(|k| m[i * p + k] * s[k * p + j]).sum();
        }
    }
    let mut r = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            r[i * p + j] = (0..p).map(|k| ms[i * p + k] * m[j * p + k]).sum();
        }
    }
    r
}

/// BIC of the Gaussian MAG model fitted to the covariance `s` of `n` rows, or `None` when the
/// fit is degenerate.
///
/// Residual iterative conditional fitting alternates the exact generalised-least-squares update
/// of the free coefficients `B` given `Omega` with a sweep of iterative conditional fitting of
/// `Omega` given `B`: node `i`'s residual is regressed on the transformed residuals
/// `Z = Lambda e_{-i}` of its spouses, `Lambda = (Omega_{-i,-i})^{-1}`, which yields the free
/// covariances `omega_{i,sp(i)}` and the variance `omega_ii`.
#[allow(
    clippy::needless_range_loop,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::neg_cmp_op_on_partial_ord,
    reason = "small dense matrices indexed by node pairs; one fitting loop; a NaN variance must reject"
)]
fn mag_bic(graph: &Mixed, s: &[f64], n: usize) -> Option<f64> {
    let p = graph.p;
    let free_b: Vec<(usize, usize)> = (0..p)
        .flat_map(|i| (0..p).filter(move |&k| k != i).map(move |k| (i, k)))
        .filter(|&(i, k)| graph.directed(k, i))
        .collect();
    let spouses: Vec<Vec<usize>> =
        (0..p).map(|i| (0..p).filter(|&j| graph.bidirected(i, j)).collect()).collect();
    let groups = district_groups(graph, &free_b);
    let mut b = vec![0.0; p * p];
    let mut omega = vec![0.0; p * p];
    for i in 0..p {
        omega[i * p + i] = s[i * p + i];
        if !(omega[i * p + i] > 0.0) {
            return None;
        }
    }
    let mut previous = f64::NEG_INFINITY;
    let mut log_likelihood = f64::NEG_INFINITY;
    for _ in 0..RICF_SWEEPS {
        let (lambda, _) = invert_spd(&omega, p)?;
        if !free_b.is_empty() {
            let solved = gls_coefficients(&free_b, &groups, &lambda, s, p)?;
            for (&(i, k), value) in free_b.iter().zip(solved) {
                b[i * p + k] = value;
            }
        }
        let r = residual_covariance(&b, s, p);
        for i in 0..p {
            let spouse = &spouses[i];
            if spouse.is_empty() {
                omega[i * p + i] = r[i * p + i];
                continue;
            }
            let others: Vec<usize> = (0..p).filter(|&c| c != i).collect();
            let sub: Vec<f64> = others
                .iter()
                .flat_map(|&a| others.iter().map(move |&c| (a, c)))
                .map(|(a, c)| omega[a * p + c])
                .collect();
            let q = others.len();
            let (inner, _) = invert_spd(&sub, q)?;
            let position = |node: usize| others.iter().position(|&c| c == node).unwrap_or(0);
            // c_j = E[e_i Z_j] and G_jl = E[Z_j Z_l] with Z = inner e_{-i}.
            let mut cross = vec![0.0; spouse.len()];
            let mut gram = vec![0.0; spouse.len() * spouse.len()];
            for (a, &j) in spouse.iter().enumerate() {
                let row = position(j);
                cross[a] = (0..q).map(|k| inner[row * q + k] * r[i * p + others[k]]).sum();
                for (c, &l) in spouse.iter().enumerate() {
                    let col = position(l);
                    let mut value = 0.0;
                    for k in 0..q {
                        for m2 in 0..q {
                            value += inner[row * q + k]
                                * r[others[k] * p + others[m2]]
                                * inner[col * q + m2];
                        }
                    }
                    gram[a * spouse.len() + c] = value;
                }
            }
            let theta = solve_linear(gram, cross.clone(), spouse.len())?;
            let variance = r[i * p + i] - cross.iter().zip(&theta).map(|(c, t)| c * t).sum::<f64>();
            let mut shift = 0.0;
            for (a, &j) in spouse.iter().enumerate() {
                for (c, &l) in spouse.iter().enumerate() {
                    shift += theta[a] * inner[position(j) * q + position(l)] * theta[c];
                }
            }
            for (a, &j) in spouse.iter().enumerate() {
                omega[i * p + j] = theta[a];
                omega[j * p + i] = theta[a];
            }
            omega[i * p + i] = variance + shift;
        }
        let (inverse, log_det) = invert_spd(&omega, p)?;
        let r = residual_covariance(&b, s, p);
        let trace: f64 =
            (0..p).map(|i| (0..p).map(|j| inverse[i * p + j] * r[j * p + i]).sum::<f64>()).sum();
        log_likelihood =
            -0.5 * n as f64 * (p as f64 * (2.0 * std::f64::consts::PI).ln() + log_det + trace);
        if !log_likelihood.is_finite() {
            return None;
        }
        if (log_likelihood - previous).abs() <= RICF_TOLERANCE * (1.0 + log_likelihood.abs()) {
            break;
        }
        previous = log_likelihood;
    }
    let bidirected = (0..p).map(|i| spouses[i].len()).sum::<usize>() / 2;
    let parameters = free_b.len() + p + bidirected;
    Some(log_likelihood - 0.5 * parameters as f64 * (n as f64).ln())
}

/// Endpoint mark of a MAG edge at one node, or a circle when MAGs of a class disagree.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mark {
    Tail,
    Arrow,
    Circle,
}

/// The exact posterior over PAG classes of the Gaussian MAGs on `variables`.
///
/// # Errors
///
/// Fewer than two rows, a non-finite value, or no MAG with a finite score; and, above
/// [`PAG_ENUM_MAX_NODES`] variables, the refusals of [`pag_posterior_mcmc`], to which the
/// problem is routed (the result is then a sampled posterior, tagged `pag_mcmc`).
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "one pipeline: moments, enumeration, fits, class merge, packing"
)]
pub fn exact_pag_posterior(
    data: &TabularData,
    variables: &[VariableId],
    ctx: &ExecutionContext,
) -> Result<GraphPosterior, DiscoveryError> {
    let p = variables.len();
    if p < 2 {
        return Err(DiscoveryError::unsupported("a PAG posterior needs at least two variables"));
    }
    if p > PAG_ENUM_MAX_NODES {
        // The graphs cannot be listed (4^(p(p-1)/2) candidates): sample them.
        return pag_posterior_mcmc(data, variables, PagMcmcSchedule::default(), ctx);
    }
    let (s, n) = covariance_of(data, variables)?;
    let mags = enumerate_mags(p);
    let mut kept: Vec<(Mixed, f64)> = Vec::new();
    let mut rejected = 0u64;
    for graph in mags {
        if ctx.cancellation.is_cancelled() {
            return Err(DiscoveryError::Cancelled);
        }
        match mag_bic(&graph, &s, n) {
            Some(score) => kept.push((graph, score)),
            None => rejected += 1,
        }
    }
    if kept.is_empty() {
        return Err(DiscoveryError::unsupported("no maximal ancestral graph has a finite BIC"));
    }
    let log_w: Vec<f64> = kept.iter().map(|(_, score)| *score).collect();
    let mag_weights = normalize_log_weights(&log_w)?;
    // Merge Markov-equivalent MAGs into classes, in first-seen order. Equivalent MAGs share
    // their adjacencies and unshielded colliders, so a graph is compared, by the graphical
    // criterion, only with the first member of each class in its bucket.
    let pags: Vec<Pag> = kept.iter().map(|(graph, _)| graph.to_pag()).collect();
    let mut buckets: HashMap<Vec<u8>, Vec<usize>> = HashMap::new();
    let mut members: Vec<Vec<usize>> = Vec::new();
    let mut mass: Vec<f64> = Vec::new();
    for (index, (graph, _)) in kept.iter().enumerate() {
        let classes = buckets.entry(graph.skeleton_and_colliders()).or_default();
        let found = classes
            .iter()
            .copied()
            .find(|&class| mags_markov_equivalent(&pags[members[class][0]], &pags[index]));
        let at = found.unwrap_or_else(|| {
            members.push(Vec::new());
            mass.push(0.0);
            classes.push(members.len() - 1);
            members.len() - 1
        });
        members[at].push(index);
        mass[at] += mag_weights[index];
    }
    let mut atoms = Vec::with_capacity(members.len());
    let mut circles = Vec::with_capacity(members.len());
    for class in &members {
        let graphs: Vec<&Mixed> = class.iter().map(|&m| &kept[m].0).collect();
        let (adjacency, marks) = class_pag(p, &graphs)?;
        atoms.push(adjacency);
        circles.push(marks);
    }
    let note = format!(
        "exact_pag_posterior mags={} classes={} unscored={rejected} weights=exp(gaussian_mag_bic) \
         uniform_prior_over_mags",
        kept.len(),
        atoms.len()
    );
    let total: f64 = mass.iter().sum();
    let weights: Vec<f64> = mass.iter().map(|m| m / total).collect();
    let diagnostics = analytic_graph_diagnostics(atoms.len(), kish_ess(&weights));
    finish_posterior(p, weights, atoms, circles, diagnostics, note, rejected, "exact_pag_posterior")
}

/// The PAG of a Markov equivalence class: adjacency and circle-endpoint masks.
///
/// An endpoint keeps an arrowhead or a tail only where every graph of the class agrees and is
/// a circle otherwise.
fn class_pag(p: usize, class: &[&Mixed]) -> Result<(AdjacencyMask, AdjacencyMask), DiscoveryError> {
    let first = class[0];
    let mut adjacency = AdjacencyMask::EMPTY;
    let mut marks = AdjacencyMask::EMPTY;
    for i in 0..p {
        for j in i + 1..p {
            if !first.adjacent(i, j) {
                continue;
            }
            let endpoint = |at: usize, from: usize| {
                if class.iter().all(|m| m.arrow_at(from, at)) {
                    Mark::Arrow
                } else if class.iter().all(|m| !m.arrow_at(from, at)) {
                    Mark::Tail
                } else {
                    Mark::Circle
                }
            };
            let (at_i, at_j) = (endpoint(i, j), endpoint(j, i));
            match (at_i, at_j) {
                (Mark::Tail, Mark::Arrow) => adjacency = set_edge(adjacency, p, i, j, true),
                (Mark::Arrow, Mark::Tail) => adjacency = set_edge(adjacency, p, j, i, true),
                (Mark::Arrow, Mark::Arrow) => {
                    adjacency = set_edge(adjacency, p, i, j, true);
                    adjacency = set_edge(adjacency, p, j, i, true);
                }
                (Mark::Circle, Mark::Arrow) => {
                    adjacency = set_edge(adjacency, p, i, j, true);
                    marks = set_edge(marks, p, i, j, true);
                }
                (Mark::Arrow, Mark::Circle) => {
                    adjacency = set_edge(adjacency, p, j, i, true);
                    marks = set_edge(marks, p, j, i, true);
                }
                (Mark::Circle, Mark::Circle) => {
                    adjacency = set_edge(adjacency, p, i, j, true);
                    adjacency = set_edge(adjacency, p, j, i, true);
                    marks = set_edge(marks, p, i, j, true);
                    marks = set_edge(marks, p, j, i, true);
                }
                _ => {
                    return Err(DiscoveryError::unsupported(
                        "a class of maximal ancestral graphs produced a tail-circle edge, which \
                         the PAG packing cannot represent",
                    ));
                }
            }
        }
    }
    Ok((adjacency, marks))
}

#[allow(
    clippy::too_many_arguments,
    reason = "the packed classes, their weights and the provenance of the run"
)]
fn finish_posterior(
    p: usize,
    weights: Vec<f64>,
    atoms: Vec<AdjacencyMask>,
    circles: Vec<AdjacencyMask>,
    mut diagnostics: antecedent_prob::InferenceDiagnostics,
    note: String,
    rejected: u64,
    algorithm: &str,
) -> Result<GraphPosterior, DiscoveryError> {
    let ess = kish_ess(&weights);
    let (edge, orientation) = accumulate_marginals(p, &weights, &atoms);
    diagnostics.notes.push(std::sync::Arc::from(note));
    Ok(GraphPosterior::from_atoms(
        p,
        weights,
        atoms,
        edge,
        orientation,
        SamplingSummary { ess, diagnostics, rejected_invalid: rejected },
    )?
    .with_atom_kind(GraphPosteriorAtomKind::Pag)
    .with_mark_atoms(circles)?
    .with_algorithm(algorithm))
}

/// Most variables the MAG sampler can represent: node sets are `u32` masks. The cost of a run
/// is refused by the context's fit work limit, well before this width. The bound is the width of
/// the node-set masks.
pub const PAG_MCMC_MAX_NODES: usize = 31;

/// Former fixed ceiling on the m-separation queries of one sampler run. The ceiling is now
/// the context's fit work limit.
#[deprecated(
    since = "3.1.0",
    note = "the sampler's work ceiling is the ExecutionContext fit work limit; removed in 4.0"
)]
pub const PAG_MCMC_WORK_BUDGET: u128 = 1 << 36;

/// Most m-separation queries one sampler run may cost, from the context: moves times the
/// `pairs * 2^p` queries that sign one graph, plus the class completions.
fn mcmc_work_ceiling(ctx: &ExecutionContext) -> u128 {
    u128::from(ctx.fit_work_limit())
}

/// Bytes one retained class member costs: its links, its code in the seen set and its
/// bookkeeping.
fn class_member_bytes(pairs: usize) -> u64 {
    (4 * pairs as u64).saturating_add(160)
}

/// Shared sampler/completion work allowance. Each visited candidate, subset and path
/// expansion is charged, and cancellation is observed during exponential inner searches.
struct CompletionBudget<'a> {
    remaining: u128,
    ctx: &'a ExecutionContext,
}

impl CompletionBudget<'_> {
    fn charge(&mut self, work: u128) -> Result<(), DiscoveryError> {
        if self.ctx.cancellation.is_cancelled() {
            return Err(DiscoveryError::Cancelled);
        }
        self.remaining = self.remaining.checked_sub(work).ok_or_else(|| {
            DiscoveryError::Resource("PAG class completion exceeded its shared work budget".into())
        })?;
        Ok(())
    }
}

fn completion_connects(
    graph: &Mixed,
    reach: &[u32],
    y: usize,
    z: u32,
    path: &mut Vec<usize>,
    budget: &mut CompletionBudget<'_>,
) -> Result<bool, DiscoveryError> {
    let Some(&last) = path.last() else { return Ok(false) };
    for next in 0..graph.p {
        budget.charge(graph.p as u128 + 1)?;
        if next == last || path.contains(&next) || !graph.adjacent(last, next) {
            continue;
        }
        if path.len() >= 2 {
            let prev = path[path.len() - 2];
            let collider = graph.arrow_at(prev, last) && graph.arrow_at(next, last);
            let in_z = (z >> last) & 1 == 1;
            let open = if collider { in_z || z & reach[last] != 0 } else { !in_z };
            if !open {
                continue;
            }
        }
        if next == y {
            return Ok(true);
        }
        path.push(next);
        let found = completion_connects(graph, reach, y, z, path, budget)?;
        path.pop();
        if found {
            return Ok(true);
        }
    }
    Ok(false)
}

fn completion_maximal(
    graph: &Mixed,
    reach: &[u32],
    budget: &mut CompletionBudget<'_>,
) -> Result<bool, DiscoveryError> {
    let mut path = Vec::with_capacity(graph.p);
    for a in 0..graph.p {
        path.clear();
        path.push(a);
        for b in a + 1..graph.p {
            budget.charge(1)?;
            if graph.adjacent(a, b) {
                continue;
            }
            let others: Vec<usize> = (0..graph.p).filter(|&c| c != a && c != b).collect();
            let mut separated = false;
            for subset in 0..1u32 << others.len() {
                budget.charge(1)?;
                let z = others
                    .iter()
                    .enumerate()
                    .filter(|(bit, _)| (subset >> bit) & 1 == 1)
                    .fold(0u32, |acc, (_, &node)| acc | (1 << node));
                if !completion_connects(graph, reach, b, z, &mut path, budget)? {
                    separated = true;
                    break;
                }
            }
            if !separated {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn completion_signature(
    graph: &Mixed,
    reach: &[u32],
    budget: &mut CompletionBudget<'_>,
) -> Result<u128, DiscoveryError> {
    let (mut high, mut low) = (0u64, 0u64);
    let mut path = Vec::with_capacity(graph.p);
    for a in 0..graph.p {
        path.clear();
        path.push(a);
        for b in a + 1..graph.p {
            for z in 0..1u32 << graph.p {
                budget.charge(1)?;
                if (z >> a) & 1 == 1 || (z >> b) & 1 == 1 {
                    continue;
                }
                if !completion_connects(graph, reach, b, z, &mut path, budget)? {
                    let id = ((pair_index(graph.p, a, b) as u64) << 32) | u64::from(z);
                    high ^= mix(id);
                    low ^= mix(id ^ 0xA076_1D64_78BD_642F);
                }
            }
        }
    }
    Ok((u128::from(high) << 64) | u128::from(low))
}

/// Every maximal ancestral graph reachable from `seed` by single-pair moves through graphs
/// Markov equivalent to it; `complete` is false when the exploration hit the cap.
///
/// Equivalence is decided by the graphical criterion, one charged `p^4` per
/// candidate, where the m-separation signature it replaced charged every query and path step.
fn complete_class(
    seed: &Mixed,
    budget: &mut CompletionBudget<'_>,
) -> Result<(Vec<Mixed>, bool), DiscoveryError> {
    let seed_pag = seed.to_pag();
    let mut seen: std::collections::HashSet<Vec<u8>> = std::collections::HashSet::new();
    seen.insert(seed.code());
    let mut members = vec![seed.clone()];
    let mut frontier = 0;
    let pairs = seed.links.len();
    while frontier < members.len() {
        // A class is explored in full (a truncated one would over-claim marks), so its size
        // is bounded by the memory the context allows, not by a member count.
        if let Some(hard) = budget.ctx.memory_limit_bytes() {
            let held = class_member_bytes(pairs).saturating_mul(members.len() as u64);
            if held > hard {
                return Err(DiscoveryError::Resource(format!(
                    "PAG class completion holds {} members needing {held} bytes, over the \
                     memory hard limit of {hard}",
                    members.len()
                )));
            }
        }
        let current = members[frontier].clone();
        frontier += 1;
        for pair in 0..pairs {
            for &link in &LINKS {
                budget.charge(1)?;
                if link == current.links[pair] {
                    continue;
                }
                let mut candidate = current.clone();
                candidate.links[pair] = link;
                // Keep the existing work charge even though both checks share the closure.
                budget.charge((candidate.p as u128).pow(3).saturating_mul(2))?;
                if seen.contains(&candidate.code()) {
                    continue;
                }
                let reach = candidate.reach();
                if !candidate.ancestral(&reach) || !completion_maximal(&candidate, &reach, budget)?
                {
                    continue;
                }
                budget.charge((candidate.p as u128).pow(4))?;
                if !mags_markov_equivalent(&seed_pag, &candidate.to_pag()) {
                    continue;
                }
                seen.insert(candidate.code());
                members.push(candidate);
            }
        }
    }
    Ok((members, true))
}

/// Sampling schedule of [`pag_posterior_mcmc`].
#[derive(Clone, Copy, Debug)]
pub struct PagMcmcSchedule {
    /// Independent chains (at least two, for the agreement diagnostic).
    pub chains: usize,
    /// Warmup moves discarded per chain.
    pub warmup: usize,
    /// Post-warmup moves per chain, before thinning.
    pub draws: usize,
    /// Keep every `thin`-th post-warmup move.
    pub thin: usize,
}

impl Default for PagMcmcSchedule {
    fn default() -> Self {
        Self { chains: 4, warmup: 1_000, draws: 4_000, thin: 1 }
    }
}

impl PagMcmcSchedule {
    /// The m-separation queries a run on `p` variables costs: every move signs one graph.
    fn work(&self, p: usize) -> u128 {
        let moves = (self.chains as u128)
            .saturating_mul((self.warmup as u128).saturating_add(self.draws as u128));
        let pairs = (p * p.saturating_sub(1) / 2) as u128;
        moves.saturating_mul(pairs).saturating_mul(1u128 << p.min(40))
    }
}

/// Maps a uniform draw on `[0, 1)` to an index below `bound`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "a uniform draw in [0, 1) scaled by a small bound floors to a non-negative index"
)]
fn uniform_index(draw: f64, bound: usize) -> usize {
    ((draw * bound as f64) as usize).min(bound.saturating_sub(1))
}

/// Posterior over PAG classes of the Gaussian maximal ancestral graphs, by Metropolis sampling.
///
/// A chain starts at the empty graph and moves by changing the link of one pair, chosen
/// uniformly, to one of the three other link types, chosen uniformly: the proposal is
/// symmetric, so a move is accepted with probability `min(1, exp(BIC' - BIC))` under the
/// uniform prior over graphs, and a proposal that is not ancestral, not maximal or not
/// scorable is rejected (the chain stays). Scores and m-separation signatures are cached per
/// graph. The pooled visit frequency of each Markov equivalence class is its posterior
/// weight; each visited class is completed to all its graphs reachable through single-pair
/// moves within the class, and its PAG is read from them.
///
/// The chains agree when the total-variation distance between each chain's class frequencies
/// and the pooled ones is at most 0.15; the result's `converged` flag records that, and no
/// finer convergence statistic is computed. The sampler only reaches the graphs connected to
/// the empty graph by single-pair moves through maximal ancestral graphs.
///
/// # Errors
///
/// Fewer than two or more than [`PAG_MCMC_MAX_NODES`] variables, a schedule whose work exceeds
/// the context's fit work limit, fewer than two chains, an empty schedule, missing or non-finite
/// values, or no scorable graph.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    reason = "one pipeline: moments, chains, class merge and completion, packing"
)]
pub fn pag_posterior_mcmc(
    data: &TabularData,
    variables: &[VariableId],
    schedule: PagMcmcSchedule,
    ctx: &ExecutionContext,
) -> Result<GraphPosterior, DiscoveryError> {
    let p = variables.len();
    if !(2..=PAG_MCMC_MAX_NODES).contains(&p) {
        return Err(DiscoveryError::unsupported(
            "the PAG sampler searches between two and 31 variables",
        ));
    }
    if schedule.chains < 2 || schedule.draws == 0 || schedule.thin == 0 {
        return Err(DiscoveryError::unsupported(
            "the PAG sampler needs at least two chains, one draw and a positive thinning",
        ));
    }
    let work_ceiling = mcmc_work_ceiling(ctx);
    if schedule.work(p) > work_ceiling {
        return Err(DiscoveryError::Resource(format!(
            "the PAG sampler would make about {} m-separation queries on {p} variables, over the \
             context work limit of {work_ceiling}; shorten the schedule, reduce the variables or \
             raise the limit",
            schedule.work(p)
        )));
    }
    let (s, n) = covariance_of(data, variables)?;
    let pairs = p * (p - 1) / 2;
    let empty = Mixed { p, links: vec![Link::None; pairs] };
    let mut cache: HashMap<Vec<u8>, Option<(f64, u128)>> = HashMap::new();
    let mut budget = CompletionBudget { remaining: work_ceiling, ctx };
    let evaluate = |graph: &Mixed,
                    cache: &mut HashMap<Vec<u8>, Option<(f64, u128)>>,
                    budget: &mut CompletionBudget<'_>|
     -> Result<Option<(f64, u128)>, DiscoveryError> {
        budget.charge(1)?;
        let key = graph.code();
        if let Some(found) = cache.get(&key) {
            return Ok(*found);
        }
        budget.charge((graph.p as u128).pow(3).saturating_mul(2))?;
        let reach = graph.reach();
        let value = if graph.ancestral(&reach) && completion_maximal(graph, &reach, budget)? {
            match mag_bic(graph, &s, n) {
                Some(score) => Some((score, completion_signature(graph, &reach, budget)?)),
                None => None,
            }
        } else {
            None
        };
        cache.insert(key, value);
        Ok(value)
    };
    let (start_score, start_signature) = evaluate(&empty, &mut cache, &mut budget)?
        .ok_or_else(|| DiscoveryError::unsupported("the empty graph has no finite BIC"))?;
    let mut representative: HashMap<u128, Mixed> = HashMap::new();
    let mut counts: Vec<HashMap<u128, u64>> = Vec::with_capacity(schedule.chains);
    let mut rejected = 0u64;
    for chain in 0..schedule.chains {
        let mut rng =
            ctx.rng.stream_for(antecedent_core::StreamDomain::McmcStructure, chain as u64);
        let mut state = empty.clone();
        let mut score = start_score;
        let mut signature = start_signature;
        let mut visits: HashMap<u128, u64> = HashMap::new();
        for step in 0..schedule.warmup + schedule.draws {
            if ctx.cancellation.is_cancelled() {
                return Err(DiscoveryError::Cancelled);
            }
            let pair = uniform_index(rng.next_f64(), pairs);
            let offset = 1 + uniform_index(rng.next_f64(), 3);
            let current = state.links[pair];
            state.links[pair] = LINKS[(current as usize + offset) % 4];
            match evaluate(&state, &mut cache, &mut budget)? {
                Some((candidate, candidate_signature)) => {
                    if rng.next_f64().ln() < candidate - score {
                        score = candidate;
                        signature = candidate_signature;
                    } else {
                        state.links[pair] = current;
                    }
                }
                None => {
                    state.links[pair] = current;
                    rejected += 1;
                }
            }
            if step >= schedule.warmup && (step - schedule.warmup).is_multiple_of(schedule.thin) {
                // The accepted signature is already known. Account for the former cache hit.
                budget.charge(1)?;
                *visits.entry(signature).or_insert(0) += 1;
                representative.entry(signature).or_insert_with(|| state.clone());
            }
        }
        counts.push(visits);
    }
    let (signatures, pooled, agreement) = pooled_class_frequencies(&representative, &counts)?;
    let mut atoms = Vec::with_capacity(signatures.len());
    let mut circles = Vec::with_capacity(signatures.len());
    let mut incomplete = 0usize;
    for signature in &signatures {
        let (members, complete) = complete_class(&representative[signature], &mut budget)?;
        if !complete {
            incomplete += 1;
        }
        let graphs: Vec<&Mixed> = members.iter().collect();
        let (adjacency, marks) = class_pag(p, &graphs)?;
        atoms.push(adjacency);
        circles.push(marks);
    }
    let mut diagnostics = analytic_graph_diagnostics(atoms.len(), kish_ess(&pooled));
    diagnostics.converged = agreement <= 0.15;
    diagnostics.n_chains = u32::try_from(schedule.chains).ok();
    diagnostics.n_warmup = u32::try_from(schedule.warmup).ok();
    diagnostics.backend_id = std::sync::Arc::from("pag_mcmc");
    let note = format!(
        "pag_mcmc classes={} graphs_scored={} chains={} draws_per_chain={} \
         max_chain_total_variation={agreement:.4} incomplete_classes={incomplete} \
         weights=visit_frequency_of_exp(gaussian_mag_bic) uniform_prior_over_mags",
        atoms.len(),
        cache.len(),
        schedule.chains,
        schedule.draws / schedule.thin
    );
    finish_posterior(p, pooled, atoms, circles, diagnostics, note, rejected, "pag_mcmc")
}

#[allow(
    clippy::cast_precision_loss,
    reason = "posterior frequencies use floating-point visit counts"
)]
fn pooled_class_frequencies(
    representative: &HashMap<u128, Mixed>,
    counts: &[HashMap<u128, u64>],
) -> Result<(Vec<u128>, Vec<f64>, f64), DiscoveryError> {
    // Pooled class frequencies, in a stable order.
    let mut signatures: Vec<u128> = representative.keys().copied().collect();
    signatures.sort_unstable();
    let totals: Vec<f64> = counts.iter().map(|c| c.values().sum::<u64>() as f64).collect();
    let pooled_total: f64 = totals.iter().sum();
    if pooled_total == 0.0 {
        return Err(DiscoveryError::unsupported("the PAG sampler recorded no draw"));
    }
    let pooled: Vec<f64> = signatures
        .iter()
        .map(|sig| {
            counts.iter().map(|c| c.get(sig).copied().unwrap_or(0) as f64).sum::<f64>()
                / pooled_total
        })
        .collect();
    let agreement = counts
        .iter()
        .zip(&totals)
        .map(|(chain, &total)| {
            0.5 * signatures
                .iter()
                .zip(&pooled)
                .map(|(sig, pooled)| {
                    (chain.get(sig).copied().unwrap_or(0) as f64 / total.max(1.0) - pooled).abs()
                })
                .sum::<f64>()
        })
        .fold(0.0, f64::max);
    Ok((signatures, pooled, agreement))
}

/// Centered covariance of the columns and the row count.
fn covariance_of(
    data: &TabularData,
    variables: &[VariableId],
) -> Result<(Vec<f64>, usize), DiscoveryError> {
    let p = variables.len();
    let columns = collect_float_columns(data, variables)?;
    let n = columns[0].len();
    if n < 2 || columns.iter().any(|c| c.len() != n) {
        return Err(DiscoveryError::stats_msg("insufficient rows for a MAG fit"));
    }
    if columns.iter().any(|c| c.iter().any(|v| !v.is_finite())) {
        return Err(DiscoveryError::data_msg("the MAG fit needs complete finite columns"));
    }
    let means: Vec<f64> = columns.iter().map(|c| c.iter().sum::<f64>() / n as f64).collect();
    let mut s = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            s[i * p + j] = (0..n)
                .map(|row| (columns[i][row] - means[i]) * (columns[j][row] - means[j]))
                .sum::<f64>()
                / n as f64;
        }
    }
    Ok((s, n))
}

#[cfg(test)]
mod tests {
    use antecedent_core::{CausalRng, ExecutionContext};
    use antecedent_data::{TableView, TabularData};

    use super::*;

    #[test]
    fn pooled_class_frequencies_keep_sorted_classes_and_chain_agreement() {
        let graph = Mixed { p: 2, links: vec![Link::None] };
        let representatives = HashMap::from([(9, graph.clone()), (3, graph)]);
        let counts = [HashMap::from([(3, 3), (9, 1)]), HashMap::from([(3, 1), (9, 3)])];
        let (signatures, pooled, agreement) =
            pooled_class_frequencies(&representatives, &counts).unwrap();
        assert_eq!(signatures, vec![3, 9]);
        assert_eq!(pooled, vec![0.5, 0.5]);
        assert_eq!(agreement.to_bits(), 0.25_f64.to_bits());
        assert!(pooled_class_frequencies(&representatives, &[HashMap::new()]).is_err());
    }

    fn normal(rng: &mut CausalRng) -> f64 {
        let u1 = rng.next_f64().max(1e-12);
        let u2 = rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn table(columns: &[(&str, Vec<f64>)]) -> (TabularData, Vec<VariableId>) {
        let data =
            TabularData::from_f64_columns(columns.iter().map(|(n, v)| (*n, v.as_slice()))).unwrap();
        let ids = data.schema().variables().iter().map(|v| v.id).collect();
        (data, ids)
    }

    #[test]
    fn pag_completion_charges_work_and_observes_cancellation() {
        let graph = Mixed { p: 3, links: vec![Link::None; 3] };
        let reach = graph.reach();
        let signature = graph.signature(&reach);
        let ctx = ExecutionContext::for_tests(1);
        let mut budget = CompletionBudget { remaining: 100_000, ctx: &ctx };
        assert_eq!(completion_signature(&graph, &reach, &mut budget).unwrap(), signature);
        assert_eq!(completion_maximal(&graph, &reach, &mut budget).unwrap(), graph.maximal(&reach));
        let mut exhausted = CompletionBudget { remaining: 0, ctx: &ctx };
        assert!(matches!(complete_class(&graph, &mut exhausted), Err(DiscoveryError::Resource(_))));
        let cancelled = ExecutionContext::for_tests(1);
        cancelled.cancellation.cancel();
        let mut budget = CompletionBudget { remaining: 100_000, ctx: &cancelled };
        assert!(matches!(complete_class(&graph, &mut budget), Err(DiscoveryError::Cancelled)));
    }

    /// The graphical criterion and the bucket by adjacencies and unshielded colliders split
    /// the MAGs on two to four nodes into the same classes as the m-separation signature (on
    /// four nodes, pairs over one skeleton; every pair below that), and
    /// completing a class from each three-node seed finds the graphs the signature found.
    #[test]
    fn the_markov_equivalence_criterion_partitions_mags_as_the_signature_does() {
        for p in 2..=4 {
            let mags = enumerate_mags(p);
            let pags: Vec<Pag> = mags.iter().map(Mixed::to_pag).collect();
            let signatures: Vec<u128> = mags.iter().map(|m| m.signature(&m.reach())).collect();
            let skeleton = |m: &Mixed| -> Vec<bool> {
                m.links.iter().map(|&link| link != Link::None).collect()
            };
            for i in 0..mags.len() {
                for j in 0..mags.len() {
                    let same = signatures[i] == signatures[j];
                    // Different adjacencies never share a signature; the criterion's own
                    // adjacency check is exercised on every pair up to three nodes.
                    if p == 4 && skeleton(&mags[i]) != skeleton(&mags[j]) {
                        assert!(!same);
                        continue;
                    }
                    assert_eq!(mags_markov_equivalent(&pags[i], &pags[j]), same, "p = {p}");
                    if same {
                        assert_eq!(
                            mags[i].skeleton_and_colliders(),
                            mags[j].skeleton_and_colliders()
                        );
                    }
                }
            }
        }
        let ctx = ExecutionContext::for_tests(1);
        let mags = enumerate_mags(3);
        for seed in &mags {
            let signature = seed.signature(&seed.reach());
            let mut budget = CompletionBudget { remaining: u128::MAX, ctx: &ctx };
            let (members, complete) = complete_class(seed, &mut budget).unwrap();
            assert!(complete);
            let mut got: Vec<Vec<u8>> = members.iter().map(Mixed::code).collect();
            // The exploration as it was: the same moves, a candidate kept when its signature
            // is the seed's.
            let mut want = vec![seed.code()];
            let mut frontier = vec![seed.clone()];
            while let Some(current) = frontier.pop() {
                for pair in 0..current.links.len() {
                    for &link in &LINKS {
                        let mut candidate = current.clone();
                        candidate.links[pair] = link;
                        if want.contains(&candidate.code()) {
                            continue;
                        }
                        let reach = candidate.reach();
                        if candidate.ancestral(&reach)
                            && candidate.maximal(&reach)
                            && candidate.signature(&reach) == signature
                        {
                            want.push(candidate.code());
                            frontier.push(candidate);
                        }
                    }
                }
            }
            got.sort();
            want.sort();
            assert_eq!(got, want);
        }
    }

    /// Solving the coefficient update one district at a time gives the joint solve bit for
    /// bit (up to the sign of an exact zero, which `I - B` folds), refusals included, on every
    /// MAG over four nodes, with an error covariance that has an entry on every bidirected
    /// edge and covariances of independent, collinear and zero-variance columns.
    #[test]
    fn the_district_solve_matches_the_joint_solve_bit_for_bit() {
        let p = 4;
        let mut rng = CausalRng::from_seed(41);
        let mut covariances = Vec::new();
        for kind in 0..4 {
            let rows = 30;
            let mut columns = vec![vec![0.0; rows]; p];
            for row in 0..rows {
                for column in 0..p {
                    columns[column][row] = normal(&mut rng);
                }
                match kind {
                    1 => columns[3][row] = columns[0][row] - 2.0 * columns[1][row],
                    2 => columns[2][row] = 0.0,
                    _ => {}
                }
            }
            let mut s = vec![0.0; p * p];
            for a in 0..p {
                for c in 0..p {
                    s[a * p + c] =
                        (0..rows).map(|r| columns[a][r] * columns[c][r]).sum::<f64>() / 30.0;
                }
            }
            covariances.push(s);
        }
        let mut refused = 0;
        for graph in enumerate_mags(p) {
            let free_b: Vec<(usize, usize)> = (0..p)
                .flat_map(|i| (0..p).filter(move |&k| k != i).map(move |k| (i, k)))
                .filter(|&(i, k)| graph.directed(k, i))
                .collect();
            let groups = district_groups(&graph, &free_b);
            let mut omega = vec![0.0; p * p];
            for a in 0..p {
                omega[a * p + a] = [2.0, 2.25, 2.5, 2.75][a];
                for c in 0..p {
                    if graph.bidirected(a, c) {
                        omega[a * p + c] = 0.3;
                    }
                }
            }
            let (lambda, _) = invert_spd(&omega, p).unwrap();
            for s in &covariances {
                let joint = gls_coefficients_joint(&free_b, &lambda, s, p);
                let district = gls_coefficients(&free_b, &groups, &lambda, s, p);
                refused += usize::from(joint.is_none());
                // `0.0 - x` is how a coefficient enters the fit (`I - B`); it folds the sign
                // of an exact zero, the one thing a skipped `± 0` term can change.
                let bits = |v: Option<Vec<f64>>| {
                    v.map(|v| v.into_iter().map(|x| (0.0 - x).to_bits()).collect::<Vec<_>>())
                };
                assert_eq!(bits(district), bits(joint), "{graph:?}");
            }
        }
        assert!(refused > 0, "the collinear and zero columns exercise the refusal");
    }

    #[test]
    fn two_node_mags_are_the_four_edge_types_and_three_are_equivalent() {
        let mags = enumerate_mags(2);
        assert_eq!(mags.len(), 4);
        let signatures: std::collections::HashSet<u128> =
            mags.iter().map(|m| m.signature(&m.reach())).collect();
        // The empty graph separates the pair; the three adjacent graphs share no statement.
        assert_eq!(signatures.len(), 2);
    }

    #[test]
    fn every_enumerated_graph_is_ancestral_and_maximal() {
        for p in 2..=3 {
            for graph in enumerate_mags(p) {
                assert!(graph.ancestral(&graph.reach()));
                assert!(graph.maximal(&graph.reach()));
            }
        }
        // Three nodes have the 25 DAGs among their maximal ancestral graphs.
        let dags = enumerate_mags(3)
            .iter()
            .filter(|g| (0..3).all(|a| (a + 1..3).all(|b| !g.bidirected(a, b))))
            .count();
        assert_eq!(dags, 25);
    }

    #[test]
    fn the_empty_graph_fits_to_the_marginal_variances() {
        let mut rng = CausalRng::from_seed(3);
        let x: Vec<f64> = (0..500).map(|_| normal(&mut rng)).collect();
        let y: Vec<f64> = (0..500).map(|_| 2.0 * normal(&mut rng)).collect();
        let n = 500usize;
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let var = |v: &[f64]| v.iter().map(|a| (a - mean(v)).powi(2)).sum::<f64>() / v.len() as f64;
        let cov =
            x.iter().zip(&y).map(|(a, b)| (a - mean(&x)) * (b - mean(&y))).sum::<f64>() / n as f64;
        let s = [var(&x), cov, cov, var(&y)];
        let empty = Mixed { p: 2, links: vec![Link::None] };
        let expected = -0.5
            * n as f64
            * (2.0 * (2.0 * std::f64::consts::PI).ln() + s[0].ln() + s[3].ln() + 2.0)
            - 0.5 * 2.0 * (n as f64).ln();
        assert!((mag_bic(&empty, &s, n).unwrap() - expected).abs() < 1e-6);
        // The three adjacent graphs are saturated and tie.
        let scores: Vec<f64> = [Link::Forward, Link::Backward, Link::Both]
            .iter()
            .map(|&link| mag_bic(&Mixed { p: 2, links: vec![link] }, &s, n).unwrap())
            .collect();
        assert!((scores[0] - scores[1]).abs() < 1e-6);
        assert!((scores[0] - scores[2]).abs() < 1e-5, "{scores:?}");
    }

    #[test]
    fn a_chain_is_one_circle_class_and_a_collider_is_directed() {
        let mut rng = CausalRng::from_seed(21);
        let n = 2500;
        let a: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let b: Vec<f64> = a.iter().map(|a| 0.9 * a + 0.5 * normal(&mut rng)).collect();
        let c: Vec<f64> = b.iter().map(|b| 0.9 * b + 0.5 * normal(&mut rng)).collect();
        let (data, ids) = table(&[("a", a.clone()), ("b", b.clone()), ("c", c)]);
        let ctx = ExecutionContext::for_tests(1);
        let chain = exact_pag_posterior(&data, &ids, &ctx).unwrap();
        assert_eq!(chain.atom_kind(), GraphPosteriorAtomKind::Pag);
        let top = (0..chain.n_graphs())
            .max_by(|&i, &j| chain.weights()[i].total_cmp(&chain.weights()[j]))
            .unwrap();
        assert!(chain.weights()[top] > 0.8, "{:?}", chain.weights());
        let atom = chain.atoms()[top].clone();
        assert!(atom.has_edge(3, 0, 1) && atom.has_edge(3, 1, 0));
        assert!(atom.has_edge(3, 1, 2) && atom.has_edge(3, 2, 1));
        assert!(!atom.has_edge(3, 0, 2) && !atom.has_edge(3, 2, 0));
        let circles = chain.mark_atom(top);
        assert!(circles.has_edge(3, 0, 1) && circles.has_edge(3, 1, 0));

        let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let z: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let y: Vec<f64> = x.iter().zip(&z).map(|(x, z)| x + z + 0.5 * normal(&mut rng)).collect();
        let (data, ids) = table(&[("x", x), ("y", y), ("z", z)]);
        let collider = exact_pag_posterior(&data, &ids, &ctx).unwrap();
        let top = (0..collider.n_graphs())
            .max_by(|&i, &j| collider.weights()[i].total_cmp(&collider.weights()[j]))
            .unwrap();
        let atom = collider.atoms()[top].clone();
        // x o-> y <-o z: the bidirected variants of the two edges are Markov equivalent to the
        // directed ones, so their tails are circles.
        assert!(atom.has_edge(3, 0, 1) && !atom.has_edge(3, 1, 0));
        assert!(atom.has_edge(3, 2, 1) && !atom.has_edge(3, 1, 2));
        let circles = collider.mark_atom(top);
        assert!(circles.has_edge(3, 0, 1) && circles.has_edge(3, 2, 1));
        assert!(!circles.has_edge(3, 1, 0) && !circles.has_edge(3, 1, 2));
    }

    #[test]
    fn the_sampler_finds_the_exact_posterior_of_a_small_graph_and_scales_past_four_variables() {
        let mut rng = CausalRng::from_seed(5);
        let n = 1500;
        let a: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let b: Vec<f64> = a.iter().map(|a| 0.9 * a + 0.5 * normal(&mut rng)).collect();
        let c: Vec<f64> = b.iter().map(|b| 0.9 * b + 0.5 * normal(&mut rng)).collect();
        let (data, ids) = table(&[("a", a.clone()), ("b", b.clone()), ("c", c.clone())]);
        let ctx = ExecutionContext::for_tests(2);
        let schedule = PagMcmcSchedule { chains: 2, warmup: 300, draws: 2000, thin: 1 };
        let sampled = pag_posterior_mcmc(&data, &ids, schedule, &ctx).unwrap();
        let exact = exact_pag_posterior(&data, &ids, &ctx).unwrap();
        let top = |g: &GraphPosterior| {
            let at = (0..g.n_graphs())
                .max_by(|&i, &j| g.weights()[i].total_cmp(&g.weights()[j]))
                .unwrap();
            (g.atoms()[at].clone(), g.mark_atom(at))
        };
        assert_eq!(top(&sampled), top(&exact));
        // Five variables: a chain with an independent fifth and fourth variable.
        let d: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let e: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
        let (wide, ids) = table(&[("a", a), ("b", b), ("c", c), ("d", d), ("e", e)]);
        let small = PagMcmcSchedule { chains: 2, warmup: 200, draws: 800, thin: 1 };
        let posterior = pag_posterior_mcmc(&wide, &ids, small, &ctx).unwrap();
        assert_eq!(posterior.atom_kind(), GraphPosteriorAtomKind::Pag);
        let mass: f64 = posterior.weights().iter().sum();
        assert!((mass - 1.0).abs() < 1e-9);
        assert!(
            pag_posterior_mcmc(&wide, &ids, PagMcmcSchedule { chains: 1, ..small }, &ctx).is_err()
        );
    }

    #[test]
    #[ignore = "PAG sampler timing and exact replay"]
    fn pag_sampler_benchmark() {
        use antecedent_core::{CanonicalWriter, SemanticDigest};
        use std::time::Instant;

        let mut rng = CausalRng::from_seed(21);
        let a: Vec<_> = (0..1000).map(|_| normal(&mut rng)).collect();
        let b: Vec<_> = a.iter().map(|a| 0.9 * a + 0.5 * normal(&mut rng)).collect();
        let c: Vec<_> = b.iter().map(|b| 0.9 * b + 0.5 * normal(&mut rng)).collect();
        let d: Vec<_> = (0..a.len()).map(|_| normal(&mut rng)).collect();
        let e: Vec<_> = (0..a.len()).map(|_| normal(&mut rng)).collect();
        let (data, ids) = table(&[("a", a), ("b", b), ("c", c), ("d", d), ("e", e)]);
        let ctx = ExecutionContext::for_tests(2);
        let schedule = PagMcmcSchedule { chains: 4, warmup: 200, draws: 2000, thin: 2 };
        for round in 0..8 {
            let begin = Instant::now();
            let result = pag_posterior_mcmc(&data, &ids, schedule, &ctx).unwrap();
            let elapsed = begin.elapsed().as_nanos();
            let mut record = CanonicalWriter::new("antecedent.bench.pag_mcmc");
            record.text(&format!("{result:?}"));
            let digest = SemanticDigest::from_bytes(record.finish());
            println!("PAG_SAMPLER {round} {elapsed} {digest}");
        }
    }

    #[test]
    fn the_sampler_work_limit_comes_from_the_context() {
        let schedule = PagMcmcSchedule::default();
        let ctx = ExecutionContext::for_tests(1);
        assert!(schedule.work(8) <= mcmc_work_ceiling(&ctx), "eight variables fit the default run");
        let tight = ctx.with_fit_work_limit(u64::try_from(schedule.work(8) - 1).unwrap());
        assert!(schedule.work(8) > mcmc_work_ceiling(&tight), "a tighter limit refuses them");
        let (data, ids) =
            table(&[("a", vec![0.0, 1.0, 2.0, 3.0]), ("b", vec![1.0, 0.5, 2.0, 1.0])]);
        let tiny = ctx.with_fit_work_limit(1);
        assert!(matches!(
            pag_posterior_mcmc(&data, &ids, PagMcmcSchedule::default(), &tiny),
            Err(DiscoveryError::Resource(_))
        ));
    }
}
