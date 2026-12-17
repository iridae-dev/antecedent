//! Graph-weighted effect envelopes.
//!
//! Aggregates per-graph effect posteriors using [`WeightedGraphSamples`].
//! Published moments and draws are the identified-atom BMA (`P(τ | identified)`).
//! Unidentified mass is a separate, non-renormalized axis on the result and is
//! never redistributed into that effect posterior. The aggregators see only
//! identification flags, so atoms a latency tier flagged out of a subsample land
//! in `unidentified_mass` here; callers that subsample move that share to
//! [`CausalPosterior::subsampled_out_mass`].
//! [`aggregate_mixture_functional_envelope`] instead publishes the posterior of
//! the frozen-weight mixture functional, for equivalence-class envelopes whose
//! weights the data cannot update.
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

use std::sync::Arc;

use antecedent_core::canonical_order::TotalReal;
use antecedent_stats::result_law::canonical_weight_sum;

use antecedent_core::{
    Assumption, AssumptionRecord, AssumptionScope, AssumptionSet, AssumptionSource,
    AssumptionStatus, CausalRng, IdentificationStatus, ParametricAssumption,
};
use antecedent_prob::{
    GraphIdentFlag, InferenceDiagnostics, PosteriorDraws, PosteriorQuantityKind, PosteriorSchema,
    WeightedGraphSamples,
};

use crate::bayesian::CausalPosterior;
use crate::error::EstimationError;

/// Options for envelope aggregation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EnvelopeOptions {
    /// Request to publish a full-support mixture after dropping unidentified
    /// mass. That claim is refused when unidentified mass is present: the
    /// published effect stays `P(τ | identified)` and unidentified mass remains
    /// a separate axis. Default `false` keeps that honest split.
    pub renormalize_identified_only: bool,
}

/// The identification an envelope reports: graph dependence when unidentified mass is
/// retained beside identified mass, the atoms' own status when all mass is identified, and
/// never stronger than `atom_status`, the weakest status of the atoms flagged identified.
fn envelope_status(
    identified_mass: f64,
    retained_unidentified: f64,
    atom_status: IdentificationStatus,
) -> IdentificationStatus {
    let mixture = if identified_mass > 0.0
        && retained_unidentified > antecedent_core::POSTERIOR_MASS_TOLERANCE
    {
        IdentificationStatus::GraphDependent
    } else if identified_mass > 0.0 {
        IdentificationStatus::NonparametricallyIdentified
    } else {
        IdentificationStatus::NotIdentified
    };
    if atom_status.strength_rank() < mixture.strength_rank() { atom_status } else { mixture }
}

/// One graph's scalar effect posterior (columnar draws of a single effect).
#[derive(Clone, Debug)]
pub struct GraphEffectDraws {
    /// Opaque key matching [`WeightedGraphSamples::graph_keys`].
    pub graph_key: u64,
    /// Effect draws (length = `n_draws`).
    pub effect_draws: Arc<[f64]>,
}

/// Aggregate per-graph effect posteriors into a mixture envelope.
///
/// Every atom flagged [`GraphIdentFlag::Identified`] is read as the flag documents it:
/// nonparametrically identified under its graph. A caller whose identified atoms were
/// identified only under parametric or prior restrictions, or only partially, states that
/// with [`aggregate_effect_envelope_with_atom_status`], so the envelope never reports a
/// stronger identification than its atoms established.
///
/// # Errors
///
/// Invalid weights, missing/duplicate draws, non-finite or empty draws,
/// incompatible shapes, or unrepresentable moments.
pub fn aggregate_effect_envelope(
    graphs: &WeightedGraphSamples,
    per_graph: &[GraphEffectDraws],
    diagnostics: InferenceDiagnostics,
    options: EnvelopeOptions,
) -> Result<CausalPosterior, EstimationError> {
    aggregate_effect_envelope_with_atom_status(
        graphs,
        per_graph,
        diagnostics,
        options,
        IdentificationStatus::NonparametricallyIdentified,
    )
}

/// [`aggregate_effect_envelope`] when the caller's identified atoms carry a weaker status
/// than the flag's nonparametric identification: `atom_status` is the weakest status of the
/// atoms it flagged identified. The envelope's status is never stronger than it: a fully
/// identified envelope reports `atom_status`, and an envelope with unidentified mass
/// reports the weaker of graph dependence and `atom_status`.
///
/// # Errors
///
/// As [`aggregate_effect_envelope`].
///
/// Moments are exact for the supplied empirical component posteriors (up to
/// floating-point error). Quantiles use reproducible finite Monte Carlo draws;
/// they are not exact quantiles of the weighted empirical mixture.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the product is a uniform draw in [0, 1) times the draw count, so it is below n_draws; the index is additionally clamped to n_draws - 1"
)]
#[allow(
    clippy::cast_sign_loss,
    reason = "the product is a non-negative uniform draw in [0, 1) scaled by the draw count"
)]
#[allow(
    clippy::too_many_lines,
    reason = "one aggregation: canonicalize atoms by graph key, build the mixture draws and exact moments, then assemble the envelope; the stages share the combined atoms"
)]
pub fn aggregate_effect_envelope_with_atom_status(
    graphs: &WeightedGraphSamples,
    per_graph: &[GraphEffectDraws],
    diagnostics: InferenceDiagnostics,
    options: EnvelopeOptions,
    atom_status: IdentificationStatus,
) -> Result<CausalPosterior, EstimationError> {
    if graphs.n_samples == 0 {
        return Err(EstimationError::stats_msg("empty graph ensemble"));
    }
    if graphs.weights.len() != graphs.n_samples
        || graphs.identified.len() != graphs.n_samples
        || graphs.graph_keys.len() != graphs.n_samples
        || graphs.weights.iter().any(|weight| !weight.is_finite() || *weight < 0.0)
    {
        return Err(EstimationError::stats_msg("invalid graph ensemble shape or weights"));
    }
    let mut by_key = std::collections::HashMap::new();
    for graph in per_graph {
        if by_key.insert(graph.graph_key, graph).is_some() {
            return Err(EstimationError::stats_msg("duplicate per-graph effect draws"));
        }
    }
    // Every sum of weights adds its addends in ascending order, so the result does not depend
    // on how the atoms were listed.
    let total = canonical_weight_sum(graphs.weights.iter().copied());
    if !total.is_finite() || total <= 0.0 {
        return Err(EstimationError::stats_msg("non-positive or non-finite total weight"));
    }
    let unidentified_mass = canonical_weight_sum(
        graphs
            .weights
            .iter()
            .zip(graphs.identified.iter())
            .filter(|(_, flag)| **flag == GraphIdentFlag::Unidentified)
            .map(|(weight, _)| *weight),
    );
    // Sum directly: total - unidentified loses tiny positive identified mass.
    let identified_mass = canonical_weight_sum(
        graphs
            .weights
            .iter()
            .zip(graphs.identified.iter())
            .filter(|(_, flag)| **flag == GraphIdentFlag::Identified)
            .map(|(weight, _)| *weight),
    );
    if identified_mass <= 0.0 {
        return Err(EstimationError::stats_msg("no identified mass for effect envelope"));
    }
    if options.renormalize_identified_only && unidentified_mass > 0.0 {
        return Err(EstimationError::stats_msg(
            "renormalize_identified_only refuses to publish a 100% mixture after dropping \
             unidentified mass; E[τ] and draws stay P(τ | identified) and unidentified mass \
             is retained as a separate axis",
        ));
    }
    let retained_unidentified = unidentified_mass / total;
    let mut n_draws = None;
    for i in 0..graphs.n_samples {
        if graphs.identified[i] != GraphIdentFlag::Identified || graphs.weights[i] == 0.0 {
            continue;
        }
        let key = graphs.graph_keys[i];
        let graph = by_key.get(&key).ok_or_else(|| {
            EstimationError::stats_msg(format!("missing effect draws for graph key {key}"))
        })?;
        if graph.effect_draws.is_empty() || graph.effect_draws.iter().any(|x| !x.is_finite()) {
            return Err(EstimationError::stats_msg("effect draws must be nonempty and finite"));
        }
        match n_draws {
            None => n_draws = Some(graph.effect_draws.len()),
            Some(n) if n != graph.effect_draws.len() => {
                return Err(EstimationError::stats_msg("per-graph effect draw counts differ"));
            }
            _ => {}
        }
    }
    let n_draws = n_draws.unwrap_or(0);

    // Canonicalize by graph key so the posterior is invariant to atom input order.
    // Repeated graph keys (for example, repeated MCMC samples) contribute their
    // combined posterior mass.
    let mut identified_atoms = Vec::<(u64, TotalReal)>::new();
    for i in 0..graphs.n_samples {
        if graphs.identified[i] != GraphIdentFlag::Identified || graphs.weights[i] == 0.0 {
            continue;
        }
        identified_atoms.push((graphs.graph_keys[i], TotalReal(graphs.weights[i])));
    }
    // Ordered by key, then by weight, so the weights of one key are added in ascending order.
    let identified_atoms = antecedent_core::canonical_order::multiset(identified_atoms);
    let mut combined = Vec::<(u64, f64)>::with_capacity(identified_atoms.len());
    for (key, TotalReal(weight)) in identified_atoms {
        match combined.last_mut() {
            Some((last_key, last_weight)) if *last_key == key => *last_weight += weight,
            _ => combined.push((key, weight)),
        }
    }

    // Ordinary Bayesian model averaging is a mixture distribution: each draw
    // first samples the graph model, then samples that graph's effect posterior.
    // Averaging aligned draw indices across graphs would impose an arbitrary
    // cross-model coupling and erase between-graph variance.
    let mut cumulative = 0.0;
    let cdf = combined
        .iter()
        .map(|(_, weight)| {
            cumulative += weight / identified_mass;
            cumulative
        })
        .collect::<Vec<_>>();
    // A fixed stream preserves this API's deterministic, atom-order-invariant
    // contract. These are pseudo-random mixture draws, not aligned averages or
    // deterministic thinning of potentially ordered within-model draws.
    let mut rng = CausalRng::from_seed(0x454E_5645_4C4F_5045);
    let _admitted = crate::util::admit_bound_array::<f64>(n_draws, 1)?;
    let mut mixture = Vec::with_capacity(n_draws);
    for _ in 0..n_draws {
        let target = rng.next_f64();
        let atom = cdf.partition_point(|mass| *mass <= target).min(combined.len() - 1);
        let graph_draws = &by_key[&combined[atom].0].effect_draws;
        let index = (rng.next_f64() * n_draws as f64) as usize;
        mixture.push(graph_draws[index.min(n_draws - 1)]);
    }

    // Exact moments of the supplied empirical component posteriors, conditional
    // on identification. Center before summing to avoid E[X²] - E[X]²
    // cancellation for large offsets with small within/between-model variation.
    let origin = by_key[&combined[0].0].effect_draws[0];
    let centered_mean = combined
        .iter()
        .map(|(key, weight)| {
            let values = &by_key[key].effect_draws;
            (weight / identified_mass)
                * values.iter().map(|x| (x - origin) / n_draws as f64).sum::<f64>()
        })
        .sum::<f64>();
    let exact_mean = origin + centered_mean;
    let variance = combined
        .iter()
        .map(|(key, weight)| {
            let values = &by_key[key].effect_draws;
            (weight / identified_mass)
                * values
                    .iter()
                    .map(|x| ((x - origin) - centered_mean).powi(2) / n_draws as f64)
                    .sum::<f64>()
        })
        .sum::<f64>();
    let exact_sd = variance.sqrt();
    if !exact_mean.is_finite() || !exact_sd.is_finite() {
        return Err(EstimationError::stats_msg("effect mixture moments overflow"));
    }

    let schema = PosteriorSchema {
        quantities: Arc::from([PosteriorQuantityKind::Effect { name: Arc::from("ate_envelope") }]),
    };
    let draws = PosteriorDraws::from_column_major(schema, n_draws, mixture)
        .map_err(EstimationError::from)?;
    // The published draws carry the exact mixture moments themselves (a one-step affine
    // correction of the Monte Carlo sample), so the summaries are the draws' own summaries and
    // a reader recomputing them from the draws gets the same numbers.
    let (draws, summaries) = moment_matched(&draws, exact_mean, Some(exact_sd))?;

    let identification = envelope_status(identified_mass, retained_unidentified, atom_status);

    let mut assumptions = AssumptionSet::new();
    assumptions.push(AssumptionRecord {
        assumption: Assumption::ParametricRestriction(ParametricAssumption {
            id: Arc::from("envelope.conditional_on_identification"),
            description: Arc::from(
                "Published effect moments and draws are E[τ | identified] (identified-atom BMA). \
                 Unidentified mass is retained as a separate, non-renormalized axis and is not \
                 redistributed into the effect mixture. This is not a full-support posterior.",
            ),
        }),
        source: AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from("estimate.aggregate_effect_envelope"),
        },
        scope: AssumptionScope::Estimation,
        status: AssumptionStatus::Declared,
    });

    Ok(CausalPosterior {
        subsampled_out_mass: 0.0,
        unevaluable_mass: 0.0,
        draws,
        summaries,
        identification,
        prior_sensitivity: None,
        conflict_summary: None,
        diagnostics,
        assumptions,
        unidentified_mass: retained_unidentified,
        early_stopped: false,
        treatment_contrast: None,
        preparation: None,
    })
}

/// Affinely correct a single-quantity draw set so that its own summaries carry `mean` and, when
/// given, `sd` (to rounding), and return those summaries. A draw set whose sample spread is zero
/// or undefined cannot be rescaled and keeps its own summaries apart from the location.
fn moment_matched(
    draws: &PosteriorDraws,
    mean: f64,
    sd: Option<f64>,
) -> Result<(PosteriorDraws, antecedent_prob::PosteriorSummary), EstimationError> {
    let own = draws.summarize();
    let (own_mean, own_sd) = (own.mean[0], own.sd[0]);
    let scale = match sd {
        Some(target) if own_sd.is_finite() && own_sd > 0.0 => target / own_sd,
        _ => 1.0,
    };
    if !own_mean.is_finite() || !scale.is_finite() {
        return Err(EstimationError::stats_msg("effect mixture moments overflow"));
    }
    let values: Vec<f64> = draws.values.iter().map(|x| mean + (x - own_mean) * scale).collect();
    let corrected = PosteriorDraws::from_column_major(draws.schema.clone(), draws.n_draws, values)
        .map_err(EstimationError::from)?;
    let summaries = corrected.summarize();
    Ok((corrected, summaries))
}

/// Posterior of the frozen-weight mixture functional `Σ_g w̄_g τ_g` over
/// identified envelope atoms that were fitted on the same rows.
///
/// [`aggregate_effect_envelope`] publishes the identified-atom BMA: each draw
/// first picks a completion, so its spread includes the disagreement *between*
/// completions. That is the right object when the weights are data-updated
/// graph probabilities. For a Markov-equivalence envelope the weights are a
/// frozen enumeration the data cannot update, and the reported number is the
/// mixture functional itself; its interval must describe uncertainty in that
/// functional, not the spread of completion-specific effects.
///
/// Draws are coupled across atoms with an empirical Gaussian copula (rank
/// matching, Iman–Conover): correlated standard normals with the atoms'
/// sampling correlation (`correlation`, row-major `k × k` in `per_graph`
/// order, e.g. from their influence functions on the shared rows) fix the
/// joint ranks, and each atom's own posterior draws are permuted onto those
/// ranks. Every atom keeps its exact marginal posterior (prior included);
/// identical estimands (correlation 1) move together. The mean equals the
/// BMA mean exactly; the SD is the empirical SD of the coupled mixture draws.
/// Unidentified mass stays a separate, non-renormalized axis.
///
/// # Errors
///
/// Everything [`aggregate_effect_envelope`] refuses, a correlation matrix of
/// the wrong size, or non-finite / out-of-range correlations.
pub fn aggregate_mixture_functional_envelope(
    graphs: &WeightedGraphSamples,
    per_graph: &[GraphEffectDraws],
    correlation: &[f64],
    diagnostics: InferenceDiagnostics,
) -> Result<CausalPosterior, EstimationError> {
    let mut posterior =
        aggregate_effect_envelope(graphs, per_graph, diagnostics, EnvelopeOptions::default())?;
    let k = per_graph.len();
    if correlation.len() != k * k
        || correlation.iter().any(|r| !r.is_finite() || r.abs() > 1.0 + 1e-9)
    {
        return Err(EstimationError::stats_msg(
            "mixture-functional coupling needs a finite k×k correlation over the fitted atoms",
        ));
    }
    let mut listed: Vec<Vec<f64>> = vec![Vec::new(); k];
    // First match, the same atom `position` returned. Duplicates are already refused.
    let mut key_at = std::collections::HashMap::with_capacity(k);
    for (pos, graph) in per_graph.iter().enumerate() {
        key_at.entry(graph.graph_key).or_insert(pos);
    }
    for i in 0..graphs.n_samples {
        if graphs.identified[i] != GraphIdentFlag::Identified {
            continue;
        }
        if let Some(&pos) = key_at.get(&graphs.graph_keys[i]) {
            listed[pos].push(graphs.weights[i]);
        }
    }
    // Each atom's weights, and then the atoms' masses, are added in ascending order.
    let weights: Vec<f64> = listed.into_iter().map(canonical_weight_sum).collect();
    let mass = canonical_weight_sum(weights.iter().copied());
    if mass <= 0.0 {
        return Err(EstimationError::stats_msg("no identified mass for effect envelope"));
    }
    let atoms: Vec<(f64, &[f64])> = weights
        .iter()
        .zip(per_graph)
        .map(|(w, g)| (w / mass, g.effect_draws.as_ref()))
        .filter(|(w, _)| *w > 0.0)
        .collect();
    let kept: Vec<usize> = (0..k).filter(|&g| weights[g] > 0.0).collect();
    let sub: Vec<f64> =
        kept.iter().flat_map(|&a| kept.iter().map(move |&b| correlation[a * k + b])).collect();
    let mixture = couple_mixture_functional_draws(&atoms, &sub, 0x4D49_5846_554E_4354)?;
    let mean = posterior.summaries.mean[0];
    let schema = posterior.draws.schema.clone();
    let coupled = PosteriorDraws::from_column_major(schema, mixture.len(), mixture)
        .map_err(EstimationError::from)?;
    // Centre the coupled draws on the frozen-weight mean; the spread stays the draws' own.
    let (draws, summaries) = moment_matched(&coupled, mean, None)?;
    posterior.draws = draws;
    posterior.summaries = summaries;
    let mut assumptions = AssumptionSet::new();
    assumptions.push(AssumptionRecord {
        assumption: Assumption::ParametricRestriction(ParametricAssumption {
            id: Arc::from("envelope.mixture_functional"),
            description: Arc::from(
                "Published effect draws are the posterior of the frozen-weight mixture \
                 functional sum_g w_g tau_g over identified completions (each completion's \
                 own posterior, coupled across completions by their sampling correlation on \
                 the shared rows). They are not a distribution over completion-specific \
                 effects. Unidentified mass is retained as a separate, non-renormalized axis.",
            ),
        }),
        source: AssumptionSource::AlgorithmDefault {
            algorithm: Arc::from("estimate.aggregate_mixture_functional_envelope"),
        },
        scope: AssumptionScope::Estimation,
        status: AssumptionStatus::Declared,
    });
    posterior.assumptions = assumptions;
    Ok(posterior)
}

/// Slack for rounding when checking that a coupling matrix is a correlation.
const PSD_TOLERANCE: f64 = crate::util::CORRELATION_PSD_TOLERANCE;

/// Rank-coupled mixture draws `Σ_g w_g τ_g^(d)` (weights already normalized).
///
/// # Errors
///
/// Empty or ragged draws, or a correlation that is the wrong size, asymmetric,
/// off the unit diagonal, or not positive semidefinite.
pub(crate) fn couple_mixture_functional_draws(
    atoms: &[(f64, &[f64])],
    correlation: &[f64],
    seed: u64,
) -> Result<Vec<f64>, EstimationError> {
    let k = atoms.len();
    if k == 0 || correlation.len() != k * k {
        return Err(EstimationError::stats_msg("coupling needs atoms and a k×k correlation"));
    }
    let n = atoms[0].1.len();
    if n == 0 || atoms.iter().any(|(_, d)| d.len() != n) {
        return Err(EstimationError::stats_msg("coupled atoms need equal, nonempty draw counts"));
    }
    for i in 0..k {
        if (correlation[i * k + i] - 1.0).abs() > PSD_TOLERANCE {
            return Err(EstimationError::stats_msg(
                "coupling correlation must have a unit diagonal",
            ));
        }
        for j in 0..i {
            if (correlation[i * k + j] - correlation[j * k + i]).abs() > PSD_TOLERANCE {
                return Err(EstimationError::stats_msg("coupling correlation must be symmetric"));
            }
        }
    }
    // Positive-semidefinite Cholesky (the kernel's PSD variant). A zero pivot marks an atom
    // that is a linear function of earlier ones (e.g. an identical estimand) and is fine,
    // but only if everything below it is consistent with that; a clearly negative Schur
    // complement means the matrix is not a correlation, and truncating it would couple the
    // atoms under a dependence other than the one supplied.
    let mut l = vec![0.0; k * k];
    antecedent_kernels::cholesky::cholesky_psd_into(correlation, k, PSD_TOLERANCE, &mut l)
        .map_err(|_| {
            EstimationError::stats_msg("coupling correlation is not positive semidefinite")
        })?;
    let mut rng = CausalRng::from_seed(seed);
    let mut normal = move || antecedent_kernels::standard_normal(&mut rng);
    let mut latent = vec![0.0; n * k];
    let mut e = vec![0.0; k];
    for d in 0..n {
        for x in &mut e {
            *x = normal();
        }
        for i in 0..k {
            latent[d * k + i] = (0..=i).map(|p| l[i * k + p] * e[p]).sum();
        }
    }
    let mut mixture = vec![0.0; n];
    let mut order: Vec<usize> = (0..n).collect();
    for (g, (w, draws)) in atoms.iter().enumerate() {
        let mut sorted = draws.to_vec();
        sorted.sort_by(f64::total_cmp);
        order.sort_by(|&a, &b| latent[a * k + g].total_cmp(&latent[b * k + g]));
        for (rank, &d) in order.iter().enumerate() {
            mixture[d] += w * sorted[rank];
        }
    }
    Ok(mixture)
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_prob::InferenceDiagnostics;

    #[test]
    fn indefinite_asymmetric_or_non_unit_diagonal_coupling_is_refused() {
        let n = 64;
        let a: Vec<f64> = (0..n).map(f64::from).collect();
        let atoms3: Vec<(f64, &[f64])> = vec![(1.0 / 3.0, &a), (1.0 / 3.0, &a), (1.0 / 3.0, &a)];
        // rho12 = rho13 = 0.9, rho23 = -0.9: the third Schur complement is 1 - 0.81 - 1.7^2/0.19 < 0.
        let indefinite = [1.0, 0.9, 0.9, 0.9, 1.0, -0.9, 0.9, -0.9, 1.0];
        // Zero pivot at the second atom with a column below it that no factor can reproduce.
        let zero_pivot = [1.0, 1.0, 0.5, 1.0, 1.0, 0.2, 0.5, 0.2, 1.0];
        for bad in [indefinite, zero_pivot] {
            let err = couple_mixture_functional_draws(&atoms3, &bad, 1).unwrap_err();
            assert!(err.to_string().contains("not positive semidefinite"), "{err}");
        }
        let atoms2: Vec<(f64, &[f64])> = vec![(0.5, &a), (0.5, &a)];
        let asymmetric = couple_mixture_functional_draws(&atoms2, &[1.0, 0.5, 0.2, 1.0], 1);
        assert!(asymmetric.unwrap_err().to_string().contains("symmetric"));
        let bad_diagonal = couple_mixture_functional_draws(&atoms2, &[2.0, 0.5, 0.5, 1.0], 1);
        assert!(bad_diagonal.unwrap_err().to_string().contains("unit diagonal"));
        // A rank-deficient but valid correlation is still accepted.
        assert!(couple_mixture_functional_draws(&atoms2, &[1.0, 1.0, 1.0, 1.0], 1).is_ok());
    }

    #[test]
    fn coupled_mixture_keeps_marginals_and_tracks_correlation() {
        let n: usize = 4000;
        let a: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64 - 0.5).collect();
        let b: Vec<f64> = a.iter().map(|x| 3.0 * x + 1.0).collect();
        // Perfect coupling: the mixture is the quantile average.
        let perfect =
            couple_mixture_functional_draws(&[(0.5, &a), (0.5, &b)], &[1.0, 1.0, 1.0, 1.0], 7)
                .unwrap();
        let mut sorted = perfect.clone();
        sorted.sort_by(f64::total_cmp);
        for (i, v) in sorted.iter().enumerate() {
            assert!((v - 0.5 * (a[i] + b[i])).abs() < 1e-12);
        }
        // Independence shrinks the spread; perfect coupling does not.
        let sd = |v: &[f64]| {
            let m = v.iter().sum::<f64>() / v.len() as f64;
            (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt()
        };
        let independent =
            couple_mixture_functional_draws(&[(0.5, &a), (0.5, &b)], &[1.0, 0.0, 0.0, 1.0], 7)
                .unwrap();
        assert!(sd(&independent) < 0.8 * sd(&perfect));
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        assert!((mean(&independent) - mean(&perfect)).abs() < 1e-12);
    }

    fn aggregate(
        weights: Vec<f64>,
        values: Vec<Vec<f64>>,
    ) -> Result<CausalPosterior, EstimationError> {
        let keys = (0..weights.len() as u64).collect::<Vec<_>>();
        let mut graphs = WeightedGraphSamples::new(
            vec![1.0; weights.len()],
            vec![GraphIdentFlag::Identified; keys.len()],
            keys,
        )
        .unwrap();
        // Public fields can bypass constructor validation. Exercise the
        // aggregator's own validation, including for malformed ensembles.
        graphs.weights = weights.into();
        let per = values
            .into_iter()
            .enumerate()
            .map(|(key, values)| GraphEffectDraws {
                graph_key: key as u64,
                effect_draws: values.into(),
            })
            .collect::<Vec<_>>();
        aggregate_effect_envelope(
            &graphs,
            &per,
            InferenceDiagnostics::analytic("test"),
            EnvelopeOptions::default(),
        )
    }

    #[test]
    fn large_location_does_not_erase_small_mixture_variance() {
        let posterior =
            aggregate(vec![0.5, 0.5], vec![vec![1e12 - 1.0; 128], vec![1e12 + 1.0; 128]]).unwrap();
        // Exact mixture moments (mean 1e12, SD 1), carried by the published draws to within the
        // 1.2e-4 spacing of doubles at 1e12; the naive E[X^2] - E[X]^2 form loses all of it.
        assert!((posterior.summaries.mean[0] - 1e12).abs() < 1e-3);
        assert!((posterior.summaries.sd[0] - 1.0).abs() < 1e-3);
        assert_eq!(posterior.summaries, posterior.draws.summarize());
    }

    #[test]
    fn categorical_draws_do_not_alias_ordered_component_samples() {
        // A second, all-zero component is a point mass: `moment_matched`'s affine correction
        // (mean + (x - own_mean) * scale) shifts a point mass in its *entirety* to one side of
        // zero, in whichever direction cancels the raw Monte Carlo sample's finite-draw mean
        // bias — a property of the moment-matching step, not of the resampling this test means
        // to exercise. Use an anti-phase alternating component instead (still exact mean 0,
        // still exercises the same index-selection path into an ordered array), so every
        // component contributes both signs and the moment-matching shift cannot swing the
        // whole mixture to one side.
        let alternating = (0..4096).map(|i| if i % 2 == 0 { -1.0 } else { 1.0 }).collect();
        let anti_phase = (0..4096).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let posterior = aggregate(vec![0.5, 0.5], vec![alternating, anti_phase]).unwrap();
        let negatives = posterior.draws.values.iter().filter(|&&x| x < 0.0).count();
        let positives = posterior.draws.values.iter().filter(|&&x| x > 0.0).count();
        assert!((1900..2200).contains(&negatives), "negative mass: {negatives}");
        assert!((1900..2200).contains(&positives), "positive mass: {positives}");
    }

    #[test]
    fn invalid_weights_and_draws_are_errors() {
        for weight in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(aggregate(vec![weight, 1.0], vec![vec![1.0], vec![2.0]]).is_err());
        }
        for values in [vec![], vec![f64::NAN], vec![f64::INFINITY]] {
            assert!(aggregate(vec![1.0], vec![values]).is_err());
        }
        // A zero-probability atom needs no numerical posterior.
        assert!(aggregate(vec![1.0, 0.0], vec![vec![2.0]]).is_ok());
    }

    #[test]
    fn tiny_weights_preserve_mass_and_conditional_moments() {
        let graphs = WeightedGraphSamples::new(
            vec![1e-30, 1e-30],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
            vec![1, 2],
        )
        .unwrap();
        let per = [GraphEffectDraws { graph_key: 1, effect_draws: Arc::from([2.0, 4.0]) }];
        let posterior = aggregate_effect_envelope(
            &graphs,
            &per,
            InferenceDiagnostics::analytic("tiny"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        assert!((posterior.unidentified_mass - 0.5).abs() < 1e-12);
        assert!((posterior.summaries.mean[0] - 3.0).abs() < 1e-12);
        let imbalanced = WeightedGraphSamples::new(
            vec![1e-30, 1.0],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
            vec![1, 2],
        )
        .unwrap();
        assert!(
            aggregate_effect_envelope(
                &imbalanced,
                &per,
                InferenceDiagnostics::analytic("tiny"),
                EnvelopeOptions::default()
            )
            .is_ok()
        );
    }

    #[test]
    fn site_envelope_status_is_never_stronger_than_its_atoms() {
        let graphs = WeightedGraphSamples::new(
            vec![0.5, 0.5],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Identified],
            vec![1, 2],
        )
        .unwrap();
        let per = vec![
            GraphEffectDraws { graph_key: 1, effect_draws: Arc::from(vec![1.0; 64]) },
            GraphEffectDraws { graph_key: 2, effect_draws: Arc::from(vec![3.0; 64]) },
        ];
        let at = |status| {
            aggregate_effect_envelope_with_atom_status(
                &graphs,
                &per,
                InferenceDiagnostics::analytic("status"),
                EnvelopeOptions::default(),
                status,
            )
            .unwrap()
            .identification
        };
        // Atoms identified only under restrictions, or only partially, keep that status.
        for status in [
            IdentificationStatus::NonparametricallyIdentified,
            IdentificationStatus::IdentifiedUnderParametricRestrictions,
            IdentificationStatus::IdentifiedUnderPriorRestrictions,
            IdentificationStatus::PartiallyIdentified,
        ] {
            assert_eq!(at(status), status);
        }
        // The flag-only form reads the flag as nonparametric identification.
        let flagged = aggregate_effect_envelope(
            &graphs,
            &per,
            InferenceDiagnostics::analytic("status"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        assert_eq!(flagged.identification, IdentificationStatus::NonparametricallyIdentified);
        // Retained unidentified mass is graph dependence, or weaker when the atoms are.
        for (atoms, mass, expected) in [
            (
                IdentificationStatus::IdentifiedUnderParametricRestrictions,
                0.3,
                IdentificationStatus::GraphDependent,
            ),
            (IdentificationStatus::NotIdentified, 0.3, IdentificationStatus::NotIdentified),
            (IdentificationStatus::NotIdentified, 0.0, IdentificationStatus::NotIdentified),
            (
                IdentificationStatus::PartiallyIdentified,
                0.0,
                IdentificationStatus::PartiallyIdentified,
            ),
        ] {
            let status = envelope_status(0.7, mass, atoms);
            assert_eq!(status, expected);
            assert!(status.strength_rank() <= atoms.strength_rank());
        }
    }

    #[test]
    fn preserves_unidentified_mass_by_default() {
        let graphs = WeightedGraphSamples::new(
            vec![0.5, 0.3, 0.2],
            vec![
                GraphIdentFlag::Identified,
                GraphIdentFlag::Unidentified,
                GraphIdentFlag::Identified,
            ],
            vec![1, 2, 3],
        )
        .unwrap();
        let per = vec![
            GraphEffectDraws { graph_key: 1, effect_draws: Arc::from(vec![1.0; 4_096]) },
            GraphEffectDraws { graph_key: 3, effect_draws: Arc::from(vec![3.0; 4_096]) },
        ];
        let env = aggregate_effect_envelope(
            &graphs,
            &per,
            InferenceDiagnostics::analytic("envelope"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        assert!((env.unidentified_mass - 0.3).abs() < 1e-12);
        assert_eq!(env.identification, IdentificationStatus::GraphDependent);
        // E[τ | identified] = (0.5*1 + 0.2*3) / 0.7 is a mixture functional.
        let mean = env.summaries.mean[0];
        assert!((mean - 1.1 / 0.7).abs() < 1e-12);
        assert!(env.assumptions.entries.iter().any(|a| {
            matches!(
                &a.assumption,
                antecedent_core::Assumption::ParametricRestriction(p)
                    if p.id.as_ref() == "envelope.conditional_on_identification"
            )
        }));
    }

    #[test]
    fn categorical_mixing_retains_between_graph_variance() {
        let n_draws = 4_096;
        let graphs = WeightedGraphSamples::new(
            vec![0.5, 0.5],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Identified],
            vec![11, 22],
        )
        .unwrap();
        let per = vec![
            GraphEffectDraws { graph_key: 11, effect_draws: Arc::from(vec![0.0; n_draws]) },
            GraphEffectDraws { graph_key: 22, effect_draws: Arc::from(vec![10.0; n_draws]) },
        ];
        let posterior = aggregate_effect_envelope(
            &graphs,
            &per,
            InferenceDiagnostics::analytic("categorical"),
            EnvelopeOptions::default(),
        )
        .unwrap();

        assert!((posterior.summaries.mean[0] - 5.0).abs() < 1e-12);
        assert!(
            posterior.summaries.sd[0] > 4.9,
            "categorical graph mixing must retain between-graph variance"
        );
    }

    #[test]
    fn categorical_mixing_is_atom_order_invariant() {
        let graphs_a = WeightedGraphSamples::new(
            vec![0.25, 0.75],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Identified],
            vec![1, 2],
        )
        .unwrap();
        let graphs_b = WeightedGraphSamples::new(
            vec![0.75, 0.25],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Identified],
            vec![2, 1],
        )
        .unwrap();
        let per_a = vec![
            GraphEffectDraws { graph_key: 1, effect_draws: Arc::from(vec![1.0, 2.0, 3.0]) },
            GraphEffectDraws { graph_key: 2, effect_draws: Arc::from(vec![7.0, 8.0, 9.0]) },
        ];
        let per_b = per_a.iter().cloned().rev().collect::<Vec<_>>();
        let a = aggregate_effect_envelope(
            &graphs_a,
            &per_a,
            InferenceDiagnostics::analytic("order-a"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        let b = aggregate_effect_envelope(
            &graphs_b,
            &per_b,
            InferenceDiagnostics::analytic("order-b"),
            EnvelopeOptions::default(),
        )
        .unwrap();

        assert_eq!(a.draws.values.as_ref(), b.draws.values.as_ref());
        assert_eq!(a.unidentified_mass.to_bits(), b.unidentified_mass.to_bits());
    }

    /// The sums of weights add their addends in ascending order, so listing the atoms in any
    /// order gives bit-identical output even when the rounding of a different order would not.
    #[test]
    fn atom_order_does_not_change_a_single_bit() {
        use GraphIdentFlag::{Identified, Unidentified};
        let per_graph =
            vec![GraphEffectDraws { graph_key: 1, effect_draws: Arc::from(vec![1.0, 2.0, 3.0]) }];
        let run = |weights: Vec<f64>, flags: Vec<GraphIdentFlag>, keys: Vec<u64>| {
            let graphs = WeightedGraphSamples::new(weights, flags, keys).unwrap();
            aggregate_effect_envelope(
                &graphs,
                &per_graph,
                InferenceDiagnostics::analytic("order"),
                EnvelopeOptions::default(),
            )
            .unwrap()
        };
        let forward = run(
            vec![1e16, 1.0, 1.0, 1.0, 3.0],
            vec![Identified, Identified, Identified, Identified, Unidentified],
            vec![1, 1, 1, 1, 2],
        );
        let reversed = run(
            vec![3.0, 1.0, 1.0, 1.0, 1e16],
            vec![Unidentified, Identified, Identified, Identified, Identified],
            vec![2, 1, 1, 1, 1],
        );
        // Ascending: 1 + 1 + 1 + 3 + 1e16 is exactly 1e16 + 6; the unidentified share is 3 of it.
        let expected: f64 = 3.0 / (1e16 + 6.0);
        assert_eq!(forward.unidentified_mass.to_bits(), expected.to_bits());
        assert_eq!(reversed.unidentified_mass.to_bits(), expected.to_bits());
        assert_eq!(forward.draws.values.as_ref(), reversed.draws.values.as_ref());
    }

    /// The frozen-weight mixture functional adds each atom's weights and the atoms' masses in
    /// ascending order, so listing the sampled graphs in another order changes no bit.
    #[test]
    fn mixture_functional_atom_order_does_not_change_a_single_bit() {
        use GraphIdentFlag::Identified;
        let per_graph = vec![
            GraphEffectDraws { graph_key: 1, effect_draws: Arc::from(vec![1.0, 2.0, 3.0, 4.0]) },
            GraphEffectDraws { graph_key: 2, effect_draws: Arc::from(vec![7.0, 8.0, 9.0, 11.0]) },
        ];
        let run = |weights: Vec<f64>, keys: Vec<u64>| {
            let flags = vec![Identified; weights.len()];
            let graphs = WeightedGraphSamples::new(weights, flags, keys).unwrap();
            aggregate_mixture_functional_envelope(
                &graphs,
                &per_graph,
                &[1.0, 0.5, 0.5, 1.0],
                InferenceDiagnostics::analytic("order"),
            )
            .unwrap()
        };
        let forward = run(vec![1e16, 1.0, 1.0, 1.0, 5.0], vec![1, 1, 1, 1, 2]);
        let reversed = run(vec![5.0, 1.0, 1.0, 1.0, 1e16], vec![2, 1, 1, 1, 1]);
        assert_eq!(forward.draws.values.as_ref(), reversed.draws.values.as_ref());
        assert_eq!(forward.unidentified_mass.to_bits(), reversed.unidentified_mass.to_bits());
    }

    #[test]
    fn renormalize_identified_only_refuses_to_drop_mass() {
        let graphs = WeightedGraphSamples::new(
            vec![0.5, 0.3, 0.2],
            vec![
                GraphIdentFlag::Identified,
                GraphIdentFlag::Unidentified,
                GraphIdentFlag::Identified,
            ],
            vec![1, 2, 3],
        )
        .unwrap();
        let per = vec![
            GraphEffectDraws { graph_key: 1, effect_draws: Arc::from(vec![1.0]) },
            GraphEffectDraws { graph_key: 3, effect_draws: Arc::from(vec![3.0]) },
        ];
        let err = aggregate_effect_envelope(
            &graphs,
            &per,
            InferenceDiagnostics::analytic("envelope"),
            EnvelopeOptions { renormalize_identified_only: true },
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("unidentified"),
            "renormalize_identified_only must refuse when unidentified mass is present: {err}"
        );
    }

    #[test]
    fn interactive_subsample_mass_accounting_honest() {
        use antecedent_core::CausalRng;

        let graphs = WeightedGraphSamples::new(
            vec![0.2, 0.2, 0.2, 0.2, 0.2],
            vec![
                GraphIdentFlag::Identified,
                GraphIdentFlag::Identified,
                GraphIdentFlag::Identified,
                GraphIdentFlag::Identified,
                GraphIdentFlag::Unidentified,
            ],
            vec![1, 2, 3, 4, 5],
        )
        .unwrap();
        let per_full: Vec<GraphEffectDraws> = [1u64, 2, 3, 4]
            .into_iter()
            .map(|k| GraphEffectDraws { graph_key: k, effect_draws: Arc::from(vec![k as f64; 4]) })
            .collect();
        let full = aggregate_effect_envelope(
            &graphs,
            &per_full,
            InferenceDiagnostics::analytic("full"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        assert!((full.unidentified_mass - 0.2).abs() < 1e-12);

        let mut rng = CausalRng::from_seed(3);
        let sub = graphs.stratified_interactive_subsample(2, &mut rng).unwrap();
        assert!(sub.approximate);
        let keep: std::collections::HashSet<u64> = sub
            .graphs
            .graph_keys
            .iter()
            .zip(sub.graphs.identified.iter())
            .filter(|(_, f)| **f == GraphIdentFlag::Identified)
            .map(|(k, _)| *k)
            .collect();
        let per_sub: Vec<_> =
            per_full.into_iter().filter(|g| keep.contains(&g.graph_key)).collect();
        let approx = aggregate_effect_envelope(
            &sub.graphs,
            &per_sub,
            InferenceDiagnostics::analytic("approx"),
            EnvelopeOptions::default(),
        )
        .unwrap();
        // Mass honesty: the aggregator only sees flags, so every atom outside
        // the mixture (original UID + leftover identified) is uncovered mass.
        // Study paths then split the leftover out as subsampled_out_mass.
        assert!(approx.subsampled_out_mass.abs() < f64::EPSILON);
        let expected_uid =
            (graphs.unidentified_mass() + sub.leftover_identified_mass) / graphs.total_weight();
        let mass_err = (approx.unidentified_mass - expected_uid).abs();
        assert!(mass_err < 1e-12);
        assert!(approx.unidentified_mass > full.unidentified_mass);
        // Mean is E[τ | identified-in-subset], not silently the full mixture.
        assert!(approx.summaries.mean[0].is_finite());
    }
}
