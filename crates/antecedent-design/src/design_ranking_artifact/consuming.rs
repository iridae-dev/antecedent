//! Validate and consume sealed design-ranking artifacts.

use super::{
    AdjacentRank, BTreeMap, Baseline, ConsumeExpectation, ConsumedCandidate, ConsumedDesignRanking,
    CostToUtilityMap, DESIGN_RANKING_ARTIFACT_KIND, DESIGN_RANKING_ARTIFACT_VERSION, DecisionWire,
    DeclaredObservations, DesignRankingArtifactError, DesignRankingArtifactWire,
    DesignRankingBasis, DesignRankingReadLimits, EvsiCandidateWire, EvsiRankRow, LawWire,
    ObservationOverlap, PriorWire, ProviderObjectIdentity, RankingError, RankingRecord, Result,
    ScientificQuantity, SearchReceipt, SignalLimits, SignalReceipt, SignalRequest,
    SignalTrustLabel, SignalUpdateMode, UtilityWire, baseline, close, declared_overlap,
    evsi_bound_ok, is_blank, is_native, parse_method, parse_mode, parse_trust, rank_basis,
    rank_rows, ranking_calibration, recompute, rectangular,
};
use std::collections::BTreeSet;

fn check_bounds(wire: &DesignRankingArtifactWire, limits: &DesignRankingReadLimits) -> Result<()> {
    if wire.candidates.is_empty() {
        return Err(DesignRankingArtifactError::InvalidWire("no candidates"));
    }
    if wire.candidates.len() > limits.max_candidates
        || !usize::try_from(wire.max_candidates).is_ok_and(|m| m <= limits.max_candidates)
    {
        return Err(DesignRankingArtifactError::Bounds("candidates"));
    }
    let actions = wire.decision.action_ids.len();
    if actions == 0 || actions > limits.max_states {
        return Err(DesignRankingArtifactError::Bounds("actions"));
    }
    let states = match &wire.decision.prior {
        PriorWire::Draws { states }
        | PriorWire::WeightedDraws { states, .. }
        | PriorWire::StackedStructures { states, .. } => states.len(),
        PriorWire::Normal { .. } => 1,
    };
    if states == 0
        || states > limits.max_states
        || states.saturating_mul(actions) > limits.max_cells
    {
        return Err(DesignRankingArtifactError::Bounds("decision_table"));
    }
    for candidate in &wire.candidates {
        let support = match &candidate.law {
            LawWire::GaussianMean { .. } => 0,
            LawWire::Binomial => usize::try_from(candidate.sample_size)
                .ok()
                .and_then(|n| n.checked_add(1))
                .ok_or(DesignRankingArtifactError::Bounds("support"))?,
            LawWire::FiniteLikelihood { statistics, .. }
            | LawWire::FinitePosterior { statistics, .. }
            | LawWire::PosteriorRows { statistics, .. } => statistics.len(),
            LawWire::DecisionValues { branch_probabilities, .. } => branch_probabilities.len(),
        };
        if support > limits.max_states || support.saturating_mul(states) > limits.max_cells {
            return Err(DesignRankingArtifactError::Bounds("signal_table"));
        }
    }
    Ok(())
}

fn check_decision(decision: &DecisionWire) -> Result<()> {
    let bad = DesignRankingArtifactError::InvalidWire;
    if is_blank(&decision.contract_identity) || is_blank(&decision.utility_unit) {
        return Err(bad("decision identity and utility unit"));
    }
    let n_actions = decision.action_ids.len();
    let unique: BTreeSet<&String> = decision.action_ids.iter().collect();
    if unique.len() != n_actions || decision.action_ids.iter().any(|id| is_blank(id)) {
        return Err(bad("action ids"));
    }
    if decision.admissible.len() != n_actions || !decision.admissible.iter().any(|ok| *ok) {
        return Err(bad("admissible actions"));
    }
    if let PriorWire::WeightedDraws { states, weights } = &decision.prior
        && (states.len() != weights.len()
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
            || !weights.iter().sum::<f64>().is_finite()
            || weights.iter().sum::<f64>() <= 0.0)
    {
        return Err(bad("weighted decision prior"));
    }
    if let PriorWire::StackedStructures { labels, weights, .. } = &decision.prior {
        let distinct: BTreeSet<&String> = labels.iter().collect();
        let masses = decision.prior.stacked_row_masses();
        if distinct.len() != labels.len()
            || labels.iter().any(|label| is_blank(label))
            || weights.iter().any(|w| !w.is_finite() || *w < 0.0)
            || (weights.iter().sum::<f64>() - 1.0).abs() > 1e-9
            || masses.is_none()
        {
            return Err(bad("stacked decision prior"));
        }
    }
    match (&decision.prior, &decision.utility) {
        (
            PriorWire::Draws { states }
            | PriorWire::WeightedDraws { states, .. }
            | PriorWire::StackedStructures { states, .. },
            UtilityWire::Table { rows },
        ) => {
            if !states.iter().all(|s| s.is_finite())
                || !rectangular(rows, n_actions, states.len())
                || !rows.iter().all(|row| row.iter().all(|u| u.is_finite()))
            {
                return Err(bad("decision table"));
            }
        }
        (PriorWire::Normal { mean, variance }, UtilityWire::Affine { coefficients }) => {
            if !(mean.is_finite() && variance.is_finite() && *variance > 0.0)
                || coefficients.len() != n_actions
                || !coefficients.iter().all(|(a, b)| a.is_finite() && b.is_finite())
                || decision.admissible.iter().any(|ok| !ok)
            {
                return Err(bad("normal decision"));
            }
        }
        _ => return Err(bad("prior and utility representation disagree")),
    }
    if let Some(aligned) = &decision.aligned_prior {
        let state = decision.state_quantity.as_ref().ok_or_else(|| bad("aligned signal state"))?;
        let (states, rows, weights, constraints) = aligned.lower_with_rows(
            &decision.contract_identity,
            &decision.utility_unit,
            &decision.action_ids,
            state,
        )?;
        let expected_prior = match weights {
            Some(weights) if super::aligned_prior::unequal_masses(&weights) => {
                PriorWire::WeightedDraws { states, weights }
            }
            _ => PriorWire::Draws { states },
        };
        if decision.prior != expected_prior
            || decision.utility != (UtilityWire::Table { rows: rows.clone() })
        {
            return Err(bad("aligned prior utility replay differs"));
        }
        let masses = match &decision.prior {
            PriorWire::Draws { states } => vec![1.0; states.len()],
            PriorWire::WeightedDraws { weights, .. } => weights.clone(),
            PriorWire::Normal { .. } | PriorWire::StackedStructures { .. } => {
                return Err(bad("aligned prior"));
            }
        };
        let feasible =
            crate::preposterior::posterior_feasible_actions(&constraints, rows.len(), &masses)
                .map_err(|_| bad("aligned prior feasibility"))?;
        if decision.admissible.iter().enumerate().any(|(a, ok)| *ok != feasible.contains(&a)) {
            return Err(bad("aligned prior admissibility differs"));
        }
        if !constraints.is_empty() {
            for (i, weight) in masses.iter().enumerate() {
                if *weight > 0.0 {
                    let mut point = vec![0.0; masses.len()];
                    point[i] = 1.0;
                    crate::preposterior::posterior_constrained_value(&rows, &constraints, &point)
                        .map_err(|_| bad("aligned perfect information feasibility"))?;
                }
            }
        }
    }
    Ok(())
}

/// A ranking over a stacked belief names that belief as the prior of every signal and states the
/// stacking assumption; no other ranking states it. The identity is recomputed from the sealed
/// labels, weights and draws, so altered weights do not carry the identity of the stack.
fn check_stacked_binding(wire: &DesignRankingArtifactWire) -> Result<()> {
    let stated = |candidate: &EvsiCandidateWire| {
        candidate.assumptions.iter().any(|a| a == super::PREDICTIVE_STACKING_PRIOR_ASSUMPTION)
    };
    let Some(identity) = wire.decision.prior.stacked_identity() else {
        if wire.candidates.iter().any(stated) {
            return Err(DesignRankingArtifactError::InvalidWire(
                "stacking assumption without a stacked prior",
            ));
        }
        return Ok(());
    };
    for candidate in &wire.candidates {
        if candidate.request.prior_id != identity {
            return Err(DesignRankingArtifactError::InvalidWire("stacked prior signal identity"));
        }
        if !stated(candidate) || candidate.assumptions.iter().any(|a| a == "prior:weighted_draws") {
            return Err(DesignRankingArtifactError::InvalidWire("stacked prior assumption"));
        }
    }
    Ok(())
}

fn check_costs(wire: &DesignRankingArtifactWire) -> Result<()> {
    let utility_unit = &wire.decision.utility_unit;
    if let Some(map) = &wire.cost_map {
        if is_blank(&map.cost_unit)
            || is_blank(&map.utility_unit)
            || !(map.utility_per_cost.is_finite() && map.utility_per_cost > 0.0)
        {
            return Err(DesignRankingArtifactError::InvalidWire("cost mapping"));
        }
        if &map.utility_unit != utility_unit {
            return Err(DesignRankingArtifactError::CostUnitsMismatch(format!(
                "map utility unit {} differs from decision utility unit {utility_unit}",
                map.utility_unit
            )));
        }
    }
    for candidate in &wire.candidates {
        if !(candidate.cost_amount.is_finite() && candidate.cost_amount >= 0.0)
            || is_blank(&candidate.cost_unit)
        {
            return Err(DesignRankingArtifactError::InvalidWire("study cost"));
        }
        if let Some(map) = &wire.cost_map
            && candidate.cost_unit != map.cost_unit
        {
            return Err(DesignRankingArtifactError::CostUnitsMismatch(format!(
                "candidate {} cost unit {} differs from map cost unit {}",
                candidate.semantic_id, candidate.cost_unit, map.cost_unit
            )));
        }
    }
    Ok(())
}

fn signal_request_of(candidate: &EvsiCandidateWire) -> Option<SignalRequest> {
    let wire = &candidate.request;
    let state = ScientificQuantity::try_from(wire.state_quantity.clone()).ok()?;
    let observation = ScientificQuantity::try_from(wire.observation_quantity.clone()).ok()?;
    Some(SignalRequest {
        candidate_id: wire.candidate_id.clone(),
        prior_id: wire.prior_id.clone(),
        state_quantity: state,
        observation_quantity: observation,
        sample_size: candidate.sample_size,
        rng_seed: wire.rng_seed,
        evidence_lineage: wire.evidence_lineage.clone(),
        conditional_independence: wire.conditional_independence.clone(),
        limits: SignalLimits {
            max_sample_size: wire.max_sample_size,
            max_support: usize::try_from(wire.max_support).ok()?,
        },
    })
}

/// Trust-limit sentence for the consumed candidate.
fn trust_limit(trust: SignalTrustLabel, attestor: Option<&str>) -> String {
    match trust {
        SignalTrustLabel::NativeSupported => {
            "native_supported: implemented and supported natively".to_owned()
        }
        SignalTrustLabel::ExternallyAttested => format!(
            "externally_attested by {}: supplier assertion only, not verified or natively replayed by Antecedent",
            attestor.unwrap_or("unnamed attestor")
        ),
        SignalTrustLabel::ExactRequestVerified => "exact_request_verified: the verification receipt is not retained in this artifact; the signal is still not native and was not natively replayed".to_owned(),
    }
}

fn trust_limit_unreceipted(attestor: Option<&str>) -> String {
    format!(
        "externally_attested by {}: the artifact stores an exact-request verification label but no receipt, and none was supplied by the consumer; supplier assertion only, not verified or natively replayed by Antecedent",
        attestor.unwrap_or("unnamed attestor")
    )
}

#[doc(hidden)]
pub fn check_signal(candidate: &EvsiCandidateWire) -> Result<(SignalTrustLabel, SignalUpdateMode)> {
    let id = &candidate.semantic_id;
    let inconsistent = |slot: &'static str| DesignRankingArtifactError::SignalInconsistent {
        candidate: id.clone(),
        slot,
    };
    let request =
        signal_request_of(candidate).ok_or(DesignRankingArtifactError::InvalidWire("request"))?;
    request.validate().map_err(|_| inconsistent("request"))?;
    if request.fingerprint() != candidate.request_fingerprint {
        return Err(inconsistent("request_fingerprint"));
    }
    let mode = parse_mode(&candidate.update_mode).ok_or_else(|| inconsistent("update_mode"))?;
    let trust = parse_trust(&candidate.trust).ok_or_else(|| inconsistent("trust"))?;
    // Mode, trust, provider and law must tell one story.
    let law_mode = match &candidate.law {
        LawWire::GaussianMean { .. } | LawWire::Binomial | LawWire::FiniteLikelihood { .. } => {
            SignalUpdateMode::NativeUpdate
        }
        LawWire::FinitePosterior { .. } | LawWire::PosteriorRows { .. } => {
            SignalUpdateMode::ExternalPosterior
        }
        LawWire::DecisionValues { .. } => SignalUpdateMode::ExternalDecisionValues,
    };
    if mode != law_mode {
        return Err(inconsistent("update_mode"));
    }
    if is_native(&candidate.law) {
        let family = match &candidate.law {
            LawWire::GaussianMean { .. } => "gaussian_mean",
            _ => "binomial",
        };
        let parameters: Vec<f64> = match &candidate.law {
            LawWire::GaussianMean { noise_variance } => vec![*noise_variance],
            _ => Vec::new(),
        };
        if trust != SignalTrustLabel::NativeSupported
            || candidate.provider.is_some()
            || candidate.attestor.is_some()
            || candidate.family != family
        {
            return Err(inconsistent("trust"));
        }
        if candidate.law_digest != crate::signal::native_law_digest(family, &parameters) {
            return Err(inconsistent("law_digest"));
        }
    } else {
        let Some(provider) = &candidate.provider else {
            return Err(inconsistent("provider"));
        };
        let family = match &candidate.law {
            LawWire::PosteriorRows { .. } => "external_posterior_rows",
            _ => "external_finite_law",
        };
        if trust == SignalTrustLabel::NativeSupported || candidate.family != family {
            return Err(inconsistent("trust"));
        }
        if trust == SignalTrustLabel::ExternallyAttested
            && candidate.attestor.as_deref().is_none_or(is_blank)
        {
            return Err(inconsistent("attestor"));
        }
        if provider.request_id != candidate.request_fingerprint {
            return Err(inconsistent("provider_request"));
        }
        if is_blank(&provider.provider_id) || is_blank(&provider.object_id) {
            return Err(inconsistent("provider"));
        }
    }
    let lineage =
        antecedent_core::canonical_order::multiset(candidate.request.evidence_lineage.clone());
    let receipt = SignalReceipt {
        request_fingerprint: candidate.request_fingerprint.clone(),
        candidate_id: candidate.request.candidate_id.clone(),
        prior_id: candidate.request.prior_id.clone(),
        sample_size: candidate.sample_size,
        rng_seed: candidate.request.rng_seed,
        family: candidate.family.clone(),
        update_mode: mode,
        trust,
        attestor: candidate.attestor.clone(),
        provider_identity: candidate.provider.as_ref().map(|p| ProviderObjectIdentity {
            provider_id: p.provider_id.clone(),
            object_id: p.object_id.clone(),
            version_id: p.version_id.clone(),
            snapshot_id: p.snapshot_id.clone(),
            request_id: p.request_id.clone(),
        }),
        evidence_lineage: lineage,
        conditional_independence: candidate.request.conditional_independence.clone(),
        limits: request.limits,
        law_digest: candidate.law_digest.clone(),
    };
    if receipt.identity() != candidate.signal_identity {
        return Err(inconsistent("signal_identity"));
    }
    Ok((trust, mode))
}

fn verify_candidate(
    wire: &DesignRankingArtifactWire,
    candidate: &EvsiCandidateWire,
    base: &Baseline,
    limits: &DesignRankingReadLimits,
    work_limit: u64,
) -> Result<ConsumedCandidate> {
    let id = &candidate.semantic_id;
    let mismatch = |quantity: &'static str| DesignRankingArtifactError::ReplayMismatch {
        candidate: id.clone(),
        quantity,
    };
    if is_blank(id) {
        return Err(DesignRankingArtifactError::InvalidWire("blank candidate id"));
    }
    let (trust, mode) = check_signal(candidate)?;
    // Source overlap: re-queried through the evidence ledger, never trusted from the
    // stored diagnostic. The wire carries declared identities only, so an undeclared
    // side cannot occur here; any ledger refusal is unknown and refuses.
    let checked = match declared_overlap(
        DeclaredObservations::Declared(&wire.prior_observation_ids),
        DeclaredObservations::Declared(&candidate.reused_observation_ids),
    ) {
        ObservationOverlap::Independent { checked } => checked,
        ObservationOverlap::Shared { ids, .. } => {
            return Err(DesignRankingArtifactError::SourceOverlap { candidate: id.clone(), ids });
        }
        ObservationOverlap::Unknown { reason } => {
            return Err(DesignRankingArtifactError::SourceOverlapUnknown {
                candidate: id.clone(),
                reason,
            });
        }
    };
    if !candidate.overlapping.is_empty() || candidate.overlap_checked != checked as u64 {
        return Err(mismatch("source_overlap"));
    }
    let method = parse_method(&candidate.integration)
        .ok_or(DesignRankingArtifactError::InvalidWire("integration method"))?;
    let recomputed = recompute(
        candidate,
        &wire.decision,
        base,
        method,
        limits.max_states,
        work_limit,
        wire.rng_seed,
    )
    .map_err(|slot| DesignRankingArtifactError::SignalInconsistent {
        candidate: id.clone(),
        slot,
    })?;
    if !close(candidate.evpi, recomputed.evpi) {
        return Err(mismatch("evpi"));
    }
    if let Some(evsi) = recomputed.evsi {
        if !close(candidate.evsi, evsi) {
            return Err(mismatch("evsi"));
        }
        match recomputed.error {
            None => {
                if candidate.stderr.abs() > 0.0
                    || candidate.replicates != 0
                    || candidate.ess.is_some()
                {
                    return Err(mismatch("integration_error"));
                }
            }
            Some((stderr, replicates)) => {
                // The error of a recomputed Monte Carlo value is recomputed too.
                if !close(candidate.stderr, stderr)
                    || candidate.replicates != replicates
                    || candidate.ess != Some(replicates as f64)
                    || candidate.converged != (candidate.stderr <= wire.mc_error_tolerance)
                {
                    return Err(mismatch("integration_error"));
                }
            }
        }
    } else {
        // Monte Carlo: error and replicates retained. The EVSI bound is the shared
        // predicate below, the same one the exact branch falls through to.
        if !(candidate.stderr.is_finite() && candidate.stderr >= 0.0 && candidate.replicates > 0)
            || candidate.ess.is_none()
        {
            return Err(mismatch("integration_error"));
        }
        if candidate.converged != (candidate.stderr <= wire.mc_error_tolerance) {
            return Err(mismatch("converged"));
        }
    }
    if super::replay::aligned_constraints(&wire.decision).is_none_or(|c| c.is_empty())
        && !evsi_bound_ok(candidate.evsi, candidate.evpi, candidate.stderr)
    {
        return Err(mismatch("evsi_bounds"));
    }
    match &wire.cost_map {
        Some(map) => {
            let cost_utility = map.utility_per_cost * candidate.cost_amount;
            match (candidate.study_cost_utility, candidate.net_value) {
                (Some(stored_cost), Some(stored_net))
                    if close(stored_cost, cost_utility)
                        && close(stored_net, candidate.evsi - cost_utility) => {}
                _ => return Err(mismatch("net_value")),
            }
        }
        None => {
            if candidate.study_cost_utility.is_some() || candidate.net_value.is_some() {
                return Err(mismatch("net_value"));
            }
        }
    }
    Ok(ConsumedCandidate {
        semantic_id: id.clone(),
        replay: recomputed.replay,
        trust,
        update_mode: mode,
        trust_limit: trust_limit(trust, candidate.attestor.as_deref()),
    })
}

fn rank_key(candidate: &EvsiCandidateWire) -> f64 {
    candidate.net_value.unwrap_or(candidate.evsi)
}

/// Recompute the order, rank-uncertainty flags and ties from the stored values.
fn verify_order(wire: &DesignRankingArtifactWire) -> Result<()> {
    let mut rows: Vec<&EvsiCandidateWire> = wire.candidates.iter().collect();
    rows.sort_by(|a, b| {
        rank_key(b).total_cmp(&rank_key(a)).then_with(|| a.semantic_id.cmp(&b.semantic_id))
    });
    let ranked = rank_rows(
        &rows
            .iter()
            .map(|row| AdjacentRank {
                key: rank_key(row),
                stderr: row.stderr,
                id: row.semantic_id.as_str(),
            })
            .collect::<Vec<_>>(),
        wire.tie_tolerance,
    );
    for (i, row) in rows.iter().enumerate() {
        if row.rank != i as u64 {
            return Err(DesignRankingArtifactError::RankMismatch("rank"));
        }
        if row.rank_uncertain != ranked.uncertain[i] {
            return Err(DesignRankingArtifactError::RankMismatch("rank_uncertain"));
        }
    }
    let mut stored_ties = wire.ties.clone();
    let mut ties = ranked.ties;
    stored_ties.sort();
    ties.sort();
    if stored_ties != ties {
        return Err(DesignRankingArtifactError::RankMismatch("ties"));
    }
    Ok(())
}

fn verify_search(wire: &DesignRankingArtifactWire) -> Result<()> {
    let search = &wire.search;
    let ids: BTreeSet<&str> = wire.candidates.iter().map(|c| c.semantic_id.as_str()).collect();
    let unevaluated: BTreeSet<&str> = search.unevaluated_ids.iter().map(String::as_str).collect();
    if ids.len() != wire.candidates.len() {
        return Err(DesignRankingArtifactError::InvalidWire("duplicate candidate id"));
    }
    if search.evaluated != wire.candidates.len() as u64
        || search.truncated == search.unevaluated_ids.is_empty()
        || search.supplied != search.evaluated + search.unevaluated_ids.len() as u64
        || search.evaluated > wire.max_candidates
        || unevaluated.len() != search.unevaluated_ids.len()
        || search.unevaluated_ids.iter().any(|id| is_blank(id))
        || search.unevaluated_ids.iter().any(|id| ids.contains(id.as_str()))
    {
        return Err(DesignRankingArtifactError::RankMismatch("search_receipt"));
    }
    Ok(())
}

#[doc(hidden)]
pub fn rebuild_ranking(wire: &DesignRankingArtifactWire) -> Result<RankingRecord> {
    let basis =
        rank_basis(&wire.basis).ok_or(DesignRankingArtifactError::InvalidWire("ranking basis"))?;
    if (basis == DesignRankingBasis::NetValue) != wire.cost_map.is_some() {
        return Err(DesignRankingArtifactError::RankMismatch("basis"));
    }
    let mut entries = Vec::with_capacity(wire.candidates.len());
    for c in &wire.candidates {
        entries.push(EvsiRankRow::try_from(c)?);
    }
    let entries = antecedent_core::canonical_order::by_unique_key(entries, |row| {
        (row.rank, row.semantic_id.clone())
    })
    .map_err(|_| DesignRankingArtifactError::InvalidWire("duplicate candidate id"))?;
    let digests = antecedent_core::canonical_order::set(wire.source_digests.clone());
    Ok(RankingRecord {
        basis,
        decision_contract_identity: Some(wire.decision.contract_identity.clone()),
        utility_unit: Some(wire.decision.utility_unit.clone()),
        cost_mapping: wire.cost_map.as_ref().map(|m| CostToUtilityMap {
            cost_unit: m.cost_unit.clone(),
            utility_unit: m.utility_unit.clone(),
            utility_per_cost: m.utility_per_cost,
        }),
        rng_seed: Some(wire.rng_seed),
        source_digests: digests,
        entries,
        structural: Vec::new(),
        search: SearchReceipt {
            supplied: usize::try_from(wire.search.supplied)
                .map_err(|_| DesignRankingArtifactError::InvalidWire("search receipt"))?,
            evaluated: usize::try_from(wire.search.evaluated)
                .map_err(|_| DesignRankingArtifactError::InvalidWire("search receipt"))?,
            truncated: wire.search.truncated,
            unevaluated_ids: wire.search.unevaluated_ids.clone(),
        },
    })
}

/// Verify a decoded artifact body: digest, bounds, decision, costs, every candidate's
/// signal and recomputable value, order, search receipt and the retained expectations.
///
/// # Errors
///
/// The first inconsistency found; see [`DesignRankingArtifactError`].
pub fn consume_wire(
    wire: &DesignRankingArtifactWire,
    expectation: &ConsumeExpectation,
) -> Result<ConsumedDesignRanking> {
    consume_wire_with_receipts(wire, expectation, &BTreeSet::new())
}

/// [`consume_wire`] with the candidates whose exact-request verification the
/// consumer itself holds a receipt for.
///
/// The artifact does not retain a verification receipt, so a stored
/// `exact_request_verified` label is a claim: the consumed candidate reports
/// `externally_attested` unless its semantic id is in `verified_candidates`,
/// which the consumer fills only from a receipt it checked against the same
/// provider object and request. The label inside the signal identity is
/// unchanged, so a resealed upgrade is not mistaken for a verified one and an
/// honest verified artifact still replays.
///
/// # Errors
///
/// The first inconsistency found; see [`DesignRankingArtifactError`].
pub fn consume_wire_with_receipts(
    wire: &DesignRankingArtifactWire,
    expectation: &ConsumeExpectation,
    verified_candidates: &BTreeSet<String>,
) -> Result<ConsumedDesignRanking> {
    consume_wire_with_limits(
        wire,
        expectation,
        verified_candidates,
        &DesignRankingReadLimits::default(),
    )
}

/// [`consume_wire_with_receipts`] accepting the table sizes `limits` allows instead of the
/// defaults.
///
/// # Errors
///
/// Those of [`consume_wire_with_receipts`], with `limits` in place of the default bounds.
pub fn consume_wire_with_limits(
    wire: &DesignRankingArtifactWire,
    expectation: &ConsumeExpectation,
    verified_candidates: &BTreeSet<String>,
    limits: &DesignRankingReadLimits,
) -> Result<ConsumedDesignRanking> {
    consume_wire_with_work_limit(
        wire,
        expectation,
        verified_candidates,
        limits,
        antecedent_core::ExecutionContext::DEFAULT_COMPOSITION_WORK_LIMIT,
    )
}

/// [`consume_wire_with_limits`] charging each Monte Carlo replay (replicates times states,
/// actions and constraints) against `work_limit` logical operations, normally the execution's
/// `composition_work_limit()`. A replay above it is bound but not re-simulated.
///
/// # Errors
///
/// Those of [`consume_wire_with_limits`].
pub fn consume_wire_with_work_limit(
    wire: &DesignRankingArtifactWire,
    expectation: &ConsumeExpectation,
    verified_candidates: &BTreeSet<String>,
    limits: &DesignRankingReadLimits,
    work_limit: u64,
) -> Result<ConsumedDesignRanking> {
    if wire.version != DESIGN_RANKING_ARTIFACT_VERSION {
        return Err(DesignRankingArtifactError::UnsupportedVersion(wire.version));
    }
    if wire.kind != DESIGN_RANKING_ARTIFACT_KIND {
        return Err(DesignRankingArtifactError::InvalidWire("kind"));
    }
    check_bounds(wire, limits)?;
    let digest = wire.compute_digest()?;
    if digest != wire.digest {
        return Err(DesignRankingArtifactError::DigestMismatch);
    }
    if let Some(expected) = &expectation.artifact_identity
        && *expected != digest
    {
        return Err(DesignRankingArtifactError::ExpectedIdentityMismatch);
    }
    if !antecedent_io_core::unit_calibration::is_v1_wire_status(&wire.calibration) {
        return Err(DesignRankingArtifactError::InvalidWire("calibration label"));
    }
    if !(wire.mc_error_tolerance.is_finite()
        && wire.mc_error_tolerance >= 0.0
        && wire.tie_tolerance.is_finite()
        && wire.tie_tolerance >= 0.0)
    {
        return Err(DesignRankingArtifactError::InvalidWire("tolerances"));
    }
    check_decision(&wire.decision)?;
    check_stacked_binding(wire)?;
    if let Some(state) = &wire.decision.state_quantity {
        let state = ScientificQuantity::try_from(state.clone())
            .map_err(|_| DesignRankingArtifactError::InvalidWire("decision state quantity"))?;
        for candidate in &wire.candidates {
            let request = signal_request_of(candidate)
                .ok_or(DesignRankingArtifactError::InvalidWire("request"))?;
            if state.require_same_coordinate(&request.state_quantity).is_err() {
                return Err(DesignRankingArtifactError::InvalidWire(
                    "decision state quantity mismatch",
                ));
            }
            if wire
                .decision
                .aligned_prior
                .as_ref()
                .is_some_and(|prior| prior.retained_identity != request.prior_id)
            {
                return Err(DesignRankingArtifactError::InvalidWire(
                    "aligned prior signal identity",
                ));
            }
        }
    }
    check_costs(wire)?;
    verify_search(wire)?;
    let base = baseline(&wire.decision);
    if wire.bayes_action != base.bayes as u64
        || !close(wire.prior_expected_utility, base.prior_best)
        || !close(wire.evpi, base.evpi)
    {
        return Err(DesignRankingArtifactError::ReplayMismatch {
            candidate: String::new(),
            quantity: "decision_baseline",
        });
    }
    let mut consumed = Vec::with_capacity(wire.candidates.len());
    for candidate in &wire.candidates {
        let mut one = verify_candidate(wire, candidate, &base, limits, work_limit)?;
        if one.trust == SignalTrustLabel::ExactRequestVerified
            && !verified_candidates.contains(&candidate.semantic_id)
        {
            // A stored verification label with no receipt in the consumer's
            // hands is an attestation, never a verification.
            one.trust = SignalTrustLabel::ExternallyAttested;
            one.trust_limit = trust_limit_unreceipted(candidate.attestor.as_deref());
        }
        consumed.push(one);
    }
    verify_order(wire)?;
    let ranking = rebuild_ranking(wire)?;
    if ranking.identity() != wire.ranking_identity {
        return Err(DesignRankingArtifactError::RankMismatch("ranking_identity"));
    }
    let signals: BTreeMap<String, String> =
        expectation.signal_identities.clone().unwrap_or_else(|| {
            ranking
                .entries
                .iter()
                .map(|e| (e.semantic_id.clone(), e.signal_identity.clone()))
                .collect()
        });
    let digests =
        expectation.source_digests.clone().unwrap_or_else(|| ranking.source_digests.clone());
    let contract = expectation
        .decision_contract_identity
        .clone()
        .unwrap_or_else(|| wire.decision.contract_identity.clone());
    let cost_mapping =
        expectation.cost_mapping.clone().unwrap_or_else(|| ranking.cost_mapping.clone());
    ranking.verify_replay(&contract, &signals, &digests, cost_mapping.as_ref())?;
    if let Some(retained) = &expectation.signal_identities {
        let stored: BTreeSet<&String> = ranking.entries.iter().map(|e| &e.semantic_id).collect();
        if let Some(extra) = retained.keys().find(|id| !stored.contains(id)) {
            return Err(RankingError::SignalMismatch(extra.clone()).into());
        }
    }
    let rank_order: BTreeMap<&str, usize> = ranking
        .entries
        .iter()
        .enumerate()
        .map(|(index, entry)| (entry.semantic_id.as_str(), index))
        .collect();
    consumed.sort_by_key(|candidate| rank_order.get(candidate.semantic_id.as_str()).copied());
    let provenance_chain = wire
        .provenance_chain()
        .map_err(|_| DesignRankingArtifactError::InvalidWire("provenance chain"))?;
    Ok(ConsumedDesignRanking {
        decision_state: wire.decision.state_quantity.clone(),
        ranking,
        identity: digest,
        candidates: consumed,
        calibration: ranking_calibration(),
        provenance_chain,
    })
}

/// Decode and verify exported bytes.
///
/// # Errors
///
/// Corruption, oversize, unknown version, or any inconsistency of
/// [`consume_wire`].
pub fn consume(bytes: &[u8], expectation: &ConsumeExpectation) -> Result<ConsumedDesignRanking> {
    consume_with_limits(bytes, expectation, &DesignRankingReadLimits::default())
}

/// [`consume`], admitting only the artifact the consumer retained: the bytes bind to
/// `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`consume`], and `external_binding_mismatch` when the bytes are not the retained
/// artifact.
pub fn consume_expecting(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<ConsumedDesignRanking> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| consume(bytes, expectation))
}

/// [`consume`] accepting the container and table sizes `limits` allows instead of the defaults.
///
/// # Errors
///
/// Those of [`consume`], with `limits` in place of the default bounds.
pub fn consume_with_limits(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
    limits: &DesignRankingReadLimits,
) -> Result<ConsumedDesignRanking> {
    consume_with_work_limit(
        bytes,
        expectation,
        limits,
        antecedent_core::ExecutionContext::DEFAULT_COMPOSITION_WORK_LIMIT,
    )
}

/// [`consume_with_limits`] charging each Monte Carlo replay against `work_limit` logical
/// operations, normally the execution's `composition_work_limit()`.
///
/// # Errors
///
/// Those of [`consume_with_limits`].
pub fn consume_with_work_limit(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
    limits: &DesignRankingReadLimits,
    work_limit: u64,
) -> Result<ConsumedDesignRanking> {
    let wire = DesignRankingArtifactWire::from_bytes_with_limits(bytes, limits)?;
    consume_wire_with_work_limit(&wire, expectation, &BTreeSet::new(), limits, work_limit)
}

/// [`consume_with_limits`], admitting only the artifact the consumer retained: the bytes bind
/// to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`consume_with_limits`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn consume_with_limits_expecting(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
    limits: &DesignRankingReadLimits,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<ConsumedDesignRanking> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| {
        consume_with_limits(bytes, expectation, limits)
    })
}

/// [`consume_with_work_limit`], admitting only the artifact the consumer retained: the bytes
/// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
///
/// # Errors
///
/// As [`consume_with_work_limit`], and `external_binding_mismatch` when the bytes are not the
/// retained artifact.
pub fn consume_with_work_limit_expecting(
    bytes: &[u8],
    expectation: &ConsumeExpectation,
    limits: &DesignRankingReadLimits,
    work_limit: u64,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<ConsumedDesignRanking> {
    antecedent_io_core::load_expecting(bytes, retained, |bytes| {
        consume_with_work_limit(bytes, expectation, limits, work_limit)
    })
}

#[cfg(test)]
mod retained_tests {
    use super::{
        ConsumeExpectation, DesignRankingArtifactWire, DesignRankingReadLimits, consume,
        consume_expecting, consume_with_limits, consume_with_limits_expecting,
        consume_with_work_limit, consume_with_work_limit_expecting,
    };
    use crate::retained_test_support::{other_artifact, refused_as_not_retained, same_outcome};
    use antecedent_io_core::RetainedArtifactIdentity;

    #[test]
    fn design_ranking_artifact_expecting_binds_the_retained_bytes() {
        let bytes = b"not an artifact".to_vec();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let expectation = ConsumeExpectation::default();
        let limits = DesignRankingReadLimits::default();
        same_outcome(
            &DesignRankingArtifactWire::from_bytes(&bytes),
            &DesignRankingArtifactWire::from_bytes_expecting(&bytes, &retained),
        );
        refused_as_not_retained(&DesignRankingArtifactWire::from_bytes_expecting(
            &bytes,
            &other_artifact(),
        ));
        same_outcome(
            &DesignRankingArtifactWire::from_bytes_with_limits(&bytes, &limits),
            &DesignRankingArtifactWire::from_bytes_with_limits_expecting(
                &bytes, &limits, &retained,
            ),
        );
        refused_as_not_retained(&DesignRankingArtifactWire::from_bytes_with_limits_expecting(
            &bytes,
            &limits,
            &other_artifact(),
        ));
        same_outcome(
            &consume(&bytes, &expectation),
            &consume_expecting(&bytes, &expectation, &retained),
        );
        refused_as_not_retained(&consume_expecting(&bytes, &expectation, &other_artifact()));
        same_outcome(
            &consume_with_limits(&bytes, &expectation, &limits),
            &consume_with_limits_expecting(&bytes, &expectation, &limits, &retained),
        );
        refused_as_not_retained(&consume_with_limits_expecting(
            &bytes,
            &expectation,
            &limits,
            &other_artifact(),
        ));
        let work_limit = 1_000;
        same_outcome(
            &consume_with_work_limit(&bytes, &expectation, &limits, work_limit),
            &consume_with_work_limit_expecting(
                &bytes,
                &expectation,
                &limits,
                work_limit,
                &retained,
            ),
        );
        refused_as_not_retained(&consume_with_work_limit_expecting(
            &bytes,
            &expectation,
            &limits,
            work_limit,
            &other_artifact(),
        ));
    }
}

#[cfg(test)]
mod check_signal_tests {
    use super::{
        DesignRankingArtifactError, EvsiCandidateWire, LawWire, SignalLimits, SignalReceipt,
        SignalRequest, SignalTrustLabel, SignalUpdateMode, check_signal,
    };
    use crate::signal::native_law_digest;
    use antecedent_contract::{QuantityRole, ScientificQuantity};

    fn quantity(id: &str) -> ScientificQuantity {
        ScientificQuantity {
            variable_id: id.into(),
            variable_name: id.into(),
            role: QuantityRole::Outcome,
            units: "1".into(),
            population_id: "pop".into(),
            regime_id: "regime".into(),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        }
    }

    fn native_binomial() -> EvsiCandidateWire {
        let request = SignalRequest {
            candidate_id: "cand".into(),
            prior_id: "prior".into(),
            state_quantity: quantity("state"),
            observation_quantity: quantity("observation"),
            sample_size: 4,
            rng_seed: 1,
            evidence_lineage: vec!["lineage-a".into()],
            conditional_independence: "iid_given_state".into(),
            limits: SignalLimits { max_sample_size: 100, max_support: 16 },
        };
        let fingerprint = request.fingerprint();
        let law_digest = native_law_digest("binomial", &[]);
        let receipt = SignalReceipt {
            request_fingerprint: fingerprint.clone(),
            candidate_id: request.candidate_id.clone(),
            prior_id: request.prior_id.clone(),
            sample_size: request.sample_size,
            rng_seed: request.rng_seed,
            family: "binomial".into(),
            update_mode: SignalUpdateMode::NativeUpdate,
            trust: SignalTrustLabel::NativeSupported,
            attestor: None,
            provider_identity: None,
            evidence_lineage: request.evidence_lineage.clone(),
            conditional_independence: request.conditional_independence.clone(),
            limits: request.limits,
            law_digest: law_digest.clone(),
        };
        EvsiCandidateWire {
            semantic_id: "cand".into(),
            sample_size: request.sample_size,
            cost_amount: 0.0,
            cost_unit: "utility".into(),
            reused_observation_ids: Vec::new(),
            request: super::super::request_wire(&request),
            family: "binomial".into(),
            update_mode: SignalUpdateMode::NativeUpdate.as_str().into(),
            trust: SignalTrustLabel::NativeSupported.as_str().into(),
            attestor: None,
            provider: None,
            law_digest,
            request_fingerprint: fingerprint,
            signal_identity: receipt.identity(),
            law: LawWire::Binomial,
            evsi: 0.0,
            evpi: 0.0,
            integration: "exact".into(),
            replicates: 0,
            stderr: 0.0,
            ess: None,
            converged: true,
            early_stopped: false,
            study_cost_utility: None,
            net_value: None,
            rank: 0,
            rank_uncertain: false,
            overlap_checked: 0,
            overlapping: Vec::new(),
            assumptions: Vec::new(),
        }
    }

    fn slot(candidate: &EvsiCandidateWire) -> &'static str {
        match check_signal(candidate) {
            Err(DesignRankingArtifactError::SignalInconsistent { slot, .. }) => slot,
            other => panic!("expected a signal slot refusal, got {other:?}"),
        }
    }

    #[test]
    fn check_signal_accepts_a_native_binomial_and_names_the_edited_slot() {
        let candidate = native_binomial();
        assert!(check_signal(&candidate).is_ok());
        let mut mode = candidate.clone();
        mode.update_mode = SignalUpdateMode::ExternalPosterior.as_str().into();
        assert_eq!(slot(&mode), "update_mode");
        let mut digest = candidate;
        digest.law_digest = "not-the-law".into();
        assert_eq!(slot(&digest), "law_digest");
    }
}
