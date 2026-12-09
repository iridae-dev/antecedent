//! Contract verification against an analysis-result body.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::consume::{
    claim_domains_of_section, claim_id_matches, claim_kind_name_of_section,
    claim_value_matches_body, contract_seal_of, identification_product_matches_body,
    require_nested_digest, require_payload_digest, require_present, require_slot,
    support_empirical, validate_mixture_masses, weight_basis_name,
};
use super::replay::{
    close_replay_value, contract_uses_estimator, is_aipw_contract,
    is_functional_distribution_contract, is_response_functional_effect_contract,
    is_scalar_functional_effect_contract, replay_functional_response_grid, verify_checked_aipw,
    verify_checked_aipw_rows, verify_checked_iv, verify_checked_linear_adjustment,
    verify_frontdoor_lowering, verify_layer_links, verify_linear_fit_moments,
    verify_nested_counterfactual_result, verify_temporal_nested_point,
};

use std::sync::Arc;

use antecedent_core::IdentityDomain;

use super::dr_replay::{SourceReplay, SourceReplayBounds, SourceWitnessState, replay_if_declared};
use super::{AnalysisResultContractWire, CalibrationSlotWire, ClaimSectionWire};
use crate::contract_reason::{ContractReason, publish_reasons};
use crate::distribution_replay::ReplayLimits;
use crate::identity::{
    data_snapshot_digest, digest_wire, execution_digest, identification_digest,
    identification_product_digest_wire, inference_binding_digest, program_digest,
};
use crate::{AnalysisResultHeader, AnalysisResultWire, CausalQueryWire};
use crate::{IdentificationIdentityWire, InferenceBindingWire, ObservationIdentityWire};

/// Largest absolute difference between one probability mass stored in two places that were
/// written from the same computation (a reasoning slot and the structural response it
/// restates). They agree to rounding, so this is a few ulps of a unit mass.
const RESTATED_MASS_TOLERANCE: f64 = 1e-12;
/// Largest absolute difference between a mass or weight and the sum of the parts it
/// summarizes. The parts are accumulated in a different order than the whole, so the
/// bound is looser than for a restated mass.
const SUMMED_MASS_TOLERANCE: f64 = 1e-9;
/// Largest relative difference between an atom's reported weight and the sum of the sample
/// weights bound to it (relative, because atom weights are not normalized to one).
const ATOM_WEIGHT_RELATIVE_TOLERANCE: f64 = 1e-12;

/// Whether two restated masses agree to [`RESTATED_MASS_TOLERANCE`].
fn restated_masses_agree(left: f64, right: f64) -> bool {
    (left - right).abs() <= RESTATED_MASS_TOLERANCE
}

/// Whether a stored mass or weight matches the sum of its parts to [`SUMMED_MASS_TOLERANCE`].
fn summed_masses_agree(stored: f64, summed: f64) -> bool {
    (stored - summed).abs() <= SUMMED_MASS_TOLERANCE
}

/// Shared producer/consumer check: stored payloads, body query, and claim.
///
/// Missing rehashable payloads are unresolved — attested digests are not enough.
#[must_use]
pub fn verify_contract_against_body(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
) -> Vec<Arc<str>> {
    verify_contract_against_body_within(header, body, contract, &ReplayLimits::default())
}

/// [`verify_contract_against_body`] under the caller's replay bounds instead of the
/// [`ReplayLimits`] defaults.
#[must_use]
pub fn verify_contract_against_body_within(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    limits: &ReplayLimits,
) -> Vec<Arc<str>> {
    publish_reasons(contract_unresolved(header, body, contract, limits))
}

/// [`verify_contract_against_body`] with the full-source witness the artifact carries, or
/// `None` for a compact artifact.
///
/// With no source the result is exactly that of [`verify_contract_against_body`]. A contract
/// that declares a checked doubly-robust lowering clears the missing-estimator-operation
/// reason only when the source replays the fit and reproduces the body; a source that cannot
/// be used, a replay that differs from the body and a replay stopped by `bounds` each publish
/// their own reason beside it. A source is ignored for a contract that declares no such
/// lowering.
#[must_use]
pub fn verify_contract_against_body_with_source(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    source: Option<&crate::SourceWitnessWire>,
    bounds: &SourceReplayBounds,
) -> Vec<Arc<str>> {
    let source =
        source.map(|witness| SourceReplay { state: SourceWitnessState::Present(witness), bounds });
    publish_reasons(contract_unresolved_with_source(
        header,
        body,
        contract,
        &ReplayLimits::default(),
        source.as_ref(),
    ))
}

pub(in crate::contract_section) fn contract_unresolved(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    limits: &ReplayLimits,
) -> Vec<ContractReason> {
    contract_unresolved_with_source(header, body, contract, limits, None)
}

pub(in crate::contract_section) fn contract_unresolved_with_source(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    limits: &ReplayLimits,
    source: Option<&SourceReplay<'_>>,
) -> Vec<ContractReason> {
    unresolved_after(verify_stored_payloads(contract), header, body, contract, limits, source)
}

/// The reasons split at the line between load and replay: the integrity reasons (the stored
/// payloads against their digests, which a load checks) and everything a replay adds.
pub(in crate::contract_section) fn contract_unresolved_split(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    limits: &ReplayLimits,
    source: Option<&SourceReplay<'_>>,
) -> (Vec<ContractReason>, Vec<ContractReason>) {
    let integrity = verify_stored_payloads(contract);
    // `unresolved_after` may drop integrity reasons that are absent by design, so the two
    // lists are separated by origin, not by position.
    let stored = integrity.clone();
    unresolved_after(integrity, header, body, contract, limits, source)
        .into_iter()
        .partition(|reason| stored.contains(reason))
}

fn unresolved_after(
    integrity: Vec<ContractReason>,
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    limits: &ReplayLimits,
    source: Option<&SourceReplay<'_>>,
) -> Vec<ContractReason> {
    let mut unresolved = integrity;
    // An unscoped historical report and a scoped report with its scope removed
    // are indistinguishable. Neither is proof that the refuter ran.
    if body.refutations.iter().any(|report| report.scope.is_none()) {
        unresolved.push(ContractReason::DependenciesRefutationReplay);
    }
    // Serialized scope metadata does not independently replay the scoped check.
    if body.refutations.iter().any(|report| report.scope.is_some()) {
        unresolved.push(ContractReason::DependenciesScopedRefutationReplay);
    }
    note_linear_fit_replay(contract, body, &mut unresolved);
    note_cross_product_replay(contract, body, &mut unresolved);
    // This artifact seals one member's recorded family evidence, but does not carry
    // every other query and aligned score table needed to replay family inference.
    // A covariance alone is the estimator's own summary covariance (an ordinary AIPW
    // result carries one); only the family-level quantities depend on other queries.
    if body.simultaneous_interval.is_some()
        || body.adjusted_p_values.is_some()
        || body.family_contrast.is_some()
        || body.family_contrast_interval.is_some()
    {
        unresolved.push(ContractReason::DependenciesCheckedBatchFamilyOperation);
    }
    note_checked_program_targets(contract, &mut unresolved);
    if contract.target.query != body.query {
        unresolved.push(ContractReason::BodyQuery);
    }
    if let Some(source) = body.posterior_row.as_ref().and_then(|row| row.randomized_ipow.as_ref()) {
        let key = source.key();
        let coordinate = format!(
            "graphless:{}/{}/{}/{}",
            key.family, key.design, key.method, key.inference_claim
        );
        if contract.reasoning.support.value.as_ref().is_none_or(|slot| {
            slot.matrix_status != "supported"
                || slot.matrix_coordinate.as_deref() != Some(coordinate.as_str())
        }) || !contract_uses_estimator(contract, crate::randomized_ipow_wire::ESTIMATOR)
        {
            unresolved.push(ContractReason::ReasoningSupport);
        }
        let names: Option<Vec<String>> = source
            .covariate_ids
            .iter()
            .map(|id| header.variable_names.get(*id as usize).cloned())
            .collect();
        if contract
            .data_snapshot
            .as_ref()
            .and_then(|snapshot| snapshot.missing.as_ref())
            .is_none_or(|missing| {
                missing.policy != "inverse_probability"
                    || names.as_ref() != Some(&missing.covariates)
            })
            || contract
                .inference_binding
                .as_ref()
                .and_then(|binding| binding.bayesian.as_ref())
                .is_none_or(|config| {
                    config.design_model.as_deref() != Some(source.prior_identity().as_str())
                        || usize::try_from(config.n_draws).ok()
                            != Some(body.posterior_row.as_ref().map_or(0, |row| row.draws))
                })
        {
            unresolved.push(ContractReason::ReasoningSupport);
        }
    }
    note_replay_dependencies(contract, body, &mut unresolved);
    note_functional_and_nested_replay(contract, body, &mut unresolved, limits);
    verify_graph_posterior_mixture(contract, body, &mut unresolved);
    note_published_claim(header, body, contract, &mut unresolved);
    let replayed = match replay_if_declared(header, body, contract, source) {
        Ok(replayed) => replayed,
        Err(refusal) => {
            unresolved.push(refusal.reason());
            false
        }
    };
    let survival_replayed = match super::survival_replay::replay_delayed_entry_survival(
        header, body, contract, source, limits,
    ) {
        Ok(replayed) => replayed,
        Err(refusal) => {
            unresolved.push(refusal);
            false
        }
    };
    let longitudinal_replayed = match super::longitudinal_replay::replay_longitudinal_interval(
        header, body, contract, source,
    ) {
        Ok(replayed) => replayed,
        Err(refusal) => {
            unresolved.push(refusal);
            false
        }
    };
    note_checked_estimator_operation(
        contract,
        body,
        &mut unresolved,
        replayed,
        survival_replayed,
        longitudinal_replayed,
    );
    unresolved
}

// A default estimator selected by the compiler is a resolved program
// commitment, even when the caller did not request an estimator by name.
pub(super) fn checked_resolved_estimator(contract: &AnalysisResultContractWire) -> Option<&str> {
    let commitments = &contract.program.as_ref()?.commitments;
    commitments.resolved_estimator.as_deref().filter(|&resolved| {
        commitments.estimator == contract.estimator
            && contract.estimator.as_deref().is_none_or(|requested| requested == resolved)
    })
}

// Names in the wire are assertions, not proof of an executable operation. Only
// routes with a corresponding portable replay path can clear this obligation;
// their existing verifiers still have to validate every carried input.
fn note_checked_estimator_operation(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
    dr_replayed: bool,
    survival_replayed: bool,
    longitudinal_replayed: bool,
) {
    let supported = contract.program.as_ref().is_some_and(|program| {
        let resolved = checked_resolved_estimator(contract);
        // These contracts carry an atom-wise program family and a published
        // mixture, rather than one functional program. Their existing checks
        // bind the family to the posterior graph and to the mixture below.
        if graph_posterior_cross_world(contract)
            && matches!(resolved, Some("functional.effect" | "functional.distribution"))
            && program.graph_posterior_programs.is_some()
            && posterior_identification_atoms(contract).is_some()
            && body.structural_response.is_some()
        {
            return true;
        }
        match (resolved, &contract.target.query) {
            (Some("linear.adjustment.ate"), CausalQueryWire::AverageEffect { .. }) => {
                program.checked_linear_adjustment_lowering.is_some()
                    && contract
                        .data_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.linear_fit_moments.is_some())
            }
            (Some("iv.wald" | "iv.2sls"), CausalQueryWire::AverageEffect { .. }) => {
                program.checked_iv_lowering.is_some()
                    && contract
                        .data_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.cross_product_moments.is_some())
            }
            (Some("frontdoor.linear_two_stage"), CausalQueryWire::AverageEffect { .. }) => {
                program.checked_frontdoor_lowering.is_some()
                    && contract
                        .data_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.cross_product_moments.is_some())
            }
            (Some("aipw"), CausalQueryWire::AverageEffect { .. }) => {
                program.checked_aipw_lowering.is_some() && contract.checked_aipw_rows.is_some()
            }
            // The declared cross-fitted fit is a portable operation only once the source
            // witness has replayed it and reproduced the body.
            (Some("dr.learner"), CausalQueryWire::AverageEffect { .. }) => {
                program.checked_dr_lowering.is_some() && dr_replayed
            }
            (Some("randomized.survival_product_limit"), CausalQueryWire::Survival(_)) => {
                survival_replayed
            }
            (
                Some(
                    "longitudinal.sequential_dr_regime"
                    | "longitudinal.g_formula_regime"
                    | "longitudinal.ipw_regime",
                ),
                CausalQueryWire::LongitudinalRegime(_),
            ) => longitudinal_replayed,
            (Some("functional.effect"), CausalQueryWire::Response(_)) => {
                program.checked_functional_response_grid.is_some()
                    && contract
                        .data_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.distribution_factor_laws.is_some())
            }
            (
                Some("functional.effect"),
                CausalQueryWire::AverageEffect { .. }
                | CausalQueryWire::ConditionalEffect { .. }
                | CausalQueryWire::PathSpecific(_)
                | CausalQueryWire::NestedCounterfactual { .. },
            )
            | (Some("functional.distribution"), CausalQueryWire::Distribution(_)) => {
                program.functional_program.is_some()
                    && contract
                        .data_snapshot
                        .as_ref()
                        .is_some_and(|snapshot| snapshot.distribution_factor_laws.is_some())
            }
            (Some("mediation.linear"), CausalQueryWire::NestedCounterfactual { .. }) => {
                program.checked_nested_counterfactual.is_some()
            }
            (Some("temporal.linear.adjustment"), CausalQueryWire::NestedCounterfactual { .. }) => {
                matches!(
                    contract.graph_class.as_str(),
                    "TemporalDag" | "TemporalCpdag" | "TemporalPag"
                ) && contract
                    .data_snapshot
                    .as_ref()
                    .is_some_and(|snapshot| snapshot.nested_counterfactual_fit.is_some())
            }
            (
                Some(crate::randomized_ipow_wire::ESTIMATOR),
                CausalQueryWire::RandomizedEffect(_),
            ) => body.posterior_row.as_ref().is_some_and(|row| row.randomized_ipow.is_some()),
            _ => false,
        }
    });
    // A family-specific missing-operation obligation already refuses acceptance.
    // Keep that more precise diagnostic instead of duplicating it with this fallback.
    // These are typed verifier outputs, not reason strings supplied by the artifact.
    let operation_already_missing = unresolved.iter().any(|reason| {
        let name = reason.as_str();
        (name.starts_with("dependencies.checked_") && name.ends_with("_operation"))
            || *reason == ContractReason::DependenciesCheckedSurvivalConditionalTraining
    });
    if !supported && !operation_already_missing {
        unresolved.push(ContractReason::DependenciesCheckedEstimatorOperation);
    }
}

/// Replay the point estimate of a checked IV or linear front-door lowering from the carried
/// cross-product moments. Absent moments are not a replay failure here: the route then
/// stays under the missing-estimator-operation obligation.
pub(in crate::contract_section) fn note_cross_product_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
) {
    let Some(program) = contract.program.as_ref() else { return };
    let Some(snapshot) = super::cross_moments::Snapshot::of(contract) else { return };
    if snapshot.moments.is_none() {
        return;
    }
    let verdict = match (&program.checked_iv_lowering, &program.checked_frontdoor_lowering) {
        (Some(lowering), None) => {
            super::cross_moments::verify_iv_moments(&snapshot, body.estimate, lowering)
        }
        (None, Some(lowering)) => {
            super::cross_moments::verify_frontdoor_moments(&snapshot, body.estimate, lowering)
        }
        _ => return,
    };
    if let Err(reason) = verdict {
        unresolved.push(reason);
    }
}

pub(in crate::contract_section) fn note_linear_fit_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
) {
    if let Some(lowering) = contract
        .program
        .as_ref()
        .and_then(|program| program.checked_linear_adjustment_lowering.as_ref())
    {
        unresolved
            .retain(|reason| *reason != ContractReason::DependenciesLinearFitSufficientStatistics);
        if let Err(reason) = verify_linear_fit_moments(contract, body, lowering) {
            unresolved.push(reason);
        }
    }
}

fn functional_effect_over_class(contract: &AnalysisResultContractWire) -> bool {
    is_scalar_functional_effect_contract(contract)
        && matches!(contract.graph_class.as_str(), "Cpdag" | "Pag")
}

/// A path-restricted or natural direct effect, or an interventional distribution, answered
/// over a static graph posterior.
///
/// Such a result is answered per atom and mixed, so no single program reproduces it. The
/// contract instead carries the per-atom programs, their weights and the mixing rule, which
/// [`verify_graph_posterior_programs`] and [`verify_graph_posterior_mixture`] check.
fn graph_posterior_cross_world(contract: &AnalysisResultContractWire) -> bool {
    contract.structure_source == "graph_posterior"
        && ((matches!(contract.graph_class.as_str(), "Dag" | "Admg" | "Cpdag" | "Pag")
            && is_scalar_functional_effect_contract(contract)
            && matches!(
                contract.target.query,
                CausalQueryWire::PathSpecific(_) | CausalQueryWire::NestedCounterfactual { .. }
            ))
            // A distribution over the atoms of a temporal-ADMG posterior is answered per atom on
            // the contemporaneous projection, as the static classes are.
            || (matches!(
                contract.graph_class.as_str(),
                "Dag" | "Admg" | "TemporalAdmg" | "Cpdag" | "Pag"
            ) && is_functional_distribution_contract(contract)
                && matches!(contract.target.query, CausalQueryWire::Distribution(_))))
}

/// An interventional distribution over an equivalence class is published per completion: no
/// single program and provider law reproduces the class-level atoms, so the replay is that of
/// the class's own identification, not of one functional.
fn functional_distribution_over_class(contract: &AnalysisResultContractWire) -> bool {
    is_functional_distribution_contract(contract)
        && matches!(contract.graph_class.as_str(), "Cpdag" | "Pag")
}

pub(in crate::contract_section) fn note_checked_program_targets(
    contract: &AnalysisResultContractWire,
    unresolved: &mut Vec<ContractReason>,
) {
    if contract.program.as_ref().is_some_and(|program| {
        [
            program.functional_program.is_some(),
            program.checked_aipw_lowering.is_some(),
            program.checked_dr_lowering.is_some(),
            program.checked_frontdoor_lowering.is_some(),
            program.checked_iv_lowering.is_some(),
            program.checked_linear_adjustment_lowering.is_some(),
            program.checked_functional_response_grid.is_some(),
            program.checked_nested_counterfactual.is_some(),
        ]
        .into_iter()
        .filter(|present| *present)
        .count()
            > 1
    }) {
        unresolved.push(ContractReason::ProgramCheckedPayloadConflict);
    }
    if let Some(program) = contract.program.as_ref() {
        let estimator_matches = |expected: &[&str]| {
            contract
                .estimator
                .as_deref()
                .into_iter()
                .chain(program.commitments.resolved_estimator.as_deref())
                .all(|name| expected.contains(&name))
                && (contract.estimator.is_some()
                    || program.commitments.resolved_estimator.is_some())
        };
        let average_effect = matches!(contract.target.query, CausalQueryWire::AverageEffect { .. });
        if program.functional_program.is_some()
            && !((estimator_matches(&["functional.effect"])
                && matches!(
                    contract.target.query,
                    CausalQueryWire::AverageEffect { .. }
                        | CausalQueryWire::ConditionalEffect { .. }
                        | CausalQueryWire::PathSpecific(_)
                        | CausalQueryWire::NestedCounterfactual { .. }
                ))
                || (estimator_matches(&["functional.distribution"])
                    && matches!(contract.target.query, CausalQueryWire::Distribution(_))))
        {
            unresolved.push(ContractReason::ProgramFunctionalProgramTarget);
        }
        for (present, matches, reason) in [
            (
                program.checked_aipw_lowering.is_some(),
                average_effect && estimator_matches(&["aipw"]),
                ContractReason::ProgramCheckedAipwLoweringTarget,
            ),
            (
                program.checked_frontdoor_lowering.is_some(),
                average_effect && estimator_matches(&["frontdoor.linear_two_stage"]),
                ContractReason::ProgramCheckedFrontdoorLoweringTarget,
            ),
            (
                program.checked_iv_lowering.is_some(),
                average_effect && estimator_matches(&["iv.wald", "iv.2sls"]),
                ContractReason::ProgramCheckedIvLoweringTarget,
            ),
            (
                program.checked_linear_adjustment_lowering.is_some(),
                average_effect && estimator_matches(&["linear.adjustment.ate"]),
                ContractReason::ProgramCheckedLinearAdjustmentLoweringTarget,
            ),
            (
                program.checked_functional_response_grid.is_some(),
                is_response_functional_effect_contract(contract),
                ContractReason::ProgramCheckedFunctionalResponseGridTarget,
            ),
            (
                program.checked_nested_counterfactual.is_some(),
                matches!(contract.target.query, CausalQueryWire::NestedCounterfactual { .. })
                    && estimator_matches(&["mediation.linear"]),
                ContractReason::ProgramCheckedNestedCounterfactualTarget,
            ),
        ] {
            if present && !matches {
                unresolved.push(reason);
            }
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "Replay-dependency gaps stay one ordered match so a route cannot be named twice."
)]
pub(in crate::contract_section) fn note_replay_dependencies(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
) {
    // These prepared routes execute from retained model or estimator operations,
    // but their current result wires do not carry a portable operation and its
    // fitted data dependencies. Keep the artifact readable and name the missing
    // dependency instead of silently treating a checked in-process run as
    // independently replayable.
    let resolved_estimator = contract
        .program
        .as_ref()
        .and_then(|program| program.commitments.resolved_estimator.as_deref())
        .or(contract.estimator.as_deref());
    match resolved_estimator {
        Some("bayesian.basis.gcomp")
            if matches!(contract.target.query, CausalQueryWire::AverageEffect { .. }) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianBasisAteOperation);
        }
        Some("bayesian.basis.gcomp")
            if matches!(contract.target.query, CausalQueryWire::ConditionalEffect { .. }) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianBasisCateOperation);
        }
        Some("bayesian.robust_ate") => {
            unresolved.push(ContractReason::DependenciesCheckedBayesianRobustAteOperation);
        }
        Some("glm.adjustment") => {
            unresolved.push(ContractReason::DependenciesCheckedGlmOperation);
        }
        Some("rd.sharp") => {
            unresolved.push(ContractReason::DependenciesCheckedRdOperation);
        }
        Some("propensity.weighting" | "propensity.matching") => {
            unresolved.push(ContractReason::DependenciesCheckedPropensityOperation);
        }
        Some("response.kennedy_dr" | "response.riesz_ade" | "response.gam_derivative")
            if matches!(&contract.target.query, CausalQueryWire::Response(query)
                if matches!(query.functional,
                    crate::ResponseFunctionalWire::PointDerivative { .. }
                    | crate::ResponseFunctionalWire::AverageDerivative { .. }
                    | crate::ResponseFunctionalWire::DirectionalDerivative { .. }
                    | crate::ResponseFunctionalWire::Jacobian { .. })) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedDerivativeResponseOperation);
        }
        Some("response.kennedy_dr")
            if matches!(&contract.target.query, CausalQueryWire::Response(query)
                if matches!(query.functional, crate::ResponseFunctionalWire::MeanCurve { .. })) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedResponseGridOperation);
        }
        Some("response.intervention_gcomp" | "cell.aipw")
            if matches!(&contract.target.query, CausalQueryWire::Response(query)
                if matches!(query.functional, crate::ResponseFunctionalWire::InterventionResponse { .. })) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedInterventionResponseOperation);
        }
        // A static Bayesian response publishes a posterior over the retained
        // adjustment target; the sealed static response operation is its replay
        // dependency exactly as for the frequentist estimators above.
        Some("response.bayesian")
            if matches!(&contract.target.query, CausalQueryWire::Response(query)
                if query.temporal.is_none()
                    && matches!(query.functional, crate::ResponseFunctionalWire::MeanCurve { .. })) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedResponseGridOperation);
        }
        Some("response.bayesian")
            if matches!(&contract.target.query, CausalQueryWire::Response(query)
                if query.temporal.is_none()
                    && matches!(query.functional, crate::ResponseFunctionalWire::InterventionResponse { .. })) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedInterventionResponseOperation);
        }
        Some(
            "interference.ht_hajek"
            | "interference.cluster_neyman"
            | "interference.bayesian_gaussian"
            | "interference.cluster_bayesian_bootstrap",
        ) if matches!(contract.target.query, CausalQueryWire::Interference { .. }) => {
            unresolved.push(ContractReason::DependenciesCheckedInterferenceOperation);
        }
        Some("iv.bayesian_joint_linear")
            if matches!(contract.target.query, CausalQueryWire::AverageEffect { .. }) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianIvOperation);
        }
        Some("rd.bayesian_local_linear")
            if matches!(contract.target.query, CausalQueryWire::AverageEffect { .. }) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianRdOperation);
        }
        Some("bayesian.panel_did")
            if matches!(contract.target.query, CausalQueryWire::PanelDid(_)) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianPanelDidOperation);
        }
        Some("bayesian.synthetic_control")
            if matches!(contract.target.query, CausalQueryWire::SyntheticControl(_)) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianSyntheticControlOperation);
        }
        Some("bayesian.randomized_quantile")
            if matches!(contract.target.query, CausalQueryWire::AverageEffect { .. }) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianQuantileOperation);
        }
        Some("bayesian.piecewise_survival")
            if matches!(contract.target.query, CausalQueryWire::Survival(_)) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianSurvivalOperation);
        }
        Some("bayesian.continuous_dose_policy")
            if matches!(contract.target.query, CausalQueryWire::ContinuousDoseResponse(_)) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianDosePolicyOperation);
        }
        Some("bayesian.local_ratio")
            if matches!(contract.target.query, CausalQueryWire::LocalPolynomialRatio(_)) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedBayesianLocalRatioOperation);
        }
        Some(
            "bayesian.randomized_finite_population"
            | "bayesian.randomized_superpopulation"
            | "bayesian.complier_effect"
            | "bayesian.switchback_effect",
        ) if matches!(contract.target.query, CausalQueryWire::RandomizedEffect(_)) => {
            unresolved.push(ContractReason::DependenciesCheckedBayesianRandomizedOperation);
        }
        Some("transport.trial_ipw" | "transport.trial_bayesian_bootstrap")
            if matches!(contract.target.query, CausalQueryWire::Transport(_)) =>
        {
            unresolved.push(ContractReason::DependenciesCheckedTransportTrialOperation);
        }
        Some("gcm.fit" | "gcm.fit.bayesian")
            if matches!(contract.target.query, CausalQueryWire::Counterfactual { .. }) =>
        {
            unresolved.push(ContractReason::DependenciesFittedCounterfactualMechanisms);
        }
        _ => {}
    }
    if resolved_estimator == Some("linear.adjustment.ate")
        && body.identification.status == "graph_dependent"
        && body.structural_response.is_some()
    {
        unresolved.push(ContractReason::DependenciesCheckedUnknownTieredAverageOperation);
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.target.query, CausalQueryWire::AverageEffect { .. })
        && resolved_estimator == Some("linear.adjustment.ate")
        && contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference.eq_ignore_ascii_case("frequentist")
        })
    {
        unresolved.push(if matches!(contract.graph_class.as_str(), "Cpdag" | "Pag") {
            ContractReason::DependenciesCheckedClassGraphPosteriorEffectOperation
        } else {
            ContractReason::DependenciesCheckedGraphPosteriorEffectOperation
        });
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Dag" | "Cpdag" | "Pag")
        && matches!(contract.target.query, CausalQueryWire::AverageEffect { .. })
        && resolved_estimator == Some("bayesian.gcomp")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(if contract.graph_class == "Dag" {
            ContractReason::DependenciesCheckedBayesianGraphPosteriorAteOperation
        } else {
            ContractReason::DependenciesCheckedClassGraphPosteriorEffectOperation
        });
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Dag" | "Cpdag" | "Pag")
        && matches!(contract.target.query, CausalQueryWire::ConditionalEffect { .. })
        && resolved_estimator == Some("conditional.linear.adjustment")
        && contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference.eq_ignore_ascii_case("frequentist")
        })
    {
        unresolved.push(if contract.graph_class == "Dag" {
            ContractReason::DependenciesCheckedGraphPosteriorEffectOperation
        } else {
            ContractReason::DependenciesCheckedClassGraphPosteriorEffectOperation
        });
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Dag" | "Cpdag" | "Pag")
        && matches!(contract.target.query, CausalQueryWire::ConditionalEffect { .. })
        && resolved_estimator == Some("conditional.bayesian")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(if contract.graph_class == "Dag" {
            ContractReason::DependenciesCheckedBayesianGraphPosteriorAteOperation
        } else {
            ContractReason::DependenciesCheckedClassGraphPosteriorEffectOperation
        });
    }
    if matches!(contract.graph_class.as_str(), "Cpdag" | "Pag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::AverageEffect { .. })
        && contract.program.as_ref().is_some_and(|program| {
            (resolved_estimator == Some("linear.adjustment.ate")
                && program.commitments.inference.eq_ignore_ascii_case("frequentist"))
                || (resolved_estimator == Some("bayesian.gcomp")
                    && program.commitments.inference.eq_ignore_ascii_case("bayesian"))
        })
    {
        unresolved.push(ContractReason::DependenciesCheckedStaticClassEffectOperation);
    }
    if matches!(contract.graph_class.as_str(), "Cpdag" | "Pag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::ConditionalEffect { .. })
        && resolved_estimator == Some("conditional.bayesian")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianClassConditionalOperation);
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Admg" | "TemporalAdmg")
        && matches!(contract.target.query, CausalQueryWire::AverageEffect { .. })
        && resolved_estimator == Some("functional.effect")
    {
        unresolved.push(ContractReason::DependenciesCheckedGraphPosteriorEffectOperation);
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Admg" | "TemporalAdmg")
        && matches!(contract.target.query, CausalQueryWire::Response(_))
        && resolved_estimator == Some("functional.effect")
    {
        unresolved.push(ContractReason::DependenciesCheckedAdmgGraphPosteriorResponseOperation);
    }
    let static_response_estimator = matches!(
        resolved_estimator,
        Some("response.intervention_gcomp" | "response.kennedy_dr" | "response.bayesian")
    );
    if matches!(contract.graph_class.as_str(), "Cpdag" | "Pag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(&contract.target.query, CausalQueryWire::Response(query)
        if query.temporal.is_none()
            && matches!(
                query.functional,
                crate::ResponseFunctionalWire::MeanCurve { .. }
                    | crate::ResponseFunctionalWire::InterventionResponse { .. }
            ))
        && static_response_estimator
    {
        // The completion envelope and per-completion mixing are the replay
        // dependency; one scalar program cannot represent the class family.
        unresolved.push(ContractReason::DependenciesCheckedStaticClassResponseOperation);
    }
    if contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Dag" | "Cpdag" | "Pag")
        && matches!(&contract.target.query, CausalQueryWire::Response(query)
        if query.temporal.is_none()
            && matches!(
                query.functional,
                crate::ResponseFunctionalWire::MeanCurve { .. }
                    | crate::ResponseFunctionalWire::InterventionResponse { .. }
            ))
        && static_response_estimator
    {
        // The atom-wise checked execution and frozen graph mass are the
        // replay dependency; one scalar program cannot represent the family.
        unresolved.push(ContractReason::DependenciesCheckedGraphPosteriorResponseOperation);
    }
    if matches!(contract.graph_class.as_str(), "Dag" | "Cpdag" | "Pag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::ConditionalEffect { .. })
        && resolved_estimator == Some("conditional.linear.adjustment")
        && contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference.eq_ignore_ascii_case("frequentist")
        })
    {
        unresolved.push(ContractReason::DependenciesCheckedConditionalEffectOperation);
    }
    if contract.graph_class == "Dag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::Mediation { .. })
        && resolved_estimator == Some("mediation.linear")
        && contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference.eq_ignore_ascii_case("frequentist")
        })
    {
        unresolved.push(ContractReason::DependenciesCheckedMediationOperation);
    }
    if contract.graph_class == "Dag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::Mediation { .. })
        && resolved_estimator == Some("mediation.linear")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianMediationOperation);
    }
    if matches!(contract.graph_class.as_str(), "Dag" | "TemporalDag")
        && contract.structure_source == "explicit"
        && matches!(
            contract.target.query,
            CausalQueryWire::AnomalyAttribution { .. } | CausalQueryWire::ChangeAttribution { .. }
        )
        && ((resolved_estimator == Some("gcm.fit")
            && contract.program.as_ref().is_some_and(|program| {
                program.commitments.inference.eq_ignore_ascii_case("frequentist")
            }))
            || (matches!(contract.target.query, CausalQueryWire::AnomalyAttribution { .. })
                && resolved_estimator == Some("gcm.fit.bayesian")
                && contract.program.as_ref().is_some_and(|program| {
                    program.commitments.inference.eq_ignore_ascii_case("bayesian")
                }))
            || (matches!(contract.target.query, CausalQueryWire::ChangeAttribution { .. })
                && resolved_estimator == Some("gcm.attribution.bayesian")
                && contract.program.as_ref().is_some_and(|program| {
                    program.commitments.inference.eq_ignore_ascii_case("bayesian")
                })))
    {
        unresolved.push(ContractReason::DependenciesCheckedAttributionOperation);
    }
    if contract.graph_class == "Dag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::ConditionalEffect { .. })
        && resolved_estimator == Some("conditional.bayesian")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianConditionalOperation);
    }
    if contract.graph_class == "Dag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::AverageEffect { .. })
        && resolved_estimator == Some("bayesian.gcomp")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianDagAteOperation);
    }
    let program_inference =
        contract.program.as_ref().map(|program| program.commitments.inference.to_ascii_lowercase());
    let temporal_response_procedure = matches!(
        (resolved_estimator, program_inference.as_deref()),
        (Some("temporal.response.gcomp"), Some("frequentist"))
            | (Some("response.temporal.bayesian"), Some("bayesian"))
    );
    let direct_temporal_response = matches!(&contract.target.query, CausalQueryWire::Response(query)
        if matches!(
            query.functional,
            crate::ResponseFunctionalWire::MeanCurve { .. }
                | crate::ResponseFunctionalWire::InterventionResponse { .. }
        ) && matches!(query.observation, crate::ObservationSpecWire::Complete));
    if contract.graph_class == "TemporalDag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && direct_temporal_response
        && temporal_response_procedure
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalResponseOperation);
    }
    if matches!(contract.graph_class.as_str(), "TemporalCpdag" | "TemporalPag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && direct_temporal_response
        && temporal_response_procedure
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalClassResponseOperation);
    }
    if matches!(contract.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag")
        && contract.structure_source == "graph_posterior"
        && direct_temporal_response
        && temporal_response_procedure
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalGraphPosteriorResponseOperation);
    }
    if contract.graph_class == "TemporalDag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::TemporalEffect { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && matches!(
            resolved_estimator,
            Some("temporal.linear.adjustment" | "temporal.sequential.gcomp")
        )
        && contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference.eq_ignore_ascii_case("frequentist")
        })
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalDagEffectOperation);
    }
    if contract.graph_class == "TemporalDag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::TemporalEffect { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && resolved_estimator == Some("bayesian.temporal.gcomp")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianTemporalDagEffectOperation);
    }
    if contract.graph_class == "TemporalDag"
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::TemporalEffect { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && resolved_estimator == Some("temporal.sequential.gcomp")
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianTemporalDagEffectOperation);
    }
    if matches!(contract.graph_class.as_str(), "TemporalDag" | "TemporalCpdag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted" | "graph_posterior")
        && matches!(contract.target.query, CausalQueryWire::Mediation { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && matches!(resolved_estimator, Some("temporal.mediation" | "temporal.mediation.bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalMediationOperation);
    }
    if matches!(contract.graph_class.as_str(), "TemporalCpdag" | "TemporalPag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::TemporalEffect { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && matches!(
            resolved_estimator,
            Some("temporal.linear.adjustment" | "temporal.sequential.gcomp")
        )
        && contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference.eq_ignore_ascii_case("frequentist")
        })
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalClassEffectOperation);
    }
    if matches!(contract.graph_class.as_str(), "TemporalCpdag" | "TemporalPag")
        && matches!(contract.structure_source.as_str(), "explicit" | "accepted")
        && matches!(contract.target.query, CausalQueryWire::TemporalEffect { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && matches!(
            resolved_estimator,
            Some("bayesian.temporal.gcomp" | "temporal.sequential.gcomp")
        )
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.commitments.inference.eq_ignore_ascii_case("bayesian"))
    {
        unresolved.push(ContractReason::DependenciesCheckedBayesianTemporalClassEffectOperation);
    }
    if matches!(contract.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag")
        && contract.structure_source == "graph_posterior"
        && matches!(contract.target.query, CausalQueryWire::TemporalEffect { .. })
        && contract.data_snapshot.as_ref().is_some_and(|snapshot| snapshot.modality == "series")
        && matches!(
            resolved_estimator,
            Some(
                "temporal.linear.adjustment"
                    | "bayesian.temporal.gcomp"
                    | "temporal.sequential.gcomp"
            )
        )
    {
        unresolved.push(ContractReason::DependenciesCheckedTemporalGraphPosteriorEffectOperation);
    }
}

pub(in crate::contract_section) fn note_functional_and_nested_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
    limits: &ReplayLimits,
) {
    if is_functional_distribution_contract(contract) && body.interventional_distribution.is_none() {
        // Pre-atom artifacts remain decodable, but cannot independently verify
        // the distribution that produced the scalar summary.
        unresolved.push(ContractReason::BodyInterventionalDistribution);
    } else if crate::analysis_result_artifact::validate_interventional_distribution(body).is_err() {
        // Decoding already refuses such bodies; a caller verifying an
        // in-memory body must see the same refusal.
        unresolved.push(ContractReason::BodyInterventionalDistribution);
    }
    let factor_laws = contract
        .data_snapshot
        .as_ref()
        .and_then(|snapshot| snapshot.distribution_factor_laws.as_ref());
    let posterior_inference = contract.program.as_ref().is_some_and(|program| {
        program.commitments.inference == "bayesian" || program.commitments.prior_required
    }) || contract
        .inference_binding
        .as_ref()
        .is_some_and(|binding| binding.inference == "bayesian" || binding.bayesian.is_some());
    let posterior_distribution =
        is_functional_distribution_contract(contract) && posterior_inference;
    let functional_effect = is_scalar_functional_effect_contract(contract);
    let graph_posterior_effect = contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Admg" | "TemporalAdmg")
        && contract
            .program
            .as_ref()
            .and_then(|program| program.commitments.resolved_estimator.as_deref())
            .or(contract.estimator.as_deref())
            == Some("functional.effect");
    // Equivalence-class and posterior-atom effects have per-member programs instead of a
    // single functional that can replay the class-level result.
    let graph_posterior_functional_effect = graph_posterior_effect
        || functional_effect_over_class(contract)
        || graph_posterior_cross_world(contract);
    let posterior_functional_effect = functional_effect && posterior_inference;
    if posterior_distribution {
        // Posterior atoms require joint per-draw factor tables and draw
        // identity. Empirical marginal laws cannot replay their weights.
        unresolved.push(ContractReason::DependenciesDistributionPosteriorFactorDraws);
    }
    if is_functional_distribution_contract(contract) && factor_laws.is_none() {
        // The checked expression proves what to evaluate, while the data snapshot
        // only carries partition digests. Without portable factor laws a detached
        // consumer cannot recompute the atom probabilities.
        unresolved.push(ContractReason::DependenciesDistributionFactorLaws);
    }
    if functional_effect
        && factor_laws.is_none()
        && !posterior_functional_effect
        && !graph_posterior_functional_effect
    {
        unresolved.push(ContractReason::DependenciesFunctionalEffectFactorLaws);
    }
    if posterior_functional_effect && !graph_posterior_functional_effect {
        // The scalar provider law is enough for a frequentist point replay, but Bayesian
        // results require the shared row weights for every posterior draw.
        unresolved.push(ContractReason::DependenciesFunctionalEffectPosteriorDraws);
    }
    note_functional_response_replay(
        contract,
        body,
        unresolved,
        limits,
        graph_posterior_effect,
        posterior_inference,
    );
    if body.identification.query != body.query {
        unresolved.push(ContractReason::BodyIdentificationQuery);
    }
    note_distribution_atom_replay(contract, body, unresolved, limits, posterior_distribution);
    note_scalar_effect_replay(
        contract,
        body,
        unresolved,
        limits,
        functional_effect,
        posterior_functional_effect,
        graph_posterior_functional_effect,
    );
    note_nested_point_replay(contract, body, unresolved, functional_effect);
}

/// Replay a point distribution when its executable program and factor laws are present.
fn note_distribution_atom_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
    limits: &ReplayLimits,
    posterior_distribution: bool,
) {
    if is_functional_distribution_contract(contract)
        && !posterior_distribution
        && !functional_distribution_over_class(contract)
        && !graph_posterior_cross_world(contract)
    {
        match (
            body.interventional_distribution.as_ref(),
            contract.program.as_ref().and_then(|program| program.functional_program.as_ref()),
            contract
                .data_snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.distribution_factor_laws.as_ref()),
        ) {
            (Some(result), Some(program), Some(laws)) => {
                if let Err(reason) = crate::distribution_replay::replay_distribution_atoms(
                    &body.query,
                    result,
                    program,
                    laws,
                    limits,
                ) {
                    unresolved.push(reason);
                }
            }
            _ => {
                if !unresolved.contains(&ContractReason::DependenciesDistributionFactorLaws) {
                    unresolved.push(ContractReason::DependenciesDistributionFactorLaws);
                }
            }
        }
    }
}

/// Replay a scalar functional effect or record its missing inputs.
fn note_scalar_effect_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
    limits: &ReplayLimits,
    functional_effect: bool,
    posterior_functional_effect: bool,
    graph_posterior_functional_effect: bool,
) {
    if functional_effect && !posterior_functional_effect && !graph_posterior_functional_effect {
        match (
            contract.program.as_ref().and_then(|program| program.functional_program.as_ref()),
            contract
                .data_snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.distribution_factor_laws.as_ref()),
        ) {
            (Some(program), Some(laws)) => {
                if let Err(reason) = crate::distribution_replay::replay_functional_scalar(
                    &body.query,
                    body.estimate,
                    program,
                    laws,
                    limits,
                ) {
                    unresolved.push(reason);
                }
            }
            (_, None) => {
                if !unresolved.contains(&ContractReason::DependenciesFunctionalEffectFactorLaws) {
                    unresolved.push(ContractReason::DependenciesFunctionalEffectFactorLaws);
                }
            }
            (None, Some(_)) => unresolved.push(ContractReason::ProgramFunctionalProgram),
        }
    }
}

/// Replay nested points that do not use the functional-effect route.
fn note_nested_point_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
    functional_effect: bool,
) {
    if matches!(contract.target.query, crate::CausalQueryWire::NestedCounterfactual { .. })
        && !functional_effect
    {
        if matches!(contract.graph_class.as_str(), "TemporalDag" | "TemporalCpdag" | "TemporalPag")
        {
            if let Err(reason) = verify_temporal_nested_point(contract, body) {
                unresolved.push(reason);
            }
        } else if let Err(reason) = verify_nested_counterfactual_result(contract, body) {
            unresolved.push(reason);
        }
    }
}

fn note_functional_response_replay(
    contract: &AnalysisResultContractWire,
    body: &AnalysisResultWire,
    unresolved: &mut Vec<ContractReason>,
    limits: &ReplayLimits,
    graph_posterior_effect: bool,
    posterior_inference: bool,
) {
    if is_response_functional_effect_contract(contract) {
        if graph_posterior_effect {
            // The atom-wise checked execution and frozen graph mass are the
            // replay dependency; one scalar program cannot represent the family.
        } else if posterior_inference {
            unresolved.push(ContractReason::DependenciesFunctionalEffectResponsePosteriorDraws);
        } else {
            match (
                contract
                    .program
                    .as_ref()
                    .and_then(|program| program.checked_functional_response_grid.as_ref()),
                contract
                    .data_snapshot
                    .as_ref()
                    .and_then(|snapshot| snapshot.distribution_factor_laws.as_ref()),
                body.response.as_ref(),
            ) {
                (Some(grid), Some(laws), Some(response)) => {
                    if let Err(reason) = replay_functional_response_grid(
                        &contract.target.query,
                        grid,
                        &response.estimate,
                        laws,
                        limits,
                    ) {
                        unresolved.push(reason);
                    }
                }
                (None, _, _) => {
                    unresolved.push(ContractReason::ProgramFunctionalEffectResponseGrid);
                }
                (_, None, _) => {
                    unresolved.push(ContractReason::DependenciesFunctionalEffectResponseFactorLaws);
                }
                (_, _, None) => unresolved.push(ContractReason::BodyResponse),
            }
        }
    }
}

#[allow(
    clippy::too_many_lines,
    reason = "flat field-by-field wire check or conversion; the arms are independent and splitting would only scatter the list"
)]
pub(in crate::contract_section) fn note_published_claim(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    unresolved: &mut Vec<ContractReason>,
) {
    if contract.target.schema.variable_names() != header.variable_names {
        unresolved.push(ContractReason::HeaderVariableNames);
    }
    if let Some(slot) = contract.reasoning.identification.value.as_ref() {
        if slot.status != body.identification.status {
            unresolved.push(ContractReason::IdentificationStatus);
        }
        if validate_mixture_masses(
            slot.identified_mass,
            slot.unidentified_mass,
            slot.unevaluable_mass,
            slot.incomplete_search_mass,
        )
        .is_err()
        {
            unresolved.push(ContractReason::ReasoningIdentificationMasses);
        }
        if let Some(structural) = &body.structural_response {
            let masses_match =
                restated_masses_agree(slot.identified_mass, structural.identified_mass)
                    && restated_masses_agree(slot.unidentified_mass, structural.unidentified_mass)
                    && restated_masses_agree(slot.unevaluable_mass, structural.unevaluable_mass)
                    && restated_masses_agree(
                        slot.incomplete_search_mass,
                        structural.subsampled_out_mass,
                    );
            if !masses_match {
                unresolved.push(ContractReason::ReasoningIdentificationMasses);
            }
            if slot.weight_basis.as_deref() != Some(weight_basis_name(structural.weight_basis)) {
                unresolved.push(ContractReason::ReasoningIdentificationWeightBasis);
            }
        }
    }
    if let Some(product) = &contract.identification_product {
        if !identification_product_matches_body(product, body) {
            unresolved.push(ContractReason::BodyIdentificationProduct);
        }
        if let Err(reason) = super::replay::verify_carried_estimands(contract) {
            unresolved.push(reason);
        }
    } else if contract.identities.identification_product.is_some() {
        unresolved.push(ContractReason::IdentitiesIdentificationProduct);
    }
    if contract_uses_estimator(contract, "frontdoor.linear_two_stage")
        && !body.assumptions.iter().any(|assumption| {
            matches!(&assumption.assumption,
                crate::trace::AssumptionTagWire::ParametricRestriction { id, .. }
                    if id == "frontdoor.linear_path_product")
        })
    {
        unresolved.push(ContractReason::BodyFrontdoorAssumption);
    }
    require_present(
        unresolved,
        ContractReason::IdentitiesIdentification,
        contract.identification.as_ref(),
    );
    require_present(unresolved, ContractReason::IdentitiesProgram, contract.program.as_ref());
    require_present(
        unresolved,
        ContractReason::IdentitiesInferenceBinding,
        contract.inference_binding.as_ref(),
    );
    require_present(
        unresolved,
        ContractReason::IdentitiesObservation,
        contract.observation.as_ref(),
    );
    require_present(
        unresolved,
        ContractReason::IdentitiesDataSnapshot,
        contract.data_snapshot.as_ref(),
    );
    if let Some(claim) = &contract.claim {
        if !claim_id_matches(contract, claim, body) {
            unresolved.push(ContractReason::ClaimId);
        }
        if claim.kind == "point" && !claim_value_matches_body(claim, body) {
            unresolved.push(ContractReason::ClaimValue);
        }
        if claim.kind != "point" && claim.value_bits.is_some() {
            unresolved.push(ContractReason::ClaimValue);
        }
        if claim.kind != claim_kind_name_of_section(body, &contract.reasoning.identification) {
            unresolved.push(ContractReason::ClaimKind);
        }
        let support = contract.reasoning.support.value.as_ref();
        if let Some(slot) = support {
            let empirical = support_empirical(&body.refutations, &body.diagnostics)
                .unwrap_or_else(|| "unavailable:not_evaluated".into());
            if slot.empirical != empirical {
                unresolved.push(ContractReason::ReasoningSupportEmpirical);
            }
            if let (CausalQueryWire::Survival(query), Some(curve)) = (&body.query, &body.survival)
                && query.target_cause.is_some()
            {
                let coordinate = crate::graphless_support::survival_pointwise_key(
                    query.delayed_entry.is_some(),
                    !query.censoring_columns.is_empty(),
                    true,
                )
                .map(|key| {
                    format!(
                        "graphless:{}/{}/{}/{}",
                        key.family, key.design, key.method, key.inference_claim
                    )
                });
                let claimed = slot.matrix_status == "supported"
                    && coordinate.is_some()
                    && slot.matrix_coordinate == coordinate;
                let carried = curve.graphless_support_status.as_deref() == Some("supported");
                if carried != claimed || (slot.matrix_status == "supported" && !claimed) {
                    unresolved.push(ContractReason::ReasoningSupport);
                }
            }
        }
        let domains = claim_domains_of_section(support, &contract.reasoning.identification);
        if claim.identification_domain != domains.identification
            || claim.support_domain != domains.support
            || claim.evaluated_domain != domains.evaluated
        {
            unresolved.push(ContractReason::ClaimDomains);
        }
        if claim.execution.is_some() && contract.execution.is_none() {
            unresolved.push(ContractReason::IdentitiesExecution);
        }
        let survival_calibration = match (&body.query, &body.survival) {
            (CausalQueryWire::Survival(query), Some(curve))
                if (query.delayed_entry.is_some() || query.stratified_censoring.is_some())
                    && (curve.difference_band.is_some()
                        || (query.target_cause.is_some()
                            && curve.difference_at_tau_interval.is_some())) =>
            {
                survival_calibration_basis_binding(query, curve, &claim.calibration)
            }
            _ => SurvivalCalibrationBinding::Current,
        };
        if survival_calibration == SurvivalCalibrationBinding::Mismatch {
            unresolved.push(ContractReason::ClaimCalibrationBasis);
        }
        verify_claim_calibration(
            contract,
            claim,
            survival_calibration == SurvivalCalibrationBinding::HistoricalUnmeasured,
            unresolved,
        );
        if let CausalQueryWire::LongitudinalRegime(query) = &body.query
            && matches!(query.method.as_str(), "compare_schedules" | "learn_schedule")
        {
            let actual =
                claim.calibration.basis.as_ref().map(|basis| basis.key.functional.as_str());
            let secondary = claim.calibration.secondary.as_slice();
            let declared = query.schedule_calibration_coordinates().or_else(|| {
                if actual.is_none() {
                    None
                } else if query.calibration_design.is_none() {
                    query.schedule_calibration_geometry()
                } else if longitudinal_unmeasured_claim(&claim.calibration) {
                    query.schedule_declared_calibration_coordinates()
                } else {
                    None
                }
            });
            let actual_secondary = secondary
                .first()
                .and_then(|slot| slot.basis.as_ref())
                .map(|basis| basis.key.functional.as_str());
            if actual != declared.map(|(primary, _)| primary)
                || actual_secondary != declared.and_then(|(_, secondary)| secondary)
                || secondary.len() != usize::from(actual_secondary.is_some())
            {
                unresolved.push(ContractReason::ClaimCalibrationBasis);
            }
        }
        if let CausalQueryWire::LongitudinalRegime(query) = &body.query
            && query.method == "fitted_g_formula"
        {
            let basis = claim.calibration.basis.as_ref();
            let declared = query.fitted_q_calibration_design().or_else(|| {
                (query.calibration_design.is_none() && basis.is_some())
                    .then(|| query.fitted_q_calibration_geometry())
                    .flatten()
            });
            if basis.map(|basis| basis.key.functional.as_str()) != declared
                || basis.is_some_and(|basis| {
                    basis.scope.replicates_ok
                        != body
                            .longitudinal_regime
                            .as_ref()
                            .and_then(|fit| fit.fitted_q_bootstrap_replicates_ok)
                            .and_then(|completed| u32::try_from(completed).ok())
                })
            {
                unresolved.push(ContractReason::ClaimCalibrationBasis);
            }
        }
        if let CausalQueryWire::LongitudinalRegime(query) = &body.query
            && let Some(slot) = support
            && let Some(key) = query
                .fitted_q_calibration_design()
                .and_then(crate::graphless_support::fitted_q_key)
                .or_else(|| {
                    query.schedule_calibration_coordinates()?;
                    crate::graphless_support::longitudinal_schedule_key(
                        query.calibration_design.as_deref()?,
                    )
                })
        {
            let coordinate = format!(
                "graphless:{}/{}/{}/{}",
                key.family, key.design, key.method, key.inference_claim
            );
            let carried = body
                .longitudinal_regime
                .as_ref()
                .is_some_and(|fit| fit.graphless_support_status.as_deref() == Some("supported"));
            if carried != (slot.matrix_status == "supported")
                || carried != (slot.matrix_coordinate.as_deref() == Some(coordinate.as_str()))
            {
                unresolved.push(ContractReason::ReasoningSupport);
            }
        }
        if let CausalQueryWire::LongitudinalRegime(query) = &body.query
            && query.periods == 4
            && query.method == "sequential_dr"
        {
            let fit = body.longitudinal_regime.as_ref();
            let design = query
                .four_period_dr_calibration_design()
                .or_else(|| {
                    (query.calibration_design.is_none() && claim.calibration.basis.is_some())
                        .then(|| query.four_period_dr_calibration_geometry())
                        .flatten()
                })
                .filter(|_| fit.is_some_and(|fit| fit.value_interval_95.is_some()));
            if claim.calibration.basis.as_ref().map(|basis| basis.key.functional.as_str()) != design
            {
                unresolved.push(ContractReason::ClaimCalibrationBasis);
            }
            if let (Some(slot), Some(key)) =
                (support, crate::graphless_support::sequential_dr_key(4))
            {
                let coordinate = format!(
                    "graphless:{}/{}/{}/{}",
                    key.family, key.design, key.method, key.inference_claim
                );
                let carried = fit.is_some_and(|fit| {
                    fit.graphless_support_status.as_deref() == Some("supported")
                });
                if carried != (slot.matrix_status == "supported")
                    || carried != (slot.matrix_coordinate.as_deref() == Some(coordinate.as_str()))
                {
                    unresolved.push(ContractReason::ReasoningSupport);
                }
            }
        }
    }
}

#[derive(PartialEq, Eq)]
enum SurvivalCalibrationBinding {
    Current,
    HistoricalUnmeasured,
    Mismatch,
}

fn survival_calibration_basis_binding(
    query: &crate::query_wire::SurvivalQueryWire,
    curve: &crate::analysis_result_artifact::SurvivalWire,
    slot: &super::CalibrationSlotWire,
) -> SurvivalCalibrationBinding {
    use crate::graphless_support::{
        incidence_calibration_functional, survival_band_calibration_functional,
    };
    let Some(basis) = &slot.basis else {
        return SurvivalCalibrationBinding::Mismatch;
    };
    if basis.key.query != "Survival" || !slot.secondary.is_empty() {
        return SurvivalCalibrationBinding::Mismatch;
    }
    let (functional, replicates_ok) = match basis.key.interval_method.as_str() {
        "simultaneous_band" => {
            let Some(band) = &curve.difference_band else {
                return SurvivalCalibrationBinding::Mismatch;
            };
            (
                survival_band_calibration_functional(
                    query,
                    curve.assignment_counts,
                    curve.bootstrap_replicates_requested,
                    band.replicates_ok,
                    &band.times,
                ),
                Some(band.replicates_ok),
            )
        }
        "percentile_bootstrap"
            if curve.difference_band.is_none() && curve.difference_at_tau_interval.is_some() =>
        {
            (
                incidence_calibration_functional(
                    query,
                    curve.minimum_event_risk_set,
                    curve.minimum_horizon_risk_set,
                    curve.bootstrap_replicates_requested,
                    curve.bootstrap_replicates_ok,
                    curve.assignment_counts,
                ),
                curve.bootstrap_replicates_ok,
            )
        }
        _ => return SurvivalCalibrationBinding::Mismatch,
    };
    let Some(functional) = functional else {
        return SurvivalCalibrationBinding::Mismatch;
    };
    if replicates_ok != basis.scope.replicates_ok
        || !curve.assignment_counts.is_some_and(|[control, treated]| {
            u64::try_from(control.saturating_add(treated)) == Ok(basis.scope.row_count)
        })
    {
        return SurvivalCalibrationBinding::Mismatch;
    }
    let current = functional == basis.key.functional;
    let historical =
        functional.strip_suffix("+scope=unmeasured_design") == Some(basis.key.functional.as_str());
    // Pre-release 3.1 used the bare key for supported designs outside the
    // benchmark. An authentic unmeasured slot makes no coverage assertion,
    // even if a record has since been added. Preserve it without lookup.
    if (current || historical)
        && basis.key.posterior.is_empty()
        && basis.key.identification == "point"
        && basis.scope.posterior_draws.is_none()
        && *slot
            == super::CalibrationSlotWire::not_measured(
                crate::calibration::CONSTRUCTION_NOT_MEASURED,
            )
            .with_basis(basis)
    {
        return SurvivalCalibrationBinding::HistoricalUnmeasured;
    }
    if current { SurvivalCalibrationBinding::Current } else { SurvivalCalibrationBinding::Mismatch }
}

/// Producer validation permits readable exports with explicitly unavailable
/// replay dependencies. Independent consumption receives the unfiltered
/// refusals from [`verify_contract_against_body`]. A malformed present payload
/// remains fatal.
///
/// An encoder that is also given the source witness it will embed passes it as `source`: the
/// same replay a consumer runs decides whether the body is reproduced, under the default
/// bounds. With `None` the verification is that of a compact artifact.
pub(crate) fn verify_contract_for_encoding_with_source(
    header: &AnalysisResultHeader,
    body: &AnalysisResultWire,
    contract: &AnalysisResultContractWire,
    source: Option<&crate::SourceWitnessWire>,
) -> Vec<Arc<str>> {
    let bounds = SourceReplayBounds::default();
    let source = source.map(|witness| SourceReplay {
        state: SourceWitnessState::Present(witness),
        bounds: &bounds,
    });
    publish_reasons(producer_encoding_unresolved(
        contract,
        contract_unresolved_with_source(
            header,
            body,
            contract,
            &ReplayLimits::default(),
            source.as_ref(),
        ),
    ))
}

pub(in crate::contract_section) fn producer_encoding_unresolved(
    contract: &AnalysisResultContractWire,
    mut unresolved: Vec<ContractReason>,
) -> Vec<ContractReason> {
    unresolved.retain(|key| !key.omitted_when_encoding());
    // Preserve portable structural artifacts while making the missing replay
    // input explicit to independent consumers.
    if is_functional_distribution_contract(contract) {
        unresolved.retain(|key| *key != ContractReason::DependenciesDistributionFactorLaws);
        unresolved
            .retain(|key| *key != ContractReason::DependenciesDistributionPosteriorFactorDraws);
    }
    if is_scalar_functional_effect_contract(contract) {
        unresolved.retain(|key| *key != ContractReason::DependenciesFunctionalEffectFactorLaws);
        unresolved.retain(|key| *key != ContractReason::DependenciesFunctionalEffectPosteriorDraws);
    }
    if is_response_functional_effect_contract(contract) {
        unresolved.retain(|key| *key != ContractReason::ProgramFunctionalEffectResponseGrid);
        unresolved
            .retain(|key| *key != ContractReason::DependenciesFunctionalEffectResponseFactorLaws);
        unresolved.retain(|key| {
            *key != ContractReason::DependenciesFunctionalEffectResponsePosteriorDraws
        });
    }
    if contract
        .program
        .as_ref()
        .is_some_and(|program| program.checked_linear_adjustment_lowering.is_some())
    {
        unresolved.retain(|key| *key != ContractReason::DependenciesLinearFitSufficientStatistics);
    }
    if is_aipw_contract(contract) && contract.program.is_some() {
        if contract.program.as_ref().is_some_and(|program| program.checked_aipw_lowering.is_none())
        {
            unresolved.retain(|key| *key != ContractReason::ProgramCheckedAipwLowering);
        }
        if contract.checked_aipw_rows.is_none() && contract.identities.checked_aipw_rows.is_none() {
            unresolved.retain(|key| *key != ContractReason::CheckedAipwRowBinding);
        }
    }
    // A linear adjustment executed through ordinary dispatch (caller validators are attested
    // evidence the checked linear route does not run) carries no lowering. Encoding preserves
    // that artifact; an independent consumer keeps the lowering unresolved.
    let is_linear = contract.estimator.as_deref() == Some("linear.adjustment.ate")
        || contract.program.as_ref().is_some_and(|program| {
            program.commitments.resolved_estimator.as_deref() == Some("linear.adjustment.ate")
        });
    if is_linear
        && contract
            .program
            .as_ref()
            .is_some_and(|program| program.checked_linear_adjustment_lowering.is_none())
    {
        unresolved.retain(|key| *key != ContractReason::ProgramCheckedLinearAdjustmentLowering);
    }
    let is_iv = matches!(contract.estimator.as_deref(), Some("iv.wald" | "iv.2sls"))
        || contract.program.as_ref().is_some_and(|program| {
            matches!(program.commitments.resolved_estimator.as_deref(), Some("iv.wald" | "iv.2sls"))
        });
    if is_iv
        && contract.program.as_ref().is_some_and(|program| program.checked_iv_lowering.is_none())
    {
        unresolved.retain(|key| *key != ContractReason::ProgramCheckedIvLowering);
    }
    unresolved
}

fn longitudinal_unmeasured_claim(slot: &CalibrationSlotWire) -> bool {
    let mut primary = slot.clone();
    primary.secondary.clear();
    crate::calibration::longitudinal_unmeasured_receipt(&primary)
        && slot.secondary.iter().all(crate::calibration::longitudinal_unmeasured_receipt)
}

/// Re-derive the claim's calibration slot from the basis it carries and check
/// that basis against the payloads this contract rehashes.
pub(in crate::contract_section) fn verify_claim_calibration(
    contract: &AnalysisResultContractWire,
    claim: &ClaimSectionWire,
    historical_unmeasured: bool,
    unresolved: &mut Vec<ContractReason>,
) {
    let slot = &claim.calibration;
    let statuses_ok = std::iter::once(slot).chain(slot.secondary.iter()).all(|slot| {
        matches!(
            slot.status.as_str(),
            "calibrated" | "outside_measured_scope" | "measured_below_nominal" | "not_measured"
        )
    });
    if !statuses_ok
        || (!historical_unmeasured && !crate::calibration::historical_slot_matches(slot))
    {
        unresolved.push(ContractReason::ClaimCalibration);
    }
    let consistent = std::iter::once(slot)
        .chain(slot.secondary.iter())
        .filter_map(|slot| slot.basis.as_ref())
        .all(|basis| calibration_basis_matches_contract(contract, basis));
    if !consistent {
        unresolved.push(ContractReason::ClaimCalibrationBasis);
    }
}

/// The query axis an off-axis compiled query writes into its calibration basis: the query family
/// name the producer stamps on the contract for a query the support matrix has no axis for. A
/// basis may name it only for a contract whose target is that query family.
fn off_axis_query_kind(query: &crate::CausalQueryWire) -> Option<&'static str> {
    match query {
        crate::CausalQueryWire::Discover(_) => Some("Discover"),
        crate::CausalQueryWire::Attribute(_) => Some("Attribute"),
        crate::CausalQueryWire::Simulate(_) => Some("Simulate"),
        crate::CausalQueryWire::TemporalDesign(_) => Some("TemporalDesign"),
        crate::CausalQueryWire::IvBounds(_) => Some("IvBounds"),
        crate::CausalQueryWire::Association(_) => Some("Association"),
        _ => None,
    }
}

/// The basis fields a consumer can recompute from rehashed payloads: the
/// support coordinate (query, graph axis, structure, inference), the resolved
/// estimator, the snapshot row count and modality, and the identification
/// masses.
#[allow(
    clippy::too_many_lines,
    reason = "the validation keeps its related contract checks together"
)]
pub(in crate::contract_section) fn calibration_basis_matches_contract(
    contract: &AnalysisResultContractWire,
    basis: &crate::calibration::CalibrationBasisWire,
) -> bool {
    let key = &basis.key;
    // Legacy unknown validation stays readable but can never match a coverage
    // record. A positive graphless validation assertion also needs both
    // rehashed program and inference-binding payloads to attest no suite.
    let graphless_validation_ok = key.validation.is_empty()
        || (key.validation == "not_applicable"
            && contract.program.as_ref().is_some_and(|program| {
                program.commitments.validation_suite.is_none()
                    && program.commitments.resolved_estimator.as_deref()
                        == Some(key.estimator.as_str())
            })
            && contract.inference_binding.as_ref().is_some_and(|binding| {
                binding.validation_suite.is_none()
                    && binding.inference.eq_ignore_ascii_case(&key.inference)
            }));
    let coordinate_ok = contract
        .reasoning
        .support
        .value
        .as_ref()
        .and_then(|slot| slot.matrix_coordinate.as_deref())
        .is_some_and(|coordinate| {
            let mut parts = coordinate.split(':');
            let (Some(query), Some(graph), Some(structure), Some(inference)) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                return false;
            };
            let structure = match structure {
                "graph_posterior" => "graph_posterior",
                "accepted" if !key.validation.is_empty() => "accepted",
                _ => "fixed",
            };
            let validation = parts.next();
            query == key.query
                && graph == key.graph_class
                && structure == key.structure
                && inference == key.inference
                && (key.validation.is_empty()
                    || (validation == Some(key.validation.as_str())
                        && matches!(key.validation.as_str(), "none" | "cheap" | "full")))
        })
        || (graphless_validation_ok
            && key.validation == "not_applicable"
            && key.query == "SyntheticControl"
            && key.estimator == "bayesian.synthetic_control"
            && key.interval_method == "posterior_quantile"
            && key.structure == "design"
            && key.graph_class == "RandomizedTrial"
            && contract.graph_class == key.graph_class
            && contract.structure_source == "randomized_trial"
            && key.inference.eq_ignore_ascii_case("bayesian")
            && matches!(&contract.target.query, crate::CausalQueryWire::SyntheticControl(q)
                if q.average_calibration_design().is_some_and(|(functional, pre)|
                    functional == key.functional && pre == basis.scope.row_count)))
        || (graphless_validation_ok
            && key.validation == "not_applicable"
            && key.query == "Survival"
            && key.structure == "design"
            && key.graph_class == "RandomizedTrial"
            && contract.graph_class == key.graph_class
            && contract.structure_source == "randomized_trial"
            && key.inference == "Frequentist"
            && key.estimator == "randomized.survival_product_limit"
            && key.level.to_bits() == 0.95_f64.to_bits()
            && key.se_kind.is_empty()
            && key.dependence == "iid"
            && matches!(&contract.target.query, CausalQueryWire::Survival(query)
                if (query.delayed_entry.is_some() || query.stratified_censoring.is_some())
                    && (key.interval_method == "simultaneous_band"
                        || (key.interval_method == "percentile_bootstrap" && query.target_cause.is_some()))))
        || (graphless_validation_ok
            // The local-ratio designs (fuzzy discontinuity, regression kink and their temporal
            // forms) key their measured interval construction on the graphless design: a
            // delta-method normal interval (iid) or a moving-block bootstrap Student interval
            // (temporal) for the frequentist fit, the posterior quantiles for the Bayesian one.
            && key.validation == "not_applicable"
            && key.query == "LocalPolynomialRatio"
            && key.structure == "design"
            && key.graph_class == "RandomizedTrial"
            && contract.graph_class == key.graph_class
            && matches!(contract.target.query, CausalQueryWire::LocalPolynomialRatio(_))
            && ((key.inference == "Frequentist"
                && ((key.interval_method == "analytic_se" && key.dependence == "iid")
                    || (key.interval_method == "bootstrap_se" && key.dependence == "moving_block")))
                || (key.inference.eq_ignore_ascii_case("bayesian")
                    && key.interval_method == "posterior_quantile"
                    && key.dependence == "iid")))
        || contract.reasoning.support.value.as_ref().is_some_and(|_| {
            matches!(&contract.target.query, crate::CausalQueryWire::SequentialContrast(q) if q.matches_wide_overlap_study())
                && graphless_validation_ok && key.validation == "not_applicable"
                && key.query == "SequentialContrast" && key.structure == "design"
                && key.graph_class == "RandomizedTrial" && contract.graph_class == key.graph_class
                && contract.structure_source == "randomized_trial"
                && ((key.interval_method == "analytic_se" && key.inference == "Frequentist" && key.se_kind == "crossfit_score" && key.estimator == "sequential.crossfit_contrast.wald")
                    || (matches!(key.interval_method.as_str(), "posterior_quantile" | "posterior_absolute_deviation") && key.inference == "Bayesian" && key.estimator == "bayesian.sequential_crossfit_contrast"))
                && key.functional.is_empty()
        })
        || contract.reasoning.support.value.as_ref().is_some_and(|_| {
            matches!(&contract.target.query, crate::CausalQueryWire::LongitudinalRegime(q)
                if (q.four_period_dr_calibration_design() == Some(key.functional.as_str())
                        || (q.calibration_design.is_none() && q.four_period_dr_calibration_geometry() == Some(key.functional.as_str())))
                    && u64::try_from(q.subject_ids.len()) == Ok(basis.scope.row_count))
                && graphless_validation_ok && key.validation == "not_applicable"
                && key.query == "LongitudinalRegime" && key.structure == "design"
                && key.graph_class == "RandomizedTrial" && contract.graph_class == key.graph_class
                && contract.structure_source == "randomized_trial"
                && key.interval_method == "analytic_se" && key.inference == "Frequentist"
                && key.se_kind == "subject_score" && key.estimator == "longitudinal.sequential_dr_regime"
                && key.level.to_bits() == 0.95_f64.to_bits()
        })
        || contract.reasoning.support.value.as_ref().is_some_and(|_| {
            matches!(&contract.target.query, crate::CausalQueryWire::LongitudinalRegime(q)
                if (q.fitted_q_calibration_design() == Some(key.functional.as_str())
                        || (q.calibration_design.is_none() && q.fitted_q_calibration_geometry() == Some(key.functional.as_str())))
                    && u64::try_from(q.subject_ids.len()) == Ok(basis.scope.row_count))
                && graphless_validation_ok && key.validation == "not_applicable"
                && key.query == "LongitudinalRegime" && key.structure == "design"
                && key.graph_class == "RandomizedTrial" && contract.graph_class == key.graph_class
                && contract.structure_source == "randomized_trial"
                && key.interval_method == "percentile_bootstrap" && key.inference == "Frequentist"
                && key.se_kind.is_empty() && key.estimator == "longitudinal.g_formula_regime"
                && key.level.to_bits() == 0.95_f64.to_bits()
        })
        || contract.reasoning.support.value.as_ref().is_some_and(|_| {
            let CausalQueryWire::LongitudinalRegime(query) = &contract.target.query else { return false };
            // Eligibility is checked with the complete claim. This check
            // also verifies the bases of historical unmeasured receipts.
            let declared = query.schedule_declared_calibration_coordinates().or_else(|| {
                query.calibration_design.is_none().then(|| query.schedule_calibration_geometry()).flatten()
            });
            let Some((primary, secondary)) = declared else { return false };
            let Some(family) = query.schedule_family else { return false };
            let evaluated = match family.target {
                crate::query_wire::LongitudinalScheduleTargetWire::Contrasts { .. } => query.subject_ids.len(),
                crate::query_wire::LongitudinalScheduleTargetWire::Learn { training_fold } =>
                    query.fold_ids.iter().filter(|&&fold| fold != training_fold).count(),
            };
            let construction = if key.functional == primary && secondary.is_some() {
                key.interval_method == "analytic_se" && key.se_kind == "subject_score"
                    && basis.scope.replicates_ok.is_none()
            } else {
                (secondary == Some(key.functional.as_str()) || secondary.is_none() && key.functional == primary)
                    && key.interval_method == "simultaneous_band" && key.se_kind.is_empty()
                    && basis.scope.replicates_ok == Some(family.draws)
            };
            construction && u64::try_from(evaluated) == Ok(basis.scope.row_count)
                && graphless_validation_ok && key.validation == "not_applicable"
                && key.query == "LongitudinalRegime" && key.structure == "design"
                && key.graph_class == "RandomizedTrial" && contract.graph_class == key.graph_class
                && contract.structure_source == "randomized_trial" && key.inference == "Frequentist"
                && key.estimator == "longitudinal.ipw_regime" && key.level.to_bits() == 0.95_f64.to_bits()
        })
        || contract.reasoning.support.value.as_ref().is_some_and(|slot| {
            // Exact graphless DiD supports are bound to the executed result.
            // New bases name the measured graphless design; historical
            // unknown-validation bases retain their original compiled axes.
            graphless_validation_ok
                && contract.graph_class == "RandomizedTrial"
                && contract.structure_source == "randomized_trial"
                && slot.matrix_status == "supported"
                && slot.matrix_coordinate.as_deref().is_some_and(|coordinate| {
                    coordinate.starts_with("graphless:difference_in_differences/")
                })
                && matches!(contract.target.query, crate::CausalQueryWire::PanelDid(_))
                && key.graph_class == contract.graph_class
                && ((key.validation.is_empty() && key.query == "Unknown" && key.structure == "fixed")
                    || (key.validation == "not_applicable" && key.query == "PanelDid" && key.structure == "design"))
        })
        || contract.reasoning.support.value.as_ref().is_some_and(|slot| {
            graphless_validation_ok
                && contract.graph_class == "RandomizedTrial"
                && contract.structure_source == "randomized_trial"
                && slot.matrix_status == "supported"
                && slot.matrix_coordinate.as_deref().is_some_and(|coordinate| {
                    coordinate.starts_with("graphless:randomized_effect/")
                        && coordinate.ends_with("/gaussian_ipow_modular_posterior/conditional_pseudo_posterior_pointwise_95_quantiles")
                })
                && matches!(contract.target.query, crate::CausalQueryWire::RandomizedEffect(_))
                && key.graph_class == contract.graph_class
                && ((key.validation.is_empty() && key.query == "Unknown" && key.structure == "fixed")
                    || (key.validation == "not_applicable" && key.query == "RandomizedEffect" && key.structure == "design"))
                && key.inference.eq_ignore_ascii_case("bayesian")
                && key.interval_method == "posterior_quantile"
        })
        || contract.reasoning.support.value.as_ref().is_some_and(|slot| {
            // Off-axis design results retain their interval construction in
            // the claim even though the support matrix has no supported cell.
            // The query-specific payload validator verifies its support and
            // endpoints; the claim's calibration slot is re-derived from its basis like any other.
            key.validation.is_empty()
                && slot.matrix_status == "off_axis"
                && slot.matrix_coordinate.is_none()
                && (key.query == "Unknown"
                    || off_axis_query_kind(&contract.target.query) == Some(key.query.as_str()))
                && (key.interval_method == "none"
                    || (key.inference.eq_ignore_ascii_case("bayesian")
                        && key.interval_method == "posterior_quantile")
                    || (matches!(contract.target.query, crate::CausalQueryWire::SequentialContrast(_))
                        && ((key.inference == "Bayesian" && key.interval_method == "posterior_absolute_deviation")
                            || (key.inference == "Frequentist" && key.interval_method == "analytic_se")))
                    || (matches!(contract.target.query, crate::CausalQueryWire::PanelDid(_))
                        && key.interval_method == "analytic_se"
                        && key.dependence == "cluster"))
                && key.graph_class == contract.graph_class
                && key.structure == "fixed"
        });
    let program_ok = contract.program.as_ref().is_some_and(|program| {
        let commitments = &program.commitments;
        commitments.inference.eq_ignore_ascii_case(&key.inference)
            && commitments
                .resolved_estimator
                .as_deref()
                .is_none_or(|resolved| resolved == key.estimator)
    });
    let snapshot_ok = contract.data_snapshot.as_ref().is_some_and(|snapshot| {
        basis.scope.row_count <= snapshot.row_count
            && snapshot.modality == key.modality
            && match snapshot.modality.as_str() {
                "panel" => key.dependence == "panel_cluster",
                "tabular" => {
                    key.dependence == "iid"
                        || (matches!(contract.target.query, crate::CausalQueryWire::PanelDid(_))
                            && key.dependence == "cluster")
                        // A trial-to-target transport reads its trial table as one series
                        // when the rows are serially dependent; its Newey-West or
                        // equal-weighted cosine SE keys the record `serial_hac`.
                        || (matches!(contract.target.query, crate::CausalQueryWire::Transport(_))
                            && key.dependence == "serial_hac")
                        // A temporal local-ratio design resamples its running-variable rows in
                        // moving blocks; its bootstrap interval keys the record `moving_block`.
                        || (matches!(
                            contract.target.query,
                            crate::CausalQueryWire::LocalPolynomialRatio(_)
                        ) && key.dependence == "moving_block")
                }
                _ => key.dependence != "panel_cluster",
            }
    });
    let identification_ok = contract.reasoning.identification.value.as_ref().is_none_or(|slot| {
        let unidentified =
            slot.unidentified_mass + slot.unevaluable_mass + slot.incomplete_search_mass;
        summed_masses_agree(unidentified, basis.scope.unidentified_mass)
    });
    coordinate_ok && program_ok && snapshot_ok && identification_ok
}

#[allow(
    clippy::too_many_lines,
    reason = "Stored-payload verification must retain the complete cross-layer digest checklist."
)]
pub(in crate::contract_section) fn verify_stored_payloads(
    contract: &AnalysisResultContractWire,
) -> Vec<ContractReason> {
    let mut unresolved = Vec::new();
    note_stored_payload_identities(contract, &mut unresolved);
    if !temporal_preparation_matches(contract) {
        unresolved.push(ContractReason::IdentitiesDataSnapshot);
    }
    note_functional_program_payload(contract, &mut unresolved);
    let frontdoor =
        contract.program.as_ref().and_then(|item| item.checked_frontdoor_lowering.as_ref());
    if contract_uses_estimator(contract, "frontdoor.linear_two_stage") && frontdoor.is_none() {
        unresolved.push(ContractReason::ProgramCheckedFrontdoorLowering);
    }
    if let Some(frontdoor) = frontdoor
        && !verify_frontdoor_lowering(contract, frontdoor)
    {
        unresolved.push(ContractReason::ProgramFrontdoorBinding);
    }
    let checked_iv = contract.program.as_ref().and_then(|item| item.checked_iv_lowering.as_ref());
    let is_checked_iv = matches!(contract.estimator.as_deref(), Some("iv.wald" | "iv.2sls"))
        || contract.program.as_ref().is_some_and(|item| {
            matches!(item.commitments.resolved_estimator.as_deref(), Some("iv.wald" | "iv.2sls"))
        });
    if is_checked_iv && checked_iv.is_none() {
        unresolved.push(ContractReason::ProgramCheckedIvLowering);
    }
    if let Some(iv) = checked_iv
        && !verify_checked_iv(contract, iv)
    {
        unresolved.push(ContractReason::ProgramCheckedIvBinding);
    }
    verify_checked_linear_adjustment(contract, &mut unresolved);
    verify_checked_aipw(contract, &mut unresolved);
    note_stored_payload_links(contract, &mut unresolved);
    verify_checked_aipw_rows(contract, &mut unresolved);
    verify_graph_posterior_programs(contract, &mut unresolved);
    verify_layer_links(contract, &mut unresolved);
    match contract_seal_of(contract) {
        Ok(seal) if seal == contract.seal => {}
        _ => unresolved.push(ContractReason::ContractSeal),
    }
    unresolved
}

// A retained event-panel declaration must agree with the stored longitudinal
// query, even if a caller re-seals a mutated artifact.
#[allow(
    clippy::too_many_lines,
    reason = "The retained declaration is compared field by field in one ordered match."
)]
fn temporal_preparation_matches(contract: &AnalysisResultContractWire) -> bool {
    let Some(preparation) =
        contract.data_snapshot.as_ref().and_then(|snapshot| snapshot.preparation.as_ref())
    else {
        return true;
    };
    let Some(declaration) = preparation
        .declaration
        .as_deref()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
    else {
        return true;
    };
    if declaration["kind"] != "temporal_panel.v1" {
        return true;
    }
    match &contract.target.query {
        CausalQueryWire::LongitudinalRegime(query) => {
            let binding = &declaration["longitudinal"];
            let Some(name) = usize::try_from(query.outcome)
                .ok()
                .and_then(|i| contract.target.schema.variables.get(i))
                .map(|v| v.name.as_str())
            else {
                return false;
            };
            let Ok(digest) = crate::identity::longitudinal_history_digest(
                query.periods,
                &query.subject_ids,
                &query.treatment_history,
                &query.treatment_probabilities,
            ) else {
                return false;
            };
            let baseline_safe = query.fitted_q.as_ref().is_none_or(|fit| {
                usize::try_from(fit.baseline)
                    .ok()
                    .and_then(|i| contract.target.schema.variables.get(i))
                    .is_some_and(|variable| {
                        declaration["baseline_before_first_decision"].as_array().is_some_and(
                            |values| {
                                values
                                    .iter()
                                    .any(|value| value.as_str() == Some(variable.name.as_str()))
                            },
                        )
                    })
            });
            baseline_safe
                && Some(name) == declaration["outcome"].as_str()
                && binding["periods"].as_u64() == u64::try_from(query.periods).ok()
                && binding["history_digest"].as_str() == Some(digest.as_str())
                && crate::identity::temporal_observation_binding_matches(
                    binding,
                    query.periods,
                    &query.subject_ids,
                    &query.censoring_probabilities,
                    &query.outcome_observed,
                    &query.observation_history,
                )
        }
        CausalQueryWire::Survival(query) => {
            let name = |id: u32| {
                usize::try_from(id)
                    .ok()
                    .and_then(|i| contract.target.schema.variables.get(i))
                    .map(|v| v.name.as_str())
            };
            match (name(query.duration), name(query.event), name(query.treatment)) {
                (Some(duration), Some(event), Some(treatment)) => {
                    crate::identity::temporal_survival_binding_matches(
                        &declaration,
                        duration,
                        event,
                        treatment,
                        query.tau,
                        query.delayed_entry.is_some()
                            || !query.censoring_columns.is_empty()
                            || query.stratified_censoring.is_some(),
                    )
                }
                _ => false,
            }
        }
        CausalQueryWire::SequentialContrast(query) => {
            let name = |id: u32| {
                usize::try_from(id)
                    .ok()
                    .and_then(|i| contract.target.schema.variables.get(i))
                    .map(|v| v.name.as_str())
            };
            let names = |ids: &[u32]| ids.iter().map(|id| name(*id)).collect::<Option<Vec<_>>>();
            match (
                name(query.outcome),
                name(query.first_treatment),
                name(query.second_treatment),
                names(&query.baseline),
                names(&query.intermediate),
            ) {
                (Some(outcome), Some(first), Some(second), Some(baseline), Some(intermediate)) => {
                    crate::identity::temporal_sequential_binding_matches(
                        &declaration,
                        outcome,
                        first,
                        second,
                        &baseline,
                        &intermediate,
                    )
                }
                _ => false,
            }
        }
        CausalQueryWire::HistoryMatch(_)
        | CausalQueryWire::TemporalEffect { .. }
        | CausalQueryWire::TemporalDesign(_)
        | CausalQueryWire::PanelDid(_)
        | CausalQueryWire::SyntheticControl(_) => false,
        _ => true,
    }
}

/// Verify the reasoning slots and top-level payload identities.
fn note_stored_payload_identities(
    contract: &AnalysisResultContractWire,
    unresolved: &mut Vec<ContractReason>,
) {
    require_slot(
        unresolved,
        ContractReason::ReasoningIdentification,
        &contract.reasoning.identification,
    );
    require_slot(unresolved, ContractReason::ReasoningSupport, &contract.reasoning.support);
    require_slot(unresolved, ContractReason::ReasoningUncertainty, &contract.reasoning.uncertainty);
    require_slot(unresolved, ContractReason::ReasoningAssumptions, &contract.reasoning.assumptions);
    match digest_wire(IdentityDomain::Target, &contract.target) {
        Ok(target) if target.as_bytes() == &contract.identities.target => {}
        Ok(_) => unresolved.push(ContractReason::IdentitiesTarget),
        Err(_) => unresolved.push(ContractReason::TargetPayload),
    }
    require_canonical_payload(
        unresolved,
        ContractReason::IdentitiesIdentification,
        contract.identification.as_ref().is_none_or(IdentificationIdentityWire::is_canonical),
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesIdentification,
        contract.identification.as_ref(),
        Some(&contract.identities.identification),
        identification_digest,
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesIdentificationProduct,
        contract.identification_product.as_ref(),
        contract.identities.identification_product.as_ref(),
        identification_product_digest_wire,
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesProgram,
        contract.program.as_ref(),
        Some(&contract.identities.program),
        program_digest,
    );
}

/// A stored payload is hashed as it was stored, so a set-valued list in another order (or with
/// a repeat) would verify under a second identity for the same science. Refuse it under the
/// identity reason of the facet whose payload it is, the one reported when that facet's digest
/// does not match.
fn require_canonical_payload(
    unresolved: &mut Vec<ContractReason>,
    reason: ContractReason,
    canonical: bool,
) {
    if !canonical && !unresolved.contains(&reason) {
        unresolved.push(reason);
    }
}

/// Verify the inference, observation, execution, and nested identity links.
fn note_stored_payload_links(
    contract: &AnalysisResultContractWire,
    unresolved: &mut Vec<ContractReason>,
) {
    require_canonical_payload(
        unresolved,
        ContractReason::IdentitiesInferenceBinding,
        contract.inference_binding.as_ref().is_none_or(InferenceBindingWire::is_canonical),
    );
    require_canonical_payload(
        unresolved,
        ContractReason::IdentitiesObservation,
        contract.observation.as_ref().is_none_or(ObservationIdentityWire::is_canonical),
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesInferenceBinding,
        contract.inference_binding.as_ref(),
        Some(&contract.identities.inference_binding),
        inference_binding_digest,
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesObservation,
        contract.observation.as_ref(),
        Some(&contract.identities.observation),
        |observation| digest_wire(IdentityDomain::Observation, observation),
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesDataSnapshot,
        contract.data_snapshot.as_ref(),
        Some(&contract.identities.data_snapshot),
        data_snapshot_digest,
    );
    require_payload_digest(
        unresolved,
        ContractReason::IdentitiesExecution,
        contract.execution.as_ref(),
        contract.identities.execution.as_ref(),
        execution_digest,
    );
    require_nested_digest(
        unresolved,
        ContractReason::IdentitiesExecution,
        contract.identities.execution,
        contract.claim.as_ref().and_then(|claim| claim.execution.as_ref()),
    );
    require_nested_digest(
        unresolved,
        ContractReason::ProgramTarget,
        contract.program.as_ref().map(|item| item.target),
        Some(&contract.identities.target),
    );
    require_nested_digest(
        unresolved,
        ContractReason::ProgramIdentification,
        contract.program.as_ref().map(|item| item.identification),
        Some(&contract.identities.identification),
    );
    require_nested_digest(
        unresolved,
        ContractReason::ProgramIdentificationProduct,
        contract.program.as_ref().and_then(|item| item.identification_product),
        contract.identities.identification_product.as_ref(),
    );
    require_nested_digest(
        unresolved,
        ContractReason::DataSnapshotObservation,
        contract.data_snapshot.as_ref().map(|item| item.observation),
        Some(&contract.identities.observation),
    );
}

/// Verify the executable functional program and its identification binding.
fn note_functional_program_payload(
    contract: &AnalysisResultContractWire,
    unresolved: &mut Vec<ContractReason>,
) {
    let graph_posterior_functional_effect = (contract.structure_source == "graph_posterior"
        && matches!(contract.graph_class.as_str(), "Admg" | "TemporalAdmg")
        && contract
            .program
            .as_ref()
            .and_then(|program| program.commitments.resolved_estimator.as_deref())
            .or(contract.estimator.as_deref())
            == Some("functional.effect"))
        // An effect over an equivalence class is published per completion: no single
        // program and provider law reproduces the class-level result, so the replay is
        // that of the class's own identification, not of one functional.
        || (functional_effect_over_class(contract))
        // A graph-posterior effect is answered per atom: the per-atom programs replace the
        // single program.
        || graph_posterior_cross_world(contract);
    let functional = contract
        .program
        .as_ref()
        .and_then(|item| item.functional_program.as_ref())
        .filter(|_| !graph_posterior_functional_effect);
    let posterior_distribution = is_functional_distribution_contract(contract)
        && (contract.program.as_ref().is_some_and(|program| {
            program.commitments.inference == "bayesian" || program.commitments.prior_required
        }) || contract
            .inference_binding
            .as_ref()
            .is_some_and(|binding| binding.inference == "bayesian" || binding.bayesian.is_some()));
    if is_functional_distribution_contract(contract)
        && functional.is_none()
        && !posterior_distribution
        && !functional_distribution_over_class(contract)
        && !graph_posterior_cross_world(contract)
    {
        // Older artifacts stay readable but cannot advertise a verified
        // executable distribution without the program that was evaluated.
        unresolved.push(ContractReason::ProgramFunctionalProgram);
    }
    if is_scalar_functional_effect_contract(contract)
        && functional.is_none()
        && !graph_posterior_functional_effect
    {
        unresolved.push(ContractReason::ProgramFunctionalProgram);
    }
    if let Some(program) = functional.filter(|_| {
        !posterior_distribution
            && (is_functional_distribution_contract(contract)
                || is_scalar_functional_effect_contract(contract))
    }) {
        if crate::functional_program_from_wire(program, antecedent_expr::ProgramLimits::default())
            .is_err()
        {
            unresolved.push(ContractReason::ProgramFunctionalProgram);
        }
        let expected_variables: Vec<_> = contract
            .target
            .schema
            .variables
            .iter()
            .map(|variable| (variable.id, variable.name.clone()))
            .collect();
        let matches_identification =
            contract.identification_product.as_ref().is_some_and(|product| {
                program.arena == product.arena
                    && program.source == program.executable
                    && product
                        .estimands
                        .iter()
                        .any(|estimand| estimand.functional == program.source)
            });
        let distribution_binding = is_functional_distribution_contract(contract)
            && matches!(contract.target.query, crate::CausalQueryWire::Distribution(_));
        let effect_method = match &contract.target.query {
            crate::CausalQueryWire::AverageEffect { .. } => Some("general.id"),
            crate::CausalQueryWire::PathSpecific(_)
            | crate::CausalQueryWire::NestedCounterfactual { .. } => Some("path_specific.natural"),
            _ => None,
        };
        let effect_binding = is_scalar_functional_effect_contract(contract)
            && effect_method.is_some_and(|method| {
                contract.identification_product.as_ref().is_some_and(|product| {
                    product.estimands.iter().any(|estimand| {
                        estimand.functional == program.source && estimand.method == method
                    })
                })
            });
        if (!distribution_binding && !effect_binding)
            || program.variables != expected_variables
            || !matches_identification
        {
            unresolved.push(ContractReason::ProgramFunctionalBinding);
        }
    }
}

#[path = "verify/graph_posterior.rs"]
mod graph_posterior;
#[cfg(test)]
use graph_posterior::first_published_atoms;
use graph_posterior::{
    posterior_identification_atoms, verify_graph_posterior_mixture, verify_graph_posterior_programs,
};

#[cfg(test)]
mod posterior_index_tests {
    use super::first_published_atoms;
    use crate::{IdentificationStatusWire, StructuralResponseAtomWire};

    fn atom(graph_key: u64, weight: f64) -> StructuralResponseAtomWire {
        StructuralResponseAtomWire {
            graph_key,
            weight,
            identification_status: IdentificationStatusWire::NotIdentified,
            value: None,
            posterior_artifact: None,
            response: None,
        }
    }

    #[test]
    fn duplicate_graph_keys_keep_the_first_published_atom() {
        let atoms = [atom(7, 0.2), atom(4, 0.3), atom(7, 0.5)];
        let index = first_published_atoms(&atoms);
        assert!(std::ptr::eq(index[&7], &raw const atoms[0]));
        assert!(std::ptr::eq(index[&4], &raw const atoms[1]));
        assert!(!index.contains_key(&8));
    }
}
