"""Bind checked reader, replay and storage paths to their Rust implementations.

A reviewed entry names the exact facade signature and the source that implements
its retained reader. A changed dependency leaves the signature open for review.
Several facade entry points can reuse a single checked reader.
"""
from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import re
from dataclasses import dataclass

from _rust_digest import pin, sha_hex
from _rust_source import lex


def _digest(data: bytes) -> str:
    return sha_hex(data)


def _bindings(source: str) -> str:
    """Bind type aliases and imports that give checked calls their Rust meaning."""
    code = lex(source).kept_skeleton
    bindings = re.findall(r"(?m)^[ \t]*(?:pub(?:\([^\n]+?\))?\s+)?(?:use|type)\s+[^;]+;", code)
    return _digest("\n".join(bindings).encode())


@dataclass(frozen=True)
class _Review:
    witness: str
    entries: dict[str, tuple[str, str, str]]
    dependencies: dict[str, str]
    disposition: str = "consumer"


def _review(
    source: str,
    witness: str,
    bindings: str,
    entries: dict[str, str],
    dependencies: dict[str, str],
    disposition: str = "consumer",
) -> _Review:
    """A reviewed reader. A reader that also opens a unit publication is `computed`."""
    return _Review(
        witness,
        {path: (source, item, bindings) for path, item in entries.items()},
        dependencies,
        disposition,
    )


_REVIEWS = (
    _review(
        'crates/antecedent/src/analysis/temporal_transport.rs',
        'Checks retained identities and compares the recomputed temporal report.',
        pin("shared_readers.1"),
        {
            'antecedent::analysis::api::consume_temporal_transport_artifact':
                pin("shared_readers.antecedent::analysis::api::consume_temporal_transport_artifact"),
        },
        {
            'crates/antecedent-io/src/temporal_transport_artifact.rs':
                pin("shared_readers.temporal_transport_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/transport_scenarios.rs',
        'Checks archived scenarios and source bindings and compares the recomputed report.',
        pin("shared_readers.4"),
        {
            'antecedent::analysis::api::consume_transport_scenarios_artifact':
                pin("shared_readers.antecedent::analysis::api::consume_transport_scenarios_artifact"),
        },
        {
            'crates/antecedent-io/src/transport_scenario_artifact.rs':
                pin("shared_readers.transport_scenario_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/mixed_source.rs',
        'Checks archived proof and provider identities and returns only replayed distributions.',
        pin("shared_readers.7"),
        {
            'antecedent::analysis::api::consume_mixed_source_artifact':
                pin("shared_readers.antecedent::analysis::api::consume_mixed_source_artifact"),
        },
        {
            'crates/antecedent-io/src/mixed_source_artifact.rs':
                pin("shared_readers.mixed_source_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/recovery.rs',
        'Verifies archived recovery proof and law bindings, then returns only independently replayed results.',
        pin("shared_readers.10"),
        {
            'antecedent::analysis::api::consume_observation_recovery_artifact':
                pin("shared_readers.antecedent::analysis::api::consume_observation_recovery_artifact"),
        },
        {
            'crates/antecedent-io/src/recovery_artifact.rs':
                pin("shared_readers.recovery_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/predictive_assessment.rs',
        "Replays the retained candidate and validation information under the caller's limits and verifies its expected identity.",
        pin("shared_readers.13"),
        {
            'antecedent::analysis::api::consume_predictive_assessment_artifact':
                pin("shared_readers.antecedent::analysis::api::consume_predictive_assessment_artifact"),
        },
        {
            'crates/antecedent-io/src/predictive_assessment_artifact.rs':
                pin("shared_readers.predictive_assessment_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/adaptive_inference.rs',
        'Reads the retained adaptive result after verifying the monitoring contract and numerical replay.',
        pin("shared_readers.16"),
        {
            'antecedent::analysis::adaptive_inference::consume_adaptive_inference_result_artifact':
                pin("shared_readers.antecedent::analysis::adaptive_inference::consume_adaptive_inference_result_artifact"),
        },
        {
            'crates/antecedent-io/src/adaptive_inference_result_artifact.rs':
                pin("shared_readers.adaptive_inference_result_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/categorical_treatment.rs',
        'Delegates to the checked retained categorical replay and wraps the resulting artifact.',
        pin("shared_readers.19"),
        {
            'antecedent::analysis::categorical_treatment::CategoricalTreatment::consume_with':
                pin("shared_readers.antecedent::analysis::categorical_treatment::CategoricalTreatment::consume_with"),
        },
        {
            'crates/antecedent-io/src/categorical_treatment_artifact.rs':
                pin("shared_readers.categorical_treatment_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/vector_treatment.rs',
        'Checks the retained joint fit, scores and expected identity.',
        pin("shared_readers.22"),
        {
            'antecedent::analysis::vector_treatment::VectorTreatment::consume_with':
                pin("shared_readers.antecedent::analysis::vector_treatment::VectorTreatment::consume_with"),
        },
        {
            'crates/antecedent-io/src/vector_treatment_artifact.rs':
                pin("shared_readers.vector_treatment_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/latent_class_effects.rs',
        'Replays the retained latent-class fit with the required data and validates the reported result.',
        pin("shared_readers.25"),
        {
            'antecedent::analysis::latent_class_effects::LatentClassEffects::consume_with':
                pin("shared_readers.antecedent::analysis::latent_class_effects::LatentClassEffects::consume_with"),
        },
        {
            'crates/antecedent-io/src/latent_class_artifact.rs':
                pin("shared_readers.latent_class_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/nonlinear_mediation.rs',
        'Replays the retained mediation fit with the required data and validates the reported result.',
        pin("shared_readers.28"),
        {
            'antecedent::analysis::nonlinear_mediation::NonlinearMediation::consume_with':
                pin("shared_readers.antecedent::analysis::nonlinear_mediation::NonlinearMediation::consume_with"),
        },
        {
            'crates/antecedent-io/src/nonlinear_mediation_artifact.rs':
                pin("shared_readers.nonlinear_mediation_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/dose_grid_functional.rs',
        'Checks the bounded dose-grid replay against its archived premises, data and result.',
        pin("shared_readers.31"),
        {
            'antecedent::analysis::dose_grid_functional::DoseGridFunctional::consume_with_context':
                pin("shared_readers.antecedent::analysis::dose_grid_functional::DoseGridFunctional::consume_with_context"),
        },
        {
            'crates/antecedent-io/src/dose_grid_functional_artifact.rs':
                pin("shared_readers.dose_grid_functional_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/temporal_counterfactual.rs',
        'Verifies the retained temporal counterfactual against its reconstructed result.',
        pin("shared_readers.34"),
        {
            'antecedent::analysis::temporal_counterfactual::TemporalCounterfactual::consume':
                pin("shared_readers.antecedent::analysis::temporal_counterfactual::TemporalCounterfactual::consume"),
        },
        {
            'crates/antecedent-io-core/src/temporal_counterfactual_artifact.rs':
                pin("shared_readers.temporal_counterfactual_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/temporal_counterfactual.rs',
        'Verifies the retained multi-action counterfactual against its reconstructed result.',
        pin("shared_readers.37"),
        {
            'antecedent::analysis::temporal_counterfactual::GeneralTemporalCounterfactual::consume':
                pin("shared_readers.antecedent::analysis::temporal_counterfactual::GeneralTemporalCounterfactual::consume"),
        },
        {
            'crates/antecedent-io-core/src/temporal_counterfactual_general_artifact.rs':
                pin("shared_readers.temporal_counterfactual_general_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/cross_world_execution.rs',
        'Checks the retained cross-world execution identities and replay.',
        pin("shared_readers.40"),
        {
            'antecedent::analysis::cross_world_execution::CrossWorldExecution::consume':
                pin("shared_readers.antecedent::analysis::cross_world_execution::CrossWorldExecution::consume"),
        },
        {
            'crates/antecedent-io-core/src/cross_world_execution_artifact.rs':
                pin("shared_readers.cross_world_execution_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/bayesian_posterior_row.rs',
        'Checks the retained posterior row and carries its replay context and observed facts.',
        pin("shared_readers.43"),
        {
            'antecedent::analysis::bayesian_posterior_row::BayesianPosteriorRow::consume_with_context':
                pin("shared_readers.antecedent::analysis::bayesian_posterior_row::BayesianPosteriorRow::consume_with_context"),
            'antecedent::analysis::bayesian_posterior_row::BayesianPosteriorRow::consume_observed':
                pin("shared_readers.antecedent::analysis::bayesian_posterior_row::BayesianPosteriorRow::consume_observed"),
        },
        {
            'crates/antecedent-io/src/bayesian_posterior_row_artifact.rs':
                pin("shared_readers.bayesian_posterior_row_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/recovery_chain.rs',
        'Reconstructs the carrier from verified premises and replayed recovery results.',
        pin("shared_readers.47"),
        {
            'antecedent::analysis::recovery_chain::RecoveryChain::consume':
                pin("shared_readers.antecedent::analysis::recovery_chain::RecoveryChain::consume"),
        },
        {
            'crates/antecedent-io/src/recovery_chain_artifact.rs':
                pin("shared_readers.recovery_chain_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/discretized_composition.rs',
        'Checks the retained discretized composition against the expected identity.',
        pin("shared_readers.50"),
        {
            'antecedent::analysis::discretized_composition::consume_discretized_composition':
                pin("shared_readers.antecedent::analysis::discretized_composition::consume_discretized_composition"),
        },
        {
            'crates/antecedent-model/src/discretized_scm_artifact.rs':
                pin("shared_readers.discretized_scm_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sequential_evaluation.rs',
        'Checks the retained sequential evaluation against its expected identity and recomputed values.',
        pin("shared_readers.53"),
        {
            'antecedent::analysis::sequential_evaluation::consume':
                pin("shared_readers.antecedent::analysis::sequential_evaluation::consume"),
        },
        {
            'crates/antecedent-design/src/sequential_evaluation_artifact.rs':
                pin("shared_readers.sequential_evaluation_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/repair.rs',
        'Admits the repair-search receipt unit, then publishes the retained repair report only '
        'after recomputing it within the supplied limits.',
        pin("shared_readers.56"),
        {
            'antecedent::analysis::repair::consume_repair_artifact':
                pin("shared_readers.antecedent::analysis::repair::consume_repair_artifact"),
        },
        {
            'crates/antecedent-design/src/repair_artifact.rs':
                pin("shared_readers.repair_artifact.rs"),
        },
        # The reader opens the `design_based.repair_search_receipt` publication around the replay,
        # so it publishes that unit rather than only consuming a retained result.
        disposition="computed",
    ),
    _review(
        'crates/antecedent/src/counterfactual_id/artifact.rs',
        'Shares the counterfactual ID replay that verifies archived digests and checks point values by two implementations.',
        pin("shared_readers.59"),
        {
            'antecedent::counterfactual_id::consume_counterfactual_id_artifact':
                pin("shared_readers.antecedent::counterfactual_id::consume_counterfactual_id_artifact"),
            'antecedent::counterfactual_id::consume_counterfactual_id_artifact_for_data':
                pin("shared_readers.antecedent::counterfactual_id::consume_counterfactual_id_artifact_for_data"),
        },
        {
            'crates/antecedent/src/counterfactual_id/artifact.rs':
                pin("shared_readers.artifact.rs"),
            'crates/antecedent/src/counterfactual_id/mod.rs':
                pin("shared_readers.mod.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/cross_world/artifact.rs',
        'Shares the cross-world replay that binds the graph, witness and data and compares the recomputed point.',
        pin("shared_readers.64"),
        {
            'antecedent::cross_world::consume_cross_world_artifact':
                pin("shared_readers.antecedent::cross_world::consume_cross_world_artifact"),
            'antecedent::cross_world::consume_cross_world_artifact_for_data':
                pin("shared_readers.antecedent::cross_world::consume_cross_world_artifact_for_data"),
        },
        {
            'crates/antecedent/src/cross_world/artifact.rs':
                pin("shared_readers.artifact.rs#2"),
            'crates/antecedent/src/cross_world/mod.rs':
                pin("shared_readers.mod.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/rpcmci_portable.rs',
        'Replays the retained RPCMCI artifact against the independently supplied identity.',
        pin("shared_readers.69"),
        {
            'antecedent::analysis::rpcmci_portable::consume_learned_rpcmci':
                pin("shared_readers.antecedent::analysis::rpcmci_portable::consume_learned_rpcmci"),
        },
        {
            'crates/antecedent/src/analysis/rpcmci_portable.rs':
                pin("shared_readers.rpcmci_portable.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/discovered_transport_estimate/verify.rs',
        'Replays and compares the discovery and transport estimate under the supplied limits.',
        pin("shared_readers.72"),
        {
            'antecedent::analysis::discovered_transport_estimate::verify_discovered_transport_estimate':
                pin("shared_readers.antecedent::analysis::discovered_transport_estimate::verify_discovered_transport_estimate"),
        },
        {
            'crates/antecedent/src/analysis/discovered_transport_estimate/verify.rs':
                pin("shared_readers.verify.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/decision_reliability.rs',
        'Serializes the retained decision-reliability artifact without executing a live route.',
        pin("shared_readers.75"),
        {
            'antecedent::analysis::PreparedDecisionReliability::export':
                pin("shared_readers.antecedent::analysis::PreparedDecisionReliability::export"),
        },
        {
            'crates/antecedent-design/src/decision_reliability/artifact.rs':
                pin("shared_readers.artifact.rs#3"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/decision_reliability.rs',
        'Verifies retained decision reliability after ruling out a different artifact type.',
        pin("shared_readers.78"),
        {
            'antecedent::analysis::consume_decision_reliability_artifact':
                pin("shared_readers.antecedent::analysis::consume_decision_reliability_artifact"),
        },
        {
            'crates/antecedent-design/src/decision_reliability/artifact.rs':
                pin("shared_readers.artifact.rs#4"),
        },
    ),
    _review(
        'crates/antecedent/src/retained_refresh.rs',
        'Moves retained refresh state through budgeted storage without fitting or publishing a result.',
        pin("shared_readers.81"),
        {
            'antecedent::retained_refresh::RetainedRefresh::spill':
                pin("shared_readers.antecedent::retained_refresh::RetainedRefresh::spill"),
            'antecedent::retained_refresh::SpilledRefresh::reload':
                pin("shared_readers.antecedent::retained_refresh::SpilledRefresh::reload"),
            'antecedent::retained_refresh::spill_registry_within_admission':
                pin("shared_readers.antecedent::retained_refresh::spill_registry_within_admission"),
        },
        {
            'crates/antecedent/src/retained_refresh.rs':
                pin("shared_readers.retained_refresh.rs"),
            'crates/antecedent-state/src/disk_retention.rs':
                pin("shared_readers.disk_retention.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/array_fits.rs',
        'Returns cached bytes or budgeted serialization of the retained fit without fitting.',
        pin("shared_readers.87"),
        {
            'antecedent::analysis::array_fits::ArrayFit::encoded_with_context':
                pin("shared_readers.antecedent::analysis::array_fits::ArrayFit::encoded_with_context"),
        },
        {
            'crates/antecedent/src/analysis/array_fits.rs':
                pin("shared_readers.array_fits.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/contract.rs',
        'Reuses the execution-stamped claim checks to seal the existing result under its exact contract and source.',
        pin("shared_readers.90"),
        {
            'antecedent::PreparedStudy::execution_contract_with_quantity_labels':
                pin("shared_readers.antecedent::PreparedStudy::execution_contract_with_quantity_labels"),
            'antecedent::PreparedStudy::execution_record_with_quantity_labels':
                pin("shared_readers.antecedent::PreparedStudy::execution_record_with_quantity_labels"),
            'antecedent::PreparedStudy::encode_contracted_result_with_quantity_labels':
                pin("shared_readers.antecedent::PreparedStudy::encode_contracted_result_with_quantity_labels"),
            'antecedent::PreparedStudy::encode_contracted_result_with_source':
                pin("shared_readers.antecedent::PreparedStudy::encode_contracted_result_with_source"),
        },
        {
            'crates/antecedent/src/analysis/contract.rs':
                pin("shared_readers.contract.rs"),
            'crates/antecedent/src/analysis/contract/claim.rs':
                pin("shared_readers.claim.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/contract/claim.rs',
        'Seals the already executed result under its matching contract and preserves its scientific value.',
        pin("shared_readers.97"),
        {
            'antecedent::StudyResult::claim':
                pin("shared_readers.antecedent::StudyResult::claim"),
        },
        {
            'crates/antecedent/src/analysis/contract/claim.rs':
                pin("shared_readers.claim.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/compiled_study.rs',
        'Checks that the retained inputs reconstruct the executed contract, then archives the existing result.',
        pin("shared_readers.100"),
        {
            'antecedent::PreparedStudy::save_compiled_study':
                pin("shared_readers.antecedent::PreparedStudy::save_compiled_study"),
        },
        {
            'crates/antecedent/src/analysis/compiled_study.rs':
                pin("shared_readers.compiled_study.rs"),
            'crates/antecedent/src/analysis/contract.rs':
                pin("shared_readers.contract.rs#2"),
            'crates/antecedent/src/analysis/contract/claim.rs':
                pin("shared_readers.claim.rs#3"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/recalc_bayesian.rs',
        'Serializes the existing Bayesian result through its retained prepared handle.',
        pin("shared_readers.105"),
        {
            'antecedent::analysis::recalc_bayesian::BayesianSession::export_result':
                pin("shared_readers.antecedent::analysis::recalc_bayesian::BayesianSession::export_result"),
        },
        {
            'crates/antecedent/src/analysis/contract.rs':
                pin("shared_readers.contract.rs#3"),
            'crates/antecedent/src/analysis/contract/claim.rs':
                pin("shared_readers.claim.rs#4"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sample_split_analysis.rs',
        'Checks the retained split against its source mask, weights and reconstructed receipt.',
        pin("shared_readers.109"),
        {
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::verify_against_source':
                pin("shared_readers.antecedent::analysis::sample_split_analysis::SplitDiscovery::verify_against_source"),
        },
        {
            'crates/antecedent-discovery/src/selective/reuse.rs':
                pin("shared_readers.reuse.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/decision_reliability.rs',
        'Compares the supplied uncertainty with the existing artifact draws, request and validation.',
        pin("shared_readers.112"),
        {
            'antecedent::analysis::PreparedDecisionReliability::verify_derived':
                pin("shared_readers.antecedent::analysis::PreparedDecisionReliability::verify_derived"),
        },
        {
            'crates/antecedent-design/src/decision_reliability/interval.rs':
                pin("shared_readers.interval.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/flagship_mixed.rs',
        'Requires caller-held current source authority before independently replaying the retained decision.',
        pin("shared_readers.115"),
        {
            'antecedent::analysis::composition_verification::load_decision':
                pin("shared_readers.antecedent::analysis::composition_verification::load_decision"),
        },
        {
            'crates/antecedent/src/analysis/flagship_mixed.rs':
                pin("shared_readers.flagship_mixed.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sensitivity_source.rs',
        'Replays the retained sensitivity inputs and independently compares the derived surface.',
        pin("shared_readers.118"),
        {
            'antecedent::analysis::sensitivity_source::SourceBackedSensitivity::consume_with_limits':
                pin("shared_readers.antecedent::analysis::sensitivity_source::SourceBackedSensitivity::consume_with_limits"),
        },
        {
            'crates/antecedent/src/analysis/sensitivity_source.rs':
                pin("shared_readers.sensitivity_source.rs"),
            'crates/antecedent/src/analysis/joint_sensitivity.rs':
                pin("shared_readers.joint_sensitivity.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/report.rs',
        'Renders a retained plan or execution-stamped claim without executing an estimator.',
        pin("shared_readers.122"),
        {
            'antecedent::PreparedStudy::report':
                pin("shared_readers.antecedent::PreparedStudy::report"),
        },
        {
            'crates/antecedent/src/report.rs':
                pin("shared_readers.report.rs"),
            'crates/antecedent/src/analysis/contract.rs':
                pin("shared_readers.contract.rs#4"),
            'crates/antecedent/src/analysis/contract/claim.rs':
                pin("shared_readers.claim.rs#5"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sample_split_analysis.rs',
        'Checks the analysis table against the retained split receipt and returns only success or refusal.',
        pin("shared_readers.127"),
        {
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::check_analysis_table':
                pin("shared_readers.antecedent::analysis::sample_split_analysis::SplitDiscovery::check_analysis_table"),
        },
        {
            'crates/antecedent-discovery/src/selective/reuse.rs':
                pin("shared_readers.reuse.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/proposal_arrival.rs',
        'Checks retained proposal ownership and compares the result with a bounded recomputation.',
        pin("shared_readers.130"),
        {
            'antecedent::analysis::proposal_arrival::ArrivalArtifact::consume_with_limits':
                pin("shared_readers.antecedent::analysis::proposal_arrival::ArrivalArtifact::consume_with_limits"),
        },
        {
            'crates/antecedent/src/analysis/proposal_arrival.rs':
                pin("shared_readers.proposal_arrival.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/pag_identification.rs',
        'Checks the archived PAG result and reconstructed program against separately retained identities.',
        pin("shared_readers.133"),
        {
            'antecedent::analysis::pag_identification::consume_pag_identification':
                pin("shared_readers.antecedent::analysis::pag_identification::consume_pag_identification"),
        },
        {
            'crates/antecedent/src/analysis/pag_identification.rs':
                pin("shared_readers.pag_identification.rs"),
            'crates/antecedent-io-core/src/pag_identification.rs':
                pin("shared_readers.pag_identification.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/transported_mechanism.rs',
        "Re-derives the declared mechanism transport and requires the caller's retained identity.",
        pin("shared_readers.137"),
        {
            'antecedent::analysis::transported_mechanism::verify_mechanism_transport':
                pin("shared_readers.antecedent::analysis::transported_mechanism::verify_mechanism_transport"),
        },
        {
            'crates/antecedent/src/analysis/transported_mechanism.rs':
                pin("shared_readers.transported_mechanism.rs"),
            'crates/antecedent-model/src/mechanism_transport.rs':
                pin("shared_readers.mechanism_transport.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/transported_cohort.rs',
        "Recomputes the declared extrapolative cohort transport and requires the caller's retained identity.",
        pin("shared_readers.141"),
        {
            'antecedent::analysis::transported_cohort::verify_cohort_transport':
                pin("shared_readers.antecedent::analysis::transported_cohort::verify_cohort_transport"),
        },
        {
            'crates/antecedent/src/analysis/transported_cohort.rs':
                pin("shared_readers.transported_cohort.rs"),
            'crates/antecedent-learn/src/transported_effect.rs':
                pin("shared_readers.transported_effect.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/cross_world_execution.rs',
        'Re-derives the uncertainty from the retained execution and compares the complete supplied account.',
        pin("shared_readers.145"),
        {
            'antecedent::analysis::cross_world_execution::WholePathAccount::verify_against':
                pin("shared_readers.antecedent::analysis::cross_world_execution::WholePathAccount::verify_against"),
        },
        {
            'crates/antecedent/src/analysis/cross_world_execution.rs':
                pin("shared_readers.cross_world_execution.rs"),
            'crates/antecedent-io-core/src/cross_world_execution_artifact.rs':
                pin("shared_readers.cross_world_execution_artifact.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sensitivity_source.rs',
        'Replays the source data and checks that it reproduces the supplied sensitivity surface.',
        pin("shared_readers.149"),
        {
            'antecedent::analysis::sensitivity_source::SourceBackedSensitivity::checked_with_limits':
                pin("shared_readers.antecedent::analysis::sensitivity_source::SourceBackedSensitivity::checked_with_limits"),
        },
        {
            'crates/antecedent/src/analysis/sensitivity_source.rs':
                pin("shared_readers.sensitivity_source.rs#2"),
            'crates/antecedent/src/analysis/joint_sensitivity.rs':
                pin("shared_readers.joint_sensitivity.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/bootstrap_retention.rs',
        'Uses the shared admitted storage path for retained bootstrap draws and failure count.',
        pin("shared_readers.153"),
        {
            'antecedent::bootstrap_retention::RetainedBootstrap::spill':
                pin("shared_readers.antecedent::bootstrap_retention::RetainedBootstrap::spill"),
            'antecedent::bootstrap_retention::SpilledBootstrap::reload':
                pin("shared_readers.antecedent::bootstrap_retention::SpilledBootstrap::reload"),
        },
        {
            'crates/antecedent/src/bootstrap_retention.rs':
                pin("shared_readers.bootstrap_retention.rs"),
            'crates/antecedent/src/retained_refresh.rs':
                pin("shared_readers.retained_refresh.rs#2"),
            'crates/antecedent-state/src/disk_retention.rs':
                pin("shared_readers.disk_retention.rs#2"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/joint_law_propagation.rs',
        'Reconstructs the claim only after independent numerical and identity verification of the retained artifact.',
        pin("shared_readers.159"),
        {
            'antecedent::analysis::claim_from_artifact':
                pin("shared_readers.antecedent::analysis::claim_from_artifact"),
        },
        {
            'crates/antecedent-io-core/src/joint_law_propagation_artifact.rs':
                pin("shared_readers.joint_law_propagation_artifact.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/execute/compile_preference.rs',
        'Reads a selected retained response context with its existing program and data identity.',
        pin("shared_readers.162"),
        {
            'antecedent::analysis::preference_decision::CompiledPreferenceDecision::response_context':
                pin("shared_readers.antecedent::analysis::preference_decision::CompiledPreferenceDecision::response_context"),
        },
        {
            'crates/antecedent/src/analysis/execute/compile_preference/bind.rs':
                pin("shared_readers.bind.rs"),
        },
    ),
    _review(
        'crates/antecedent/src/analysis/execute/compile_preference/evidence.rs',
        'Binds content identity and composes existing row indices while copying the requested rows.',
        pin("shared_readers.165"),
        {
            'antecedent::analysis::preference_decision::RowProvenance::of_table':
                pin("shared_readers.antecedent::analysis::preference_decision::RowProvenance::of_table"),
            'antecedent::analysis::preference_decision::RowProvenance::select_rows':
                pin("shared_readers.antecedent::analysis::preference_decision::RowProvenance::select_rows"),
        },
        {
            'crates/antecedent/src/analysis/execute/compile_preference/evidence.rs':
                pin("shared_readers.evidence.rs"),
        },
    ),
)

_BY_SIGNATURE = {signature: review for review in _REVIEWS for signature in review.entries}


_CHAIN_DECISION_ROUTES = {
    'crates/antecedent/src/analysis/trial_ipw_transport_decision.rs': (
        'trial_ipw', 'TrialIpw', 'transport',
        pin("shared_readers.trial_ipw.TrialIpw.transport"),
    ),
    'crates/antecedent/src/analysis/trial_ipw_predictive_decision.rs': (
        'trial_ipw', 'TrialIpw', 'predictive',
        pin("shared_readers.trial_ipw.TrialIpw.predictive"),
    ),
    'crates/antecedent/src/analysis/joint_transport_effect_decision.rs': (
        'joint_transport', 'JointTransport', 'effect',
        pin("shared_readers.joint_transport.JointTransport.effect"),
    ),
    'crates/antecedent/src/analysis/joint_transport_predictive_decision.rs': (
        'joint_transport', 'JointTransport', 'predictive',
        pin("shared_readers.joint_transport.JointTransport.predictive"),
    ),
}
_CHAIN_DECISION_DEPENDENCIES = {
    'crates/antecedent/src/analysis/propagation_chain.rs':
        pin("shared_readers.propagation_chain.rs"),
    'crates/antecedent/src/analysis/propagation_chain_decision.rs':
        pin("shared_readers.propagation_chain_decision.rs"),
    'crates/antecedent/src/analysis/program_handle.rs':
        pin("shared_readers.program_handle.rs"),
}

_CHAIN_DECISION_PRODUCTS = {
    "execute": "Admits the exact decision route and publishes only its completed decision",
    "calibration_candidate": "Publishes only after the decision and its calibration coordinates are complete",
}
_CHAIN_DECISION_ARCHIVES = {
    "export": "Verifies the supplied result against a neutral refit before encoding its artifact",
    "consume": "Verifies the retained program, draws and decision by a neutral refit",
}


def _classify_chain_decision(root, fn, source: str) -> dict | None:
    entry = _CHAIN_DECISION_ROUTES.get(source)
    if entry is None:
        return None
    family, owner_family, variant, expected = entry
    module = f"antecedent::analysis::{family}_{variant}_decision"
    owner = f"{module}::Compiled{owner_family}{variant.title()}Decision"
    if fn.audit_key == f"{module}::consume_{family}_{variant}_decision":
        witness = _CHAIN_DECISION_ARCHIVES["consume"]
        disposition = "consumer"
    elif fn.audit_key == f"{owner}::{fn.name}" and fn.name in _CHAIN_DECISION_PRODUCTS:
        witness = _CHAIN_DECISION_PRODUCTS[fn.name]
        disposition = "computed"
    elif fn.audit_key == f"{owner}::export":
        witness = _CHAIN_DECISION_ARCHIVES["export"]
        disposition = "consumer"
    else:
        return None
    # The enclosing routes share the private chain admission/replay helper.
    # Check both sides of that boundary and the public publication helper.
    try:
        if _digest((root / source).read_bytes()) != expected or any(
            _digest((root / dependency).read_bytes()) != digest
            for dependency, digest in _CHAIN_DECISION_DEPENDENCIES.items()
        ):
            return None
    except OSError:
        return None
    return dict(disposition=disposition, source=source, witness=witness)


def classify_shared_reader(root, fn, definition, body: str) -> dict | None:
    """Explain a compiler-resolved reader without crediting a live publisher."""
    review = _BY_SIGNATURE.get(fn.audit_key)
    if review is None:
        return _classify_chain_decision(root, fn, definition.source) if body else None
    source, expected_item, expected_bindings = review.entries[fn.audit_key]
    if definition.source != source or not body:
        return None
    try:
        if _digest(definition.text(root).encode()) != expected_item:
            return None
        if _bindings((root / source).read_text(encoding="utf-8")) != expected_bindings:
            return None
        if any(_digest((root / dep).read_bytes()) != digest
               for dep, digest in review.dependencies.items()):
            return None
    except (OSError, ValueError):
        return None
    return dict(disposition=review.disposition, source=source, witness=review.witness)
