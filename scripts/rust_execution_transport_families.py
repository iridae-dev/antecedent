"""Verify admission, forwarding and replay for transport and measurement routes."""

from _rust_digest import pin
from rust_execution_shared_publishers import (
    _digest,
    _entry_contents,
    _has_binding,
    _item_contents,
)

_ANALYSIS = "crates/antecedent/src/analysis/"


def _source(path):
    return path if path.startswith("crates/") else _ANALYSIS + path


def classify_transport_family(root, fn, definition, body):
    if not body or not definition.source.startswith(_ANALYSIS):
        return None
    relative = definition.source.removeprefix(_ANALYSIS)
    entry = _ENTRIES.get((relative, fn.impl_owner, fn.name))
    if entry is None or definition.impl_owner != fn.impl_owner or definition.name != fn.name:
        return None
    fingerprint, helpers, bindings, disposition, witness = entry
    try:
        if _digest(_entry_contents(definition, root)) != fingerprint:
            return None
        if any(
            _digest(_item_contents(root, _source(source), owner, name)) != expected
            for source, owner, name, expected in helpers
        ):
            return None
        if any(not _has_binding(root, _source(source), binding) for source, binding in bindings):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)


# Source fingerprints preserve full Rust literals, including the scientific unit returned.
_ENTRIES = {
    ('admg_conditional_transport.rs', 'antecedent::PreparedAdmgConditionalTransport', 'estimate'): (
        pin("transport_families.1"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish")),
            ('transport_common.rs', None, 'evaluate_plans', pin("transport_families.transport_common.rs.evaluate_plans")),
        ), (), 'computed',
        'Admits ADMG conditional transport and publishes only once all requested exact plans succeed.',
    ),
    ('mixed_source.rs', 'antecedent::PreparedMixedSource', 'estimate'): (
        pin("transport_families.5"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#2")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#2")),
            ('transport_common.rs', None, 'evaluate_plans', pin("transport_families.transport_common.rs.evaluate_plans#2")),
        ), (), 'computed',
        'Evaluates the checked mixed-source plans under their own exact numerical unit.',
    ),
    ('temporal_transport.rs', 'antecedent::PreparedTemporalTransport', 'estimate'): (
        pin("transport_families.9"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#3")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#3")),
            ('crates/antecedent-estimate/src/temporal_transport.rs', 'PreparedTemporalSequence', 'evaluate', pin("transport_families.temporal_transport.rs.PreparedTemporalSequence.evaluate")),
        ), (), 'computed',
        'Publishes the point-only history-aware temporal sequence under its Rust admission.',
    ),
    ('transport_scenarios.rs', 'antecedent::PreparedTransportScenarios', 'estimate'): (
        pin("transport_families.13"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#4")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#4")),
            ('transport_scenarios.rs', 'PreparedTransportScenarios', 'evaluate_retained', pin("transport_families.transport_scenarios.rs.PreparedTransportScenarios.evaluate_retained")),
        ), (), 'computed',
        'Admits and publishes the full scenario envelope and leaves the common evaluator neutral.',
    ),
    ('measurement_model.rs', 'antecedent::StudyBuilder', 'measurement_model'): (
        pin("transport_families.17"), (
            ('measurement_model.rs', None, 'check_request', pin("transport_families.measurement_model.rs.check_request")),
            ('measurement_model.rs', None, 'check_provider', pin("transport_families.measurement_model.rs.check_provider")),
        ), (), 'prepared',
        'Checks source compatibility, provider trust and the exact operation before storing the measurement request.',
    ),
    ('measurement_model.rs', 'antecedent::PreparedMeasurementModel', 'estimate'): (
        pin("transport_families.20"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#5")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#5")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'publish_estimate', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.publish_estimate")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.evaluate_retained")),
        ), (), 'computed',
        'The retained input selects the precise correction unit before any numerical correction.',
    ),
    ('measurement_model.rs', 'antecedent::PreparedMeasurementModel', 'refresh'): (
        pin("transport_families.25"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#6")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#6")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'publish_estimate', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.publish_estimate#2")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.evaluate_retained#2")),
        ), (), 'computed',
        'Keeps the measurement question and publishes the recomputed correction for replacement rows.',
    ),
    ('measurement_model.rs', 'antecedent::PreparedMeasurementModel', 'with_validation_parameters'): (
        pin("transport_families.30"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#7")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#7")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'publish_estimate', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.publish_estimate#3")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.evaluate_retained#3")),
        ), (), 'computed',
        'Rechecks validation and admits the exact retained correction before estimating on the new model.',
    ),
    ('continuous_measurement.rs', 'antecedent::PreparedMeasurementModel', 'estimate_continuous'): (
        pin("transport_families.35"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#8")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#8")),
            ('crates/antecedent-estimate/src/measurement/continuous.rs', None, 'correct_continuous_error', pin("transport_families.continuous.rs.correct_continuous_error")),
        ), (), 'computed',
        'Selects the unit for SIMEX, regression calibration, or the unadjusted outcome-error result.',
    ),
    ('compiled_measurement_transport.rs', 'antecedent::Study', 'compile_measurement_transport'): (
        pin("transport_families.39"), (
            ('compiled_measurement_transport.rs', 'CompiledMeasurementTransport', 'compile',
             pin("transport_families.CompiledMeasurementTransport.compile")),
            ('transported_measurement.rs', None, 'transport_measurement_within', pin("transport_families.transported_measurement.rs.transport_measurement_within")),
        ), (), 'prepared',
        'Checks the population binding and lowers the question without correcting the retained data.',
    ),
    ('transported_measurement.rs', None, 'transport_measurement_estimate'): (
        pin("transport_families.41"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#9")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#9")),
            ('transported_measurement.rs', None, 'evaluate_transported_measurement', pin("transport_families.transported_measurement.rs.evaluate_transported_measurement")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.evaluate_retained#4")),
        ), (), 'computed',
        'Publishes the rebound measurement correction and its transport receipt as a single Rust result.',
    ),
    ('transport_grid.rs', 'antecedent::PreparedStudy<antecedent::analysis::TransportGridState>', 'estimate'): (
        pin("transport_families.46"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#10")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#10")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'publish_grid', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.publish_grid")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.evaluate_grid")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_eligible_points', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.evaluate_eligible_points")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'joint_statistical_estimates', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.joint_statistical_estimates")),
        ), (), 'computed',
        'Admits the exact or empirical grid unit and publishes the completed ordered grid with local failures.',
    ),
    ('transport_grid.rs', 'antecedent::PreparedStudy<antecedent::analysis::TransportGridState>', 'refresh'): (
        pin("transport_families.53"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#11")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#11")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'publish_grid', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.publish_grid#2")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.evaluate_grid#2")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_eligible_points', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.evaluate_eligible_points#2")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'joint_statistical_estimates', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.joint_statistical_estimates#2")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'replacement', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.replacement")),
        ), (), 'computed',
        'Rebinds and admits a compatible replacement grid before installing its successfully computed state.',
    ),
    ('discovered_transport.rs', None, 'transport_discovered_structure_with_context'): (
        pin("transport_families.61"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#12")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#12")),
            ('discovered_transport.rs', None, 'evaluate_discovered_envelope', pin("transport_families.discovered_transport.rs.evaluate_discovered_envelope")),
        ), (('lowering/program_families.rs', 'DiscoveredTransportEnvelope => Structural;'),), 'computed',
        'Admits and publishes the checked static structural envelope; compiled callers use the same neutral evaluator.',
    ),
    ('discovered_transport_temporal.rs', None, 'transport_discovered_temporal_structure_with_context'): (
        pin("transport_families.65"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#13")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#13")),
            ('discovered_transport_temporal.rs', None, 'across', pin("transport_families.discovered_transport_temporal.rs.across")),
        ), (('lowering/program_families.rs', 'DiscoveredTransportEnvelope => Structural;'),), 'computed',
        'Admits the identity-bound structural envelope over the discovered temporal class.',
    ),
    ('discovered_transport_temporal.rs', None, 'transport_temporal_class_with_context'): (
        pin("transport_families.69"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#14")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#14")),
            ('discovered_transport_temporal.rs', None, 'across', pin("transport_families.discovered_transport_temporal.rs.across#2")),
        ), (('lowering/program_families.rs', 'DiscoveredTransportEnvelope => Structural;'),), 'computed',
        'Admits the directly declared temporal graph class and publishes its evaluated structural envelope.',
    ),
    ('discovered_transport_estimate.rs', None, 'estimate_discovered_transport'): (
        pin("transport_families.73"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#15")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', pin("transport_families.unit.rs.UnitPublication.returned_interval")),
            ('discovered_transport_estimate.rs', None, 'estimate_selected_discovered_transport', pin("transport_families.discovered_transport_estimate.rs.estimate_selected_discovered_transport")),
            ('discovered_transport_estimate.rs', None, 'estimate_class', pin("transport_families.discovered_transport_estimate.rs.estimate_class")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.evaluate_grid#3")),
        ), (), 'computed',
        'The static class numerical owner is distinct from the structural envelope and reports interval evidence only when it returns an interval.',
    ),
    ('discovered_transport_temporal.rs', None, 'estimate_discovered_temporal_transport'): (
        pin("transport_families.80"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#16")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned#2")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', pin("transport_families.unit.rs.UnitPublication.returned_interval#2")),
            ('discovered_transport_estimate.rs', None, 'estimate_class', pin("transport_families.discovered_transport_estimate.rs.estimate_class#2")),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', pin("transport_families.transport_grid.rs.PreparedStudy<TransportGridState>.evaluate_grid#4")),
        ), (), 'computed',
        'The temporal class numerical owner is distinct from the structural envelope and reports block interval evidence only when it returns an interval.',
    ),
    ('transported_cohort.rs', None, 'transport_cohort_effect_from_result'): (
        pin("transport_families.86"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#17")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#15")),
            ('transported_cohort.rs', None, 'evaluate_cohort_transport', pin("transport_families.transported_cohort.rs.evaluate_cohort_transport")),
        ), (('transported_cohort.rs', 'const COHORT_TRANSPORT_UNIT: UnitId = UnitId::new("design_based.cohort_transport_from_result");'),), 'computed',
        'Publishes the new transported weighted mean only after the parent artifact and all shift premises pass.',
    ),
    ('transported_cohort.rs', 'antecedent::analysis::transported_cohort::TransportedCohort', 'decision_source'): (
        pin("transport_families.90"), (
            ('crates/antecedent/src/support/unit.rs', None, 'require_program', pin("transport_families.unit.rs.require_program")),
            ('crates/antecedent-io-core/src/cohort_decision.rs', 'CohortDecisionSource', 'build', pin("transport_families.cohort_decision.rs.CohortDecisionSource.build")),
        ), (('transported_cohort.rs', 'const COHORT_TRANSPORT_UNIT: UnitId = UnitId::new("design_based.cohort_transport_from_result");'),), 'consumer',
        'Rechecks the parent transport admission and requires the extrapolative decision source to preserve the held weighted mean.',
    ),
    ('measured_exposure.rs', 'antecedent::StudyBuilder', 'measured_exposure'): (
        pin("transport_families.93"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#18")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#16")),
            ('crates/antecedent-estimate/src/measurement/measured_exposure.rs', None, 'impute_exposure', pin("transport_families.measured_exposure.rs.impute_exposure")),
        ), (), 'computed',
        'Admits the declared exposure mechanism before publishing the generated completed-table draws.',
    ),
    ('measured_exposure.rs', 'antecedent::analysis::measured_exposure::PreparedMeasuredExposure', 'estimate'): (
        pin("transport_families.97"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#19")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#17")),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'pool', pin("transport_families.measured_exposure.rs.PreparedMeasuredExposure.pool")),
        ), (), 'computed',
        'Publishes the successfully pooled effect over completed exposure tables under the measured exposure effect unit.',
    ),
    ('measured_exposure.rs', 'antecedent::analysis::measured_exposure::PreparedMeasuredExposure', 'structure_posterior'): (
        pin("transport_families.101"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#20")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#18")),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'completed_tables', pin("transport_families.measured_exposure.rs.PreparedMeasuredExposure.completed_tables")),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'pooled_posterior', pin("transport_families.acceptance.rs.super::DiscoverySpec.pooled_posterior")),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'evaluate_pooled_posterior', pin("transport_families.acceptance.rs.super::DiscoverySpec.evaluate_pooled_posterior")),
        ), (), 'forwarded',
        'Passes the completed tables to the primary pooled discovery publisher and returns its accepted posterior unchanged.',
    ),
    ('measured_exposure.rs', 'antecedent::analysis::measured_exposure::PreparedMeasuredExposure', 'estimate_over_structures'): (
        pin("transport_families.107"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#21")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#19")),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'completed_tables', pin("transport_families.measured_exposure.rs.PreparedMeasuredExposure.completed_tables#2")),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'evaluate_pooled_posterior', pin("transport_families.acceptance.rs.super::DiscoverySpec.evaluate_pooled_posterior#2")),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'pool', pin("transport_families.measured_exposure.rs.PreparedMeasuredExposure.pool#2")),
        ), (), 'computed',
        'Publishes the composed pooled effect only after the internal pooled discovery and every per-table analysis succeed.',
    ),
    ('structure_route/acceptance.rs', 'antecedent::DiscoverySpec', 'pooled_posterior'): (
        pin("transport_families.113"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#22")),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#20")),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'evaluate_pooled_posterior', pin("transport_families.acceptance.rs.super::DiscoverySpec.evaluate_pooled_posterior#3")),
            ('structure_route/acceptance.rs', 'AcceptedPosterior', 'pooled', pin("transport_families.acceptance.rs.AcceptedPosterior.pooled")),
        ), (), 'computed',
        'Publishes the accepted posterior after the selected discovery engines run and their posteriors are combined over completed tables.',
    ),
    ('statistical/estimation.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'estimate_retained'): (
        pin("transport_families.118"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#23")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned#3")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', pin("transport_families.unit.rs.UnitPublication.returned_interval#3")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical_in', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical_in")),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', pin("transport_families.estimation.rs.StatisticalEvidence.from_results")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_retained', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_retained")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'evaluate_retained', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.evaluate_retained")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'bayesian_estimates', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.bayesian_estimates")),
        ), (), 'computed',
        'Admits the exact plug-in or learned point product and separately admits any finite-law posterior; records only returned products.',
    ),
    ('statistical.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'estimate_checked'): (
        pin("transport_families.127"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#24")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned#4")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', pin("transport_families.unit.rs.UnitPublication.returned_interval#4")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical#2")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical_in', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical_in#2")),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', pin("transport_families.estimation.rs.StatisticalEvidence.from_results#2")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_retained', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_retained#2")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'evaluate_retained', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.evaluate_retained#2")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'bayesian_estimates', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.bayesian_estimates#2")),
        ), (), 'computed',
        'Rejects wrong execution identity before invoking the same statistical publisher for the retained request.',
    ),
    ('statistical/grid.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'estimate_grid'): (
        pin("transport_families.136"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#25")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned#5")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', pin("transport_families.unit.rs.UnitPublication.returned_interval#5")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical#3")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical_in', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical_in#3")),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', pin("transport_families.estimation.rs.StatisticalEvidence.from_results#3")),
            ('statistical/grid.rs', 'PreparedStudy<StatisticalPreparedState>', 'estimate_grid_with', pin("transport_families.grid.rs.PreparedStudy<StatisticalPreparedState>.estimate_grid_with")),
        ), (), 'computed',
        'Admits the configured statistical products and records returned point or posterior observables only after all grid coordinates succeed.',
    ),
    ('statistical/retarget.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'refresh'): (
        pin("transport_families.143"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', pin("transport_families.supplied_terminal.rs.enter_family#26")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned#6")),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', pin("transport_families.unit.rs.UnitPublication.returned_interval#6")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical#4")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical_in', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_statistical_in#4")),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', pin("transport_families.estimation.rs.StatisticalEvidence.from_results#4")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_retained', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.publish_retained#3")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'evaluate_retained', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.evaluate_retained#3")),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'bayesian_estimates', pin("transport_families.estimation.rs.PreparedStudy<StatisticalPreparedState>.bayesian_estimates#3")),
            ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replacement', pin("transport_families.retarget.rs.PreparedStudy<StatisticalPreparedState>.replacement")),
        ), (), 'computed',
        'Rebinds compatible statistical providers and publishes the result of a successful replacement atomically.',
    ),
    ('compiled_discovered_transport.rs', 'antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport', 'execute'): (
        pin("transport_families.153"), (
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', pin("transport_families.unit.rs.UnitPublication.returned#7")),
            ('discovered_transport.rs', None, 'evaluate_discovered_envelope', pin("transport_families.discovered_transport.rs.evaluate_discovered_envelope#2")),
            ('compiled_discovered_transport.rs', 'CompiledDiscoveredClassTransport', 'run_stage', pin("transport_families.compiled_discovered_transport.rs.CompiledDiscoveredClassTransport.run_stage")),
        ), (), 'computed',
        'Emits a structural-envelope receipt only when the checked live stage and envelope succeed.',
    ),
    ('compiled_transport_scenarios.rs', 'antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios', 'estimate'): (
        pin("transport_families.157"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#21")),
            ('transport_scenarios.rs', 'PreparedTransportScenarios', 'evaluate_retained', pin("transport_families.transport_scenarios.rs.PreparedTransportScenarios.evaluate_retained#2")),
        ), (), 'computed',
        'Finishes only the compiled scenario publication after evaluating the retained envelope without a nested receipt.',
    ),
    ('compiled_transported_cohort.rs', 'antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort', 'execute'): (
        pin("transport_families.160"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#22")),
            ('transported_cohort.rs', None, 'evaluate_cohort_transport', pin("transport_families.transported_cohort.rs.evaluate_cohort_transport#2")),
        ), (), 'computed',
        'Finishes the compiled transport receipt only after its neutral evaluator forms the transported cohort.',
    ),
    ('compiled_measurement_transport.rs', 'antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport', 'execute'): (
        pin("transport_families.163"), (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', pin("transport_families.supplied_terminal.rs.FamilyPublication.finish#23")),
            ('transported_measurement.rs', None, 'evaluate_transported_measurement', pin("transport_families.transported_measurement.rs.evaluate_transported_measurement#2")),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', pin("transport_families.measurement_model.rs.PreparedMeasurementModel.evaluate_retained#5")),
        ), (), 'computed',
        'Finishes the compiled measurement transport once the rebound-model estimate succeeds without a nested receipt.',
    ),
    ('transported_cohort.rs', None, 'verify_cohort_transport'): (
        pin("transport_families.167"), (
            ('transported_cohort.rs', None, 'evaluate_cohort_transport', pin("transport_families.transported_cohort.rs.evaluate_cohort_transport#3")),
        ), (), 'consumer',
        'Recomputes the cohort from its premises and compares its expected identity without live publication.',
    ),
}
