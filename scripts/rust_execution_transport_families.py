"""Verify admission, forwarding and replay for transport and measurement routes."""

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
        '5500c4784518321f178cc5d4083d072196fab2e40011cb21a414fcc8fb8f3885', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transport_common.rs', None, 'evaluate_plans', '325a6ac200afdd1bb5cedc1d2e322954c0c9a70e9fe71ebd65cff2b46ddf83e0'),
        ), (), 'computed',
        'Admits ADMG conditional transport and publishes only once all requested exact plans succeed.',
    ),
    ('mixed_source.rs', 'antecedent::PreparedMixedSource', 'estimate'): (
        'ebe572475f35ff5efd7bdb96b848499541f5f7fa11e5e8f9baa658b5c6334dad', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transport_common.rs', None, 'evaluate_plans', '325a6ac200afdd1bb5cedc1d2e322954c0c9a70e9fe71ebd65cff2b46ddf83e0'),
        ), (), 'computed',
        'Evaluates the checked mixed-source plans under their own exact numerical unit.',
    ),
    ('temporal_transport.rs', 'antecedent::PreparedTemporalTransport', 'estimate'): (
        '967b246c12e5a459a088fa7bf31f7893a307217ff8d92fa5243dcaad966a3a48', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('crates/antecedent-estimate/src/temporal_transport.rs', 'PreparedTemporalSequence', 'evaluate', '99fb90a71e0e8d441c4167e8ffc01dcb031649f5b636c92d9484435347393c4e'),
        ), (), 'computed',
        'Publishes the point-only history-aware temporal sequence under its Rust admission.',
    ),
    ('transport_scenarios.rs', 'antecedent::PreparedTransportScenarios', 'estimate'): (
        '86248cb5f0eacc1882f0440f0988c33bc8913f1bcf7efce54bf31e31e20fb618', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transport_scenarios.rs', 'PreparedTransportScenarios', 'evaluate_retained', 'af81925f09895018b30aae1234a84fff4575d6dc4eaacaff4d2d5632109025c5'),
        ), (), 'computed',
        'Admits and publishes the full scenario envelope and leaves the common evaluator neutral.',
    ),
    ('measurement_model.rs', 'antecedent::StudyBuilder', 'measurement_model'): (
        '1a6dc4234f6da00e67d3e0d7f19768d7cb70391b45a71bb1fdddeb2d366a7931', (
            ('measurement_model.rs', None, 'check_request', 'db43f59cdf46da5b1f3bc8b871f26c8f8e4abe4dae6db886f922fc77299b2167'),
            ('measurement_model.rs', None, 'check_provider', '9ac523e90b372d17da5c05fb5b1bd46a7212fb03d04f1f4d2aabeebcf9e3f1e7'),
        ), (), 'prepared',
        'Checks source compatibility, provider trust and the exact operation before storing the measurement request.',
    ),
    ('measurement_model.rs', 'antecedent::PreparedMeasurementModel', 'estimate'): (
        '47ad58eb4e0f809ccb2d1c642f13c1f69da01a7d1bf6238e7d90b8bc2e4c9f62', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'publish_estimate', 'b5b13a4fbe435918b7e6fe2830a0b1e2bcda7d4834c5b413f0fc446ee09ac37b'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', '70b8be31389ec30efa8200fead005b1ad4191c98ad8c7c1e9ee51663c41562e8'),
        ), (), 'computed',
        'The retained input selects the precise correction unit before any numerical correction.',
    ),
    ('measurement_model.rs', 'antecedent::PreparedMeasurementModel', 'refresh'): (
        '1455e557b5eb2466dd151dcb4e02de301b3d3c020cd9978c3ddf71216e5cfcd1', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'publish_estimate', 'b5b13a4fbe435918b7e6fe2830a0b1e2bcda7d4834c5b413f0fc446ee09ac37b'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', '70b8be31389ec30efa8200fead005b1ad4191c98ad8c7c1e9ee51663c41562e8'),
        ), (), 'computed',
        'Keeps the measurement question and publishes the recomputed correction for replacement rows.',
    ),
    ('measurement_model.rs', 'antecedent::PreparedMeasurementModel', 'with_validation_parameters'): (
        '57bca4cf89f8140a8d3097074612a7007e83644090fee87945ea669ae32d6db9', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'publish_estimate', 'b5b13a4fbe435918b7e6fe2830a0b1e2bcda7d4834c5b413f0fc446ee09ac37b'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', '70b8be31389ec30efa8200fead005b1ad4191c98ad8c7c1e9ee51663c41562e8'),
        ), (), 'computed',
        'Rechecks validation and admits the exact retained correction before estimating on the new model.',
    ),
    ('continuous_measurement.rs', 'antecedent::PreparedMeasurementModel', 'estimate_continuous'): (
        '6009824a26031aacf2f4d4f6f53af07d9652d372d7dbb5a1c7fb720739bccce6', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('crates/antecedent-estimate/src/measurement/continuous.rs', None, 'correct_continuous_error', '0bb2f43e62061a76782007230c346f1511137bc47204b489205ef64deafeba8c'),
        ), (), 'computed',
        'Selects the unit for SIMEX, regression calibration, or the unadjusted outcome-error result.',
    ),
    ('compiled_measurement_transport.rs', 'antecedent::Study', 'compile_measurement_transport'): (
        '0d96d1dc8292c179691246327e54c04f5f0982a4d0a2ef3ad39c61f4d856fd96', (
            ('transported_measurement.rs', None, 'transport_measurement_within', '08f3c9c0b56f3770f404c24fb6358463e27bdda59072188e3a8d159542937aec'),
        ), (), 'prepared',
        'Checks the population binding and lowers the question without correcting the retained data.',
    ),
    ('transported_measurement.rs', None, 'transport_measurement_estimate'): (
        'de242616be651c99daecfec890262ee33b02bbaed18f8bc1c1344cd83d03d784', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transported_measurement.rs', None, 'evaluate_transported_measurement', 'e2512d490e13604235c80d6385363bd1c33a490d2b9bc2b363f38ab9509329c0'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', '70b8be31389ec30efa8200fead005b1ad4191c98ad8c7c1e9ee51663c41562e8'),
        ), (), 'computed',
        'Publishes the rebound measurement correction and its transport receipt as a single Rust result.',
    ),
    ('transport_grid.rs', 'antecedent::PreparedStudy<antecedent::analysis::TransportGridState>', 'estimate'): (
        'f356dddc2800ad322a27b2e670f8fa350394e8d38b968a4ae88ae85b72a1e240', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'publish_grid', '99ece1879c119ddd992289801a4c5a09f6741c1f1dfe5ae63b3d54070cc6f5ed'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', 'e0ddb93f45a435ef6c570fae2698d2f6a36d5895c82bef1c96cf49efac8e6f7a'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_eligible_points', 'eb9da81d9a3df5fb3fa0fa86634b6d3465c0dec195238a73d9d22c4f451c0df0'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'joint_statistical_estimates', 'dcca67202f191f099a196bfe601030d00af931577991d5c5d0f51d7dcd6432c8'),
        ), (), 'computed',
        'Admits the exact or empirical grid unit and publishes the completed ordered grid with local failures.',
    ),
    ('transport_grid.rs', 'antecedent::PreparedStudy<antecedent::analysis::TransportGridState>', 'refresh'): (
        '3a0b0e15c25add38bd8670db533f98c6776d1064976395fbc30babf65b78aba4', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'publish_grid', '99ece1879c119ddd992289801a4c5a09f6741c1f1dfe5ae63b3d54070cc6f5ed'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', 'e0ddb93f45a435ef6c570fae2698d2f6a36d5895c82bef1c96cf49efac8e6f7a'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_eligible_points', 'eb9da81d9a3df5fb3fa0fa86634b6d3465c0dec195238a73d9d22c4f451c0df0'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'joint_statistical_estimates', 'dcca67202f191f099a196bfe601030d00af931577991d5c5d0f51d7dcd6432c8'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'replacement', '91da0260fd4f2689bf78af529cfb89e1df670b3eda16999e5deee5394e59ec42'),
        ), (), 'computed',
        'Rebinds and admits a compatible replacement grid before installing its successfully computed state.',
    ),
    ('discovered_transport.rs', None, 'transport_discovered_structure_with_context'): (
        '7a080895a74ec7ec86fb4a4b3d0c03430cf39aefb07e2fd7ba9bfc5b13e7d927', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('discovered_transport.rs', None, 'evaluate_discovered_envelope', 'e2d0eed5d8c9eac1a41fe5dc5a430f68220c14c3d55b75408dbacf601d6f82b3'),
        ), (('lowering/program_families.rs', 'DiscoveredTransportEnvelope => Structural, unit "transport.cpdag_class_envelope";'),), 'computed',
        'Admits and publishes the checked static structural envelope; compiled callers use the same neutral evaluator.',
    ),
    ('discovered_transport_temporal.rs', None, 'transport_discovered_temporal_structure_with_context'): (
        '371dc72bfa6582bc8c792bfd728d1d2c71c2975991ccc7e1945ee8fff247ab26', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('discovered_transport_temporal.rs', None, 'across', 'f00c80930b7611799d92a8445913e6b5f867fae69ecab4a7d8ce53bda714447a'),
        ), (('lowering/program_families.rs', 'DiscoveredTransportEnvelope => Structural, unit "transport.cpdag_class_envelope";'),), 'computed',
        'Admits the identity-bound structural envelope over the discovered temporal class.',
    ),
    ('discovered_transport_temporal.rs', None, 'transport_temporal_class_with_context'): (
        'e9bcbb1ea321877406e6f3533a2691904661e30160045a7ebd2414dce0ad0229', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('discovered_transport_temporal.rs', None, 'across', 'f00c80930b7611799d92a8445913e6b5f867fae69ecab4a7d8ce53bda714447a'),
        ), (('lowering/program_families.rs', 'DiscoveredTransportEnvelope => Structural, unit "transport.cpdag_class_envelope";'),), 'computed',
        'Admits the directly declared temporal graph class and publishes its evaluated structural envelope.',
    ),
    ('discovered_transport_estimate.rs', None, 'estimate_discovered_transport'): (
        'acc4c38e8de9bf7d2c6182cd7069ba6bfcf5161a533f98d2d2e0c9c38765ac2e', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', 'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            ('discovered_transport_estimate.rs', None, 'estimate_selected_discovered_transport', '0778bcc9b68d7e58115d0258d7c8e16eb7bd9f193e59933894758c1bc1412118'),
            ('discovered_transport_estimate.rs', None, 'estimate_class', '86a9f2a06869e050c7bf72b983d30954d549226152dc8e096554337c98696af4'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', 'e0ddb93f45a435ef6c570fae2698d2f6a36d5895c82bef1c96cf49efac8e6f7a'),
        ), (), 'computed',
        'The static class numerical owner is distinct from the structural envelope and reports interval evidence only when it returns an interval.',
    ),
    ('discovered_transport_temporal.rs', None, 'estimate_discovered_temporal_transport'): (
        'b9cbdbaff932a8b5675559456e849aa5d1b20e60e54e0dba15e247298bb4df69', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', 'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            ('discovered_transport_estimate.rs', None, 'estimate_class', '86a9f2a06869e050c7bf72b983d30954d549226152dc8e096554337c98696af4'),
            ('transport_grid.rs', 'PreparedStudy<TransportGridState>', 'evaluate_grid', 'e0ddb93f45a435ef6c570fae2698d2f6a36d5895c82bef1c96cf49efac8e6f7a'),
        ), (), 'computed',
        'The temporal class numerical owner is distinct from the structural envelope and reports block interval evidence only when it returns an interval.',
    ),
    ('transported_cohort.rs', None, 'transport_cohort_effect_from_result'): (
        '095c5f1f0aed0ef9d8456ea3ccabe690bdf67d2fc01c457c88c87e344c082cfe', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transported_cohort.rs', None, 'evaluate_cohort_transport', '23dc71a201eb498a815662936a8b25f174203896e59658484fd77bb71606bfcb'),
        ), (('transported_cohort.rs', 'const COHORT_TRANSPORT_UNIT: UnitId = UnitId::new("transport.covariate_shift_cohort_effect");'),), 'computed',
        'Publishes the new transported weighted mean only after the parent artifact and all shift premises pass.',
    ),
    ('transported_cohort.rs', 'antecedent::analysis::transported_cohort::TransportedCohort', 'decision_source'): (
        '866304e209e73eca05d6424bf811a69681200fce0a0af07f45936bf5b51320a0', (
            ('crates/antecedent/src/support/unit.rs', None, 'require_program', '77a3d977b9066abf0013fa70dccf83b397fe49ac8f87f91dae4001a85ca48cf4'),
            ('crates/antecedent-io-core/src/cohort_decision.rs', 'CohortDecisionSource', 'build', 'a8db3c2969e1e990a343a16d963af6ea3267ad68d756cb683075d1d3d5d74f96'),
        ), (('transported_cohort.rs', 'const COHORT_TRANSPORT_UNIT: UnitId = UnitId::new("transport.covariate_shift_cohort_effect");'),), 'consumer',
        'Rechecks the parent transport admission and requires the extrapolative decision source to preserve the held weighted mean.',
    ),
    ('measured_exposure.rs', 'antecedent::StudyBuilder', 'measured_exposure'): (
        '550d7ebacaf273d23af75a3e01e6c30799534003d22bd6dffb4dfbbda76819b0', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('crates/antecedent-estimate/src/measurement/measured_exposure.rs', None, 'impute_exposure', 'bfb3bcf06c4550c27941c3da24b0bb3201bb0c509c846982860faa3489ef572c'),
        ), (), 'computed',
        'Admits the declared exposure mechanism before publishing the generated completed-table draws.',
    ),
    ('measured_exposure.rs', 'antecedent::analysis::measured_exposure::PreparedMeasuredExposure', 'estimate'): (
        '385a4e9606507385fdb72ecbd0663352f9b0edd4981da82ace69682c5cb646e7', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'pool', '7799dc2a58b8df6bbc587881165fceb347ae9399fad9fb39dfca09e47d9172ac'),
        ), (), 'computed',
        'Publishes the successfully pooled effect over completed exposure tables under the measured exposure effect unit.',
    ),
    ('measured_exposure.rs', 'antecedent::analysis::measured_exposure::PreparedMeasuredExposure', 'structure_posterior'): (
        '7050a4150a298a7f2b05660aa2bcec62a1ff228d1b321f6925aa99089bf31130', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'completed_tables', '17562fa7342f01313ab928e7fe34dc76d856553ab8819fb2b7eaa02b39d95eda'),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'pooled_posterior', 'c75135992bde095b359759f9c127cf4b18e17ba426e36fc61e9353242a6d15c5'),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'evaluate_pooled_posterior', '80fc47cefd4c73a71a8c89a7b241e505cab120ccc3fe70712238c3cc279471d5'),
        ), (), 'forwarded',
        'Passes the completed tables to the primary pooled discovery publisher and returns its accepted posterior unchanged.',
    ),
    ('measured_exposure.rs', 'antecedent::analysis::measured_exposure::PreparedMeasuredExposure', 'estimate_over_structures'): (
        '814b69e1694cebf891158465f38147e7d3adef2db627ce776e902913a585e15a', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'completed_tables', '17562fa7342f01313ab928e7fe34dc76d856553ab8819fb2b7eaa02b39d95eda'),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'evaluate_pooled_posterior', '80fc47cefd4c73a71a8c89a7b241e505cab120ccc3fe70712238c3cc279471d5'),
            ('measured_exposure.rs', 'PreparedMeasuredExposure', 'pool', '7799dc2a58b8df6bbc587881165fceb347ae9399fad9fb39dfca09e47d9172ac'),
        ), (), 'computed',
        'Publishes the composed pooled effect only after the internal pooled discovery and every per-table analysis succeed.',
    ),
    ('structure_route/acceptance.rs', 'antecedent::DiscoverySpec', 'pooled_posterior'): (
        'c75135992bde095b359759f9c127cf4b18e17ba426e36fc61e9353242a6d15c5', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('structure_route/acceptance.rs', 'super::DiscoverySpec', 'evaluate_pooled_posterior', '80fc47cefd4c73a71a8c89a7b241e505cab120ccc3fe70712238c3cc279471d5'),
            ('structure_route/acceptance.rs', 'AcceptedPosterior', 'pooled', 'a5a024fd20987a90b06cb3466b69a7648458fb64992d156aeaa7ddd8b3492f01'),
        ), (), 'computed',
        'Publishes the accepted posterior after the selected discovery engines run and their posteriors are combined over completed tables.',
    ),
    ('statistical/estimation.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'estimate_retained'): (
        'db0d7d1f162d88b84307bb7f2ec51b9ccaa39348cccad09214a561d3953f8ad8', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', 'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', '74589508a332b66f7d279be84afb91cc81d8c6ec2a0405e3838a28d50a28860c'),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', '8229d27ba392d5fa65be12c1c1d9730ae73db7c5b4d14eafb0ca9f8cfaf8d87c'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_retained', '4cace0235f92b9d904f39ca154f792a715edad500c0d3f755c87f3f8f0e5367b'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'evaluate_retained', '2d5e895b560e0e22465d1dfc86c0c5120ab5a8967bfffa495523172897a0db03'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'bayesian_estimates', '599d4a3dc8660219d4cf2aca41a2eedd029dd1d98483dd67bc76a30b7c81a9f3'),
        ), (), 'computed',
        'Admits the exact plug-in or learned point product and separately admits any finite-law posterior; records only returned products.',
    ),
    ('statistical.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'estimate_checked'): (
        'e1766175e8624242d21a4751daaa0fcd1989ef3ee13354094215fac4c5b346fe', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', 'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', '74589508a332b66f7d279be84afb91cc81d8c6ec2a0405e3838a28d50a28860c'),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', '8229d27ba392d5fa65be12c1c1d9730ae73db7c5b4d14eafb0ca9f8cfaf8d87c'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_retained', '4cace0235f92b9d904f39ca154f792a715edad500c0d3f755c87f3f8f0e5367b'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'evaluate_retained', '2d5e895b560e0e22465d1dfc86c0c5120ab5a8967bfffa495523172897a0db03'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'bayesian_estimates', '599d4a3dc8660219d4cf2aca41a2eedd029dd1d98483dd67bc76a30b7c81a9f3'),
        ), (), 'computed',
        'Rejects wrong execution identity before invoking the same statistical publisher for the retained request.',
    ),
    ('statistical/grid.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'estimate_grid'): (
        'df6c62787d8b426a4a4e03e6390d1558c0f2ac608afa4cd910d0d751f6519bdd', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', 'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', '74589508a332b66f7d279be84afb91cc81d8c6ec2a0405e3838a28d50a28860c'),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', '8229d27ba392d5fa65be12c1c1d9730ae73db7c5b4d14eafb0ca9f8cfaf8d87c'),
            ('statistical/grid.rs', 'PreparedStudy<StatisticalPreparedState>', 'estimate_grid_with', '5de6b22ea6f159793dc3734b994ca0d5a593bdfae137fce3383eeff79a55b911'),
        ), (), 'computed',
        'Admits the configured statistical products and records returned point or posterior observables only after all grid coordinates succeed.',
    ),
    ('statistical/retarget.rs', 'antecedent::PreparedStudy<antecedent::StatisticalPreparedState>', 'refresh'): (
        '8e19fb57d4f523688bf68ea69e8545df5ab6d7a248b63b87c2dee9b8265e3d31', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family', '4e6b8ba4a20ba362e36067f22fcb187d6cb35cb25dfbc49802bd5355376c45ff'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned_interval', 'ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_statistical', '74589508a332b66f7d279be84afb91cc81d8c6ec2a0405e3838a28d50a28860c'),
            ('statistical/estimation.rs', 'StatisticalEvidence', 'from_results', '8229d27ba392d5fa65be12c1c1d9730ae73db7c5b4d14eafb0ca9f8cfaf8d87c'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'publish_retained', '4cace0235f92b9d904f39ca154f792a715edad500c0d3f755c87f3f8f0e5367b'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'evaluate_retained', '2d5e895b560e0e22465d1dfc86c0c5120ab5a8967bfffa495523172897a0db03'),
            ('statistical/estimation.rs', 'PreparedStudy<StatisticalPreparedState>', 'bayesian_estimates', '599d4a3dc8660219d4cf2aca41a2eedd029dd1d98483dd67bc76a30b7c81a9f3'),
            ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replacement', '3e66ec2efb8783dd9b25d8b2f64615c7c2e8cff66a72bb02fca7c4fe9787f626'),
        ), (), 'computed',
        'Rebinds compatible statistical providers and publishes the result of a successful replacement atomically.',
    ),
    ('compiled_discovered_transport.rs', 'antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport', 'execute'): (
        '904c39cae3588d0749beeb8996d81428c95ab8dd0506b5a122d4cb8fa18aac8a', (
            ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'returned', '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
            ('discovered_transport.rs', None, 'evaluate_discovered_envelope', 'e2d0eed5d8c9eac1a41fe5dc5a430f68220c14c3d55b75408dbacf601d6f82b3'),
            ('compiled_discovered_transport.rs', 'CompiledDiscoveredClassTransport', 'run_stage', '422b83db900979a205e4b65f81f56450b7c40b8b7a6c7dda58353d97e8f61fed'),
        ), (), 'computed',
        'Emits a structural-envelope receipt only when the checked live stage and envelope succeed.',
    ),
    ('compiled_transport_scenarios.rs', 'antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios', 'estimate'): (
        'e8b0a69d2e1b324ce5e695534426035e8abf69fed9214abcef4f08a58f74dc4e', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transport_scenarios.rs', 'PreparedTransportScenarios', 'evaluate_retained', 'af81925f09895018b30aae1234a84fff4575d6dc4eaacaff4d2d5632109025c5'),
        ), (), 'computed',
        'Finishes only the compiled scenario publication after evaluating the retained envelope without a nested receipt.',
    ),
    ('compiled_transported_cohort.rs', 'antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort', 'execute'): (
        'a060ccd0f2d9d47f83eb51f8c399f3e48c434e92c98451f7aadffb39c107e2f6', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transported_cohort.rs', None, 'evaluate_cohort_transport', '23dc71a201eb498a815662936a8b25f174203896e59658484fd77bb71606bfcb'),
        ), (), 'computed',
        'Finishes the compiled transport receipt only after its neutral evaluator forms the transported cohort.',
    ),
    ('compiled_measurement_transport.rs', 'antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport', 'execute'): (
        '5e7229fcd4103f01f73ab54c6791802e059fa451934bd481e3660960f4f69b04', (
            ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish', 'efe0ebf6bf5b6977b475e8f3da0cefb9cf8b6494512e0cf0de6ceee6cb128ae0'),
            ('transported_measurement.rs', None, 'evaluate_transported_measurement', 'e2512d490e13604235c80d6385363bd1c33a490d2b9bc2b363f38ab9509329c0'),
            ('measurement_model.rs', 'PreparedMeasurementModel', 'evaluate_retained', '70b8be31389ec30efa8200fead005b1ad4191c98ad8c7c1e9ee51663c41562e8'),
        ), (), 'computed',
        'Finishes the compiled measurement transport once the rebound-model estimate succeeds without a nested receipt.',
    ),
    ('transported_cohort.rs', None, 'verify_cohort_transport'): (
        '899bdfac5c496d5f17706b280da758b460af96911917eb8a69a0e1e92f9a0dc0', (
            ('transported_cohort.rs', None, 'evaluate_cohort_transport', '23dc71a201eb498a815662936a8b25f174203896e59658484fd77bb71606bfcb'),
        ), (), 'consumer',
        'Recomputes the cohort from its premises and compares its expected identity without live publication.',
    ),
}
