"""Verify shared publication, preparation and replay boundaries of Rust families."""

from __future__ import annotations

import re

from _rust_digest import pin, sha_hex
from _rust_source import lex
from detail_constants import resolve_rust
from test_evidence import rust_items

_ANALYSIS = "crates/antecedent/src/analysis/"
_LEDGER = _ANALYSIS + "evidence_ledger.rs"
_ADAPTIVE = _ANALYSIS + "adaptive_inference.rs"
_REPORT = _ANALYSIS + "adaptive_procedure_report.rs"
_DECLARATION = _ANALYSIS + "adaptive_procedure_declaration.rs"
_PARTICIPANT = _ANALYSIS + "adaptive_participant_procedure.rs"
_PARTICIPANT_MODEL = "crates/antecedent-stats/src/adaptive_inference/participant_procedure.rs"
_GATE = _ANALYSIS + "program_handle.rs"


def _digest(contents: str) -> str:
    return sha_hex(contents.strip())


def _item_contents(root, source: str, owner: str | None, name: str) -> str:
    """Read the unique relevant helper, retaining literal contents."""
    from rust_execution_audit import _top_level_semicolons

    masked, items = rust_items(root / source)
    syntax = masked.skeleton
    matches = []
    for item in items:
        if item.kind != "fn" or item.name != name or any(
            attr.startswith("#[test") for attr in item.attrs
        ):
            continue
        if not owner:
            if _top_level_semicolons(syntax[:item.start]) is None:
                continue
        else:
            blocks = [
                block for block in re.finditer(r"\bimpl\s+([^{}]+)\{", syntax[:item.start])
                if "".join(block[1].split()) == owner
                and _top_level_semicolons(syntax[:block.start()]) is not None
                and _top_level_semicolons(syntax[block.end():item.start]) is not None
            ]
            if len(blocks) != 1:
                continue
        start, end = item.body
        matches.append(masked.code[start + 1:end - 1])
    return matches[0] if len(matches) == 1 else ""


def _entry_contents(definition, root) -> str:
    original = lex(resolve_rust(definition.text(root)))
    start = original.kept_skeleton.find("{")
    end = original.kept_skeleton.rfind("}")
    return original.kept[start + 1:end] if 0 <= start < end else ""


def _has_binding(root, source, binding):
    source_text = lex((root / source).read_text(encoding="utf-8"))
    tokens = binding.split()
    expression = r"(?m)^[ \t]*(?P<start>" + re.escape(tokens[0]) + r")"
    expression += r"\s+".join(["", *map(re.escape, tokens[1:])])
    match = re.search(expression, source_text.kept)
    return match is not None and source_text.kept_skeleton.startswith(tokens[0], match.start("start"))


def classify_shared_publisher(root, fn, definition, body):
    """Resolve exact compiler spans through one reviewed family boundary."""
    entry = _ENTRIES.get((definition.source, fn.impl_owner, fn.name))
    if entry is None or not body:
        return None
    fingerprint, helpers, bindings, disposition, witness = entry
    try:
        if _digest(_entry_contents(definition, root)) != fingerprint:
            return None
        if not all(
            _digest(_item_contents(root, source, owner, method)) == expected
            for source, owner, method, expected in helpers
        ):
            return None
        if not all(_has_binding(root, source, binding) for source, binding in bindings):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)


# Fingerprints bind the exact source whose successful output was reviewed.
_UNIT_BEGIN = ('crates/antecedent/src/support/unit.rs', None, 'begin_publication',
    pin("shared_publishers.unit.rs.begin_publication"))
_UNIT_FINISH = ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'finish',
    pin("shared_publishers.unit.rs.UnitPublication.finish"))
_LEDGER_COMMIT = (_LEDGER, 'EvidenceLedgerSession', 'combine_numeric',
    pin("shared_publishers.ledger.EvidenceLedgerSession.combine_numeric"))
_ADAPTIVE_REFUSAL = (_ADAPTIVE, None, 'result_support_refusal',
    pin("shared_publishers.adaptive.result_support_refusal"))
_ADAPTIVE_DERIVATION = (_REPORT, 'AdaptiveProcedure', 'derive_report',
    pin("shared_publishers.report.AdaptiveProcedure.derive_report"))
_READ_PARTICIPANT_HISTORY = (_PARTICIPANT_MODEL, 'ParticipantSpec', 'read_history',
    pin("shared_publishers.participant_model.ParticipantSpec.read_history"))
_REPLAY_PARTICIPANT_HISTORY = (_PARTICIPANT, 'ParticipantProcedure', 'read_history',
    pin("shared_publishers.participant.ParticipantProcedure.read_history"))
_SEAL_ADAPTIVE_PROCEDURE = (_DECLARATION, 'AdaptiveProcedure', 'sealed',
    pin("shared_publishers.declaration.AdaptiveProcedure.sealed"))
_CHECK_ADAPTIVE_CONTRACT = (_DECLARATION, 'AdaptiveProcedure', 'contract_agreement',
    pin("shared_publishers.declaration.AdaptiveProcedure.contract_agreement"))
_ADAPTIVE_STOPPING_RULE = (_DECLARATION, 'AdaptiveProcedure', 'stopping_from_contract',
    pin("shared_publishers.declaration.AdaptiveProcedure.stopping_from_contract"))
_PREPARE_ADAPTIVE_CONTRACT = (_DECLARATION, 'AdaptiveProcedure', 'from_contract',
    pin("shared_publishers.declaration.AdaptiveProcedure.from_contract"))
_PROGRAM_GATE = (_GATE, None, 'gate_program',
    pin("shared_publishers.gate.gate_program"))
_NAMED_PROGRAM_GATE = (_GATE, None, 'gate_named_program',
    pin("shared_publishers.gate.gate_named_program"))
_PROGRAM_DECISION_GATE = (_GATE, None, 'gate_with_decision',
    pin("shared_publishers.gate.gate_with_decision"))
_PROGRAM_FINISH = (_GATE, 'ProgramPublication', 'finish',
    pin("shared_publishers.gate.ProgramPublication.finish"))
_DISCOVERY_CHECK_PROGRAM = ('crates/antecedent/src/analysis/discovery_validation.rs', 'CompiledProgramHandleforCheckProgram', 'program',
    pin("shared_publishers.discovery_validation.rs.CompiledProgramHandleforCheckProgram.program"))
_LOWER_DISCOVERY_CHECK = ('crates/antecedent/src/analysis/lowering/discovery_validation.rs', None, 'lower',
    pin("shared_publishers.discovery_validation.rs.lower"))
_FALSIFICATION_PROGRAM = ('crates/antecedent/src/analysis/graph_falsification.rs', 'CompiledProgramHandleforFalsificationProgram', 'program',
    pin("shared_publishers.graph_falsification.rs.CompiledProgramHandleforFalsificationProgram.program"))
_LOWER_FALSIFICATION = ('crates/antecedent/src/analysis/lowering/graph_falsification.rs', None, 'lower',
    pin("shared_publishers.graph_falsification.rs.lower"))
_OPERATION_PROGRAM = ('crates/antecedent/src/analysis/model_operation.rs', 'CompiledProgramHandleforOperationProgram', 'program',
    pin("shared_publishers.model_operation.rs.CompiledProgramHandleforOperationProgram.program"))
_LOWER_OPERATION = ('crates/antecedent/src/analysis/lowering/model_operation.rs', None, 'lower',
    pin("shared_publishers.model_operation.rs.lower"))
_LATENT_PROGRAM = ('crates/antecedent/src/analysis/latent_soft_intervention.rs', 'CompiledProgramHandleforPreparedLatentSoftIntervention', 'program',
    pin("shared_publishers.latent_soft_intervention.rs.CompiledProgramHandleforPreparedLatentSoftIntervention.program"))
_FIT_LATENT_LAW = ('crates/antecedent/src/analysis/latent_soft_intervention.rs', 'PreparedLatentSoftIntervention', 'fit_law',
    pin("shared_publishers.latent_soft_intervention.rs.PreparedLatentSoftIntervention.fit_law"))


_FAMILY_ENTER = ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family',
    pin("shared_publishers.supplied_terminal.rs.enter_family"))
_FAMILY_FINISH = ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish',
    pin("shared_publishers.supplied_terminal.rs.FamilyPublication.finish"))
_ADAPTIVE_PUBLICATION = (_FAMILY_ENTER, _FAMILY_FINISH, _ADAPTIVE_REFUSAL)
_LEDGER_PUBLICATION = (_FAMILY_ENTER, _FAMILY_FINISH, _LEDGER_COMMIT)
_FAMILY_NESTED = ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'nested_family',
    pin("shared_publishers.supplied_terminal.rs.nested_family"))
_COMPILED_PUBLICATION = (_PROGRAM_GATE, _NAMED_PROGRAM_GATE, _PROGRAM_DECISION_GATE, _PROGRAM_FINISH)

_FAMILY_IMPORT = "use crate::analysis::supplied_terminal::enter_family;"
_DERIVED_TREATMENT_IMPORT = "use crate::analysis::supplied_terminal::{enter_family, table_identity};"
_NESTED_IMPORT = "use crate::analysis::supplied_terminal::nested_family;"
_LEDGER_BINDINGS = ((_LEDGER, _FAMILY_IMPORT),)
_REPORT_BINDINGS = ((_REPORT, _FAMILY_IMPORT),)
_PARTICIPANT_BINDINGS = ((_PARTICIPANT, _FAMILY_IMPORT),)


_CPDAG_PREPARE = ('crates/antecedent-io/src/cpdag_completion_artifact.rs', 'CpdagScenarioPremises', 'prepare',
    pin("shared_publishers.cpdag_completion_artifact.rs.CpdagScenarioPremises.prepare"))
_CPDAG_EVALUATE = ('crates/antecedent-estimate/src/cpdag_scenarios.rs', 'PreparedCpdagScenarios', 'evaluate',
    pin("shared_publishers.cpdag_scenarios.rs.PreparedCpdagScenarios.evaluate"))
_CPDAG_CONSUME = ('crates/antecedent-io/src/cpdag_completion_artifact.rs', 'CpdagCompletionArtifactWire', 'consume_with_limits',
    pin("shared_publishers.cpdag_completion_artifact.rs.CpdagCompletionArtifactWire.consume_with_limits"))
_COVARIANCE_COMPUTE = ('crates/antecedent-io/src/scenario_covariance_artifact.rs', 'CovarianceSpec', 'compute',
    pin("shared_publishers.scenario_covariance_artifact.rs.CovarianceSpec.compute"))
_COVARIANCE_WITH_LIMITS = ('crates/antecedent-io/src/scenario_covariance_artifact.rs', 'CovarianceSpec', 'compute_within',
    pin("shared_publishers.scenario_covariance_artifact.rs.CovarianceSpec.compute_within"))
_COVARIANCE_CONSUME = ('crates/antecedent-io/src/scenario_covariance_artifact.rs', 'ScenarioCovarianceArtifactWire', 'consume_with_limits',
    pin("shared_publishers.scenario_covariance_artifact.rs.ScenarioCovarianceArtifactWire.consume_with_limits"))
_CPDAG_REFUSAL = ('crates/antecedent/src/analysis/cpdag_scenarios.rs', None, 'publication_refusal',
    pin("shared_publishers.cpdag_scenarios.rs.publication_refusal"))

_CPDAG = 'crates/antecedent/src/analysis/cpdag_scenarios.rs'
_CPDAG_BINDINGS = ((_CPDAG, _FAMILY_IMPORT),)

_DECISION_EVIDENCE = 'crates/antecedent/src/decision_evidence.rs'
_ADAPTIVE_EVIDENCE = 'crates/antecedent/src/decision_evidence/adaptive.rs'
_DECISION_ENTRY = 'crates/antecedent/src/analysis/joint_panel/compiled.rs'
_DECISION_NATIVE = 'crates/antecedent/src/analysis/joint_panel/designs/native.rs'
_DECISION_PREREQUISITES = (
    _FAMILY_ENTER, _FAMILY_FINISH, _NAMED_PROGRAM_GATE, _PROGRAM_DECISION_GATE, _PROGRAM_FINISH,
    (_DECISION_ENTRY, 'Entry', 'enter_publication',
        pin("shared_publishers.decision_entry.Entry.enter_publication")),
    (_DECISION_ENTRY, 'Entry', 'enter',
        pin("shared_publishers.decision_entry.Entry.enter")),
    (_DECISION_ENTRY, 'Entry', 'admit',
        pin("shared_publishers.decision_entry.Entry.admit")),
    (_DECISION_NATIVE, 'PreparedNativeJointDesign', 'compile',
        pin("shared_publishers.decision_native.PreparedNativeJointDesign.compile")),
    (_DECISION_NATIVE, 'PreparedNativeJointDesign', 'execute_entry',
        pin("shared_publishers.decision_native.PreparedNativeJointDesign.execute_entry")),
)
_DECISION_BINDINGS = (
    (_DECISION_EVIDENCE, _FAMILY_IMPORT),
    (_DECISION_EVIDENCE, "use crate::analysis::joint_panel::compiled::Entry;"),
)
_EVIDENCE_FROM_COMPILED_EXCURSION = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_excursion',
        pin("shared_publishers.decision_evidence.evidence_from_compiled_excursion")),
)
_COMPILE_STATIC_REGIME_WITH_INFERENCE = (
    (_DECISION_EVIDENCE, None, 'compile_static_regime_with_inference',
        pin("shared_publishers.decision_evidence.compile_static_regime_with_inference")),
)
_EVIDENCE_FROM_COMPILED_STATIC_REGIME = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_static_regime',
        pin("shared_publishers.decision_evidence.evidence_from_compiled_static_regime")),
)
_COMPILE_DECISION_EXPERIMENT = (
    (_DECISION_EVIDENCE, None, 'compile_decision_experiment',
        pin("shared_publishers.decision_evidence.compile_decision_experiment")),
)
_EVIDENCE_FROM_COMPILED_EXPERIMENT = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_experiment',
        pin("shared_publishers.decision_evidence.evidence_from_compiled_experiment")),
)
_EVIDENCE_FROM_COMPILED_CLUSTER = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_cluster',
        pin("shared_publishers.decision_evidence.evidence_from_compiled_cluster")),
)
_EVIDENCE_FROM_COMPILED_ADAPTIVE_REGIME = (
    (_ADAPTIVE_EVIDENCE, None, 'evidence_from_compiled_adaptive_regime',
        pin("shared_publishers.adaptive_evidence.evidence_from_compiled_adaptive_regime")),
)
_DECISION_WITNESS = (
    "Admits the exact decision evidence, computes its admitted prerequisite without publication, "
    "and publishes only after converting the final joint evidence"
)

_DECISION_BRIDGE = 'crates/antecedent/src/decision_evidence/panel_bridge.rs'
_DECISION_BRIDGE_PREREQUISITES = (
    _UNIT_BEGIN, _UNIT_FINISH, _FAMILY_NESTED,
    (_DECISION_BRIDGE, None, 'enter_update',
        pin("shared_publishers.decision_bridge.enter_update")),
    (_DECISION_ENTRY, None, 'require_release_support',
        pin("shared_publishers.decision_entry.require_release_support")),
    (_DECISION_BRIDGE, None, 'check_dependency_source',
        pin("shared_publishers.decision_bridge.check_dependency_source")),
)

_DISCOVERY_VALIDATION_HELPERS = ((_ANALYSIS + 'discovery_validation.rs', 'Study', 'prepare_discovery_validation',
          pin("shared_publishers.discovery_validation.Study.prepare_discovery_validation")),
         *_COMPILED_PUBLICATION, _DISCOVERY_CHECK_PROGRAM, _LOWER_DISCOVERY_CHECK)

_MULTI_LEVEL_TREATMENT_HELPERS = ((_ANALYSIS + 'multi_level_treatment.rs', 'MultiLevelTreatment', 'run_request',
          pin("shared_publishers.multi_level_treatment.MultiLevelTreatment.run_request")),
         (_ANALYSIS + 'multi_level_treatment.rs', 'MultiLevelTreatment', 'prepare',
          pin("shared_publishers.multi_level_treatment.MultiLevelTreatment.prepare")),
         _UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/analysis/multi_level_treatment.rs', 'MultiLevelTreatment', 'evaluate_retained', pin("shared_publishers.multi_level_treatment.rs.MultiLevelTreatment.evaluate_retained")),
         ('crates/antecedent/src/analysis/multi_level_treatment.rs', None, 'publish_interval', pin("shared_publishers.multi_level_treatment.rs.publish_interval")),)

_OBSERVATIONAL_SURVIVAL_HELPERS = ((_ANALYSIS + 'observational_survival.rs', 'ObservationalSurvivalEffect', 'run_request',
          pin("shared_publishers.observational_survival.ObservationalSurvivalEffect.run_request")),
         (_ANALYSIS + 'observational_survival.rs', 'ObservationalSurvivalEffect', 'prepare',
          pin("shared_publishers.observational_survival.ObservationalSurvivalEffect.prepare")),
         _FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/observational_survival.rs', 'ObservationalSurvivalEffect', 'evaluate_retained', pin("shared_publishers.observational_survival.rs.ObservationalSurvivalEffect.evaluate_retained")),)

_ENTRIES = {
    ('crates/antecedent/src/analysis/pag_identification.rs', 'antecedent::analysis::pag_identification::CompiledPagIdentification', 'execute'): (
        pin("shared_publishers.49"),
        (_UNIT_BEGIN, _UNIT_FINISH, _NAMED_PROGRAM_GATE, ('crates/antecedent/src/analysis/pag_identification.rs', 'CompiledPagIdentification',
            'execute_with_stop_policy', pin("shared_publishers.pag_identification.rs.CompiledPagIdentification.execute_with_stop_policy"))),
        (),
        'computed',
        'Runs the identified or obstructed PAG query under one publication gate.',
    ),
    ('crates/antecedent/src/analysis/pag_identification.rs', 'antecedent::analysis::pag_identification::CompiledPagIdentification', 'execute_retaining_stop'): (
        pin("shared_publishers.51"),
        (_UNIT_BEGIN, _UNIT_FINISH, _NAMED_PROGRAM_GATE, ('crates/antecedent/src/analysis/pag_identification.rs', 'CompiledPagIdentification',
            'execute_with_stop_policy', pin("shared_publishers.pag_identification.rs.CompiledPagIdentification.execute_with_stop_policy#2"))),
        (),
        'computed',
        'Returns bounded operational stops without crediting a completed PAG conclusion.',
    ),
    ('crates/antecedent/src/analysis/tier_diagnostics.rs', None, 'tier_diagnostics'): (
        pin("shared_publishers.53"),
        (_FAMILY_ENTER, _FAMILY_FINISH, ('crates/antecedent/src/analysis/tier_diagnostics.rs', None,
            'read_tier_diagnostics', pin("shared_publishers.tier_diagnostics.rs.read_tier_diagnostics"))),
        (),
        'computed',
        'Publishes the exact assembled diagnostics only after checking the stored estimate and tier.',
    ),
    ('crates/antecedent/src/analysis/derived_treatment.rs', None, 'check_derived_treatment'): (
        pin("shared_publishers.55"),
        (),
        (),
        'prepared',
        'Checks declared source roles, adjustment and observed values and retains only preflight diagnostics.',
    ),
    ('crates/antecedent/src/analysis/derived_treatment.rs', None, 'estimate_derived_joint_cells'): (
        pin("shared_publishers.56"),
        (_FAMILY_ENTER, _FAMILY_FINISH) + (
            ('crates/antecedent/src/analysis/derived_treatment.rs', None, 'check_derived_treatment', pin("shared_publishers.derived_treatment.rs.check_derived_treatment")),
        ),
        (('crates/antecedent/src/analysis/derived_treatment.rs', _DERIVED_TREATMENT_IMPORT),),
        'computed',
        'Validates the declared adjustment and publishes the exact factorized joint-cell fit only after success.',
    ),
    ('crates/antecedent/src/analysis/recalc_design.rs', None, 'consume_design_with_data'): (
        pin("shared_publishers.58"),
        () + (
            ('crates/antecedent/src/analysis/recalc_design.rs', None, 'execute_design_with_receipt', pin("shared_publishers.recalc_design.rs.execute_design_with_receipt")),
            ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', pin("shared_publishers.trace.rs.DeferredPublications.capture")),
        ),
        (),
        'consumer',
        'Recomputes the retained design without a live receipt and matches its source contract and canonical result digest.',
    ),
    (_DECISION_BRIDGE, None, 'condition_panel_on_compiled_excursion'): (
        pin("shared_publishers.61"),
        _DECISION_BRIDGE_PREREQUISITES + (
            ('crates/antecedent/src/analysis/joint_panel/experiment.rs', 'JointPanelResult',
                'condition_experiment_in', pin("shared_publishers.experiment.rs.JointPanelResult.condition_experiment_in")),
        ),
        ((_DECISION_BRIDGE, _NESTED_IMPORT),),
        'computed',
        'Checks the current experiment and declares the model-conditional bridge before publishing its completed update',
    ),
    (_DECISION_BRIDGE, None, 'condition_panel_jointly_on_retained_evidence'): (
        pin("shared_publishers.63"),
        _DECISION_BRIDGE_PREREQUISITES + (
            ('crates/antecedent/src/analysis/joint_panel/experiment/joint.rs', 'JointPanelResult',
                'condition_joint_experiment_in', pin("shared_publishers.joint.rs.JointPanelResult.condition_joint_experiment_in")),
        ),
        ((_DECISION_BRIDGE, _NESTED_IMPORT),),
        'computed',
        'Checks the current experiment and declares the model-conditional bridge before publishing its completed update',
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_excursion'): (
        pin("shared_publishers.65"),
        _DECISION_PREREQUISITES + _EVIDENCE_FROM_COMPILED_EXCURSION,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_static_regime'): (
        pin("shared_publishers.66"),
        _DECISION_PREREQUISITES + _COMPILE_STATIC_REGIME_WITH_INFERENCE + _EVIDENCE_FROM_COMPILED_STATIC_REGIME,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_static_regime_bootstrap'): (
        pin("shared_publishers.67"),
        _DECISION_PREREQUISITES + _COMPILE_STATIC_REGIME_WITH_INFERENCE + _EVIDENCE_FROM_COMPILED_STATIC_REGIME,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_matched_pairs'): (
        pin("shared_publishers.68"),
        _DECISION_PREREQUISITES + _COMPILE_DECISION_EXPERIMENT + _EVIDENCE_FROM_COMPILED_EXPERIMENT,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_switchback'): (
        pin("shared_publishers.69"),
        _DECISION_PREREQUISITES + _COMPILE_DECISION_EXPERIMENT + _EVIDENCE_FROM_COMPILED_EXPERIMENT,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_cluster'): (
        pin("shared_publishers.70"),
        _DECISION_PREREQUISITES + _EVIDENCE_FROM_COMPILED_CLUSTER,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_ADAPTIVE_EVIDENCE, None, 'compile_and_evidence_from_adaptive_regime'): (
        pin("shared_publishers.71"),
        _DECISION_PREREQUISITES + _EVIDENCE_FROM_COMPILED_ADAPTIVE_REGIME,
        _DECISION_BINDINGS + ((_ADAPTIVE_EVIDENCE, "use super::{ Dependence, DesignDetails, DesignRecord, Entry, EvidenceRefusal, Exposure,"),),
        'computed',
        _DECISION_WITNESS,
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'pool_summaries'): (
        pin("shared_publishers.72"),
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'random_effects'): (
        pin("shared_publishers.73"),
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'hierarchical_borrowing'): (
        pin("shared_publishers.74"),
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'dependence_range'): (
        pin("shared_publishers.75"),
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_REPORT, 'antecedent::analysis::AdaptiveProcedure', 'law'): (
        pin("shared_publishers.76"),
        _ADAPTIVE_PUBLICATION,
        _REPORT_BINDINGS,
        'computed',
        "Admits the procedure's exact claim before evaluating its retained declaration and publishes only a completed derivation",
    ),
    (_REPORT, 'antecedent::analysis::AdaptiveProcedure', 'simulate'): (
        pin("shared_publishers.77"),
        _ADAPTIVE_PUBLICATION,
        _REPORT_BINDINGS,
        'computed',
        "Admits the procedure's exact claim before evaluating its retained declaration and publishes only a completed derivation",
    ),
    (_REPORT, 'antecedent::analysis::AdaptiveProcedure', 'report'): (
        pin("shared_publishers.78"),
        (*_ADAPTIVE_PUBLICATION, _ADAPTIVE_DERIVATION),
        _REPORT_BINDINGS,
        'computed',
        "Admits the procedure's exact claim before evaluating its retained declaration and publishes only a completed derivation",
    ),
    (_REPORT, 'antecedent::analysis::adaptive_procedure_report::RepeatedMeasuresProcedure', 'report'): (
        pin("shared_publishers.79"),
        _ADAPTIVE_PUBLICATION,
        _REPORT_BINDINGS,
        'computed',
        'Checks the repeated-measures claim before computing or reporting on the declared experiment',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'run'): (
        pin("shared_publishers.80"),
        _ADAPTIVE_PUBLICATION,
        _PARTICIPANT_BINDINGS,
        'computed',
        'Admits the participant family before simulating the retained procedure and only attests a complete result',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'simulate'): (
        pin("shared_publishers.81"),
        _ADAPTIVE_PUBLICATION,
        _PARTICIPANT_BINDINGS,
        'computed',
        'Admits the participant family before simulating the retained procedure and only attests a complete result',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'simulate_history'): (
        pin("shared_publishers.82"),
        _ADAPTIVE_PUBLICATION,
        _PARTICIPANT_BINDINGS,
        'computed',
        'Admits the participant family before simulating the retained procedure and only attests a complete result',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'read_history'): (
        pin("shared_publishers.83"),
        (_READ_PARTICIPANT_HISTORY,),
        (),
        'consumer',
        'Replays the retained history against the declared stopping and assignment rules without issuing live support',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'retained_declaration'): (
        pin("shared_publishers.84"),
        (_REPLAY_PARTICIPANT_HISTORY, _READ_PARTICIPANT_HISTORY),
        (),
        'prepared',
        'Checks the retained history and builds a frozen declaration without issuing live support',
    ),
    (_DECLARATION, 'antecedent::analysis::AdaptiveProcedure', 'from_contract'): (
        pin("shared_publishers.85"),
        (_SEAL_ADAPTIVE_PROCEDURE, _CHECK_ADAPTIVE_CONTRACT, _ADAPTIVE_STOPPING_RULE),
        (),
        'prepared',
        'Validates the retained design and supplemental premises and seals the preparation identity',
    ),
    (_ADAPTIVE, 'antecedent::AdaptiveInferenceSession', 'procedure'): (
        pin("shared_publishers.86"),
        (_PREPARE_ADAPTIVE_CONTRACT, _SEAL_ADAPTIVE_PROCEDURE, _CHECK_ADAPTIVE_CONTRACT, _ADAPTIVE_STOPPING_RULE),
        (),
        'forwarded',
        "Returns the checked declaration for the session's retained adaptive contract",
    ),
    ('crates/antecedent/src/analysis/discovery_validation.rs', 'antecedent::Study', 'validate_discovery'): (
        pin("shared_publishers.87"),
        (*_DISCOVERY_VALIDATION_HELPERS,
         (_ANALYSIS + 'discovery_validation.rs', 'PreparedDiscoveryValidation', 'run',
          pin("shared_publishers.discovery_validation.PreparedDiscoveryValidation.run"))),
        (('crates/antecedent/src/analysis/discovery_validation.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    (_ANALYSIS + 'discovery_validation.rs', 'antecedent::analysis::discovery_validation::PreparedDiscoveryValidation', 'run'): (
        pin("shared_publishers.discovery_validation.PreparedDiscoveryValidation.entry"),
        _DISCOVERY_VALIDATION_HELPERS,
        (('crates/antecedent/src/analysis/discovery_validation.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    ('crates/antecedent/src/analysis/graph_falsification.rs', 'antecedent::PreparedStudy', 'falsify_graph'): (
        pin("shared_publishers.88"),
        (*_COMPILED_PUBLICATION, _FALSIFICATION_PROGRAM, _LOWER_FALSIFICATION),
        (('crates/antecedent/src/analysis/graph_falsification.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    ('crates/antecedent/src/analysis/model_operation.rs', 'antecedent::PreparedStudy', 'model_operation'): (
        pin("shared_publishers.89"),
        (*_COMPILED_PUBLICATION, _OPERATION_PROGRAM, _LOWER_OPERATION),
        (('crates/antecedent/src/analysis/model_operation.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    (_CPDAG, 'antecedent::PreparedCpdagCompletionScenarios', 'estimate'): (
        pin("shared_publishers.90"),
        (_FAMILY_ENTER, _CPDAG_REFUSAL, _CPDAG_EVALUATE),
        _CPDAG_BINDINGS,
        'computed',
        'Admits the exact CPDAG scenario unit and issues no successful publication for an incomplete report',
    ),
    (_CPDAG, 'antecedent::StudyBuilder', 'cpdag_completion_scenarios'): (
        pin("shared_publishers.91"),
        (_CPDAG_PREPARE,),
        (),
        'prepared',
        'Retains bounded completion premises and compiles their plans before evaluation',
    ),
    (_CPDAG, 'antecedent::StudyBuilder', 'scenario_shared_covariance'): (
        pin("shared_publishers.92"),
        (_FAMILY_ENTER, _FAMILY_FINISH, _CPDAG_REFUSAL, _COVARIANCE_COMPUTE, _COVARIANCE_WITH_LIMITS),
        _CPDAG_BINDINGS,
        'computed',
        'Admits the exact covariance unit before computing the bound shared-row construction',
    ),
    (_CPDAG, None, 'consume_cpdag_scenarios_artifact'): (
        pin("shared_publishers.93"),
        (_CPDAG_CONSUME, _CPDAG_PREPARE, _CPDAG_EVALUATE),
        (),
        'consumer',
        'Checks the retained premise and data digests and independently replays the entire report',
    ),
    (_CPDAG, None, 'consume_scenario_covariance_artifact'): (
        pin("shared_publishers.94"),
        (_COVARIANCE_CONSUME, _COVARIANCE_WITH_LIMITS),
        (),
        'consumer',
        'Checks the retained premise and data digests and independently replays the covariance',
    ),
}

# Reviewed native facade boundaries.
_ENTRIES.update({
    ('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_weighted_gaussian'): (
        pin("shared_publishers.95"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_with_fault', pin("shared_publishers.file_table.rs.summarize_with_fault")),),
        (),
        'computed',
        'Checks the two-pass row and weight receipt before publishing the file summary.',
    ),
    ('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_weighted_gaussian_faulted'): (
        pin("shared_publishers.97"),
        (('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_with_fault', pin("shared_publishers.file_table.rs.summarize_with_fault#2")),),
        (),
        'refusal_only',
        'Fault injection only returns a refusal, including when the fault did not reach a row.',
    ),
    ('crates/antecedent/src/analysis/sequential_evaluation.rs', None, 'evaluate'): (
        pin("shared_publishers.99"),
        (_PROGRAM_GATE,
         _PROGRAM_FINISH,
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'Study', 'compile_evaluate_policy', pin("shared_publishers.sequential_evaluation.rs.Study.compile_evaluate_policy")),
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'CompiledPolicyEvaluation', 'evaluate', pin("shared_publishers.sequential_evaluation.rs.CompiledPolicyEvaluation.evaluate")),),
        (),
        'computed',
        'Compiles the bounded policy and returns the exact admitted policy evaluation.',
    ),
    ('crates/antecedent/src/analysis/sequential_evaluation.rs', None, 'seal'): (
        pin("shared_publishers.102"),
        (_PROGRAM_GATE,
         _PROGRAM_FINISH,
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'Study', 'compile_sequential_evaluation_seal', pin("shared_publishers.sequential_evaluation.rs.Study.compile_sequential_evaluation_seal")),
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'CompiledSequentialEvaluationSeal', 'seal', pin("shared_publishers.sequential_evaluation.rs.CompiledSequentialEvaluationSeal.seal")),),
        (),
        'computed',
        'Compiles the requested artifact and returns the sealed admitted evaluation unchanged.',
    ),
    ('crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs', None, 'consume_longitudinal_joint_sensitivity'): (
        pin("shared_publishers.105"),
        (('crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs', None, 'consume_artifact', pin("shared_publishers.longitudinal_joint_sensitivity.rs.consume_artifact")),
         ('crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs', 'CompiledLongitudinalJointSensitivity', 'execute', pin("shared_publishers.longitudinal_joint_sensitivity.rs.CompiledLongitudinalJointSensitivity.execute")),
         ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', pin("shared_publishers.trace.rs.DeferredPublications.capture#2")),),
        (),
        'consumer',
        'Requires both retained identities and drops recomputation receipts before comparing the canonical report.',
    ),
    ('crates/antecedent/src/counterfactual_id/mod.rs', 'antecedent::counterfactual_id::PreparedCounterfactualId', 'evaluate'): (
        pin("shared_publishers.109"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/counterfactual_id/mod.rs', 'PreparedCounterfactualId', 'evaluate_published', pin("shared_publishers.mod.rs.PreparedCounterfactualId.evaluate_published")),
         ('crates/antecedent/src/counterfactual_id/mod.rs', 'PreparedCounterfactualId', 'evaluate_retained', pin("shared_publishers.mod.rs.PreparedCounterfactualId.evaluate_retained")),),
        (),
        'computed',
        'Admits and executes the identified finite-law probability and effect, with replay on the private kernel.',
    ),
    ('crates/antecedent/src/cross_world/mod.rs', None, 'evaluate_cross_world_effect'): (
        pin("shared_publishers.112"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/cross_world/mod.rs', None, 'evaluate_effect_probed', pin("shared_publishers.mod.rs.evaluate_effect_probed")),
         ('crates/antecedent/src/cross_world/mod.rs', None, 'evaluate_effect_on', pin("shared_publishers.mod.rs.evaluate_effect_on")),),
        (),
        'computed',
        'Admits and publishes the exact DAG edge effect after the fit and coupled replay succeed.',
    ),
    ('crates/antecedent/src/analysis/cross_world_execution.rs', 'antecedent::analysis::cross_world_execution::CrossWorldExecution', 'resume'): (
        pin("shared_publishers.115"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/cross_world_execution.rs', None, 'support_refusal', pin("shared_publishers.cross_world_execution.rs.support_refusal")),),
        (),
        'computed',
        'Admits the finite-world result again before checking and running the changed request.',
    ),
    ('crates/antecedent/src/analysis/cross_world_execution.rs', 'antecedent::analysis::cross_world_execution::CrossWorldExecution', 'whole_path_uncertainty'): (
        pin("shared_publishers.117"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/cross_world_execution.rs', 'CrossWorldExecution', 'derive_path_account', pin("shared_publishers.cross_world_execution.rs.CrossWorldExecution.derive_path_account")),
         ('crates/antecedent/src/analysis/cross_world_execution.rs', None, 'support_refusal', pin("shared_publishers.cross_world_execution.rs.support_refusal#2")),),
        (),
        'computed',
        'Publishes only its own recomputed spread after matching the observed unit values.',
    ),
    ('crates/antecedent/src/analysis/cross_world_interval.rs', 'antecedent::analysis::cross_world_execution::CrossWorldExecution', 'measured_interval'): (
        pin("shared_publishers.120"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/analysis/cross_world_execution.rs', 'CrossWorldExecution', 'derive_path_account', pin("shared_publishers.cross_world_execution.rs.CrossWorldExecution.derive_path_account#2")),
         ('crates/antecedent/src/analysis/cross_world_interval.rs', None, 'whole_path_interval', pin("shared_publishers.cross_world_interval.rs.whole_path_interval")),),
        (),
        'computed',
        'Admits the interval separately and issues its receipt only when endpoints exist.',
    ),
    ('crates/antecedent/src/analysis/multi_level_treatment.rs', 'antecedent::analysis::multi_level_treatment::MultiLevelTreatment', 'evaluate'): (
        pin("shared_publishers.123"),
        (*_MULTI_LEVEL_TREATMENT_HELPERS,
         (_ANALYSIS + 'multi_level_treatment.rs', 'PreparedMultiLevelTreatment', 'run',
          pin("shared_publishers.multi_level_treatment.PreparedMultiLevelTreatment.run"))),
        (),
        'computed',
        'Admits the declared multilevel adjustment and records its interval only when returned.',
    ),
    (_ANALYSIS + 'multi_level_treatment.rs', 'antecedent::analysis::multi_level_treatment::PreparedMultiLevelTreatment', 'run'): (
        pin("shared_publishers.multi_level_treatment.PreparedMultiLevelTreatment.entry"),
        _MULTI_LEVEL_TREATMENT_HELPERS,
        (),
        'computed',
        'Admits the declared multilevel adjustment and records its interval only when returned.',
    ),
    ('crates/antecedent/src/analysis/observational_survival.rs', 'antecedent::analysis::observational_survival::ObservationalSurvivalEffect', 'evaluate'): (
        pin("shared_publishers.126"),
        (*_OBSERVATIONAL_SURVIVAL_HELPERS,
         (_ANALYSIS + 'observational_survival.rs', 'PreparedObservationalSurvivalEffect', 'run',
          pin("shared_publishers.observational_survival.PreparedObservationalSurvivalEffect.run"))),
        (),
        'computed',
        'Admits the exact observational survival effect and publishes a completed point report.',
    ),
    (_ANALYSIS + 'observational_survival.rs', 'antecedent::analysis::observational_survival::PreparedObservationalSurvivalEffect', 'run'): (
        pin("shared_publishers.observational_survival.PreparedObservationalSurvivalEffect.entry"),
        _OBSERVATIONAL_SURVIVAL_HELPERS,
        (),
        'computed',
        'Admits the exact observational survival effect and publishes a completed point report.',
    ),
    ('crates/antecedent/src/analysis/recovery.rs', 'antecedent::PreparedObservationRecovery', 'estimate'): (
        pin("shared_publishers.128"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,),
        (),
        'computed',
        'Admits exact binary observation recovery and publishes after all requested effects succeed.',
    ),
    ('crates/antecedent/src/analysis/rank_drop_estimate.rs', None, 'estimate_with_rank_drop'): (
        pin("shared_publishers.129"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', pin("shared_publishers.trace.rs.DeferredPublications.capture#3")),),
        (),
        'computed',
        'Checks the retained design span and estimator certification, with no nested estimate receipt.',
    ),
    ('crates/antecedent/src/analysis/rpcmci_portable.rs', 'antecedent::analysis::rpcmci_portable::LearnedRpcmciRequest', 'run'): (
        pin("shared_publishers.131"),
        ((_ANALYSIS + 'rpcmci_portable.rs', 'LearnedRpcmciRequest', 'source_study',
          pin("shared_publishers.rpcmci_portable.LearnedRpcmciRequest.source_study")),
         (_ANALYSIS + 'rpcmci_portable.rs', 'LearnedRpcmciRequest', 'seal_execution',
          pin("shared_publishers.rpcmci_portable.LearnedRpcmciRequest.seal_execution")),
         _FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/rpcmci_portable.rs', 'LearnedRpcmciRequest', 'run_with_schema', pin("shared_publishers.rpcmci_portable.rs.LearnedRpcmciRequest.run_with_schema")),
         ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', pin("shared_publishers.trace.rs.DeferredPublications.capture#4")),),
        (),
        'computed',
        'Admits the learned-regime artifact and drops subordinate compiler receipts before sealing.',
    ),
    ('crates/antecedent/src/analysis/prepared/joint_response.rs', 'antecedent::PreparedJointResponse', 'execute'): (
        pin("shared_publishers.134"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Admits the checked joint response and publishes after validating its scientific target and evaluating the shared law.',
    ),
    ('crates/antecedent/src/analysis/recipe_glm.rs', None, 'logistic_standardized_effect'): (
        pin("shared_publishers.135"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Admits the logistic standardization and publishes only after verifying the score and solving both arms.',
    ),
    ('crates/antecedent/src/gcm/attribution_routes.rs', None, 'rank_root_causes'): (
        pin("shared_publishers.136"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Publishes the exact root-cause ranking only after the checked ranking completes.',
    ),
    ('crates/antecedent/src/gcm/counterfactual_engine.rs', None, 'counterfactual_contrasts'): (
        pin("shared_publishers.137"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/gcm/counterfactual_engine.rs', None, 'contrasts_from_abduction', pin("shared_publishers.counterfactual_engine.rs.contrasts_from_abduction")),),
        (),
        'computed',
        'Checks both interventions, abducts once and publishes the complete contrast set.',
    ),
    ('crates/antecedent/src/gcm/policy_value.rs', 'antecedent::gcm::PreparedPolicy', 'value'): (
        pin("shared_publishers.139"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/gcm/policy_value.rs', None, 'policy_value_on', pin("shared_publishers.policy_value.rs.policy_value_on")),),
        (),
        'computed',
        'Checks the retained overlay model and publishes the complete prepared policy value.',
    ),
    ('crates/antecedent/src/analysis/predictive_assessment.rs', 'antecedent::PreparedPredictiveAssessment', 'assess'): (
        pin("shared_publishers.141"),
        ((_ANALYSIS + 'predictive_assessment.rs', 'PreparedPredictiveAssessment', 'seal',
          pin("shared_publishers.predictive_assessment.PreparedPredictiveAssessment.seal")),
         _FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Admits and returns the independently scored sealed report under its exact scientific unit.',
    ),
    ('crates/antecedent/src/analysis/finite_discrete.rs', None, 'finite_discrete_contrast'): (
        pin("shared_publishers.142"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/analysis/finite_discrete.rs', None, 'finite_discrete_slice_over', pin("shared_publishers.finite_discrete.rs.finite_discrete_slice_over")),),
        (),
        'computed',
        'Requires the checked finite table and posterior draw law and publishes only when all posterior coordinates exist.',
    ),
    ('crates/antecedent/src/analysis/discretized_composition.rs', 'antecedent::analysis::discretized_composition::PreparedDiscretizedComposition', 'refresh'): (
        pin("shared_publishers.144"),
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/discretized_composition.rs', 'PreparedMechanismComposition', 'discretize', pin("shared_publishers.discretized_composition.rs.PreparedMechanismComposition.discretize")),),
        (),
        'computed',
        'Admits the same checked bridge and recomputes the retained discretization plan against the replacement source.',
    ),
    ('crates/antecedent/src/analysis/transported_mechanism.rs', 'antecedent::PreparedMechanismComposition', 'transport_compiled'): (
        pin("shared_publishers.146"),
        (_PROGRAM_GATE,
         _PROGRAM_FINISH,
         ('crates/antecedent/src/analysis/transported_mechanism.rs', 'PreparedMechanismComposition', 'finish', pin("shared_publishers.transported_mechanism.rs.PreparedMechanismComposition.finish")),),
        (),
        'computed',
        'Uses the admitted compiled mechanism transport and wraps its unchanged result with its declared bindings.',
    ),
    ('crates/antecedent/src/analysis/transported_mechanism.rs', 'antecedent::analysis::transported_mechanism::TransportedMechanismComposition', 'export'): (
        pin("shared_publishers.148"),
        (_UNIT_BEGIN,
         _UNIT_FINISH,),
        (),
        'computed',
        'Admits the exact transported query and publishes only after its computed result has been sealed.',
    ),
})
