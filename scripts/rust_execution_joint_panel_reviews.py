"""Reviewed joint-panel preparation, scientific source consumption and replay."""

from __future__ import annotations

import re

from _rust_digest import digest as _digest
from _rust_digest import pin, sha_hex
from _rust_source import lex

_ANALYSIS = "crates/antecedent/src/analysis/"
_PANEL_DIR = _ANALYSIS + "joint_panel/"
PREFERENCE_DESIGN = _ANALYSIS + "execute/compile_preference/design.rs"

# Pin complete compiler-located bodies so a lost authority check, extra
# execution, or alternate success branch reopens review. The description
# identifies the boundary each checked body actually implements.
_REVIEWED = {
    ('static_source.rs', 'PreparedStudy<JointPanelState>', 'with_static_source_proof'): (
        pin("joint_panel_reviews.1"), "prepared",
        "Validates the static source proof and relowers the retained target and identification",
    ),
    ('static_source.rs', 'PreparedStudy<JointPanelState>', 'with_unrolled_graph_attempt'): (
        pin("joint_panel_reviews.2"), "prepared",
        "Records the unrolled identification attempt on the retained panel and binds any supported Gaussian identification",
    ),
    ('imputed.rs', 'Study', 'prepare_joint_panel_imputed_with_domains'): (
        pin("joint_panel_reviews.3"), "prepared",
        "Builds the grouped imputation input and retains its program for later execution",
    ),
    ('explanation/scientific/population.rs', 'JointDesignResult', 'attempt_population_reference'): (
        pin("joint_panel_reviews.4"), "forwarded",
        "Returns the population decomposition or the gated component decomposition after a typed unsupported refusal",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'consume_population_reference_current_with_limits'): (
        pin("joint_panel_reviews.5"), "consumer",
        "Checks live bindings and native design bytes before verifying the replayed population digest",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'consume_reference_decomposition_current_with_limits'): (
        pin("joint_panel_reviews.6"), "consumer",
        "Checks live bindings and native design bytes before verifying the replayed decomposition digest",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'export_population_reference_with_limits'): (
        pin("joint_panel_reviews.7"), "consumer",
        "Computes the archived population digest in the replay scope of the retained native design",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'export_reference_decomposition_with_limits'): (
        pin("joint_panel_reviews.8"), "consumer",
        "Computes the archived decomposition digest in the replay scope of the retained native design",
    ),
    ('experiment/law.rs', 'JointLawExperimentResult', 'consume_current_with_limits'): (
        pin("joint_panel_reviews.9"), "consumer",
        "Checks current authority and prior identity then compares draws and either current metadata or released weights and update",
    ),
    ('experiment/law.rs', 'JointLawExperimentResult', 'export_with_limits'): (
        pin("joint_panel_reviews.10"), "consumer",
        "Encodes the retained prior and bridge after validating the current evidence ledger",
    ),
    ('experiment/law.rs', 'JointLawExperimentResult', 'replay_with_limits'): (
        pin("joint_panel_reviews.11"), "consumer",
        "Verifies archived evidence, prior and optional native design before reconstructing historical weights and dependency",
    ),
    ('search/certified.rs', 'JointPanelCertifiedSearch', 'consume_current'): (
        pin("joint_panel_reviews.12"), "consumer",
        "Matches the verified historical certificate to the retained panel and optimization plan identities",
    ),
    ('search/certified.rs', 'JointPanelCertifiedSearch', 'export'): (
        pin("joint_panel_reviews.13"), "consumer",
        "Verifies the incumbent through the replay entry and archives the exact numerical certificate and fitted response bindings",
    ),
    ('explanation/design_adaptive.rs', 'JointPanelResult', 'attempt_design_adaptive_reference'): (
        pin("joint_panel_reviews.14"), "forwarded",
        "Reports identified steps and remaining obligations from the checked decomposition and any gated coarser explanation",
    ),
    ('explanation.rs', 'JointPanelResult', 'attempt_identified_reference_decomposition'): (
        pin("joint_panel_reviews.15"), "forwarded",
        "Returns the checked decomposition and, where needed, the gated fallback explanation with its own scope",
    ),
    ('search/certified.rs', 'JointPanelResult', 'compile_certified_search'): (
        pin("joint_panel_reviews.16"), "prepared",
        "Builds the checked certificate objective and retains the exact search program for later execution",
    ),
    ('search.rs', 'JointPanelResult', 'compile_continuous_search'): (
        pin("joint_panel_reviews.17"), "prepared",
        "Checks the scoped source and feasible domain and retains the frozen evaluation program",
    ),
    ('search.rs', 'JointPanelResult', 'compile_search'): (
        pin("joint_panel_reviews.18"), "prepared",
        "Authorizes the retained panel source for the requested search scope and prepares the finite evaluator",
    ),
    ('search/certified.rs', 'JointPanelResult', 'search_program'): (
        pin("joint_panel_reviews.19"), "forwarded",
        "Returns the certified execution or the continuous execution with the typed certificate refusal",
    ),
    ('experiment/native.rs', 'NativeJointExperimentResult', 'consume_current_with_limits'): (
        pin("joint_panel_reviews.20"), "consumer",
        "Validates current ledger authority and compares the replayed native recipe, binding, dependency and law",
    ),
    ('experiment/native.rs', 'NativeJointExperimentResult', 'export_with_limits'): (
        pin("joint_panel_reviews.21"), "consumer",
        "Encodes the retained native design, bridge and evidence under current ledger authority",
    ),
    ('experiment/native.rs', 'NativeJointExperimentResult', 'replay_with_limits'): (
        pin("joint_panel_reviews.22"), "consumer",
        "Replays the archived native design and exact conditioning entry and verifies the final dependency",
    ),
    ('experiment.rs', 'PanelExperimentDecisionSource', 'evaluate_admitted'): (
        pin("joint_panel_reviews.23"), "consumer",
        "Validates current ledger authority and delegates evaluation over the retained admitted source",
    ),
    ('experiment.rs', 'PanelExperimentDecisionSource', 'search'): (
        pin("joint_panel_reviews.24"), "consumer",
        "Validates current ledger authority and delegates finite search over the retained source",
    ),
    ('experiment/joint.rs', 'PanelJointExperimentResult', 'consume_current'): (
        pin("joint_panel_reviews.25"), "consumer",
        "Validates current component and ledger authority and checks the replayed dependency and weights",
    ),
    ('experiment/joint.rs', 'PanelJointExperimentResult', 'export'): (
        pin("joint_panel_reviews.26"), "consumer",
        "Encodes the retained joint weights and evidence after validating current ledger authority",
    ),
    ('experiment/joint.rs', 'PanelJointExperimentResult', 'replay'): (
        pin("joint_panel_reviews.27"), "consumer",
        "Verifies archived component evidence and mapping before reproducing and comparing the historical weights",
    ),
    ('explanation/scientific/population.rs', '', 'decompose_population_reference'): (
        pin("joint_panel_reviews.28"), "consumer",
        "Authorizes the supplied scientific source and checks transport before decomposing its existing stratum laws",
    ),
    ('explanation/scientific.rs', '', 'decompose_scientific_reference'): (
        pin("joint_panel_reviews.29"), "consumer",
        "Authorizes the supplied scientific source and decomposes only its checked, aligned hybrid quantities",
    ),
    ('designs/native.rs', 'NativeJointDesignResult', 'export_artifact_with_context'): (
        pin("joint_panel_reviews.30"), "consumer",
        "Encodes the retained native design recipe, identification, inference and law under the byte and scratch bounds",
    ),
    (PREFERENCE_DESIGN, 'PreparedNativeJointDesign', 'compile_for_contract_decision'): (
        pin("joint_panel_reviews.31"), "prepared",
        "Binds an ordinary decision demand to this native design and retains the decision and causal lowering",
    ),
    (PREFERENCE_DESIGN, 'PreparedNativeJointDesign', 'compile_for_preference_decision'): (
        pin("joint_panel_reviews.32"), "prepared",
        "Binds a trade-off decision demand to this native design and retains the decision and causal lowering",
    ),
    ('categorical.rs', '', 'dummy_code_panel'): (
        pin("joint_panel_reviews.33"), "prepared",
        "Validates categorical channels and rebuilds the source data with declared indicator columns",
    ),
    ('search/certified.rs', '', 'replay_panel_certificate'): (
        pin("joint_panel_reviews.34"), "consumer",
        "Reconstructs the archived fitted response expression and verifies it against the independently replayed certificate",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_population_reference'): (
        pin("joint_panel_reviews.35"), "forwarded",
        "Delegates verified historical population replay with the default artifact limits",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_population_reference_with_limits'): (
        pin("joint_panel_reviews.36"), "consumer",
        "Replays the archived native design with its transport and component bindings and verifies the population digest",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_reference_decomposition'): (
        pin("joint_panel_reviews.37"), "forwarded",
        "Delegates verified historical decomposition replay with the default artifact limits",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_reference_decomposition_with_limits'): (
        pin("joint_panel_reviews.38"), "consumer",
        "Replays the archived native design with its component bindings and verifies the decomposition digest",
    ),
    ('selection.rs', 'PreparedRandomizedSelection', 'consume_current'): (
        pin("joint_panel_reviews.39"), "consumer",
        "Checks the verified replay against the current prepared selection identity",
    ),
    ('selection/instrumented.rs', 'InstrumentedSelectionRequest', 'execute'): (
        pin("joint_panel_reviews.40"), "forwarded",
        "Compiles the request and returns the exact public prepared-selection result",
    ),
    ('selection/instrumented.rs', '', 'replay_instrumented_selection'): (
        pin("joint_panel_reviews.41"), "consumer",
        "Checks the archived request, reconstructs the seeded replay and compares the complete selection report",
    ),
    ('selection.rs', '', 'replay_randomized_selection'): (
        pin("joint_panel_reviews.42"), "consumer",
        "Recompiles the archived recipe, uses its seed in the replay entry and compares the complete selection report",
    ),
}


def classify_reviewed_panel(root, definition, owner: str, name: str) -> dict | None:
    """Use a reviewed disposition only when the exact body is still current."""
    source = definition.source
    relative = source.removeprefix(_PANEL_DIR)
    review = _REVIEWED.get((relative, owner, name))
    if review is None:
        return None
    digest, disposition, witness = review
    measured = lex(definition.text(root))
    syntax = measured.kept_skeleton
    head = re.search(r"\bfn\s+" + re.escape(name) + r"\b", syntax)
    start = syntax.find("{", head.end()) if head else -1
    end = syntax.rfind("}")
    if not 0 <= start < end or syntax[end + 1:].strip():
        return None
    actual = sha_hex(measured.kept[start + 1:end])
    if actual != digest or not _reviewed_dependencies(root, relative, owner, name):
        return None
    return dict(source=source, disposition=disposition, witness=witness)


def _reviewed_dependencies(root, source: str, owner: str, name: str) -> bool:
    from rust_execution_joint_panel import (
        _PANEL,
        _compact,
        _entry_wrapped_output,
        _panel_gate,
        _typed_item,
    )

    if source == PREFERENCE_DESIGN:
        # These two entry points only bind the demand and retain its lowered
        # child and parent. Owning a CompiledDecision does not run the design.
        compiler = _typed_item(root, source, "compile_design_decision", owner)
        return _digest(compiler) == pin("joint_panel_reviews.43")
    replay_owner = {
        ("selection.rs", "replay_randomized_selection"): "PreparedRandomizedSelection",
        ("selection/instrumented.rs", "replay_instrumented_selection"): "PreparedInstrumentedSelection",
        ("search/certified.rs", "export"): "JointPanelCertifiedSearch",
    }.get((source, name))
    if replay_owner:
        path = _PANEL + "/" + source
        execution = _typed_item(root, path, "execute", replay_owner)
        return _panel_gate(root) and _entry_wrapped_output(
            root, path, replay_owner, "execute", execution,
        )
    if (source, name) in {
        ("explanation/scientific/artifact.rs", "export_reference_decomposition_with_limits"),
        ("explanation/scientific/artifact.rs", "export_population_reference_with_limits"),
        ("experiment/native.rs", "replay_with_limits"),
    }:
        return _panel_gate(root)
    return True
