"""Reviewed joint-panel preparation, scientific source consumption and replay."""

from __future__ import annotations

import re
from hashlib import sha256

from _rust_source import lex

_ANALYSIS = "crates/antecedent/src/analysis/"
_PANEL_DIR = _ANALYSIS + "joint_panel/"
PREFERENCE_DESIGN = _ANALYSIS + "execute/compile_preference/design.rs"

# Pin complete compiler-located bodies so a lost authority check, extra
# execution, or alternate success branch reopens review. The description
# identifies the boundary each checked body actually implements.
_REVIEWED = {
    ('static_source.rs', 'PreparedStudy<JointPanelState>', 'with_static_source_proof'): (
        "4a4ce109c46c9d2e11e4b35cf7f4d66c17b2459ef8f2ee7968ec987018f43eb8", "prepared",
        "Validates the static source proof and relowers the retained target and identification",
    ),
    ('static_source.rs', 'PreparedStudy<JointPanelState>', 'with_unrolled_graph_attempt'): (
        "fb980423adcb4040315b89f78b66e9fb082c87e25dc3e72aea5b40ee31e1a414", "prepared",
        "Records the unrolled identification attempt on the retained panel and binds any supported Gaussian identification",
    ),
    ('imputed.rs', 'Study', 'prepare_joint_panel_imputed_with_domains'): (
        "e41894e0eb6cf6fb636e6f1a3c773ad3bcd51c735ca0d01ab243b9bb3e12dab3", "prepared",
        "Builds the grouped imputation input and retains its program for later execution",
    ),
    ('explanation/scientific/population.rs', 'JointDesignResult', 'attempt_population_reference'): (
        "5fc13578c7eb95f24f19b2ab47df3538a0e35b9b5d12ce61eb46c96d956da313", "forwarded",
        "Returns the population decomposition or the gated component decomposition after a typed unsupported refusal",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'consume_population_reference_current_with_limits'): (
        "0fb7fe7c6b61aee93bf38467a02622b57aed1542eddd10c9c984e78b54701add", "consumer",
        "Checks live bindings and native design bytes before verifying the replayed population digest",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'consume_reference_decomposition_current_with_limits'): (
        "c7464f5627fdf5f0a77127f55dab5632489b7f18dde8e1a3bdaca65aa91f27bf", "consumer",
        "Checks live bindings and native design bytes before verifying the replayed decomposition digest",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'export_population_reference_with_limits'): (
        "5ce1ebb5221df76013ecc308bfe03f16d0f428a4ce3d2c2e34e574546daf9b5b", "consumer",
        "Computes the archived population digest in the replay scope of the retained native design",
    ),
    ('explanation/scientific/artifact.rs', 'JointDesignResult', 'export_reference_decomposition_with_limits'): (
        "4cdf1284f1f20a2b1933a37e74584207d940ac35cfef5e0a0974aa3382a8fc14", "consumer",
        "Computes the archived decomposition digest in the replay scope of the retained native design",
    ),
    ('experiment/law.rs', 'JointLawExperimentResult', 'consume_current_with_limits'): (
        "92a30511795a62bb24baa46335c67d8a2b3e4d55ef87647c7a239e2957cd0ff6", "consumer",
        "Checks current authority and prior identity then compares draws and either current metadata or released weights and update",
    ),
    ('experiment/law.rs', 'JointLawExperimentResult', 'export_with_limits'): (
        "b943a9b2c544dbe3e07cf2ed178f1a8029ce8826bc551bdef7f08450515bb6a1", "consumer",
        "Encodes the retained prior and bridge after validating the current evidence ledger",
    ),
    ('experiment/law.rs', 'JointLawExperimentResult', 'replay_with_limits'): (
        "018e82b40397a4f85ef5c47a5503940d36c3fe719027e34a4beb7b2f3dd4bac1", "consumer",
        "Verifies archived evidence, prior and optional native design before reconstructing historical weights and dependency",
    ),
    ('search/certified.rs', 'JointPanelCertifiedSearch', 'consume_current'): (
        "265239ffd1fbb3b04d5755ba7596028ca23b3bf9fd54075c6a397839b6742fd7", "consumer",
        "Matches the verified historical certificate to the retained panel and optimization plan identities",
    ),
    ('search/certified.rs', 'JointPanelCertifiedSearch', 'export'): (
        "f95f238ee7e576e56d587b87ebe2836248bfdfd1699a1854f72bd06acab0adb0", "consumer",
        "Verifies the incumbent through the replay entry and archives the exact numerical certificate and fitted response bindings",
    ),
    ('explanation/design_adaptive.rs', 'JointPanelResult', 'attempt_design_adaptive_reference'): (
        "c60e071affb6881467c7c82d68c4b9f943b9f3bb0f4f635d17807ff899b0d54f", "forwarded",
        "Reports identified steps and remaining obligations from the checked decomposition and any gated coarser explanation",
    ),
    ('explanation.rs', 'JointPanelResult', 'attempt_identified_reference_decomposition'): (
        "1aed3d88ffb501a318ed001ffba14b126d37aa296cc3d19a91ecebd166d406de", "forwarded",
        "Returns the checked decomposition and, where needed, the gated fallback explanation with its own scope",
    ),
    ('search/certified.rs', 'JointPanelResult', 'compile_certified_search'): (
        "905ed9a34e955672cb944256d08c4188fa9ec7bca15ef3660a4c38c450741b40", "prepared",
        "Builds the checked certificate objective and retains the exact search program for later execution",
    ),
    ('search.rs', 'JointPanelResult', 'compile_continuous_search'): (
        "d89862e543ad2b1b9bbb4436a19715f26f6fdb956dcbf834a7cff45955a2512c", "prepared",
        "Checks the scoped source and feasible domain and retains the frozen evaluation program",
    ),
    ('search.rs', 'JointPanelResult', 'compile_search'): (
        "73d5f79aa8e0cfe236ef6d4c21fe6e9881a5c0ab66c5d994c9ebf367d6e4278e", "prepared",
        "Authorizes the retained panel source for the requested search scope and prepares the finite evaluator",
    ),
    ('search/certified.rs', 'JointPanelResult', 'search_program'): (
        "fccdc310bd75a12764934cfad57ffd85a6268f6cdd17bde38a9419d11b5421f9", "forwarded",
        "Returns the certified execution or the continuous execution with the typed certificate refusal",
    ),
    ('experiment/native.rs', 'NativeJointExperimentResult', 'consume_current_with_limits'): (
        "b7b1f43cbdef985473be2c8926745ca4b02422f285ccc84107177458b748130a", "consumer",
        "Validates current ledger authority and compares the replayed native recipe, binding, dependency and law",
    ),
    ('experiment/native.rs', 'NativeJointExperimentResult', 'export_with_limits'): (
        "b02bdb50779982037013fe2fa46965ac9eddf5061bd210be52ac1dacc2492f0b", "consumer",
        "Encodes the retained native design, bridge and evidence under current ledger authority",
    ),
    ('experiment/native.rs', 'NativeJointExperimentResult', 'replay_with_limits'): (
        "3a4c652096750674c74c130e603fdbf0c797f1260544a42d7f7012a8621a212c", "consumer",
        "Replays the archived native design and exact conditioning entry and verifies the final dependency",
    ),
    ('experiment.rs', 'PanelExperimentDecisionSource', 'evaluate_admitted'): (
        "104e3e66479e1a2141cf4cf858e19bd19e4017862f1eeb563ef92b5d1346a372", "consumer",
        "Validates current ledger authority and delegates evaluation over the retained admitted source",
    ),
    ('experiment.rs', 'PanelExperimentDecisionSource', 'search'): (
        "d1e9accfd9d922c5ef3eaa6c41256a9e34860bb8d724d6bbe04aaf5870d2bead", "consumer",
        "Validates current ledger authority and delegates finite search over the retained source",
    ),
    ('experiment/joint.rs', 'PanelJointExperimentResult', 'consume_current'): (
        "8c32ef02a4e1cdab8a581d519264deb68c4aae912a03d359b5deb2b0391a1b17", "consumer",
        "Validates current component and ledger authority and checks the replayed dependency and weights",
    ),
    ('experiment/joint.rs', 'PanelJointExperimentResult', 'export'): (
        "ab5facf4638cfb57f453f9ffdcf3f14cced8f8985d549047b2ca7de3337bb723", "consumer",
        "Encodes the retained joint weights and evidence after validating current ledger authority",
    ),
    ('experiment/joint.rs', 'PanelJointExperimentResult', 'replay'): (
        "00edb7bd2093653cac0e47ebed2f98ffc697a74faeccebdaa72f6e5e4386104e", "consumer",
        "Verifies archived component evidence and mapping before reproducing and comparing the historical weights",
    ),
    ('explanation/scientific/population.rs', '', 'decompose_population_reference'): (
        "0d3ee4f7e57b11b6796667c71d6c1173a7c8dbc82f30b0cc6f3debc42bcd1c1c", "consumer",
        "Authorizes the supplied scientific source and checks transport before decomposing its existing stratum laws",
    ),
    ('explanation/scientific.rs', '', 'decompose_scientific_reference'): (
        "1ed4c5eea6993a90911e46bc643d7406e74e0d2504f6396e8c7a8ed4500abe90", "consumer",
        "Authorizes the supplied scientific source and decomposes only its checked, aligned hybrid quantities",
    ),
    ('designs/native.rs', 'NativeJointDesignResult', 'export_artifact_with_context'): (
        "dbd85e76dd8fbb0866c2e2efffbfbf8efb0a0aced229f733c41474fdabdb7439", "consumer",
        "Encodes the retained native design recipe, identification, inference and law under the byte and scratch bounds",
    ),
    (PREFERENCE_DESIGN, 'PreparedNativeJointDesign', 'compile_for_contract_decision'): (
        "1f16bd937c1672a01e1c4b10c17b1d20a7210166e4126e9e23e4b4f0a8fb38c5", "prepared",
        "Binds an ordinary decision demand to this native design and retains the decision and causal lowering",
    ),
    (PREFERENCE_DESIGN, 'PreparedNativeJointDesign', 'compile_for_preference_decision'): (
        "873b16c1d73693c616a8a05b74c0d051cf671e4bc22f93ab8ba84ec08e9f3886", "prepared",
        "Binds a trade-off decision demand to this native design and retains the decision and causal lowering",
    ),
    ('categorical.rs', '', 'dummy_code_panel'): (
        "eb5f449196d10482af2af2298a3ea8a4604a6650b5ca3c25d2ce592cc0d2d4f4", "prepared",
        "Validates categorical channels and rebuilds the source data with declared indicator columns",
    ),
    ('search/certified.rs', '', 'replay_panel_certificate'): (
        "a15a468aaf1391c0bf932f710cc92d0377d981b2c0ba77b1c4ef8e989dee9167", "consumer",
        "Reconstructs the archived fitted response expression and verifies it against the independently replayed certificate",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_population_reference'): (
        "b185701c6f0deaa87021c980f3d94a82aca2629cb66a7a5295e6f91261eba5ca", "forwarded",
        "Delegates verified historical population replay with the default artifact limits",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_population_reference_with_limits'): (
        "ba09440f99bce629050181e54e8749ac6079343178e565730080b83f3b48e2ea", "consumer",
        "Replays the archived native design with its transport and component bindings and verifies the population digest",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_reference_decomposition'): (
        "ce7ac904bd613dd06af32436536f06e5408476e429bc401e11157b8c44e333f9", "forwarded",
        "Delegates verified historical decomposition replay with the default artifact limits",
    ),
    ('explanation/scientific/artifact.rs', '', 'replay_reference_decomposition_with_limits'): (
        "a954744ce3646bf5c498ce8d44371849b4cb8f4f9bf9ee76a736a8b653abe091", "consumer",
        "Replays the archived native design with its component bindings and verifies the decomposition digest",
    ),
    ('selection.rs', 'PreparedRandomizedSelection', 'consume_current'): (
        "3d1c1534bf2b7266901c65a1cb587cbc62896116036411c63833accd0645b2ad", "consumer",
        "Checks the verified replay against the current prepared selection identity",
    ),
    ('selection/instrumented.rs', 'InstrumentedSelectionRequest', 'execute'): (
        "577023eb3832b05e903ca27bbcdf7f5e330985be566f62ad8f3af0c6736437f0", "forwarded",
        "Compiles the request and returns the exact public prepared-selection result",
    ),
    ('selection/instrumented.rs', '', 'replay_instrumented_selection'): (
        "ed4be5672a6f0672ce248b0d3897dc496c638b394bd09a7b55497c814e282843", "consumer",
        "Checks the archived request, reconstructs the seeded replay and compares the complete selection report",
    ),
    ('selection.rs', '', 'replay_randomized_selection'): (
        "a5a7ffaee8ba87e53224f62243e14f6e1dd6ad6ce202a71e6eae47a585d740a5", "consumer",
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
    actual = sha256(measured.kept[start + 1:end].encode()).hexdigest()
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
        return sha256(_compact(compiler).encode()).hexdigest() == "6981dd7b0efbdba99909a9e592e0abe098b38f826b5c15017978aaf25bfba192"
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
