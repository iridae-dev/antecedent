"""Verify shared publication, preparation and replay boundaries of Rust families."""

from __future__ import annotations

import re
from hashlib import sha256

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
    return sha256(contents.strip().encode()).hexdigest()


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
    'ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384')
_UNIT_FINISH = ('crates/antecedent/src/support/unit.rs', 'UnitPublication', 'finish',
    '3db7cc895e11e14cc75bebb51143c285d2e2b311786611a4d4cb38f8589346f8')
_LEDGER_COMMIT = (_LEDGER, 'EvidenceLedgerSession', 'combine_numeric',
    '02790799dde20889203ba3f7ad151f2b44ed4ce227a12436471622f0c0ac4f23')
_ADAPTIVE_REFUSAL = (_ADAPTIVE, None, 'result_support_refusal',
    '0fc1887a62b96c33be76ef02e398f05f67d7a19257393a8188e311b7c4f1b422')
_ADAPTIVE_DERIVATION = (_REPORT, 'AdaptiveProcedure', 'derive_report',
    'ed52fa40545f02332bab434c52cf0d240d546bc43c73c103fcf4c1fd647789ed')
_READ_PARTICIPANT_HISTORY = (_PARTICIPANT_MODEL, 'ParticipantSpec', 'read_history',
    '3c8949611c43b78e9ccaf26c648c7ccea73ca41933d3bf1a0b5cbb85b9f0bfe8')
_REPLAY_PARTICIPANT_HISTORY = (_PARTICIPANT, 'ParticipantProcedure', 'read_history',
    '2d91f6d15a39c9e3bcd4ac3d6c5a8d038ca219bec12c885e9c506ab8a74876cc')
_SEAL_ADAPTIVE_PROCEDURE = (_DECLARATION, 'AdaptiveProcedure', 'sealed',
    '1c8586b325bfebe16135d3490fa0e6cc810c1f6deb231be3edff9c4132b0db8b')
_CHECK_ADAPTIVE_CONTRACT = (_DECLARATION, 'AdaptiveProcedure', 'contract_agreement',
    '121ae885eba47a764628eef257c0017b9912e2c1ecd5431a2c5cb955ce26f5cb')
_ADAPTIVE_STOPPING_RULE = (_DECLARATION, 'AdaptiveProcedure', 'stopping_from_contract',
    '06f61eb6964669fb29c337908974e4c3e878993529f84907736f924afafe6dce')
_PREPARE_ADAPTIVE_CONTRACT = (_DECLARATION, 'AdaptiveProcedure', 'from_contract',
    '6294e4f9cc9bda5ebbf20e8ea5d5b84f291ec85fe1dc41331d34bb5b3a578e06')
_PROGRAM_GATE = (_GATE, None, 'gate_program',
    'eb337084ef2c1d066c30c7e218779ed8621dea60e6ada3f56fb3fa5f3950a0f1')
_NAMED_PROGRAM_GATE = (_GATE, None, 'gate_named_program',
    '6e6acf1e3d1588ad85ae79c292eb68e450605b7c2d223571acda377bf1c178f8')
_PROGRAM_DECISION_GATE = (_GATE, None, 'gate_with_decision',
    '962b63fe39add7d342e96a5d647e1ebf9e757ac68e05fda04e0246300de69099')
_PROGRAM_FINISH = (_GATE, 'ProgramPublication', 'finish',
    '33322f8727909335f0fe114f11b9c72a8d0f60e3281b791498fe88ac63b80395')
_DISCOVERY_CHECK_PROGRAM = ('crates/antecedent/src/analysis/discovery_validation.rs', 'CompiledProgramHandleforCheckProgram', 'program',
    '541919353cf8ae0918cbd038fabdf3ac162a08e666a498a9118dcac64aff1f35')
_LOWER_DISCOVERY_CHECK = ('crates/antecedent/src/analysis/lowering/discovery_validation.rs', None, 'lower',
    '7b28a58943a599237a389a796826d525f39fbebeb6ec3fb11ddcad9c1808d441')
_FALSIFICATION_PROGRAM = ('crates/antecedent/src/analysis/graph_falsification.rs', 'CompiledProgramHandleforFalsificationProgram', 'program',
    '541919353cf8ae0918cbd038fabdf3ac162a08e666a498a9118dcac64aff1f35')
_LOWER_FALSIFICATION = ('crates/antecedent/src/analysis/lowering/graph_falsification.rs', None, 'lower',
    '68a006aa99b522a05d0e3a466a1f25267e22a2c518c5266812a5c509ad34a577')
_OPERATION_PROGRAM = ('crates/antecedent/src/analysis/model_operation.rs', 'CompiledProgramHandleforOperationProgram', 'program',
    '541919353cf8ae0918cbd038fabdf3ac162a08e666a498a9118dcac64aff1f35')
_LOWER_OPERATION = ('crates/antecedent/src/analysis/lowering/model_operation.rs', None, 'lower',
    '210a4df2a838a79ea8c9e80c8a28e518c98d66b1034bbaa16594f0b6358dd6e5')
_LATENT_PROGRAM = ('crates/antecedent/src/analysis/latent_soft_intervention.rs', 'CompiledProgramHandleforPreparedLatentSoftIntervention', 'program',
    '27132f3771b05ab55a9cd77f773ab78c2480ad138105bf4c8b5d4869a9fdef7e')
_FIT_LATENT_LAW = ('crates/antecedent/src/analysis/latent_soft_intervention.rs', 'PreparedLatentSoftIntervention', 'fit_law',
    '7cc0e1eaf59565d5c278d64cd61435d9d259f11fe51579cbda4d629ee1bba293')


_FAMILY_ENTER = ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family',
    '5bd1a76af8962f46bbfda53fe71b571701e8db55fd8f569d66ab92b33da56518')
_FAMILY_FINISH = ('crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish',
    '505d37145c827e6525bec756657e52a4de9be86816039b9912fe340a6d6acb6a')
_ADAPTIVE_PUBLICATION = (_FAMILY_ENTER, _FAMILY_FINISH, _ADAPTIVE_REFUSAL)
_LEDGER_PUBLICATION = (_FAMILY_ENTER, _FAMILY_FINISH, _LEDGER_COMMIT)
_FAMILY_NESTED = ('crates/antecedent/src/analysis/supplied_terminal.rs', None, 'nested_family',
    '28d4b097653756d4cc5995080b826fea4d81a9051c1e83e80c0ba673655c9b4b')
_COMPILED_PUBLICATION = (_PROGRAM_GATE, _NAMED_PROGRAM_GATE, _PROGRAM_DECISION_GATE, _PROGRAM_FINISH)

_FAMILY_IMPORT = "use crate::analysis::supplied_terminal::{enter_family, rendered_question};"
_NESTED_IMPORT = "use crate::analysis::supplied_terminal::nested_family;"
_LEDGER_BINDINGS = ((_LEDGER, _FAMILY_IMPORT),)
_REPORT_BINDINGS = ((_REPORT, _FAMILY_IMPORT),)
_PARTICIPANT_BINDINGS = ((_PARTICIPANT, _FAMILY_IMPORT),)


_CPDAG_PREPARE = ('crates/antecedent-io/src/cpdag_completion_artifact.rs', 'CpdagScenarioPremises', 'prepare',
    'a31427e0928ed4db6e0b23f73cba3a5d4e3a212c7c748ebfd6b475fd1a1a4b26')
_CPDAG_EVALUATE = ('crates/antecedent-estimate/src/cpdag_scenarios.rs', 'PreparedCpdagScenarios', 'evaluate',
    '8355670eccc218f9a7c95c94f95d8ce1ef8055548ad1a5f67206de327a68faf4')
_CPDAG_CONSUME = ('crates/antecedent-io/src/cpdag_completion_artifact.rs', 'CpdagCompletionArtifactWire', 'consume_with_limits',
    '8ed417c9c236d82893ea4c27137e2354129e7c6a088fd506df7cd80c952535ef')
_COVARIANCE_COMPUTE = ('crates/antecedent-io/src/scenario_covariance_artifact.rs', 'CovarianceSpec', 'compute',
    '1cd3824284d10a9f9b04a24336367e601d5ea496b44fc28c80334faf4f5e0348')
_COVARIANCE_WITH_LIMITS = ('crates/antecedent-io/src/scenario_covariance_artifact.rs', 'CovarianceSpec', 'compute_within',
    '246dd58dee5f868ab6fb625ec789dae3822a8442e1eab79edd6df0f929b51e49')
_COVARIANCE_CONSUME = ('crates/antecedent-io/src/scenario_covariance_artifact.rs', 'ScenarioCovarianceArtifactWire', 'consume_with_limits',
    '5a37a6d2bf45fd1ab4a8e4dede9cd716872491209cdc40009412d02d2ef418dc')
_CPDAG_REFUSAL = ('crates/antecedent/src/analysis/cpdag_scenarios.rs', None, 'publication_refusal',
    'b89bce049dbac57824da430d305bc8c9a81e9d816ba80af8e4751be227a4955f')

_CPDAG = 'crates/antecedent/src/analysis/cpdag_scenarios.rs'
_CPDAG_BINDINGS = ((_CPDAG, _FAMILY_IMPORT),)

_DECISION_EVIDENCE = 'crates/antecedent/src/decision_evidence.rs'
_ADAPTIVE_EVIDENCE = 'crates/antecedent/src/decision_evidence/adaptive.rs'
_DECISION_ENTRY = 'crates/antecedent/src/analysis/joint_panel/compiled.rs'
_DECISION_NATIVE = 'crates/antecedent/src/analysis/joint_panel/designs/native.rs'
_DECISION_PREREQUISITES = (
    _FAMILY_ENTER, _FAMILY_FINISH, _NAMED_PROGRAM_GATE, _PROGRAM_DECISION_GATE, _PROGRAM_FINISH,
    (_DECISION_ENTRY, 'Entry', 'enter_publication',
        '9034b30a4eab3027d4c73e70c6f300f4b958e9822bbb13d7290509eef6bff47b'),
    (_DECISION_ENTRY, 'Entry', 'enter',
        'ba83f869bbd901da23069685d0b8874589f23c350520e883e8edd1e789024bef'),
    (_DECISION_ENTRY, 'Entry', 'admit',
        'a8b72832ff189d6de2f2ed6deaa9ea3ff3e3017285a9410f956924abd1b99033'),
    (_DECISION_NATIVE, 'PreparedNativeJointDesign', 'compile',
        '65400dec724f87fd58a9222d8cc95d5041177d84c7afb706cf55e7504282054c'),
    (_DECISION_NATIVE, 'PreparedNativeJointDesign', 'execute_entry',
        '2f64ecc875ee5adb37d698875deff332ad4ead1d41ab46063e5ca09445a8dbe1'),
)
_DECISION_BINDINGS = (
    (_DECISION_EVIDENCE, _FAMILY_IMPORT),
    (_DECISION_EVIDENCE, "use crate::analysis::joint_panel::compiled::Entry;"),
)
_EVIDENCE_FROM_COMPILED_EXCURSION = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_excursion',
        '006e1ab46bb662039759348cc2b2d4a6141f5339122f803af5739f27c723f00f'),
)
_COMPILE_STATIC_REGIME_WITH_INFERENCE = (
    (_DECISION_EVIDENCE, None, 'compile_static_regime_with_inference',
        '38f34680506a70d707880cb4ff9199995857f4d8c54227dbb34309060879f745'),
)
_EVIDENCE_FROM_COMPILED_STATIC_REGIME = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_static_regime',
        'dfd983f449cae710613e7b89c932c7ebe8d8220e0727a5351cc94e61842cfdd3'),
)
_COMPILE_DECISION_EXPERIMENT = (
    (_DECISION_EVIDENCE, None, 'compile_decision_experiment',
        'b12d3efe06d4016afda4507e80f6bcd6127f4f36af540433bf36b7f9f261a166'),
)
_EVIDENCE_FROM_COMPILED_EXPERIMENT = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_experiment',
        'dfa366a1c7d83406697368b9422441a8764193d337ffd2b5916166f958059551'),
)
_EVIDENCE_FROM_COMPILED_CLUSTER = (
    (_DECISION_EVIDENCE, None, 'evidence_from_compiled_cluster',
        'a3472b7940133553be2a5a400d891528e38ce2e87c9474856160c372c0927ccf'),
)
_EVIDENCE_FROM_COMPILED_ADAPTIVE_REGIME = (
    (_ADAPTIVE_EVIDENCE, None, 'evidence_from_compiled_adaptive_regime',
        'e5e91ff9bdc62f6fcdbe89f85922537da608413a6a7c0d345fe38a4454715663'),
)
_DECISION_WITNESS = (
    "Admits the exact decision evidence, computes its admitted prerequisite without publication, "
    "and publishes only after converting the final joint evidence"
)

_DECISION_BRIDGE = 'crates/antecedent/src/decision_evidence/panel_bridge.rs'
_DECISION_BRIDGE_PREREQUISITES = (
    _UNIT_BEGIN, _UNIT_FINISH, _FAMILY_NESTED,
    (_DECISION_BRIDGE, None, 'enter_update',
        '65114446026ae3e1af23bd5e04c7e67656a11171ab18ab521cd85e3fa9ae549e'),
    (_DECISION_ENTRY, None, 'require_release_support',
        '6de847c6a344964a6d1c813b1d2f99e3ff772dc60c36141ed730ec6e0b042645'),
    (_DECISION_BRIDGE, None, 'check_dependency_source',
        'd08037601057be648416f857ffde93c08fc2a846388c20eaf24b9174677765d0'),
)

_ENTRIES = {
    ('crates/antecedent/src/analysis/pag_identification.rs', 'antecedent::analysis::pag_identification::CompiledPagIdentification', 'execute'): (
        '67f58848c862a9aa65a236743a847ef4ce029e451fbdd73b8943cce750349b1a',
        (_UNIT_BEGIN, _UNIT_FINISH, _NAMED_PROGRAM_GATE, ('crates/antecedent/src/analysis/pag_identification.rs', 'CompiledPagIdentification',
            'execute_with_stop_policy', 'a99bb67f99fc0ed3caa5c6910795ccc6836d49999a1a2249e41006f9fbe65e35')),
        (),
        'computed',
        'Runs the identified or obstructed PAG query under one publication gate.',
    ),
    ('crates/antecedent/src/analysis/pag_identification.rs', 'antecedent::analysis::pag_identification::CompiledPagIdentification', 'execute_retaining_stop'): (
        '5fb4991a65461fccd1eaf9783c3ee96d9f44c74dced31a0b84e5186f22793f18',
        (_UNIT_BEGIN, _UNIT_FINISH, _NAMED_PROGRAM_GATE, ('crates/antecedent/src/analysis/pag_identification.rs', 'CompiledPagIdentification',
            'execute_with_stop_policy', 'a99bb67f99fc0ed3caa5c6910795ccc6836d49999a1a2249e41006f9fbe65e35')),
        (),
        'computed',
        'Returns bounded operational stops without crediting a completed PAG conclusion.',
    ),
    ('crates/antecedent/src/analysis/tier_diagnostics.rs', None, 'tier_diagnostics'): (
        '36a6add8e298a1119319fda231deaf1f288c91e7ed1ba1b81d37e7647cbf0942',
        (_FAMILY_ENTER, _FAMILY_FINISH, ('crates/antecedent/src/analysis/tier_diagnostics.rs', None,
            'read_tier_diagnostics', '2798293a6b0ea730b1140fe84c7218c1e76994c94354461f70bb9104de0ad28f')),
        (),
        'computed',
        'Publishes the exact assembled diagnostics only after checking the stored estimate and tier.',
    ),
    ('crates/antecedent/src/analysis/derived_treatment.rs', None, 'check_derived_treatment'): (
        '201946a324d51185e35842f9aefafd89021c5bd028aa6761793767ff2da48452',
        (),
        (),
        'prepared',
        'Checks declared source roles, adjustment and observed values and retains only preflight diagnostics.',
    ),
    ('crates/antecedent/src/analysis/derived_treatment.rs', None, 'estimate_derived_joint_cells'): (
        'e6eb3ed7050a1cbee74895f4ad2a892e33e7c0e61cde7970fe8ac031880e9524',
        (_FAMILY_ENTER, _FAMILY_FINISH) + (
            ('crates/antecedent/src/analysis/derived_treatment.rs', None, 'check_derived_treatment', '201946a324d51185e35842f9aefafd89021c5bd028aa6761793767ff2da48452'),
        ),
        (('crates/antecedent/src/analysis/derived_treatment.rs', _FAMILY_IMPORT),),
        'computed',
        'Validates the declared adjustment and publishes the exact factorized joint-cell fit only after success.',
    ),
    ('crates/antecedent/src/analysis/recalc_design.rs', None, 'consume_design_with_data'): (
        'd7701cda72cb562a7b4a7af2e01b4407b2db877ec5aab14e7db2b20d2d30575a',
        () + (
            ('crates/antecedent/src/analysis/recalc_design.rs', None, 'execute_design_with_receipt', 'b25509944ab6af9bdd1c0d97736fbffd4e48187abef3d7fd8a1dec834a1e13ab'),
            ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', 'eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951'),
        ),
        (),
        'consumer',
        'Recomputes the retained design without a live receipt and matches its source contract and canonical result digest.',
    ),
    (_DECISION_BRIDGE, None, 'condition_panel_on_compiled_excursion'): (
        '3e80d30a5d0b57fbd8eeff35911c8f3e92dca8ef7a3c57b06690a12f323c1665',
        _DECISION_BRIDGE_PREREQUISITES + (
            ('crates/antecedent/src/analysis/joint_panel/experiment.rs', 'JointPanelResult',
                'condition_experiment_in', 'bfe0a04730741045057e4faa8efe80e7e2ac70ba264ce70b0502c690217229fa'),
        ),
        ((_DECISION_BRIDGE, _NESTED_IMPORT),),
        'computed',
        'Checks the current experiment and declares the model-conditional bridge before publishing its completed update',
    ),
    (_DECISION_BRIDGE, None, 'condition_panel_jointly_on_retained_evidence'): (
        '4f7970245063a963c04447f2a10814e73e40894301da845e1a2d19fd149fade4',
        _DECISION_BRIDGE_PREREQUISITES + (
            ('crates/antecedent/src/analysis/joint_panel/experiment/joint.rs', 'JointPanelResult',
                'condition_joint_experiment_in', '9b771270b68d9d272f892f798fd37cf2588aef1156b2d8a3d4fd0102f04a85d3'),
        ),
        ((_DECISION_BRIDGE, _NESTED_IMPORT),),
        'computed',
        'Checks the current experiment and declares the model-conditional bridge before publishing its completed update',
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_excursion'): (
        'a8191c770bc0beffb9c2210a85a688673881bb57e51f7fee017aad5f839c107e',
        _DECISION_PREREQUISITES + _EVIDENCE_FROM_COMPILED_EXCURSION,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_static_regime'): (
        'd920af4cd9e14f15128b53756ddbb0304eb574ceede235dc169490cbdbcf25c8',
        _DECISION_PREREQUISITES + _COMPILE_STATIC_REGIME_WITH_INFERENCE + _EVIDENCE_FROM_COMPILED_STATIC_REGIME,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_static_regime_bootstrap'): (
        '7edce955d4b25aa28f37797319408c9313d724a0e8c8d634f62466ef2ce27912',
        _DECISION_PREREQUISITES + _COMPILE_STATIC_REGIME_WITH_INFERENCE + _EVIDENCE_FROM_COMPILED_STATIC_REGIME,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_matched_pairs'): (
        '0832eaac26375e67c714c600529b9533592612463e87da39f9372decc410a35f',
        _DECISION_PREREQUISITES + _COMPILE_DECISION_EXPERIMENT + _EVIDENCE_FROM_COMPILED_EXPERIMENT,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_joint_switchback'): (
        'beceec4c1960947554270935cce72005ea47f523937edd59de89878f7f0d4134',
        _DECISION_PREREQUISITES + _COMPILE_DECISION_EXPERIMENT + _EVIDENCE_FROM_COMPILED_EXPERIMENT,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_DECISION_EVIDENCE, None, 'compile_and_evidence_from_cluster'): (
        '78e9df3d635e3f5cf632d15db8bad126f177b835d2b59547952bdb5be4a94392',
        _DECISION_PREREQUISITES + _EVIDENCE_FROM_COMPILED_CLUSTER,
        _DECISION_BINDINGS,
        'computed',
        _DECISION_WITNESS,
    ),
    (_ADAPTIVE_EVIDENCE, None, 'compile_and_evidence_from_adaptive_regime'): (
        'cf1fd5d29ce40aa19055d8f47ebf4d2d2c68164843478a151de19aa56fc6cb1a',
        _DECISION_PREREQUISITES + _EVIDENCE_FROM_COMPILED_ADAPTIVE_REGIME,
        _DECISION_BINDINGS + ((_ADAPTIVE_EVIDENCE, "use super::{ Dependence, DesignDetails, DesignRecord, Entry, EvidenceRefusal, Exposure,"),),
        'computed',
        _DECISION_WITNESS,
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'pool_summaries'): (
        '820c35d1de97b2e8bcd62a4f05da4740402c81305330aea3067eb36e99e4a445',
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'random_effects'): (
        'f0c220701ad135a7878a654cca36b618727ca9d60c1f75e20b0f4b6667bd50ae',
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'hierarchical_borrowing'): (
        '86f4f6256196d417622b34792f63cd4fbc88459454528b96e952e54dea19726c',
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_LEDGER, 'antecedent::EvidenceLedgerSession', 'dependence_range'): (
        '6c57c7d36a4b7fbaf2d8cb66f372603a57cec19a25961df8d6b18c9d9834eb67',
        _LEDGER_PUBLICATION,
        _LEDGER_BINDINGS,
        'computed',
        'Admits the exact synthesis, validates lineage, and publishes only after committing the checked result',
    ),
    (_REPORT, 'antecedent::analysis::AdaptiveProcedure', 'law'): (
        'fecf29f19384d8490e673b8311a0f6c306e175f564af23e68774a917434d67ae',
        _ADAPTIVE_PUBLICATION,
        _REPORT_BINDINGS,
        'computed',
        "Admits the procedure's exact claim before evaluating its retained declaration and publishes only a completed derivation",
    ),
    (_REPORT, 'antecedent::analysis::AdaptiveProcedure', 'simulate'): (
        '7bf247852a620369e3df0ca5094c36ea5bd51288ecb86ee4a0ae92248a2a803c',
        _ADAPTIVE_PUBLICATION,
        _REPORT_BINDINGS,
        'computed',
        "Admits the procedure's exact claim before evaluating its retained declaration and publishes only a completed derivation",
    ),
    (_REPORT, 'antecedent::analysis::AdaptiveProcedure', 'report'): (
        '585f6ee6d12b2bea24c54c969f0f0085d0779b80b35c70a742fd1c98d33287c3',
        (*_ADAPTIVE_PUBLICATION, _ADAPTIVE_DERIVATION),
        _REPORT_BINDINGS,
        'computed',
        "Admits the procedure's exact claim before evaluating its retained declaration and publishes only a completed derivation",
    ),
    (_REPORT, 'antecedent::analysis::adaptive_procedure_report::RepeatedMeasuresProcedure', 'report'): (
        'f04c39b27b489b8e1eb0cb49f69063a370676223c975bb6703fec36c82e1ec4c',
        _ADAPTIVE_PUBLICATION,
        _REPORT_BINDINGS,
        'computed',
        'Checks the repeated-measures claim before computing or reporting on the declared experiment',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'run'): (
        '9eaa93fc53bf084504996388aba2486fcd3dc46f274d3c3cfac8f51968dd2bb5',
        _ADAPTIVE_PUBLICATION,
        _PARTICIPANT_BINDINGS,
        'computed',
        'Admits the participant family before simulating the retained procedure and only attests a complete result',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'simulate'): (
        '4a68b3d86009ad44cdbfe912a8e91e2f01bac7f1ddcc947a8e4a0c3bb87c5fe1',
        _ADAPTIVE_PUBLICATION,
        _PARTICIPANT_BINDINGS,
        'computed',
        'Admits the participant family before simulating the retained procedure and only attests a complete result',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'simulate_history'): (
        '57efb744e536c42fa0802fcdd7412746239cedad92a8e46d90adf6771e1422b2',
        _ADAPTIVE_PUBLICATION,
        _PARTICIPANT_BINDINGS,
        'computed',
        'Admits the participant family before simulating the retained procedure and only attests a complete result',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'read_history'): (
        '2d91f6d15a39c9e3bcd4ac3d6c5a8d038ca219bec12c885e9c506ab8a74876cc',
        (_READ_PARTICIPANT_HISTORY,),
        (),
        'consumer',
        'Replays the retained history against the declared stopping and assignment rules without issuing live support',
    ),
    (_PARTICIPANT, 'antecedent::analysis::ParticipantProcedure', 'retained_declaration'): (
        '5e551fa089273a857777172bf8e8a1f9669c8fc4af29b286172e5883faac2782',
        (_REPLAY_PARTICIPANT_HISTORY, _READ_PARTICIPANT_HISTORY),
        (),
        'prepared',
        'Checks the retained history and builds a frozen declaration without issuing live support',
    ),
    (_DECLARATION, 'antecedent::analysis::AdaptiveProcedure', 'from_contract'): (
        '6294e4f9cc9bda5ebbf20e8ea5d5b84f291ec85fe1dc41331d34bb5b3a578e06',
        (_SEAL_ADAPTIVE_PROCEDURE, _CHECK_ADAPTIVE_CONTRACT, _ADAPTIVE_STOPPING_RULE),
        (),
        'prepared',
        'Validates the retained design and supplemental premises and seals the preparation identity',
    ),
    (_ADAPTIVE, 'antecedent::AdaptiveInferenceSession', 'procedure'): (
        '3c59d81ce541a306c89d07864a00804facb6acdfa66cc71d1004ad9a6a98caf3',
        (_PREPARE_ADAPTIVE_CONTRACT, _SEAL_ADAPTIVE_PROCEDURE, _CHECK_ADAPTIVE_CONTRACT, _ADAPTIVE_STOPPING_RULE),
        (),
        'forwarded',
        "Returns the checked declaration for the session's retained adaptive contract",
    ),
    ('crates/antecedent/src/analysis/discovery_validation.rs', 'antecedent::Study', 'validate_discovery'): (
        '852fe6b8bac4da64a42796adf44a6814a53773dd76fc7b7c2560ff97e74330d6',
        (*_COMPILED_PUBLICATION, _DISCOVERY_CHECK_PROGRAM, _LOWER_DISCOVERY_CHECK),
        (('crates/antecedent/src/analysis/discovery_validation.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    ('crates/antecedent/src/analysis/graph_falsification.rs', 'antecedent::PreparedStudy', 'falsify_graph'): (
        '59767d57c29a3e23542642ac2f56229957adb247e0949cea91a8b4270a38871e',
        (*_COMPILED_PUBLICATION, _FALSIFICATION_PROGRAM, _LOWER_FALSIFICATION),
        (('crates/antecedent/src/analysis/graph_falsification.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    ('crates/antecedent/src/analysis/model_operation.rs', 'antecedent::PreparedStudy', 'model_operation'): (
        '7fda645e6ebdad03fe3cb010e8f3ae466379cdad5af526c4f5224e73d5da5cc4',
        (*_COMPILED_PUBLICATION, _OPERATION_PROGRAM, _LOWER_OPERATION),
        (('crates/antecedent/src/analysis/model_operation.rs', 'use crate::analysis::program_handle::{CompiledProgramHandle, gate_program};'),),
        'computed',
        'Lowers the exact new program, gates that same program, and returns its complete result',
    ),
    (_CPDAG, 'antecedent::PreparedCpdagCompletionScenarios', 'estimate'): (
        '648669ee7c6e6ee904aaaa65b2b820298f8f97fa9c37822080dcc8dd1b9f5c30',
        (_FAMILY_ENTER, _CPDAG_REFUSAL, _CPDAG_EVALUATE),
        _CPDAG_BINDINGS,
        'computed',
        'Admits the exact CPDAG scenario unit and issues no successful publication for an incomplete report',
    ),
    (_CPDAG, 'antecedent::StudyBuilder', 'cpdag_completion_scenarios'): (
        '5a398dacfed03cb0ba3482c1d8b5618971df1f08278ca279f363545726ecdeaf',
        (_CPDAG_PREPARE,),
        (),
        'prepared',
        'Retains bounded completion premises and compiles their plans before evaluation',
    ),
    (_CPDAG, 'antecedent::StudyBuilder', 'scenario_shared_covariance'): (
        '0d7bb25d06657f22620b693064aa79cb502d9d841020a24cddcc6f09aad35fa5',
        (_FAMILY_ENTER, _FAMILY_FINISH, _CPDAG_REFUSAL, _COVARIANCE_COMPUTE, _COVARIANCE_WITH_LIMITS),
        _CPDAG_BINDINGS,
        'computed',
        'Admits the exact covariance unit before computing the bound shared-row construction',
    ),
    (_CPDAG, None, 'consume_cpdag_scenarios_artifact'): (
        'd2df59b2e749afb6bbac0792b899f0b652a0c76025f52c2fa9b7d657930b6d71',
        (_CPDAG_CONSUME, _CPDAG_PREPARE, _CPDAG_EVALUATE),
        (),
        'consumer',
        'Checks the retained premise and data digests and independently replays the entire report',
    ),
    (_CPDAG, None, 'consume_scenario_covariance_artifact'): (
        '863275185b2f3b7252a19914b3ae759c14a098e4fef6e9331edbd125acf138ca',
        (_COVARIANCE_CONSUME, _COVARIANCE_WITH_LIMITS),
        (),
        'consumer',
        'Checks the retained premise and data digests and independently replays the covariance',
    ),
}

# Reviewed native facade boundaries.
_ENTRIES.update({
    ('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_weighted_gaussian'): (
        '5361ba730549a89080e1afd91477de4fcb9ca86f641eedbbde7c7f69ef2f05a4',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_with_fault', '590749fc10faf7967ec78e6267d268c0f74225fa9ed269966a938d97e57cc7d8'),),
        (),
        'computed',
        'Checks the two-pass row and weight receipt before publishing the file summary.',
    ),
    ('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_weighted_gaussian_faulted'): (
        '345be214df6aa72d4b7db07c74ccd195f854cc40ca518a93eaccd1554164cd11',
        (('crates/antecedent/src/analysis/file_table.rs', None, 'summarize_with_fault', '590749fc10faf7967ec78e6267d268c0f74225fa9ed269966a938d97e57cc7d8'),),
        (),
        'refusal_only',
        'Fault injection only returns a refusal, including when the fault did not reach a row.',
    ),
    ('crates/antecedent/src/analysis/sequential_evaluation.rs', None, 'evaluate'): (
        'd48595ad96df1f450c4ebdf8e4f51ff70c26a4846db87a69509b496b58557989',
        (_PROGRAM_GATE,
         _PROGRAM_FINISH,
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'Study', 'compile_evaluate_policy', '954269107456d82f8e618ce3a0baea3773ea49b7d595cb6a8bf9a75261f19bf5'),
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'CompiledPolicyEvaluation', 'evaluate', '6fd64425bbbe0e49a3b8543695a4022552fdf0a0f19467507b20294c8ed8b72e'),),
        (),
        'computed',
        'Compiles the bounded policy and returns the exact admitted policy evaluation.',
    ),
    ('crates/antecedent/src/analysis/sequential_evaluation.rs', None, 'seal'): (
        '88c439af3a659a44f2af053dc46baa5e8199a63e962f1cc389eccbbf43e7f9ed',
        (_PROGRAM_GATE,
         _PROGRAM_FINISH,
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'Study', 'compile_sequential_evaluation_seal', '4bbd3056418c62ae450b90dba83b06d9303626ffa813b5daf82413d7d0111d21'),
         ('crates/antecedent/src/analysis/kernel_programs/sequential_evaluation.rs', 'CompiledSequentialEvaluationSeal', 'seal', '8f578ce7833e11ad391fd8da334de432b78a47fb3ab25eae6847a3386664e033'),),
        (),
        'computed',
        'Compiles the requested artifact and returns the sealed admitted evaluation unchanged.',
    ),
    ('crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs', None, 'consume_longitudinal_joint_sensitivity'): (
        '4bb0e794cf68a3dc16d7fcb255737563dd1f24a9792ce9f6ee5176326388d19d',
        (('crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs', None, 'consume_artifact', '18da065316e1cc02f959b4ddc402832f1f5662977248e7688e6c389aa2d923bf'),
         ('crates/antecedent/src/analysis/longitudinal_joint_sensitivity.rs', 'CompiledLongitudinalJointSensitivity', 'execute', '27737a1e2dba9bd0f8d590b3987c5130010a426e7c8fbe2269e16b9bfb137c09'),
         ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', 'eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951'),),
        (),
        'consumer',
        'Requires both retained identities and drops recomputation receipts before comparing the canonical report.',
    ),
    ('crates/antecedent/src/counterfactual_id/mod.rs', 'antecedent::counterfactual_id::PreparedCounterfactualId', 'evaluate'): (
        '29723bb66058da1a21dd080b2a4aca8897034f21aca61bc67025c4bc62d59fbc',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/counterfactual_id/mod.rs', 'PreparedCounterfactualId', 'evaluate_published', '3f71debde82cc65bc3e60efbe7d0df2ade18a485c388b586b1403c46f54a5bfb'),
         ('crates/antecedent/src/counterfactual_id/mod.rs', 'PreparedCounterfactualId', 'evaluate_retained', '1fdc823c42ceef1e022d6170d25a937b3735dd1e5fe83a89cb05a1531bf3f067'),),
        (),
        'computed',
        'Admits and executes the identified finite-law probability and effect, with replay on the private kernel.',
    ),
    ('crates/antecedent/src/cross_world/mod.rs', None, 'evaluate_cross_world_effect'): (
        'dab6c1c35fa1ed26d24f66711c6ab84180289029ab8a67bc7fc7cfff432c9303',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/cross_world/mod.rs', None, 'evaluate_effect_probed', '944f7eb31e8638dbc12e3f99d21252ee96c32bf8fddc2166707045669d40fde8'),
         ('crates/antecedent/src/cross_world/mod.rs', None, 'evaluate_effect_on', '41ceee3ddd4cc68d25ccb5a0e31a85e65bfa2926b67ff328056cfe1c86602ed4'),),
        (),
        'computed',
        'Admits and publishes the exact DAG edge effect after the fit and coupled replay succeed.',
    ),
    ('crates/antecedent/src/analysis/cross_world_execution.rs', 'antecedent::analysis::cross_world_execution::CrossWorldExecution', 'resume'): (
        '029949c75d29c64a9ac1864cc18be302fffda77c40001bc3f607993a2f8fd614',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/cross_world_execution.rs', None, 'support_refusal', 'e2a50fe4625aca2a02dfb49ce726b5ab3b31ecaa002bfc359879746b293a2e96'),),
        (),
        'computed',
        'Admits the finite-world result again before checking and running the changed request.',
    ),
    ('crates/antecedent/src/analysis/cross_world_execution.rs', 'antecedent::analysis::cross_world_execution::CrossWorldExecution', 'whole_path_uncertainty'): (
        'ce5a76fa7a4fa05ca657d08fddfcb6e3738bd81972d8493c61e7c5e94f5e9ac2',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/cross_world_execution.rs', 'CrossWorldExecution', 'derive_path_account', '6ed33276a47f9916e463b8ea188b6548f79a8dab925e48e3b70d51c464249196'),
         ('crates/antecedent/src/analysis/cross_world_execution.rs', None, 'support_refusal', 'e2a50fe4625aca2a02dfb49ce726b5ab3b31ecaa002bfc359879746b293a2e96'),),
        (),
        'computed',
        'Publishes only its own recomputed spread after matching the observed unit values.',
    ),
    ('crates/antecedent/src/analysis/cross_world_interval.rs', 'antecedent::analysis::cross_world_execution::CrossWorldExecution', 'measured_interval'): (
        '860822eab20f8cf8da19683567ceea274d6c2d7bcd9d4df7305daf6ab3be3255',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/analysis/cross_world_execution.rs', 'CrossWorldExecution', 'derive_path_account', '6ed33276a47f9916e463b8ea188b6548f79a8dab925e48e3b70d51c464249196'),
         ('crates/antecedent/src/analysis/cross_world_interval.rs', None, 'whole_path_interval', '40a2ed068f5549a220e0289b85ae6f8ca89a1a5492d97c68e72a38cc6d8c64dc'),),
        (),
        'computed',
        'Admits the interval separately and issues its receipt only when endpoints exist.',
    ),
    ('crates/antecedent/src/analysis/multi_level_treatment.rs', 'antecedent::analysis::multi_level_treatment::MultiLevelTreatment', 'evaluate'): (
        '793d9308b34dfb6927f537202af6b419dd305879933f5a81a33737b38bb35359',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/analysis/multi_level_treatment.rs', 'MultiLevelTreatment', 'evaluate_retained', 'bbc9e1124c3c50860554ae0c01d773e3acc087dc708b9ad2f6dfed3538689a3d'),
         ('crates/antecedent/src/analysis/multi_level_treatment.rs', None, 'publish_interval', '9a2490f9b67d5fcb175664700cfc03b11e5c8d6bf567c7a5cf16cced49207c48'),),
        (),
        'computed',
        'Admits the declared multilevel adjustment and records its interval only when returned.',
    ),
    ('crates/antecedent/src/analysis/observational_survival.rs', 'antecedent::analysis::observational_survival::ObservationalSurvivalEffect', 'evaluate'): (
        '9ceccc2a8a42d4560e07252c44af868e8c3d4fab513255c9b3ff6f6eef673d32',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/observational_survival.rs', 'ObservationalSurvivalEffect', 'evaluate_retained', '35e1eb6993d5d78d06f94a497ab7f70f9d6abac56fcb1a32e3fa139fafcd68a7'),),
        (),
        'computed',
        'Admits the exact observational survival effect and publishes a completed point report.',
    ),
    ('crates/antecedent/src/analysis/recovery.rs', 'antecedent::PreparedObservationRecovery', 'estimate'): (
        '6a5ebb6217528ffebc9e6b7b2a6b03368f7f32019e0205600437bd294d7e1e8a',
        (_UNIT_BEGIN,
         _UNIT_FINISH,),
        (),
        'computed',
        'Admits exact binary observation recovery and publishes after all requested effects succeed.',
    ),
    ('crates/antecedent/src/analysis/rank_drop_estimate.rs', None, 'estimate_with_rank_drop'): (
        'c31bca0773cf751c75420e7b681591787ec4575996af7b196e3ef67eb4230e5a',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', 'eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951'),),
        (),
        'computed',
        'Checks the retained design span and estimator certification, with no nested estimate receipt.',
    ),
    ('crates/antecedent/src/analysis/rpcmci_portable.rs', 'antecedent::analysis::rpcmci_portable::LearnedRpcmciRequest', 'run'): (
        '53a0531493c764870a7cfbffca26e4505f0162e26e4d171854382d174292fc08',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/rpcmci_portable.rs', 'LearnedRpcmciRequest', 'run_with_schema', 'd5371629683b232a7eb17328f88aec1cd5b9cd7b8e6f14678731e8e7e2b596cb'),
         ('crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture', 'eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951'),),
        (),
        'computed',
        'Admits the learned-regime artifact and drops subordinate compiler receipts before sealing.',
    ),
    ('crates/antecedent/src/analysis/prepared/joint_response.rs', 'antecedent::PreparedJointResponse', 'execute'): (
        '8a075a34cd759c63ee163a79b274a0c7e9a5e2b2d1d28ba5d68d09b0b63fadc3',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Admits the checked joint response and publishes after validating its scientific target and evaluating the shared law.',
    ),
    ('crates/antecedent/src/analysis/recipe_glm.rs', None, 'logistic_standardized_effect'): (
        '77c758bbd5a75baa18b6219838256ec9acf84fcfa6c05bd02af131a4f9db8c39',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Admits the logistic standardization and publishes only after verifying the score and solving both arms.',
    ),
    ('crates/antecedent/src/gcm/attribution_routes.rs', None, 'rank_root_causes'): (
        '80c4c56af4ced2b58854b4991f0432653952066de86b7bd9974b04da19127b2c',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Publishes the exact root-cause ranking only after the checked ranking completes.',
    ),
    ('crates/antecedent/src/gcm/counterfactual_engine.rs', None, 'counterfactual_contrasts'): (
        'f6e82743bcc62ffbd65dca5f855da49a8db7fa0ba8e94c3a0734db4f35dd732c',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/gcm/counterfactual_engine.rs', None, 'contrasts_from_abduction', '99c675c3bee315951da1ad56d40362f200d1089a922255db4d2d3fb53bd1469e'),),
        (),
        'computed',
        'Checks both interventions, abducts once and publishes the complete contrast set.',
    ),
    ('crates/antecedent/src/gcm/policy_value.rs', 'antecedent::gcm::PreparedPolicy', 'value'): (
        '2a009bafc1d4cad0bf8957eb72daa6c1a664948f801f679da42d53eb3144ba20',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/gcm/policy_value.rs', None, 'policy_value_on', '9796f23ad90361e6892ada172ababaa7e80d055d4fbdc5d8075b12b4c027ffb4'),),
        (),
        'computed',
        'Checks the retained overlay model and publishes the complete prepared policy value.',
    ),
    ('crates/antecedent/src/analysis/predictive_assessment.rs', 'antecedent::PreparedPredictiveAssessment', 'assess'): (
        'eac97799a3053dfd9e4c4e750a2165ead1553459e787924c3391e9ddb73f059d',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,),
        (),
        'computed',
        'Admits and returns the independently scored sealed report under its exact scientific unit.',
    ),
    ('crates/antecedent/src/analysis/finite_discrete.rs', None, 'finite_discrete_contrast'): (
        '8fefe91d70f7dabbe4d6c65e85391ecbb0e17c1a080dc1eb466e9bfb7d9d05a5',
        (_UNIT_BEGIN,
         _UNIT_FINISH,
         ('crates/antecedent/src/analysis/finite_discrete.rs', None, 'finite_discrete_slice_over', 'c7a86fb0f29a512264189bed8fd29cefcdc97bac450b3ffdd73b58bcaadd4a81'),),
        (),
        'computed',
        'Requires the checked finite table and posterior draw law and publishes only when all posterior coordinates exist.',
    ),
    ('crates/antecedent/src/analysis/discretized_composition.rs', 'antecedent::analysis::discretized_composition::PreparedDiscretizedComposition', 'refresh'): (
        '2285070fb8b5e3ed4f9bbd5062f41aaf549a7eb11f1496b78f97e5f62050d1d4',
        (_FAMILY_ENTER,
         _FAMILY_FINISH,
         ('crates/antecedent/src/analysis/discretized_composition.rs', 'PreparedMechanismComposition', 'discretize', 'c584d6ad9f80ef4c4d373b4272f8ec7297dbe140f3b4762cf08eeaac1b1b268d'),),
        (),
        'computed',
        'Admits the same checked bridge and recomputes the retained discretization plan against the replacement source.',
    ),
    ('crates/antecedent/src/analysis/transported_mechanism.rs', 'antecedent::PreparedMechanismComposition', 'transport_compiled'): (
        'b3f6943734fd29ea6f7aa11bc8b5ffd338ee1d572ee7d88d9d1db90f1c8cda53',
        (_PROGRAM_GATE,
         _PROGRAM_FINISH,
         ('crates/antecedent/src/analysis/transported_mechanism.rs', 'PreparedMechanismComposition', 'finish', '272d2f8eb25b12398537a901b895f38713626993526368c0770721a9e79b9877'),),
        (),
        'computed',
        'Uses the admitted compiled mechanism transport and wraps its unchanged result with its declared bindings.',
    ),
    ('crates/antecedent/src/analysis/transported_mechanism.rs', 'antecedent::analysis::transported_mechanism::TransportedMechanismComposition', 'export'): (
        '3ac8e2c57facbef2b6340b4d21eb9e913cba68f4e07affa2dc47b166a7e02868',
        (_UNIT_BEGIN,
         _UNIT_FINISH,),
        (),
        'computed',
        'Admits the exact transported query and publishes only after its computed result has been sealed.',
    ),
})
