"""Compiler-located propagation-chain and recalculation boundaries."""

from __future__ import annotations

from hashlib import sha256
import re

from _rust_source import lex


_ANALYSIS = "crates/antecedent/src/analysis/"

# A complete checked body pins control flow, literal unit ids and wire checks.
# A changed authority check, alternate success or extra execution owes review.
_REVIEWED = {
    ('recalc_adjusted.rs', 'AdjustedRequest', 'identities'): (
        "3792e3d9e60b9a57f2b248d8aaec82037bedd39febeda40ad6bbe367f6ac4038", "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_adjusted.rs', 'AdjustedSession', 'plan'): (
        "15f1084856f5591b41e8032277aa5f9f28f89b5c6b668c34296c9a5869ceb34b", "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_adjusted.rs', '', 'execute_adjusted_with_receipt'): (
        "70fc4a6fc66ef869e748a3822f06497f3f8026eb9a4debb780aa7cc7efd8e5b3", "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_bayesian.rs', 'BayesianRequest', 'identities'): (
        "206fbf9d436caaac65e3888e035988e9407d4346fc891de5eb9c63b32b626816", "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_bayesian.rs', 'BayesianSession', 'plan'): (
        "cf6d4009bf8fbefe8d5f2f750d0ef06fe25aa47954d3ed0b4ddf6a0e723d87a4", "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_bayesian.rs', '', 'execute_bayesian_with_receipt'): (
        "c1348823972e40f43fc0b3e39f9a2408437aaccb6a4a5ea3b56ec35199de5342", "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_cell.rs', 'CellRequest', 'identities'): (
        "2f8423da2a4724c0a4554cc4238abe6f432ec59848a3617f7e14b978dd4e1271", "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_cell.rs', 'CellSession', 'plan'): (
        "b1aabb507614d5c7f2064a544f334bb81c16ce80b461c6b35c08d363badcdeb1", "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_cell.rs', '', 'execute_cell_with_receipt'): (
        "1262aa2696802957d17ebc3d3d70d82f30cf14eba17aaec49d1f09d7f30775f4", "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_design.rs', 'DesignRequest', 'identities'): (
        "a54da0d3c9d5f28d8e4c264c1dac656a938b1cc315083518e8b985ab71ef3cb4", "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_design.rs', 'DesignSession', 'plan'): (
        "3346af86c4db6530b03948436cc3b3e2efa4af97ecc0b3e49e3338b84de18afa", "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_design.rs', '', 'execute_design_with_receipt'): (
        "74f3745486d66bf4cd34d26713d4a21b531668140d9b7f2cdf1291998fab0707", "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_receipt.rs', 'RecalcRequest', 'identities'): (
        "aa8c6790b607ea6e2dd72ee500164fcaa7e2efec014d9b4565f3f18ac570541d", "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_receipt.rs', 'RecalcSession', 'plan'): (
        "403715b7a9439b658c42f3f5cab668938cd8c2589a7fe6ec15a21cef75acd8c9", "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_receipt.rs', 'ReceiptRecorder', 'charged_to'): (
        "5ecf1f24e2c6b1d9d43e2721eaae1f6f484a8dbc02f4911b96274f4af19d304f", "prepared",
        "Creates an empty work recorder and charges use of the shared nuisance cache to the context",
    ),
    ('recalc_receipt.rs', '', 'execute_with_receipt'): (
        "6f1e03b1ebf090c07155a7347f88219f493bcb06b4a4cc2bccaeb745e19f805b", "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('propagation_chain.rs', 'ChainAuthority', 'apply'): (
        "c948c89a230aedac12bf73b128a153d9bd5153b8380eb278c51a604fe6b99d38", "forwarded",
        "Returns the retained chain or seals all new authority withdrawals together in one producing execution",
    ),
    ('propagation_chain.rs', 'PropagationChain', 'reweight'): (
        "046f2a7b32e5d34b44481658193d10f7ce5753cac0ff86569ad10e383bca1b1b", "forwarded",
        "Compiles and executes the retained chain with exactly the declared reweighting appended",
    ),
    ('propagation_chain.rs', 'PropagationChain', 'seal'): (
        "6e9f8bdaa88548460bb98d6c77895ffae7bcc8215a68592b322f0698dd29e762", "forwarded",
        "Returns the output of the compiled chain's public execution",
    ),
    ('propagation_chain.rs', 'PropagationChain', 'withdraw'): (
        "97fa76e5d2183368d107e27c91c7ef900bbf24b09a39268fdb3cc69421c7de05", "forwarded",
        "Compiles and executes the retained chain with exactly the declared withdrawal appended",
    ),
    ('propagation_chain.rs', '', 'consume_propagation_chain'): (
        "2a2d9a73aa11bd5cc751a3b4411e6c0dbb632830cea942396c454eb93ae9cc29", "consumer",
        "Checks replay admission and verifies the caller's expected declaration and the replayed record",
    ),
    ('propagation_chain.rs', 'PropagationChainPlan', 'execute'): (
        "f9f1bdef9c71bbfe03a4e763a520002e4c20d9527551e00babf0ba74fcd75090", "computed",
        "Gates the retained chain and publishes only the verified declaration it executes",
    ),
    ('propagation_chain.rs', 'PropagationChainPlan', 'execute_bound'): (
        "fa5edec93f5e836b2c83ecc854805ee77f93ac7fe9e596f2e9aa02054b137a1f", "computed",
        "Binds the declared table under the gated chain and verifies its unchanged template before publication",
    ),
    ('propagation_chain.rs', 'PropagationChainPlan', 'with_change'): (
        "8e1c36388aaf8e379a7d6eecf6f56340006ef57d336a96a2c75eb4a3ccb16ea4", "prepared",
        "Appends one change and returns its compiled declaration",
    ),
    ('propagation_chain.rs', '', 'compile_deferred_propagation_chain'): (
        "955cb02129d2cb1e51def0e799aa76df41f72241974f3ecd9dea7e00f5468605", "prepared",
        "Retains the checked declaration and the deferred table for execution-time binding",
    ),
    ('propagation_chain.rs', '', 'compile_propagation_chain'): (
        "4b357b808e75eb9ed66f7c96f6137e31e3c76a7ebc58d088866d119c5dd6642a", "prepared",
        "Rejects unbound deferred tables and lowers the checked chain declaration",
    ),
    ('recalc_dr.rs', 'DrRequest', 'identities'): (
        "4857fc0ae762956a181424f175170a9ff16fe199a29c63394889570fece86300", "prepared",
        "Derives stage identities from the input data, estimator, target, utility and seed",
    ),
    ('recalc_dr.rs', 'DrSession', 'export_predictor_result'): (
        "b683164948949f3ebfedb0414f434f09b4a78f15fac00a3e590293a3d4df8e12", "consumer",
        "Encodes the current fitted predictor's retained scientific result",
    ),
    ('recalc_dr.rs', 'DrSession', 'export_predictor_result_with_source'): (
        "e927414773c59b0a3968d2246315481ab911df5570efa735e7550f6f19d64d0b", "consumer",
        "Binds the complete source to the current predictor result using its producing context",
    ),
    ('recalc_dr.rs', 'DrSession', 'plan'): (
        "131051c38a2cbd547837b603662b72446f540f53cc0bd1e1feeb7a2080c9b674", "prepared",
        "Plans invalidation from the requested and previously retained stage identities",
    ),
    ('recalc_dr.rs', 'DrSession', 'predict'): (
        "f32651ad551876792ee28dd456775b5b3ad346c8d271d26e22f828bcc8d3977a", "computed",
        "Publishes point predictions for validated coordinates from the retained DR model under its own support gate",
    ),
    ('recalc_dr.rs', '', 'execute_dr_with_receipt'): (
        "5c6cf4dff420cf3fdd290594518c4311fdaac972659064b03f7840e1fd53cfef", "computed",
        "Gates the DR unit, computes the law from retained scores, and publishes only the verified recomputation receipt",
    ),
    ('recalc_static.rs', 'MzRecalcSession', 'export_result'): (
        "e03a40036f0f35eaa6cd06deba7ef419803c5a0116163e09c9963103ff8237d1", "consumer",
        "Encodes the current retained multi-source result with its named variables and producing context",
    ),
    ('recalc_static.rs', 'MzRecalcSession', 'plan'): (
        "60877d992c12f5b7c66ae8b7b142fc2baa6de41d3e6213b6c0d0b97da02109ec", "prepared",
        "Plans static multi-source recalculation against previous identities and the declared boundary",
    ),
    ('recalc_static.rs', 'StaticResponseSession', 'export_result'): (
        "b938343eccfaa72a1615723aed87ddf12193efdb76af283f8a9fe8715b437b11", "consumer",
        "Encodes the retained response and producing context under its current contract",
    ),
    ('recalc_static.rs', 'StaticResponseSession', 'plan'): (
        "60877d992c12f5b7c66ae8b7b142fc2baa6de41d3e6213b6c0d0b97da02109ec", "prepared",
        "Plans static response recalculation against previous identities and the declared boundary",
    ),
    ('recalc_static.rs', '', 'execute_mz_with_receipt'): (
        "fcfd18513c7a68ceb307377101d34ff8f73004dcc9a2b9f8f43103d1850bfd91", "computed",
        "Gates the static response unit and publishes the multi-source estimate only after verifying the recomputation receipt",
    ),
    ('recalc_static.rs', '', 'execute_static_response_with_receipt'): (
        "ab643b9110a6f105463f1ff47c60cc7f28e70c600259eed67423f3859b9ac39e", "computed",
        "Gates the static response unit and publishes the selected means only after verifying the recomputation receipt",
    ),
    ('recalc_temporal.rs', 'TemporalSession', 'candidate_interval_internal'): (
        "5c5b33c1f034dc8d7cb6d82e3770ce66c66fc23b5d1ce3326f88b6e0b6e4581a", "computed",
        "Returns the internal unmeasured candidate computed from the retained source and producing seed",
    ),
    ('recalc_temporal.rs', 'TemporalSession', 'plan'): (
        "c36e89b90b1125c4cb93256ab0a3f5d184d03be4dc3babd85afb935f7954761a", "prepared",
        "Plans invalidation for the checked temporal request without constructing a live fit",
    ),
    ('recalc_temporal.rs', '', 'consume_temporal_recalc_artifact'): (
        "fe9fa4be2ae15e1e0f07de9ff637149f4e2267baa65cd6cf7e69f3fd0f5179cd", "consumer",
        "Checks support and the producing seed, rebuilds the source, and compares the retained proof and reports",
    ),
    ('recalc_temporal.rs', '', 'execute_temporal_with_receipt'): (
        "daca478c9018efb56eca40e4d16ab684c2508fb814af5490fdb7323805edef69", "computed",
        "Gates the temporal recalculation unit and publishes the completed source-backed result and receipt",
    ),
    ('recalc_temporal.rs', '', 'temporal_request_identities'): (
        "83b82d92266f58c083c9fcaac6954761128d1641c6e53188717876019ad4a24d", "prepared",
        "Derives the stage identities for the graph, histories, target sequence, utility and producing seed",
    ),
    ('recalc_temporal_measured.rs', 'CheckedMeasuredTemporal', 'consume_with_limits'): (
        "59b2db7e725a8d47919bda393d3f7dc4d81c6677aa596bfceff56d0baac910f2", "consumer",
        "Checks the retained expectation and permitted encoding, then verifies source and full interval replay",
    ),
    ('recalc_temporal_measured.rs', 'CheckedMeasuredTemporal', 'produce'): (
        "d0fe4b24cf58fa2babdf4a4f9ad86b9ed2ec7733e93ebec4e2492fd966f910ca", "forwarded",
        "Delegates exact checked temporal interval production with the default source byte limits",
    ),
    ('recalc_temporal_measured.rs', 'CheckedMeasuredTemporal', 'produce_with_limits'): (
        "9b39965be0bffaf3e455832792323c01826ff3b892c0b5bbf19d1750807f6a55", "computed",
        "Gates the temporal unit and publishes the interval envelope after native reconstruction and original-scope calibration lookup",
    ),
}

_CHAIN = "propagation_chain.rs"
_TEMPORAL = "recalc_temporal.rs"
_MEASURED = "recalc_temporal_measured.rs"

# Check private helpers that distinguish preparation from execution and a
# consumer from a publisher. Their separate bodies do not have rustdoc spans.
_CHAIN_GATE = (_CHAIN, "", "gate_chain", "d94ac093395040430f4d0c65d5529f688f2e53935fad12a8746bb1568031b29b")
_CHAIN_REPLAY = (_CHAIN, "", "gate_chain_consume", "5bf18820623335c0f2117ffcf2dc30ef90e70c9cf0a7b6e5b823045efe5f2b99")
_CHAIN_EXECUTE = (
    _CHAIN, "PropagationChainPlan", "execute_within_program", "888010317621c7435c9bc7ae2d0d5aad8008afe95ac2ac3a0d2c48c0945fab79",
)
_CHAIN_PREPARE = (
    (_CHAIN, "", "compile_propagation_chain", "ac7f282dd7d7c3b50de3a1d1204e98f18179a9f036d6467475d401006d32dbc9"),
    (_CHAIN, "", "require_bound_chain", "08cd6f6b1d27ecc7324a4bcff6f0a6d54ee4035524cd95fab4da9d747ce0cefc"),
    (_CHAIN, "", "reject_chain_builder_reentry", "c4dcdde0727dd645269c83c76fcd3ebcb28953b17545fb040e6589fe149d1941"),
    (_CHAIN, "", "compile_chain", "ec4009c8b5e4e164d0d8049e65ad8f774088e206bc798bc08f441d29c5c50c81"),
)
_CHAIN_CHANGE = (_CHAIN, "PropagationChain", "changed", "30b2e7ed9e10c1961ca23d7e9d8f2c38d9ec901a0abb4f8acd21ca7f0d9c2d5e")
_RECALC_GATE = ("recalc_receipt.rs", "", "begin_recalc_publication", "0c789eb533450a16da7a226f63b823b9813fda1e9899b71ddfbe4d345bf7459e")
_DR_RETARGET = ("prepared/retarget.rs", "PreparedStudy", "retarget_retained", "de2fff32f1a011bdfbeb961d5527082ff599bbddeb4dc8cf4a2973a45f604957")
_TEMPORAL_EXECUTE = (_TEMPORAL, "", "execute_temporal", "bfe0baa9b0b6784b01c916c1d294f0c61265bb0286ae290ef22ec22e48a8b7ec")
_TEMPORAL_CANDIDATE = (
    _TEMPORAL, "TemporalSession", "candidate_interval_replay", "39af24326f288ed703e58dc5d29ab2125b5457054dadc00f28fb302d50a78231",
)
_TEMPORAL_MEASURED = (
    _MEASURED, "CheckedMeasuredTemporal", "produce_with_wire_status", "1fcde55e881a93da76346818fa6ce0f0c3b8fa258dbcebccfaee9be1034ea862",
)
_DR_PLAN = ("recalc_dr.rs", "DrSession", "plan_ids", "19c58f1dde7882b94d1e5ac88b0292a9bc5104ce477db84f0b0795aec8d53c02")

_CORE_PLAN = (
    ('crates/antecedent-core/src/recalc.rs', 'RecalcPlan', 'plan', '4705c1464679602e62d4611d385a3017a291d91dd37fe6257d09c866a840ee28'),
    ('crates/antecedent-core/src/recalc.rs', 'RecalcPlan', 'plan_with_rule', '6b322095fd58ff06241e309ab6fb2cdf9666836432c47dadc4cf70b8a2648e3c'),
)
_NATIVE_PLANS = {
    ('recalc_adjusted.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_adjusted.rs', 'AdjustedRequest', 'identities', '933d32d668a61ca6542cc50ee124a6083baa9b91feda6082a4134e698e644d82'),
        ('recalc_adjusted.rs', 'AdjustedRequest', 'support', 'cb79b37ce385be438bdf5a3725b578952bb8175fd4b7cc8e7b49bc5ebc52bab3'),
        ('recalc_adjusted.rs', 'AdjustedRequest', 'validate', 'e15c890a8f0555f0c98b0c5b812d1406fd278ffe45792d9245ff6af8eefee718'),
    ),
    ('recalc_adjusted.rs', 'execute_adjusted_with_receipt'): (_RECALC_GATE,),
    ('recalc_bayesian.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_bayesian.rs', 'BayesianRequest', 'identities', '8299ff62d6ee782e963ef9cdf78a372f7334bf3cddd8055aba95fcda788f6f04'),
        ('recalc_bayesian.rs', '', 'bayesian_plan', 'bb53680773ea044c0e3fc43c55b20f59a62046968415e99cf7b32ce8b1bc0b27'),
        ('recalc_bayesian.rs', 'BayesianRequest', 'validate', '435ef033a35f09e7051782e17ab489e39c1a4a6d0fea78b63944c7a2536b596b'),
    ),
    ('recalc_bayesian.rs', 'execute_bayesian_with_receipt'): (_RECALC_GATE,),
    ('recalc_cell.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_cell.rs', 'CellRequest', 'identities', '637cc7a772c57c7a90cf70193edb7d0fa7eaabb436f33414ccc73f39dce2cf02'),
    ),
    ('recalc_cell.rs', 'execute_cell_with_receipt'): (_RECALC_GATE,),
    ('recalc_design.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_design.rs', 'DesignRequest', 'identities', 'f1f631f056459a52160e74264fa9405082821d39780035602c74410b429f368f'),
    ),
    ('recalc_design.rs', 'execute_design_with_receipt'): (_RECALC_GATE,),
    ('recalc_receipt.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_receipt.rs', 'RecalcRequest', 'identities', 'da5d0c39c4a0e670245bbb4fb4b875397fad31f15b688a59e7e1770ce4d565f1'),
    ),
    ('recalc_receipt.rs', 'execute_with_receipt'): (_RECALC_GATE,),
}

_REQUIRES = {
    **_NATIVE_PLANS,
    (_CHAIN, "apply"): (*_CHAIN_PREPARE, _CHAIN_GATE, _CHAIN_EXECUTE),
    (_CHAIN, "reweight"): (_CHAIN_CHANGE, *_CHAIN_PREPARE, _CHAIN_GATE, _CHAIN_EXECUTE),
    (_CHAIN, "withdraw"): (_CHAIN_CHANGE, *_CHAIN_PREPARE, _CHAIN_GATE, _CHAIN_EXECUTE),
    (_CHAIN, "seal"): (*_CHAIN_PREPARE, _CHAIN_GATE, _CHAIN_EXECUTE),
    (_CHAIN, "with_change"): _CHAIN_PREPARE,
    (_CHAIN, "compile_propagation_chain"): _CHAIN_PREPARE,
    (_CHAIN, "compile_deferred_propagation_chain"): _CHAIN_PREPARE,
    (_CHAIN, "consume_propagation_chain"): (_CHAIN_REPLAY,),
    (_CHAIN, "execute_bound"): (_CHAIN_GATE,),
    (_CHAIN, "execute"): (_CHAIN_GATE, _CHAIN_EXECUTE),
    ("recalc_dr.rs", "plan"): (_DR_PLAN,),
    ("recalc_dr.rs", "predict"): (_RECALC_GATE,),
    ("recalc_dr.rs", "execute_dr_with_receipt"): (_RECALC_GATE, _DR_RETARGET),
    ("recalc_static.rs", "execute_mz_with_receipt"): (_RECALC_GATE,),
    ("recalc_static.rs", "execute_static_response_with_receipt"): (_RECALC_GATE,),
    (_TEMPORAL, "execute_temporal_with_receipt"): (_RECALC_GATE, _TEMPORAL_EXECUTE),
    (_TEMPORAL, "consume_temporal_recalc_artifact"): (_RECALC_GATE, _TEMPORAL_EXECUTE),
    (_TEMPORAL, "candidate_interval_internal"): (_TEMPORAL_CANDIDATE,),
    (_MEASURED, "produce"): (_RECALC_GATE, _TEMPORAL_MEASURED, _TEMPORAL_CANDIDATE),
    (_MEASURED, "produce_with_limits"): (_RECALC_GATE, _TEMPORAL_MEASURED, _TEMPORAL_CANDIDATE),
    (_MEASURED, "consume_with_limits"): (_TEMPORAL_EXECUTE, _TEMPORAL_MEASURED, _TEMPORAL_CANDIDATE),
}


def _verifies_helper(root, source, owner, name, expected) -> bool:
    from rust_execution_joint_panel import _compact, _free_item, _typed_item

    path = source if source.startswith("crates/") else _ANALYSIS + source
    helper = _typed_item(root, path, name, owner) if owner else _free_item(root, path, name)
    return sha256(_compact(helper).encode()).hexdigest() == expected


def classify_recalculation(root, fn, definition, body: str) -> dict | None:
    source = definition.source
    relative = source.removeprefix(_ANALYSIS)
    if relative == source:
        return None
    owner = re.sub(r"(?:\w+::)+", "", fn.impl_owner or "")
    review = _REVIEWED.get((relative, owner, fn.name))
    if not review or (fn.name == "candidate_interval_internal" and not fn.hidden):
        return None
    expected, disposition, witness = review
    try:
        measured = lex(definition.text(root))
        syntax = measured.kept_skeleton
        start, end = syntax.find("{"), syntax.rfind("}")
        if not body or not 0 <= start < end or syntax[end + 1:].strip():
            return None
        digest = sha256(measured.kept[start + 1:end].encode()).hexdigest()
        if digest != expected or not all(
            _verifies_helper(root, *helper) for helper in _REQUIRES.get((relative, fn.name), ())
        ):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=source, disposition=disposition, witness=witness)
