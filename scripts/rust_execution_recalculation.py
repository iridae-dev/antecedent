"""Compiler-located propagation-chain and recalculation boundaries."""

from __future__ import annotations

import re

from _rust_digest import digest as _digest
from _rust_digest import pin, sha_hex
from _rust_source import lex

_ANALYSIS = "crates/antecedent/src/analysis/"

# A complete checked body pins control flow, literal unit ids and wire checks.
# A changed authority check, alternate success or extra execution owes review.
_REVIEWED = {
    ('recalc_adjusted.rs', 'AdjustedRequest', 'identities'): (
        pin("recalculation.1"), "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_adjusted.rs', 'AdjustedSession', 'plan'): (
        pin("recalculation.2"), "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_adjusted.rs', '', 'execute_adjusted_with_receipt'): (
        pin("recalculation.3"), "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_bayesian.rs', 'BayesianRequest', 'identities'): (
        pin("recalculation.4"), "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_bayesian.rs', 'BayesianSession', 'plan'): (
        pin("recalculation.5"), "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_bayesian.rs', '', 'execute_bayesian_with_receipt'): (
        pin("recalculation.6"), "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_cell.rs', 'CellRequest', 'identities'): (
        pin("recalculation.7"), "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_cell.rs', 'CellSession', 'plan'): (
        pin("recalculation.8"), "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_cell.rs', '', 'execute_cell_with_receipt'): (
        pin("recalculation.9"), "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_design.rs', 'DesignRequest', 'identities'): (
        pin("recalculation.10"), "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_design.rs', 'DesignSession', 'plan'): (
        pin("recalculation.11"), "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_design.rs', '', 'execute_design_with_receipt'): (
        pin("recalculation.12"), "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('recalc_receipt.rs', 'RecalcRequest', 'identities'): (
        pin("recalculation.13"), "prepared",
        "Derives stage identities from the declared request and seed without executing the stages",
    ),
    ('recalc_receipt.rs', 'RecalcSession', 'plan'): (
        pin("recalculation.14"), "prepared",
        "Plans against the retained stage identities without executing the plan",
    ),
    ('recalc_receipt.rs', 'ReceiptRecorder', 'charged_to'): (
        pin("recalculation.15"), "prepared",
        "Creates an empty work recorder and charges use of the shared nuisance cache to the context",
    ),
    ('recalc_receipt.rs', '', 'execute_with_receipt'): (
        pin("recalculation.16"), "computed",
        "Admits the exact recalculation and publishes only after verifying its execution receipt and updating the session",
    ),
    ('propagation_chain.rs', 'ChainAuthority', 'apply'): (
        pin("recalculation.17"), "forwarded",
        "Returns the retained chain or seals all new authority withdrawals together in one producing execution",
    ),
    ('propagation_chain.rs', 'PropagationChain', 'reweight'): (
        pin("recalculation.18"), "forwarded",
        "Compiles and executes the retained chain with exactly the declared reweighting appended",
    ),
    ('propagation_chain.rs', 'PropagationChain', 'seal'): (
        pin("recalculation.19"), "forwarded",
        "Returns the output of the compiled chain's public execution",
    ),
    ('propagation_chain.rs', 'PropagationChain', 'withdraw'): (
        pin("recalculation.20"), "forwarded",
        "Compiles and executes the retained chain with exactly the declared withdrawal appended",
    ),
    ('propagation_chain.rs', '', 'consume_propagation_chain'): (
        pin("recalculation.21"), "consumer",
        "Checks replay admission and verifies the caller's expected declaration and the replayed record",
    ),
    ('propagation_chain.rs', 'PropagationChainPlan', 'execute'): (
        pin("recalculation.22"), "computed",
        "Gates the retained chain and publishes only the verified declaration it executes",
    ),
    ('propagation_chain.rs', 'PropagationChainPlan', 'execute_bound'): (
        pin("recalculation.23"), "computed",
        "Binds the declared table under the gated chain and verifies its unchanged template before publication",
    ),
    ('propagation_chain.rs', 'PropagationChainPlan', 'with_change'): (
        pin("recalculation.24"), "prepared",
        "Appends one change and returns its compiled declaration",
    ),
    ('propagation_chain.rs', '', 'compile_deferred_propagation_chain'): (
        pin("recalculation.25"), "prepared",
        "Retains the checked declaration and the deferred table for execution-time binding",
    ),
    ('propagation_chain.rs', '', 'compile_propagation_chain'): (
        pin("recalculation.26"), "prepared",
        "Rejects unbound deferred tables and lowers the checked chain declaration",
    ),
    ('recalc_dr.rs', 'DrRequest', 'identities'): (
        pin("recalculation.27"), "prepared",
        "Derives stage identities from the input data, estimator, target, utility and seed",
    ),
    ('recalc_dr.rs', 'DrSession', 'export_predictor_result'): (
        pin("recalculation.28"), "consumer",
        "Encodes the current fitted predictor's retained scientific result",
    ),
    ('recalc_dr.rs', 'DrSession', 'export_predictor_result_with_source'): (
        pin("recalculation.29"), "consumer",
        "Binds the complete source to the current predictor result using its producing context",
    ),
    ('recalc_dr.rs', 'DrSession', 'plan'): (
        pin("recalculation.30"), "prepared",
        "Plans invalidation from the requested and previously retained stage identities",
    ),
    ('recalc_dr.rs', 'DrSession', 'predict'): (
        pin("recalculation.31"), "computed",
        "Publishes point predictions for validated coordinates from the retained DR model under its own support gate",
    ),
    ('recalc_dr.rs', '', 'execute_dr_with_receipt'): (
        pin("recalculation.32"), "computed",
        "Gates the DR unit, computes the law from retained scores, and publishes only the verified recomputation receipt",
    ),
    ('recalc_static.rs', 'MzRecalcSession', 'export_result'): (
        pin("recalculation.33"), "consumer",
        "Encodes the current retained multi-source result with its named variables and producing context",
    ),
    ('recalc_static.rs', 'MzRecalcSession', 'plan'): (
        pin("recalculation.34"), "prepared",
        "Plans static multi-source recalculation against previous identities and the declared boundary",
    ),
    ('recalc_static.rs', 'StaticResponseSession', 'export_result'): (
        pin("recalculation.35"), "consumer",
        "Encodes the retained response and producing context under its current contract",
    ),
    ('recalc_static.rs', 'StaticResponseSession', 'plan'): (
        pin("recalculation.36"), "prepared",
        "Plans static response recalculation against previous identities and the declared boundary",
    ),
    ('recalc_static.rs', '', 'execute_mz_with_receipt'): (
        pin("recalculation.37"), "computed",
        "Gates the static response unit and publishes the multi-source estimate only after verifying the recomputation receipt",
    ),
    ('recalc_static.rs', '', 'execute_static_response_with_receipt'): (
        pin("recalculation.38"), "computed",
        "Gates the static response unit and publishes the selected means only after verifying the recomputation receipt",
    ),
    ('recalc_temporal.rs', 'TemporalSession', 'candidate_interval_internal'): (
        pin("recalculation.39"), "computed",
        "Returns the internal unmeasured candidate computed from the retained source and producing seed",
    ),
    ('recalc_temporal.rs', 'TemporalSession', 'plan'): (
        pin("recalculation.40"), "prepared",
        "Plans invalidation for the checked temporal request without constructing a live fit",
    ),
    ('recalc_temporal.rs', '', 'consume_temporal_recalc_artifact'): (
        pin("recalculation.41"), "consumer",
        "Checks support and the producing seed, rebuilds the source, and compares the retained proof and reports",
    ),
    ('recalc_temporal.rs', '', 'execute_temporal_with_receipt'): (
        pin("recalculation.42"), "computed",
        "Gates the temporal recalculation unit and publishes the completed source-backed result and receipt",
    ),
    ('recalc_temporal.rs', '', 'temporal_request_identities'): (
        pin("recalculation.43"), "prepared",
        "Derives the stage identities for the graph, histories, target sequence, utility and producing seed",
    ),
    ('recalc_temporal_measured.rs', 'CheckedMeasuredTemporal', 'consume_with_limits'): (
        pin("recalculation.44"), "consumer",
        "Checks the retained expectation and permitted encoding, then verifies source and full interval replay",
    ),
    ('recalc_temporal_measured.rs', 'CheckedMeasuredTemporal', 'produce'): (
        pin("recalculation.45"), "forwarded",
        "Delegates exact checked temporal interval production with the default source byte limits",
    ),
    ('recalc_temporal_measured.rs', 'CheckedMeasuredTemporal', 'produce_with_limits'): (
        pin("recalculation.46"), "computed",
        "Gates the temporal unit and publishes the interval envelope after native reconstruction and original-scope calibration lookup",
    ),
}

_CHAIN = "propagation_chain.rs"
_TEMPORAL = "recalc_temporal.rs"
_MEASURED = "recalc_temporal_measured.rs"

# Check private helpers that distinguish preparation from execution and a
# consumer from a publisher. Their separate bodies do not have rustdoc spans.
_CHAIN_GATE = (_CHAIN, "", "gate_chain", pin("recalculation.chain.gate_chain"))
_CHAIN_REPLAY = (_CHAIN, "", "gate_chain_consume", pin("recalculation.chain.gate_chain_consume"))
_CHAIN_EXECUTE = (
    _CHAIN, "PropagationChainPlan", "execute_within_program", pin("recalculation.chain.PropagationChainPlan.execute_within_program"),
)
_CHAIN_PREPARE = (
    (_CHAIN, "", "compile_propagation_chain", pin("recalculation.chain.compile_propagation_chain")),
    (_CHAIN, "", "require_bound_chain", pin("recalculation.chain.require_bound_chain")),
    (_CHAIN, "", "reject_chain_builder_reentry", pin("recalculation.chain.reject_chain_builder_reentry")),
    (_CHAIN, "", "compile_chain", pin("recalculation.chain.compile_chain")),
)
_CHAIN_CHANGE = (_CHAIN, "PropagationChain", "changed", pin("recalculation.chain.PropagationChain.changed"))
_RECALC_GATE = ("recalc_receipt.rs", "", "begin_recalc_publication", pin("recalculation.recalc_receipt.rs.begin_recalc_publication"))
_DR_RETARGET = ("prepared/retarget.rs", "PreparedStudy", "retarget_retained", pin("recalculation.retarget.rs.PreparedStudy.retarget_retained"))
_TEMPORAL_EXECUTE = (_TEMPORAL, "", "execute_temporal", pin("recalculation.temporal.execute_temporal"))
_TEMPORAL_CANDIDATE = (
    _TEMPORAL, "TemporalSession", "candidate_interval_replay", pin("recalculation.temporal.TemporalSession.candidate_interval_replay"),
)
_TEMPORAL_MEASURED = (
    _MEASURED, "CheckedMeasuredTemporal", "produce_with_wire_status", pin("recalculation.measured.CheckedMeasuredTemporal.produce_with_wire_status"),
)
_DR_PLAN = ("recalc_dr.rs", "DrSession", "plan_ids", pin("recalculation.recalc_dr.rs.DrSession.plan_ids"))

_CORE_PLAN = (
    ('crates/antecedent-core/src/recalc.rs', 'RecalcPlan', 'plan', pin("recalculation.recalc.rs.RecalcPlan.plan")),
    ('crates/antecedent-core/src/recalc.rs', 'RecalcPlan', 'plan_with_rule', pin("recalculation.recalc.rs.RecalcPlan.plan_with_rule")),
)
_NATIVE_PLANS = {
    ('recalc_adjusted.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_adjusted.rs', 'AdjustedRequest', 'identities', pin("recalculation.recalc_adjusted.rs.AdjustedRequest.identities")),
        ('recalc_adjusted.rs', 'AdjustedRequest', 'support', pin("recalculation.recalc_adjusted.rs.AdjustedRequest.support")),
        ('recalc_adjusted.rs', 'AdjustedRequest', 'validate', pin("recalculation.recalc_adjusted.rs.AdjustedRequest.validate")),
    ),
    ('recalc_adjusted.rs', 'execute_adjusted_with_receipt'): (_RECALC_GATE,),
    ('recalc_bayesian.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_bayesian.rs', 'BayesianRequest', 'identities', pin("recalculation.recalc_bayesian.rs.BayesianRequest.identities")),
        ('recalc_bayesian.rs', '', 'bayesian_plan', pin("recalculation.recalc_bayesian.rs.bayesian_plan")),
        ('recalc_bayesian.rs', 'BayesianRequest', 'validate', pin("recalculation.recalc_bayesian.rs.BayesianRequest.validate")),
    ),
    ('recalc_bayesian.rs', 'execute_bayesian_with_receipt'): (_RECALC_GATE,),
    ('recalc_cell.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_cell.rs', 'CellRequest', 'identities', pin("recalculation.recalc_cell.rs.CellRequest.identities")),
    ),
    ('recalc_cell.rs', 'execute_cell_with_receipt'): (_RECALC_GATE,),
    ('recalc_design.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_design.rs', 'DesignRequest', 'identities', pin("recalculation.recalc_design.rs.DesignRequest.identities")),
    ),
    ('recalc_design.rs', 'execute_design_with_receipt'): (_RECALC_GATE,),
    ('recalc_receipt.rs', "plan"): (
        *_CORE_PLAN,
        ('recalc_receipt.rs', 'RecalcRequest', 'identities', pin("recalculation.recalc_receipt.rs.RecalcRequest.identities")),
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
    return _digest(helper) == expected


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
        digest = sha_hex(measured.kept[start + 1:end])
        if digest != expected or not all(
            _verifies_helper(root, *helper) for helper in _REQUIRES.get((relative, fn.name), ())
        ):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=source, disposition=disposition, witness=witness)
