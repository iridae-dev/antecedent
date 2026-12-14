"""Verify the scoped bridge decision lifecycle against concrete Rust definitions."""


import re
from functools import lru_cache

import _paths  # noqa: F401
from _rust_digest import pin
from rust_execution_kernel_preparation import _module_functions
from rust_execution_temporal_transport import _body, _fingerprint

_SOURCE = "crates/antecedent/src/analysis/bridge_transport_decision.rs"

# Preparation, live admission, private evaluation, and archive verification share
# the same retained compiler plans. Check the concrete delegates as well as the
# public body so a change inside a helper reopens the affected execution audit.
_STAGE_0 = {
    "CompiledBridgeTransportDecision::compile":
        pin("bridge_transport.CompiledBridgeTransportDecision::compile"),
    "CompiledBridgeTransportDecision::export":
        pin("bridge_transport.CompiledBridgeTransportDecision::export"),
    "consume_bridge_transport_decision":
        pin("bridge_transport.consume_bridge_transport_decision"),
    "compile_bridge_transport_decision":
        pin("bridge_transport.compile_bridge_transport_decision"),
    "CompiledBridgeTransportDecision::execute":
        pin("bridge_transport.CompiledBridgeTransportDecision::execute"),
    "CompiledBridgeTransportDecision::evaluate":
        pin("bridge_transport.CompiledBridgeTransportDecision::evaluate"),
    "CompiledBridgeTransportDecision::export_inside_program":
        pin("bridge_transport.CompiledBridgeTransportDecision::export_inside_program"),
    "BridgeReadout::calibration":
        pin("bridge_transport.BridgeReadout::calibration"),
    "bridge_decisions_match":
        pin("bridge_transport.bridge_decisions_match"),
    "recompile_bridge_transport_decision":
        pin("bridge_transport.recompile_bridge_transport_decision"),
}
_STAGE_1 = {
    "CompiledAssessedBridgeTransportDecision::compile":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::compile"),
    "CompiledAssessedBridgeTransportDecision::export":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::export"),
    "consume_assessed_bridge_transport_decision":
        pin("bridge_transport.consume_assessed_bridge_transport_decision"),
    "compile_assessed_bridge_transport_decision":
        pin("bridge_transport.compile_assessed_bridge_transport_decision"),
    "CompiledAssessedBridgeTransportDecision::execute":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::execute"),
    "CompiledAssessedBridgeTransportDecision::evaluate":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::evaluate"),
    "CompiledAssessedBridgeTransportDecision::admit_inputs":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::admit_inputs"),
    "CompiledAssessedBridgeTransportDecision::admit_as_input":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::admit_as_input"),
    "CompiledAssessedBridgeTransportDecision::assemble":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::assemble"),
    "CompiledAssessedBridgeTransportDecision::export_inside_program":
        pin("bridge_transport.CompiledAssessedBridgeTransportDecision::export_inside_program"),
    "assessed_decisions_match":
        pin("bridge_transport.assessed_decisions_match"),
    "recompile_assessed_bridge_transport_decision":
        pin("bridge_transport.recompile_assessed_bridge_transport_decision"),
}
_STAGE_2 = {
    "CompiledAssessedBridgeRobustDecision::compile":
        pin("bridge_transport.CompiledAssessedBridgeRobustDecision::compile"),
    "CompiledAssessedBridgeRobustDecision::export":
        pin("bridge_transport.CompiledAssessedBridgeRobustDecision::export"),
    "consume_assessed_bridge_robust_decision":
        pin("bridge_transport.consume_assessed_bridge_robust_decision"),
    "compile_assessed_bridge_robust_decision":
        pin("bridge_transport.compile_assessed_bridge_robust_decision"),
    "CompiledAssessedBridgeRobustDecision::execute":
        pin("bridge_transport.CompiledAssessedBridgeRobustDecision::execute"),
    "CompiledAssessedBridgeRobustDecision::evaluate":
        pin("bridge_transport.CompiledAssessedBridgeRobustDecision::evaluate"),
    "discrepancy_robust_plan":
        pin("bridge_transport.discrepancy_robust_plan"),
}
_STAGE_3 = {
    "CompiledAssessedBridgePosteriorDecision::compile":
        pin("bridge_transport.CompiledAssessedBridgePosteriorDecision::compile"),
    "CompiledAssessedBridgePosteriorDecision::export":
        pin("bridge_transport.CompiledAssessedBridgePosteriorDecision::export"),
    "consume_assessed_bridge_posterior_decision":
        pin("bridge_transport.consume_assessed_bridge_posterior_decision"),
    "compile_assessed_bridge_posterior_decision":
        pin("bridge_transport.compile_assessed_bridge_posterior_decision"),
    "CompiledAssessedBridgePosteriorDecision::execute":
        pin("bridge_transport.CompiledAssessedBridgePosteriorDecision::execute"),
    "CompiledAssessedBridgePosteriorDecision::evaluate":
        pin("bridge_transport.CompiledAssessedBridgePosteriorDecision::evaluate"),
    "CompiledAssessedBridgePosteriorDecision::evaluate_live":
        pin("bridge_transport.CompiledAssessedBridgePosteriorDecision::evaluate_live"),
    "CompiledAssessedBridgePosteriorDecision::posterior_plan":
        pin("bridge_transport.CompiledAssessedBridgePosteriorDecision::posterior_plan"),
}
_POSTERIOR_CANDIDATE = pin("bridge_transport.34")

_STAGES = (_STAGE_0, _STAGE_1, _STAGE_2, _STAGE_3)
_STANDALONE = {
    "consume_bridge_transport_decision": 0,
    "consume_assessed_bridge_transport_decision": 1,
    "consume_assessed_bridge_robust_decision": 2,
    "consume_assessed_bridge_posterior_decision": 3,
    "compile_assessed_bridge_posterior_decision": 3,
}
_OWNERS = {
    "CompiledBridgeTransportDecision": 0,
    "CompiledAssessedBridgeTransportDecision": 1,
    "CompiledAssessedBridgeRobustDecision": 2,
    "CompiledAssessedBridgePosteriorDecision": 3,
}


@lru_cache(maxsize=4)
def _methods(root, text):
    return _module_functions(root, _SOURCE, text)


def classify_bridge_transport(root, fn, definition, body):
    if definition.source != _SOURCE:
        return None
    owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
    name = fn.name
    if not owner and (stage := _STANDALONE.get(name)) is not None:
        key = name
    elif (stage := _OWNERS.get(owner)) is not None and (
        name in {"compile", "export"} or stage == 3 and name == "calibration_candidate"
    ):
        key = f"{owner}::{name}"
    else:
        return None

    group = _STAGES[stage]
    expected = _POSTERIOR_CANDIDATE if name == "calibration_candidate" else group[key]
    if not body or _fingerprint(body) != expected:
        return None
    methods, syntax = _methods(root, (root / _SOURCE).read_text(encoding="utf-8"))
    if not all(
        re.search(
            rf"impl CompiledProgramHandle for {kind}\s*\{{\s*"
            r"fn program\(&self\) -> &Arc<LoweredProgram>\s*\{\s*&self.lowered\s*\}\s*\}",
            syntax,
        )
        for kind, number in _OWNERS.items() if number == stage or number < min(stage, 2)
    ):
        return None
    prerequisites = (*_STAGES[:min(stage, 2)], group) if stage else (group,)
    if any(_fingerprint(_body(methods, method)) != digest
           for checks in prerequisites for method, digest in checks.items()):
        return None
    if name == "compile" or name.startswith("compile_"):
        disposition = "prepared"
        witness = "Lowers the matching bridge and decision contract before evaluating either"
    elif name == "calibration_candidate":
        disposition = "computed"
        witness = "Publishes the exact posterior decision after constructing its calibration coordinate"
    elif name == "export":
        disposition = "consumer"
        witness = "Seals the matching retained bridge program and independently reproduced numerical children"
    else:
        disposition = "consumer"
        witness = "Replays the bridge under its independently held program identity without live publication"
    return dict(source=_SOURCE, disposition=disposition, witness=witness)
