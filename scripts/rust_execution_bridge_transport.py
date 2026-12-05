"""Verify the scoped bridge decision lifecycle against concrete Rust definitions."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


from functools import lru_cache
import re

from rust_execution_kernel_preparation import _module_functions
from rust_execution_temporal_transport import _body, _fingerprint

_SOURCE = "crates/antecedent/src/analysis/bridge_transport_decision.rs"

# Preparation, live admission, private evaluation, and archive verification share
# the same retained compiler plans. Check the concrete delegates as well as the
# public body so a change inside a helper reopens the affected execution audit.
_STAGE_0 = {
    "CompiledBridgeTransportDecision::export":
        "eb68122b660a397f24bdc17ac22a42a24ce5a6414c0160781247f355b695d007",
    "consume_bridge_transport_decision":
        "e2ff40023d25766d8e0b3cf50cdb2f0007f4f49f7d08c436b5e02e37a7d28c88",
    "compile_bridge_transport_decision":
        "45a9afc332d0025e785e2741a7ecd85012894c7942107e6d75773aac9857acd7",
    "CompiledBridgeTransportDecision::execute":
        "66ab0170fa891345700a44960c55ff387eff4b630ca7917f53698bc8a18e4157",
    "CompiledBridgeTransportDecision::evaluate":
        "0657a297419654f7ee3c92f48e0d464a04eca114c8a3a653625ce64ea6b06bbf",
    "CompiledBridgeTransportDecision::export_inside_program":
        "e7a4506d4641578204ba08a3b198401140710b1b0093e98364d37b57a13742ff",
    "BridgeReadout::calibration":
        "1e1a8c518178b25e0a37b6703dc98880ee1837f3fa08e121eab1f5890e783316",
    "bridge_decisions_match":
        "031ee37b93f10c828520c4dfe440644404f37e884f462bc54eed09d5b99c77c3",
    "recompile_bridge_transport_decision":
        "7e1f3670ba46cee4510bce52aa4f49c9e455ee6d8f61f2aef8a945365ddcb28c",
}
_STAGE_1 = {
    "CompiledAssessedBridgeTransportDecision::export":
        "40ffff6180aa904f0d5b398cc61e11d3bce5080352c24a454f097be827d36dd7",
    "consume_assessed_bridge_transport_decision":
        "d97cca3b66fe361e485696d781724fcd6acfc3447a91c5576932990198d94227",
    "compile_assessed_bridge_transport_decision":
        "d10be09d683c3e5f73572c05aca58daf3d817847c33487c04bd908497654b896",
    "CompiledAssessedBridgeTransportDecision::execute":
        "a43066ead962da4a7b7f5fa2721892e2c2077d45f2ae1079e4741e2f9d5f4c7c",
    "CompiledAssessedBridgeTransportDecision::evaluate":
        "d18caf44030bb860ee033766d987ec212cd8bf1e911076d299f00c3457463cda",
    "CompiledAssessedBridgeTransportDecision::admit_inputs":
        "cb2d9cb8451387b5e43afe65e6e1ec17878b1c9de621a5e90f240b9976a50026",
    "CompiledAssessedBridgeTransportDecision::admit_as_input":
        "3a9b3b6475a11d33ba596f09dfdf555ef6cb5795fe32a08435caaaedc48e3eaf",
    "CompiledAssessedBridgeTransportDecision::assemble":
        "b78039af487a967c05946e29deb8475f6d9da9d9f913921ec8065fef3a8063b1",
    "CompiledAssessedBridgeTransportDecision::export_inside_program":
        "f2cb655580f7063329a9c1be4a276ca9a0745990be81ca8ce5c600cba7104155",
    "assessed_decisions_match":
        "18a1ea54b547d700ae1b23f6544b61b4c255836368ef682a3a783d7784bf1692",
    "recompile_assessed_bridge_transport_decision":
        "07c5b41e995f0922253afb1c635cf8d986b380fa84d86c4b43fcd069975403d8",
}
_STAGE_2 = {
    "CompiledAssessedBridgeRobustDecision::export":
        "133c3f86d7315801a64410b22b2b3584a418eb7a194bd157575d3b2df87cb82f",
    "consume_assessed_bridge_robust_decision":
        "b279b2f528242df4b56a25d92802cb9420a51c7242edc5304c5546dd05feb3e8",
    "compile_assessed_bridge_robust_decision":
        "ee4be4bb939be83bf8b6ab3a905e165d6cf2b5482b2842789d4d9c8fbba66159",
    "CompiledAssessedBridgeRobustDecision::execute":
        "b05596635a7facdd305b8b00620cd87571e1d4949b8d315720086ccf8b8db3f4",
    "CompiledAssessedBridgeRobustDecision::evaluate":
        "40e1a24700ce33d4a66653b57af0208503c4575300296d957eb2dd84fe479704",
    "discrepancy_robust_plan":
        "fed67dcebc89e0d750bc2dfa0b3c6619626da18420007840441393fe48b74b99",
}
_STAGE_3 = {
    "CompiledAssessedBridgePosteriorDecision::export":
        "23e1bdec153ca967442a06cb55c663a6e1bee073a68ee40a0940809ef80b3f82",
    "consume_assessed_bridge_posterior_decision":
        "77e1e425ba0dcd58cfcaf6c0d111b9120a17b2e41b3efef5e52e06eee1d22d2e",
    "compile_assessed_bridge_posterior_decision":
        "3bde0b0d79f3c77cb7497693572f39877f24a7ce83b3e299410fe5ad787ceb1a",
    "CompiledAssessedBridgePosteriorDecision::execute":
        "79eb2cab4f7c789dfcac15d55902a301475f7a820cbe24ffc23463e298661e99",
    "CompiledAssessedBridgePosteriorDecision::evaluate":
        "45a40dda3ea324e81cff2a5607ec937711c001461eabcbf0527465d6dd1bac17",
    "CompiledAssessedBridgePosteriorDecision::evaluate_live":
        "c840cd376660bd00d55c83fb198f393b32e74767464d3bf5c20a57095901365d",
    "CompiledAssessedBridgePosteriorDecision::posterior_plan":
        "c85ef2d48b7789f29a9b6f0c5d1a689774dc34022ccd4c2fa2fd85cd346c76dc",
}
_POSTERIOR_CANDIDATE = "5cac2d004798bf4413b260af3c191c00cd2897d6135582a166eba4744ddd1c09"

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
        name == "export" or stage == 3 and name == "calibration_candidate"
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
    if name.startswith("compile_"):
        disposition = "prepared"
        witness = "Retains a separately typed posterior decision and its assessed source"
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
