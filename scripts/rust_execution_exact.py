"""Verify exact-law preparation, publication and immutable artifact replay."""
from __future__ import annotations

import re

from _rust_digest import digest as _digest
from _rust_digest import pin
from rust_execution_joint_panel import _typed_item
from rust_execution_kernel_artifacts import _compact
from test_evidence import mask_rust, rust_items

_SOURCE = "crates/antecedent/src/analysis/exact.rs"
_OWNER = "antecedent::PreparedStudy<antecedent::ExactPreparedState>"
_SENSITIVITY_ARTIFACT = "crates/antecedent/src/analysis/z_transport_sensitivity_artifact.rs"
_SENSITIVITY_PROGRAM = "crates/antecedent/src/analysis/z_transport_sensitivity_program.rs"
_SENSITIVITY_OWNER = "ZTransportSensitivityArtifactWire"
_SENSITIVITY_METHODS = {
    "checked_with_limits": (
        pin("exact.1"),
        "forwarded", "Returns the compiled range unchanged in an artifact bound to the verified baseline",
    ),
    "consume_with_limits": (
        pin("exact.2"),
        "consumer", "Checks the retained baseline and compares the complete recomputed range without publishing",
    ),
}


def _classify_sensitivity_artifact(root, fn, body):
    if fn.impl_owner != f"antecedent::{_SENSITIVITY_OWNER}" or fn.name not in _SENSITIVITY_METHODS:
        return None
    digest, disposition, witness = _SENSITIVITY_METHODS[fn.name]
    if _digest(body) != digest:
        return None
    for source, owner, name, expected in (
        (_SENSITIVITY_ARTIFACT, _SENSITIVITY_OWNER, "rebuild",
         pin("exact.sensitivity_artifact.sensitivity_owner.rebuild")),
        (_SENSITIVITY_ARTIFACT, _SENSITIVITY_OWNER, "replays",
         pin("exact.sensitivity_artifact.sensitivity_owner.replays")),
        (_SENSITIVITY_PROGRAM, "CompiledZTransportMechanismSensitivity", "execute",
         pin("exact.sensitivity_program.CompiledZTransportMechanismSensitivity.execute")),
        (_SENSITIVITY_PROGRAM, "CompiledZTransportMechanismSensitivity", "evaluate_within_program",
         pin("exact.sensitivity_program.CompiledZTransportMechanismSensitivity.evaluate_within_program")),
    ):
        if _digest(_typed_item(root, source, name, owner)) != expected:
            return None
    return dict(source=_SENSITIVITY_ARTIFACT, disposition=disposition, witness=witness)


def _normalized(body: str) -> str:
    return _compact(body).replace(",)", ")").replace(",}", "}")


def _methods(root) -> dict[str, str]:
    masked, items = rust_items(root / _SOURCE)
    wanted = {"replacement", "build_with_identity", "from_checked_plan", "evaluate_retained"}
    methods = {}
    for name in wanted:
        candidates = [i for i in items if i.kind == "fn" and i.name == name]
        if len(candidates) == 1:
            start, end = candidates[0].body
            methods[name] = _normalized(masked.skeleton[start + 1:end - 1])
    return methods


def _ordered(body: str, *steps: str) -> bool:
    for step in steps:
        _, found, body = body.partition(step)
        if not found:
            return False
    return True


def classify_exact(root, fn, definition, body: str) -> dict | None:
    if definition.source == _SENSITIVITY_ARTIFACT:
        return _classify_sensitivity_artifact(root, fn, body)
    if definition.source != _SOURCE or fn.impl_owner not in {_OWNER, "antecedent::StudyBuilder"}:
        return None
    if re.search(r"\breturn\b(?!\s+Err\s*\()", body):
        return None
    body = _normalized(body)
    methods = _methods(root)
    name = fn.name
    compiled = _ordered(
        methods.get("build_with_identity", ""),
        "letplan=antecedent_estimate::prepare_exact_transport(&functional,data.clone(),request.clone(),limits,ctx).map_err(err)?;",
        "Self::from_checked_plan(diagram,functional,data,request,limits,Arc::new(plan),legacy_law_identity)",
    ) and "plan," in methods.get("from_checked_plan", "")
    retained = methods.get("evaluate_retained") == (
        "forretentionin&self.state.provider_retention{retention.observe_current();}"
        "Ok(self.result_from_evaluation(self.state.plan.evaluate(ctx).map_err(err)?))"
    )
    replacement = compiled and _ordered(
        methods.get("replacement", ""),
        "rebind_snapshots(",
        "Self::build_with_identity(Arc::clone(&self.state.diagram),Arc::new(functional),"
        "data,self.state.request.clone(),self.state.limits,ctx,self.state.legacy_law_identity)",
    )
    disposition = witness = None
    if (
        name == 'exact_transport' and fn.impl_owner == 'antecedent::StudyBuilder' and compiled
        and body == 'antecedent_identify::verify_classical_transport(&diagram,functional.derivation().query(),functional.derivation(),SidLimits::default(),ctx).map_err(err)?;PreparedStudy::<ExactPreparedState>::build(diagram,functional,data,request,limits,ctx)'
    ):
        disposition, witness = "prepared", "Checks the classical proof and compiles the exact evaluator"
    if fn.impl_owner != _OWNER and not disposition:
        return None
    if name == "estimate_retained" and retained:
        source = mask_rust((root / _SOURCE).read_text(encoding="utf-8")).code
        if re.search(r'\bconst\s+EXACT_LAW\s*:\s*UnitId\s*=\s*UnitId::new\("structural.exact_law_transport"\);', source) and (
            body == 'let(_,publication)=enter_family(ctx,ProgramCell::ExactLawTransport,"",'
            'rendered_question("",&[&self.state.identities,&self.state.request,&self.state.limits]))'
            ".map_err(|error|IoError::Refused{code:error.code(),message:error.message().to_owned()})?;"
            "publication.finish(self.evaluate_retained(ctx).map(|mutresult|"
            "{result.publisher=Some(EXACT_LAW);result}))"
        ):
            disposition, witness = "computed", "Publishes the complete evaluated mass under the exact-law unit"
    elif name == "estimate_checked" and body == (
        'ifexecution!=self.state.identities.execution{returnErr(err(""));}'
        "self.estimate_retained(ctx)"
    ):
        disposition, witness = "forwarded", "Checks the current execution identity then returns the live estimate"
    elif name == "bind_snapshot" and replacement and body == "self.replacement(data,ctx)":
        disposition, witness = "prepared", "Rebinds the supplied laws to the retained proof and compiles a replacement"
    elif name == "rebind_assignment" and compiled and body == (
        "letmutbranch=Self::build_with_identity(self.state.diagram.clone(),self.state.functional.clone(),"
        "self.state.data.clone(),request,self.state.limits,ctx,self.state.legacy_law_identity)?;"
        "branch.state.provider_retention.clone_from(&self.state.provider_retention);Ok(branch)"
    ):
        disposition, witness = "prepared", "Recompiles the assignment against the unchanged checked proof and laws"
    elif name == "replace_snapshot" and replacement and body == (
        "letcandidate=self.replacement(data,ctx)?;*self=candidate;Ok(())"
    ):
        disposition, witness = "prepared", "Installs the verified replacement after preparation succeeds"
    elif name == "refresh" and replacement and body == (
        "letcandidate=self.replacement(data,ctx)?;letresult=candidate.estimate_retained(ctx)?;"
        "*self=candidate;Ok(result)"
    ):
        disposition, witness = "forwarded", "Returns the replacement's admitted result and commits its state"
    elif name == "consume" and body == (
        "Self::consume_named(bytes,limits,ctx).map(|(prepared,result,_)|(prepared,result))"
    ):
        disposition, witness = "consumer", "Forwards the checked replay and discards the stored names"
    elif name == "consume_named" and compiled and retained:
        if "estimate_retained(" not in body and "begin_publication(" not in body and _ordered(
            body,
            "letwire:ExactExecutionWire=antecedent_io::from_cbor(bytes)?;",
            "rebuild_checked_proof(",
            "proof.bind_catalog(&wire.catalog.to_catalog()?).map_err(err)?;",
            "letprepared=Self::build_with_identity(",
            "ifprepared.state.identities!=wire.identities{returnErr(",
            "letresult=prepared.evaluate_retained(ctx)?;",
            "ifsupport_wire(&result)!=wire.support||atoms!=wire.atoms"
            "||result.distribution.probabilities.as_ref()!=wire.probabilities"
            "||super::contract::reasoning_section(&result.reasoning)!=wire.reasoning{returnErr(",
            "Ok((prepared,result,wire.variable_names))",
        ) and body.endswith("Ok((prepared,result,wire.variable_names))"):
            disposition, witness = "consumer", "Rebuilds the checked law and compares identities, atoms, mass and reasoning"
    if disposition:
        return dict(source=_SOURCE, disposition=disposition, witness=witness)
    return None
