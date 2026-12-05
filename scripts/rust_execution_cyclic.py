"""Check ownership of cyclic preparation, retained execution and artifact replay."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import re

from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _definition_body
from rust_execution_kernel_preparation import _calls, _module_functions

_ANALYSIS = "crates/antecedent/src/analysis/"
_CYCLIC = _ANALYSIS + "cyclic.rs"
_EVIDENCE = _ANALYSIS + "cyclic_evidence.rs"
_BRIDGE = _ANALYSIS + "cyclic_evidence/system_bridge.rs"
_ACTION = _ANALYSIS + "cyclic_action_world_decision.rs"
_POSTERIOR = _ANALYSIS + "cyclic_posterior_action_decision.rs"
_COMPONENT = _ANALYSIS + "cyclic_component_composition.rs"
_TARGET = _ANALYSIS + "cyclic_target_feedback_decision.rs"
_LOCAL = _ANALYSIS + "compiled_local_cyclic.rs"
_CHAIN = _ANALYSIS + "propagation_chain.rs"
_CHAIN_DECISION = _ANALYSIS + "propagation_chain_decision.rs"


def _normalize(body: str) -> str:
    return _compact(body).replace(",)", ")").replace(",}", "}")


def _in_order(body: str, *boundaries: str) -> bool:
    for boundary in boundaries:
        _, found, body = body.partition(boundary)
        if not found:
            return False
    return True


def _guard(body: str, condition: str) -> bool:
    """The exact mismatch must take an error branch before replay continues."""
    from rust_execution_audit import _top_level_semicolons

    return any(
        _top_level_semicolons(body[:match.start()]) is not None
        for match in re.finditer(r"if" + re.escape(condition) + r"\{returnErr\(", body)
    )


def _estimate(body: str, family: bool) -> bool:
    admission = "letpublication=gate_program(ctx,&self.state).map_err(|refusal|unsupported(&refusal))?;"
    if not family:
        return body == admission + "publication.finish(self.solve(ctx))"
    return body == (
        admission +
        "letidentity=self.state.lowered.identity();"
        "#[cfg(test)]CYCLIC_FAMILY_EXECUTIONS.with(|count|count.set(count.get()+1));"
        "publication.finish(self.state.program.execute(ctx)"
        ".map(|report|report.with_lowered_program_identity(identity)))"
    )


def _state_publisher(root, index, family: bool) -> bool:
    state = "CyclicFamilyPreparedState" if family else "CyclicPreparedState"
    path = f"antecedent::PreparedStudy<antecedent::analysis::cyclic::{state}>::estimate"
    syntax = lex((root / _CYCLIC).read_text(encoding="utf-8")).kept_skeleton
    return bool(re.search(
        rf"impl CompiledProgramHandle for {state}\s*\{{\s*"
        r"fn program\(&self\) -> &Arc<LoweredProgram>\s*\{\s*&self.lowered\s*\}",
        syntax,
    )) and _estimate(_normalize(_definition_body(root, index, path, _CYCLIC)), family) and (
        family or _system_solve(root)
    )


def _prepared_study(root, index, fn, body: str) -> tuple[str, str] | None:
    owner = fn.impl_owner or ""
    state = owner.rpartition("::")[2].removesuffix(">")
    if state not in {"CyclicPreparedState", "CyclicFamilyPreparedState"}:
        return None
    family = state == "CyclicFamilyPreparedState"
    if fn.name == "estimate" and _state_publisher(root, index, family) and _estimate(body, family):
        return "computed", "Gates and publishes the retained cyclic state under its own lowered identity"
    if fn.name == "estimate_observed" and body == (
        "antecedent_core::execution_attempt::observe_with_context(ctx,||self.estimate(ctx))"
    ) and _state_publisher(root, index, family):
        return "forwarded", "Observes the gated cyclic estimate as a single execution"
    if fn.name == "execute_retained":
        if not family and body == "Ok(self.retain_report(self.estimate(ctx)?))" and (
            _state_publisher(root, index, family) and _retains_system_report(root)
        ):
            return "forwarded", "Stores the admitted estimate with the preparation that produced it"
        retained = "ExecutedCyclicFamily" if family else "ExecutedCyclicSystem"
        cache = "" if family else ",family_bridge:Arc::default()"
        if body == f"letreport=Arc::new(self.estimate(ctx)?);Ok({retained}{{prepared:self.clone(),report{cache}}})":
            return "forwarded", "Stores the admitted estimate with the preparation that produced it"
    if fn.name == "export":
        prefix = "" if family else (
            'ifartifact_id.trim().is_empty()||artifact_id.len()>256'
            '{returnErr(CyclicArtifactError::Invalid("".into()));}'
        )
        args = "ctx" if family else "artifact_id,ctx"
        report = "Arc::unwrap_or_clone(execution.report)" if family else "execution.into_report()"
        if body == (
            f"{prefix}letexecution=self.execute_retained(ctx)?;"
            f"letbytes=execution.export({args})?;Ok(({report},bytes))"
        ):
            return "forwarded", "Exports and returns the same retained cyclic estimate"
    if fn.name == "interventions" and family and body == (
        'letreport=self.estimate(ctx)?;self.state.program.request().intervention_worlds(&report)'
        '.ok_or_else(||{CyclicArtifactError::Invalid(format!("",self.state.program.request().family_name()))})'
    ):
        return "forwarded", "Reads intervention worlds from the gated family estimate"
    if fn.name in {"rebind", "to_family"}:
        admission = "let_admission=gate_program(ctx,&state).map_err(|refusal|unsupported(&refusal))?;"
        if fn.name == "to_family":
            preparation = (
                "letprogram=CompiledCyclicFamilyProgram::from_system(self.state.product.clone(),ctx)?;"
                "letstate=CyclicFamilyPreparedState::lower(program)?;"
            )
            retain = "Ok(PreparedStudy{state})"
        elif family:
            preparation = "letstate=CyclicFamilyPreparedState::lower(self.state.program.rebind(request,ctx)?)?;"
            retain = "Ok(Self{state})"
        else:
            preparation = (
                "letproduct=self.state.product.rebind(request,ctx)?;"
                "let(lowered,section)=lower_cyclic_system_with_contract(product.request(),ctx)?;"
                "letcontract=Arc::new(CyclicFamilyContract::of(section,&lowered));"
                "letstate=CyclicPreparedState{product,lowered:Arc::new(lowered),contract};"
            )
            retain = "Ok(Self{state})"
        if body == preparation + admission + retain:
            return "prepared", "Builds and admits the new cyclic state before any estimate"
    if fn.name == "cyclic_evidence" and family and body == (
        "self.execute_retained(ctx)?.evidence(schema,selectors,ctx)"
    ):
        return "forwarded", "Derives evidence from the single retained family estimate"
    return None


def _study_preparation(fn, body: str) -> bool:
    if fn.name == "prepare_cyclic":
        return body == (
            "let(lowered,section)=lower_cyclic_system_with_contract(&request,ctx)?;"
            "letcontract=Arc::new(CyclicFamilyContract::of(section,&lowered));letlowered=Arc::new(lowered);"
            "let_admission=gate_program(ctx,&StagedProgram(Arc::clone(&lowered)))"
            ".map_err(|refusal|unsupported(&refusal))?;"
            "letproduct=PreparedCyclicExecution::prepare(request,ctx)?;"
            "Ok(PreparedStudy{state:CyclicPreparedState{product,lowered,contract}})"
        )
    if fn.name == "prepare_cyclic_family":
        return body == (
            "letprogram=CompiledCyclicFamilyProgram::compile(request,ctx)?;"
            "letstate=CyclicFamilyPreparedState::lower(program)?;"
            "let_admission=gate_program(ctx,&state).map_err(|refusal|unsupported(&refusal))?;"
            "Ok(PreparedStudy{state})"
        )
    variant = {"prepare_experimental_recovery": "ExperimentalRecovery",
               "prepare_recovered_linear": "RecoveredLinear"}.get(fn.name)
    return bool(variant and body == (
        "if!matches!(request,antecedent_io::cyclic_family_artifact::CyclicFamilyRequest::"
        f'{variant}{{..}}){{returnErr(CyclicArtifactError::Invalid("".into()));}}'
        "Self::prepare_cyclic_family(request,ctx)"
    ))


def _retained(fn, body: str) -> tuple[str, str] | None:
    owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
    archives = {
        "ExecutedCyclicFamily": "self.prepared.state.program.encode_execution(&self.report,ctx)",
        "ExecutedCyclicSystem": "self.prepared.state.product.encode_execution(&self.report,artifact_id,ctx)",
        "CyclicSystemFamilyBridge": "self.program.encode_execution(&self.report,ctx)",
    }
    if fn.name == "export" and body == archives.get(owner):
        return "consumer", "Encodes the retained report under the same prepared program"
    if fn.name == "evidence":
        evidence = {
            "ExecutedCyclicFamily": (
                "self.prepared().state.program.request(),self.shared_report(),"
                "CyclicEvidenceSource::Live(Arc::new(self.clone()))"
            ),
            "ConsumedCyclicFamily": (
                "&self.request,&self.report,CyclicEvidenceSource::Replayed(Arc::clone(&self.bytes))"
            ),
            "CyclicSystemFamilyBridge": (
                "self.program.request(),&self.report,CyclicEvidenceSource::SystemBridge(Arc::new(self.clone()))"
            ),
        }
        if owner in evidence and body == f"CyclicEvidence::build({evidence[owner]},schema,selectors,ctx)":
            return "consumer", "Selects evidence from the retained report and source without running the model"
        if owner in {"ExecutedCyclicSystem", "ConsumedCyclicSystem"} and body == (
            "self.family_bridge(ctx)?.evidence(schema,selectors,ctx)"
        ):
            return "consumer", "Selects evidence through the retained system's family bridge"
    if fn.name == "prepare_recovered_worlds":
        request = {
            "ExecutedCyclicFamily": (
                "CyclicFamilyRequest::retained_recovery_worlds",
                "self.prepared.state.program.shared_request(),Arc::clone(&self.report)",
                "",
            ),
            "ConsumedCyclicFamily": (
                "R::retained_recovery_worlds",
                "Arc::clone(&self.request),Arc::clone(&self.report)",
                "crate::",
            ),
        }.get(owner)
        if request:
            constructor, bindings, prefix = request
            if body == (
                f"letrequest={constructor}({bindings},Arc::new(self.clone()),worlds,outcome)?;"
                f"{prefix}Study::prepare_cyclic_family(&request,ctx)"
            ):
                return "prepared", "Binds new worlds to the exact retained recovery before execution"
    if fn.name == "family_bridge":
        bindings = {
            "ExecutedCyclicSystem": "self.prepared().request(),Arc::clone(self.shared_report())",
            "ConsumedCyclicSystem": "&self.request,Arc::clone(&self.report)",
        }.get(owner)
        if bindings and body == (
            'ifctx.cancellation.is_cancelled(){returnErr(CyclicArtifactError::Cancelled);}'
            'letmutcache=self.family_bridge.lock().map_err(|_|invalid(""))?;'
            'ifletSome(bridge)=cache.as_ref(){returnOk(Arc::clone(bridge));}'
            f'letbridge=Arc::new(CyclicSystemFamilyBridge::from_system({bindings},ctx)?);'
            '*cache=Some(Arc::clone(&bridge));Ok(bridge)'
        ):
            return "consumer", "Reuses or caches a family bridge built from the retained system report"
    if fn.name == "consume":
        retained = {
            "ConsumedCyclicFamily": (
                "request,report,contract",
                "consume_cyclic_family_with_request_and_contract",
                "contract:contract.map(Arc::new),",
                "",
            ),
            "ConsumedCyclicSystem": (
                "request,report",
                "antecedent_io::cyclic_system_artifact::consume_cyclic_artifact_with_request",
                "",
                ",family_bridge:Arc::default()",
            ),
        }.get(owner)
        if retained:
            fields, consumer, contract, extra = retained
            if body == (
                "letretention=Arc::new(cyclic_decode_admission(bytes,ctx)?);"
                f"let({fields})={consumer}(bytes,expected_identity,ctx)?;"
                f"Ok(Self{{request:Arc::new(request),report:Arc::new(report),{contract}"
                f"bytes:Arc::from(bytes),_retention:retention{extra}}})"
            ):
                return "consumer", "Keeps the identity-checked replay with its admitted source bytes"
    return None


def _module_body(root, source: str, key: str) -> str:
    content = (root / source).read_text(encoding="utf-8")
    functions, _ = _module_functions(root, source, content)
    bodies = functions.get(key, ())
    return bodies[0] if len(bodies) == 1 else ""


def _system_body(root, name: str) -> str:
    from test_evidence import _match_bracket, rust_items

    masked, items = rust_items(root / _CYCLIC)
    syntax = masked.skeleton
    impls = list(re.finditer(r"\bimpl\s+PreparedStudy<CyclicPreparedState>\s*(\{)", syntax))
    if len(impls) != 1:
        return ""
    start = impls[0].start(1)
    end = _match_bracket(syntax, start)
    methods = [
        _normalize(syntax[item.body[0] + 1:item.body[1] - 1])
        for item in items if item.kind == "fn" and item.name == name and start < item.start < end
    ]
    return methods[0] if len(methods) == 1 else ""


def _system_solve(root) -> bool:
    return _system_body(root, "solve") == (
        "letidentity=self.state.lowered.identity();"
        "#[cfg(test)]CYCLIC_SYSTEM_EXECUTIONS.with(|count|count.set(count.get()+1));"
        "self.state.product.estimate(ctx).map(|report|report.with_lowered_program_identity(identity))"
    )


def _retains_system_report(root) -> bool:
    return _system_body(root, "retain_report") == (
        "ExecutedCyclicSystem{prepared:self.clone(),report:Arc::new(report),family_bridge:Arc::default()}"
    )


def _evidence_artifact(fn, body: str) -> tuple[str, str] | None:
    if not (fn.impl_owner or "").endswith("::CyclicEvidence"):
        return None
    if fn.name == "consume" and _in_order(
        body,
        "let_lease=cyclic_decode_admission(bytes,ctx)?;",
        "record.report.identity!=expected_identity||",
        'digest("",&(&record.source_identity,&record.schema,&record.selectors,&record.report.recovery_origins))?',
        'digest("",&(&record.source_identity,&record.schema,&record.selectors))?',
        ")!=expected_identity{returnErr(",
        "let(request,source)=consume_cyclic_family_with_request(&record.source,&record.source_identity,ctx)?;",
        "letmutevidence=Self::build_version(&request,&Arc::new(source),CyclicEvidenceSource::Replayed(record.source.into()),"
        "record.schema,record.selectors,record.version,ctx)?;",
        "ifevidence.report!=record.report{returnErr(",
        "evidence.original_encoding=Some((Arc::from(bytes),owner));Ok(evidence)",
    ) and body.endswith("Ok(evidence)"):
        return "consumer", "Checks the external evidence identity and rebuilds the report from its replayed source"
    if fn.name == "export" and _in_order(
        body,
        "ifletSome((original,_owner))=&self.original_encoding{",
        "returnOk(original.to_vec());",
        "letsource=self.source.encoding(ctx)?;",
        "letbytes=antecedent_io::to_cbor(&Record{version:self.version,source:source.into_owned(),"
        "source_identity:self.report.source_identity.clone(),schema:self.schema.clone(),"
        "selectors:self.selectors.clone(),report:self.report.clone()}).map_err(invalid)?;",
        "artifact_id:&self.report.identity",
        "bytes:&bytes",
    ) and body.endswith('.map_err(|e|invalid(e.into_io("")))'):
        return "consumer", "Encodes the selected report and its retained source, or returns its verified original encoding"
    return None


_PREP_CALLS = set(["activation_tag", "antecedent_core::ByteEstimates::absent", "antecedent_core::PhysicalOperator::declare", "antecedent_estimate::cyclic_likelihood::parameter_values", "antecedent_io::to_cbor", "Arc::from", "Arc::new", "BTreeSet::new", "ByteEstimates::absent", "CanonicalWriter::digest_bytes", "CanonicalWriter::new", "check_aggregate_evidence", "check_connection", "compile_cyclic_posterior_action_decision", "ComponentConnection::new", "ComponentFeedbackError::Interface", "ComponentFeedbackError::Invalid", "ComponentFeedbackWire::from_request", "CyclicActionDecisionError::Invalid", "CyclicPosteriorDecisionError::Invalid", "CyclicTargetFeedbackError::Invalid", "DecisionProgram::utility_form", "DesignShape::quoted", "Err", "gate_program", "IdentificationLayer::NonGraphical", "JointComponentPosteriorError::Invalid", "LikelihoodModel::new", "new", "Ok", "OrdinaryBayesianLikelihood::new", "PhysicalOperator::declare", "prepare_component_feedback_inner", "prepare_vector_component_feedback_inner", "Prior::new", "Realization::Bayesian", "ScientificQuantity::try_from", "SemanticDigest::from_bytes", "Some", "Study::prepare_cyclic", "super::cyclic_posterior_action_decision::compile_cyclic_component_posterior_decision", "validate_frame", "Vec::new", "Vec::with_capacity", "VectorComponentFeedbackWire::from_request", "write_ledger"])
_PREP_METHODS = set(["any", "as_bytes", "as_ref", "as_str", "build", "bytes", "canonical_identity", "checked_mul", "claim", "clone", "clone_from", "cmp", "collect", "contains", "design", "digest", "enumerate", "estimates", "evidence", "find", "find_map", "finish", "first", "fold", "get", "identification_layer", "identity", "insert", "into_iter", "is_empty", "is_finite", "is_none", "is_none_or", "is_ok", "is_ok_and", "is_some", "is_some_and", "iter", "keys", "len", "lowered", "map", "map_err", "master_seed", "message", "ok_or", "operators", "order", "physical", "push", "reals", "request", "require_same_coordinate", "saturating_add", "saturating_mul", "scientific", "sort_by", "statistical", "text", "to_bits", "to_hex", "to_vec", "trim", "try_into", "validate", "windows", "with_output", "word"])


def _lowering_only(body: str) -> bool:
    from rust_execution_kernel_preparation import _macros_allowed

    return bool(body) and _macros_allowed(body, {"matches", "format", "vec"}) and all(
        call in _PREP_CALLS or ("." in call and call.rsplit(".", 1)[-1] in _PREP_METHODS)
        for call in _calls(body)
    )


def _lowers_plan(body: str, owner: str, cell: str, error: str) -> bool:
    return _lowering_only(body) and _in_order(
        _normalize(body),
        f"letlowered=Arc::new(StandaloneCompositionLoweredParts{{cell:ProgramCell::{cell},",
        f".finish());letplan={owner}{{",
        "lowered};let_admission=gate_program(ctx,&plan)",
        f".map_err(|refusal|{error}::Invalid(refusal.message()))?;Ok(plan)",
    ) and _normalize(body).endswith("Ok(plan)")


def _decision_preparation(root, source: str, fn, body: str, raw: str) -> bool:
    name = fn.name
    if source == _TARGET:
        return name == "compile_cyclic_target_feedback_decision" and _lowers_plan(
            raw, "CompiledCyclicTargetFeedbackDecision", "CyclicTargetFeedbackDecision", "CyclicTargetFeedbackError",
        )
    if source == _ACTION and name == "compile_cyclic_action_world_decision":
        return body == (
            "compile_cyclic_action_world_decision_encoded(request,outputs,contract,QuestionEncoding::Current,ctx)"
        ) and _lowers_plan(
            _module_body(root, source, name + "_encoded"),
            "CompiledCyclicActionDecision", "CyclicActionWorldDecision", "CyclicActionDecisionError",
        )
    if source == _POSTERIOR and name == "compile_cyclic_posterior_action_decision":
        return body == (
            "compile_cyclic_posterior_action_decision_checked(request,outputs,contract,ctx,false)"
        ) and _lowers_plan(
            _module_body(root, source, name + "_checked"),
            "CompiledCyclicPosteriorDecision", "CyclicPosteriorActionDecision", "CyclicPosteriorDecisionError",
        )
    if source != _COMPONENT:
        return False
    vector = "vector_" if "_vector_" in name else ""
    if name == f"compile_joint_{vector}component_posterior_decision":
        return body == f"{name}_encoded(request,schedule,outputs,contract,IdentityEncoding::Current,ctx)" and (
            _lowers_plan(
                _module_body(root, source, name + "_encoded"),
                "CompiledJoint" + ("Vector" if vector else "") + "ComponentPosteriorDecision",
                "JointComponentPosteriorDecision",
                "JointComponentPosteriorError",
            )
        )
    helper = f"prepare_{vector}component_feedback_inner"
    has_ledger = name.endswith("_with_ledger")
    if name.removesuffix("_with_ledger") != helper.removesuffix("_inner"):
        return False
    ledger = "Some(ledger)" if has_ledger else "None"
    preparation = _module_body(root, source, helper)
    scalar = _module_body(root, source, "prepare_component_feedback_inner")
    return (
        body == f"{helper}(request,{ledger},IdentityEncoding::Current,ctx)"
        and _lowering_only(preparation) and _lowering_only(scalar)
        and _normalize(scalar).endswith(
            "letprepared=Study::prepare_cyclic(CyclicExecutionRequest{model:EquilibriumModel{equations,"
            "noise_covariance:request.noise_covariance},fit:None,worlds,noise:request.noise,initial:request.initial,"
            "policy:request.policy,factual:request.factual},ctx)?;Ok(PreparedComponentFeedback{prepared,order,composition_identity})"
        )
        and (not vector or _normalize(preparation).endswith(
            "prepare_component_feedback_inner(ComponentFeedbackRequest{components:scalar,connections,"
            "noise_covariance:request.noise_covariance,noise:request.noise,initial:request.initial,"
            "worlds:request.worlds,policy:request.policy,factual:request.factual},ledger,encoding,ctx)"
        ))
    )


def _action_execution(root) -> bool:
    return (
        _normalize(_module_body(root, _ACTION, "CompiledCyclicActionDecision::execute_once")) == (
            "letscoped=ctx.enter_lowered_dispatch(self.lowered.identity());"
            "letsource=self.source.execute_retained_for_composition(&scoped)?;"
            "letdraft=self.joint_chain(source.report())?;"
            "letchain=compile_action_world_chain_decision(draft,self.contract.clone(),ctx)?;"
            "letmutdecision=chain.execute_for_composition(ctx)?;"
            "crate::analysis::program_handle::CompiledProgramHandle::stamp_decision_unit("
            "self,&mutdecision.decision);Ok((source,chain,decision))"
        )
        and _system_body(root, "execute_retained_for_composition") == (
            "let_admission=gate_program(ctx,&self.state).map_err(|refusal|unsupported(&refusal))?;"
            "Ok(self.retain_report(self.solve(ctx)?))"
        )
        and _system_solve(root) and _retains_system_report(root)
        and _normalize(_module_body(root, _CHAIN_DECISION, "ChainDecisionPlan::execute_for_composition"))
        == "self.score_chain(self.chain.execute_for_composition(ctx)?,ctx)"
        and _normalize(_module_body(root, _CHAIN, "PropagationChainPlan::execute_for_composition"))
        == "let_admission=gate_chain(ctx,self)?;self.execute_within_program(ctx)"
    )


def _decision_archive(root, source: str, fn, body: str) -> bool:
    owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
    if fn.name != "export" or not owner.startswith("Compiled"):
        return False
    bound = "MAX_JOINT_COMPONENT_BYTES" if source == _COMPONENT else "MAX_ARTIFACT_BYTES"
    if not _guard(body, f"bytes.len()>{bound}") or not body.endswith("Ok(bytes)"):
        return False
    identity = "program_identity:*self.lowered.identity().as_bytes()"
    if source == _ACTION:
        return _action_execution(root) and ".finish(" not in body and "self.execute(" not in body and (
            _guard(body, "result.lowered_program_identity!=self.lowered.identity()")
            and
            _guard(body, "&result.cyclic!=source.report()||result.decision.chain.identity()!=decision.chain.identity()"
                         "||result.decision.decision!=decision.decision")
            and _in_order(
                body,
                "let_admission=gate_program(ctx,self).map_err(|refusal|CyclicActionDecisionError::Invalid(refusal.message()))?;",
                "let(source,chain,decision)=self.execute_once(ctx)?;",
                "letcyclic_artifact=source.export(artifact_id,ctx)?;",
                "letchain_artifact=chain.export(&result.decision,artifact_id)?;",
                identity,
                "source_identity:source.identity().into(),cyclic_artifact",
                "letbytes=antecedent_io::to_cbor(&wire)?;",
                f"ifbytes.len()>{bound}",
                "Ok(bytes)",
            )
        )
    if source == _COMPONENT and owner != "CompiledBoundedComponentPosteriorDecision":
        return _guard(body, "result.lowered_program_identity!=self.lowered.identity()") and _in_order(
            body,
            "letbytes=antecedent_io::to_cbor(&Joint",
            "program_identity:*self.lowered().identity().as_bytes()",
            'posterior_artifact:self.posterior.export(&result.child,"",ctx)?',
            f"ifbytes.len()>{bound}",
        )
    if source == _COMPONENT:
        return _in_order(
            body,
            "letlive=self.execute(ctx)?;",
            "ifresult.lowered_program_identity!=self.lowered.identity()",
            "result.inner.child.posterior!=live.inner.child.posterior",
            "result.decision.decision!=live.decision.decision{returnErr(",
            "letchain=self.chain(&live.inner,ctx)?;",
            "letbytes=antecedent_io::to_cbor(&BoundedComponentPosteriorWire{",
            identity,
            "inner_artifact:self.inner.export(&live.inner,ctx)?",
            'chain_artifact:chain.export(&live.decision,"")',
            f"ifbytes.len()>{bound}",
        )
    chain = "inner" if source == _POSTERIOR else "chain"
    digest = "antecedent_io::to_cbor(&live.posterior)?"
    archive_binding = (
        (digest, identity, "posterior_digest,") if source == _POSTERIOR else (identity, digest)
    )
    return source in {_TARGET, _POSTERIOR} and _in_order(
        body,
        "letlive=self.execute(ctx)?;",
        "result.lowered_program_identity!=",
        "result.posterior!=live.posterior",
        "returnErr(",
        f"let{chain}=compile_action_world_chain_decision(live.decision.chain.record().clone(),self.contract.clone(),ctx)",
        *archive_binding,
        f"chain_artifact:{chain}.export(&live.decision,artifact_id)",
        "letbytes=antecedent_io::to_cbor(&wire)?;",
        f"ifbytes.len()>{bound}",
    )


def _decision_replay(root, source: str, fn, body: str) -> bool:
    if not fn.name.startswith("consume_"):
        return False
    if source == _POSTERIOR:
        if body != "consume_cyclic_posterior_action_decision_checked(bytes,expected_program,ctx,false)":
            return False
        body = _normalize(_module_body(root, source, fn.name + "_checked"))
    expected = "expected" if fn.name.startswith("consume_bounded") else "expected_program"
    envelope = re.search(r"if(wire\.version!=1[^{}]+)\{returnErr\(", body)
    if (not envelope or f"wire.program_identity!=*{expected}.as_bytes()" not in envelope[1].split("||")
            or not _in_order(body, "antecedent_io::from_cbor(bytes)?;", envelope[0])):
        return False
    checked_plan = (
        _guard(body, f"plan.lowered().identity()!={expected}")
        or _guard(body, f"plan.lowered.identity()!={expected}")
    )
    if not checked_plan:
        return False
    if source == _COMPONENT and expected == "expected_program":
        result = "Ok(JointComponentPosteriorDecisionResult{child,lowered_program_identity:plan.lowered.identity()})"
        return body.endswith(result) and _in_order(
            body,
            "letmutplan=compile(IdentityEncoding::Current)?;",
            "plan=compile(IdentityEncoding::V1)?;",
            f"ifplan.lowered().identity()!={expected}{{returnErr(",
            "letchild=super::cyclic_posterior_action_decision::consume_cyclic_component_posterior_decision("
            "&wire.posterior_artifact,plan.posterior.lowered().identity(),ctx)?;",
            result,
        )
    if source == _COMPONENT:
        return body.endswith("Ok(live)") and _in_order(
            body,
            "consume_joint_vector_component_posterior_decision(&wire.inner_artifact,SemanticDigest::from_bytes(wire.inner_identity),ctx)?;",
            "letplan=compile_bounded_component_posterior_decision(inner,quantities,contract.contract().clone())?;",
            "ifplan.lowered.identity()!=expected{returnErr(",
            "letlive=plan.execute(ctx)?;",
            "live.inner.child.posterior!=retained.child.posterior",
            "live.decision.lowered_program_identity!=SemanticDigest::from_bytes(wire.chain_identity){returnErr(",
            "consume_chain_decision(&wire.chain_artifact,Some(live.decision.lowered_program_identity),ctx)",
            "ifreplay.chain.identity()!=live.decision.chain.identity()||replay.decision!=live.decision.decision{returnErr(",
            "Ok(live)",
        )
    if source == _TARGET:
        return body.endswith("Ok(live)") and _in_order(
            body,
            "letplan=compile_cyclic_target_feedback_decision(wire.request,contract.contract().clone(),ctx)?;",
            "ifplan.lowered().identity()!=expected_program{returnErr(",
            "letlive=plan.execute(ctx)?;",
            'ifCanonicalWriter::digest_bytes("",&antecedent_io::to_cbor(&live.posterior)?)!=wire.posterior_digest{returnErr(',
            "consume_chain_decision(&wire.chain_artifact,Some(chain.lowered().identity()),ctx)",
            "ifconsumed.decision!=live.decision.decision||consumed.chain.identity()!=live.decision.chain.identity(){returnErr(",
            "Ok(live)",
        )
    result_chain = "consume_chain_decision(&wire.chain_artifact,Some(result.decision.lowered_program_identity),ctx)?;"
    decision_guard = "inner.chain.identity()!=result.decision.chain.identity()||inner.decision!=result.decision.decision{returnErr("
    if source == _ACTION:
        return _action_execution(root) and ".finish(" not in body and "plan.execute(" not in body and _in_order(
            body,
            "consume_cyclic_artifact_with_request(&wire.cyclic_artifact,&wire.source_identity,ctx)?;",
            "plan=compile(QuestionEncoding::V1)?;",
            "ifplan.lowered.identity()!=expected_program{returnErr(",
            "let_admission=gate_program(ctx,&plan).map_err(|refusal|CyclicActionDecisionError::Invalid(refusal.message()))?;",
            "let(source,_,decision)=plan.execute_once(ctx)?;",
            "ifsource.report()!=&original_cyclic{returnErr(",
            "consume_chain_decision(&wire.chain_artifact,Some(decision.lowered_program_identity),ctx)?;",
            "ifinner.chain.identity()!=decision.chain.identity()||inner.decision!=decision.decision{returnErr(",
            "Ok(CyclicActionDecisionResult{cyclic:source.into_report(),decision,lowered_program_identity:plan.lowered.identity()})",
        )
    return source == _POSTERIOR and body.endswith("Ok(result)") and _in_order(
        body,
        "letplan=compile_cyclic_posterior_action_decision_checked("
        "wire.request,wire.outputs,contract.contract().clone(),ctx,checked_component_outputs)?;",
        "ifplan.lowered().identity()!=expected_program{returnErr(",
        "letresult=plan.execute(ctx)?;",
        'letposterior_digest=CanonicalWriter::digest_bytes("",&antecedent_io::to_cbor(&result.posterior)?);',
        result_chain, "ifposterior_digest!=wire.posterior_digest||" + decision_guard, "Ok(result)",
    )


def _decision_candidate(source: str, fn, body: str) -> bool:
    if source == _COMPONENT and fn.name == "reliability_candidate":
        return body == (
            "letscope=self.reliability_scope()?;letresult=self.execute(ctx)?;"
            "Ok(BoundedComponentReliabilityCandidate{result,scope,calibration:self.unit_calibration()})"
        )
    if source != _POSTERIOR:
        return False
    if fn.name == "decision_reliability_candidate":
        return body == (
            "letscope=self.decision_reliability_scope()?;letresult=self.execute(ctx)?;"
            "Ok(CyclicPosteriorDecisionReliabilityCandidate{result,scope,training_rows:self.request.training.len(),"
            "calibration:self.unit_calibration()})"
        )
    result = "Ok(CyclicPosteriorPredictiveCalibrationCandidate{result,interval,basis})"
    return fn.name == "calibration_candidate" and body.endswith(result) and _in_order(
        body,
        "letresult=self.execute(ctx)?;",
        "letsource=result.decision.chain.record().sources.get(output_index).ok_or(",
        "letmutordered:Vec<f64>=source.values.iter().copied().map(f64::from_bits).collect();",
        "ordered.sort_by(f64::total_cmp);",
        "letinterval=(ordered[rank(25)],ordered[rank(975)]);",
        "letbasis=CalibrationBasis::new(",
        result,
    )


def classify_cyclic(root, index, fn, definition, body: str) -> dict | None:
    source = definition.source
    if source not in {_CYCLIC, _EVIDENCE, _BRIDGE, _ACTION, _COMPONENT, _POSTERIOR, _TARGET, _LOCAL}:
        return None
    early_success = re.search(r"\breturn\b(?!\s+Err\s*\()", body)
    retained_cache = source == _BRIDGE and fn.name == "family_bridge"
    retained_encoding = source == _EVIDENCE and fn.name == "export"
    if early_success and not (retained_cache or retained_encoding):
        return None
    matched = None
    compact = _normalize(body)
    if source in {_CYCLIC, _EVIDENCE, _BRIDGE}:
        matched = _prepared_study(root, index, fn, compact) or _retained(fn, compact)
        if not matched and source == _CYCLIC and _study_preparation(fn, compact):
            matched = "prepared", "Lowers and admits the declared cyclic program before retaining it"
        if not matched and source == _EVIDENCE:
            matched = _evidence_artifact(fn, compact)
    elif source in {_ACTION, _COMPONENT, _POSTERIOR, _TARGET}:
        if source == _ACTION and fn.name == "execute" and _action_execution(root) and compact == (
            "letpublication=gate_program(ctx,self).map_err(|refusal|CyclicActionDecisionError::Invalid(refusal.message()))?;"
            "let(source,_,decision)=self.execute_once(ctx)?;publication.finish(Ok(CyclicActionDecisionResult{"
            "cyclic:source.into_report(),decision,lowered_program_identity:self.lowered.identity()}))"
        ):
            matched = "computed", "Publishes the completed cyclic decision after its admitted components succeed"
        elif _decision_preparation(root, source, fn, compact, body):
            matched = "prepared", "Lowers the validated decision declaration and admits its own program"
        elif _decision_archive(root, source, fn, compact):
            matched = (
                ("consumer", "Verifies the bound cyclic decision and serializes it without publishing")
                if source == _ACTION else
                ("forwarded", "Archives the same gated or verified result with its bound program and child artifacts")
            )
        elif _decision_replay(root, source, fn, compact):
            matched = "consumer", "Checks the required external program identity and verifies the replayed child result"
        elif _decision_candidate(source, fn, compact):
            matched = (
                "consumer" if fn.name == "calibration_candidate" else "forwarded",
                "Derives the candidate from the handle's gated result",
            )
    elif source == _LOCAL and fn.name == "compile_local_cyclic":
        from rust_execution_audit import _finish_gated_output

        syntax = lex((root / source).read_text(encoding="utf-8")).kept_skeleton
        gate = re.search(r"let\s+(?P<handle>publication)\s*=\s*gate_program\(ctx,\s*&program\)", body)
        typed_owner = re.search(
            r"impl CompiledProgramHandle for ProgramOnly\s*\{\s*"
            r"fn program\(&self\) -> &Arc<LoweredProgram>\s*\{\s*&self\.0\s*\}", syntax,
        )
        if (gate and typed_owner and "struct ProgramOnly(Arc<LoweredProgram>);" in syntax
                and "program_handle::{CompiledProgramHandle, gate_program}" in syntax
                and _finish_gated_output(body, syntax, gate)
                and _in_order(
                    compact, "letprogram=ProgramOnly(Arc::clone(&lowered));",
                    "letpublication=gate_program(ctx,&program)",
                    "letscoped=ctx.enter_lowered_dispatch(lowered.identity());",
                    "model.solve(&run.noise,&run.clamps,&run.initial,run.policy,&scoped)?;",
                    "publication.finish(Ok(CompiledLocalCyclic{inspection,result,counterfactual,lowered}))",
                )):
            matched = "computed", "Solves the callback world through the gate for its own lowered program"
    if matched:
        disposition, witness = matched
        return dict(disposition=disposition, source=source, witness=witness)
    return None
