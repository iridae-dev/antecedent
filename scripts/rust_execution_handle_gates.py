"""Prove typed publication and replay through shared observation and imputation gates."""

from __future__ import annotations

import re

import _paths  # noqa: F401
from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _definition_body, _local_function
from rust_execution_kernel_preparation import _module_functions

_ANALYSIS = "crates/antecedent/src/analysis/"
_GRAPH = _ANALYSIS + "graph_imputation.rs"
_WIRE = _ANALYSIS + "graph_imputation/wire.rs"
_OBSERVATION = _ANALYSIS + "observation_query.rs"
_FITTED_MEASUREMENT = _ANALYSIS + "fitted_dependent_measurement.rs"
_EFFECT = _ANALYSIS + "graph_imputation_effect_decision.rs"
_KERNEL = _ANALYSIS + "graph_imputation_kernel_transport_decision.rs"
_MAR = _ANALYSIS + "graph_imputation_mar_transport_decision.rs"
_TRANSPORT = _ANALYSIS + "graph_imputation_transport_decision.rs"
_DECISIONS = {_EFFECT, _KERNEL, _MAR, _TRANSPORT}


def _normalize(body: str) -> str:
    return _compact(body).replace(",)", ")").replace(",}", "}")


def _methods(root, source: str):
    content = (root / source).read_text(encoding="utf-8")
    return _module_functions(root, source, content)[0]


def _method(root, source: str, owner: str, name: str) -> str:
    bodies = _methods(root, source).get(f"{owner}::{name}", ())
    return _normalize(bodies[0]) if len(bodies) == 1 else ""


def _imports(syntax: str, module: str, *names: str) -> bool:
    grouped = re.search(rf"\buse\s+(?:crate::analysis::|super::)+{module}::\{{([^}}]+)\}}", syntax)
    if grouped:
        return set(names) <= {part.strip() for part in grouped[1].split(",")}
    return all(re.search(rf"\buse\s+(?:crate::analysis::|super::)+{module}::{name};", syntax) for name in names)


def _graph_gates(root) -> tuple[bool, bool]:
    path = root / _GRAPH
    if not path.is_file():
        return False, False
    syntax = lex(path.read_text(encoding="utf-8")).kept_skeleton
    if not _imports(syntax, "program_handle", "CompiledProgramHandle", "ProgramPublication",
                    "gate_program", "gate_named_program"):
        return False, False
    handle = (
        _local_function(root, _GRAPH, "require_handle_support") ==
        "gate_program(ctx,handle).map_err(support_refusal)"
        and _local_function(root, _GRAPH, "require_decision_support") ==
        "require_handle_support(ctx,handle)"
    )
    route = (
        _local_function(root, _GRAPH, "require_route_support") ==
        "gate_named_program(ctx,route).map_err(support_refusal)"
        and _local_function(root, _GRAPH, "require_decision_route_support") ==
        "require_route_support(ctx,route)"
    )
    return handle, route


def _handle_identity(syntax: str, owner: str) -> bool:
    return bool(re.search(
        rf"\bimpl\s+(?:crate::analysis::program_handle::)?CompiledProgramHandle\s+for\s+{owner}\s*\{{\s*"
        r"fn\s+program\(&self\)\s*->\s*&Arc<LoweredProgram>\s*\{\s*&self\.lowered\s*\}",
        syntax,
    ))


def _gate_binding(body: str, expression: str, syntax: str) -> bool:
    from rust_execution_audit import _finish_gated_output

    matches = list(re.finditer(r"\blet\s+(?P<handle>\w+)\s*=\s*" + expression, body))
    # A tuple-variant match introduces its argument, not a binding named Err.
    syntax = re.sub(r"\bif\s+let\s+Err\s*(?=\()", "if let Result::Err", syntax)
    return len(matches) == 1 and bool(_finish_gated_output(body, syntax, matches[0]))


def _graph_publisher(root, owner: str, source: str, syntax: str, body: str) -> bool:
    if not _graph_gates(root)[0] or not _handle_identity(syntax, owner):
        return False
    gate = "require_handle_support" if source == _GRAPH else "super::graph_imputation::require_decision_support"
    return _gate_binding(body, rf"{gate}\(\s*ctx,\s*self\s*,?\s*\)", syntax)


def _ordered(body: str, *parts: str) -> bool:
    for part in parts:
        _, hit, body = body.partition(part)
        if not hit:
            return False
    return True


def _guard(body: str, *parts: str) -> bool:
    """Every required comparison is an independent rejection in one top-level guard."""
    from rust_execution_audit import _top_level_semicolons

    return any(
        set(parts) <= set(match[1].split("||"))
        and _top_level_semicolons(body[:match.start()]) is not None
        for match in re.finditer(r"if([^{};]+)\{returnErr\(", body)
    )


def _no_other_success(body: str) -> bool:
    return not re.search(r"\breturn\b(?!\s+Err\s*\()", body)


def _graph_source_consumer(root, raw: str, compact: str, definition, syntax: str) -> bool:
    raw_item = lex(definition.text(root)).kept
    return (
        _graph_gates(root)[1] and re.search(r"\buse\s+super::\*;", syntax)
        and not re.search(r"\b(?:fn|let)\s+require_route_support\b", syntax)
        and 'require_route_support(ctx, "GraphImputation")?' in raw_item
        and _gate_binding(raw, r'require_route_support\(ctx,\s*" *"\)', syntax)
        and _ordered(
            compact,
            "letpoint=GraphImputationPoint::replay(bytes,ctx)?;",
            "if(point.source,point.program,point.receipt)!=(expected.source,expected.program,expected.receipt)"
            "{returnErr(",
            "publication.finish(Ok(point))",
        )
        and compact.endswith("publication.finish(Ok(point))")
    )


def _observation_replay(root) -> bool:
    """The consumer enters its claim's family, replays under that program and checks identity."""
    body = _local_function(root, _OBSERVATION, "replay")
    return _ordered(
        body,
        "lowered_observation(wire.premises.as_ref(),&wire.query,basis)",
        "Some((cell,lowered))=>enter_lowered_program(ctx,cell,&lowered)",
        "ProgramCell::JointMeasuredObservation",
        "ProgramCell::DependentMeasuredObservation",
        "enter_family(ctx,cell,wire.query.operation(),question.finish())",
        "unsupported_refusal(&refusal)",
        "publication.finish(wire.consume(expected_identity,&scoped).map_err(artifact_refusal))",
    ) and body.endswith("map_err(artifact_refusal))")


def _observation(root, index, source: str, owner: str, fn, raw: str, syntax: str) -> tuple[str, str] | None:
    body = _normalize(raw)
    if source == _FITTED_MEASUREMENT:
        gate = (
            owner == "CompiledFittedDependentMeasurement" and _handle_identity(syntax, owner)
            and _imports(syntax, "program_handle", "gate_program")
            and _method(root, source, owner, "gate") ==
            "gate_program(ctx,self).map_err(|refusal|unsupported_refusal(&refusal).into())"
        )
        if not gate:
            return None
        if (fn.name == "execute" and body.startswith("letscoped=ctx.enter_lowered_dispatch(self.lowered.identity());")
                and _gate_binding(raw, r"self\.gate\(&scoped\)", syntax)):
            return "computed", "Publishes through the typed gate of the retained measurement program"
        if fn.name == "export" and _guard(body, "self.execute(ctx)?!=*report") and _ordered(
            body,
            "ifself.execute(ctx)?!=*report{returnErr(",
            "letbytes=antecedent_io::to_cbor(&FittedDependentMeasurementWire{",
            "program_identity:*self.lowered.identity().as_bytes()", "..report.clone()",
            "ifbytes.len()>antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx){returnErr(", "Ok(bytes)",
        ) and body.endswith("Ok(bytes)"):
            return "forwarded", "Archives the measurement report after a full replay comparison"
        if fn.name == "consume" and _guard(
            body, "wire.program_identity!=*expected_program.as_bytes()", "expected_program!=self.lowered.identity()",
        ) and _guard(
            body, "levels!=live.levels", "plug_in!=live.plug_in", "posterior_draws!=live.posterior_draws",
            "alignment_identity!=live.alignment_identity",
        ) and _ordered(
            body, "antecedent_io::from_cbor(bytes)?;", "expected_program!=self.lowered.identity()",
            "letlive=self.execute(ctx)?;",
            "letFittedDependentMeasurementReport{levels,plug_in,posterior_draws,alignment_identity,calibration:_}=wire.report;",
            "iflevels!=live.levels", "Ok(live)",
        ) and body.endswith("Ok(live)"):
            return "consumer", "Checks the expected program and every retained measurement output against execution"
        return None
    if owner == "JointMeasuredObservationPlan":
        if not (
            _handle_identity(syntax, owner) and _imports(syntax, "program_handle", "gate_program")
            and _local_function(root, source, "gate_observation_program") ==
            "gate_program(ctx,plan).map_err(|refusal|unsupported_refusal(&refusal))"
            and _method(root, source, owner, "evaluate_declared") ==
            "seal(Some(self.composition.spec()),self.query.clone(),InferenceBasis::DeclaredModel,scoped)"
            and body.startswith("letscoped=ctx.enter_lowered_dispatch(self.lowered.identity());")
        ):
            return None
        if fn.name == "execute" and body.endswith("publication.finish(self.evaluate_declared(&scoped))") and (
            _gate_binding(raw, r"gate_observation_program\(&scoped,\s*self\)", syntax)
        ):
            return "computed", "Evaluates the retained observation declaration through its own gate"
        if fn.name == "consume" and _guard(body, "expected_program!=self.lowered.identity()") and _guard(
            body, "replayed.query()!=&self.query", "replayed.identity()!=produced.identity()",
            "replayed.result()!=produced.result()",
        ) and _ordered(
            body, "let_admission=gate_observation_program(&scoped,self)?;",
            "ifexpected_program!=self.lowered.identity(){returnErr(",
            "letreplayed=ObservationClaim::from_artifact(bytes,None,&scoped)?;",
            "letproduced=self.evaluate_declared(&scoped)?;", "ifreplayed.query()",
            "Ok(replayed)",
        ) and body.endswith("Ok(replayed)") and ".finish(" not in body and "self.execute(" not in body:
            return "consumer", "Verifies the retained program, query and complete observation replay without publishing"
        return None
    prefix = (
        "check_cancelled(ctx)?;letwire=ObservationQueryArtifactWire::decode(bytes).map_err(artifact_refusal)?;"
    )
    read = "replay(&wire,expected_identity,ctx)?;"
    if (
        owner == "ObservationClaim" and fn.name == "from_artifact" and
        body == prefix + read + "Ok(Self{wire})"
    ) or (
        fn.name == "consume_observation_query_artifact" and body == prefix + "letconsumed=" + read +
        "Ok(ConsumedObservationClaim{identity:consumed.identity,operation:consumed.operation,"
        "inference_basis:consumed.inference_basis,result:consumed.result})"
    ):
        if _observation_replay(root):
            return "consumer", "Replays the artifact as the program of its claim's family and returns the verified observation"
        return None
    if (
        (owner == "ObservationClaim" and fn.name == "from_artifact_expecting" and
         body == "bind_retained(bytes,retained)?;Self::from_artifact(bytes,expected_identity,ctx)")
        or (fn.name == "consume_observation_query_artifact_expecting" and
            body == "bind_retained(bytes,retained)?;consume_observation_query_artifact(bytes,expected_identity,ctx)")
    ) and _local_function(root, source, "bind_retained") == (
        "antecedent_io::bind_retained_artifact(bytes,retained).map_err(|error|{ObservationQueryRefusal::of("
        'antecedent_core::reason_code!(""),"",antecedent_core::reason_details::observation_query::RETAINED_ARTIFACT_MISMATCH,'
        "error.to_string(),)})"
    ).replace(",)", ")"):
        return "consumer", "Binds the bytes to the retained artifact, then replays through the verified consumer"
    if fn.name in {"condition_on", "intervene_on", "observe_continuous"} and owner == "PreparedMechanismComposition":
        from rust_execution_audit import _closed_call
        from rust_execution_kernel_preparation import _calls

        target = "antecedent::PreparedMechanismComposition::observe"
        if (
            _closed_call(body, "self.observe") and body.startswith("self.observe(&ObservationRequest{")
            and body.endswith("},ctx)") and _definition_body(root, index, target, source)
            and _calls(raw) <= {
                "self.observe", "outcome.to_owned", "conditioning.to_vec", "Vec::new",
                "ContinuousAssignments::default", "interventions.to_vec", "interventions.is_empty",
                "observed.to_vec",
            }
        ):
            return "forwarded", "Constructs an observation request for the same receiving composition"
    return None


def _graph_preparation(root, body: str, name: str) -> bool:
    if name not in {"compile", "compile_from_masks"}:
        return False
    candidates = "Some(candidates)" if name == "compile_from_masks" else "None"
    if body != f"Self::compile_with_candidates(source,spec,{candidates},ctx)" or not _graph_gates(root)[0]:
        return False
    from rust_execution_kernel_preparation import _calls

    methods = _methods(root, _GRAPH)
    compile_body = methods.get("CompiledGraphImputation::compile_with_candidates", ())
    prepare = methods.get("CompiledGraphImputation::prepare_supported_atoms", ())
    if len(compile_body) != 1 or len(prepare) != 1:
        return False
    prohibited = {"run", "execute", "estimate", "evaluate", "prepare", "replay", "fit", "finish"}
    if any(
        call.split(".")[-1].split("::")[-1] in prohibited - {"finish"} or
        (call.endswith(".finish") and call != "schema.finish")
        for call in _calls(compile_body[0]) | _calls(prepare[0])
    ):
        return False
    compiler, atoms = _normalize(compile_body[0]), _normalize(prepare[0])
    return _ordered(
        atoms, "letprepared=matchstudy.prepare_deferred(ctx){",
        "atoms.push(RetainedAtomBinding{mask:mask.clone(),prepared});",
        "atom.prepared.retained_operation()", "ifoperations!=retained{returnErr(", "Ok((atoms,operations))",
    ) and _ordered(
        compiler,
        "letretained=retained_support_from_candidates(",
        "let(atoms,operations)=Self::prepare_supported_atoms(&source,spec,&retained.operations,&mutbudget,ctx)?;",
        "atoms:operations", "letlowered=lower(LoweringInput{", "atoms:atoms.clone()",
        "letprogram=*lowered.identity().as_bytes();",
        "GraphImputationSource::new(parts,program).map_err(invalid)?.encode()",
        "letcompiled=Self{source,source_digest,_lease:lease,atoms,lowered:Arc::new(lowered),source_bytes};",
        "let_admission=require_handle_support(ctx,&compiled)?;Ok(compiled)",
    ) and compiler.endswith("Ok(compiled)")


def _archive_decision(source: str, owner: str, body: str) -> bool:
    size = "antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx)"
    if not body.endswith("Ok(bytes)") or not _guard(body, f"bytes.len()>{size}"):
        return False
    if owner == "CompiledGraphImputationEffectDecision":
        return _guard(body, "result.lowered_program_identity!=self.lowered.identity()",
                      "replay.effect_draws()!=result.producer.effect_draws()") and _guard(
            body, "live.decision!=result.decision.decision", "live.chain.identity()!=result.decision.chain.identity()",
        ) and _ordered(
            body,
            "let_admission=super::graph_imputation::require_decision_support(ctx,self)?;",
            "letreplay=self.producer.replay(result.producer.receipt,ctx)?;",
            "letgraph=self.producer.export(&result.producer,ctx)",
            "letchain=compile_chain_decision(effect_chain(&replay,&self.quantity),self.decision.clone(),ctx)?;",
            "letlive=chain.execute(ctx)?;", "iflive.decision!=result.decision.decision||",
            "letexpected=graph.expectation();", "producer_source:graph.bytes().to_vec(),",
            "producer_program:expected.program,producer_data:expected.source,producer_receipt:expected.receipt,",
            "chain_artifact:chain.export(&result.decision,artifact_id)?",
            "program_identity:*self.lowered.identity().as_bytes()",
            "letbytes=antecedent_io::to_cbor(&wire)?;",
        )
    needed = ["result.producer.receipt!=live.producer.receipt",
              "result.lowered_program_identity!=self.lowered.identity()",
              "result.decision.decision!=live.decision.decision",
              "result.decision.chain.identity()!=live.decision.chain.identity()"]
    if owner != "CompiledGraphImputationWorldDecision":
        needed.append("result.producer.draws!=live.producer.draws")
    encoded = (
        ("chain:chain.export(&live.decision,artifact_id)?",
         "receipt:live.producer.receipt,program:*self.lowered.identity().as_bytes()")
        if source == _MAR else
        ("chain_artifact:chain.export(&live.decision,artifact_id)?",
         ("" if owner == "CompiledGraphImputationWorldDecision" else "producer_receipt:live.producer.receipt,")
         + "program_identity:*self.lowered.identity().as_bytes()")
    )
    return body.startswith("letlive=self.execute(ctx)?;if") and _guard(body, *needed) and _ordered(
        body,
        "letlive=self.execute(ctx)?;", "DecisionContractArtifact::new(self.decision.clone())?;",
        "letchain=compile_",
        ("paired_world_chain(&live.producer,&self.quantities,self.predictive)"
         if owner == "CompiledGraphImputationWorldDecision" else "effect_chain(&live.producer,&self.quantity)"),
        "self.producer.source_bytes().to_vec()", *encoded, f"ifbytes.len()>{size}", "Ok(bytes)",
    )


def _consume_transport(source: str, body: str) -> bool:
    wire_source = "wire.source" if source == _MAR else "wire.original_source"
    wire_program = "wire.program" if source == _MAR else "wire.program_identity"
    expected = "expected" if source == _MAR else "expected_program"
    receipt_field = "wire.receipt" if source == _MAR else "wire.producer_receipt"
    chain = "wire.chain" if source == _MAR else "wire.chain_artifact"
    if not (
        _guard(body, f"{wire_program}!=*{expected}.as_bytes()")
        and _guard(body, f"producer.source_bytes()!={wire_source}.as_slice()",
                   "original.program()!=*producer.lowered().identity().as_bytes()")
        and _guard(body, f"plan.lowered.identity()!={expected}")
        and _guard(body, f"live.producer.receipt!={receipt_field}")
        and _guard(body, "replay.chain.identity()!=live.decision.chain.identity()",
                   "replay.decision!=live.decision.decision")
        and body.endswith("Ok(live)")
    ):
        return False
    return _ordered(
        body,
        "antecedent_io::from_cbor(bytes)?;", f"{wire_program}!=*{expected}.as_bytes()",
        f"letoriginal=GraphImputationSource::decode(&{wire_source})",
        "letparts=original.parts();", "lettable=TabularData::from_f64_columns(",
        "letproducer=CompiledGraphImputation::compile_with_candidates(table,&spec,parts.candidates.as_deref(),ctx)?;",
        f"ifproducer.source_bytes()!={wire_source}.as_slice()||",
        "letplan=", f"ifplan.lowered.identity()!={expected}{{returnErr(",
        "letlive=plan.execute(ctx)?;", f"iflive.producer.receipt!={receipt_field}{{returnErr(",
        f"letreplay=consume_chain_decision(&{chain},Some(live.decision.lowered_program_identity),ctx)?;",
        "ifreplay.chain.identity()", "Ok(live)",
    )


def _consume_effect(root, source: str, raw: str, body: str, syntax: str, name: str) -> bool:
    world = name == "consume_graph_imputation_world_decision"
    expected = "expected" if world else "expected_program"
    if not (
        _graph_gates(root)[1]
        and _guard(body, f"wire.program_identity!=*{expected}.as_bytes()")
        and _guard(body, f"lowered.identity()!={expected}")
        and _guard(body, "replay.chain.identity()!=decision.chain.identity()", "replay.decision!=decision.decision")
        and _gate_binding(raw, r"super::graph_imputation::require_decision_route_support\(ctx,\s*lowered\.route\(\)\)", syntax)
    ):
        return False
    if world:
        if not _guard(body, "reading.program!=wire.producer_program", "reading.source!=wire.source_identity",
                      "reading.receipt!=wire.receipt"):
            return False
        inputs = ("letreading=ifletSome(cluster)=&wire.cluster_bootstrap{",
                  "ifreading.program!=wire.producer_program||", "letlowered=lower_paired_outer(")
        result_lowered, carry = "expected", "reading"
        result = "GraphImputationWorldDecisionResult"
    else:
        inputs = (
            "letexpectation=GraphImputationExpectation{program:wire.producer_program,source:wire.producer_data,"
            "receipt:wire.producer_receipt};",
            "letpoint=consume_graph_imputation(&wire.producer_source,expectation,ctx)?;",
            "letlowered=lower_outer(",
        )
        result_lowered, carry = "lowered.identity()", "point"
        result = "GraphImputationEffectDecisionResult"
    return _ordered(
        body,
        "antecedent_io::from_cbor(bytes)?;", f"wire.program_identity!=*{expected}.as_bytes()",
        *inputs, f"iflowered.identity()!={expected}{{returnErr(",
        "letpublication=super::graph_imputation::require_decision_route_support(ctx,lowered.route())?;",
        "letdecision=compile_", ".execute(ctx)?;",
        "letreplay=consume_chain_decision(&wire.chain_artifact,Some(decision.lowered_program_identity),ctx)?;",
        "ifreplay.chain.identity()!=decision.chain.identity()||replay.decision!=decision.decision{returnErr(",
        f"publication.finish(Ok({result}{{producer:{carry},decision,lowered_program_identity:{result_lowered},",
    )


def _candidate(source: str, fn, body: str) -> bool:
    if body.count("self.execute(ctx)") != 1:
        return False
    if source == _EFFECT:
        if fn.name == "predictive_calibration_candidate":
            return _ordered(
                body, "letresult=self.execute(ctx)?;", "letbase=self.predictive_calibration_basis()?;",
                "&result.producer.worlds", "&result.producer.probabilities",
                "rows.iter().map(|row|row[world]).collect()",
                "imputation_pooled_probability_interval_95(&values,tables,df_complete)",
                "order_statistic_interval_95(&values)",
            ) and body.endswith(
                "Ok(GraphImputationPredictiveCalibrationCandidate{result,world_intervals:intervals,coverage_bases,"
                "action_choice_basis:SemanticDigest::from_bytes(action.finish())})"
            )
        if fn.name == "reliability_candidate":
            return _ordered(
                body, "ifself.predictive{returnErr(", "letresult=self.execute(ctx)?;",
                "letmutvalues:Vec<f64>=result.producer.worlds.iter().map(|pair|pair[i]).collect();",
                "order_statistic_interval_95(&values)", "imputation_pooled_interval_95(&values,",
            ) and body.endswith(
                "Ok(GraphImputationWorldReliabilityCandidate{result,action_choice_basis,world_intervals:intervals,coverage_bases})"
            )
        return False
    if fn.name != "calibration_candidate":
        return False
    draws = "draws" if source == _MAR else "ordered"
    tail = {
        _MAR: "Ok(MarTransportCalibrationCandidate{result,interval,interval_basis,"
        "action_choice_basis:SemanticDigest::from_bytes(action.finish())})",
        _KERNEL: "Ok(GraphImputationKernelTransportCalibrationCandidate{result,interval,basis})",
        _TRANSPORT: "Ok(GraphImputationTransportCalibrationCandidate{result,interval,basis,owner})",
    }[source]
    return _ordered(
        body, "letresult=self.execute(ctx)?;", f"letmut{draws}=result.producer.draws.clone();",
        f"{draws}.sort_by(f64::total_cmp);", "letinterval=if",
        f"order_statistic_interval_95(&{draws})", "imputation_pooled_interval_95(&result.producer.draws,",
        "CalibrationBasis::new(",
    ) and body.endswith(tail)


def classify_handle_gate(root, index, fn, definition, body: str) -> dict | None:
    source = definition.source
    if source not in {_GRAPH, _WIRE, _OBSERVATION, _FITTED_MEASUREMENT, *_DECISIONS} or not _no_other_success(body):
        return None
    syntax = lex((root / source).read_text(encoding="utf-8")).kept_skeleton
    owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
    compact = _normalize(body)
    matched = None
    if source in {_OBSERVATION, _FITTED_MEASUREMENT}:
        matched = _observation(root, index, source, owner, fn, body, syntax)
    elif fn.name == "execute" and source in {_GRAPH, *_DECISIONS} and _graph_publisher(
        root, owner, source, syntax, body,
    ):
        matched = "computed", "The retained graph-imputation handle publishes through its shared typed gate"
    elif source == _GRAPH:
        if _graph_preparation(root, compact, fn.name):
            matched = "prepared", "Compiles admissible atoms as deferred children and seals them into the returned handle"
        elif fn.name == "replay" and _guard(compact, "result.receipt!=expected") and _ordered(
            compact, "letresult=self.execute(ctx)?;", "ifresult.receipt!=expected{returnErr(", "Ok(result)",
        ) and compact.endswith("Ok(result)"):
            matched = "consumer", "Reexecutes the bound plan and compares the independently retained result receipt"
    elif source == _WIRE:
        if fn.name == "consume" and _graph_source_consumer(root, body, compact, definition, syntax):
            matched = "consumer", "Replays and checks independent program, source and numerical result identities"
        if fn.name == "export" and owner == "CompiledGraphImputation" and _guard(
            compact, "point.program!=*self.lowered.identity().as_bytes()", "point.source!=self.source_digest",
        ) and compact.endswith(
            "letexpected=GraphImputationExpectation{program:point.program,source:point.source,receipt:point.receipt};"
            "Ok(GraphImputationArtifact{bytes:Arc::clone(&self.source_bytes),expected,_lease:lease})"
        ):
            matched = "consumer", "Returns the retained source bytes and the checked execution identity"
    elif fn.name == "export" and _archive_decision(source, owner, compact):
        matched = "forwarded", "Archives the verified live decision and the source that produced it"
    elif fn.name.startswith("consume_") and (
        _consume_effect(root, source, body, compact, syntax, fn.name) if source == _EFFECT
        else _consume_transport(source, compact)
    ):
        matched = "consumer", "Binds the independently held program and compares the replayed source and decision"
    elif _candidate(source, fn, compact):
        matched = "consumer", "Uses the gated result's draws and retained declaration to form a prospective assay"
    if matched:
        disposition, witness = matched
        return dict(disposition=disposition, source=source, witness=witness)
    return None
