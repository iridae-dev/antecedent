"""Verify archive and replay boundaries that reuse compiled kernel results."""

from __future__ import annotations

import re

from test_evidence import rust_items

_KERNEL = "crates/antecedent/src/analysis/kernel_programs/"
_PATH = "antecedent::analysis::kernel_programs::"
_REQUESTS = {
    "bridge_images": ("CompiledBridgeImage", "BridgeImageRequest", "StoredBridgeImage"),
    "patient_surrogate": (
        "CompiledPatientSurrogate", "PatientSurrogateRequest", "StoredPatientSurrogate",
    ),
}


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _local_function(root, source: str, name: str) -> str:
    from rust_execution_audit import _top_level_semicolons

    masked, items = rust_items(root / source)
    skeleton = masked.skeleton
    bodies = [skeleton[item.body[0] + 1:item.body[1] - 1]
              for item in items if item.kind == "fn" and item.name == name
              and _top_level_semicolons(skeleton[:item.start]) is not None]
    return _compact(bodies[0]) if len(bodies) == 1 else ""


def _definition_body(root, index, path: str, source: str) -> str:
    from rust_execution_audit import _method_body

    definitions = index.resolve(path, source=source)
    if len(definitions) != 1:
        return ""
    try:
        return _method_body(definitions[0].text(root), definitions[0].name) or ""
    except (OSError, ValueError):
        return ""


def _archives_result(body: str) -> bool:
    return bool(re.fullmatch(
        r"letresult=self\.execute\(ctx\)\?;"
        r"letbytes=self\.0\.input\(\)\.export\(&result,self\.lowered\(\)\.identity\(\),"
        r"artifact_id(?:,ctx)?\)\?;Ok\(\(bytes,result\.identity\(\)\)\)",
        body,
    ))


def _prepares_threshold(body: str, compiler: str) -> bool:
    from rust_execution_audit import _top_level_semicolons

    if body != (
        "self.0.input().require_interval()?;"
        "Study::compile_bridge_image(BridgeImageRequest::IntervalThreshold{"
        "interval:Box::new(self.0.input().clone()),quantity,threshold,},ctx,)"
    ):
        return False
    separators = _top_level_semicolons(compiler)
    if separators is None or len(separators) != 2:
        return False
    shape, identity = separators
    declaration = compiler[:shape].strip()
    if not declaration.startswith("let shape = match &request {"):
        return False
    # The shape match may validate the declared interval and reject unusable
    # draws. A numerical call in any arm must leave preparation unclassified.
    calls = set(re.findall(r"\b[A-Za-z_]\w*(?=\s*\()", declaration))
    return calls <= {"TrialConfidence", "require_interval", "Some", "Err",
                     "Mapping", "draws_unusable", "semantic", "into"} and (
        _compact(compiler[shape + 1:identity]) == "letidentity=request.input_identity()?"
        and _compact(compiler[identity + 1:]) ==
        "Ok(CompiledBridgeImage(KernelProgram::compile(&shape,request,identity.as_bytes(),ctx)?))"
    )


def _verified_replay(root, source: str, module: str, body: str) -> bool:
    if module == "bridge_images":
        return body == (
            "let(request,binding)=StoredBridgeImage::open_with_context(bytes,program,result,ctx)?"
            ".into_parts();Ok(replay_stored_image(request,&binding,ctx)?.1)"
        ) and _local_function(root, source, "replay_stored_image") == (
            "letplan=Study::compile_bridge_image(request,ctx)?;letpublication=plan.0.gate(ctx)?;"
            "letprogram=plan.lowered().identity();letlive=plan.0.input().replay_image(ctx)?;"
            "let_readout=live.admit_readout(ctx)?;binding.verify(program,&live)?;"
            "ifctx.cancellation.is_cancelled(){"
            "returnErr(BridgeImageError::from(antecedent_io::IoError::StreamCancelled).into());}"
            "publication.finish(Ok((program,live)))"
        )
    return body == (
        "let_lease=ctx.admit_scratch(1,(bytes.len()asu64).saturating_mul(4)).map_err(|_|{"
        "ifctx.cancellation.is_cancelled(){PatientSurrogateError::Cancelled}"
        "else{PatientSurrogateError::Resource}})?;"
        "consume_stored(&StoredPatientSurrogate::open(bytes,program,result)?,ctx)"
    ) and _local_function(root, source, "consume_stored") == (
        "letcompiled=Study::compile_patient_surrogate(stored.request.clone(),ctx)?;"
        "letresult=compiled.execute(ctx)?;stored.verify(compiled.lowered().identity(),&result)?;"
        "Ok(result)"
    )


def classify_kernel_artifact(root, index, fn, definition, body: str) -> dict | None:
    from _rust_source import lex
    from rust_execution_audit import _gated_output

    source = definition.source
    module = source.removeprefix(_KERNEL).removesuffix(".rs")
    if module not in _REQUESTS or source != _KERNEL + module + ".rs":
        return None
    owner, request, stored = _REQUESTS[module]
    path = f"{_PATH}{module}::{owner}"
    syntax = lex((root / source).read_text(encoding="utf-8")).kept_skeleton
    if (not re.search(rf"\bstruct\s+{owner}\(KernelProgram<{request}>\);", syntax)
            or not re.search(rf"\bpub use antecedent_io::\w+::\{{[^}}]*\b{request}\b[^}}]*\b{stored}\b", syntax)):
        return None
    kind = "forwarded"
    compact = _compact(body)
    if fn.audit_key == f"{path}::compile_threshold" and module == "bridge_images":
        compiler = _definition_body(root, index, "antecedent::Study::compile_bridge_image", source)
        if not _prepares_threshold(compact, compiler):
            return None
        kind = "prepared"
        witness = "Compiles a threshold against the retained interval declaration"
    elif fn.audit_key in {f"{path}::export", f"{path}::export_with_identity"}:
        execution = _definition_body(root, index, f"{path}::execute", source)
        if not _gated_output(execution, syntax, path):
            return None
        if fn.name == "export":
            if compact != "Ok(self.export_with_identity(artifact_id,ctx)?.0)":
                return None
            compact = _compact(_definition_body(root, index, f"{path}::export_with_identity", source))
        if not _archives_result(compact):
            return None
        witness = "Serializes the result of the existing compiler execution with its program identity"
    elif fn.audit_key == f"{_PATH}{module}::consume_{module.removesuffix('s')}":
        if not _verified_replay(root, source, module, compact):
            return None
        kind = "consumer"
        witness = "Replays retained inputs and verifies the expected program and numerical result"
    else:
        return None
    return dict(disposition=kind, source=source, witness=witness)
