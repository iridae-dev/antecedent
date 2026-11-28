"""Check joint-panel publication at a compiler-located facade method."""
from __future__ import annotations

import re

from test_evidence import _match_bracket, rust_items


_PANEL = "crates/antecedent/src/analysis/joint_panel"
_ENTRY = r"(?:(?:compiled|super)::)?Entry::Public"
_TYPED_SCOPES = {
    "PreparedStudy<JointPanelState>": r"self\.enter_publication\(ENTRY,ctx,?\)",
    "JointPanelResult": r"prepared\.enter_publication\(ENTRY,ctx,?\)",
    "PreparedJointDesign": r"ENTRY\.enter_publication\(ctx,&self\.program,?\)",
    "PreparedNativeJointDesign": r"ENTRY\.enter_publication\(ctx,&self\.program,?\)",
}
_PUBLIC_SCOPES = {
    "JointPanelResult": (r"lowered", r"letlowered=experiment_program\("),
    "PreparedStudy<PanelExperimentState>": (r"self\.state\.lowered", None),
    "PreparedJointPanelImputation": (r"self\.program", None),
    "PreparedRandomizedSelection": (r"self\.lowered", None),
    "PreparedInstrumentedSelection": (r"self\.lowered", None),
}
_HANDLE = r"self\.program\.enter\(ctx,?\)"


def _compact(body: str) -> str:
    return re.sub(r"\s+", "", body)


def _typed_item(root, source: str, name: str, owner: str):
    """Resolve one inherent helper under a known type, excluding overloads."""
    from rust_execution_audit import _top_level_semicolons

    skel, items = rust_items(root / source)
    code = skel.skeleton
    found = []
    for item in items:
        if item.kind != "fn" or item.name != name:
            continue
        # Select the containing top-level impl. The prefix to a matching impl is
        # closed, and the method sits immediately inside that impl.
        for match in re.finditer(r"\bimpl\s+([^{}]+)\{", code[:item.start]):
            if _compact(match.group(1)) != owner:
                continue
            if (_top_level_semicolons(code[:match.start()]) is None
                    or _top_level_semicolons(code[match.end():item.start]) is None):
                continue
            found.append(code[item.body[0] + 1:item.body[1] - 1])
    return found[0] if len(found) == 1 else ""


def _panel_gate(root) -> bool:
    measured = _compact(_typed_item(root, _PANEL + "/compiled.rs", "enter_publication", "Entry"))
    return measured == (
        "letscoped=self.enter(ctx,program)?;"
        "letpublication=ifself==Self::Public{gate_named_program(&scoped,program.route())"
        ".map_err(|refusal|JointPanelError::Compiler(CausalError::from(refusal)))?}"
        "else{ProgramPublication::nested()};Ok((scoped,publication))"
    ) and _compact(_typed_item(root, _PANEL + "/compiled.rs", "enter", "Entry")) == (
        "self.admit(ctx)?;Ok(ctx.enter_lowered_dispatch(program.identity()))"
    )


def _publishes(body: str, gate: str, *, imputation: bool = False) -> bool:
    from rust_execution_audit import _closed_call, _top_level_semicolons

    # Check the binding and both scope boundaries against the original lexical
    # body before compacting. Reassignments, early successes, and discarded
    # publication values must leave the method outstanding.
    binding = list(re.finditer(r"\blet\s+\(\s*scoped\s*,\s*publication\s*\)\s*=", body))
    finish = list(re.finditer(r"\bpublication\s*\.\s*finish\s*\(", body))
    if len(binding) != 1 or len(finish) != 1:
        return False
    start, end = binding[0].span()
    tail = finish[0].start()
    separators = _top_level_semicolons(body)
    if separators is None or (_top_level_semicolons(body[:start]) is None
                              or _top_level_semicolons(body[:tail]) is None):
        return False
    assignment_end = next((index for index in separators if index >= end), -1)
    if not end <= assignment_end < tail:
        return False
    capture = _compact(body[end:assignment_end])
    if not re.fullmatch(gate + r"(?:\.map_err\(compiler_refusal\))?\?", capture):
        return False
    outward = body
    if imputation:
        # These early returns are from the fitted-child callback only. The
        # enclosing public method must still pool results and finish its token.
        child = re.search(r"\bmultiple_imputation::run_vector\(\s*&self.imputer,\s*ctx,\s*\|table,\s*ctx\|\s*\{", body)
        if child:
            child_end = _match_bracket(body, child.end() - 1)
            if child_end < 0:
                return False
            outward = body[:child.end()] + body[child_end:]
    if (re.search(r"\breturn\b(?!\s+Err\s*\()", outward)
            or re.search(r"\bpublication\b", body[assignment_end:tail])
            or not body[:tail].rstrip().endswith((";", "}"))):
        return False
    return _closed_call(_compact(body[tail:]), "publication.finish")


def _wrapper(root, source: str, owner: str, body: str) -> bool:
    call = re.fullmatch(r"self\.(\w+)\(" + _ENTRY + r",\w+(?:,\w+)*,?\)", _compact(body))
    if call is None or owner not in _TYPED_SCOPES:
        return False
    # Demand value-preserving delegation to a single inherent helper and trace
    # its typed handle, including the retargeted rather than original program.
    helper_body = _typed_item(root, source, call[1], owner)
    if owner in {"PreparedStudy<JointPanelState>", "JointPanelResult"} and _compact(_typed_item(
        root, _PANEL + ".rs", "enter_publication", "PreparedStudy<JointPanelState>"
    )) != "entry.enter_publication(ctx,&self.state.lowered)":
        return False
    if owner == "JointPanelResult" and not _compact(helper_body).startswith(
        "letprepared=self.program.retarget_entry(entry,worlds,target,ctx)?;"
    ):
        return False
    return _publishes(helper_body, _TYPED_SCOPES[owner].replace("ENTRY", "entry"))


def _search_handle(root, source: str, owner: str) -> bool:
    skel, _ = rust_items(root / source)
    if not re.search(r"\bstruct\s+" + re.escape(owner) + r"\s*\{[^}]*\bprogram\s*:\s*SearchProgram\b",
                     skel.skeleton):
        return False
    defining_source = _PANEL + "/search.rs"
    defining_skel, _ = rust_items(root / defining_source)
    return bool(re.search(r"\bstruct\s+SearchProgram\s*\{[^}]*\blowered\s*:\s*Arc<LoweredProgram>",
                          defining_skel.skeleton)) and _compact(_typed_item(
        root, defining_source, "enter", "SearchProgram"
    )) == "Entry::Public.enter_publication(ctx,&self.lowered)"


def _native_entry_binding(root, source: str) -> bool:
    skel, _ = rust_items(root / source)
    code = skel.skeleton
    if re.search(r"\b(?:struct|enum|type|mod)\s+Entry\b", code):
        return False
    return bool(re.search(
        r"\buse\s+(?:(?:super::|crate::analysis::joint_panel::)?compiled::"
        r"(?:Entry\b|\{[^}]*\bEntry\b)|super::\{[^}]*\bcompiled\b)",
        code,
    )) or (source == _PANEL + "/experiment/joint.rs"
           and _native_entry_binding(root, _PANEL + "/experiment.rs"))


def _public_scope(root, source: str, owner: str, body: str) -> bool:
    spec = _PUBLIC_SCOPES.get(owner)
    if spec is None:
        return False
    field, origin = spec
    if origin is not None and (
        not re.match(origin, _compact(body))
        or len(re.findall(r"\blet\s+(?:mut\s+)?lowered\b", body)) != 1
        or re.search(r"\blowered\s*=(?!=)", re.sub(r"\blet\s+lowered\s*=", "", body))
    ):
        return False
    return _native_entry_binding(root, source) and _publishes(
        body, _ENTRY + r"\.enter_publication\(ctx,&" + field + r",?\)",
        imputation=owner == "PreparedJointPanelImputation",
    )


def _stored_panel_output(body: str, owner: str, name: str) -> str | None:
    compact = _compact(body)
    if owner == "JointPanelResult":
        codec = "antecedent_io::joint_panel_artifact::"
        if name == "export" and re.fullmatch(
            re.escape(codec + "encode_panel_execution(self.artifact_program()?,&self.point,&self.draws,ctx")
            + r",?\)", compact,
        ):
            return "Encodes the retained compiled artifact and its existing fitted output"
        if name == "consume_current" and compact == (
            f"letreplay={codec}consume_panel_execution(bytes,ctx)?;"
            "ifreplay.program().identity()?!=self.artifact_program()?.identity()?"
            "{returnErr(PanelArtifactError::Mismatch);}Ok(self.clone())"
        ):
            return "Replays the fitted artifact against the caller's current compiled identity"
    if owner == "PanelExperimentResult":
        codec = "antecedent_io::joint_panel_experiment_artifact::"
        if name == "export" and re.fullmatch(
            re.escape(codec + "encode_panel_experiment(self.artifact_program(ledger)?,&self.law,ctx")
            + r",?\)", compact,
        ):
            return "Encodes the retained experiment law with its live ledger binding"
        if name == "consume_current" and compact == (
            "self.validate_current(ledger).map_err(|error|{"
            "antecedent_io::joint_panel_artifact::PanelArtifactError::Invalid(error.to_string())})?;"
            f"letreplay={codec}consume_panel_experiment(bytes,ctx)?;"
            "ifreplay.program().identity()?!=self.artifact_program(ledger)?.identity()?"
            "||replay.dependency_identity()!=self.dependency"
            "{returnErr(antecedent_io::joint_panel_artifact::PanelArtifactError::Mismatch);}Ok(self.clone())"
        ):
            return "Replays the experiment and verifies the live authority, program and dependency"
    return None


def _prepares(root, source: str, owner: str, body: str) -> bool:
    if source != _PANEL + ".rs":
        return False
    handle = "PreparedStudy<JointPanelState>"
    compact = _compact(body)
    if owner == "Study":
        two = _compact(_typed_item(root, source, "compile_joint_panel_with_policy", handle))
        if compact in {
            "PreparedStudy::<JointPanelState>::compile_joint_panel(data,request,ctx)",
            "PreparedStudy::<JointPanelState>::compile_joint_panel_with_policy(data,request,missing,ctx,)",
        }:
            plain = _typed_item(root, source, "compile_joint_panel", handle)
            return _prepares(root, source, handle, plain) and _prepares(root, source, handle, two)
        return False
    if owner != handle:
        return False
    if compact == "Self::compile_joint_panel_with_policy(source,request,PanelMissingPolicy::Refuse,ctx)":
        return _prepares(root, source, handle, _typed_item(
            root, source, "compile_joint_panel_with_policy", handle,
        ))
    if compact != "Self::compile_joint_panel_entry(Entry::Public,source,request,missing,ctx)":
        return False
    compile_body = _compact(_typed_item(root, source, "compile_joint_panel_entry", handle))
    if compile_body != (
        "entry.admit(ctx)?;source::check_cancelled(ctx)?;"
        "letbytes=source::source_quote(&source,&request)?;source::check_memory(ctx,bytes)?;"
        "letretention=Arc::new(ctx.acquire_admission(0,bytes)"
        ".map_err(|error|engine::PanelError::Resource(error.to_string()))?,);"
        "let(data,identity,accounting)=source::adapt(&source,&request,missing,ctx)?;"
        "Self::lower(source,Arc::new(data),identity,Arc::new(accounting),request,"
        "Arc::new(FitCache::default()),retention,ctx,)"
    ):
        return False
    # These are validation, source metadata and lowering calls only. Check
    # the retained state, including its empty fit cache from the caller, and
    # decline if the constructor starts to compute something else.
    lower = _compact(_typed_item(root, source, "lower", handle))
    return lower == (
        "source::check_cancelled(ctx)?;engine::validate_fit_options(&data,&request.options)?;"
        "letoptions_identity=request.options.identity(&data)?;"
        "letprograms=request.worlds.iter().map(|world|world.program.clone()).collect::<Vec<_>>();"
        "engine::validate_panel_programs(&data,&programs)?;"
        "ifletSome(spec)=&request.temporal{ifdata.is_weighted()||data.has_excluded_periods(){"
        'returnErr(engine::PanelError::Invalid("".into(),).into());}'
        "engine::time_varying::validate_temporal_spec(&data,spec)?;}"
        "contracts::validate_target(source.schema(),&request)?;"
        "let(identification,attempts)=contracts::compile_support(&data,&request)?;"
        "letphysical=source::physical_choice(&data)?;"
        "letlowered=lower_program(&request,&identification,source_identity,options_identity,&data)?;"
        "Ok(Self{state:JointPanelState{source,data,request:Arc::new(request),source_identity,"
        "options_identity,identification:Arc::new(identification),attempts:attempts.into(),"
        "physical,lowered,fits,static_source:None,source_retention,program_retention:None,accounting,},})"
    )


def classify_joint_panel(root, fn, definition, body: str) -> dict | None:
    source = definition.source
    if source != _PANEL + ".rs" and not source.startswith(_PANEL + "/"):
        return None
    owner = re.sub(r"(?:\w+::)+", "", fn.impl_owner or "")
    try:
        if witness := _stored_panel_output(body, owner, fn.name):
            return dict(source=source, witness=witness, disposition="consumer")
        if _prepares(root, source, owner, body):
            return dict(
                source=source, disposition="prepared",
                witness="Validates the request and retains its checked lowering with an empty fit cache",
            )
        if "publication" not in body and not re.fullmatch(r"self\.\w+\(.*", _compact(body)):
            return None
        if not _panel_gate(root):
            return None
        if (_public_scope(root, source, owner, body)
                or (_native_entry_binding(root, source) and _wrapper(root, source, owner, body))
                or (_publishes(body, _HANDLE) and _search_handle(root, source, owner))):
            return dict(
                source=source, disposition="computed",
                witness="The exact lowered joint-panel program gates and publishes the successful return",
            )
    except (OSError, ValueError):
        return None
    return None
