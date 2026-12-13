"""Check joint-panel publication at a compiler-located facade method."""
from __future__ import annotations

import re

from _rust_digest import compact as _compact
from rust_execution_joint_panel_reviews import PREFERENCE_DESIGN, classify_reviewed_panel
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
_PREPARED = "PreparedStudy<JointPanelState>"
_TYPED_GATE = r"\.enter_publication\(" + _ENTRY + r",ctx,?\)"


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
            if re.sub(r"(?:\w+::)+", "", _compact(match.group(1))) != owner:
                continue
            if (_top_level_semicolons(code[:match.start()]) is None
                    or _top_level_semicolons(code[match.end():item.start]) is None):
                continue
            found.append(code[item.body[0] + 1:item.body[1] - 1])
    return found[0] if len(found) == 1 else ""


def _free_item(root, source: str, name: str) -> str:
    from rust_execution_audit import _top_level_semicolons

    skel, items = rust_items(root / source)
    code = skel.skeleton
    found = [code[item.body[0] + 1:item.body[1] - 1] for item in items
             if item.kind == "fn" and item.name == name
             and _top_level_semicolons(code[:item.start]) is not None]
    return found[0] if len(found) == 1 else ""


def _panel_gate(root) -> bool:
    measured = _compact(_typed_item(root, _PANEL + "/compiled.rs", "enter_publication", "Entry"))
    return measured == (
        "letscoped=self.enter(ctx,program)?;"
        "letadmitted=ifmatches!(self,Self::Public|Self::Replay){gate_named_program(&scoped,program.route())"
        ".map_err(|refusal|JointPanelError::Compiler(CausalError::from(refusal)))?}"
        "else{ProgramPublication::nested()};"
        "letpublication=ifself==Self::Replay{ProgramPublication::nested()}else{admitted};"
        "Ok((scoped,publication))"
    ) and _compact(_typed_item(root, _PANEL + "/compiled.rs", "enter", "Entry")) == (
        "self.admit(ctx)?;Ok(ctx.enter_lowered_dispatch(program.identity()))"
    )


def _publishes(body: str, gate: str, *, imputation: bool = False, ranking: bool = False) -> bool:
    from rust_execution_audit import _closed_call, _top_level_semicolons

    # Check the binding and both scope boundaries against the original lexical
    # body before compacting. Reassignments, early successes, and discarded
    # publication values must leave the method outstanding.
    first = r"program\s*,\s*" if ranking else ""
    binding = list(re.finditer(r"\blet\s+\(\s*" + first + r"scoped\s*,\s*publication\s*\)\s*=", body))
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
            or re.search(r"\bscoped\s*=(?!=)", body[assignment_end:])
            or not re.search(r"\bscoped\b", body[assignment_end:])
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
    if (
        source == _PANEL + ".rs"
        and owner == _PREPARED
        and call[1] == "estimate_entry"
        and _compact(helper_body)
        == "self.estimate_with_diagnostics_entry(entry,ctx,false).map(|(result,_)|result)"
    ):
        # The ordinary estimate projects the result from the shared publishing
        # operation. Require its exact projection before following that helper.
        helper_body = _typed_item(root, source, "estimate_with_diagnostics_entry", owner)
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


def _entry_wrapped_output(root, source: str, owner: str, name: str, body: str) -> bool:
    """Public selection and certificate execution share their kernels with replay."""
    if name != "execute" or not _native_entry_binding(root, source):
        return False
    if owner == "JointPanelCertifiedSearch":
        args, field = "options", r"self\.program\.lowered"
        if not _search_handle(root, source, owner):
            return False
    elif owner in {"PreparedRandomizedSelection", "PreparedInstrumentedSelection"}:
        args, field = "repetitions,tie_tolerance", r"self\.lowered"
    else:
        return False
    wrapper = r"self\.execute_entry\(" + _ENTRY + "," + args + r",ctx,?\)"
    if not re.fullmatch(wrapper, _compact(body)):
        return False
    helper = _typed_item(root, source, "execute_entry", owner)
    return _publishes(helper, r"entry\.enter_publication\(ctx,&" + field + r",?\)")


def _native_entry_binding(root, source: str) -> bool:
    skel, _ = rust_items(root / source)
    code = skel.skeleton
    if re.search(r"\b(?:struct|enum|type|mod)\s+Entry\b", code):
        return False
    if source == _PANEL + "/search/certified.rs" and re.search(
        r"\buse\s+super::\{[^}]*\bEntry\b", code,
    ):
        return _native_entry_binding(root, _PANEL + "/search.rs")
    return bool(re.search(
        r"\buse\s+(?:(?:(?:super::)+|crate::analysis::joint_panel::)?compiled::"
        r"(?:Entry\b|\{[^}]*\bEntry\b)|super::\{[^}]*\bcompiled\b)",
        code,
    )) or (
        source.startswith(_PANEL + "/experiment/")
        and (re.search(r"\buse\s+super::\{[^}]*\bEntry\b", code)
             or "super::Entry::Public" in code)
        and _native_entry_binding(root, _PANEL + "/experiment.rs")
    )


def _panel_response_scope(root, owner: str, name: str, body: str) -> bool:
    """Tie projections and explanations to the retained or explicitly retargeted handle."""
    if _compact(_typed_item(root, _PANEL + ".rs", "enter_publication", _PREPARED)) != (
        "entry.enter_publication(ctx,&self.state.lowered)"
    ):
        return False
    if owner == _PREPARED:
        return name == "estimate_projected" and _publishes(body, r"self" + _TYPED_GATE)
    if owner != "JointPanelResult":
        return False
    if name in {"project_frozen_streamed", "attempt_explanation"}:
        receiver = "self.program" if name == "project_frozen_streamed" else "self.prepared()"
        if len(re.findall(r"\blet\s+(?:mut\s+)?prepared\b", body)) != 1 or not re.search(
            r"\blet\s+prepared\s*=\s*" + re.escape(receiver) + r"\.retarget\(worlds,\s*target,\s*ctx\)\?;",
            body,
        ):
            return False
        return _publishes(body, r"prepared" + _TYPED_GATE)
    if name == "project_streamed":
        return _publishes(body, r"self\.program" + _TYPED_GATE)
    return _compact(_typed_item(root, _PANEL + ".rs", "prepared", owner)) == "&self.program" and (
        _publishes(body, r"self\.prepared\(\)" + _TYPED_GATE)
    )


def _design_reference_scope(root, owner: str, name: str, body: str) -> bool:
    if owner != "JointDesignResult" or name not in {
        "decompose_reference_components", "decompose_population_reference",
    }:
        return False
    source = _PANEL + "/designs.rs"
    if (
        _compact(_typed_item(root, source, "prepared", owner)) != "&self.prepared"
        or _compact(_typed_item(root, source, "lowered", "PreparedJointDesign")) != "&self.program"
    ):
        return False
    return _publishes(body, _ENTRY + r"\.enter_publication\(ctx,self\.prepared\(\)\.lowered\(\),?\)")


def _experiment_scope(root, source: str, owner: str, name: str, body: str) -> bool:
    experiment = _PANEL + "/experiment"
    if source.startswith(experiment + "/") and name in {
        "condition", "condition_experiment", "condition_native_experiment",
    }:
        origin = {
            "JointLawExperimentResult": "Self::condition_program(parent,&update)?;",
            "JointDesignResult": "JointLawExperimentResult::condition_program(self.program_identity(),&update)?;",
            "NativeJointDesignResult": "experiment_program(ExperimentOperation::NativeCondition,",
        }.get(owner)
        entry = _ENTRY
        if owner == "NativeJointDesignResult":
            if _compact(body) != "self.condition_native_entry(Entry::Public,binding,request,ledger,ctx)":
                return False
            body = _typed_item(root, source, "condition_native_entry", owner)
            entry = "entry"
        return bool(
            origin and len(re.findall(r"\blet\s+(?:mut\s+)?lowered\b", body)) == 1
            and "letlowered=" + origin in _compact(body)
            and _native_entry_binding(root, source)
            and _publishes(body, entry + r"\.enter_publication\(ctx,&lowered,?\)")
        )
    if name not in {"rank_next_samples", "rank_next_studies"} or not source.startswith(experiment):
        return False
    helper = _compact(_typed_item(root, experiment + ".rs", "enter_ranking", "ConditionedLaw"))
    if not helper.endswith(
        "letprogram=lower(ExperimentOperation::RankNext,self.program,"
        "SemanticDigest::from_bytes(catalog.finish()),self.bytes,Some(decision),)?;"
        "let(scoped,publication)=Entry::Public.enter_publication(ctx,&program)?;"
        "Ok((program.identity(),scoped,publication))"
    ):
        return False
    if owner == "PanelJointExperimentResult":
        conditioned = "component"
    elif owner in {"JointLawExperimentResult", "NativeJointExperimentResult", "PanelExperimentResult"}:
        conditioned = ""
    else:
        return False
    arguments = r"&samples,&regimes" if name == "rank_next_studies" else r"candidates,&\[\]"
    return _publishes(
        body, r"self\.conditioned\(" + conditioned + r"\)\.enter_ranking\(ctx,problem,"
        + arguments + r",replicates,?\)", ranking=True,
    )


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
    handle = _PREPARED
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
        'returnErr(engine::PanelError::Invalid(format!("","")).into());}'
        "engine::time_varying::validate_temporal_spec(&data,spec)?;}"
        "contracts::validate_target(source.schema(),&request)?;"
        "let(identification,attempts)=contracts::compile_support(&data,&request)?;"
        "letphysical=source::physical_choice(&data)?;"
        "letlowered=lower_program(&request,&identification,source_identity,options_identity,&data)?;"
        "Ok(Self{state:JointPanelState{source,data,request:Arc::new(request),source_identity,"
        "options_identity,identification:Arc::new(identification),attempts:attempts.into(),"
        "physical,lowered,fits,static_source:None,source_retention,program_retention:None,accounting,},})"
    )


def _prepares_derived_panel(root, source: str, owner: str, name: str, body: str) -> str | None:
    compact = _compact(body)
    if source == _PANEL + ".rs" and owner == _PREPARED:
        if name == "refit_data" and compact == (
            "letmutrequest=(*self.state.request).clone();request.options=options;"
            "letmutprepared=Self::compile_joint_panel_with_policy(data,request,self.state.accounting.policy,ctx,)?;"
            "prepared.state.fits=Arc::clone(&self.state.fits);Ok(prepared)"
        ) and _prepares(root, source, owner, _typed_item(root, source, "compile_joint_panel_with_policy", owner)):
            return "Recompiles against the new data and options and reuses the dependency-keyed fit cache"
        if name == "retarget" and compact == "self.retarget_entry(Entry::Public,worlds,target,ctx)":
            retarget = _compact(_typed_item(root, source, "retarget_entry", owner))
            if retarget == (
                "entry.admit(ctx)?;source::check_cancelled(ctx)?;"
                "letbytes=source::retarget_quote(self.request(),&worlds,&target)?;"
                "source::check_memory(ctx,bytes)?;letretention=Arc::new(ctx.acquire_admission(0,bytes)"
                ".map_err(|error|engine::PanelError::Resource(error.to_string()))?,);"
                "letoriginal=self.request();letrequest=JointPanelRequest{columns:original.columns.clone(),"
                "interactions:original.interactions.clone(),seasons:original.seasons,lag_order:original.lag_order,"
                "options:original.options.clone(),family:original.family.clone(),worlds,target,"
                "assignment:original.assignment.clone(),temporal:original.temporal.clone(),};"
                "letmutnext=Self::lower(self.state.source.clone(),Arc::clone(&self.state.data),"
                "self.state.source_identity,Arc::clone(&self.state.accounting),request,"
                "Arc::clone(&self.state.fits),Arc::clone(&self.state.source_retention),ctx,)?;"
                "next.state.program_retention=Some(retention);Ok(next)"
            ) and _prepares(root, source, owner, _typed_item(root, source, "compile_joint_panel_with_policy", owner)):
                return "Lowers the new worlds and target over the existing source and fit cache"
    if (
        (source, owner, name) == (_PANEL + '/selection/instrumented.rs', 'InstrumentedSelectionRequest', 'compile')
        and compact == 'Entry::Public.admit(ctx).map_err(compiler_refusal)?;letencoded=antecedent_io::convert::to_cbor(self).map_err(super::codec)?;letidentity=SemanticDigest::from_bytes(CanonicalWriter::digest_bytes(IDENTITY_TAG,&encoded));letlowered=lower_selection(SearchOperation::InstrumentedSelection,identity,encoded.len(),0,self.restrictions.len()+usize::from(self.budget.is_some()),&self.utility_units,)?;Ok(PreparedInstrumentedSelection{request:Arc::new(self.clone()),identity,lowered:Arc::new(lowered),})'
    ):
        return "Retains the checked selection lowering for later execution"
    if name == "compile" and owner in {"PreparedJointDesign", "PreparedNativeJointDesign"}:
        if owner == "PreparedJointDesign":
            if compact != "Self::compile_as(target,proof,ctx,DesignEncoding::Current)":
                return None
            compact = _compact(_typed_item(root, source, "compile_as", owner))
            kernel = "letpoint=execute_world_recipe(&proof.recipe,&JointDesignInference::Frequentist,&scoped)?;"
        else:
            kernel = (
                "letpoint=recipe.execute_native(&JointDesignInference::Frequentist,&scoped)"
                ".map_err(|error|super::execution_failure(&scoped,error))?;"
            )
        if (
            compact.startswith("Entry::Public.admit(ctx)?;")
            and "letprogram=Arc::new(design_lowering::lower(" in compact
            and compact.count("letpoint=") == 1
            and "let(scoped,_admission)=Entry::Public.enter_publication(ctx,&program)?;" + kernel in compact
            and re.search(r"Ok\(Self\{[^{}]*point:Arc::new\(point\),program,_lease:lease,\}\)$", compact)
            and _panel_gate(root)
        ):
            return "Checks the private starting law inside its exact lowered design before returning the prepared handle"
    return None


def _design_replay(root, source: str, owner: str, name: str, body: str) -> str | None:
    native = source == _PANEL + "/designs/native.rs"
    if not native and source != _PANEL + "/designs.rs":
        return None
    design = "PreparedNativeJointDesign" if native else "PreparedJointDesign"
    decode = "decode" if native else "decode_replay"
    compact = _compact(body)
    if owner == design and name == "consume_current_with_limits":
        if native:
            check = (
                "if&wire.recipe!=self.recipe.as_ref()||&wire.identification!=self.identification.as_ref()"
                '{returnErr(failure("",));}'
            )
        else:
            check = (
                "lettarget=wire.target.to_domain().map_err(failure)?;"
                "ifidentity(&target,&wire.proof)?!=self.dependency&&"
                "identity_as(&target,&wire.proof,DesignEncoding::Released)?!=self.released_dependency"
                '{returnErr(failure("",));}'
            )
        if compact == (
            "let(wire,_lease)=" + decode + "(bytes,ctx,limits)?;" + check
            + "letresult=self.execute_entry(Entry::Replay,wire.inference,ctx)?;"
            + 'ifresult.law.as_ref()!=&wire.law{returnErr(failure(""));}Ok(result)'
        ) and _panel_gate(root):
            return "Matches caller-current design dependencies and verifies the replayed law"
    if owner:
        return None
    replay = "replay_native_joint_design" if native else "replay_joint_design_artifact"
    execution = "replay_native_joint_design_execution" if native else "replay_joint_design_execution"
    default = ("super::" if native else "") + "DesignArtifactLimits::default()"
    native_execution = (
        "let(wire,_lease)=decode(bytes,ctx,limits)?;"
        "letprepared=PreparedNativeJointDesign::compile(wire.recipe,ctx)?;"
        'ifprepared.identification.as_ref()!=&wire.identification{returnErr(failure(""));}'
        "letresult=prepared.execute_entry(Entry::Replay,wire.inference,ctx)?;"
        'ifresult.law.as_ref()!=&wire.law{returnErr(failure(""));}Ok(result)'
    )
    if native and name == execution and compact == native_execution and _panel_gate(root):
        return "Rebuilds the native design and verifies its retained identification and law"
    if name not in {replay, replay + "_with_limits"} or not _panel_gate(root):
        return None
    if native:
        verified = _compact(_free_item(root, source, execution)) == native_execution
    else:
        verified = (
            _compact(_free_item(root, source, execution))
            == "replay_joint_design_execution_as(bytes,ctx,limits,DesignEncoding::Current)"
            and _compact(_free_item(root, source, execution + "_as")) == (
                "let(wire,_lease)=decode_replay(bytes,ctx,limits)?;"
                "lettarget=wire.target.to_domain().map_err(failure)?;"
                "letprepared=PreparedJointDesign::compile_as(target,wire.proof,ctx,encoding)?;"
                "letresult=prepared.execute_entry(Entry::Replay,wire.inference,ctx)?;"
                'ifresult.law.as_ref()!=&wire.law{returnErr(failure("",));}Ok(result)'
            )
        )
    bounded = f"{execution}(bytes,ctx,limits).map(|result|result.law.as_ref().clone())"
    if verified and name == replay + "_with_limits" and compact == bounded:
        return "Returns only the retained law verified by historical design replay"
    if verified and name == replay and compact == f"{replay}_with_limits(bytes,ctx,{default})" and (
        _compact(_free_item(root, source, replay + "_with_limits")) == bounded
    ):
        return "Delegates verified historical design replay with the default artifact limits"
    return None


def classify_joint_panel(root, fn, definition, body: str) -> dict | None:
    source = definition.source
    if source not in {_PANEL + ".rs", PREFERENCE_DESIGN} and not source.startswith(_PANEL + "/"):
        return None
    owner = re.sub(r"(?:\w+::)+", "", fn.impl_owner or "")
    try:
        if reviewed := classify_reviewed_panel(root, definition, owner, fn.name):
            return reviewed
        if witness := _stored_panel_output(body, owner, fn.name):
            return dict(source=source, witness=witness, disposition="consumer")
        if witness := _design_replay(root, source, owner, fn.name, body):
            return dict(source=source, witness=witness, disposition="consumer")
        if _prepares(root, source, owner, body):
            return dict(
                source=source, disposition="prepared",
                witness="Validates the request and retains its checked lowering with an empty fit cache",
            )
        if witness := _prepares_derived_panel(root, source, owner, fn.name, body):
            return dict(source=source, disposition="prepared", witness=witness)
        if (source, owner, fn.name) == (_PANEL + ".rs", _PREPARED, "estimate_observed") and _compact(body) == (
            "antecedent_core::execution_attempt::observe_with_context(ctx,||self.estimate(ctx))"
        ):
            estimate = _typed_item(root, source, "estimate", owner)
            if _panel_gate(root) and _wrapper(root, source, owner, estimate):
                return dict(
                    source=source, disposition="forwarded",
                    witness="Observes the exact result of the publishing estimate entry point",
                )
        if "publication" not in body and not re.fullmatch(r"self\.\w+\(.*", _compact(body)):
            return None
        if not _panel_gate(root):
            return None
        if (_public_scope(root, source, owner, body)
                or _entry_wrapped_output(root, source, owner, fn.name, body)
                or (_native_entry_binding(root, source) and _panel_response_scope(root, owner, fn.name, body))
                or (_native_entry_binding(root, source) and _design_reference_scope(root, owner, fn.name, body))
                or _experiment_scope(root, source, owner, fn.name, body)
                or (_native_entry_binding(root, source) and _wrapper(root, source, owner, body))
                or (_publishes(body, _HANDLE) and _search_handle(root, source, owner))):
            return dict(
                source=source, disposition="computed",
                witness="The exact lowered joint-panel program gates and publishes the successful return",
            )
    except (OSError, ValueError):
        return None
    return None
