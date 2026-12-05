"""Match event preparations and direct terminals to the retained event compiler."""
from __future__ import annotations

import re
from functools import lru_cache

from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _local_function

_MODULE = "crates/antecedent/src/analysis/events/"
_OWNER = "antecedent::analysis::events::"


def _field(source: str, owner: str, field: str, field_type: str) -> bool:
    structs = re.findall(rf"\bstruct\s+{re.escape(owner)}\s*\{{([^}}]+)\}}", source)
    return len(structs) == 1 and bool(
        re.search(rf"(?:^|,)\s*{field}\s*:\s*{field_type}\s*(?:,|$)", structs[0])
    )


@lru_cache(maxsize=24)
def _source(root, path: str, digest: str | None) -> str:
    return lex((root / path).read_text(encoding="utf-8")).kept_skeleton


def _kernel_compilers(module: str) -> bool:
    start = module.find("impl PreparedKernel {")
    end = module.find("impl CompiledProgramHandle for PreparedKernel")
    if not (0 <= start < end):
        return False
    text = _compact(module[start:end])
    return all(
        fragment in text for fragment in (
            "Ok(Self(Arc::new(super::lowering::events::lower(EventProcessRoute::Forecast,source,0,operation,capability,None,None,)?)))",
            "Ok(Self(Arc::new(super::lowering::events::lower(route,source,0,operation,route_unit(route),None,None,)?)))",
            "Self::composed_on(EventProcessRoute::Forecast,source,parent,operation,contract)",
            "Ok(Self(Arc::new(super::lowering::events::lower(route,source,0,operation,route_unit(route),Some(parent),contract,)?)))",
        )
    )


def _prepared(root, source_path: str, source: str, owner: str, body: str) -> bool:
    from rust_execution_audit import _closed_call, _top_level_semicolons

    text = _compact(body)
    # The public law constructors return the checked shared preparation in
    # full, including the action when one was explicitly requested.
    if re.fullmatch(r"prepare_draw\(accepted,continuation,(?:None|Some\(action\)),draw,ctx,?\)", text):
        body = _local_function(root, source_path, "prepare_draw")
        text = body
        if re.search(r"return(?!Err\()", text):
            return False
    if owner == "PreparedEventStudy" and text.endswith("release_study_on(prepared,accepted)"):
        helper = _local_function(root, source_path, "release_study_on")
        return bool(
            re.search(
                r"letprepared=Self::prepare_event_study\(prior,request,worlds,contract,study_cost,ctx\)\?;"
                r"release_study_on\(prepared,accepted\)$", text,
            )
            and helper.endswith(
                "prepared.plan=PreparedKernel::composed_on(EventProcessRoute::ParameterBridge,"
                'source,accepted.identity(),"",Some(&prepared.contract),)?;'
                "prepared.unit=super::BRIDGE_UNIT;prepared.release_information=true;Ok(prepared)"
            )
            and not re.search(r"\breturn\b(?!\s+Err\s*\()", body)
        )
    constructor = re.search(rf"Ok\({owner}\{{", text)
    if (
        constructor is None
        or not _closed_call(text[constructor.start():], "Ok")
        or text.count(f"Ok({owner}{{") != 1
        or _top_level_semicolons(body) is None
        or re.search(r"\breturn\b(?!\s+Err\s*\()", body)
        or re.search(r"\.(?:execute|run|estimate|finish_publication)\(", text)
    ):
        return False
    if owner == "PreparedEventForecast" and source_path == _MODULE + "mod.rs":
        return (
            _field(source, owner, "program", "Arc<LoweredProgram>")
            and re.search(r"(?:,|\{)program[,}]", text[constructor.end() - 1:]) is not None
            and text.count("letprogram=Arc::new(super::lowering::events::lower(") == 1
            and "EventProcessRoute::Forecast,source,bytes,operation,CAPABILITY,None,None,)?);" in text
        )
    plan = re.search(r"letplan=(?:super::)?PreparedKernel::(?:new|on|composed|composed_on)\(", text)
    return bool(
        plan
        and _top_level_semicolons(text[:plan.start()]) is not None
        and text.count("letplan=") == 1
        and re.search(r"(?:,|\{)plan[,}]", text[constructor.end() - 1:])
        and _field(source, owner, "plan", "(?:super::)?PreparedKernel")
    )


def classify_event(root, fn, definition, body: str) -> dict | None:
    if not definition.source.startswith(_MODULE):
        return None
    from rust_execution_audit import _finish_gated_output

    source = _source(root, definition.source, definition.source_sha256)
    module = source if definition.source == _MODULE + "mod.rs" else _source(root, _MODULE + "mod.rs", None)
    if not _kernel_compilers(module):
        return None
    if definition.source != _MODULE + "mod.rs" and not re.search(
        r"\buse\s+super::\{[^}]*\bPreparedKernel\b|\bsuper::PreparedKernel\b", source
    ):
        return None
    if fn.impl_owner == "antecedent::Study":
        result = re.match(r"core::result::Result<" + _OWNER + r"(Prepared\w+),", fn.ret)
        if result and _prepared(root, definition.source, source, result[1], body):
            return dict(source=definition.source, disposition="prepared",
                        witness="Retains the native event lowering in its typed prepared handle")
        return None
    if fn.name != "execute" or not (fn.impl_owner or "").startswith(_OWNER):
        return None
    owner = fn.impl_owner.removeprefix(_OWNER)
    if not _field(source, owner, "plan", "(?:super::)?PreparedKernel"):
        return None
    if _local_function(root, _MODULE + "mod.rs", "scoped_execution") != (
        "super::lowering::refuse_reentry(ctx)?;"
        "letscoped=ctx.enter_lowered_dispatch(handle.program().identity());"
        "poll(&scoped)?;"
        "letpublication=gate_program(&scoped,handle).map_err(crate::error::CausalError::from)?;"
        "Ok((scoped,publication))"
    ):
        return None
    gate = r"scoped_execution" if definition.source == _MODULE + "mod.rs" else r"super::scoped_execution"
    binding = re.match(
        rf"let\s*\(\s*(?P<scope>\w+)\s*,\s*(?P<handle>\w+)\s*\)\s*=\s*{gate}\(ctx,\s*&self\.plan\)",
        body,
    )
    if binding:
        # The first alias is precisely the context returned by the compiler
        # gate above. Keep later writes and successful early exits visible.
        alias = re.match(rf"\?;\s*let\s+ctx\s*=\s*&{binding['scope']}\s*;", body[binding.end():])
        if alias:
            start = binding.end()
            body = body[:start] + "?;" + body[start + alias.end():]
    if binding and _finish_gated_output(body, source, binding):
        return dict(source=definition.source, disposition="computed",
                    witness="Finishes the exact retained event plan's publication")
    return None
