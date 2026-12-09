"""Check the exact and certified tradeoff families through their shared terminal."""

from __future__ import annotations

import re

from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _definition_body, _local_function
from rust_execution_kernel_preparation import _calls, _macros_allowed, _module_functions

_SOURCE = "crates/antecedent/src/analysis/tradeoff_decision_programs.rs"
_MODULE = "antecedent::analysis::tradeoff_decision_programs"
_HANDLES = ("CompiledTradeoffLawDecision", "CompiledTradeoffCertifiedLawDecision")
_OPTIONS = ("CompiledTradeoffStructuralDecision", "CompiledTradeoffCertifiedStructuralDecision")
_PREP_CALLS = {
    "admit_compile", "answering_route", "contract_identity", "DecisionProgram::utility_form",
    "Declaration::new", "declare", "declaration.field", "decision_program", "lower",
    "source.carrier", "source.reading", "claims.kind", "claims.len", "claims.clone",
    "ContractSource::Means", "ContractSource::Law", "measure.as_ref", "adapter.map_or", "TerminalError::Kernel", ".adapt", ".err", ".map_or", ".map_err",
    "TradeoffStructuralError::Evaluation", "Some", "Ok", "declaration.finish",
    "CompiledTradeoffDecision::Exact", "CompiledTradeoffDecision::Certified",
    "CompiledTradeoffStructures::Exact", "CompiledTradeoffStructures::Certified",
}


def _normalize(body: str) -> str:
    return _compact(body).replace(",)", ")").replace(",}", "}")


def _typed_generated_handle(syntax: str, owner: str, field: str) -> bool:
    field_type = "ContractSource" if field == "source" else "SuppliedClaimSet"
    return bool(re.search(
        rf"\bcompiled_terminal!\s*\{{\s*#\[derive\(Clone,\s*Debug\)\]\s*{owner}\s*\{{\s*"
        r"contract:\s*PreferenceContract,\s*measure:\s*Option<PreferenceMeasure>,\s*"
        rf"options:\s*PreferenceEvaluationOptions,\s*{field}:\s*{field_type},\s*\}}\s*\}}",
        syntax,
    ))


def _compiles_both(root, body: str, syntax: str, structures: bool) -> bool:
    from rust_execution_audit import _SUPPLIED_TERMINAL, _top_level_semicolons

    if (not body.strip() or not _macros_allowed(body, set())
            or not _calls(body) <= _PREP_CALLS
            or re.search(r"\breturn\b|\b(?:fn|let)\s+lower\b", body)):
        return False
    if _local_function(root, _SUPPLIED_TERMINAL, "lower") != (
        "letsources:Arc<[EvidenceSourceRef]>=Arc::from([EvidenceSourceRef{role:spec.role,"
        "digest:Some(spec.question)}]);lower_over(spec,sources)"
    ):
        return False
    owners, field, outer = (
        (_OPTIONS, "claims", "CompiledTradeoffStructures") if structures
        else (_HANDLES, "source", "CompiledTradeoffDecision")
    )
    if not all(_typed_generated_handle(syntax, owner, field) for owner in owners):
        return False
    compact = _normalize(body)
    cuts = _top_level_semicolons(compact)
    if not cuts:
        return False
    prefix = compact[:cuts[-1]]
    lowering = "letlowered=lower(TerminalSpec{cell,plan_id,"
    if (not prefix.startswith("admit_compile(ctx)?;")
            or not prefix.endswith("})?")
            or prefix.rsplit(";", 1)[-1].split("functional:", 1)[0] != lowering
            or compact.count("letlowered=") != 1):
        return False
    exact, certified = owners
    fields = f"{{lowered,contract,measure,options,{field}}}"
    exact_return = f"{outer}::Exact({exact}{fields})"
    certified_return = f"{outer}::Certified({certified}{fields})"
    tail = compact[cuts[-1] + 1:]
    exact_returns = {exact_return + ",", "{" + exact_return + "}"}
    return any(
        tail == f"Ok(matchroute{{PreferenceRoute::Exact=>{form}"
        f"PreferenceRoute::Certified=>{{{certified_return}}}}})"
        for form in exact_returns
    )


def _record_helper(root, syntax: str) -> bool:
    from rust_execution_audit import _supplied_gate

    return (
        _supplied_gate(root) == (True, True)
        and all(_typed_generated_handle(syntax, owner, "source") for owner in _HANDLES)
        and _normalize(_local_function(root, _SOURCE, "record_on_law")) == (
            "letContractSource::Law(law)=sourceelse{"
            "returnErr(TerminalError::Refused(record_needs_law(&handle.lowered().scientific().plan_id)));};"
            "let(scoped,publication)=crate::analysis::supplied_terminal::enter(ctx,handle)?;"
            "publication.finish(PreferenceDecisionArtifact::evaluate_with_context_kernel("
            "contract.clone(),law,measure.cloned(),options,&scoped).map_err(TerminalError::Kernel))"
        )
    )


def classify_tradeoff(root, index, fn, definition, body: str) -> dict | None:
    if definition.source != _SOURCE:
        return None
    content = (root / _SOURCE).read_text(encoding="utf-8")
    syntax = lex(content).kept_skeleton
    imports = re.search(r"\buse\s+crate::analysis::supplied_terminal::\{([^}]+)\}", syntax)
    if not imports or not {"admit_compile", "compiled_terminal", "lower"} <= {
        item.strip() for item in imports[1].split(",")
    } or re.search(r"\bmacro_rules!\s+compiled_terminal\b", syntax):
        return None
    compact = _normalize(body)
    if fn.name == "record" and _record_helper(root, syntax):
        owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
        caller = "record_on_law(self,&self.contract,self.measure.as_ref(),self.options,&self.source,ctx)"
        if owner in _HANDLES and compact == caller:
            return dict(disposition="computed", source=_SOURCE,
                        witness="The shared record evaluator gates and seals the receiving handle's declared law")
        if owner == "CompiledTradeoffDecision" and compact == (
            "matchself{Self::Exact(program)=>program.record(ctx),Self::Certified(program)=>program.record(ctx)}"
        ) and all(
            _normalize(_definition_body(root, index, f"{_MODULE}::{handle}::record", _SOURCE)) == caller
            for handle in _HANDLES
        ):
            return dict(disposition="forwarded", source=_SOURCE,
                        witness="Returns the record from the retained exact or certified handle")
    if fn.name == "compile_tradeoff_structural_decision":
        proven = _compiles_both(root, body, syntax, structures=True)
    elif fn.name in {"compile_tradeoff_decision", "compile_tradeoff_decision_with_accepted"}:
        accepted = fn.name.endswith("_with_accepted")
        prefix, bound = (
            ("letcontract=accepted.contract(parts);letmeasure=accepted.measure().cloned();",
             "Some(accepted.identity())")
            if accepted else ("", "None")
        )
        methods, _ = _module_functions(root, _SOURCE, content)
        compilers = methods.get("compile_law", ())
        proven = (
            compact == f"{prefix}compile_law(contract,measure,options,source,{bound},ctx)"
            and len(compilers) == 1
            and _compiles_both(root, compilers[0], syntax, structures=False)
        )
    else:
        return None
    if proven:
        return dict(disposition="prepared", source=_SOURCE,
                    witness="Validates the declaration and retains the selected exact or certified compiler terminal")
    return None
