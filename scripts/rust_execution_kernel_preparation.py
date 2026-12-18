"""Verify preparation of a retained KernelProgram through its shared constructor."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache

from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _definition_body, _local_function
from test_evidence import rust_items

_KERNEL = "crates/antecedent/src/analysis/kernel_programs/"
_CALL = re.compile(r"(?<!\w)\.?(?:[A-Za-z_]\w*(?:::|\.))*[A-Za-z_]\w*(?=\s*\()")


def _calls(body: str) -> set[str]:
    # These tokens occur immediately before opening parentheses in Rust but
    # are not calls. Formatting between a receiver and method is insignificant.
    body = re.sub(r"\s*(::|\.)\s*", r"\1", body)
    return set(_CALL.findall(body)) - {"for", "if", "in", "let", "match", "return", "while"}


def _macros_allowed(body: str, permitted: set[str]) -> bool:
    return set(re.findall(r"\b([\w:]+)!\s*(?=[({\[])", re.sub(r"\s*!", "!", body))) <= permitted


def _safe_callbacks(body: str) -> bool:
    """Permit inline closures whose calls are checked and known callback paths."""
    callbacks = set(re.findall(
        r"\.\s*(?:map|map_err|sort_by_cached_key)\s*\(\s*([\w:]+)\s*[,)]", body,
    ))
    return callbacks <= {
        "Arc::as_ref", "Into::into", "IoError::from", "Option::as_deref",
        "SampledCountTableWire::from_table", "ToOwned::to_owned", "f64::from", "str::to_owned",
    }


# Bound declaration constructors used by the preparations. Free local
# encoders below are checked in their defining source before accepting a call.
_PREPARATION_CALLS = set(["Arc::from", "BridgeImageError::Mapping", "BridgeImageRequest::TrialConfidence", "BridgeMapping::TrialLevelLinear", "BridgeSource::Model", "BridgeSource::Spec", "CanonicalWriter::new", "CounterfactualTransportDerivationWire::from_derivation", "CounterfactualTransportProblemWire::from_problem", "CounterfactualTransportQueryWire::from_query", "Err", "EvidenceCatalogWire::from_catalog", "JointBayesianInputWire::from_declaration", "Ok", "SampledLimitsWire::from_limits", "SampledOverlapWire::from_declaration", "SampledUnseenRuleWire::from_rule", "ScientificBridgeRefusal::from_contract", "Some", "antecedent_contract::bridge::draws_unusable", "derive", "identity.as_bytes", "interval.require_interval", ".into", "key.bytes", "key.finish", "kind.unwrap_or", ".map_err", "request.clone", "request.identity", "request.input_identity", "self.clone", "self.contract", "self.contract_identity", "source.n_draws", "source.semantic", "source.to_bytes", ".source_value.is_sampling", "target.functional.to_vec", "target.x.to_vec", "target.y.to_vec", ".as_bytes", ".as_str", ".bytes", ".text", ".word", "u32::try_from", "bridge.clone", "claim.clone", "contrast.clone", "contributions.to_vec", "label.to_owned", "ledger.state_digest", "method.clone", "model.clone", "native_population.map", "plan.clone", "provider_id.to_owned", "spec.clone", "transport_identification_to_wire"])

# Operations used by the local declaration encoders. Matching receiver
# methods here intentionally covers only collection and canonical writer
# operations and the input's declared wire accessors.
_CODEC_METHODS = set(["map_err", "ordered_items", "word_set", "adjustment", "arena", "as_bytes", "as_deref", "bytes", "causal_graph", "catalog", "cited_regimes", "clone", "cloned", "collect", "content_identity", "copied", "data", "dedup", "derivation", "detected", "diagram", "encode", "entries", "expect", "field", "finish", "functional", "identity", "into", "into_iter", "is_cancelled", "iter", "key", "laws", "len", "map", "opt_real", "opt_text", "query", "raw", "real", "reals", "root", "selection_targets", "sort_by_cached_key", "sort_unstable", "text", "to_owned", "to_record", "to_string", "to_vec", "word", "words"])
_CODEC_CALLS = set(["IoError::Convert", "canonical_order::by_unique_key", "Canonical::encode", "CanonicalEncode::encode", "CanonicalWriter::new", "Declaration::new", "DetectionDeclaration::Full", "DiscretizationRefusal::Bridge", "Err", "ExposureErrorStructure::Shared", "LogById", "Ok", "Regime::Interventional", "Request", "SetOf", "Some", "Vec::new", "Wire", "ZTransportQueryWire::from_query", "antecedent_io::external_compose_identity", "antecedent_io::prior_set_identity", "antecedent_io::to_cbor", "crate::analysis::supplied_identity::encode_exact_transport_data", "encoded", "expr_arena_to_wire", "fields", "u64::from", "u8::from"])

# Non-top-level constructors with a unique definition in their module (the
# target of LocalType::method is checked alongside the method body).
_LOCAL_METHODS = {"Declaration::of", "OwnedPolicy::from_request", "OwnedTemporal::from_request",
                  "OwnedTrial::from_request", "OwnedTransportContext::of"}


@lru_cache(maxsize=100)
def _module_functions(root, source: str, content: str) -> tuple[dict, str]:
    from rust_execution_audit import _top_level_semicolons

    masked, items = rust_items(root / source)
    syntax = masked.skeleton
    methods = defaultdict(list)
    for item in items:
        if item.kind != "fn":
            continue
        # A local fn may be declared within an impl or a test module. Match an
        # inherent owner for qualified local constructor calls.
        scopes = [
            match for match in re.finditer(r"\bimpl\s+([A-Za-z_]\w*)\s*\{", syntax[:item.start])
            if _top_level_semicolons(syntax[match.end():item.start]) is not None
        ]
        if scopes:
            key = scopes[-1][1] + "::" + item.name
        elif _top_level_semicolons(syntax[:item.start]) is not None:
            key = item.name
        else:
            continue
        methods[key].append(syntax[item.body[0] + 1:item.body[1] - 1])
    return methods, syntax


def _codec_call(call: str, methods: dict, visiting: set[str]) -> bool:
    if call in visiting:
        return False
    if call in methods:
        bodies = methods[call]
        if len(bodies) != 1:
            return False
        body, = bodies
        return (_macros_allowed(body, {"antecedent_core::reason_code", "format", "matches", "vec"})
                and _safe_callbacks(body)
                and all(_codec_call(inner, methods, visiting | {call}) for inner in _calls(body)))
    if call in _CODEC_CALLS:
        return True
    _, dot, method = call.rpartition(".")
    return bool(dot and (method in _CODEC_METHODS
                         or call in {"a.min", "a.max", "config.interval_method.name", "options.criterion.name",
                                     "observed.both", "observed.neither", "observed.only_first", "observed.only_second"}))


@lru_cache(maxsize=16)
def _compiler_is_retained(source: str) -> bool:
    syntax = lex(source).kept_skeleton
    return bool(re.search(
        r"\bimpl<I>\s+KernelProgram<I>\s*\{\s*"
        r"pub\(crate\)\s+fn\s+compile\([^{}]+\{\s*"
        r"crate::analysis::lowering::refuse_reentry\(ctx\)\?;\s*"
        r"if ctx\.cancellation\.is_cancelled\(\)\s*\{\s*"
        r"return Err\(CausalError::Cancelled\s*\{\s*stage:\s*\" *\"\s*\}\);\s*\}\s*"
        r"let lowered = Arc::new\(lower\(shape, canonical\)\?\);\s*"
        r"Ok\(Self\s*\{\s*input,\s*lowered\s*\}\)\s*\}",
        syntax,
    ))


def _constructs_handle(body: str, syntax: str, owner: str, compiler: str) -> bool:
    from rust_execution_audit import _closed_call, _handle_field, _top_level_semicolons
    from rust_execution_consumers import _parts

    cuts = _top_level_semicolons(body)
    if cuts is None:
        return False
    tail = _compact(body[(cuts[-1] + 1 if cuts else 0):]).replace(",)", ")").replace(",}", "}")
    if tail == f"Ok({owner}{{program}})" and cuts:
        previous_cut = cuts[-2] + 1 if len(cuts) > 1 else 0
        declaration = _compact(body[previous_cut:cuts[-1]])
        if not declaration.startswith("letprogram="):
            return False
        compile_call = declaration.removeprefix("letprogram=")
    elif tail.startswith(f"Ok({owner}{{program:") and tail.endswith("})"):
        compile_call = tail[len(f"Ok({owner}{{program:"):-2]
    elif tail.startswith(f"Ok({owner}(") and tail.endswith("))"):
        compile_call = tail[len(f"Ok({owner}("):-2]
    else:
        return False
    if not compile_call.endswith("?"):
        return False
    compile_call = compile_call[:-1].replace(",)", ")")
    call = re.match(rf"({re.escape(compiler)}\(.*\))(?:(\.map_err\(.*\)))?$", compile_call)
    if call is None:
        return False
    direct = call[1].split(".map_err(", 1)[0]
    if not _closed_call(direct, compiler):
        return False
    arguments = _parts(direct[len(compiler) + 1:-1])
    if arguments is None or len(arguments) != 4 or arguments[-1] != "ctx":
        return False
    field = "program" if tail.startswith(f"Ok({owner}{{") else "0"
    return _handle_field(syntax, f"antecedent::analysis::kernel_programs::{owner}", field)


def _z_transport_preparation(root, index, fn, source: str, body: str, syntax: str, methods: dict) -> bool:
    helper = _local_function(root, source, "compile")
    # The same constructor seals the original and refreshed preparation. Read
    # its declaration from the retained preparation, with no independent copy.
    if not _constructs_handle(helper, syntax, "CompiledZTransport", "KernelProgram::compile"):
        return False
    if helper != (
        'antecedent_estimate::refuse_cancelled(ctx,"").map_err(IoError::from)?;'
        'let(request,limits,empirical)=prepared.compile_binding();'
        'letshape=ifempirical{&EMPIRICAL}else{&EXACT};'
        'letbytes=encoded(shape.plan_id,||canonical(&prepared,request,limits,empirical))'
        '.map_err(|error|compile_refusal(&error))??;'
        'letprogram=KernelProgram::compile(shape,prepared,&bytes,ctx)'
        '.map_err(|error|compile_refusal(&error))?;Ok(CompiledZTransport{program})'
    ):
        return False
    if not _codec_call("canonical", methods, set()):
        return False
    if fn.name in {"compile_z_transport", "compile_z_transport_empirical"}:
        prepare = fn.name.removeprefix("compile_")
        return _compact(body).replace(",)", ")") == (
            f"letprepared=StudyBuilder::{prepare}(diagram,functional,data,request,limits,ctx)?;"
            "compile(prepared,ctx)"
        )
    if fn.name == "refresh":
        prepared = _definition_body(
            root, index, "antecedent::analysis::kernel_programs::z_transport::CompiledZTransport::prepared",
            source,
        )
        return (_compact(prepared) == "self.program.input()" and _compact(body)
                == "letprepared=self.prepared().refresh(data,ctx)?;compile(prepared,ctx)")
    return False


def classify_kernel_preparation(root, index, fn, definition, body: str) -> dict | None:
    source = definition.source
    if not source.startswith(_KERNEL) or not (fn.name.startswith("compile_") or fn.name == "refresh"):
        return None
    compiler_source = root / _KERNEL / "mod.rs"
    if not compiler_source.is_file() or not _compiler_is_retained(compiler_source.read_text(encoding="utf-8")):
        return None
    actual = (root / source).read_text(encoding="utf-8")
    methods, syntax = _module_functions(root, source, actual)
    module = source.removeprefix(_KERNEL).removesuffix(".rs")

    if module == "z_transport":
        if not _z_transport_preparation(root, index, fn, source, body, syntax, methods):
            return None
    elif module == "discretized_bridge" and fn.name == "compile_discretized_composition":
        sibling = "antecedent::Study::compile_discretized_linear_gaussian"
        targets = index.resolve(sibling, source=source)
        if len(targets) != 1:
            return None
        target, = targets
        if (_compact(body) != "letmodel=composition.gaussian().map_err(DiscretizationRefusal::Composition)?;"
                "Self::compile_discretized_linear_gaussian(model,plan,ctx)"
                or not classify_kernel_preparation(
                    root, index, replace(fn, name=target.name), target,
                    _definition_body(root, index, sibling, source),
                )):
            return None
    else:
        compiler = "KernelProgram::compile"
        if module == "sequential_evaluation":
            if _local_function(root, source, "open") != "KernelProgram::compile(shape,input,&canonical,ctx)":
                return None
            compiler = "open"
        owner_match = re.search(r"::(Compiled[A-Za-z_]\w*)\s*,", fn.ret)
        if owner_match is None:
            return None
        owner = owner_match[1]
        if (not _constructs_handle(body, syntax, owner, compiler)
                or not _macros_allowed(body, {"matches"}) or not _safe_callbacks(body)
                or re.search(r"\breturn\b(?!\s+Err\s*\()", body)
                or len(re.findall(rf"\b{re.escape(compiler)}\s*\(", body)) != 1):
            return None
        if not all(
            call in _PREPARATION_CALLS or call in {owner, compiler}
            or (call == "canonical_cbor" and call not in methods
                and _local_function(root, _KERNEL + "mod.rs", call) == "antecedent_io::to_cbor(value)")
            or (call in methods and _codec_call(call, methods, set()))
            for call in _calls(body)
        ):
            return None
    return dict(disposition="prepared", source=source,
                witness="Retains the declared input in the shared kernel compiler before numerical execution")
