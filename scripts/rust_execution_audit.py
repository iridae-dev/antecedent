"""Classify Rust execution entries from their compiler-located implementation.

A disposition describes the publication boundary. It never mints evidence.
Unresolved signatures remain in the release gate's outstanding set.
"""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import _rust_source
from rust_execution_sources import RustExecutionSources


def _method_body(text: str, name: str) -> str | None:
    syntax = _rust_source.lex(text).kept_skeleton.strip()
    if not re.search(rf"\bfn\s+{re.escape(name)}\b", syntax) or not syntax.endswith("}"):
        return None
    start = syntax.find("{")
    return syntax[start + 1:-1].strip() if start >= 0 else None


def _closed_call(text: str, prefix: str) -> bool:
    """A complete call in tail position, excluding chained transformations."""
    if not text.startswith(prefix + "("):
        return False
    depth = 1
    for i in range(len(prefix) + 1, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return i == len(text) - 1
    return False


def _handle_field(source: str, owner: str, field: str) -> bool:
    """Prove the actual receiver type of an inherent publication gate."""
    owner_name = owner.partition("<")[0].rsplit("::", 1)[-1]
    if not owner_name:
        return False
    declarations = list(re.finditer(rf"\bstruct\s+{re.escape(owner_name)}\b[^{{(;]*([{{(])", source))
    if len(declarations) != 1:
        return False
    decl = declarations[0]
    rest = source[decl.end():]
    # Resolve the two known native handle types without accepting arbitrary
    # local structs or sibling fields that happen to use a matching name.
    imports = {
        "ParentDecisionProgram": r"\battached_decision::(?:\{[^}]*\bParentDecisionProgram\b|ParentDecisionProgram\b)",
        "KernelProgram": r"\bkernel_programs::(?:\{[^}]*\bKernelProgram\b|KernelProgram\b)",
    }
    if "::kernel_programs::" in owner:
        imports["KernelProgram"] += r"|\buse\s+super::\{[^}]*\bKernelProgram\b"
    types = [name for name, pattern in imports.items()
             if re.search(pattern, source) and not re.search(rf"\b(?:struct|enum|type)\s+{name}\b", source)]
    if not types:
        return False
    typ = "(?:" + "|".join(types) + ")"
    if field == "0" and decl[1] == "(":
        return bool(re.match(rf"\s*(?:pub(?:\([^)]*\))?\s+)?{typ}\s*(?:<[^;()]+>)?\s*,?\s*\)", rest))
    if decl[1] != "{":
        return False
    fields = rest.partition("}")[0]
    handles = re.findall(rf"(?:^|,)\s*(?:pub(?:\([^)]*\))?\s+)?(\w+)\s*:\s*{typ}\b", fields)
    return handles == [field]


def _top_level_semicolons(body: str) -> list[int] | None:
    openings = {"(": ")", "{": "}", "[": "]"}
    stack: list[str] = []
    semicolons = []
    for index, token in enumerate(body):
        if token in openings:
            stack.append(openings[token])
        elif token in openings.values():
            if not stack or token != stack.pop():
                return None
        elif token == ";" and not stack:
            semicolons.append(index)
    return None if stack else semicolons


def _gated_output(body: str, source: str, owner: str) -> str | None:
    """Recognize a typed gate whose receipt publishes the entire successful return."""
    matches = list(re.finditer(
        r"\blet\s+(?P<handle>\w+)\s*=\s*(?:"
        r"(?P<gate>(?:(?:crate::analysis::|super::)+program_handle::)?gate_program)"
        r"\s*\(\s*(?P<context>ctx|&\s*\w+)\s*,\s*self\s*,?\s*\)"
        r"|self\s*\.\s*(?P<field>\w+)\s*\.\s*gate\s*\(\s*ctx\s*,?\s*\))", body))
    if len(matches) != 1:
        return None
    binding = matches[0]
    preceding = body[:binding.start()]
    if field := binding["field"]:
        if not _handle_field(source, owner, field):
            return None
    else:
        if binding["gate"] == "gate_program" and (
            not re.search(r"\bprogram_handle::(?:\{[^}]*\bgate_program\b|gate_program\b)", source)
            or re.search(r"\b(?:fn|let)\s+gate_program\b", source)
        ):
            return None
        if binding["context"] != "ctx":
            scoped = binding["context"][1:].strip()
            names = re.findall(rf"\blet\s+(?:mut\s+)?{scoped}\b", preceding)
            declared = re.search(
                rf"\blet\s+{scoped}\s*=\s*ctx\.enter_lowered_dispatch\(self\.lowered\.identity\(\)\);",
                preceding,
            )
            if len(names) != 1 or not declared or _top_level_semicolons(preceding[:declared.start()]) is None:
                return None
    return _finish_gated_output(body, source, binding)


def _finish_gated_output(body: str, source: str, binding: re.Match) -> str | None:
    replaced_context = re.search(r"\blet\b[^=;]*\bctx\b[^=;]*=|\bctx\s*=(?!=)", body)
    successful_early_exit = re.search(r"\breturn\b(?!\s+Err\s*\()", body)
    if (_top_level_semicolons(body[:binding.start()]) is None or
            replaced_context or successful_early_exit):
        return None
    if re.search(r"\breturn\b", body) and re.search(r"\b(?:fn|let|as|static|const)\s+Err\b", source):
        return None
    semicolons = _top_level_semicolons(body)
    if semicolons is None:
        return None
    end = next((index for index in semicolons if index >= binding.end()), -1)
    if end < 0:
        return None
    propagation = re.sub(r"\s+", "", body[binding.end():end])
    if propagation != "?" and not (propagation.endswith("?") and _closed_call(propagation[:-1], ".map_err")):
        return None
    handle = binding["handle"]
    tail = re.search(rf"\b{handle}\s*\.\s*finish\s*\(", body[end + 1:], flags=re.ASCII)
    if tail is None:
        return None
    start = end + 1 + tail.start()
    if (_top_level_semicolons(body[:start]) is None
            or not body[:start].rstrip().endswith((";", "}"))
            or re.search(rf"\b{handle}\b", body[end + 1:start])
            or not _closed_call(re.sub(r"\s+", "", body[start:]), handle + ".finish")):
        return None
    return "The gated compiler handle publishes the returned result through finish"


_SUPPLIED_TERMINAL = "crates/antecedent/src/analysis/supplied_terminal.rs"


def _supplied_gate(root: Path) -> tuple[bool, bool]:
    path = root / _SUPPLIED_TERMINAL
    if not path.is_file():
        return False, False
    source = _rust_source.lex(path.read_text(encoding="utf-8")).kept_skeleton
    # Confirm the shared helper enters the handle's own dispatch before passing
    # its gate, and that the generated inherent method delegates directly to it.
    gate_import = r"\buse\s+crate::analysis::program_handle::\{[^}]*\bgate_program\b"
    direct = bool(re.search(gate_import, source)) and len(re.findall(r"\bfn\s+enter\s*<", source)) == 1 and bool(re.search(
        r"\bfn\s+enter\s*<[^{}]+\{\s*"
        r"let\s+scoped\s*=\s*ctx\.enter_lowered_dispatch\(handle\.lowered\(\)\.identity\(\)\);"
        r"\s*let\s+publication\s*=\s*gate_program\(&scoped,\s*handle\)\.map_err\(CausalError::from\)\?;"
        r"\s*Ok\(\(scoped,\s*publication\)\)\s*\}",
        source,
    ))
    generated = direct and bool(re.search(
        r"\bmacro_rules!\s+compiled_terminal\b[\s\S]+?"
        r"\bimpl\s+crate::analysis::program_handle::CompiledProgramHandle\s+for\s+\$name\s*\{"
        r"\s*fn\s+program\([^{}]+\{\s*&self\.lowered\s*\}\s*\}"
        r"\s*impl\s+\$name\s*\{"
        r"[\s\S]+?\bfn\s+enter\([^{}]+\{\s*crate::analysis::supplied_terminal::enter\(ctx,\s*self\)\s*\}",
        source,
    ))
    return direct, generated


def _supplied_output(root: Path, body: str, source: str, owner: str) -> str | None:
    matches = list(re.finditer(
        r"\blet\s+\(\s*\w+\s*,\s*(?P<handle>\w+)\s*,?\s*\)\s*=\s*(?:"
        r"(?P<direct>crate::analysis::supplied_terminal::enter\s*\(\s*ctx\s*,\s*self\s*,?\s*\))"
        r"|self\.enter\s*\(\s*ctx\s*,?\s*\))", body))
    if len(matches) != 1:
        return None
    binding = matches[0]
    if not (witness := _finish_gated_output(body, source, binding)):
        return None
    direct, generated = _supplied_gate(root)
    if binding["direct"]:
        return witness if direct else None
    if not generated:
        return None
    leaf = re.escape(owner.partition("<")[0].rsplit("::", 1)[-1])
    imports = r"\buse\s+crate::analysis::supplied_terminal::(?:\{[^}]*\bcompiled_terminal\b|compiled_terminal\b)"
    invocation = rf"\bcompiled_terminal!\s*\{{\s*(?:#\[[^\]]*\]\s*)*{leaf}\s*\{{"
    shadow = r"\bmacro_rules!\s+compiled_terminal\b"
    if re.search(imports, source) and re.search(invocation, source) and not re.search(shadow, source):
        return witness
    return None


def _supplied_preparation(root: Path, body: str, source: str, result: str) -> str | None:
    """The exact returned handle retains the declaration, without running a kernel."""
    imports = re.search(r"\buse\s+crate::analysis::supplied_terminal::\{([^}]+)\}", source)
    if not imports or not {"lower", "TerminalSpec", "compiled_terminal"} <= {
        name.strip() for name in imports[1].split(",")
    }:
        return None
    if re.search(r"\b(?:fn|let)\s+lower\b|\bmacro_rules!\s+compiled_terminal\b", source):
        return None
    result_type = re.match(r"core::result::Result<antecedent::(?:\w+::)+(?P<leaf>\w+),", result)
    if not result_type:
        return None
    owner = result_type["leaf"]
    if not re.search(rf"\bcompiled_terminal!\s*\{{\s*(?:#\[[^\]]*\]\s*)*{owner}\s*\{{", source):
        return None
    lowering = re.search(r"\blet\s+lowered\s*=\s*lower\(\s*TerminalSpec\s*\{", body)
    if (
        not lowering
        or len(re.findall(r"\blet\s+(?:mut\s+)?lowered\b", body)) != 1
        or re.search(r"\breturn\b(?!\s+Err\s*\()", body)
        or re.search(r"\b(?:execute|estimate|finish_publication|begin_publication)\w*\s*\(", body)
        or _top_level_semicolons(body[:lowering.start()]) is None
    ):
        return None
    compact = re.sub(r"\s+", "", body[lowering.start():])
    split = _top_level_semicolons(compact)
    if not split or len(split) != 1 or not compact[:split[0]].endswith(")?"):
        return None
    lower_call = compact[len("letlowered="):split[0] - 1]
    tail = compact[split[0] + 1:]
    if not (
        _closed_call(lower_call, "lower")
        and _closed_call(tail, "Ok")
        and tail.startswith(f"Ok({owner}{{")
        and re.search(r"(?:,|\{)lowered[,}]", tail)
    ):
        return None
    from rust_execution_kernel_artifacts import _local_function

    if _local_function(root, _SUPPLIED_TERMINAL, "lower") != (
        "letsources:Arc<[EvidenceSourceRef]>=Arc::from([EvidenceSourceRef{role:spec.role,"
        "digest:Some(spec.question)}]);lower_over(spec,sources)"
    ):
        return None
    if not _local_function(root, _SUPPLIED_TERMINAL, "lower_over").endswith(
        "Ok(Arc::new(StandaloneCompositionLoweredParts{cell:spec.cell,scientific,identification,"
        "statistical,evidence,physical,claim:ClaimDemand{uncertainty:spec.reading.uncertainty(),"
        "kind:spec.claim},}.finish(),))"
    ):
        return None
    if _supplied_gate(root)[1]:
        return "The compiler seals the supplied declaration into the returned terminal handle"
    return None


_INPUT_GATE = re.compile(
    r"\blet\s+(?P<receipt>[a-zA-Z_]\w*)\s*=\s*(?P<operand>[a-zA-Z_]\w*)\.gate\s*\("
)


def borrowed_publication(body: str) -> bool:
    """Detect a result computed from two admitted handles and credited to one handle."""
    for binding in _INPUT_GATE.finditer(body):
        operand = binding["operand"]
        if operand == "self":
            continue
        latter = body[binding.end():]
        siblings = {
            match["operand"] for match in _INPUT_GATE.finditer(latter)
        } - {operand, "self"}
        receipt = re.search(rf"\b{binding['receipt']}\s*\.\s*finish\s*\((.*)", latter, re.S)
        if receipt is None:
            continue
        inputs = set(re.findall(r"\b[A-Za-z_]\w*\b", receipt[1]))
        if operand in inputs and siblings & inputs:
            return True
    return False


def borrowed_publication_problems(root: Path) -> list[str]:
    """Check registered publishers as well as new candidates for borrowed output ownership."""
    from test_evidence import rust_items

    problems = []
    for file in sorted((root / "crates/antecedent/src").rglob("*.rs")):
        if not _INPUT_GATE.search(file.read_text(encoding="utf-8")):
            continue
        masked, items = rust_items(file)
        for item in items:
            if item.kind == "fn" and borrowed_publication(masked.skeleton[slice(*item.body)]):
                problems.append(f"{file.relative_to(root)}::{item.name}: combined output borrows an input publication")
    return problems


def _forward(body: str) -> str | None:
    """One call on this concrete implementation supplies the entire success value."""
    if re.search(r"\b(?:return|unsafe)\b", body) or any(c in body for c in ";!{}"):
        return None
    compact = re.sub(r"\s+", "", body)
    if _closed_call(compact, "Ok") and compact.endswith("?)"):
        compact = compact[3:-2]
    # Result::map_err preserves the entire successful return. A scientific
    # transformation in map/and_then, a second call, and field selection don't.
    if ".map_err(" in compact:
        before, marker, callback = compact.rpartition(".map_err(")
        if not _closed_call(marker + callback, ".map_err"):
            return None
        compact = before
    match = re.match(r"(self\.|Self::)([A-Za-z_]\w*)\(", compact)
    if match and _closed_call(compact, match[1] + match[2]):
        return match[2]
    return None


def classify_execution(root: Path, functions: list, classified: dict) -> dict:
    from rust_execution_artifact_families import classify_artifact_family
    from rust_execution_bridge_children import classify_bridge_children
    from rust_execution_bridge_transport import classify_bridge_transport
    from rust_execution_choice_lifecycle import classify_choice_lifecycle
    from rust_execution_claim_products import classify_claim_products
    from rust_execution_composition import classify_composition
    from rust_execution_composition_families import classify_composition_families
    from rust_execution_consumers import classify_consumer
    from rust_execution_counterfactual_transport import classify_counterfactual_transport
    from rust_execution_cyclic import classify_cyclic
    from rust_execution_declared_queries import classify_declared_query
    from rust_execution_diagnostic_families import classify_diagnostic_families
    from rust_execution_discovered_trial import classify_discovered_trial
    from rust_execution_events import classify_event
    from rust_execution_exact import classify_exact
    from rust_execution_flagship import classify_flagship
    from rust_execution_handle_gates import classify_handle_gate
    from rust_execution_joint_panel import classify_joint_panel
    from rust_execution_kernel_artifacts import classify_kernel_artifact
    from rust_execution_kernel_preparation import classify_kernel_preparation
    from rust_execution_latent_soft_intervention import classify_latent_soft_intervention
    from rust_execution_learned_transport import classify_learned_transport
    from rust_execution_mz_transport import classify_mz_transport
    from rust_execution_observational_policy import classify_observational_policy
    from rust_execution_posterior_boundaries import classify_posterior_boundaries
    from rust_execution_prepared_families import classify_prepared_families
    from rust_execution_prior_resolution import classify_prior_resolution
    from rust_execution_recalc_exact import classify_exact_recalculation
    from rust_execution_recalculation import classify_recalculation
    from rust_execution_recovery_arrival import classify_recovery_arrival
    from rust_execution_sampling import classify_sampling
    from rust_execution_sensitivity_ranges import classify_sensitivity_ranges
    from rust_execution_shared_declarations import classify_shared_declaration
    from rust_execution_shared_preparations import classify_shared_preparations
    from rust_execution_shared_publishers import classify_shared_publisher
    from rust_execution_shared_readers import classify_shared_reader
    from rust_execution_smoothed_dose import classify_smoothed_dose
    from rust_execution_structure_route import classify_structure_route
    from rust_execution_temporal_transport import classify_temporal_transport
    from rust_execution_tradeoff import classify_tradeoff
    from rust_execution_transport_families import classify_transport_family
    from rust_execution_transport_preparations import classify_transport_preparation
    from rust_execution_typed_transport import classify_typed_transport

    if not functions:
        return {}
    index = RustExecutionSources.from_checkout(root)
    found = {}
    deferred = {}
    by_path = defaultdict(set)

    @lru_cache(None)
    def source_text(source):
        return _rust_source.lex((root / source).read_text(encoding="utf-8")).kept_skeleton

    for fn in functions:
        key = (fn.crate, fn.audit_key, fn.params, fn.ret)
        by_path[fn.audit_key].add(key)
        definitions = index.resolve(fn.audit_key)
        if len(definitions) != 1:
            continue
        definition = definitions[0]
        try:
            body = _method_body(definition.text(root), fn.name)
        except (ValueError, OSError):
            continue
        if body is None:
            continue
        if shared := (
            classify_artifact_family(root, fn, definition, body)
            or classify_diagnostic_families(root, fn, definition, body)
            or classify_flagship(root, fn, definition, body)
            or classify_latent_soft_intervention(root, fn, definition, body)
            or classify_recovery_arrival(root, fn, definition, body)
            or classify_claim_products(root, fn, definition, body)
            or classify_posterior_boundaries(root, fn, definition, body)
            or classify_exact_recalculation(root, fn, definition, body)
            or classify_prior_resolution(root, fn, definition, body)
            or classify_sensitivity_ranges(root, fn, definition, body)
            or classify_composition_families(root, fn, definition, body)
            or classify_transport_family(root, fn, definition, body)
            or classify_shared_reader(root, fn, definition, body)
            or classify_shared_preparations(root, fn, definition, body)
            or classify_shared_publisher(root, fn, definition, body)
            or classify_shared_declaration(root, fn, definition, body)
        ):
            found[key] = shared
            continue
        if panel := classify_joint_panel(root, fn, definition, body):
            found[key] = panel
            continue
        if prepared := classify_prepared_families(root, fn, definition, body):
            found[key] = prepared
            continue
        if bridge := classify_bridge_transport(root, fn, definition, body):
            found[key] = bridge
            continue
        if typed := classify_typed_transport(root, fn, definition, body):
            found[key] = typed
            continue
        if bridge_children := classify_bridge_children(root, fn, definition, body):
            found[key] = bridge_children
            continue
        if choice := classify_choice_lifecycle(root, fn, definition, body):
            found[key] = choice
            continue
        if transport := classify_temporal_transport(root, fn, definition, body):
            found[key] = transport
            continue
        if transport := classify_transport_preparation(root, index, fn, definition, body):
            found[key] = transport
            continue
        if kernel := classify_kernel_artifact(root, index, fn, definition, body):
            found[key] = kernel
            continue
        if mz := classify_mz_transport(root, fn, definition, body):
            found[key] = mz
            continue
        if counterfactual := classify_counterfactual_transport(root, fn, definition, body):
            found[key] = counterfactual
            continue
        if discovered := classify_discovered_trial(root, fn, definition, body):
            found[key] = discovered
            continue
        if learned := classify_learned_transport(root, fn, definition, body):
            found[key] = learned
            continue
        if policy := classify_observational_policy(root, fn, definition, body):
            found[key] = policy
            continue
        if preparation := classify_kernel_preparation(root, index, fn, definition, body):
            found[key] = preparation
            continue
        if sampling := classify_sampling(root, fn, definition, body):
            found[key] = sampling
            continue
        if smoothed := classify_smoothed_dose(root, fn, definition, body):
            found[key] = smoothed
            continue
        if structure := classify_structure_route(root, fn, definition, body):
            found[key] = structure
            continue
        if event := classify_event(root, fn, definition, body):
            found[key] = event
            continue
        if exact := classify_exact(root, fn, definition, body):
            found[key] = exact
            continue
        if handle_gate := classify_handle_gate(root, index, fn, definition, body):
            found[key] = handle_gate
            continue
        if declared := classify_declared_query(root, index, fn, definition, body):
            found[key] = declared
            continue
        if tradeoff := classify_tradeoff(root, index, fn, definition, body):
            found[key] = tradeoff
            continue
        if cyclic := classify_cyclic(root, index, fn, definition, body):
            found[key] = cyclic
            continue
        if recalc := classify_recalculation(root, fn, definition, body):
            found[key] = recalc
            continue
        if composition := classify_composition(root, fn, definition, body):
            found[key] = composition
            continue
        witness = classify_consumer(body, fn.params, fn.ret)
        disposition = "consumer"
        if not witness:
            syntax = source_text(definition.source)
            owner = fn.impl_owner or ""
            witness = _supplied_preparation(root, body, syntax, fn.ret)
            disposition = "prepared"
            if not witness:
                witness = _gated_output(body, syntax, owner) or _supplied_output(root, body, syntax, owner)
                disposition = "computed"
        if witness:
            found[key] = dict(source=definition.source, witness=witness, disposition=disposition)
        elif fn.owner and (target := _forward(body)):
            path = fn.audit_key.rsplit("::", 1)[0] + "::" + target
            deferred[key] = (path, definition.source)

    # Delegation can be proven even when its concrete target still owes review.
    # That target remains a separate mandatory entry. Pure cycles do not supply
    # a successful publisher, so do not use them to discharge each other's debt.
    terminals = set(key for keys in by_path.values() for key in keys) - deferred.keys()
    changed = True
    while changed:
        changed = False
        for key, (path, source) in list(deferred.items()):
            target = by_path.get(path, set())
            if path in classified or (len(target) == 1 and next(iter(target)) in terminals):
                found[key] = dict(source=source, witness=f"Returns the result of {path} directly",
                                  disposition="forwarded")
                terminals.add(key)
                del deferred[key]
                changed = True
    return found
