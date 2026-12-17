"""`_native.pyi` must describe exactly the surface `antecedent._native` exposes.

The stub is hand-maintained: no generator can infer its `Literal`s, keyword-only
markers, or docstrings, and running one would need `maturin develop` inside the
wheel job. So the stub drifts silently whenever a `#[pyfunction]` or `#[pyclass]`
is added, renamed, or removed on the Rust side — or whenever one's parameters change
shape without the stub following along (a stub entry can keep declaring a parameter
long after Rust drops it, or omit one Rust added).

The repo's mypy gate would catch some of that, but it is local-only
(`scripts/gate_python_lint.sh`). This test lives in the pytest job that already
runs in wheel CI, so it is the gate that actually fires on a release build.

Two tiers: top-level name presence (below), and — for every stub function whose real
signature this process can introspect — full per-parameter comparison (name, keyword-only
position, and default value) against the compiled extension's own `inspect.signature` /
`__text_signature__`. A function that can't be introspected at all is skipped individually
(via `_SIGNATURE_UNAVAILABLE`, with a reason), never silently dropped from the sweep.
"""

from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path
from typing import Any

import pytest
from antecedent import _native

from _repo_text import read_text

_STUB = Path(_native.__file__).with_name("_native.pyi")

# Stub-only names: type aliases and re-spellings that exist to make the stub
# readable and have no runtime counterpart. Anything added here must be a name
# the extension genuinely does not define.
_STUB_ONLY = {
    "CiArg",  # `str | Callable[..., Any] | None`, used across discovery signatures
    "CalibrationStatus",  # Literal alias of the four calibration status words
    "_PeriodPrior",  # tuple alias of the period-refresh prior wire form
    "_PeriodWindow",  # tuple alias of the period-refresh window wire form
    "_DidLevelPairs",  # returned by `categorical_did_groups`; the class is not a module attribute
    "_DrawRows",  # array-or-nested-list alias of draw matrices
    "_FloatInput",  # array-or-list alias of float vectors
    "_NutsPhase",  # tuple alias of one NUTS adaptation phase
    "PreparedBoundRanking",  # returned by `rank_studies_bound`; the class is not a module attribute
}


def _stub_toplevel_names() -> set[str]:
    tree = ast.parse(read_text(_STUB))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


# Dunders that are real API rather than module machinery.
_PUBLIC_DUNDERS = {"__version__", "__build_optimized__"}


def _extension_public_names() -> set[str]:
    return {n for n in dir(_native) if not n.startswith("_") or n in _PUBLIC_DUNDERS}


def test_stub_file_exists():
    assert _STUB.is_file(), f"expected a type stub beside the extension at {_STUB}"


def _extension_declared_names() -> set[str]:
    """Public names plus the underscore-named classes the stub types as return values."""
    return _extension_public_names() | {
        n for n in dir(_native) if n.startswith("_") and not n.startswith("__")
    }


def test_every_extension_name_is_declared_in_the_stub():
    missing = sorted(_extension_public_names() - _stub_toplevel_names())
    assert not missing, (
        "antecedent._native exposes names the stub does not declare "
        f"(add them to _native.pyi): {missing}"
    )


# One atomic interval-candidate family. Every build exposes ALL of these and the
# stage methods; partial registration is a bug.
_INTERNAL_CANDIDATE_NAMES = {
    "JointBayesianSessionHandle",
    "NativeCheckedTemporalIntervalCandidate",
    "consume_checked_temporal_interval_candidate",
    "NativeNestedFisherCandidate",
    "NativeNestedMarkovPosteriorCandidate",
    "NativeTemporalIntervalCandidate",
    "consume_joint_transport_candidate",
    "consume_nested_markov_fisher_candidate",
    "consume_nested_markov_posterior_candidate",
    "consume_sampled_recovery_candidate",
    "consume_temporal_interval_candidate",
    "joint_transport_candidate",
    "nested_markov_fisher_candidate",
    "nested_markov_posterior_candidate",
    "temporal_dependent_interval_candidate",
}
_INTERNAL_STAGE_METHOD = ("ObservationRecoveryStage", "sampled_candidate")
_INTERNAL_STAGE_METHODS = (_INTERNAL_STAGE_METHOD, ("TemporalSessionHandle", "interval_candidate"))


def _validate_internal_family(present: set[str], stage_method: bool) -> bool:
    assert present in (set(), _INTERNAL_CANDIDATE_NAMES), (
        "measurement-internal registration must be all-or-none; "
        f"missing={sorted(_INTERNAL_CANDIDATE_NAMES - present)}"
    )
    assert stage_method == bool(present), (
        "ObservationRecoveryStage.sampled_candidate must be present exactly when "
        "the complete measurement-internal candidate family is present"
    )
    return bool(present)


def _internal_family_enabled() -> bool:
    stage = getattr(_native, _INTERNAL_STAGE_METHOD[0])
    enabled = _validate_internal_family(
        _extension_public_names() & _INTERNAL_CANDIDATE_NAMES,
        hasattr(stage, _INTERNAL_STAGE_METHOD[1]),
    )
    for class_name, method in _INTERNAL_STAGE_METHODS:
        assert hasattr(getattr(_native, class_name), method) == enabled, (
            f"{class_name}.{method} must be present exactly when the complete internal family is present"
        )
    return enabled


def test_optional_internal_family_has_complete_build_contract():
    assert _stub_toplevel_names() >= _INTERNAL_CANDIDATE_NAMES
    for class_name, method in _INTERNAL_STAGE_METHODS:
        assert method in _declared_members(_stub_classes()[class_name])
    _internal_family_enabled()


def test_stub_declares_nothing_the_extension_lacks():
    optional_absent = set() if _internal_family_enabled() else _INTERNAL_CANDIDATE_NAMES
    extra = sorted(
        _stub_toplevel_names() - _extension_declared_names() - _STUB_ONLY - optional_absent
    )
    assert not extra, (
        "_native.pyi declares names the extension does not define — stale stub "
        f"entries, or additions to _STUB_ONLY if genuinely stub-only: {extra}"
    )


def test_stub_only_allowlist_stays_justified():
    """Every allowlisted name must really be absent from the extension."""
    not_actually_stub_only = sorted(_STUB_ONLY & _extension_public_names())
    assert not not_actually_stub_only, (
        "these are declared stub-only but the extension defines them; "
        f"drop them from _STUB_ONLY: {not_actually_stub_only}"
    )


# ---------------------------------------------------------------------------
# Per-parameter signature comparison (TODO #15).
#
# The tests above only ever compared *that* a name exists on both sides. That is exactly
# the gap that let `_native.pyi` declare parameters on a native entry point that its real
# Rust `#[pyo3(signature = ...)]` block never had, while omitting ones it did have:
# the name-only check has no way to see a parameter list.
# ---------------------------------------------------------------------------

_MISSING = object()  # sentinel: "this parameter has no default" (i.e. required)

# Functions this test cannot introspect a real signature for (neither `inspect.signature`
# nor a manual `__text_signature__` parse succeeds), keyed to a reason. Every name here
# skips the per-parameter comparison entirely, so adding one is a deliberate weakening of
# the gate for that one function — it must be individually justified, and re-checked
# whenever pyo3 or the build changes, rather than used to quiet a real mismatch.
_SIGNATURE_UNAVAILABLE: dict[str, str] = {}

# Per-parameter exemptions from the default-value comparison, keyed by `(function_name,
# parameter_name)` with a required human-readable reason. Unlike `_SIGNATURE_UNAVAILABLE`
# (which skips a whole function), an entry here only excuses the *default value* of one
# named parameter — its name and keyword-only-ness are still compared, and every other
# parameter of the function is still compared in full. Use this only when the native
# default genuinely cannot be expressed as a literal (e.g. a named Rust constant that
# PyO3's auto `__text_signature__` renders as `...`/`Ellipsis` rather than the constant's
# value), never to quiet a real stub/extension drift.
_PARAM_DEFAULT_EXEMPT: dict[tuple[str, str], str] = {
    ("antecedent_state_append", "cache_bytes"): (
        "the Rust default is the named constant `DEFAULT_CACHE_BYTES` "
        "(`python/src/state_api.rs`), not a literal token in the `#[pyo3(signature = ...)]` "
        "macro, so PyO3's auto text_signature rendering reports it as `...` (`Ellipsis`) "
        "rather than `1_048_576`. The stub's literal default is the more useful "
        "documentation here and is kept deliberately; see also `CausalState.__init__`'s "
        "`cache_bytes` (same constant), which is out of this test's scope because it is a "
        "class method, not a top-level function."
    ),
}

_TRANSPORT_DEFAULT_REASON = (
    "the Rust default is the named constant `transport_defaults::BOOTSTRAP` or "
    "`transport_defaults::COVERAGE_LEVEL` (`python/src/lib.rs`), not a literal token in "
    "the `#[pyo3(signature = ...)]` macro, so PyO3's auto text_signature rendering "
    "reports it as `...` (`Ellipsis`) rather than `199` / `0.95`. The stub keeps the "
    "literal defaults (matching the constants) as the more useful documentation."
)
for _fn in ("prepare_statistical_transport", "prepare_transport_grid"):
    _PARAM_DEFAULT_EXEMPT[(_fn, "bootstrap")] = _TRANSPORT_DEFAULT_REASON
    _PARAM_DEFAULT_EXEMPT[(_fn, "coverage_level")] = _TRANSPORT_DEFAULT_REASON

# Entry points the signature sweep below must actually compare. If introspection ever
# silently stopped covering them (e.g. by falling into `_SIGNATURE_UNAVAILABLE` without
# anyone noticing), this test would stop being able to catch parameter-list drift at all.
# Underscore-named natives the package wraps. They are private, but their stub signatures
# are compared exactly like the public ones.
_WRAPPED_PRIVATE_NATIVES = {
    "_identify_structure",
}


def test_wrapped_private_natives_exist_and_are_stubbed():
    assert set(dir(_native)) >= _WRAPPED_PRIVATE_NATIVES
    assert _stub_toplevel_names() >= _WRAPPED_PRIVATE_NATIVES


_MUST_BE_CHECKED = (
    "analyze_ate_many",
    "discover_pcmci",
    "_identify_structure",
    "prepare_ate_batch",
    "prepare_cells_batch",
)


def _stub_functions() -> dict[str, ast.FunctionDef]:
    tree = ast.parse(read_text(_STUB))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def _stub_param_specs(fn: ast.FunctionDef) -> list[tuple[str, bool, Any]]:
    """`(name, keyword_only, default)` for every real parameter of a stub function, in
    declared order. `default` is the `_MISSING` sentinel for a required parameter.

    Every default in this hand-written stub is a literal (`None` / `True` / `False` / a
    number / a string) — never a name reference or expression — so `ast.literal_eval`
    always succeeds; there is deliberately no fallback that would mask a non-literal
    default silently comparing unequal.
    """
    args = fn.args
    positional = [*args.posonlyargs, *args.args]
    pad: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    pos_defaults = pad + list(args.defaults)
    out: list[tuple[str, bool, Any]] = []
    for arg, default_node in zip(positional, pos_defaults, strict=True):
        default = _MISSING if default_node is None else ast.literal_eval(default_node)
        out.append((arg.arg, False, default))
    if args.vararg is not None:
        out.append(("*" + args.vararg.arg, False, _MISSING))
    for arg, default_node in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        default = _MISSING if default_node is None else ast.literal_eval(default_node)
        out.append((arg.arg, True, default))
    if args.kwarg is not None:
        out.append(("**" + args.kwarg.arg, False, _MISSING))
    return out


def _native_signature(obj: object) -> inspect.Signature | None:
    """`inspect.signature`, falling back to a manual `__text_signature__` parse for PyO3
    builtins the primary path can't handle. Returns `None` (never raises) when neither
    works, so one function's introspection limits can't crash the whole sweep.
    """
    try:
        return inspect.signature(obj)
    except (TypeError, ValueError):
        pass
    text_sig = getattr(obj, "__text_signature__", None)
    if not text_sig:
        return None
    try:
        # `inspect.signature` already tries this internally for most builtins; kept as an
        # explicit fallback for PyO3 objects where the primary path raises before reaching
        # it. Private API, but stable since Python 3.4 and this call is best-effort only —
        # a failure here degrades to "unavailable", not a crash.
        return inspect._signature_fromstr(  # type: ignore[attr-defined]
            inspect.Signature, obj, text_sig
        )
    except Exception:  # noqa: BLE001 - best-effort fallback; "unavailable" is a valid outcome
        return None


def _native_param_specs(sig: inspect.Signature) -> list[tuple[str, bool, Any]]:
    out: list[tuple[str, bool, Any]] = []
    for p in sig.parameters.values():
        keyword_only = p.kind == inspect.Parameter.KEYWORD_ONLY
        default = _MISSING if p.default is inspect.Parameter.empty else p.default
        prefix = (
            "*"
            if p.kind == inspect.Parameter.VAR_POSITIONAL
            else "**"
            if p.kind == inspect.Parameter.VAR_KEYWORD
            else ""
        )
        out.append((prefix + p.name, keyword_only, default))
    return out


def test_variadic_signature_comparison_keeps_parameter_kinds():
    stub = ast.parse("def f(value, /, *args, mode=False, **kwargs): ...").body[0]
    assert isinstance(stub, ast.FunctionDef)

    def variadic(value, /, *args, mode=False, **kwargs):
        pass

    def positional(value, args, mode=False, kwargs=None):
        pass

    assert _stub_param_specs(stub) == _native_param_specs(inspect.signature(variadic))
    assert _stub_param_specs(stub) != _native_param_specs(inspect.signature(positional))


def test_stub_signatures_match_the_extension():
    stub_fns = _stub_functions()
    mismatches: list[str] = []
    unavailable: list[str] = []
    checked: set[str] = set()

    for name in sorted((_extension_public_names() | _WRAPPED_PRIVATE_NATIVES) & stub_fns.keys()):
        obj = getattr(_native, name)
        if not inspect.isroutine(obj):
            continue  # classes: covered by the member sweeps below

        sig = _native_signature(obj)
        if sig is None:
            reason = _SIGNATURE_UNAVAILABLE.get(name)
            if reason is None:
                mismatches.append(
                    f"{name}: no introspectable signature, and not listed in "
                    "_SIGNATURE_UNAVAILABLE with a reason — add it there if this is "
                    "genuinely expected, otherwise fix extraction"
                )
            else:
                unavailable.append(f"{name} (skipped: {reason})")
            continue

        checked.add(name)
        stub_params = _stub_param_specs(stub_fns[name])
        native_params = _native_param_specs(sig)

        exempt_params = {p for fn, p in _PARAM_DEFAULT_EXEMPT if fn == name}
        if exempt_params:
            stub_defaults_by_name = {pname: default for pname, _, default in stub_params}
            adjusted: list[tuple[str, bool, Any]] = []
            for pname, keyword_only, ndefault in native_params:
                if pname in exempt_params:
                    reason = _PARAM_DEFAULT_EXEMPT[(name, pname)]
                    assert ndefault is Ellipsis, (
                        f"{name}.{pname}: _PARAM_DEFAULT_EXEMPT claims native reports an "
                        f"unrenderable (`Ellipsis`) default, but native actually reports "
                        f"{ndefault!r} — the exemption is stale and hiding this from "
                        f"comparison; drop it and let the real default be compared "
                        f"(reason on file: {reason})"
                    )
                    # Only the default is excused; name and keyword-only-ness above still
                    # came from the real native signature and remain fully compared.
                    exempted_default = stub_defaults_by_name.get(pname, ndefault)
                    adjusted.append((pname, keyword_only, exempted_default))
                else:
                    adjusted.append((pname, keyword_only, ndefault))
            native_params = adjusted

        if stub_params != native_params:
            mismatches.append(f"{name}:\n  stub:   {stub_params!r}\n  native: {native_params!r}")

    missing_coverage = [n for n in _MUST_BE_CHECKED if n not in checked]
    assert not missing_coverage, (
        "signature comparison did not run for entry points it must cover "
        f"(stub/extension drift coverage would be silently lost): {missing_coverage}; "
        f"unavailable={unavailable}"
    )
    assert not mismatches, "stub/extension parameter-list drift:\n" + "\n".join(mismatches)


# ---------------------------------------------------------------------------
# Class members. The sweeps above cover top-level names and functions only, which is
# how `PreparedAnalysis.prepare` came to omit six parameters the wrapper passes and
# `prepare_panel` / `prepare_events` / `prepare_multi_env` went undeclared.
# ---------------------------------------------------------------------------


def _stub_classes() -> dict[str, ast.ClassDef]:
    tree = ast.parse(read_text(_STUB))
    return {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}


def _declared_members(node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for item in node.body:
        if isinstance(item, ast.FunctionDef):
            names.add(item.name)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            names.add(item.target.id)
    return names


def test_every_extension_class_member_is_declared_in_the_stub():
    missing: list[str] = []
    for name, node in sorted(_stub_classes().items()):
        cls = getattr(_native, name, None)
        if cls is None:
            continue
        declared = _declared_members(node)
        missing.extend(
            f"{name}.{attr}"
            for attr in vars(cls)
            if not attr.startswith("_") and attr not in declared
        )
    assert not missing, f"class members the stub does not declare: {missing}"


def test_stub_declares_no_method_the_extension_lacks():
    extra: list[str] = []
    for name, node in sorted(_stub_classes().items()):
        cls = getattr(_native, name, None)
        if cls is None:
            continue
        extra.extend(
            f"{name}.{item.name}"
            for item in node.body
            if isinstance(item, ast.FunctionDef)
            and not item.name.startswith("__")
            and not hasattr(cls, item.name)
            and not (
                (name, item.name) in _INTERNAL_STAGE_METHODS and not _internal_family_enabled()
            )
        )
    assert not extra, f"stub methods the extension does not define: {extra}"


def test_stub_method_signatures_match_the_extension():
    """Name, keyword-only position and default of every introspectable method parameter.

    A native default PyO3 renders as ``...`` (a named Rust constant such as
    ``DEFAULT_TREATMENT_LAG``) is compared by name and kind only; every other default
    is compared by value.
    """
    mismatches: list[str] = []
    checked = 0
    for name, node in sorted(_stub_classes().items()):
        cls = getattr(_native, name, None)
        if cls is None:
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or item.name.startswith("__"):
                continue
            if any(isinstance(d, ast.Name) and d.id == "property" for d in item.decorator_list):
                continue
            member = getattr(cls, item.name, None)
            sig = None if member is None else _native_signature(member)
            if sig is None:
                continue
            checked += 1
            stub_params = [p for p in _stub_param_specs(item) if p[0] not in {"self", "cls"}]
            native_params = [
                p for p in _native_param_specs(sig) if p[0] not in {"self", "cls", "$self", "$cls"}
            ]
            stub_by_name = {p[0]: p[2] for p in stub_params}
            native_params = [
                (pname, kw, stub_by_name.get(pname, default) if default is Ellipsis else default)
                for pname, kw, default in native_params
            ]
            if stub_params != native_params:
                mismatches.append(
                    f"{name}.{item.name}:\n  stub:   {stub_params!r}\n  native: {native_params!r}"
                )
    assert checked, "no class method signature was introspectable; the sweep is not running"
    assert not mismatches, "stub/extension method drift:\n" + "\n".join(mismatches)


def test_internal_family_drift_is_rejected(monkeypatch):
    from types import SimpleNamespace

    # Partial registration, with and without the stage method; then the stage method and the
    # family drifting apart in either direction.
    cases = [
        ({"joint_transport_candidate"}, False, "all-or-none"),
        ({"joint_transport_candidate"}, True, "all-or-none"),
        (set(), True, "present exactly when"),
        (_INTERNAL_CANDIDATE_NAMES, False, "present exactly when"),
    ]
    for present, stage_method, match in cases:
        with pytest.raises(AssertionError, match=match):
            _validate_internal_family(present, stage_method)

    for enabled in (False, True):
        with monkeypatch.context() as patched:
            patched.setattr(
                sys.modules[__name__],
                "_extension_public_names",
                lambda enabled=enabled: _INTERNAL_CANDIDATE_NAMES if enabled else set(),
            )
            recovery = SimpleNamespace(**({"sampled_candidate": object()} if enabled else {}))
            temporal = SimpleNamespace(**({} if enabled else {"interval_candidate": object()}))
            patched.setattr(_native, "ObservationRecoveryStage", recovery)
            patched.setattr(_native, "TemporalSessionHandle", temporal)
            with pytest.raises(
                AssertionError,
                match="TemporalSessionHandle.interval_candidate must be present exactly when",
            ):
                _internal_family_enabled()
