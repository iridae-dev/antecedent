#!/usr/bin/env python3
"""Self-test: the compiled-path gate passes on the repository and flags each planted bypass.

python3 scripts/test_gate_compiled_path.py

Each case plants synthetic snapshot lines, Python files, Rust sources or manifest rows in a
temporary copy of the files the gate reads, then asserts the gate names the planted item. The
cases cover the classification of every scientific computation, the raw entries that stay behind
the compiled path, the lowering record, partial lowerings, builder re-entry, context literals
and the declarations of the Python result producers.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path

from _repo import load_toml
from gate_compiled_path import (
    BOUND_REPLACEMENT_PREFIX,
    CAPABILITY_RECORDS,
    MANIFEST,
    REGISTRY_FILES,
    ROOT,
    Snapshots,
    _row_problems,
    audited_rust_results,
    bound_form_files,
    compiled_path_problems,
    compiler_bypass_problems,
    context_literal_problems,
    direct_producer_claims,
    lowering_record_problems,
    partial_lowering_problems,
    reentry_problems,
    rust_audit_failed,
    rust_publication_audit,
)
from gate_support import RAW_NATIVE_SOURCE, RAW_NATIVE_TESTS
from support_units import CAPABILITY_UNITS

CTX = "&antecedent_core::execution::context::ExecutionContext"
EFFECT = "antecedent_estimate::effect_estimate::EffectEstimate"
RESULT = f"core::result::Result<{EFFECT}, antecedent_estimate::EstimationError>"


def overlay(destination: Path) -> None:
    """The files the gate reads, copied from the repository."""
    shutil.copytree(ROOT / "release" / "public_api", destination / "release" / "public_api")
    for rel in (MANIFEST, CAPABILITY_RECORDS, CAPABILITY_UNITS):
        (destination / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, destination / rel)
    for rel in (*REGISTRY_FILES, RAW_NATIVE_SOURCE, RAW_NATIVE_TESTS):
        if (ROOT / rel).is_file():
            target = destination / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, target)
    for source in ("python/antecedent", "python/src"):
        shutil.copytree(
            ROOT / source,
            destination / source,
            ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"),
        )
    # The sources that define the bound forms a consumer names.
    for row in load_toml(ROOT / MANIFEST).get("row", []):
        bound = str(row.get("of", ""))
        if bound.startswith(BOUND_REPLACEMENT_PREFIX):
            bound = bound[len(BOUND_REPLACEMENT_PREFIX) :].strip()
        if not bound:
            continue
        for source in bound_form_files(ROOT, bound):
            copy = destination / source.relative_to(ROOT)
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, copy)


def append(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)


def _field(key: str, value: object) -> str:
    if isinstance(value, bool):
        return f"{key} = {'true' if value else 'false'}\n"
    return f'{key} = "{value}"\n'


def manifest_row(path: str, disposition: str, **extra: object) -> str:
    fields = "".join(_field(key, value) for key, value in extra.items())
    return f'\n[[row]]\npath = "{path}"\ndisposition = "{disposition}"\n{fields}'


def python_row(path: str, disposition: str, **extra: object) -> str:
    fields = "".join(_field(key, value) for key, value in extra.items())
    return f'\n[[python]]\npath = "{path}"\ndisposition = "{disposition}"\n{fields}'


def compiled_route() -> str:
    """A route name present in the lowering registry text."""
    for rel in REGISTRY_FILES:
        if (ROOT / rel).is_file() and "ObservationalPolicy" in (ROOT / rel).read_text(encoding="utf-8"):
            return "ObservationalPolicy"
    raise SystemExit("FAIL: self-test needs a PlanRoute in the lowering registry")


def plant_deprecated_entry(
    root: Path, *, replacement: str | None, warn: bool | str | None
) -> None:
    """A deprecated facade function, the native that calls it and the Python wrapper."""
    append(
        root,
        "release/public_api/antecedent.txt",
        '#[deprecated(since = "1.0.0")] pub fn antecedent::planted::planted_old_fit('
        f"ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        "python/src/planted_api.rs",
        "#[pyfunction]\nfn planted_native() {\n    antecedent::planted::planted_old_fit();\n}\n",
    )
    call = "_deprecation.direct_path_deprecated('planted', 'fit')"
    if warn == "conditional":
        body = f"    if True:\n        {call}\n"
    else:
        body = f"    {call}\n" if warn else ""
    append(
        root,
        "python/antecedent/planted_wrapper.py",
        "from . import _deprecation\n"
        "from ._native import planted_native as _planted_native\n\n\n"
        f"def planted_run():\n{body}    return _planted_native()\n",
    )
    route = compiled_route()
    manifest = manifest_row(
        "antecedent::planted::planted_new_fit", "owner", unit=route, route=route
    )
    if replacement is None:
        entry: dict[str, object] = {}
    elif replacement.startswith("route:"):
        entry = {"unit": replacement[len("route:") :], "direct": True}
    else:
        entry = {"unit": replacement, "direct": True}
    manifest += manifest_row("antecedent::planted::planted_old_fit", "forwarder", **entry)
    append(root, MANIFEST, manifest)
    # The compiled row's own candidate: a facade function that returns a result through the compiler.
    append(
        root,
        "release/public_api/antecedent.txt",
        f"pub fn antecedent::planted::planted_new_fit(ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        MANIFEST,
        python_row(
            "python/antecedent/planted_wrapper.py::planted_run",
            "forwarder",
            unit="antecedent::planted::planted_new_fit",
            direct=True,
        ),
    )


def case_with_context_reexport(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent-estimate.txt",
        f"pub fn antecedent_estimate::planted::run_with_context(ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        "release/public_api/antecedent.txt",
        "pub use antecedent::estimate::run_with_context = "
        "antecedent_estimate::planted::run_with_context\n",
    )
    return "antecedent_estimate::planted::run_with_context: unclassified"


def case_method_on_reexported_type(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent-estimate.txt",
        f"pub fn <antecedent_estimate::AipwAte>::fn planted_refit(&self, ctx: {CTX}) -> {RESULT}\n",
    )
    return "antecedent_estimate::AipwAte::planted_refit: unclassified"


def case_module_namespace_reexport(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent-estimate.txt",
        "pub mod antecedent_estimate::planted_ns\n"
        f"pub fn antecedent_estimate::planted_ns::go(ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        "release/public_api/antecedent.txt",
        "pub use antecedent::estimate::planted_ns = antecedent_estimate::planted_ns\n",
    )
    return "antecedent_estimate::planted_ns::go: unclassified"


def plant_module_relay(root: Path) -> None:
    """A kernel module relayed by a second kernel crate, then reached by the facade through it."""
    append(
        root,
        "release/public_api/antecedent-io-core.txt",
        "pub mod antecedent_io_core::planted_relay\n"
        "pub struct antecedent_io_core::planted_relay::PlantedFit\n"
        f"pub fn antecedent_io_core::planted_relay::relay_fit(ctx: {CTX}) -> {RESULT}\n"
        f"pub fn <antecedent_io_core::planted_relay::PlantedFit>::fn refit(&self, ctx: {CTX}) -> "
        f"{RESULT}\n",
    )
    append(
        root,
        "release/public_api/antecedent-io.txt",
        "pub use antecedent_io::planted_relay = antecedent_io_core::planted_relay\n",
    )


def case_item_through_reexported_module(root: Path) -> str:
    plant_module_relay(root)
    append(
        root,
        "release/public_api/antecedent.txt",
        "pub use antecedent::analysis::relay_fit = antecedent_io::planted_relay::relay_fit\n",
    )
    return "antecedent_io_core::planted_relay::relay_fit: unclassified"


def case_method_through_reexported_module(root: Path) -> str:
    plant_module_relay(root)
    append(
        root,
        "release/public_api/antecedent.txt",
        "pub use antecedent::analysis::PlantedFit = antecedent_io::planted_relay::PlantedFit\n",
    )
    return "antecedent_io_core::planted_relay::PlantedFit::refit: unclassified"


def plant_super_relay(root: Path) -> None:
    """A kernel module the facade names through a relative `super::` path and a crate rename."""
    append(
        root,
        "release/public_api/antecedent-design.txt",
        "pub mod antecedent_design::planted_super\n"
        "pub struct antecedent_design::planted_super::PlantedRun\n"
        f"pub fn antecedent_design::planted_super::run_super(ctx: {CTX}) -> {RESULT}\n"
        f"pub fn <antecedent_design::planted_super::PlantedRun>::fn refit(&self, ctx: {CTX}) -> "
        f"{RESULT}\n",
    )


def case_relative_super_item(root: Path) -> str:
    plant_super_relay(root)
    append(
        root,
        "release/public_api/antecedent.txt",
        "pub use antecedent::analysis::planted_super::run_super = "
        "super::design_exports::design_crate::planted_super::run_super\n",
    )
    return "antecedent_design::planted_super::run_super: unclassified"


def case_relative_super_module_method(root: Path) -> str:
    plant_super_relay(root)
    append(
        root,
        "release/public_api/antecedent.txt",
        "pub use antecedent::analysis::planted_super = "
        "super::design_exports::design_crate::planted_super\n"
        "pub use antecedent::analysis::planted_super::PlantedRun = "
        "super::design_exports::design_crate::planted_super::PlantedRun\n",
    )
    return "antecedent_design::planted_super::PlantedRun::refit: unclassified"


def case_deprecated_without_replacement(root: Path) -> str:
    plant_deprecated_entry(root, replacement=None, warn=True)
    return "disposition forwarder requires a non-empty 'unit'"


def case_deprecated_replacement_not_compiled(root: Path) -> str:
    plant_deprecated_entry(root, replacement="antecedent::planted::missing", warn=True)
    return "does not name an owner or a route"


def plant_kernel_method(root: Path, *, deprecated: bool = False, **extra: object) -> None:
    """A run method of a re-exported kernel type, classified as a forwarder of its route.
    A non-deprecated one must be classified as what it is; a deprecated one is a direct wrapper."""
    mark = '#[deprecated(since = "1.0.0")] ' if deprecated else ""
    append(
        root,
        "release/public_api/antecedent-estimate.txt",
        f"{mark}pub fn <antecedent_estimate::AipwAte>::fn planted_kernel_fit(&self, ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        MANIFEST,
        manifest_row("antecedent_estimate::AipwAte::planted_kernel_fit", "forwarder", **extra),
    )


def case_kernel_without_reason(root: Path) -> str:
    plant_kernel_method(root)
    return "disposition forwarder requires a non-empty 'unit'"


def case_owner_without_unit(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent.txt",
        f"pub fn antecedent::planted::planted_facade_fit(ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        MANIFEST,
        manifest_row("antecedent::planted::planted_facade_fit", "owner"),
    )
    return "disposition owner requires a non-empty 'unit'"


def case_owner_names_unknown_unit(root: Path) -> str:
    key = "antecedent::planted::wrong_unit"
    append(root, "release/public_api/antecedent.txt", f"pub fn {key}(ctx: {CTX}) -> {RESULT}\n")
    append(root, MANIFEST, manifest_row(key, "owner", unit="estimate.unregistered"))
    return f"{key}: owner 'estimate.unregistered' names no compiler route or capability"


def case_owner_names_another_compiled_unit(root: Path) -> str:
    key = "antecedent::planted::wrong_route"
    route = compiled_route()
    append(root, "release/public_api/antecedent.txt", f"pub fn {key}(ctx: {CTX}) -> {RESULT}\n")
    append(root, MANIFEST, manifest_row(key, "owner", unit="temporal.event_count_interval", route=route))
    return f"{key}: owner 'temporal.event_count_interval' disagrees with compiler route {route!r}"


def case_kernel_on_facade_item(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent.txt",
        f"pub fn antecedent::planted::planted_facade_fit(ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        MANIFEST,
        manifest_row("antecedent::planted::planted_facade_fit", "forwarder", unit=compiled_route()),
    )
    return "antecedent::planted::planted_facade_fit: a facade item forwards only as a #[deprecated]"


def case_deprecated_not_direct(root: Path) -> str:
    plant_deprecated_entry(root, replacement="antecedent::planted::planted_new_fit", warn=True)
    path = root / MANIFEST
    text = path.read_text(encoding="utf-8")
    marker = manifest_row(
        "antecedent::planted::planted_old_fit",
        "forwarder",
        unit="antecedent::planted::planted_new_fit",
        direct=True,
    )
    path.write_text(
        text.replace(marker, manifest_row("antecedent::planted::planted_old_fit", "consumer")),
        encoding="utf-8",
    )
    return "antecedent::planted::planted_old_fit: #[deprecated] in the snapshot"


def case_consumer_takes_data(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent-estimate.txt",
        "pub fn <antecedent_estimate::AipwAte>::fn planted_read(&self, data: "
        f"&antecedent_data::dataset::TabularData) -> {RESULT}\n",
    )
    append(root, MANIFEST, manifest_row("antecedent_estimate::AipwAte::planted_read", "consumer"))
    return "antecedent_estimate::AipwAte::planted_read: a consumer reads a sealed artifact"


def case_not_scientific_returns_result(root: Path) -> str:
    plant_kernel_method(root)
    path = root / MANIFEST
    text = path.read_text(encoding="utf-8")
    path.write_text(
        text.replace(
            manifest_row("antecedent_estimate::AipwAte::planted_kernel_fit", "forwarder"),
            manifest_row(
                "antecedent_estimate::AipwAte::planted_kernel_fit", "not_scientific", reason="helper"
            ),
        ),
        encoding="utf-8",
    )
    return "antecedent_estimate::AipwAte::planted_kernel_fit: returns a result type"


def case_not_scientific_without_reason(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent-estimate.txt",
        f"pub fn <antecedent_estimate::AipwAte>::fn planted_seal(&self, ctx: {CTX}) -> u8\n",
    )
    append(
        root, MANIFEST, manifest_row("antecedent_estimate::AipwAte::planted_seal", "not_scientific")
    )
    return "disposition not_scientific requires a non-empty 'reason'"


PLANTED_LOADER = """
pub fn planted_load(bytes: &[u8]) -> Result<u8, IoError> {
    todo!()
}

pub fn planted_load_expecting(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
) -> Result<u8, IoError> {
    BODY
}
"""


def plant_unbound_loader(root: Path, body: str) -> None:
    """A deprecated facade loader whose row names a bound form in a planted kernel file."""
    append(
        root,
        "crates/antecedent-io/src/planted_loader.rs",
        PLANTED_LOADER.replace("BODY", body),
    )
    append(
        root,
        "release/public_api/antecedent.txt",
        '#[deprecated(since = "3.1.0")] pub fn antecedent::io::planted_load(bytes: &[u8]) -> '
        "core::result::Result<u8, antecedent_io_core::error::IoError>\n",
    )
    append(
        root,
        MANIFEST,
        manifest_row(
            "antecedent::io::planted_load",
            "consumer",
            of="antecedent_io::planted::planted_load_expecting",
        ),
    )


def case_bound_replacement_reads_unbound(root: Path) -> str:
    plant_unbound_loader(root, "planted_load(bytes)")
    return "does not name a bound form that binds the bytes"


def case_bound_replacement_missing(root: Path) -> str:
    append(
        root,
        "release/public_api/antecedent.txt",
        '#[deprecated(since = "3.1.0")] pub fn antecedent::io::planted_missing(bytes: &[u8]) -> '
        "core::result::Result<u8, antecedent_io_core::error::IoError>\n",
    )
    append(
        root,
        MANIFEST,
        manifest_row(
            "antecedent::io::planted_missing",
            "consumer",
            of="antecedent_io::planted::planted_missing_expecting",
        ),
    )
    return "does not name a bound form that binds the bytes"


def case_deprecated_unknown_route(root: Path) -> str:
    plant_deprecated_entry(root, replacement="route:PlantedNoSuchRoute", warn=True)
    return "does not name an owner or a route"


def case_python_wrapper_missing_warning(root: Path) -> str:
    plant_deprecated_entry(root, replacement="antecedent::planted::planted_new_fit", warn=False)
    return "python/antecedent/planted_wrapper.py::planted_run: deprecated, but it does not call"


def case_python_literal_support_status(root: Path) -> str:
    append(
        root,
        "python/antecedent/planted_status.py",
        'class Planted:\n    support_status: str = "planted_literal"\n',
    )
    return "python/antecedent/planted_status.py::planted_literal"


def case_rust_capability_literal(root: Path) -> str:
    append(
        root,
        "crates/antecedent/src/planted_verdict.rs",
        'const PLANTED_CAPABILITY: &str = "planted.capability";\n',
    )
    return "crates/antecedent/src/planted_verdict.rs::PLANTED_CAPABILITY"


def case_verdict_waiver(root: Path) -> str:
    path = case_python_literal_support_status(root)
    append(
        root,
        MANIFEST,
        f'\n[[verdict]]\npath = "{path}"\ndisposition = "not_scientific"\nreason = "legacy"\n',
    )
    return "[[verdict]] waivers are forbidden"


def case_stale_row(root: Path) -> str:
    append(
        root,
        MANIFEST,
        manifest_row("antecedent_estimate::nowhere::gone", "not_scientific", reason="x"),
    )
    return "stale row 'antecedent_estimate::nowhere::gone'"


def case_unclassified_python_wrapper(root: Path) -> str:
    plant_deprecated_entry(root, replacement="antecedent::planted::planted_new_fit", warn=True)
    path = root / MANIFEST
    text = path.read_text(encoding="utf-8")
    marker = python_row(
        "python/antecedent/planted_wrapper.py::planted_run",
        "forwarder",
        unit="antecedent::planted::planted_new_fit",
        direct=True,
    )
    path.write_text(text.replace(marker, ""), encoding="utf-8")
    return "python/antecedent/planted_wrapper.py::planted_run: unclassified Python wrapper"


def plant_deprecated_facade(root: Path) -> None:
    """The deprecated facade function and its compiled replacement, with no native or wrapper."""
    append(
        root,
        "release/public_api/antecedent.txt",
        '#[deprecated(since = "1.0.0")] pub fn antecedent::planted::planted_old_fit('
        f"ctx: {CTX}) -> {RESULT}\n"
        f"pub fn antecedent::planted::planted_new_fit(ctx: {CTX}) -> {RESULT}\n",
    )
    append(
        root,
        MANIFEST,
        manifest_row(
            "antecedent::planted::planted_new_fit", "owner", unit=compiled_route(), route=compiled_route()
        )
        + manifest_row(
            "antecedent::planted::planted_old_fit",
            "forwarder",
            unit="antecedent::planted::planted_new_fit",
            direct=True,
        ),
    )


def case_renamed_native_wrapper(root: Path) -> str:
    plant_deprecated_facade(root)
    # A long signature puts the renaming attribute far above the `fn`.
    signature = ", ".join(f"argument_{index}=None" for index in range(60))
    append(
        root,
        "python/src/planted_renamed_api.rs",
        '#[pyfunction(name = "planted_renamed")]\n'
        f"#[pyo3(signature = ({signature}))]\n"
        "fn planted_renamed_py() {\n    antecedent::planted::planted_old_fit();\n}\n",
    )
    append(
        root,
        "python/antecedent/planted_renamed.py",
        "from ._native import planted_renamed as _planted_renamed\n\n\n"
        "def planted_renamed_run():\n    return _planted_renamed()\n",
    )
    return "python/antecedent/planted_renamed.py::planted_renamed_run: unclassified Python wrapper"


def case_renamed_native_method(root: Path) -> str:
    plant_deprecated_facade(root)
    append(
        root,
        "python/src/planted_stage_api.rs",
        '#[pyclass(name = "PlantedStage")]\nstruct PlantedStageNative;\n\n'
        "#[pymethods]\nimpl PlantedStageNative {\n"
        '    #[staticmethod]\n    #[pyo3(name = "run")]\n'
        "    fn run_py() {\n        antecedent::planted::planted_old_fit();\n    }\n}\n",
    )
    append(
        root,
        "python/antecedent/planted_stage.py",
        "from ._native import PlantedStage\n\n\n"
        "def planted_stage_run():\n    return PlantedStage.run()\n",
    )
    return "python/antecedent/planted_stage.py::planted_stage_run: unclassified Python wrapper"


CASES: list[tuple[str, Callable[[Path], str]]] = [
    ("a renamed native behind a long signature", case_renamed_native_wrapper),
    ("a renamed method of a native class", case_renamed_native_method),
    ("a _with_context re-export", case_with_context_reexport),
    ("a method on a re-exported type", case_method_on_reexported_type),
    ("a module-namespace re-export", case_module_namespace_reexport),
    ("an item re-exported through a re-exported module", case_item_through_reexported_module),
    ("a method of a type re-exported through a re-exported module", case_method_through_reexported_module),
    ("an item named through a relative super:: re-export", case_relative_super_item),
    ("a method of a type named through a relative super:: module re-export", case_relative_super_module_method),
    ("a deprecated row without a replacement", case_deprecated_without_replacement),
    ("a deprecated row whose replacement is not compiled", case_deprecated_replacement_not_compiled),
    ("a kernel forwarder without a unit", case_kernel_without_reason),
    ("an owner without a unit", case_owner_without_unit),
    ("an owner without an actual capability", case_owner_names_unknown_unit),
    ("an owner borrows a different compiler route", case_owner_names_another_compiled_unit),
    ("a non-direct forwarder on a facade item", case_kernel_on_facade_item),
    ("a deprecated entry that is not a direct forwarder", case_deprecated_not_direct),
    ("a consumer that takes a data value", case_consumer_takes_data),
    ("a not_scientific row that returns a result", case_not_scientific_returns_result),
    ("a not_scientific row without a reason", case_not_scientific_without_reason),
    ("a deprecated row naming an unknown route", case_deprecated_unknown_route),
    ("a bound replacement that reads before binding", case_bound_replacement_reads_unbound),
    ("a bound replacement that does not exist", case_bound_replacement_missing),
    ("a Python wrapper missing the deprecation warning", case_python_wrapper_missing_warning),
    ("an unclassified Python wrapper", case_unclassified_python_wrapper),
    ("a literal support_status", case_python_literal_support_status),
    ("a Rust *_CAPABILITY literal", case_rust_capability_literal),
    ("an entry trying to waive a verdict literal", case_verdict_waiver),
    ("a stale row", case_stale_row),
]


def run_classification_cases() -> None:
    real = compiled_path_problems()
    if real:
        for problem in real[:20]:
            print(f"  {problem}", file=sys.stderr)
        raise SystemExit("FAIL: the repository does not pass the compiled-path gate")
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="compiled-path-selftest-") as scratch:
        base = Path(scratch) / "base"
        overlay(base)
        clean = compiled_path_problems(base, ROOT)
        if clean:
            raise SystemExit(f"FAIL: the unmodified copy is not clean: {clean[:3]}")
        census = Path(scratch) / "census"
        shutil.copytree(base, census)
        unknown = "antecedent::planted::direct_runtime_result"
        append(
            census, "release/public_api/antecedent.txt",
            f"pub fn {unknown}() -> core::result::Result<antecedent::StudyResult, antecedent::CausalError>\n",
        )
        execution = "antecedent::planted::unverified_data_path"
        abstract = "antecedent::planted::Contract::run"
        default = "antecedent::planted::Contract::run_default"
        append(
            census, "release/public_api/antecedent.txt",
            f"pub const fn {execution}(data: antecedent::TabularData) -> f64\n"
            f"pub trait fn fn {abstract}(&self) -> antecedent::StudyResult\n"
            f"pub trait fn fn {default}(&self) -> antecedent::StudyResult {{default}}\n",
        )
        reported = {row["signature"]: row for row in rust_publication_audit(census, ROOT)["signatures"]}
        signature = reported[unknown]
        if signature["classification"] != "result_classification_owed":
            failures.append(f"the rust audit omitted a StudyResult publisher: {signature}")
        state = reported[execution]["classification"]
        if state != "execution_classification_owed":
            failures.append(f"the rust audit silently classified a source-less data path: {state}")
        if not rust_audit_failed({"summary": {state: 1}, "compiler_routes": [], "problems": []}):
            failures.append("the strict Rust audit accepted unresolved execution classification")
        if reported[abstract]["classification"] != "abstract_trait_contract":
            failures.append("an abstract contract was mistaken for executable Rust")
        if reported[default]["classification"] != "result_classification_owed":
            failures.append("a default trait result publisher escaped the Rust audit")
        path = "antecedent::planted::First::run"
        append(
            census, "release/public_api/antecedent.txt",
            "pub fn <antecedent::planted::First>::fn run(&self) -> antecedent::StudyResult\n"
            "pub fn <antecedent::planted::First<antecedent::Mode>>::fn run(&self) -> antecedent::StudyResult\n",
        )
        source = "crates/antecedent/src/planted.rs"
        append(census, source,
               "impl First { fn run(&self) { self.actual() } }\n"
               "impl First<Mode> { fn run(&self) { self.specialized() } }\n"
               "impl Second { fn run(&self) { self.sibling() } }\n")
        scope = {"path": path, "source": source, "disposition": "computed"}
        captured, errors = audited_rust_results(
            census, {"rust_result": [{**scope, "witness": "self.actual()"}]}, Snapshots(census),
        )
        if errors or set(captured) != {path}:
            failures.append(f"the exact Rust impl was refused: {errors}")
        captured, errors = audited_rust_results(
            census, {"rust_result": [{**scope, "witness": "self.sibling()"}]}, Snapshots(census),
        )
        if not errors or captured:
            failures.append("a sibling Rust impl supplied the selected publication witness")
        specialized = "antecedent::planted::First<antecedent::Mode>::run"
        captured, errors = audited_rust_results(
            census, {"rust_result": [
                {**scope, "path": specialized, "witness": "self.specialized()"},
            ]}, Snapshots(census),
        )
        if errors or set(captured) != {specialized}:
            failures.append(f"the exact specialized Rust impl was refused: {errors}")
        # The positive control: a correct deprecated wrapper is accepted.
        control = Path(scratch) / "control"
        shutil.copytree(base, control)
        plant_deprecated_entry(
            control, replacement="antecedent::planted::planted_new_fit", warn=True
        )
        accepted = compiled_path_problems(control, ROOT)
        if accepted:
            failures.append(f"a correct deprecated wrapper was refused: {accepted[:3]}")
        # A deprecated row may name a compiled route directly.
        by_route = Path(scratch) / "by-route"
        shutil.copytree(base, by_route)
        plant_deprecated_entry(by_route, replacement=f"route:{compiled_route()}", warn=True)
        accepted = compiled_path_problems(by_route, ROOT)
        if accepted:
            failures.append(f"a deprecated row naming a route was refused: {accepted[:3]}")
        # A deprecation scoped by an `if` to the served cases still counts as warning first.
        scoped = Path(scratch) / "scoped"
        shutil.copytree(base, scoped)
        plant_deprecated_entry(
            scoped, replacement="antecedent::planted::planted_new_fit", warn="conditional"
        )
        accepted = compiled_path_problems(scoped, ROOT)
        if accepted:
            failures.append(f"a deprecation scoped by an if was refused: {accepted[:3]}")
        # A deprecated unbound loader naming a bound form that binds first is accepted.
        bound = Path(scratch) / "bound"
        shutil.copytree(base, bound)
        plant_unbound_loader(bound, "load_expecting(bytes, retained, planted_load)")
        accepted = compiled_path_problems(bound, ROOT)
        if accepted:
            failures.append(f"a deprecated loader naming its bound form was refused: {accepted[:3]}")
        # A deprecated kernel forwarder naming its route is accepted.
        kernel = Path(scratch) / "kernel"
        shutil.copytree(base, kernel)
        plant_kernel_method(kernel, deprecated=True, unit=compiled_route(), direct=True)
        accepted = compiled_path_problems(kernel, ROOT)
        if accepted:
            failures.append(f"a kernel forwarder naming its route was refused: {accepted[:3]}")
        for index, (label, case) in enumerate(CASES):
            target = Path(scratch) / f"case{index}"
            shutil.copytree(base, target)
            expected = case(target)
            problems = compiled_path_problems(target, ROOT)
            if not any(expected in problem for problem in problems):
                failures.append(f"{label}: expected {expected!r}, got {problems[:3]}")
            else:
                print(f"ok: {label} is flagged")
            shutil.rmtree(target)
    if failures:
        for failure in failures:
            print(f"FAIL: {failure}", file=sys.stderr)
        raise SystemExit(1)
    print("compiled-path gate self-test passed")


BYPASS_FILES = (
    "crates/antecedent/src/lib.rs",
    "crates/antecedent/src/prelude.rs",
    "crates/antecedent/src/design.rs",
    "crates/antecedent/src/identify_api.rs",
    "crates/antecedent/src/strategy_table/mod.rs",
    "crates/antecedent/src/strategy_table/dispatch.rs",
    "crates/antecedent/src/analysis/surface/estimate.rs",
    "crates/antecedent/src/analysis/surface/identify.rs",
    "release/python_facade_surface.toml",
    "python/antecedent/estimation.py",
    "python/antecedent/identify.py",
    "python/src/bounds_api.rs",
    "python/src/tiered_identify_api.rs",
    "python/src/ate_api.rs",
    "python/src/prepared_api/prepare_effect.rs",
)




def bypass_overlay(destination: Path) -> None:
    for rel in BYPASS_FILES:
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)


def mutated(destination: Path, rel: str, old: str, new: str) -> None:
    path = destination / rel
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise SystemExit(f"FAIL: self-test anchor {old!r} is missing from {rel}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


BYPASS_CASES = {
    "re-exported interference estimator": (
        "crates/antecedent/src/analysis/surface/estimate.rs",
        "pub use antecedent_estimate::{",
        "pub use antecedent_estimate::{estimate_interference, ",
    ),
    "re-exported raw static estimate": (
        "crates/antecedent/src/strategy_table/mod.rs",
        "pub use dispatch::{",
        "pub use dispatch::{identify_pag, ",
    ),
    "root re-export of identify": (
        "crates/antecedent/src/lib.rs",
        "pub use identify_api::Identification;",
        "pub use identify_api::{Identification, identify};",
    ),
    "public unbound ranking": (
        "crates/antecedent/src/design.rs",
        "pub(crate) fn rank_designs<A, O>(",
        "pub fn rank_designs<A, O>(",
    ),
    "public raw identification": (
        "crates/antecedent/src/strategy_table/dispatch.rs",
        "pub(crate) fn identify_pag(",
        "pub fn identify_pag(",
    ),
    "public structure identification": (
        "crates/antecedent/src/identify_api.rs",
        "pub(crate) fn identify_study(",
        "pub fn identify_study(",
    ),
    "re-exported static identification variant": (
        "crates/antecedent/src/analysis/surface/estimate.rs",
        "pub use antecedent_estimate::{",
        "pub use antecedent_estimate::{identify_static_query, ",
    ),
    "re-exported tiered identifier": (
        "crates/antecedent/src/analysis/surface/identify.rs",
        "pub use antecedent_identify::CatalogTransportResult;",
        "pub use antecedent_identify::CatalogTransportResult;\n"
        "pub use antecedent_identify::identify_tiered;",
    ),
    "public class identification variant": (
        "crates/antecedent/src/strategy_table/dispatch.rs",
        "pub(crate) fn identify_cpdag(",
        "pub fn identify_cpdag(",
    ),
    "context-free identification in a binding": (
        "python/src/prepared_api/prepare_effect.rs",
        ".identify_structure_within(&ctx)",
        ".identify_structure()",
    ),
    "registry row for a raw entry": (
        "release/python_facade_surface.toml",
        '[[entry]]\nrust = "antecedent::design::preview_design_rank"',
        '[[entry]]\nrust = "antecedent::identify_api::identify_with"\nkind = "fn"\n'
        'status = "internal"\nreason = "x"\n\n[[entry]]\n'
        'rust = "antecedent::design::preview_design_rank"',
    ),
}


def bypass_problems_after(edit: Callable[[Path], None]) -> list[str]:
    with tempfile.TemporaryDirectory() as scratch:
        destination = Path(scratch)
        bypass_overlay(destination)
        edit(destination)
        return compiler_bypass_problems(destination)


def appended(rel: str, text: str) -> Callable[[Path], None]:
    def edit(destination: Path) -> None:
        append(destination, rel, text)

    return edit


class CompilerBypass(unittest.TestCase):
    def test_the_repository_reopens_no_bypass(self):
        self.assertEqual(compiler_bypass_problems(), [])

    def test_each_reopened_bypass_is_reported(self):
        for label, (rel, old, new) in BYPASS_CASES.items():
            with self.subTest(label):
                self.assertTrue(
                    bypass_problems_after(lambda d, rel=rel, old=old, new=new: mutated(d, rel, old, new))
                )

    def test_a_python_native_imported_outside_its_wrapper_is_reported(self):
        self.assertTrue(
            bypass_problems_after(
                appended("python/antecedent/elsewhere.py", "from ._native import _identify_ate\n")
            )
        )

    def test_a_retired_identify_native_named_again_in_its_wrapper_is_reported(self):
        for native in ("_identify_ate", "_identify_ate_admg", "_binary_iv_ate_bounds"):
            with self.subTest(native):
                wrapper = "python/antecedent/identify.py" if native.startswith("_binary") else "python/antecedent/estimation.py"
                self.assertTrue(
                    bypass_problems_after(appended(wrapper, f"\nfrom ._native import {native}\n"))
                )

    def test_a_binding_calling_a_raw_identification_entry_is_reported(self):
        self.assertTrue(
            bypass_problems_after(
                appended(
                    "python/src/direct_identify_api.rs",
                    "fn run() { let _ = antecedent::identify::identify_tiered(&background, &query); }\n",
                )
            )
        )

    def test_a_retired_native_exported_again_by_the_extension_is_reported(self):
        self.assertTrue(
            bypass_problems_after(
                appended(
                    "python/src/bounds_api.rs",
                    '\n#[pyfunction(name = "_binary_iv_ate_bounds")]\nfn again() {}\n',
                )
            )
        )


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class ClassificationGate(unittest.TestCase):
    def test_the_repository_passes_and_each_planted_bypass_is_flagged(self):
        try:
            run_classification_cases()
        except SystemExit as stop:
            if stop.code not in (None, 0):
                self.fail(str(stop.code))


class DerivedResultTypes(unittest.TestCase):
    """The result types are derived; a new one is caught without being listed anywhere."""

    PLANTED = (
        # A new result type: it holds a published result in a public field.
        "pub struct antecedent::planted::PlantedEffect\n"
        "pub field antecedent::planted::PlantedEffect::estimate: "
        f"{EFFECT}\n"
        "pub fn antecedent::planted::planted_effect(data: &antecedent_data::dataset::TabularData)"
        " -> core::result::Result<antecedent::planted::PlantedEffect, antecedent::CausalError>\n"
        # A new result type: it hands out a published result by reference from a private field.
        "pub struct antecedent::planted::PlantedReport\n"
        "pub fn <antecedent::planted::PlantedReport>::fn effect(&self) -> "
        f"&{EFFECT}\n"
        "pub fn antecedent::planted::planted_report(rows: &[f64])"
        " -> core::result::Result<antecedent::planted::PlantedReport, antecedent::CausalError>\n"
    )

    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory(prefix="compiled-path-derived-")
        root = Path(cls.scratch.name)
        overlay(root)
        cls.baseline = set(compiled_path_problems(root, ROOT))
        append(root, "release/public_api/antecedent.txt", cls.PLANTED)
        append(root, MANIFEST, "\n[result_types]\nseed = []\n")
        cls.planted = [p for p in compiled_path_problems(root, ROOT) if p not in cls.baseline]

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def flagged(self, path: str) -> bool:
        return any(problem.startswith(f"{path}: unclassified") for problem in self.planted)

    def test_a_new_function_returning_a_new_type_holding_a_result_is_caught(self):
        self.assertTrue(self.flagged("antecedent::planted::planted_effect"), self.planted)

    def test_a_type_handing_out_a_result_by_reference_holds_it(self):
        self.assertTrue(self.flagged("antecedent::planted::planted_report"), self.planted)
        # The accessor reads what its receiver holds: derived, not owed.
        self.assertFalse(self.flagged("antecedent::planted::PlantedReport::effect"), self.planted)

    def test_a_listed_seed_is_refused(self):
        self.assertTrue(any("[result_types] is derived" in p for p in self.planted), self.planted)


class LoweringRecord(unittest.TestCase):
    REGISTRY = "route_lowerings! {\n    StaticOne => lower_one as Kind,\n}\n"

    def layout(self, root: Path, routes: str, cells: str) -> None:
        write(root, "crates/antecedent/src/analysis/lowering/registry.rs", self.REGISTRY)
        write(root, "assurance/support/supported_routes.toml", routes)
        write(root, "assurance/support/generated/matrix_recipes.toml", "[recipes]\n" + cells)

    @staticmethod
    def route(coordinate: str, lowering: str = "StaticOne") -> str:
        return f'[[route]]\ncoordinate = "{coordinate}"\nlowering = "{lowering}"\n'

    @staticmethod
    def cell(query: str) -> str:
        return f'"{query}/g/s/i/v" = {{ route = "StaticOne", estimators = ["e"] }}\n'

    def problems(self, routes: str, cells: str) -> list[str]:
        with tempfile.TemporaryDirectory() as scratch:
            self.layout(Path(scratch), routes, cells)
            return lowering_record_problems(Path(scratch))

    def test_one_route_per_cell_naming_a_registered_cell_is_clean(self):
        routes = self.route("a:g:s:i:v") + self.route("b:g:s:i:v")
        self.assertEqual(self.problems(routes, self.cell("a") + self.cell("b")), [])

    def test_a_cell_without_a_route_and_a_route_without_a_cell_are_reported(self):
        found = self.problems(self.route("a:g:s:i:v"), self.cell("a") + self.cell("b"))
        self.assertTrue(any("b:g:s:i:v" in line and "no route" in line for line in found))
        found = self.problems(self.route("a:g:s:i:v") + self.route("c:g:s:i:v"), self.cell("a"))
        self.assertTrue(any("c:g:s:i:v" in line and "no supported cell" in line for line in found))

    def test_a_duplicate_route_is_reported(self):
        routes = self.route("a:g:s:i:v") * 2
        self.assertTrue(self.problems(routes, self.cell("a")))

    def test_a_missing_or_unregistered_lowering_is_reported(self):
        self.assertTrue(self.problems(self.route("a:g:s:i:v", "Unknown"), self.cell("a")))
        bare = '[[route]]\ncoordinate = "a:g:s:i:v"\n'
        self.assertTrue(self.problems(bare, self.cell("a")))


class RustSourceScans(unittest.TestCase):
    LOWERING = "crates/antecedent/src/analysis/lowering/plan.rs"
    EXECUTE = "crates/antecedent/src/analysis/execute/run.rs"

    def scan(self, scan, rel: str, text: str) -> list[str]:
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            write(root, rel, text)
            return scan(root)

    def test_a_surviving_partial_lowering_is_reported(self):
        for text in (
            "let depth = LoweringDepth::Generic;\n",
            "let width = WidthSource::SchemaBound;\n",
            "fn generic() {}\n",
        ):
            with self.subTest(text):
                self.assertTrue(self.scan(partial_lowering_problems, self.LOWERING, text))
        self.assertEqual(
            self.scan(partial_lowering_problems, self.LOWERING, "// LoweringDepth::Generic\nfn full() {}\n"),
            [],
        )

    def test_library_code_re_entering_the_public_builder_is_reported(self):
        for text in ("let s = Study::tabular(data);\n", "let b = StudyBuilder::new();\n", "study_builder.build();\n"):
            with self.subTest(text):
                self.assertTrue(self.scan(reentry_problems, self.EXECUTE, text))

    def test_test_items_and_test_files_may_build_a_study(self):
        gated = "#[cfg(test)]\nmod fixture {\n    fn f() { Study::tabular(data); }\n}\n"
        self.assertEqual(self.scan(reentry_problems, self.EXECUTE, gated), [])
        self.assertEqual(
            self.scan(reentry_problems, "crates/antecedent/src/analysis/execute/run_tests.rs", "Study::tabular(d);\n"),
            [],
        )

    def test_an_execution_context_literal_outside_the_core_is_reported(self):
        literal = "fn f() { let c = ExecutionContext { threads: 1 }; }\n"
        self.assertTrue(self.scan(context_literal_problems, "crates/antecedent/src/x.rs", literal))
        self.assertTrue(self.scan(context_literal_problems, "python/src/x.rs", literal))
        self.assertEqual(self.scan(context_literal_problems, "crates/antecedent-core/src/x.rs", literal), [])
        declaration = "impl ExecutionContext {\n    fn f() {}\n}\n"
        self.assertEqual(self.scan(context_literal_problems, "crates/antecedent/src/x.rs", declaration), [])


class DirectProducers(unittest.TestCase):
    """The producer and its exact native publication join in both directions."""

    EXACT = "@_direct_evidence.producer(native=('exact_bridge',))\n"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        write(
            self.root,
            "python/src/fixture.rs",
            "#[pyfunction]\nfn exact_bridge() {}\n#[pyfunction]\nfn other_bridge() {}\n"
            "fn register() {\n  wrap_pyfunction!(exact_bridge, module);\n"
            "  wrap_pyfunction!(other_bridge, module);\n}\n",
        )

    def producer(self, annotation: str):
        write(
            self.root,
            "python/antecedent/fixture.py",
            "from . import _native, _direct_evidence\n"
            "class Result:\n    direct_evidence: object\n"
            + annotation
            + "def exact():\n    return Result(_native.exact_bridge())\n",
        )
        return direct_producer_claims(self.root)

    def test_derives_exact_producer_bridge(self):
        claims, issues = self.producer(self.EXACT)
        self.assertEqual(issues, [])
        self.assertEqual(
            claims["direct", "direct.fixture.exact"]["native"],
            ["python/src/fixture.rs::exact_bridge"],
        )

    def test_detects_annotation_removal(self):
        _, issues = self.producer("")
        self.assertIn("needs one producer annotation", issues[0])

    def test_wrapper_cannot_declare_its_own_assay(self):
        _, issues = self.producer(self.EXACT.replace("native=", "performance=('a', 'b'), native="))
        self.assertIn("unexpected producer metadata", issues[0])

    def test_detects_neighbor_bridge_credit(self):
        _, issues = self.producer(self.EXACT.replace("'exact_bridge'", "'other_bridge'"))
        self.assertIn("differs from the calls", issues[0])

    def test_a_declared_calibration_reason_is_refused(self):
        _, issues = self.producer(self.EXACT.replace("',))", "',), calibration_reason='x')"))
        self.assertIn("unexpected producer metadata", issues[0])


class NonDirectForwarders(unittest.TestCase):
    """A forwarder row without `direct = true` is a non-deprecated kernel item reachable from
    the facade; the check is on by default."""

    ROW = {"disposition": "forwarder", "unit": "DiscoverStatic"}

    def problems(self, row, strict):
        return _row_problems("antecedent_discovery::Pc::run", row, None, "", set(), False,
                             strict=strict)

    def test_a_non_direct_forwarder_fails_when_strict(self):
        issues = self.problems(self.ROW, True)
        self.assertTrue(any("without direct = true" in issue for issue in issues), issues)

    def test_a_direct_forwarder_passes_when_strict(self):
        issues = self.problems({**self.ROW, "direct": True}, True)
        self.assertFalse(any("without direct = true" in issue for issue in issues), issues)

    def test_the_check_is_on_by_default(self):
        issues = self.problems(self.ROW, None)
        self.assertTrue(any("without direct = true" in issue for issue in issues), issues)


if __name__ == "__main__":
    unittest.main()
