"""Shared readers for the parity gates.

`tomllib` is the parser, so the gates see the rows a real TOML parser sees
(multi-line strings, single-quoted literals, CRLF files, indented keys and
trailing comments included). The pending/done capability catalogs are retired;
support is `assurance/support`.

    from parity_rows import ...      # scripts/ is put on sys.path by the gates

* `rows(path)` / `find_row(path, id)`: the parsed rows.
* `honesty_problems(...)`: an inventory's retired/incomplete statuses and the
  evidence map for its `done` rows.
* `evidence_map_problems(...)`: the same evidence check for a curated subset of ids
  that may live in several manifests.
* `require_done(...)`, `exit_artifact_problems(...)`, `finish(...)`.

Evidence is the file (or fixture directory) that carries a row's behaviour. A test
file or a fixture directory must actually hold tests or fixtures, so deleting every
test in the cited file turns the gate red instead of leaving a path that merely
exists. The tests themselves run in the engineering and scientific lanes (`scripts/test.sh`).
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import re
import sys
from pathlib import Path

from _repo import load_toml

RETIRED_CATALOG_DIRECTORIES = ("contract", "release", "engineering", "assurance/support")


def retired_catalog_problems(root: Path) -> list[str]:
    """Registry files that carry a `[[capabilities]]` table, a retired catalog.

    Support lives in `assurance/support`; evidence lives in the verification and
    measurement records. A catalog put back would match no honesty check.
    """
    problems = []
    for base in RETIRED_CATALOG_DIRECTORIES:
        for path in sorted(root.glob(f"{base}/*.toml")):
            if re.search(r"^\[\[capabilities\]\]", path.read_text(encoding="utf-8"), re.M):
                problems.append(
                    f"{path.relative_to(root).as_posix()}: capability inventories are retired; "
                    "support is assurance/support and evidence is a verification record"
                )
    return problems

# The gates run from the repository root (or from an overlay of it in a self-test).
ROOT = Path.cwd()

RETIRED = ("intentional_deviation",)

# These schemas use `reason` for explanatory prose. Their explicitly typed
# calibration_reason/reason_code fields still consume the closed vocabulary.
REASON_PROSE_SCHEMAS = frozenset({
    "support_refusal_reasons.toml", "support_n_a.toml", "support_axes.toml",
    "support_graphless.toml", "python_facade_surface.toml",
    "estimator_route_residual.toml", "compiled_path.toml",
    "slow_correctness_tests.toml",
})


def reason_obligation(path: Path, key: str) -> str | None:
    if key == "calibration_reason":
        return "calibration"
    if key == "reason_code":
        return "runtime_refusal"
    if key == "reason" and path.name not in REASON_PROSE_SCHEMAS:
        return "python_product" if path.name == "python_products.toml" else "claim"
    return None


def runtime_code_literals(path: Path, text: str) -> list[str]:
    """Scientific refusal codes, excluding one separately typed device vocabulary.

    A device fallback diagnostic is not a scientific refusal. The exception is
    scoped to its exact module and impl, not every code() method in that file.
    """
    from test_evidence import _match_bracket, mask_rust

    masked = mask_rust(text)
    impls = [(m.group(1), m.end() - 1, _match_bracket(masked.skeleton, m.end() - 1))
             for m in re.finditer(r"\bimpl\s+(\w+)\s*\{", masked.skeleton)]
    found = []
    for method in re.finditer(r"\bfn\s+code\s*\(\s*&self\s*\)\s*->\s*&\s*'static\s+str\s*\{", masked.skeleton):
        owners = [name for name, start, end in impls if start < method.start() < end]
        if path.as_posix() == "crates/antecedent-learn-burn/src/policy.rs" and owners == ["FallbackReason"]:
            continue
        end = _match_bracket(masked.skeleton, method.end() - 1)
        found.extend(re.findall(r'=>\s*"([a-z][a-z0-9_]+)"', masked.code[method.end():end]))
    return found


def raw_reason_emissions(path: Path) -> list[int]:
    """Line numbers of unchecked reason prefixes in compiled product code.

    Follow module ownership so a cfg(test) child in a separate file is excluded,
    while product code after an inline test module is still checked.
    """
    from capability_source import nontest_rust

    source = nontest_rust(path)
    return [number for number, line in enumerate(source.splitlines(), 1)
            if '"reason=' in line and "concat!" not in line]


def rows(path: str | Path, table: str = "capabilities") -> list[dict]:
    """Rows of `[[table]]` in `path` (relative to the repo root), parsed by tomllib."""
    p = Path(path)
    p = p if p.is_absolute() else ROOT / p
    return load_toml(p).get(table, [])


def find_row(path: str | Path, cid: str) -> dict | None:
    return next((r for r in rows(path) if r.get("id") == cid), None)


def _evidence_problem(cid: str, rel: str) -> str | None:
    """Why `rel` cannot be evidence for row `cid`, or None."""
    p = ROOT / rel
    if not p.exists():
        return f"{cid} evidence missing: {rel}"
    if p.is_dir():
        if not any(f.is_file() for f in p.rglob("*")):
            return f"{cid} evidence directory is empty: {rel}"
        return None
    if p.stat().st_size == 0:
        return f"{cid} evidence file is empty: {rel}"
    p.read_text(errors="ignore", encoding="utf-8")
    if "/tests/" in p.as_posix() and p.suffix in {".rs", ".py"}:
        # Inspect actual test declarations and assertions, not textual tokens in
        # comments, docstrings, ignored tests or unrelated helper functions.
        from capability_source import assertion_problems
        from test_evidence import (
            python_test_declarations,
            rust_items,
            rust_test_declaration_problems,
            static_python_test,
        )

        if p.suffix == ".rs":
            _, items = rust_items(p.resolve())
            names = {item.name for item in items if item.kind == "fn"}
            live = any(not rust_test_declaration_problems(p.resolve(), name)
                       and not assertion_problems(p.resolve(), name) for name in names)
        else:
            try:
                declarations = python_test_declarations(p.resolve())
                live = any(
                    not item["static_skip_or_xfail"]
                    and (item["assertion_nodes"] > 0 if "." in item["selector"] else
                         not static_python_test(p.resolve(), item["selector"])
                         and not assertion_problems(p.resolve(), item["selector"]))
                    for item in declarations
                )
            except (SyntaxError, ValueError):
                live = False
        if not live:
            return f"{cid} evidence {rel} has no live asserting test function"
    return None


def honesty_problems(
    manifest: str,
    evidence: dict[str, str],
    *,
    blocked: tuple[str, ...] = (),
    all_done: bool = False,
) -> list[str]:
    """Problems with one inventory: retired statuses, and `done` rows without evidence.

    A `done` row must be named in `evidence`; a row whose status is retired (or in
    `blocked`) fails, and with `all_done` so does any status but `done`. Evidence
    ids that no longer name a row also fail, so the map cannot outlive the
    inventory it describes."""
    problems: list[str] = []
    seen: set[str] = set()
    for row in rows(manifest):
        cid, status = row.get("id"), row.get("status")
        seen.add(cid)
        if status in RETIRED:
            problems.append(f"{cid}: {status} is retired; use pending or done")
            continue
        if status in blocked:
            problems.append(f"{manifest}: {cid} still {status}")
            continue
        if status != "done":
            if all_done:
                problems.append(f"{manifest} {cid} status={status}")
            continue
        rel = evidence.get(cid)
        if not rel:
            problems.append(f"{cid} (status={status}) has no evidence mapping")
            continue
        if (msg := _evidence_problem(cid, rel)) is not None:
            problems.append(msg)
    for cid in sorted(set(evidence) - seen):
        problems.append(f"evidence map names {cid}, which is not a row of {manifest}")
    return problems


def evidence_map_problems(evidence: dict[str, str], manifests: list[str]) -> list[str]:
    """Each id in `evidence` must be a `done` row of one of `manifests` with real evidence."""
    all_rows = [r for m in manifests for r in rows(m)]
    by_id = {r.get("id"): r for r in all_rows}
    seen: set[str] = set()
    problems: list[str] = []
    for row in all_rows:
        cid = row.get("id")
        if cid in seen:
            problems.append(f"duplicate capability id {cid}")
        seen.add(cid)
    for cid, rel in evidence.items():
        row = by_id.get(cid)
        if row is None:
            problems.append(f"{cid} missing from {', '.join(manifests)}")
        elif row.get("status") != "done":
            problems.append(f"{cid} status={row.get('status')} (expected done)")
        elif (msg := _evidence_problem(cid, rel)) is not None:
            problems.append(msg)
    return problems


def require_done(manifest: str, ids: list[str] | tuple[str, ...], gate: str) -> list[str]:
    """Rows other inventories must have closed for `gate` to pass."""
    all_rows = rows(manifest)
    by_id = {r.get("id"): r for r in all_rows}
    seen: set[str] = set()
    problems = []
    for row in all_rows:
        cid = row.get("id")
        if cid in seen:
            problems.append(f"duplicate capability id {cid} in {manifest}")
        seen.add(cid)
    for cid in ids:
        row = by_id.get(cid)
        if row is None:
            problems.append(f"{cid} missing from {manifest}")
        elif row.get("status") != "done":
            problems.append(f"{cid} must be status=done when {gate} gate passes")
    return problems


def exit_artifact_problems(paths: list[str]) -> list[str]:
    return [f"required exit artifact missing or empty: {p}" for p in paths
            if not (ROOT / p).is_file() or (ROOT / p).stat().st_size == 0]


def finish(label: str, problems: list[str], ok_message: str) -> None:
    """Print the verdict and exit non-zero on any problem."""
    if problems:
        print(f"{label} gate FAILED:")
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print(ok_message)
