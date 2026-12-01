#!/usr/bin/env python3
"""Path-prefix equivalence for the assurance directory move.

A stored path may be rewritten only by substituting a moved prefix. A byte that
is not that substitution stays a real change: fingerprints are carried and
resolution digests rebound only when every compared input passes that test.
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


import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

from _repo import load_toml

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "target" / "assurance-move-snapshot.json"
REASON = "assurance directory move"
AUTHOR = "charles"

# Longest old prefix is substituted first, through a placeholder, so a new path
# that still contains an old prefix is not rewritten twice.
PREFIXES: tuple[tuple[str, str], ...] = (
    ("parity/evidence_objects/", "assurance/evidence_objects/"),
    ("parity/fingerprint_inputs.toml", "assurance/fingerprint_inputs.toml"),
    ("parity/passes.json", "assurance/passes.json"),
    ("formal/identity_sites.toml", "assurance/identity/identity_sites.toml"),
    ("scripts/identity_sites.py", "assurance/identity/identity_sites.py"),
    ("scripts/scientific_records.py", "assurance/verification/scientific_records.py"),
    ("scripts/measure_calibration.sh", "assurance/measurement.sh"),
    ("docs/calibration-runtime.md", "assurance/measurement/calibration-runtime.md"),
    ("nix/calibration-release.nix", "assurance/measurement/calibration-release.nix"),
    ("../calibration-release.nix", "../../assurance/measurement/calibration-release.nix"),
    ("scripts/assurance.py", "assurance/proofs.py"),
    ("scripts/formal_receipts.py", "assurance/formal_receipts.py"),
    ("scripts/standing_sites.py", "assurance/standing_sites.py"),
    ("scripts/calibration_family_manifest.json", "assurance/measurement/calibration_family_manifest.json"),
    ("scripts/calibration_family_labels.json", "assurance/measurement/calibration_family_labels.json"),
    ("scripts/test_calibration_acceptance_counts.py", "assurance/measurement/test_calibration_acceptance_counts.py"),
    ("scripts/test_calibration_build_cache.py", "assurance/measurement/test_calibration_build_cache.py"),
    ("scripts/test_calibration_decision_logs.py", "assurance/measurement/test_calibration_decision_logs.py"),
    ("scripts/test_calibration_decision.py", "assurance/measurement/test_calibration_decision.py"),
    ("scripts/test_calibration_exact_filters.py", "assurance/measurement/test_calibration_exact_filters.py"),
    ("scripts/test_calibration_family.py", "assurance/measurement/test_calibration_family.py"),
    ("scripts/test_calibration_groups.py", "assurance/measurement/test_calibration_groups.py"),
    ("scripts/test_calibration_key_aliases.py", "assurance/measurement/test_calibration_key_aliases.py"),
    ("scripts/test_calibration_preflight.py", "assurance/measurement/test_calibration_preflight.py"),
    ("scripts/test_calibration_probe.py", "assurance/measurement/test_calibration_probe.py"),
    ("scripts/test_calibration_readiness_parsing.py", "assurance/measurement/test_calibration_readiness_parsing.py"),
    ("scripts/test_calibration_runner.py", "assurance/measurement/test_calibration_runner.py"),
    ("scripts/test_calibration_shards.py", "assurance/measurement/test_calibration_shards.py"),
    ("scripts/test_calibration_source_groups.py", "assurance/measurement/test_calibration_source_groups.py"),
    ("scripts/test_calibration_status.py", "assurance/measurement/test_calibration_status.py"),
    ("scripts/calibration_allocations.py", "assurance/measurement/calibration_allocations.py"),
    ("scripts/calibration_case_audit.py", "assurance/measurement/calibration_case_audit.py"),
    ("scripts/calibration_decision_logs.py", "assurance/measurement/calibration_decision_logs.py"),
    ("scripts/calibration_decision.py", "assurance/measurement/calibration_decision.py"),
    ("scripts/calibration_estimates.py", "assurance/measurement/calibration_estimates.py"),
    ("scripts/calibration_family.py", "assurance/measurement/calibration_family.py"),
    ("scripts/calibration_groups.py", "assurance/measurement/calibration_groups.py"),
    ("scripts/calibration_judgments.py", "assurance/measurement/calibration_judgments.py"),
    ("scripts/calibration_key_aliases.py", "assurance/measurement/calibration_key_aliases.py"),
    ("scripts/calibration_preflight.py", "assurance/measurement/calibration_preflight.py"),
    ("scripts/calibration_probe.py", "assurance/measurement/calibration_probe.py"),
    ("scripts/calibration_runner.py", "assurance/measurement/calibration_runner.py"),
    ("scripts/calibration_shards.py", "assurance/measurement/calibration_shards.py"),
    ("scripts/calibration_source_groups.py", "assurance/measurement/calibration_source_groups.py"),
    ("scripts/calibration_status.py", "assurance/measurement/calibration_status.py"),
    ("provenance/", "assurance/verification/provenance/"),
    ("parity/support_refusal_reasons.toml", "assurance/support/support_refusal_reasons.toml"),
    ("parity/support_graphless.toml", "assurance/support/support_graphless.toml"),
    ("parity/support_cells.toml", "assurance/support/support_cells.toml"),
    ("parity/support_axes.toml", "assurance/support/support_axes.toml"),
    ("parity/support_n_a.toml", "assurance/support/support_n_a.toml"),
    ("parity/capability_records.toml", "assurance/support/capability_records.toml"),
    ("parity/supported_routes.toml", "assurance/support/supported_routes.toml"),
    ("parity/scientific_records.toml", "assurance/verification/records.toml"),
    ("parity/scientific_tests.toml", "assurance/verification/scientific_tests.toml"),
    ("parity/coverage_records.toml", "assurance/measurement/records.toml"),
    ("parity/assurance_records.toml", "assurance/proof_records.toml"),
    ("parity/operation_records.toml", "assurance/operation_records.toml"),
    ("parity/evidence_resolutions.toml", "assurance/evidence_resolutions.toml"),
    ("parity/calibration_decision_allocations.json", "assurance/measurement/calibration_decision_allocations.json"),
    ("parity/calibration_gate_carries.toml", "assurance/measurement/calibration_gate_carries.toml"),
    ("parity/calibration_gates.toml", "assurance/measurement/calibration_gates.toml"),
    ("parity/calibration_groups.toml", "assurance/measurement/calibration_groups.toml"),
    ("parity/calibration_key_alias_native.json", "assurance/measurement/calibration_key_alias_native.json"),
    ("parity/calibration_key_aliases.toml", "assurance/measurement/calibration_key_aliases.toml"),
    ("parity/calibration_obligations.toml", "assurance/measurement/calibration_obligations.toml"),
    ("parity/calibration_probe_attestations.toml", "assurance/measurement/calibration_probe_attestations.toml"),
    ("parity/pending_measurement.toml", "assurance/measurement/pending_measurement.toml"),
    ("parity/unmeasured_statements.toml", "assurance/measurement/unmeasured_statements.toml"),
    ("parity/unit_index.json", "assurance/unit_index.json"),
    ("parity/evidence_links.json", "assurance/evidence_links.json"),
    ("parity/evidence_baseline.json", "assurance/evidence_baseline.json"),
    ("formal/adversarial", "assurance/adversarial"),
    ("formal/", "assurance/proofs/"),
    ("fuzz/", "assurance/fuzz/"),
    ("parity/release_snapshots", "release/release_snapshots"),
    ("parity/acceptance_manifest.toml", "release/acceptance_manifest.toml"),
    ("parity/python_facade_surface.toml", "release/python_facade_surface.toml"),
    ("parity/python_products.toml", "release/python_products.toml"),
    ("parity/public_api", "release/public_api"),
    ("parity/claims.toml", "release/claims.toml"),
    ("parity/release.toml", "release/release.toml"),
    ("parity/reason_details.toml", "contract/reason_details.toml"),
    ("parity/reason_codes.toml", "contract/reason_codes.toml"),
    ("parity/producer_consumer.toml", "contract/producer_consumer.toml"),
    ("parity/identity.toml", "contract/identity.toml"),
    ("parity/limits.toml", "contract/limits.toml"),
    ("parity/short_series_thresholds.toml", "assurance/measurement/short_series_thresholds.toml"),
    ("parity/adversarial_campaign.toml", "assurance/adversarial/adversarial_campaign.toml"),
    ("parity/fixture_reviews", "assurance/verification/fixture_reviews"),
    ("parity/method_children", "assurance/verification/method_children"),
    ("parity/method_specs", "assurance/verification/method_specs"),
    ("parity/evidence_ledger.toml", "assurance/verification/evidence_ledger.toml"),
    ("parity/gcm_conformance.toml", "assurance/verification/gcm_conformance.toml"),
    ("parity/oracle_closure.toml", "assurance/verification/oracle_closure.toml"),
    ("parity/baselines", "assurance/verification/baselines"),
    ("parity/fixtures", "assurance/verification/fixtures"),
    ("parity/cyclic", "assurance/verification/cyclic"),
    ("parity/cross_world_capability.toml", "assurance/support/cross_world_capability.toml"),
    ("parity/estimator_route_residual.toml", "assurance/support/estimator_route_residual.toml"),
    ("parity/estimator_validity.toml", "assurance/support/estimator_validity.toml"),
    ("parity/missing_policy_support.toml", "assurance/support/missing_policy_support.toml"),
    ("parity/feature_packages.toml", "assurance/support/feature_packages.toml"),
    ("parity/route_obligations.toml", "assurance/support/route_obligations.toml"),
    ("parity/adaptive_procedures.toml", "assurance/support/adaptive_procedures.toml"),
    ("parity/capability_gaps.toml", "assurance/support/capability_gaps.toml"),
    ("parity/compiled_units.toml", "assurance/support/compiled_units.toml"),
    ("parity/compiled_path.toml", "assurance/support/compiled_path.toml"),
    ("parity/transport_stages.toml", "assurance/support/transport_stages.toml"),
    ("parity/capabilities", "assurance/support/capabilities"),
    ("parity/generated", "assurance/support/generated"),
    ("parity/permitted_upstream_name_files.toml", "engineering/permitted_upstream_name_files.toml"),
    ("parity/rust_execution_sources.json", "engineering/rust_execution_sources.json"),
    ("parity/slow_correctness_tests.toml", "engineering/slow_correctness_tests.toml"),
    ("parity/test_registry.toml", "engineering/test_registry.toml"),
    ("parity/cost_model.toml", "engineering/cost_model.toml"),
    ("parity/python_capabilities", "engineering/python_capabilities"),
    ("parity/matching_spatial", "engineering/matching_spatial"),
    ("parity/polars_decision", "engineering/polars_decision"),
    ("parity/evidence_audit", "engineering/evidence_audit"),
    ("parity/solver_scope", "engineering/solver_scope"),
    ("parity/blas_layout", "engineering/blas_layout"),
)

# Relocations that also retarget a relative reference inside the moved file.
FILE_FIXES: dict[str, tuple[tuple[str, str], ...]] = {
    "assurance/measurement/calibration-release.nix": (
        ("readFile ../flake.lock", "readFile ../../flake.lock"),
        ("./evidence-common.nix", "../nix/evidence-common.nix"),
    ),
    "assurance/measurement/test_calibration_acceptance_counts.py": (
        ("Path(__file__).resolve().parents[1]", "Path(__file__).resolve().parents[2]"),
    ),
}

SKIP_PARTS = {".git", ".worktrees", "target", "result", ".lake", "release_snapshots"}
SKIP_FILES = {"scripts/path_rebind.py", "scripts/test_path_rebind.py"}

_ORDERED = tuple(sorted(PREFIXES, key=lambda item: len(item[0]), reverse=True))
_REVERSED = tuple(sorted(PREFIXES, key=lambda item: len(item[1]), reverse=True))


def _substitute(text: str, pairs: tuple[tuple[str, str], ...], mark: str) -> str:
    tokens = []
    for index, (source, target) in enumerate(pairs):
        token = f"\x00{mark}{index:04d}\x00"
        text = text.replace(source, token)
        tokens.append((token, target))
    for token, target in tokens:
        text = text.replace(token, target)
    return text


def rewrite_text(text: str) -> str:
    """Substitute moved prefixes once. A new path is not rewritten again."""
    return _substitute(text, _ORDERED, "P")


def reverse_text(text: str) -> str:
    """The path before the directory move."""
    return _substitute(text, tuple((new, old) for old, new in _REVERSED), "R")


def rewrite_file(rel: str, text: str) -> str:
    """`rewrite_text` plus the relative retargets of a file that itself moved."""
    text = rewrite_text(text)
    for source, target in FILE_FIXES.get(rel, ()):
        text = text.replace(source, target)
    return text


def prefix_only(old: str, new: str) -> bool:
    """True when `new` is `old` with moved prefixes substituted and nothing else."""
    return rewrite_text(old) == new


def file_prefix_only(rel: str, old: str, new: str) -> bool:
    return rewrite_file(rel, old) == new


def without_import_shim(text: str) -> str:
    """Drop the import-path shim this move adds so entry points can see each other.

    This Python imports the standard-library ``sitecustomize`` before the script
    directory is on ``sys.path``, so a shim beside the script cannot run itself.
    """
    needle = "\nimport sys as _assurance_sys\n"
    start = text.find(needle)
    if start < 0:
        return text
    end = text.find("\n\n", start + 1)
    if end < 0:
        return text
    return text[:start] + text[end + 2:]


def moved_file(rel: str, old: str, new: str) -> bool:
    """True when `new` is the prefix move of `old`, plus at most the import shim."""
    rewritten = rewrite_file(rel, old)
    return rewritten == new or rewritten == without_import_shim(new)


def _git_bytes(rel: str, commit: str = "HEAD") -> bytes | None:
    shown = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True)
    return shown.stdout if shown.returncode == 0 else None


def _files(root: Path):
    for path in root.iterdir():
        if path.name in SKIP_PARTS or path.name == "evidence_objects":
            continue
        if path.is_dir():
            yield from _files(path)
        elif path.is_file():
            yield path


def _skip(rel: str) -> bool:
    parts = set(Path(rel).parts)
    if parts & SKIP_PARTS or rel in SKIP_FILES:
        return True
    if rel.startswith("assurance/evidence_objects/") or rel.startswith("parity/evidence_objects/"):
        return True
    return False


def rewrite_tree() -> int:
    changed = 0
    for path in _files(ROOT):
        rel = path.relative_to(ROOT).as_posix()
        if _skip(rel):
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if rel not in FILE_FIXES and not any(old in text for old, _ in PREFIXES):
            continue
        new = rewrite_file(rel, text)
        if new != text:
            path.write_bytes(new.encode("utf-8"))
            changed += 1
    print(f"rewrote {changed} files")
    return 0


def _digest_parts(module, root: Path, record: dict) -> list[str]:
    parts = [record["id"], record["proposition"], record["scope"]]
    pins = list(module.TOOLCHAIN_FILES)
    for check in record["checks"]:
        pins += module.KIND_TOOLCHAIN_FILES[check["kind"]]
        parts.append(json.dumps(
            {key: check[key] for key in sorted(check) if key not in {"files", "rust_items", "model_items"}},
            sort_keys=True,
        ))
        for rel in module.check_files(check):
            parts += [rel, module._read(root, rel)]
        for field in ("rust_items", "model_items"):
            for binding in check.get(field, []):
                parsed = module.rust_items.File(module._read(root, binding["file"]))
                for locator in binding["items"]:
                    digest = parsed.digest(locator, "full")
                    if digest is None:
                        raise module.Problem(f"{record['id']}: no Rust item {locator} in {binding['file']}")
                    parts += ([field] if field == "model_items" else []) + [binding["file"], locator, digest]
    for rel in sorted(set(pins)):
        parts += [rel, module._read(root, rel)]
    return parts


def _sha(parts: list[str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def snapshot() -> int:
    import assurance
    import evidence_residue as residue

    records = load_toml(ROOT / assurance.RECORDS).get("records", [])
    proof = {}
    for record in records:
        proof[record["id"]] = _digest_parts(assurance, ROOT, record)
    sources = residue.claim_sources()
    claims = {}
    for unit, row in sources.items():
        payload = _unit_payload(sources, unit)
        if payload is not None:
            claims[f"{unit[0]}:{unit[1]}"] = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    import evidence_baseline as baseline

    items = {}
    for item in baseline.load()["items"]:
        payload = {"kind": item["kind"], "id": item["id"], "evidence": item["evidence"]}
        items[f"{item['kind']}:{item['id']}"] = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps({"proof": proof, "claims": claims, "items": items}), encoding="utf-8")
    print(f"snapshotted {len(proof)} proof records, {len(claims)} claims, {len(items)} baseline items")
    return 0


def _unit_payload(sources: dict, unit: tuple[str, str]):
    import evidence_residue as residue

    if unit[0] == "construction":
        from unit_index import construction_binding

        cell, _, key = unit[1].partition("#")
        row = sources.get(("matrix", cell))
        if row is None or not key:
            return None
        binding = construction_binding(row, key)
        if binding is None:
            return None
        return {"construction": unit[1], "cell": residue.claim(row), "definition": binding}
    row = sources.get(unit)
    return residue.claim(row) if row is not None else None


def _load_snapshot() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def rebind_proofs() -> int:
    import proofs

    saved = _load_snapshot()["proof"]
    data = load_toml(ROOT / proofs.RECORDS)
    text = (ROOT / proofs.RECORDS).read_text(encoding="utf-8")
    updated = refused = 0
    for record in data.get("records", []):
        old_parts = saved.get(record["id"])
        if old_parts is None:
            refused += 1
            print(f"proof {record['id']}: no snapshot")
            continue
        try:
            new_parts = _digest_parts(proofs, ROOT, record)
        except proofs.Problem as error:
            refused += 1
            print(f"proof {record['id']}: {error}")
            continue
        if [rewrite_text(part) for part in old_parts] != new_parts:
            refused += 1
            print(f"proof {record['id']}: a hashed input changed beside the path prefix")
            continue
        old_digest = record["result"]["inputs_digest"]
        new_digest = _sha(new_parts)
        if old_digest == new_digest:
            continue
        needle = f'inputs_digest = "{old_digest}"'
        if text.count(needle) != 1:
            refused += 1
            print(f"proof {record['id']}: inputs digest is not a unique field")
            continue
        text = text.replace(needle, f'inputs_digest = "{new_digest}"', 1)
        updated += 1
    if updated:
        (ROOT / proofs.RECORDS).write_text(text, encoding="utf-8", newline="\n")
    print(f"proof digests rebound {updated}; refused {refused}")
    return 1 if refused else 0


def rebind_resolutions() -> int:
    import evidence_residue as residue

    saved = _load_snapshot()
    sources = residue.claim_sources()
    import evidence_baseline as baseline

    items = {(item["kind"], item["id"]): item for item in baseline.load()["items"]}
    text = residue.RESOLUTIONS.read_text(encoding="utf-8")
    updated = refused = 0
    for resolution in residue.load_resolutions():
        item_key = residue.unit_key(str(resolution.get("item", "")))
        item = items.get(item_key)
        if item is None:
            continue
        old_item = saved["items"].get(f"{item_key[0]}:{item_key[1]}")
        new_item = json.dumps(
            {"kind": item["kind"], "id": item["id"], "evidence": item["evidence"]},
            sort_keys=True, separators=(",", ":"))
        item_ok = old_item is not None and rewrite_text(old_item) == new_item
        if item_ok and resolution.get("baseline_digest") != residue.item_digest(item):
            old = resolution["baseline_digest"]
            new = residue.item_digest(item)
            text = _replace_digest(text, old, new)
            updated += 1
        elif not item_ok and resolution.get("baseline_digest") != residue.item_digest(item):
            refused += 1
            print(f"resolution {resolution.get('item')}: baseline changed beside the path prefix")
        for unit_text, old_digest in (resolution.get("unit_digests") or {}).items():
            unit = residue.unit_key(str(unit_text))
            payload = _unit_payload(sources, unit)
            old_payload = saved["claims"].get(f"{unit[0]}:{unit[1]}")
            new_payload = None if payload is None else json.dumps(payload, sort_keys=True, separators=(",", ":"))
            new_digest = None if payload is None else residue.digest(payload)
            if old_payload is not None and new_payload is not None and rewrite_text(old_payload) == new_payload:
                if old_digest != new_digest and new_digest is not None:
                    text = _replace_digest(text, old_digest, new_digest)
                    updated += 1
            elif old_digest != new_digest:
                refused += 1
                print(f"resolution {resolution.get('item')}: {unit_text} changed beside the path prefix")
    if text != residue.RESOLUTIONS.read_text(encoding="utf-8"):
        residue.RESOLUTIONS.write_text(text, encoding="utf-8", newline="\n")
    print(f"resolution digests rebound {updated}; refused {refused}")
    return 1 if refused else 0


def _replace_digest(text: str, old: str, new: str) -> str:
    lines = []
    for line in text.splitlines(keepends=True):
        if "baseline_digest" in line or "unit_digests" in line:
            line = line.replace(f'"{old}"', f'"{new}"')
        lines.append(line)
    return "".join(lines)


_REF = re.compile(rb'"(?P<key>@|table)":"(?P<addr>[0-9a-f]{64})"')
_CHUNKS = re.compile(rb'"@chunks":\[(?P<body>[^\]]*)\]')
_ADDR = re.compile(rb"[0-9a-f]{64}")


def rebind_membership_paths() -> int:
    """Retarget a directory input whose path has no trailing slash.

    The prefix rewrite substitutes ``provenance/``. A membership input stores the
    directory as ``provenance``, so the checker still looks for the old directory.
    """
    from claim_passes import read_index, render_index, PASS_INDEX
    from evidence_objects import Store, address_of

    old = b'"path":"provenance"'
    new = b'"path":"assurance/verification/provenance"'
    store = Store(ROOT)
    objects = {address: store.get(address) for address in store.addresses()}
    rewritten = {address: data.replace(old, new) if old in data else data
                 for address, data in objects.items()}
    changed = [address for address, data in rewritten.items() if data != objects[address]]
    if len(changed) != 1:
        print(f"provenance membership objects {len(changed)}; refused")
        return 1
    final_body: dict[str, bytes] = {}
    final_address: dict[str, str] = {}

    def finish(address: str, stack: set[str]) -> str:
        done = final_address.get(address)
        if done is not None:
            return done
        if address in stack:
            raise RuntimeError(f"evidence object cycle at {address}")
        stack.add(address)
        data = rewritten[address]

        def one(match: re.Match[bytes]) -> bytes:
            target = match.group("addr").decode()
            if target in objects:
                target = finish(target, stack)
            return b'"' + match.group("key") + b'":"' + target.encode() + b'"'

        def chunks(match: re.Match[bytes]) -> bytes:
            def addr(item: re.Match[bytes]) -> bytes:
                target = item.group().decode()
                return finish(target, stack).encode() if target in objects else item.group()
            return b'"@chunks":[' + _ADDR.sub(addr, match.group("body")) + b"]"

        updated = _CHUNKS.sub(chunks, _REF.sub(one, data))
        stack.remove(address)
        final_body[address] = updated
        final_address[address] = address_of(updated)
        return final_address[address]

    for address in objects:
        finish(address, set())
    fresh = {final_address[address]: body for address, body in final_body.items()
             if final_address[address] != address}
    store.put(fresh)
    index = read_index(ROOT)
    for ref, address in list(index.items()):
        index[ref] = final_address.get(address, address)
    (ROOT / PASS_INDEX).write_text(render_index(index), encoding="utf-8", newline="\n")
    from evidence_objects import reachable
    keep: set[str] = set()
    for address in index.values():
        if store.has(address):
            keep |= reachable(store, address)
    dropped = store.compact(keep)
    print(f"provenance membership rebound; objects rewritten {len(fresh)}; dropped {len(dropped)}")
    return 0


def rewrite_objects() -> int:
    from claim_passes import read_index, render_index, PASS_INDEX
    from evidence_objects import Store, address_of, reachable

    store = Store(ROOT)
    objects = {address: store.get(address) for address in store.addresses()}
    rewritten: dict[str, bytes] = {}
    prefix_bytes = tuple(old.encode() for old, _ in PREFIXES)
    for address, data in objects.items():
        if any(old in data for old in prefix_bytes):
            rewritten[address] = rewrite_text(data.decode("utf-8")).encode()
        else:
            rewritten[address] = data
    final_body: dict[str, bytes] = {}
    final_address: dict[str, str] = {}

    def finish(address: str, stack: set[str]) -> str:
        done = final_address.get(address)
        if done is not None:
            return done
        if address in stack:
            raise RuntimeError(f"evidence object cycle at {address}")
        stack.add(address)
        data = rewritten[address]

        def one(match: re.Match[bytes]) -> bytes:
            target = match.group("addr").decode()
            if target in objects:
                target = finish(target, stack)
            return b'"' + match.group("key") + b'":"' + target.encode() + b'"'

        def chunks(match: re.Match[bytes]) -> bytes:
            def addr(item: re.Match[bytes]) -> bytes:
                target = item.group().decode()
                return finish(target, stack).encode() if target in objects else item.group()
            return b'"@chunks":[' + _ADDR.sub(addr, match.group("body")) + b"]"

        updated = _CHUNKS.sub(chunks, _REF.sub(one, data))
        stack.remove(address)
        final_body[address] = updated
        final_address[address] = address_of(updated)
        return final_address[address]

    for address in objects:
        finish(address, set())
    fresh = {final_address[address]: body for address, body in final_body.items()
             if final_address[address] != address}
    store.put(fresh)
    index_path = ROOT / PASS_INDEX
    index = read_index(ROOT)
    for ref, address in list(index.items()):
        index[ref] = final_address.get(address, address)
    index_path.write_text(render_index(index), encoding="utf-8", newline="\n")
    keep: set[str] = set()
    for address in index.values():
        if store.has(address):
            keep |= reachable(store, address)
    sys.path.insert(0, str(ROOT / "assurance" / "measurement"))
    try:
        import calibration_judgments as judgments
        for address in judgments.references(ROOT):
            if store.has(address):
                keep |= reachable(store, address)
    except (OSError, ValueError, ImportError):
        pass
    dropped = store.compact(keep)
    print(f"evidence objects rewritten {len(fresh)}; dropped {len(dropped)} unreachable")
    return 0


def _manifest_paths(manifest: dict) -> list[str]:
    paths = []
    for entry in manifest.get("inputs", []):
        kind = entry.get("kind")
        if kind in ("file", "evidence_file", "build_recipe", "rust_items", "glob", "tree", "membership"):
            if isinstance(entry.get("path"), str):
                paths.append(entry["path"])
        elif kind == "declarations" and isinstance(entry.get("name"), str):
            paths.append(entry["name"])
        elif kind == "rust_guards":
            paths.extend(path for path in entry.get("dirs") or [] if isinstance(path, str))
    return paths


def _input_prefix_only(rel: str, commit: str, cache: dict[tuple[str, str], bool]) -> bool:
    """True when the worktree file is the prefix move of the bytes at `commit`."""
    key = (commit, rel)
    if key in cache:
        return cache[key]
    path = ROOT / rel
    if path.is_dir():
        files = [item.relative_to(ROOT).as_posix() for item in path.rglob("*") if item.is_file()]
        old_rel = reverse_text(rel)
        listed = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", commit, old_rel],
            cwd=ROOT, capture_output=True, text=True)
        old_files = {line for line in listed.stdout.splitlines() if line}
        cache[key] = old_files == {reverse_text(item) for item in files} and all(
            _input_prefix_only(item, commit, cache) for item in files)
        return cache[key]
    if not path.is_file():
        cache[key] = False
        return False
    old = _git_bytes(reverse_text(rel), commit)
    if old is None:
        cache[key] = False
        return False
    new = path.read_bytes()
    try:
        cache[key] = moved_file(rel, old.decode("utf-8"), new.decode("utf-8"))
    except UnicodeDecodeError:
        cache[key] = old == new
    return cache[key]


def _carry_eligible(manifest: dict, reasons: list[str], cache: dict[tuple[str, str], bool]) -> bool:
    commit = manifest.get("commit")
    if (not isinstance(commit, str) or not reasons
            or any(not reason.startswith("input_changed:") for reason in reasons)):
        return False
    return all(_input_prefix_only(path, commit, cache) for path in _manifest_paths(manifest))


def carry_scientific() -> int:
    from evidence_manifests import Checker
    import scientific_records as records

    owed, _ = records.classify(ROOT, records.all_scientific_rows(ROOT))
    checker = Checker(ROOT)
    cache: dict[tuple[str, str], bool] = {}
    fp = None
    ledger = records.load_records(ROOT)
    carried = refused = 0
    for item in owed:
        reasons = item.get("manifest_reasons") or []
        if not reasons or any(not reason.startswith("input_changed:") for reason in reasons):
            continue
        selector = item["selector"]
        record = ledger.get(selector) or {}
        if not record.get("dependency_manifest"):
            continue
        try:
            manifest = checker.load(record["dependency_manifest"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if not _carry_eligible(manifest, reasons, cache):
            continue
        row = {key: value for key, value in item.items() if key not in ("selector", "fingerprint", "manifest_reasons")}
        try:
            fp = fp or records.current_fingerprinter(ROOT)
            reviewed = records.reviewed_fingerprint(checker, selector, record, row, fp)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
            refused += 1
            print(f"scientific {selector}: {error}")
            continue
        previous = records.carried_from(record)
        if previous == reviewed:
            continue
        record["carry"] = [*(record.get("carry") or []),
                           records.carry_entry("judgment", previous, reviewed, REASON, AUTHOR)]
        carried += 1
    if carried:
        records.write_records(ROOT, ledger)
    print(f"scientific judgments carried {carried}; refused {refused}")
    return 1 if refused else 0


def carry_calibration() -> int:
    import calibration_judgments as judgments
    import calibration_status as status
    from evidence_earning import measurement_binding, measurement_digest
    from evidence_manifests import Checker

    records = list(status.load_records())
    ledger, problems = judgments.load(ROOT)
    if problems:
        print("calibration judgments are malformed")
        return 1
    attestations = judgments.by_record(status.load_attestations())
    checker = Checker(ROOT)
    cache: dict[tuple[str, str], bool] = {}
    fp = None
    updates = {}
    refused = 0
    for record in records:
        reference = record.get("dependency_manifest")
        if not reference:
            continue
        try:
            manifest = checker.load(reference)
            result = checker.check(measurement_binding(record), reference)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if result.get("current") or not _carry_eligible(manifest, result.get("reasons") or [], cache):
            continue
        key = (record["id"], measurement_digest(record))
        try:
            fp = fp or status.tree_fingerprinter()
            prior = attestations.get(record["id"], [])
            row = ledger.get(key) or judgments.new_chain(checker, record, prior)
            start, reviewed = judgments.review(checker, record, row, fp, prior)
        except judgments.REVIEW_ERRORS as error:
            refused += 1
            print(f"calibration {record['id']}: {error}")
            continue
        chain = row["chain"]
        predecessor = chain[-1]["to_fingerprint"] if chain else start
        if predecessor == reviewed:
            continue
        entry = dict(zip(judgments.CHAIN_FIELDS, (predecessor, reviewed, REASON, AUTHOR), strict=True))
        updates[key] = {**row, "chain": [*chain, entry]}
    if updates:
        judgments.write(ROOT, updates)
    print(f"calibration judgments carried {len(updates)}; refused {refused}")
    return 1 if refused else 0


def _blob_moved(rel: str, commit: str, cache: dict[tuple[str, str], bool] | None = None) -> bool:
    key = (commit, rel)
    if cache is not None and key in cache:
        return cache[key]
    path = ROOT / rel
    if not path.is_file():
        moved = False
    else:
        old = _git_bytes(reverse_text(rel), commit)
        if old is None:
            moved = False
        else:
            new = path.read_bytes()
            try:
                moved = moved_file(rel, old.decode("utf-8"), new.decode("utf-8"))
            except UnicodeDecodeError:
                moved = old == new
    if cache is not None:
        cache[key] = moved
    return moved


def _tree_moved(checker, rel: str, commit: str, cache: dict[tuple[str, str], bool]) -> bool:
    key = (commit, rel + "/")
    if key in cache:
        return cache[key]
    members = checker.members(rel)
    listed = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, "--", reverse_text(rel)],
        cwd=ROOT, capture_output=True, text=True)
    earned = {line for line in listed.stdout.splitlines() if line} if listed.returncode == 0 else set()
    cache[key] = listed.returncode == 0 and earned == {reverse_text(item) for item in members} and all(
        _blob_moved(item, commit, cache) for item in members)
    return cache[key]


def _formal_definition_moved(old: dict, new: dict) -> bool:
    import evidence_manifests as evidence

    def body(record: dict) -> str:
        return evidence.canonical(
            {key: value for key, value in record.items() if key != "result"}).decode()

    return rewrite_text(body(old)) == body(new)


def rebind_formal() -> int:
    """Point formal receipts at the moved paths when every accepted input is that move."""
    import copy
    import tomllib

    import evidence_manifests as evidence
    import formal_receipts
    import proofs
    from claim_passes import pass_ref, write_index

    earned = tomllib.loads(subprocess.check_output(
        ["git", "show", "HEAD:assurance/proof_records.toml"], cwd=ROOT).decode())
    previous = {row["id"]: row for row in earned["records"]}
    checker = evidence.Checker(ROOT)
    cache: dict[tuple[str, str], bool] = {}
    updates = {}
    refused = 0
    for record in load_toml(ROOT / proofs.RECORDS)["records"]:
        old = previous.get(record["id"])
        if old is None or not _formal_definition_moved(old, record):
            refused += 1
            print(f"formal {record['id']}: record changed beside the path prefix")
            continue
        manifest = copy.deepcopy(checker.load(pass_ref("formal", record["id"])))
        commit = manifest.get("commit")
        if not isinstance(commit, str):
            refused += 1
            print(f"formal {record['id']}: no source commit")
            continue
        binding = formal_receipts.binding(record)
        changed = manifest.get("record") != binding
        manifest["record"] = binding
        held = []
        for entry in manifest["inputs"]:
            kind, key = entry.get("kind"), entry.get("path")
            moved = (kind == "file" and _blob_moved(key, commit, cache)
                     or kind == "tree" and _tree_moved(checker, key, commit, cache))
            if not moved:
                held.append(f"{kind}:{key}")
                continue
            current = checker.input_digest(kind, key)
            if entry.get("digest") != current:
                entry["digest"] = current
                changed = True
        if held:
            print(f"formal {record['id']}: held {', '.join(held)}")
        if not changed:
            continue
        address, _, _ = evidence.store_manifest(ROOT, manifest)
        updates[pass_ref("formal", record["id"])] = address
    if updates:
        write_index(ROOT, lambda index: index.update(updates))
    print(f"formal receipts rebound {len(updates)}; refused {refused}")
    return 1 if refused else 0


def main(argv: list[str]) -> int:
    for relative in ("assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
        entry = str(ROOT / relative)
        if entry not in sys.path:
            sys.path.insert(0, entry)
    command = argv[1] if len(argv) > 1 else ""
    if command == "snapshot":
        return snapshot()
    if command == "rewrite-files":
        return rewrite_tree()
    if command == "rewrite-objects":
        return rewrite_objects()
    if command == "rebind-proofs":
        return rebind_proofs()
    if command == "rebind-resolutions":
        return rebind_resolutions()
    if command == "rebind-formal":
        return rebind_formal()
    if command == "rebind-membership":
        return rebind_membership_paths()
    if command == "carry-scientific":
        return carry_scientific()
    if command == "carry-calibration":
        return carry_calibration()
    print("usage: path_rebind.py snapshot|rewrite-files|rewrite-objects|rebind-proofs|"
          "rebind-resolutions|rebind-formal|rebind-membership|carry-scientific|carry-calibration",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
