"""Build committed Rust test targets with the Nix evidence recipe.

One derivation builds every requested target in Cargo build groups over a shared
target directory. This build-only step cannot execute a target or
publish evidence. Nix daemon policy, host runtime, and portable manifest binding
are verified by the caller; the result is never authorization to earn a record.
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
import tempfile
import threading
import time
import tomllib
from pathlib import Path

from _repo import scientific_target_feature_args
from evidence_platforms import PLATFORMS, earning_platform, require_sandbox, validate_units
from nix_artifact_identity import (
    RECIPE_FILES,
    canonical_targets,
    _file_hash,
    inspect_artifact,
    recheck_artifact,
    target_dir,
    targets_json,
)
from nix_compile_time_inventory import compiler_units
from nix_evidence_deps import import_deps_source, write_deps_source
from nix_evidence_source import (
    import_committed_snapshot,
    materialize_committed_source,
    verify_committed_snapshot,
)

class Progress:
    """A stage of a long build step, reported when it starts and ends and at least every
    `interval` seconds while it runs: a build that is still working is never silent."""

    interval = 60.0

    def __init__(self, label: str, status=None):
        self.label, self.status = label, status
        self.begun = time.monotonic()
        self._done = threading.Event()
        self._thread = None

    def elapsed(self) -> str:
        return f"{time.monotonic() - self.begun:.0f}s"

    def __enter__(self):
        print(f"evidence build: {self.label}", flush=True)
        self._thread = threading.Thread(target=self._beat, daemon=True)
        self._thread.start()
        return self

    def _beat(self) -> None:
        while not self._done.wait(self.interval):
            detail = self.status() if self.status is not None else None
            print(f"evidence build: {self.label}: {detail + ', ' if detail else ''}{self.elapsed()}",
                  flush=True)

    def __exit__(self, kind, error, trace):
        self._done.set()
        if self._thread is not None:
            self._thread.join()
        print(f"evidence build: {self.label}: {'failed' if kind else 'done'} in {self.elapsed()}",
              flush=True)
        return False


_BUILDING = re.compile(r"building '/nix/store/[0-9a-z]{32}-([^']+?)\.drv'")


def _nix_stage(log: Path) -> str | None:
    """Which derivation a running `nix build` reports building: the dependency build, the
    workspace targets, or another input."""
    try:
        found = _BUILDING.findall(log.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    if not found:
        return None
    name = found[-1]
    if "deps" in name:
        return f"dependencies ({name})"
    if "targets" in name or "release" in name:
        return f"workspace ({name})"
    return name


def _run_nix(argv: list[str], root: Path, label: str):
    """`subprocess.run(argv)`, its stderr kept in a file the progress report reads."""
    with tempfile.NamedTemporaryFile("w+", prefix="antecedent-nix-", suffix=".log") as log:
        with Progress(label, lambda: _nix_stage(Path(log.name))):
            result = subprocess.run(argv, cwd=root, stdout=subprocess.PIPE, stderr=log, text=True)
        if result.stderr is None:
            log.seek(0)
            result.stderr = log.read()
    return result


_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
_FEATURE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./+-]*\Z")


def _target_features(root: Path, crate: str, target_kind: str, target_name: str) -> list[str]:
    if not _NAME.fullmatch(crate) or target_kind not in ("lib", "test"):
        raise ValueError("invalid Rust target")
    if (target_kind == "lib" and target_name) or (target_kind == "test" and not _NAME.fullmatch(target_name)):
        raise ValueError("invalid Rust target name")
    target = ["--lib"] if target_kind == "lib" else ["--test", target_name]
    flags = scientific_target_feature_args(root / "crates" / crate / "Cargo.toml", target)
    features = sorted(set(flags[1].split(","))) if flags else []
    if any(not _FEATURE.fullmatch(feature) for feature in features):
        raise ValueError("invalid Rust target features")
    return features


# Recipe and lock combinations whose builds a `--rebuild` reproduced, on this machine.
# The check is requested explicitly (`verification_records.py run --check-reproducible`);
# evidence validity never depends on it, since a manifest binds the executed binary.
# Reproducibility is a property of the recipe: once checked for given recipe bytes
# and lock, rebuilding every run proves nothing new. The record is local state.
REPRODUCED = "target/nix-evidence/reproduced.json"


def _reproducibility_key(root: Path, recipes: tuple[str, ...] = RECIPE_FILES) -> str:
    digest = hashlib.sha256()
    for rel in (*recipes, "Cargo.lock"):
        digest.update(rel.encode() + b"\0" + (root / rel).read_bytes() + b"\0")
    return digest.hexdigest()


def _reproduced(root: Path) -> set[str]:
    path = root / REPRODUCED
    try:
        return set(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return set()


def _record_reproduced(root: Path, key: str) -> None:
    path = root / REPRODUCED
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(_reproduced(root) | {key})) + "\n", encoding="utf-8")


def _build(root: Path, source: str, build_targets: list[dict], deps_source: str | None = None,
           deps_targets: list[dict] | None = None, *, check_reproducible: bool = False,
           recipes: tuple[str, ...] = RECIPE_FILES) -> str:
    deps_source = deps_source or source
    deps_arguments = ["--arg", "depsSrc", "builtins.storePath " + json.dumps(deps_source),
                      "--argstr", "depsTargetsJson", targets_json(deps_targets or build_targets)]
    base = ["nix", "--extra-experimental-features", "nix-command flakes", "--offline",
            "--option", "substitute", "false", "--option", "builders", "", "build"]
    command = [
        *base, "--file", str(root / recipes[0]),
        "--no-link", "--print-out-paths", "--arg", "src", "builtins.storePath " + json.dumps(source),
        "--argstr", "targetsJson", targets_json(build_targets), *deps_arguments,
    ]

    def build(argv: list[str]) -> str:
        result = _run_nix(argv, root, "nix build of the dependency and workspace derivations"
                          + (" (reproducibility rebuild)" if "--rebuild" in argv else ""))
        if result.returncode != 0:
            # The derivation's log tail names the failing crate or check; without it a
            # failed build reports only an exit status.
            tail = "\n".join(result.stderr.strip().splitlines()[-60:])
            raise RuntimeError(f"Nix build failed (exit {result.returncode}):\n{tail}")
        warnings = result.stderr.lower()
        if "ignoring untrusted" in warnings or "not a trusted user" in warnings:
            raise ValueError("Nix ignored an untrusted build setting")
        return result.stdout.strip()

    output = build(command)
    key = _reproducibility_key(root, recipes) if check_reproducible else None
    if key is not None and key not in _reproduced(root):
        # A new recipe or lock: check that the evidence build reproduces bit for bit.
        # The dependency output is a Cargo target directory, whose timestamps and
        # run state differ between builds; the evidence depends only on the
        # executables and metadata this output holds.
        rebuild = command.copy()
        rebuild.insert(rebuild.index("build") + 1, "--rebuild")
        if build(rebuild) != output:
            raise ValueError("Nix rebuild returned a different output")
        _record_reproduced(root, key)
    return output


def _versions(root: Path, output: Path) -> dict[str, str]:
    pin = tomllib.loads((root / "tools/evidence-analyzer/pin.toml").read_text(encoding="utf-8"))
    text = (output / "rustc-version").read_text(encoding="utf-8")
    fields = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
    if (fields.get("release") != pin["release"] or fields.get("commit-hash") != pin["commit"]
            or fields.get("host") not in PLATFORMS):
        raise ValueError("Nix build compiler does not match the evidence compiler pin")
    cargo = (output / "cargo-version").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"cargo \d+\.\d+\.\d+(?: \([^\n]*\))?", cargo):
        raise ValueError("Nix build Cargo version is missing or malformed")
    return {"rustc": fields["release"], "rustc_commit": fields["commit-hash"],
            "host": fields["host"], "cargo": cargo}


def _compiler_graph(output: Path, crate: str, target_kind: str,
                    target_name: str, features: list[str]) -> dict:
    directory = output / target_dir(crate, target_kind, target_name)
    metadata = json.loads((directory / "cargo-metadata.json").read_text(encoding="utf-8"))
    graph = json.loads((directory / "cargo-unit-graph.json").read_text(encoding="utf-8"))
    normalized = compiler_units(metadata, graph)
    if len(normalized["roots"]) != 1:
        raise ValueError("Nix Cargo graph must have exactly one selected root")
    unit = normalized["units"][normalized["roots"][0]]
    if (unit["name"] != crate or unit["mode"] != "test"
            or target_kind not in unit["target_kind"]
            or (target_kind == "test" and unit["target_name"] != target_name)
            or not set(features).issubset(unit["features"])):
        raise ValueError("Nix Cargo graph root does not match the selected target and features")
    return normalized


def _require_in_place(directory: Path, source: str) -> None:
    """Tests resolve fixtures from CARGO_MANIFEST_DIR at run time: the build must have
    compiled the store source in place, a path that exists on the host."""
    metadata = json.loads((directory / "cargo-metadata.json").read_text(encoding="utf-8"))
    if metadata.get("workspace_root") != source:
        raise ValueError("Nix evidence build did not compile the store source in place")


RECENT_BUILD = "target/nix-evidence/recent-build.json"


# Recent builds kept as reuse hints: the verification and the measurement earning share one
# dependency derivation, and each keeps its own larger workspace builds of one source.
RECENT_BUILDS_KEPT = 8
STORE = Path("/nix/store")


def _recent_records(root: Path) -> list[dict]:
    try:
        held = json.loads((root / RECENT_BUILD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    held = held if isinstance(held, list) else [held]
    return [record for record in held if isinstance(record, dict)]


def _recent_build(root: Path, scope: str, wanted: list[dict]) -> tuple[str, list[dict]] | None:
    """An untrusted hint for reusing an existing, possibly larger Nix result: the smallest
    remembered build of this scope that compiled every wanted target."""
    found = []
    for record in _recent_records(root):
        try:
            if record["scope"] != scope:
                continue
            output = Path(record["output"])
            targets = canonical_targets(record["targets"])
            if output.parent == STORE and output.is_dir() and all(t in targets for t in wanted):
                found.append((len(targets), str(output), targets))
        except (OSError, TypeError, ValueError, KeyError):
            continue
    if not found:
        return None
    _, output, targets = min(found, key=lambda item: item[0])
    return output, targets


def _remember_build(root: Path, scope: str, output: str, compiled: list[dict]) -> None:
    path = root / RECENT_BUILD
    held = [record for record in _recent_records(root)
            if (record.get("scope"), record.get("output")) != (scope, output)]
    held = [{"scope": scope, "output": output, "targets": compiled}, *held][:RECENT_BUILDS_KEPT]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            pending = Path(directory) / "build.json"
            pending.write_text(json.dumps(held), encoding="utf-8")
            pending.replace(path)
    except OSError:
        pass


def evidence_deps_targets(root: Path, groups=None) -> tuple[list[tuple[str, str, str]],
                                                            dict[tuple[str, str, str], list[str]]]:
    """The dependency build's targets: every verification and every measurement target, and
    the measurement features of a measurement target. Both earning paths pass the same set,
    so they build one dependency derivation, whichever targets a run compiles."""
    import verification_records
    from measurement_runner import build_features, load_groups

    targets = set()
    for row in verification_records.all_verification_rows(root):
        info = verification_records.locate(root, row)
        if info["lang"] != "rust":
            continue
        target = tuple(info["target"])
        if target == ("--lib",):
            targets.add((info["crate"], "lib", ""))
        elif len(target) == 2 and target[0] == "--test":
            targets.add((info["crate"], "test", target[1]))
    measured = build_features(root, groups if groups is not None else load_groups(root))
    return sorted(targets | set(measured)), measured


def build_committed_targets(root: Path, targets: list[tuple[str, str, str]], *,
                            deps_targets: list[tuple[str, str, str]] | None = None,
                            check_reproducible: bool = False,
                            allowed_outputs: dict[str, str] | None = None,
                            features: dict[tuple[str, str, str], list[str]] | None = None,
                            reuse_built_targets: bool = False,
                            deps_features: dict[tuple[str, str, str], list[str]] | None = None,
                            ) -> dict[tuple[str, str, str], dict]:
    """Build but never run targets from clean HEAD in one derivation; never attestation.

    `targets` are (crate, kind, name) with kind "lib" (name "") or "test". A target is
    built with its declared required features, plus any `features` names for it (a
    measurement target built with a feature its manifest does not require). The result
    maps each target to its own build record: shared source and tools, its own
    artifact identity, executable and compile-time unit graph. `deps_features` names the
    features of the dependency build's targets (`evidence_deps_targets`); they describe
    only that build, never a target this run compiles."""
    root = root.resolve()
    # The policy of the host this runs on; a host that cannot earn refuses here,
    # including a daemon sandbox that the later build audit would only see afterwards.
    platform = earning_platform(root, prepare=True)
    require_sandbox(root, platform)
    # Such a platform also checks, unasked, that a new recipe or lock reproduces.
    check_reproducible = check_reproducible or platform.prepares
    wanted = sorted(set(targets))
    if not wanted:
        raise ValueError("no Rust targets to build")
    extra = features or {}
    for target, names in extra.items():
        if any(not isinstance(f, str) or not _FEATURE.fullmatch(f) for f in names):
            raise ValueError(f"invalid features for {target}")

    def described(selection, features):
        return [{"crate": crate, "kind": kind, "name": name,
                 "features": sorted(set(_target_features(root, crate, kind, name))
                                    | set(features.get((crate, kind, name), ())))}
                for crate, kind, name in selection]
    build_targets = described(wanted, extra)
    # The dependency build covers every scientific and measurement target, not just the
    # owed ones, so it is the same derivation whichever targets a run builds.
    deps_extra = {**extra, **(deps_features or {})} if deps_features is not None else extra
    all_targets = described(sorted(set(deps_targets or ()) | set(wanted)), deps_extra)
    with tempfile.TemporaryDirectory(prefix="antecedent-nix-source-") as tmp:
        snapshot = Path(tmp) / "snapshot"
        with Progress("materialize the committed source"):
            commit = materialize_committed_source(root, snapshot, allowed_outputs=allowed_outputs)["commit"]
        with Progress("import the source into the Nix store"):
            source = import_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
            verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
        with Progress(f"import the dependency source of {len(all_targets)} target(s)"):
            write_deps_source(snapshot, Path(tmp) / "deps")
            deps_source = import_deps_source(Path(tmp) / "deps")
        def inspect(output: str, compiled: list[dict]) -> dict:
            tools = _versions(root, Path(output))
            built = {}
            done = [0]
            with Progress(f"inspect {len(build_targets)} artifact(s)",
                          lambda: f"{done[0]}/{len(build_targets)} inspected"):
                for target in build_targets:
                    done[0] += 1
                    built.update(inspect_one(output, compiled, tools, target))
            return built

        def inspect_one(output: str, compiled: list[dict], tools: dict, target: dict) -> dict:
            crate, kind, name, flags = target["crate"], target["kind"], target["name"], target["features"]
            artifact = inspect_artifact(root, output, source["store_path"], crate, kind, name, flags,
                                        build_targets=compiled, deps_source=deps_source,
                                        deps_targets=all_targets, recipes=platform.recipes)
            if artifact["source_nar_hash"] != source["nar_hash"] or artifact["sandbox_verified"] is not False:
                raise ValueError("Nix artifact source or sandbox status is inconsistent")
            graph = _compiler_graph(Path(output), crate, kind, name, flags)
            _require_in_place(Path(output) / target_dir(crate, kind, name), source["store_path"])
            recheck_artifact(root, artifact)
            return {(crate, kind, name): {"source": source, "artifact": artifact, "tools": tools,
                                         "compiler_graph": graph, "sandbox_verified": False,
                                         "evidence_authorized": False}}

        cached = None
        if reuse_built_targets:
            recipe_key = _reproducibility_key(root, platform.recipes)
            scope = hashlib.sha256(json.dumps(
                [recipe_key, source["store_path"], deps_source, all_targets],
                sort_keys=True,
            ).encode()).hexdigest()
            if not check_reproducible or recipe_key in _reproduced(root):
                cached = _recent_build(root, scope, build_targets)
        built = None
        if cached is not None:
            try:
                cached_output, compiled = cached
                # A sibling target shared the build sandbox and target directory.
                # Its compile-time dependencies must also pass the current review.
                inspected = inspect(cached_output, compiled)
                for target in compiled:
                    if target not in build_targets:
                        graph = _compiler_graph(Path(cached_output), target["crate"], target["kind"],
                                                target["name"], target["features"])
                        validate_units(root, graph, platform=platform, require_compile_time=False)
                built = inspected
                print(f"Reusing verified Nix build for {len(build_targets)} selected target(s)", flush=True)
            except (ValueError, OSError):
                # The hint can be stale, collected or outside the review.
                # Rebuild only the requested targets.
                pass
        if built is None:
            output = _build(root, source["store_path"], build_targets, deps_source, all_targets,
                            check_reproducible=check_reproducible, recipes=platform.recipes)
            built = inspect(output, build_targets)
            if reuse_built_targets:
                _remember_build(root, scope, output, build_targets)
        with Progress("verify the committed source again"):
            verify_committed_snapshot(root, snapshot, commit, allowed_outputs=allowed_outputs)
    return built


def attach_release_builds(root: Path, built: dict[tuple[str, str, str], dict]) -> None:
    """Build the uninstrumented, optimized binaries of `built`'s targets from the same
    committed source and dependency snapshot (`assurance/measurement/measurement-release.nix`), and add each
    to its build record as `release`: its output, binary path, digest and recipe digests.

    A measurement runs its replicates on that binary and a slice of them on
    the instrumented one, whose coverage says what the measurement depends on."""
    root = root.resolve()
    if not built:
        return
    artifacts = [record["artifact"] for record in built.values()]
    # The recipe of the uninstrumented binaries and what it imports, on the build's platform.
    recipes = PLATFORMS[next(iter(built.values()))["tools"]["host"]].release_recipes
    first = artifacts[0]
    if any(a["source"] != first["source"] or a["deps_source"] != first["deps_source"]
           or a["build_targets"] != first["build_targets"] for a in artifacts):
        raise ValueError("release binaries need one shared evidence build")
    command = [
        "nix", "--extra-experimental-features", "nix-command flakes", "--offline",
        "--option", "substitute", "false", "--option", "builders", "", "build",
        "--file", str(root / recipes[0]), "--no-link", "--print-out-paths",
        "--arg", "src", "builtins.storePath " + json.dumps(first["source"]),
        "--argstr", "targetsJson", targets_json(first["build_targets"]),
        "--arg", "depsSrc", "builtins.storePath " + json.dumps(first["deps_source"]),
        "--argstr", "depsTargetsJson", targets_json(first["deps_targets"]),
    ]
    result = _run_nix(command, root, f"release attach: nix build of {len(built)} uninstrumented binaries")
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-60:])
        raise RuntimeError(f"Nix release build failed (exit {result.returncode}):\n{tail}")
    warnings = result.stderr.lower()
    if "ignoring untrusted" in warnings or "not a trusted user" in warnings:
        raise ValueError("Nix ignored an untrusted build setting")
    output = Path(result.stdout.strip())
    recipe = {rel: hashlib.sha256((root / rel).read_bytes()).hexdigest() for rel in recipes}
    for (crate, kind, name), record in built.items():
        binary = f"{target_dir(crate, kind, name)}/bin/test"
        record["release"] = {"output": str(output), "binary": binary,
                             "binary_sha256": _file_hash(output / binary), "recipe_sha256": recipe}


def release_binary(record: dict) -> Path:
    """The release binary of a build record, refused when its bytes changed since it was built."""
    release = record["release"]
    path = Path(release["output"]) / release["binary"]
    if _file_hash(path) != release["binary_sha256"]:
        raise ValueError("release binary changed since it was built")
    return path


def build_committed_target(root: Path, crate: str, target_kind: str, target_name: str = "", *,
                           allowed_outputs: dict[str, str] | None = None) -> dict:
    """Build but never run one target from clean HEAD; the result is not attestation."""
    return build_committed_targets(root, [(crate, target_kind, target_name)],
                                   allowed_outputs=allowed_outputs)[(crate, target_kind, target_name)]
