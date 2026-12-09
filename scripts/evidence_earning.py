"""Snapshot and publish dependency manifests for evidence that has just been earned.

Dependency discovery runs at earning time; `evidence_manifests.Checker` later
checks the stored inputs without Cargo metadata or a compiler. Earning refuses a
non-canonical build environment and untracked files among the inputs, so a
manifest written on a development machine is current in a clean checkout.
A Rust assertion's sources are reduced to the items its execution coverage and
the compiler inventory show it depends on (`select_items`, `evidence_items.py`);
otherwise complete source is kept.
"""
from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import bisect
import contextlib
import copy
import os
import subprocess
from pathlib import Path

from _repo import load_toml
from compile_time_environment import noncanonical_compile_environment
from derived_outputs import unbound
from evidence_fingerprint import INPUT_DECLARATIONS, Fingerprinter, closure, locate
from evidence_manifests import (
    ANALYZER,
    BUILD_ENV,
    NORMALIZATION,
    SCHEMA,
    Checker,
    canonical,
    declarations_digest,
    digest,
    manifest_id,
    noncanonical_environment,
    stored_form,
)
from evidence_platforms import DARWIN, PLATFORMS


def binding(kind: str, key: str, fingerprint: str, measurement=None) -> dict:
    return dict(kind=kind, key=key, fingerprint=fingerprint, measurement=measurement)


def probe_binding(row: dict) -> dict:
    result = binding('probe', row.get('record_id'), row.get('fingerprint'), row.get('measurement_sha'))
    result.update({k: row.get(k) for k in ('sha', 'k', 'bound', 'result')})
    if 'measurement_digest' in row:
        result['measurement_digest'] = row['measurement_digest']
    return result


def measurement_digest(record: dict) -> str:
    from collect_coverage_records import FIELDS, OPTIONAL_FIELDS
    persisted = set(FIELDS) | set(OPTIONAL_FIELDS)
    return digest(canonical({k: v for k, v in record.items() if k in persisted and v is not None}))


def python_measurement(record: dict) -> bool:
    return "direct_performance" in record or str(record.get("test", "")).partition("::")[0].endswith(".py")


def measurement_binding(record: dict) -> dict:
    if python_measurement(record):
        raise ValueError("measurement requires a Rust assay")
    return {**binding('measurement', record.get('id'), record.get('fingerprint'), record.get('measurement_sha')),
            'measurement_digest': measurement_digest(record)}


def declarations(row: dict) -> dict:
    return {k: row.get(k) for k in ('evidence_test', 'evidence_assertion')} | {
        'fixtures': sorted(row.get('fixtures', [])), 'roles': sorted(row.get('roles', []))}


_COMPILE_TIME: dict[Path, dict[str, set[str]] | None] = {}


def require_compile_environment(root: Path) -> None:
    """Reject known ambient overrides before discovering or executing a build."""
    issues = noncanonical_compile_environment(root, os.environ)
    # BUILD_ENV has its own canonical-value policy (including allowed lint-only
    # flags). Report names only, since environment values can contain secrets.
    issues += ['environment override ' + issue.split('=', 1)[0]
               for issue in noncanonical_environment(os.environ, [])]
    if issues:
        raise RuntimeError('unassessed compile-time environment; unset overrides or remove '
                           'ambient Cargo config before earning: ' + ', '.join(issues))


def compile_time_code(root: Path) -> dict[str, set[str]] | None:
    """Workspace package -> the packages with a procedural macro or build script in its
    resolved dependency graph (itself included), from the full Cargo metadata; `None` when
    it cannot be read. Cached per workspace for one process."""
    if root not in _COMPILE_TIME:
        found = None
        for flags in (["--offline", "--locked"], []):
            out = subprocess.run(["cargo", "metadata", "--format-version", "1", *flags], cwd=root,
                                 capture_output=True, text=True)
            if out.returncode != 0:
                continue
            import json
            data = json.loads(out.stdout)
            packages = {p["id"]: p for p in data["packages"]}
            compile_time = {pid for pid, p in packages.items()
                            if any(k in ("proc-macro", "custom-build") for t in p.get("targets", []) for k in t.get("kind", []))}
            edges = {n["id"]: [d["pkg"] for d in n.get("deps", [])] for n in (data.get("resolve") or {}).get("nodes", [])}
            found = {}
            for member in data.get("workspace_members", []):
                seen, todo = set(), [member]
                while todo:
                    pid = todo.pop()
                    if pid not in seen:
                        seen.add(pid)
                        todo.extend(edges.get(pid, []))
                found[packages[member]["name"]] = {packages[pid]["name"] for pid in seen & compile_time}
            break
        _COMPILE_TIME[root] = found
    return _COMPILE_TIME[root]


_HOST_UNITS: dict[tuple, bool] = {}


def check_nix_assertion_target(info: dict, artifact: dict) -> None:
    """Require the artifact that compiled the Rust assertion's Cargo target."""
    target = info['target']
    expected = ('lib', '') if target == ['--lib'] else (
        ('test', target[1]) if len(target) == 2 and target[0] == '--test' else None)
    observed = (artifact['crate'], artifact['target_kind'], artifact['target_name'])
    if info['lang'] != 'rust' or expected is None or observed != (info['crate'], *expected):
        raise RuntimeError(f'Nix build target {observed} does not match the evidence assertion {info["selector"]}')


def _host_registry() -> str:
    """The compile-time registry a host build is assessed against."""
    import evidence_platforms
    return PLATFORMS.get(evidence_platforms.host_target(), DARWIN).registry


def _registry_assessed(root: Path, info: dict, required: set[str]) -> set[str]:
    """`required` when every compile-time unit of the host build is reviewed, else nothing."""
    from evidence_platforms import validate_units
    from nix_evidence_policy import host_compiler_graph
    target = list(info['target']) if info['lang'] == 'rust' else ['python']
    key = (root, info.get('crate', ''), tuple(target))
    if key not in _HOST_UNITS:
        try:
            validate_units(root, host_compiler_graph(root, info.get('crate', ''), target),
                           require_compile_time=False)
            _HOST_UNITS[key] = True
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(f'compile-time registry does not cover {" ".join(target)}: {error}')
            _HOST_UNITS[key] = False
    return set(required) if _HOST_UNITS[key] else set()


def untracked(root: Path, paths: list[str], *, status: bytes | None = None) -> list[str]:
    """Untracked, unignored files under `paths` (empty outside a git work tree).

    The work tree's whole untracked listing is read once per checkout state, keyed by
    `git status` (which lists exactly the untracked, unignored files), and each path
    selects the files equal to it or beneath it, as a literal Git pathspec does. A path
    with pathspec magic is passed to Git itself. `status` is the `git status` the caller
    has just established and holds fixed (`Preparation.target`)."""
    if not (root / '.git').exists() or not paths:
        return []
    if any(path.startswith(':') or any(c in path for c in '*?[\\') for path in paths):
        found: list[str] = []
        for offset in range(0, len(paths), 200):
            out = subprocess.run(['git', 'ls-files', '-z', '--others', '--exclude-standard', '--',
                                  *paths[offset:offset + 200]], cwd=root, capture_output=True, check=True).stdout
            found += [p for p in out.decode('utf-8').split('\0') if p]
        return sorted(set(found))
    listed = _untracked_listing(root, status)
    selected: set[str] = set()
    for path in paths:
        path = path.rstrip('/')
        if path in ('', '.'):
            selected.update(listed)
            continue
        at = bisect.bisect_left(listed, path)
        if at < len(listed) and listed[at] == path:
            selected.add(path)
        prefix = path + '/'
        start = bisect.bisect_left(listed, prefix)
        while start < len(listed) and listed[start].startswith(prefix):
            selected.add(listed[start])
            start += 1
    return sorted(selected)


def _untracked_listing(root: Path, status: bytes | None = None) -> list[str]:
    """Every untracked, unignored file of the work tree, sorted, read once per checkout state."""
    if status is None:
        status = _git_status(root)
    key = (str(root), status)
    if key not in _UNTRACKED:
        out = subprocess.run(['git', 'ls-files', '-z', '--others', '--exclude-standard'],
                             cwd=root, capture_output=True, check=True).stdout
        _UNTRACKED.clear()  # Only the current state is ever asked for again.
        _UNTRACKED[key] = sorted({p for p in out.decode('utf-8').split('\0') if p})
    return _UNTRACKED[key]


_UNTRACKED: dict[tuple, list[str]] = {}


def _git_status(root: Path) -> bytes:
    """The work tree's `git status`, untracked files listed one by one."""
    return subprocess.run(['git', 'status', '--porcelain=v1', '-z', '--untracked-files=all'],
                          cwd=root, capture_output=True, check=True).stdout



def _commit_state(root: Path, sha: str, status: bytes | None = None) -> tuple[frozenset, frozenset]:
    """The tracked paths, and the paths that differ from `sha`, read once per checkout state.

    A collection checks every record's inputs against one commit while nothing is written;
    the key includes `git status`, so any change to the checkout reads both sets again.
    `status` is the `git status` a `Preparation` holds fixed (`_git_status`'s form)."""
    if status is None:
        status = _git_status(root)
    key = (str(root), sha, status)
    if key not in _COMMIT_STATES:
        tracked = frozenset(subprocess.check_output(['git', 'ls-files', '-z'], cwd=root).decode().split('\0'))
        changed = frozenset(subprocess.check_output(['git', 'diff', '--name-only', '-z', sha], cwd=root).decode().split('\0'))
        _COMMIT_STATES[key] = (tracked, changed)
    return _COMMIT_STATES[key]


_COMMIT_STATES: dict[tuple, tuple[frozenset, frozenset]] = {}


class Preparation:
    """What the snapshots of one Nix earning run share while the checkout is in one state.

    Snapshots are taken target by target inside `target(nix_build)`, which runs the
    checks a snapshot of that build would otherwise repeat for every row (the audited
    build policy, the artifact's identity, a clean checkout at the build's commit) once
    before the target's snapshots and again after them, and refuses if any result
    changed. Between those checks the tree is one state: clean at that commit, with the
    same `git status`. One `Checker` reads that state for every row, as one checker
    reads one state of the tree, and is replaced when the state differs. Executing and
    publishing still re-check everything against a fresh checker (`Snapshot.unchanged`).
    """

    def __init__(self, root: Path, allowed_outputs: dict):
        self.root = root
        self.allowed_outputs = allowed_outputs
        self._state: tuple | None = None
        self._checker: Checker | None = None
        self._open: tuple[dict, dict] | None = None
        # Builds opened together (`targets`): id -> (build, policy).
        self._opened: dict[int, tuple[dict, dict]] = {}
        self._resolved: dict[Path, Path] = {}
        self._relative: dict[Path, str] = {}
        self._tables: dict[tuple, dict] = {}
        self._recipes: dict[tuple, dict | None] = {}
        self._graphs: dict[int, tuple[dict, str]] = {}
        self._files: dict[str, bool] = {}
        self._selection_graph = None
        self._data_sites = None

    def selection_graph(self, selection):
        """Reuse the last compiler graph while selecting records in a pinned checkout."""
        from evidence_manifests import pin_key
        pin = pin_key(self.root)
        if pin is None:
            return None
        cached = self._selection_graph
        if cached is None or cached[0] != pin or cached[1].inventory is not selection.inventory:
            cached = self._selection_graph = pin, selection.graph()
        return cached[1]

    def data_sites(self, fp: Fingerprinter) -> dict[Path, set[tuple[Path, int]]]:
        """Share the read-site index while the fingerprinter's source scan is complete."""
        cached = self._data_sites
        scan_count = len(fp._file_scans)
        if cached is None or cached[0] is not fp or cached[1] != scan_count:
            cached = self._data_sites = fp, scan_count, _data_sites(fp, self.resolve)
        return cached[2]

    def _nix_checks(self, nix_build: dict) -> tuple[dict, tuple]:
        """The checks a Nix snapshot runs for its build, in the same order; the build's
        validated policy and the checkout state they were made in."""
        from nix_artifact_identity import recheck_artifact
        from nix_evidence_build import release_binary
        from nix_evidence_source import _clean_head
        require_compile_environment(self.root)
        policy = _validated_build(self.root, nix_build)
        recheck_artifact(self.root, nix_build['artifact'])
        if 'release' in nix_build:
            release_binary(nix_build)
        commit = _clean_head(self.root, self.allowed_outputs)[0]
        if commit != nix_build['source']['commit']:
            raise RuntimeError('Nix source commit does not match the checkout')
        return policy, (commit, _git_status(self.root))

    @contextlib.contextmanager
    def target(self, nix_build: dict):
        """Snapshots of `nix_build` may be taken inside this block, bracketed by its checks."""
        if self._open is not None:
            raise RuntimeError('snapshot preparation is already open for a target')
        policy, state = self._nix_checks(nix_build)
        if state != self._state:
            # Another checkout state: nothing read from the previous one is reused.
            self._state, self._checker = state, None
            self._resolved.clear()
            self._files.clear()
            self._data_sites = None
        self._open = (nix_build, policy)
        try:
            yield
        finally:
            self._open = None
        if self._nix_checks(nix_build) != (policy, state):
            raise RuntimeError('Nix build, artifact or checkout changed while its snapshots were taken')

    def _shared_checks(self, builds: list[dict]) -> tuple[list[dict], tuple]:
        """`_nix_checks` of several builds of one commit: each build's policy and artifact,
        and one check of the checkout for them all."""
        from nix_artifact_identity import recheck_artifact
        from nix_evidence_build import release_binary
        from nix_evidence_source import _clean_head
        require_compile_environment(self.root)
        commits = {build['source']['commit'] for build in builds}
        if len(commits) != 1:
            raise RuntimeError('builds opened together come from one source commit')
        policies = []
        for build in builds:
            policies.append(_validated_build(self.root, build))
            recheck_artifact(self.root, build['artifact'])
            if 'release' in build:
                release_binary(build)
        commit = _clean_head(self.root, self.allowed_outputs)[0]
        if commit != commits.pop():
            raise RuntimeError('Nix source commit does not match the checkout')
        return policies, (commit, _git_status(self.root))

    @contextlib.contextmanager
    def targets(self, builds: list[dict]):
        """Snapshots of any of `builds` (one commit's) may be taken inside this block,
        including in worker processes forked inside it. Each build's policy and artifact
        are checked once before and once after, and the checkout once each time."""
        if self._open is not None or self._opened:
            raise RuntimeError('snapshot preparation is already open for a target')
        unique = list({id(build): build for build in builds}.values())
        if not unique:
            yield
            return
        policies, state = self._shared_checks(unique)
        if state != self._state:
            self._state, self._checker = state, None
            self._resolved.clear()
            self._files.clear()
            self._data_sites = None
        self._opened = {id(build): (build, policy) for build, policy in zip(unique, policies, strict=False)}
        try:
            yield
        finally:
            self._opened = {}
        if self._shared_checks(unique) != (policies, state):
            raise RuntimeError('Nix build, artifact or checkout changed while its snapshots were taken')

    def policy(self, nix_build: dict) -> dict:
        """The policy validated for `nix_build`, only while its target is open."""
        held = self._opened.get(id(nix_build))
        if held is not None and held[0] is nix_build:
            return held[1]
        if self._open is None or self._open[0] is not nix_build:
            raise RuntimeError('Nix snapshots are prepared only inside their target\'s checks')
        return self._open[1]

    @property
    def is_open(self) -> bool:
        return self._open is not None or bool(self._opened)

    @property
    def status(self) -> bytes:
        """The `git status` of the open target's checkout state."""
        if not self.is_open or self._state is None:
            raise RuntimeError('the checkout state is read only inside a target\'s checks')
        return self._state[1]

    @property
    def checker(self) -> Checker:
        if not self.is_open:
            raise RuntimeError('the shared checker is read only inside a target\'s checks')
        if self._checker is None:
            self._checker = Checker(self.root)
        return self._checker

    def resolve(self, path: Path) -> Path:
        """`path.resolve()`, once per checkout state."""
        if path not in self._resolved:
            self._resolved[path] = path.resolve()
        return self._resolved[path]

    def is_file(self, rel: str) -> bool:
        """`(root / rel).is_file()`, once per checkout state."""
        if rel not in self._files:
            self._files[rel] = (self.root / rel).is_file()
        return self._files[rel]

    def relative(self, path: Path) -> str:
        """`path.relative_to(root).as_posix()`, a function of the two paths alone."""
        if path not in self._relative:
            self._relative[path] = path.relative_to(self.root).as_posix()
        return self._relative[path]

    def toml(self, path: Path) -> dict:
        """`load_toml(path)`, once per file stat signature; callers only read it."""
        from evidence_manifests import _stat_signature
        signature = _stat_signature(path)
        if signature is None:
            return load_toml(path)
        if signature not in self._tables:
            self._tables[signature] = load_toml(path)
        return self._tables[signature]

    def graph_digest(self, graph: dict) -> str:
        """`digest(canonical(graph))`, once per target: every row of a build shares its graph,
        which no snapshot changes."""
        held = self._graphs.get(id(graph))
        if held is None or held[0] is not graph:
            held = self._graphs[id(graph)] = (graph, digest(canonical(graph)))
        return held[1]

    def recipe(self, rel: str, data: bytes, recipes: list[str]) -> dict | None:
        """`evidence_recipes.entry`, once per path, content and recipe set."""
        from evidence_recipes import entry
        key = (rel, digest(data), digest(canonical(recipes)))
        if key not in self._recipes:
            self._recipes[key] = entry(rel, data, 'external', recipes=recipes)
        recipe = self._recipes[key]
        return None if recipe is None else copy.deepcopy(recipe)


def _data_sites(fp: Fingerprinter, resolve) -> dict[Path, set[tuple[Path, int]]]:
    """Where every scanned Rust data read is written."""
    sites: dict[Path, set[tuple[Path, int]]] = {}
    for scan, _ in fp._file_scans.values():
        for source, position, target in scan.sites:
            sites.setdefault(resolve(target), set()).add((resolve(source), position))
    return sites


class Snapshot:
    """The inputs of one evidence record, taken before it executes.

    Pass a shared `Fingerprinter` when snapshotting many rows: each snapshot
    records only what its own row's fingerprint read.
    """

    def __init__(self, root: Path, row: dict, record: dict, fp: Fingerprinter | None = None,
                 *, nix_build: dict | None = None, allowed_outputs: dict | None = None,
                 prepared: Preparation | None = None):
        self.root = root
        self.nix_build = nix_build
        self.allowed_outputs = allowed_outputs if allowed_outputs is not None else {}
        self.nix_executed = False
        self.prepared = prepared
        if prepared is not None and (nix_build is None or prepared.root != root
                                     or prepared.allowed_outputs is not self.allowed_outputs):
            raise RuntimeError('a shared preparation serves Nix snapshots of its own run only')
        require_compile_environment(root)
        resolve = prepared.resolve if prepared is not None else Path.resolve
        relative = prepared.relative if prepared is not None else (lambda path: path.relative_to(root).as_posix())
        toml = prepared.toml if prepared is not None else load_toml
        fp = fp or Fingerprinter(root, platform=False, verification_build=record.get('kind') == 'verification')
        with fp.tracking() as used:
            parts = fp.parts(row)
        if record.get('fingerprint') is None:
            # The record's identity: what its dependency closure was when earned.
            record = {**record, 'fingerprint': digest(canonical(parts))}
        # Reads in `#[cfg(test)]` code count only for the crate whose unit tests are built.
        test_crate = None
        if row['evidence_test'].endswith('.rs'):
            located = locate(root, row)
            if located['target'] == ['--lib']:
                test_crate = fp.crate_dir(located['crate'])
        self.source_consumers = {resolve(p) for p in used.data_reads(test_crate)}
        # Where each Rust data read is written, so a file read only by unselected items is not an input.
        self.data_sites = prepared.data_sites(fp) if prepared is not None else _data_sites(fp, resolve)
        # Members of a shared test directory that no scanned source reads and no declaration
        # names: another test's data, hashed with the directory, never an input of this target.
        self.unread_members = {resolve(p) for p in used.shared_tree_files
                               - used.declared_files - used.data_reads(test_crate)}
        env_names = {'ANTECEDENT_VERIFICATION_FEATURES', *parts.get('env', {}).get('hashed', {})}
        wrong = noncanonical_environment(os.environ, env_names)
        if wrong:
            raise RuntimeError('evidence is earned in the canonical environment only; unset or reset: '
                               + ', '.join(wrong))
        if os.environ.get('RUSTC_WORKSPACE_WRAPPER'):
            raise RuntimeError('workspace compiler wrappers require explicit input analysis before earning evidence')
        checker = prepared.checker if prepared is not None else Checker(root)
        if nix_build is None:
            version = subprocess.check_output([BUILD_ENV['RUSTC'], '-vV'], cwd=root, text=True)
            identity = dict(line.split(': ', 1) for line in version.splitlines() if ': ' in line)
            if identity.get('release') != checker.pin['release'] or identity.get('commit-hash') != checker.pin['commit']:
                raise RuntimeError('the compiler does not match tools/evidence-analyzer/pin.toml')
        else:
            tools = nix_build['tools']
            if (record.get('kind') not in ('verification', 'measurement', 'probe')
                    or tools['rustc'] != checker.pin['release']
                    or tools['rustc_commit'] != checker.pin['commit']
                    or tools.get('host') not in PLATFORMS):
                raise RuntimeError('Nix build compiler or evidence kind is invalid')
            if prepared is not None:
                # Checked once for the target, before and after its snapshots.
                self.nix_policy = prepared.policy(nix_build)
            else:
                from nix_artifact_identity import recheck_artifact
                from nix_evidence_source import _clean_head
                self.nix_policy = _validated_build(root, nix_build)
                recheck_artifact(root, nix_build['artifact'])
                if _clean_head(root, self.allowed_outputs)[0] != nix_build['source']['commit']:
                    raise RuntimeError('Nix source commit does not match the checkout')
        # `assurance/fingerprint_inputs.toml` is bound by the rows this row consulted (below).
        files = {root / rel for rel in ('.cargo/config.toml', '.cargo/config',
                                         'scripts/compile_time_environment.py')}
        if nix_build is not None:
            # The recipes and policy code of the platform the build was made on.
            platform = PLATFORMS[nix_build['tools']['host']]
            files.update(root / rel for rel in (*platform.recipes, *platform.policy_sources))
            if 'release' in nix_build:
                files.update(root / rel for rel in nix_build['release']['recipe_sha256'])
        # Recipes and policy code are bound by what they say, not their bytes.
        recipe_files = sorted(relative(path) for path in files
                              if path.suffix != '.toml' and path.name != 'config' and path.is_file())
        self.fixed_files = {resolve(path) for path in files}
        files |= used.files
        for rel in row.get('fixtures', []):
            for path in (root / rel, root / f'{rel}.json'):
                if not path.is_dir():
                    files.add(path)
        dirs = {path.relative_to(root).as_posix() for path in used.directories}
        for rel in row.get('fixtures', []):
            if (root / rel).is_dir():
                dirs.add(rel)
        # Inputs bound whatever runs: fixed configuration and the row's declared fixtures.
        # Every other file or directory is an input because some source reads it, and is
        # dropped when no item the assertion executes reads it (`select_items`).
        self.required_inputs = set(self.fixed_files) | {
            resolve(path) for rel in row.get('fixtures', []) for path in (root / rel, root / f'{rel}.json')}
        info = locate(root, row)
        if nix_build is not None:
            check_nix_assertion_target(info, nix_build['artifact'])
        names = closure(fp.graph, info['crate']) if info['lang'] == 'rust' else list(fp.graph)
        self.crate_dirs = sorted(fp.crate_dir(name).relative_to(root).as_posix() for name in names)
        self.scope_dir = (fp.crate_dir(info['crate']).relative_to(root).as_posix()
                          if info['lang'] == 'rust' else 'python')
        self.item_tables: dict[str, bytes] = {}
        owned = {fp.crate_dir(name).resolve() for name in fp.graph}
        configs = [(root, toml(root / 'Cargo.toml'))]
        configs += [(fp.crate_dir(name), toml(fp.crate_dir(name) / 'Cargo.toml')) for name in names]
        for base, config in configs:
            custom_build = config.get('package', {}).get('build')
            if isinstance(custom_build, str) and custom_build != 'build.rs':
                raise RuntimeError('custom build-script paths require explicit input analysis')
            tables = [config.get(section, {}) for section in ('dependencies', 'dev-dependencies', 'build-dependencies', 'replace')]
            tables.append(config.get('workspace', {}).get('dependencies', {}))
            tables.extend(config.get('patch', {}).values())
            for target in config.get('target', {}).values():
                tables.extend(target.get(section, {}) for section in ('dependencies', 'dev-dependencies', 'build-dependencies'))
            for table in tables:
                for spec in table.values():
                    if isinstance(spec, dict) and 'path' in spec and (base / spec['path']).resolve() not in owned:
                        raise RuntimeError('local dependency outside the analyzed workspace must be declared as an input before earning evidence')
        for rel in ('.cargo/config', '.cargo/config.toml'):
            if (root / rel).is_file():
                config = load_toml(root / rel)
                if config.get('paths') or any(config.get('build', {}).get(key) for key in ('rustc', 'rustc-wrapper', 'rustc-workspace-wrapper')):
                    raise RuntimeError('Cargo compiler/path overrides require explicit dependency analysis before earning evidence')
        # Procedural macros and build scripts run at compile time, where coverage cannot
        # see them, and can read any file, not just their own crate's. While one runs
        # anywhere in the compilation (or the metadata saying so cannot be read), no
        # body is projected: the whole snapshot keeps complete source.
        if nix_build is None:
            compile_time = compile_time_code(root)
            if compile_time is None:
                raise RuntimeError('cannot establish compile-time dependencies; Cargo metadata is required before earning evidence')
            required = set().union(*(compile_time.get(name, {name}) for name in names))
            for name in names:
                directory = fp.crate_dir(name)
                config = load_toml(directory / 'Cargo.toml')
                if config.get('lib', {}).get('proc-macro') or (directory / 'build.rs').exists():
                    required.add(name)
        else:
            # The audited Nix compiler-unit graph supersedes the host Cargo
            # overapproximation. Keep complete source for compile-time code.
            required = {'nix-reviewed-compile-time-graph'}
        if required and nix_build is None:
            consumer = fp.crate_dir(info['crate']) if info['lang'] == 'rust' else root / 'python'
            source = (consumer / 'Cargo.toml').relative_to(root).as_posix()
            boundaries = [entry for entry in fp.declarations() if entry['source'] == source
                          and 'compile_time' in entry]
            assessed = set()
            for entry in boundaries:
                packages = entry['compile_time']
                if not isinstance(packages, list) or not all(isinstance(p, str) for p in packages):
                    raise RuntimeError(f'{INPUT_DECLARATIONS}: compile_time must list assessed package names')
                assessed.update(packages)
            # The reviewed compile-time registry is the assessed boundary for every
            # unit Cargo actually builds for this target. The metadata set above
            # over-approximates it (other platforms and features).
            assessed.update(_registry_assessed(root, info, required))
            files.update({root / _host_registry(), root / 'Cargo.lock'})
            if not required <= assessed:
                raise RuntimeError(f'undeclared compile-time input boundary for {source}: '
                                   f'{", ".join(sorted(required - assessed))}; add an assessed '
                                   f'compile_time input declaration to {INPUT_DECLARATIONS}')
            # A declared boundary covers data and environment reads, not just
            # source. Apply it even though no runtime path scanner reached it.
            compile_env: set[str] = set()
            if boundaries:  # extra data reads beyond the reviewed registry
                with fp.tracking() as compile_inputs:
                    _, compile_env = fp.declared([f'{source}: compile-time inputs'])
                used.declaration_sources |= compile_inputs.declaration_sources
                files.update(compile_inputs.files)
                dirs.update(p.relative_to(root).as_posix() for p in compile_inputs.directories)
                self.required_inputs |= {p.resolve() for p in (*compile_inputs.files, *compile_inputs.directories)}
            for entry in boundaries:
                for pattern in entry.get('inputs', []):
                    if not any(c in pattern for c in '*?[') and not (root / pattern).is_dir():
                        files.add(root / pattern)
                        self.required_inputs.add((root / pattern).resolve())
            env_names.update(compile_env)
            wrong = noncanonical_environment(os.environ, compile_env)
            if wrong:
                raise RuntimeError('compile-time inputs require the canonical environment; unset: ' + ', '.join(wrong))
        if nix_build is not None and self.nix_policy.get('source_projection_allowed') is not True:
            raise RuntimeError('Nix source-read audit does not permit precise per-item evidence')
        self.opaque = bool(required) if nix_build is None else False
        for name in names:
            directory = fp.crate_dir(name)
            for sub in ('src', 'tests'):
                if (directory / sub).is_dir():
                    dirs.add((directory / sub).relative_to(root).as_posix())
        for rel in ('python/antecedent', 'python/tests'):
            if (root / rel).is_dir() and row['evidence_test'].endswith('.py'):
                dirs.add(rel)
        # A file an assurance step writes from records or runs is never an input
        # (`derived_outputs.ASSURANCE_OUTPUTS`); the code that reads it is.
        file_rels = sorted(rel for rel in map(relative, files) if not unbound(rel))
        # A path that does not exist selects no untracked file: none is filtered out first.
        stray = untracked(root, sorted(dirs) + file_rels,
                          status=prepared.status if prepared is not None else None)
        if stray:
            raise RuntimeError('untracked files among the evidence inputs; add or ignore them: '
                               + ', '.join(stray[:10]) + (' …' if len(stray) > 10 else ''))
        recipe_texts = [(root / rel).read_text(encoding='utf-8', errors='replace')
                        for rel in recipe_files if rel.endswith('.nix')]

        def bound(rel: str) -> dict:
            if rel in recipe_files:
                from evidence_recipes import entry
                data = (root / rel).read_bytes()
                recipe = (prepared.recipe(rel, data, recipe_texts) if prepared is not None
                          else entry(rel, data, 'external', recipes=recipe_texts))
                if recipe is not None:
                    return recipe
            # A Rust source bound whole is bound as code, so a comment edit never owes it.
            if rel.endswith('.rs') and (prepared.is_file(rel) if prepared is not None else (root / rel).is_file()):
                return dict(kind='evidence_file', path=rel, digest=checker.rust_text(rel), text='rust', role='external')
            return dict(kind='evidence_file', path=rel, digest=checker.input_digest('evidence_file', rel), role='external')
        inputs = [bound(rel) for rel in file_rels]
        for rel in sorted(dirs):
            inputs.append(dict(kind='membership', path=rel, digest=checker.input_digest('membership', rel), role='selection'))
        consulted = sorted(used.declaration_sources)
        inputs.append(dict(kind='declarations', path=INPUT_DECLARATIONS, sources=consulted,
                           digest=declarations_digest(root, consulted), role='identity'))
        for declared in fp.declarations():
            if declared['source'] not in used.declaration_sources:
                continue
            for pattern in declared.get('inputs', []):
                if any(c in pattern for c in '*?[') and not any(i.get('kind') == 'glob' and i.get('path') == pattern for i in inputs):
                    inputs.append(dict(kind='glob', path=pattern, digest=checker.input_digest('glob', pattern), role='selection'))
        for name in sorted(env_names):
            inputs.append(dict(kind='env', name=name, digest=checker.input_digest('env', name), role='identity'))
        for name in BUILD_ENV:
            inputs.append(dict(kind='build_env', name=name, digest=checker.input_digest('build_env', name), role='identity'))
        self.source_trees = {rel: checker.input_digest('tree', rel) for rel in dirs if rel.endswith('/src')}
        self.manifest = dict(schema=SCHEMA, normalization=NORMALIZATION, record=record,
                             compiler={k: checker.pin[k] for k in ('release', 'commit')},
                             analyzer=ANALYZER, inputs=inputs, fallbacks=[], declarations=declarations(row))
        if nix_build is not None:
            self.manifest['nix_build'] = {
                'schema': 'nix-build-v1', 'execution': 'exact-binary',
                'source': nix_build['source'], 'artifact': nix_build['artifact'],
                'tools': nix_build['tools'], 'policy': self.nix_policy,
                'compiler_graph_sha256': (prepared.graph_digest(nix_build['compiler_graph'])
                                          if prepared is not None
                                          else digest(canonical(nix_build['compiler_graph']))),
            }
            if 'release' in nix_build:
                # The replicates ran on the uninstrumented binary of the same source; the
                # instrumented artifact ran a slice of them to say what they depend on.
                self.manifest['nix_build']['release'] = {
                    k: nix_build['release'][k] for k in ('binary', 'binary_sha256', 'recipe_sha256')}

    def mark_nix_executed(self, binary: str, *, checkout_checked: bool = False) -> None:
        """Bind a successful exact capture to the verified Nix-built executable."""
        from nix_artifact_identity import target_binary
        if self.nix_build is None or binary != str(target_binary(self.nix_build['artifact'])):
            raise RuntimeError('captured binary does not match the Nix evidence build')
        if not self.unchanged(checkout_checked=checkout_checked):
            raise RuntimeError('Nix evidence inputs changed during execution')
        self.nix_executed = True

    def unchanged(self, *, checkout_checked: bool = False) -> bool:
        """Whether every input still has its snapshot digest. `checkout_checked`: the caller
        has checked the build's artifact and policy for this target and checks the checkout
        clean at the build's commit before anything is written (`Recording`), so the
        checkout, artifact and policy checks are not repeated for each row."""
        require_compile_environment(self.root)
        if self.nix_build is not None and not checkout_checked:
            from nix_artifact_identity import recheck_artifact
            from nix_evidence_source import _clean_head
            if _clean_head(self.root, self.allowed_outputs)[0] != self.nix_build['source']['commit']:
                return False
            recheck_artifact(self.root, self.nix_build['artifact'])
            if _validated_build(self.root, self.nix_build) != self.nix_policy:
                return False
        checker = Checker(self.root)
        checker.items.pending = self.item_tables
        names = next((i for i in self.manifest['inputs'] if i['kind'] == 'rust_names'), None)
        for i in self.manifest['inputs']:
            if i['kind'] == 'rust_items':
                if not checker.items.items_current(i, names):
                    return False
            elif i['kind'] == 'rust_guards':
                if not checker.items.guards_current(i, lambda: checker.items.selected_full(self.manifest)):
                    return False
            elif i['kind'] == 'rust_names':
                continue
            elif i['kind'] == 'declarations':
                if declarations_digest(self.root, i['sources']) != i['digest']:
                    return False
            elif i['kind'] == 'build_recipe':
                if not checker.recipe_current(i):
                    return False
            elif i['kind'] == 'evidence_file' and i.get('text') == 'rust':
                if checker.rust_text(i['path']) != i['digest']:
                    return False
            elif checker.input_digest(i['kind'], i.get('path', i.get('name'))) != i['digest']:
                return False
        return True

    def verify_commit(self, sha: str) -> None:
        """Collected logs may attest only inputs actually present in their commit."""
        prepared = self.prepared if self.prepared is not None and self.prepared.is_open else None
        files = [i['path'] for i in self.manifest['inputs']
                 if i['kind'] in ('evidence_file', 'build_recipe')
                 and (prepared.is_file(i['path']) if prepared is not None else (self.root / i['path']).is_file())]
        status = prepared.status if prepared is not None else None
        tracked, changed = _commit_state(self.root, sha, status)
        if any(path not in tracked for path in files):
            raise RuntimeError('measurement inputs are not all tracked at the measured commit')
        if any(path in changed for path in files):
            raise RuntimeError('measurement inputs differ from the measured commit')

    def publish(self, *, checkout_checked: bool = False, stage: bool = False) -> str:
        """Store the manifest; its address. `stage` computes everything but writes nothing:
        `write_staged` then writes it, while the caller holds the checkout still."""
        if self.nix_build is not None and not self.nix_executed:
            raise RuntimeError('Nix evidence cannot be published before exact execution')
        if not self.unchanged(checkout_checked=checkout_checked):
            raise RuntimeError('evidence inputs changed during execution; pass not recorded')
        # Share complete source-tree digests across records.
        checker = Checker(self.root)
        for guard in list(self.manifest['inputs']):
            prefix = guard.get('path', '')
            if guard['kind'] != 'membership' or not prefix.endswith('/src'):
                continue
            # Only replace files represented by the tree. Explicit reads of
            # ignored files still carry evidence even though git omits them.
            members = set(checker.members(prefix))
            inside = [i for i in self.manifest['inputs'] if i['kind'] == 'evidence_file'
                      and i.get('path') in members]
            self.manifest['inputs'] = [i for i in self.manifest['inputs'] if i not in inside]
            self.manifest['inputs'].append(dict(kind='tree', path=prefix,
                                                digest=self.source_trees[prefix], role='compile'))
        # Item tables and inputs are stored once by content; an entry names its file's table.
        stored, objects = stored_form(self.manifest)
        ref = manifest_id(stored)
        objects.update(self.item_tables)
        self.staged_form = (stored, dict(objects))
        record = self.manifest.get("record") or {}
        kind, key = record.get("kind"), record.get("key")
        standing = kind in ("verification", "measurement", "probe") and isinstance(key, str) and key
        if not standing:
            objects[ref] = canonical(stored)
        self._staged = (objects, (kind, key) if standing else None)
        if not stage:
            self.write_staged()
        return ref

    def write_staged(self) -> list[str]:
        """Write what `publish` staged; the paths written (also `self.outputs`)."""
        import evidence_objects
        objects, standing = self.__dict__.pop('_staged')
        self.outputs = evidence_objects.write(self.root, objects)
        if standing is not None:
            # The standing copy. A later run updates this file; the content address is only
            # the Nix output check.
            from claim_passes import pass_ref, write_pass
            self.outputs.append(write_pass(self.root, pass_ref(*standing), self.manifest))
        return self.outputs


def build_analyzer(root: Path, output: Path) -> Path | None:
    """The compiler inventory driver, or `None` (complete source is kept) without `rustc-dev`."""
    output.mkdir(parents=True, exist_ok=True)
    driver = output / 'driver'
    built = subprocess.run(['rustc', str(root / 'tools/evidence-analyzer/driver.rs'), '--edition=2021',
                            '-C', 'rpath=yes', '-o', str(driver)], cwd=root,
                           env={**os.environ, 'RUSTC_BOOTSTRAP': '1'}, capture_output=True, text=True)
    if built.returncode != 0:
        print('verification records: compiler inventory unavailable (rustup component add rustc-dev); '
              'manifests keep complete source', flush=True)
        return None
    return driver


# Per-process caches for earning many rows of one build. Each key carries everything
# its value depends on, so a cached value is the value that would be recomputed.
_INVENTORIES: dict[tuple, dict] = {}
_POLICIES: dict[tuple, dict] = {}


def _validated_build(root: Path, nix_build: dict) -> dict:
    """`validate_build`, once per unchanged daemon configuration, audit and unit graph."""
    from evidence_manifests import _stat_signature
    from evidence_platforms import host_platform, validate_build
    from nix_evidence_policy import NIX_OVERRIDES, SYSTEM_CONFIG
    key = (str(root), _stat_signature(SYSTEM_CONFIG), tuple(sorted(NIX_OVERRIDES.intersection(os.environ))),
           _stat_signature(root / host_platform().registry), _stat_signature(root / 'Cargo.lock'),
           digest(canonical(nix_build['compiler_graph'])))
    if key not in _POLICIES:
        _POLICIES[key] = validate_build(root, nix_build)
    return _POLICIES[key]


def publish_executed(snapshot: Snapshot, built: dict, coverage: dict[str, set[tuple[int, int]]], *,
                     checkout_checked: bool = False, stage: bool = False) -> str:
    """Publish an evidence record that ran the Nix-built executable of `built`: bind it to
    that executable, keep only the items its run executed and what they depend on
    (`coverage`), and store its manifest. Shared by verification assertions and measurement
    measurements; returns the manifest's address. `checkout_checked` and `stage` are
    `Snapshot.publish`'s."""
    from nix_artifact_identity import target_binary
    snapshot.mark_nix_executed(str(target_binary(built["artifact"])), checkout_checked=checkout_checked)
    sliced = "release" in built
    if sliced:
        if checkout_checked and snapshot.prepared is not None:
            # The preparation checks the scored binary before and after the batch.
            snapshot.prepared.policy(built)
        else:
            from nix_evidence_build import release_binary
            release_binary(built)
    # When the instrumented binary ran only a slice of the replicates, a function the
    # measured code calls is bound whole even if the slice never entered it.
    select_items(snapshot, Path(built["artifact"]["output"]) / "compiler-inventory", coverage,
                 source_root=Path(built["source"]["store_path"]), callee_bodies=sliced)
    if isinstance(built.get("compiler_graph"), dict):
        bind_locked_packages(snapshot, built["compiler_graph"])
    return snapshot.publish(checkout_checked=checkout_checked, stage=stage)


def restage(snapshot: Snapshot, fields: dict) -> tuple[str, dict[str, bytes], dict]:
    """The pass of another record of the inputs `snapshot` staged (`publish(stage=True)`):
    its manifest with the top-level `fields` replaced (its `record`, and what else names the
    record). Returns the stored manifest's address, every object its pass writes (the
    manifest's own included) and the manifest. `stored_form` encodes each field on its own,
    so only `fields` are encoded again; the result equals `stored_form` of the whole
    manifest."""
    from evidence_manifests import reject_python_receipt
    from evidence_objects import encode
    stored, objects = snapshot.staged_form
    manifest = {**snapshot.manifest, **fields}
    reject_python_receipt(manifest)
    extra: dict[str, bytes] = {}
    stored = {**stored, **{key: encode(value, extra) for key, value in fields.items()}}
    data = canonical(stored)
    address = digest(data)
    return address, {**objects, **extra, address: data}, manifest


def bind_locked_packages(snapshot: Snapshot, graph: dict) -> None:
    """Bind the registry packages the executable compiled, each by its Cargo.lock entry,
    in place of the whole Cargo.lock: a dependency bump then owes only the records whose
    binaries build that package. A graph with a package the lock cannot pin by checksum
    keeps the whole lock bound."""
    from evidence_manifests import _stat_signature
    from nix_evidence_policy import locked_packages
    # Every row of a target binds the same packages: once per graph and lock file state.
    key = (str(snapshot.root), id(graph), _stat_signature(snapshot.root / 'Cargo.lock'))
    held = _LOCKED.get(key)
    if held is None or held[0] is not graph:
        packages = locked_packages(snapshot.root, graph)
        checker = Checker(snapshot.root)
        bound = None if packages is None else [
            dict(kind='locked_package', name=name, digest=checker.input_digest('locked_package', name),
                 role='compile') for name in packages]
        _LOCKED.clear()
        held = _LOCKED[key] = (graph, bound)
    if held[1] is None:
        return
    inputs = [i for i in snapshot.manifest['inputs']
              if not (i['kind'] == 'evidence_file' and i.get('path') == 'Cargo.lock')
              and i['kind'] != 'locked_package']
    inputs.extend(dict(entry) for entry in held[1])
    snapshot.manifest['inputs'] = inputs


_LOCKED: dict[tuple, tuple[dict, list[dict] | None]] = {}
# Resolved input paths of a pinned checkout, by (pin, path).
_RESOLVED: dict[tuple, Path] = {}


def select_items(snapshot: Snapshot, directory: Path, coverage: dict[str, set[tuple[int, int]]],
                 *, source_root: Path | None = None, callee_bodies: bool = False) -> None:
    """Replace a Rust assertion's whole sources with the items it depends on.

    `coverage` maps checkout paths to executed (line, column) positions and
    `directory` holds the compiler inventory of the same compilation. Compile-time
    code that may read any source (host builds only), a missing inventory or
    missing coverage keep complete source; so do files read as data, files the
    parser cannot read, and the files of an assertion that observes positions.
    """
    from evidence_items import Selection, load_inventory
    # A Nix capture was checked unchanged when it was marked executed, with nothing run
    # since; publication checks again after selecting.
    if not snapshot.nix_executed and not snapshot.unchanged():
        raise RuntimeError('source changed during instrumented execution')
    if snapshot.opaque:
        snapshot.manifest['fallbacks'] = [
            dict(path=i['path'], reason='compile-time code may read any source; source retained')
            for i in snapshot.manifest['inputs'] if i['kind'] == 'membership']
        return
    inventory = load_inventory(directory)
    if not inventory.items or not coverage:
        if source_root is not None:
            raise RuntimeError('Nix precision requires compiler inventory and instrumented coverage')
        return
    root = snapshot.root.resolve()
    # A sliced measurement keeps what the executed code names whole, except what the
    # measurement cannot enter (`evidence_reach`).
    selection = Selection(root, inventory, callee_bodies=callee_bodies, narrow=callee_bodies)
    executed = 0
    for path, positions in sorted(coverage.items()):
        try:
            rel = Path(path).resolve().relative_to(root).as_posix()
        except ValueError:
            continue
        if not rel.endswith('.rs'):
            continue
        file = selection.file(rel)
        if file is None:
            continue
        for line, column in sorted(positions):
            selection.execute(rel, file.offset(line, column))
            executed += 1
    if source_root is not None and not executed:
        # Regions reported under another root select nothing; the record would then be
        # bound to no code and stay current through any change.
        raise RuntimeError('Nix precision requires executed regions in checkout sources')
    for path in snapshot.source_consumers:
        if path.suffix == '.rs' and path.is_relative_to(root):
            selection.keep_whole(path.relative_to(root).as_posix(), 'read as data')
    graph = snapshot.prepared.selection_graph(selection) if callee_bodies and snapshot.prepared else None
    selection.settle(graph)
    from evidence_binding import own_target
    artifact = (snapshot.nix_build or {}).get('artifact') or {}
    entries, tables = selection.entries(Checker(root), snapshot.crate_dirs, snapshot.scope_dir,
                                        own_target(root, snapshot.crate_dirs, artifact))

    spans: dict[Path, list[tuple[int, int]] | bool] = {}
    decided: dict[tuple[Path, int], bool] = {}

    def file_spans(source: Path) -> list[tuple[int, int]] | bool:
        """The selected spans of a source file, or whether all of it is selected."""
        if source not in spans:
            if not source.is_relative_to(root):
                spans[source] = True
            else:
                rel = source.relative_to(root).as_posix()
                file = selection.file(rel) if rel in selection.parts and rel not in selection.whole else None
                if rel in selection.whole:
                    spans[source] = True
                elif file is None or '\r' in file.text:
                    spans[source] = file is not None
                else:
                    spans[source] = [
                        (node.start, node.end if 'full' in parts else node.head_end)
                        for locator, parts in selection.parts[rel].items()
                        if (node := file.by_locator.get(locator)) is not None]
        return spans[source]

    def selected(source: Path, position: int) -> bool:
        """Whether a data read is written inside an item the assertion depends on."""
        key = (source, position)
        if key not in decided:
            found = file_spans(source)
            decided[key] = found if isinstance(found, bool) else any(
                start <= position < end for start, end in found)
        return decided[key]

    from evidence_manifests import pin_key
    pin = pin_key(root)

    def resolved(rel: str) -> Path:
        """`(root / rel).resolve()`; once per pinned checkout, where no input is a link."""
        if pin is None:
            return (root / rel).resolve()
        key = (pin, rel)
        if key not in _RESOLVED:
            _RESOLVED[key] = (root / rel).resolve()
        return _RESOLVED[key]

    def unread(entry: dict) -> bool:
        """A data file or directory listing read only by code the assertion never runs:
        every site that reads it lies outside the selected items, in this crate or in
        another crate's test code that this target does not even compile."""
        if entry['kind'] not in ('evidence_file', 'membership'):
            return False
        target = resolved(entry['path'])
        if (target in getattr(snapshot, 'required_inputs', snapshot.fixed_files) or target.name == 'Cargo.toml'
                or target.suffix == '.rs'):
            return False
        sites = snapshot.data_sites.get(target)
        if not sites:
            return target in snapshot.unread_members
        return not any(selected(source, position) for source, position in sites)

    compiled = set(inventory.by_file) | {m['file'] for m in inventory.modules.values()}

    def item_tracked(rel: str) -> bool:
        """A Rust source the item entries stand for: a crate source, or any file the compiler
        inventory shows compiled (an example a test includes by `#[path]`). A Rust file the
        build never compiled, outside every crate's `src/` and not a build script or a data
        read, cannot change this assertion's binary (another target's example or suite file).
        Build scripts stay whole files."""
        if not rel.endswith('.rs') or rel.endswith('/build.rs'):
            return False
        if rel in compiled or any(rel.startswith(f'{d}/src/') or rel.startswith(f'{d}/tests/')
                                  for d in snapshot.crate_dirs):
            return True
        return (not any(rel.startswith(f'{d}/src/') for d in snapshot.crate_dirs)
                and resolved(rel) not in snapshot.source_consumers)

    rust_trees = {f'{d}/{sub}' for d in snapshot.crate_dirs for sub in ('src', 'tests')}
    kept = [i for i in snapshot.manifest['inputs']
            if not (i['kind'] == 'evidence_file' and item_tracked(i['path']))
            and not (i['kind'] == 'membership' and i['path'] in rust_trees)
            and not unread(i)]
    seen = {(i['kind'], i.get('path', i.get('name'))) for i in kept}
    kept.extend(e for e in entries if (e['kind'], e['path']) not in seen)
    # A `Cargo.toml` is bound as the build of this record reads it (`evidence_binding.bind_cargo`).
    import json

    from evidence_binding import bind_cargo, scope_rows
    from evidence_items import Names, parse
    named = next((i for i in kept if i['kind'] == 'rust_names'), None)
    snapshot.manifest['inputs'] = bind_cargo(
        root, kept, artifact, lambda address: json.loads(tables[address]), lambda rel: parse(root / rel),
        scope_rows(lambda rel: parse(root / rel), Names.load(named)) if named else None)
    snapshot.manifest['whole_sources'] = selection.reasons
    snapshot.item_tables = tables
