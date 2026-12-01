#!/usr/bin/env python3
"""Every artifact loader offers a form that admits only the artifact its consumer retained.

Static: reads the Rust sources of the crates that load artifacts. A loader is a public function
or associated function whose first argument after any receiver is the artifact bytes (`&[u8]`)
or a path, that returns a `Result`, and that is neither `#[doc(hidden)]`, `#[deprecated]` nor
test-only. Each loader needs, in the same file, a bound form named `<loader>_expecting` (or
`<loader>_retained` when the loader's own name already ends in `_expecting` / `_expected`) that
takes a `RetainedArtifactIdentity` and whose body binds the bytes before it reads them: it is
`load_expecting(...)`, or it calls `bind_retained_artifact(...)` before it calls the loader, or it
delegates to another bound form. `load_expecting` and `bind_retained_artifact` go through
`antecedent_io_core::bound_identity::bind`, the comparison the `acceptance.retained_artifact`
assurance record proves. Compiled study open binds the invariant section before decoding the
catalog or claim, resolving bodies, or replaying an estimator. Readers that hash their entire
input as a bounded stream bind the computed digest with `bind_retained_digest` before returning
the decoded result.

The entries in EXEMPT name inspection or codec helpers. The facade compatibility
inventory freezes released direct byte loaders. Their supported strict path is
io::load_retained_artifact with the same decoder. New loaders need a named bound
form. Python artifact-consumer registrations must expose retained_identity.

Usage:
  check_retained_artifact_loaders.py              check the repository
  check_retained_artifact_loaders.py --list       print every loader and its bound form
  check_retained_artifact_loaders.py --self-test  the check rejects deliberately broken inputs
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


import ast
import json
import re
import sys
from pathlib import Path

from collections import Counter

import _rust_source

ROOT = Path(__file__).resolve().parents[1]
CRATES = [
    "crates/antecedent-io-core/src",
    "crates/antecedent-io/src",
    "crates/antecedent-design/src",
]
FACADE_ROOT = "crates/antecedent/src"
FACADE_LEGACY = Path("assurance/proofs/retained_loader_compatibility.json")
# These names bind both the container bytes and the semantic expectation.
FACADE_ALTERNATIVES = {
    ("crates/antecedent/src/analysis/compiled_study.rs", "open"): "open_retained",
    ("crates/antecedent/src/analysis/cohort_decision.rs", "load"): "load_retained",
    ("crates/antecedent/src/analysis/cohort_decision.rs", "load_expecting"): "load_retained",
}

# Public functions that take artifact bytes but do not admit an artifact, by name.
EXEMPT = {
    "inspect": "reads the header for display; admits nothing",
    "inspect_within": "reads the header for display; admits nothing",
    "shape": "names the artifact shape; admits nothing",
    "shape_within": "names the artifact shape; admits nothing",
    "recognizes": "kind sniffing; admits nothing",
    "recognised_artifact_kind": "kind sniffing; admits nothing",
    "retain_disk_backed": "takes a spill directory, not an artifact",
    # compiled_study::open is a loader. open_expecting binds the invariant.
    "from_cbor": "generic CBOR codec under every loader",
    "decode_with_version": "version gate of the shared codec under every loader",
    "path_specific_from_wire": "wire conversion, not bytes",
    "path_specific_to_wire": "wire conversion, not bytes",
    "zstd_compress_chunked": "stream compressor",
    "cyclic_request_identity": "digests a request; admits nothing",
    "cyclic_decode_admission": "sizes the admission lease before decoding; admits nothing",
    "policy_program_callback_records": "lists callback records for the caller to supply",
    "inspect_array_fit_header": "header probe; admits nothing",
    "inspect_external_cyclic_artifact": "header probe; admits nothing",
    "inspect_provider_envelope": "header probe; admits nothing",
    "inspect_provider_envelope_within": "header probe; admits nothing",
    "read_metadata": "stream metadata probe; admits nothing",
    "accept_claim": "deprecated; accept_claim_expecting binds the retained claim id",
    "accept_claim_expecting": "binds the retained claim id (acceptance.retained_expected_identity)",
    "replicate_source": "calibration resampling of a source already admitted by its caller",
    "calibration_candidate": "calibration replay of a source already admitted by its caller",
    "describe_artifact": "describes a node for display; admits nothing",
    "detect_node_kind": "kind sniffing; admits nothing",
    "mean_decision_bytes": "produces bytes from an admitted contract",
    "bind_retained_artifact": "the binding check every bound form calls",
    "read_from": "container codec under every artifact loader; the loaders above it bind",
    "read_from_with_limits": "container codec under every artifact loader; the loaders above it bind",
    "read_selective": "container codec under every artifact loader; the loaders above it bind",
    "read_selective_with_limits": "container codec under every artifact loader; the loaders above it bind",
    "read_and_migrate": "container migration codec under the loaders; the loaders above it bind",
    "read_streaming": "chunked container reader that never holds the artifact whole",
    "zstd_decompress_chunked": "stream decompressor",
    "read_to": "chunked stream reader that never holds the stream whole",
    "source_content_digest": "rebuilds a source-witness content digest; admits nothing",
    "load_retained_artifact": "the common facade binding wrapper for specialized refusal types",
    "read_bounded_artifact_input": "copies raw bytes under a limit; decodes no content",
    "accept_source_body": "checks a catalog content digest the study opener already required",
    "decode_identification_product": "checks canonical identification-product bytes; the digest is identification_product_digest_wire, not an artifact admission",
}
# Calibration replays of a measured source, called on bytes the measured consumer admitted.
EXEMPT_PREFIX = {
    ("measured_inference/graph_candidate.rs", "replay_"),
    # The rollout producer binds the source and ranking bytes it is given to its declared
    # expectation; it builds an artifact, it does not admit one.
    ("rollout_artifact.rs", "new"),
    ("rollout_artifact.rs", "with_source_evidence"),
    # Opens a row spill file the process wrote itself, not an artifact.
    ("weighted_gaussian_capacity/rows.rs", "open"),
    # Validates a caller-owned stream under StreamBounds. Retained-identity loaders sit above it.
    ("stream_artifact.rs", "open"),
}
NOT_LOADER_NAME = re.compile(
    r"^(to_|write|encode|digest|hash|canonical|check_|validate_|is_|peek|container_kind|f64s|"
    r"update|measure|bytes$|payload_digest)"
)
FN_HEAD = re.compile(r"((?:#\[[^\]]*\]\s*|///[^\n]*\n\s*)*)pub (?:const |unsafe )?fn (\w+)\s*(<[^{(]*?>)?\s*\(", re.S)


class _Fn:
    """One `pub fn`: attributes, name, argument text, return text, end of the signature."""

    def __init__(self, src: str, m: re.Match) -> None:
        depth = 0
        i = m.end() - 1
        for i in range(m.end() - 1, len(src)):
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
                if depth == 0:
                    break
        tail = re.match(r"\s*(->\s*[^{;]+)?", src[i + 1 :])
        self.attrs, self.name, self.generics = m.group(1), m.group(2), m.group(3)
        self.args = src[m.end() : i]
        self.ret = tail.group(1) if tail else None
        self._end = i + 1 + (tail.end() if tail else 0)

    def groups(self) -> tuple:
        return self.attrs, self.name, self.generics, self.args, self.ret

    def end(self) -> int:
        return self._end


class FN:  # noqa: N801 - mirrors the regex interface it replaces
    @staticmethod
    def finditer(src: str):
        for m in FN_HEAD.finditer(src):
            yield _Fn(src, m)
BYTES_OR_PATH = re.compile(
    r":\s*&\[u8\]|:\s*Arc<\[u8\]>|:\s*Vec<u8>|:\s*Arc<Mmap>|&(?:std::path::)?Path\b|"
    r"AsRef<(?:std::path::)?Path>|:\s*(?:&mut )?R\b|impl (?:std::io::)?Read\b"
)
BIND_CALL = re.compile(r"\b(?:bind_retained_artifact|bind_retained_digest)\s*\(")


def _split_args(args: str) -> list[str]:
    parts, depth, cur = [], 0, ""
    for ch in args.replace("->", "\u2192"):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur.strip())
    return parts


def bound_name(name: str) -> str:
    if name.endswith("_expecting") or name.endswith("_expected") or "_expected_" in name:
        return name + "_retained"
    return name + "_expecting"


def _body(src: str, start: int) -> str:
    open_at = src.find("{", start)
    depth = 0
    for i in range(open_at, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                return src[open_at + 1 : i]
    return ""


def _strip_tests(src: str) -> str:
    """Drop `#[cfg(test)]` modules so test helpers are not loaders."""
    out = src
    for m in reversed(list(re.finditer(r"#\[cfg\(test\)\]\s*(?:#\[[^\]]*\]\s*)*mod \w+\s*\{", out))):
        body = _body(out, m.end() - 1)
        out = out[: m.start()] + out[m.end() + len(body) + 1 :]
    return out


def loaders(rel: str, src: str) -> list[str]:
    found = []
    src = _rust_source.lex(src).skeleton
    for m in FN.finditer(src):
        attrs, name, _generics, args, ret = m.groups()
        if any(tag in attrs for tag in ("doc(hidden)", "deprecated", "cfg(test)")):
            continue
        if not ret or "Result" not in ret:
            continue
        params = _split_args(" ".join(args.split()))
        params = [p for p in params if not re.match(r"&?('\w+ )?(mut )?self\b", p)]
        if not params or not BYTES_OR_PATH.search(params[0]):
            continue
        if NOT_LOADER_NAME.match(name) or name in EXEMPT:
            continue
        if any(rel.endswith(f) and name.startswith(p) for f, p in EXEMPT_PREFIX):
            continue
        if name.endswith("_retained") or (
            name.endswith("_expecting") and "RetainedArtifactIdentity" in args
        ):
            continue
        found.append(name)
    return found


def bound_forms(src: str) -> dict[str, list[str]]:
    """Every bound form in `src`: name -> bodies (one per impl that defines it)."""
    forms: dict[str, list[str]] = {}
    src = _rust_source.lex(src).skeleton
    for m in FN.finditer(src):
        _attrs, name, _generics, args, _ret = m.groups()
        if "RetainedArtifactIdentity" in args:
            forms.setdefault(name, []).append(_body(src, m.end()))
    return forms


# These published entry points bind a section or a streaming result. Their signatures
# are retained for compatibility while full-byte admission moves to separate APIs.
LEGACY_ADMISSION = {
    ("crates/antecedent-io-core/src/compiled_study.rs", "open"),
}
RAW_READERS = {"read_bounded_artifact_input", "open_raw_file", "default", "read_bounded_hashed_input", "read_bounded_hashed_file", "stream_position",
               "saturating_add", "take", "read_to_end", "read", "as_ref", "len", "new",
               "map_err", "let", "if", "is_some", "Some", "Ok", "Err"}


DIRECT_WRAPPER = re.compile(
    r"\s*(?:(?:antecedent_io(?:_core)?|crate::retained_artifact)::)?load_expecting\("
)
# Delegations with preparation beyond a simple forwarding call. These prefixes
# acquire raw inputs only. The destination still has to pass the binding check.
READER_PREPARATION = {
    ("crates/antecedent-io-core/src/reader.rs", "open_path_mapped_with_limits"):
        "let file = File::open(path.as_ref()).map_err(IoError::from)?; "
        "let mmap = Arc::new(unsafe { map_file_readonly(&file)? }); ",
    ("crates/antecedent-io-core/src/posterior.rs", "decode_posterior_meta_from_path"):
        "let file = std::fs::File::open(path).map_err(IoError::from)?; ",
}
FORWARD = re.compile(
    r"(?:unsafe \{ )?(?:Self::)?(\w+)\("
    r"(?:(?:\w+|ContainerLimits::default\(\)), )+retained\)(?: \})?"
)
COHORT_LOWER = "crates/antecedent-io-core/src/cohort_decision/retained_model.rs"
COHORT_FACADE = "crates/antecedent/src/analysis/cohort_decision.rs"


def form_problem(
    loader: str, bodies: list[str], forms: dict[str, list[str]], rel: str = "",
    *, cohort_forms: dict[str, list[str]] | None = None, visiting: frozenset[str] = frozenset(),
) -> str | None:
    if loader in visiting:
        return "contains a cycle of delegated bindings"
    for body in bodies:
        if DIRECT_WRAPPER.match(body):
            continue
        bind = BIND_CALL.search(body)
        if bind:
            prefix = body[:bind.start()]
            if prefix.count("{") != prefix.count("}"):
                return "binding can be bypassed in a nested block"
            end = body.find(";", bind.end())
            if end < 0 or "?" not in body[bind.end():end]:
                return "does not propagate a failed binding"
            # Only permit the repository's bounded streaming preparation before binding.
            prefix = re.sub(r"\b(?:read_bounded_hashed_input|read_bounded_hashed_file)"
                            r"\([^;]*?\)\s*\?\s*;", "", prefix)
            prefix = re.sub(r"\b(?:std::fs::)?File::open\s*\(", "open_raw_file(", prefix)
            prefixes = re.findall(r"\b([A-Za-z_]\w*)\s*\(", prefix)
            disallowed = set(prefixes) - RAW_READERS
            if disallowed and (rel, loader) not in LEGACY_ADMISSION:
                return "calls code before binding the retained identity"
        if bind:
            call = re.search(rf"\b{re.escape(loader)}\s*\(", body)
            if call and call.start() < bind.start():
                return "reads the bytes before binding them"
            continue
        expression = " ".join(body.split())
        preparation = READER_PREPARATION.get((rel, loader), "")
        if preparation and expression.startswith(preparation):
            expression = expression.removeprefix(preparation)
        forwarding = FORWARD.fullmatch(expression)
        if forwarding:
            destination = forwarding[1]
            if destination in forms:
                issue = form_problem(destination.removesuffix("_expecting"), forms[destination],
                                     forms, rel, visiting=visiting | {loader})
                if issue is None:
                    continue
                return f"{destination} {issue}"
        if (rel == COHORT_FACADE and cohort_forms and expression ==
                "RetainedEffectModel::from_analysis_result_expecting(artifact, expected_claim, retained) "
                ".map(|retained| Self { retained })"):
            destination = "from_analysis_result_expecting"
            issue = form_problem("from_analysis_result", cohort_forms.get(destination, []),
                                 cohort_forms, COHORT_LOWER)
            if cohort_forms.get(destination) and issue is None:
                continue
        return "does not bind the bytes to the retained identity"
    return None


def problems(root: Path = ROOT) -> tuple[list[str], list[tuple[str, str, str]]]:
    errors: list[str] = []
    listed: list[tuple[str, str, str]] = []
    files = [p for d in CRATES for p in sorted((root / d).rglob("*.rs"))]
    files += sorted((root / FACADE_ROOT).rglob("*.rs"))
    inventory = root / FACADE_LEGACY
    legacy = Counter(tuple(entry) for entry in json.loads(inventory.read_text(encoding="utf-8"))) if inventory.is_file() else Counter()
    seen_legacy = Counter()
    cohort = root / COHORT_LOWER
    cohort_forms = bound_forms(cohort.read_text(encoding="utf-8")) if cohort.is_file() else {}
    for path in files:
        rel = path.relative_to(root).as_posix()
        if "/tests/" in rel or rel.endswith("tests.rs") or "test_support" in rel:
            continue
        src = _strip_tests(path.read_text(encoding="utf-8"))
        forms = bound_forms(src)
        for loader in loaders(rel, src):
            want = FACADE_ALTERNATIVES.get((rel, loader), bound_name(loader))
            if want not in forms:
                key = (rel, loader)
                if seen_legacy[key] < legacy[key]:
                    seen_legacy[key] += 1
                    continue
                errors.append(f"{rel}: {loader} has no bound form {want}(…, retained: &RetainedArtifactIdentity)")
                continue
            problem = form_problem(loader, forms[want], forms, rel, cohort_forms=cohort_forms)
            if problem:
                errors.append(f"{rel}: {want} {problem}")
            listed.append((rel, loader, want))
    for (rel, loader) in (legacy - seen_legacy):
        errors.append(f"{rel}: remove obsolete compatibility entry for {loader}")
    errors.extend(python_problems(root))
    return errors, listed


def python_problems(root: Path) -> list[str]:
    """Check the public semantic consumers registered with the Python artifact protocol."""
    errors = []
    for path in sorted((root / "python/antecedent").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if not any(isinstance(decorator, ast.Call)
                       and isinstance(decorator.func, ast.Name)
                       and decorator.func.id == "artifact_consumer"
                       for decorator in node.decorator_list):
                continue
            signatures = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            if not any(parameter.arg == "retained_identity" for parameter in signatures):
                errors.append(f"{path.relative_to(root)}:{node.lineno}: {node.name} needs retained_identity")
    return errors


def self_test() -> int:
    good = (
        "impl A {\n    pub fn decode(bytes: &[u8]) -> Result<Self, IoError> { todo!() }\n"
        "    pub fn decode_expecting(bytes: &[u8], retained: &RetainedArtifactIdentity)"
        " -> Result<Self, IoError> {\n        load_expecting(bytes, retained, Self::decode)\n    }\n}\n"
    )
    missing = "pub fn consume(bytes: &[u8]) -> Result<X, IoError> { todo!() }\n"
    late = (
        "pub fn consume(bytes: &[u8]) -> Result<X, E> { todo!() }\n"
        "pub fn consume_expecting(bytes: &[u8], retained: &RetainedArtifactIdentity) -> Result<X, E> {\n"
        "    let out = consume(bytes);\n    bind_retained_artifact(bytes, retained).map_err(E::from)?;\n    out\n}\n"
    )
    streamed = (
        "pub fn consume<R: Read>(r: R) -> Result<X, IoError> { todo!() }\n"
        "pub fn consume_expecting<R: Read>(r: R, retained: &RetainedArtifactIdentity)"
        " -> Result<X, IoError> {\n"
        "    let (out, digest) = read_bounded_hashed_input(r)?;\n"
        "    bind_retained_digest(digest, retained)?;\n    Ok(out)\n}\n"
    )
    unbound = (
        "pub fn consume(bytes: &[u8]) -> Result<X, E> { todo!() }\n"
        "pub fn consume_expecting(bytes: &[u8], retained: &RetainedArtifactIdentity) -> Result<X, E> {\n"
        "    consume(bytes)\n}\n"
    )
    hidden = "#[doc(hidden)]\npub fn decode_parts(bytes: &[u8]) -> Result<X, E> { todo!() }\n"
    nested = (
        "pub fn decode_with(bytes: &[u8], supply: &dyn Fn(&R) -> Option<C>) -> Result<X, E> { todo!() }\n"
        "pub fn decode_with_expecting(bytes: &[u8], supply: &dyn Fn(&R) -> Option<C>,"
        " retained: &RetainedArtifactIdentity) -> Result<X, E> {\n    decode_with(bytes, supply)\n}\n"
    )
    cases = [
        (good, True), (missing, False), (late, False), (unbound, False), (hidden, True),
        (nested, False), (streamed, True),
        (unbound.replace("    consume(bytes)", "    // bind_retained_artifact(bytes, retained)?;\n"
                         "    consume(bytes)"), False),
        (late.replace("let out = consume(bytes);", "let out = another_decoder(bytes);"), False),
        (unbound.replace("    consume(bytes)", "    if false { bind_retained_artifact(bytes, retained)?; }\n"
                         "    consume(bytes)"), False),
        (unbound.replace("    consume(bytes)", "    let _ = bind_retained_artifact(bytes, retained);\n"
                         "    consume(bytes)"), False),
        (unbound.replace("    consume(bytes)", "    unverified_expecting(bytes, retained)"), False),
        (unbound.replace("    consume(bytes)", "    Unverified::load_expecting(bytes, retained, consume)"), False),
    ]
    failed = 0
    for src, ok in cases:
        forms = bound_forms(src)
        errs = []
        for loader in loaders("x.rs", src):
            want = bound_name(loader)
            if want not in forms or form_problem(loader, forms[want], forms):
                errs.append(want)
        if (not errs) != ok:
            failed += 1
            print(f"self-test: expected {'pass' if ok else 'failure'} for:\n{src}", file=sys.stderr)
    if bound_name("consume_expecting") != "consume_expecting_retained":
        failed += 1
    print("self-test OK" if not failed else f"self-test: {failed} case(s) wrong")
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    if "--self-test" in argv:
        return self_test()
    errors, listed = problems()
    if "--list" in argv:
        for rel, loader in json.loads((ROOT / FACADE_LEGACY).read_text(encoding="utf-8")):
            print(f"{rel}: {loader} -> compatibility API; use io::load_retained_artifact")
        for rel, loader, want in listed:
            print(f"{rel}: {loader} -> {want}")
    for error in errors:
        print(f"FAIL: {error}")
    if errors:
        return 1
    print(f"retained artifact loaders OK: {len(listed)} loaders offer a bound form")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
