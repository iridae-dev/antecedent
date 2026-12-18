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

The entries in EXEMPT name inspection or codec helpers by (file, function). The facade compatibility
inventory freezes released direct byte loaders. Their supported strict path is
io::load_retained_artifact with the same decoder. New loaders need a named bound
form. Python artifact-consumer registrations must expose retained_identity.

Usage:
  check_retained_artifact_loaders.py              check the repository
  check_retained_artifact_loaders.py --list       print every loader and its bound form
"""

from __future__ import annotations

import ast
import json
import re
import sys
from collections import Counter
from pathlib import Path

import _paths  # noqa: F401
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

# Public functions that take artifact bytes but do not admit an artifact, keyed by the file
# that defines them and the function name, so a same-named loader elsewhere is still checked.
EXEMPT = {
    ("crates/antecedent-design/src/ledger_pool_selection.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-design/src/source_projection_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/artifact_codec.rs", "decode_with_version"): "version gate of the shared codec under every loader",
    ("crates/antecedent-io-core/src/bridge_artifact.rs", "shape"): "names the artifact shape; admits nothing",
    ("crates/antecedent-io-core/src/bridge_artifact.rs", "shape_within"): "names the artifact shape; admits nothing",
    ("crates/antecedent-io-core/src/callback_result_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/capacity_account.rs", "retain_disk_backed"): "takes a spill directory, not an artifact",
    ("crates/antecedent-io-core/src/compiled_study.rs", "accept_source_body"): "checks a catalog content digest the study opener already required",
    ("crates/antecedent-io-core/src/compiled_study.rs", "source_content_digest"): "rebuilds a source-witness content digest; admits nothing",
    ("crates/antecedent-io-core/src/container.rs", "read_from"): "container codec under every artifact loader; the loaders above it bind",
    ("crates/antecedent-io-core/src/container.rs", "read_from_with_limits"): "container codec under every artifact loader; the loaders above it bind",
    ("crates/antecedent-io-core/src/container.rs", "read_selective"): "container codec under every artifact loader; the loaders above it bind",
    ("crates/antecedent-io-core/src/container.rs", "read_selective_with_limits"): "container codec under every artifact loader; the loaders above it bind",
    ("crates/antecedent-io-core/src/container/streaming.rs", "read_streaming"): "chunked container reader that never holds the artifact whole",
    ("crates/antecedent-io-core/src/container/streaming.rs", "zstd_compress_chunked"): "stream compressor",
    ("crates/antecedent-io-core/src/container/streaming.rs", "zstd_decompress_chunked"): "stream decompressor",
    ("crates/antecedent-io-core/src/contract_section/consume.rs", "accept_claim_expecting"): "binds the retained claim id (acceptance.retained_expected_identity)",
    ("crates/antecedent-io-core/src/convert.rs", "from_cbor"): "generic CBOR codec under every loader",
    ("crates/antecedent-io-core/src/external_callback_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/external_callback_artifact.rs", "inspect_within"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/identity.rs", "decode_identification_product"): "checks canonical identification-product bytes; the digest is identification_product_digest_wire, not an artifact admission",
    ("crates/antecedent-io-core/src/interface_contract_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/migrate.rs", "read_and_migrate"): "container migration codec under the loaders; the loaders above it bind",
    ("crates/antecedent-io-core/src/policy_program_artifact.rs", "policy_program_callback_records"): "lists callback records for the caller to supply",
    ("crates/antecedent-io-core/src/provider_envelope.rs", "inspect_provider_envelope"): "header probe; admits nothing",
    ("crates/antecedent-io-core/src/provider_envelope.rs", "inspect_provider_envelope_within"): "header probe; admits nothing",
    ("crates/antecedent-io-core/src/compiled_study.rs", "graph_digest_scheme"): "reads the graph scheme of a container for display; trusts nothing",
    ("crates/antecedent-io-core/src/compiled_study.rs", "bind_family_container"): "the binding check every family form calls",
    ("crates/antecedent-io-core/src/convert.rs", "from_cbor_admitted"): "codec helper under every loader",
    ("crates/antecedent-io-core/src/retained_artifact.rs", "bind_retained_artifact"): "the binding check every bound form calls",
    ("crates/antecedent-io-core/src/selective_discovery_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/transport_handoff_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io-core/src/transport_revalidation_artifact.rs", "inspect"): "reads the header for display; admits nothing",
    ("crates/antecedent-io/src/array_fit_artifact.rs", "inspect_array_fit_header"): "header probe; admits nothing",
    ("crates/antecedent-io/src/cyclic_system_artifact.rs", "cyclic_decode_admission"): "sizes the admission lease before decoding; admits nothing",
    ("crates/antecedent-io/src/external_cyclic_artifact.rs", "inspect_external_cyclic_artifact"): "header probe; admits nothing",
    ("crates/antecedent-io/src/measured_inference/graph_candidate.rs", "replicate_source"): "measurement resampling of a source already admitted by its caller",
    ("crates/antecedent-io/src/randomized_ipow_artifact.rs", "accept_claim_expecting"): "binds the retained claim id (acceptance.retained_expected_identity)",
    ("crates/antecedent-io/src/stream_artifact.rs", "read_metadata"): "stream metadata probe; admits nothing",
    ("crates/antecedent-io/src/stream_artifact.rs", "read_to"): "chunked stream reader that never holds the stream whole",
    ("crates/antecedent/src/analysis/surface/io.rs", "load_retained_artifact"): "the common facade binding wrapper for specialized refusal types",
}
# Measurement replays of a measured source, called on bytes the measured consumer admitted.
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
BIND_CALL = re.compile(r"\b(?:bind_retained_artifact|bind_retained_digest|bind_family_container)\s*\(")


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


CONTEXT_SUFFIXES = ("_within", "_in")


def context_base(name: str) -> str | None:
    """The loader a context-taking form `X_within` / `X_in` extends, else None."""
    for suffix in CONTEXT_SUFFIXES:
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return None


def bound_candidates(name: str) -> list[str]:
    """Names that may serve as the bound form of `name`, preferred first.

    A context form `X_within` / `X_in` is bound by `X_expecting_within` / `X_expecting_in`; a
    `X_within` that takes intake limits is also bound by the older `X_within_expecting`.
    """
    base = context_base(name)
    if base is not None and "_expecting" not in name:
        suffix = name[len(base) :]
        return [bound_name(base) + suffix, bound_name(name)]
    return [bound_name(name)]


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
        if NOT_LOADER_NAME.match(name) or (rel, name) in EXEMPT:
            continue
        # A context form of an exempt helper (`inspect_in` of `inspect`) is exempt for the same reason.
        if (rel, context_base(name)) in EXEMPT:
            continue
        if any(rel.endswith(f) and name.startswith(p) for f, p in EXEMPT_PREFIX):
            continue
        # A function that takes the retained identity and is named `..._expecting...` is itself a
        # bound form (`X_expecting`, `X_expecting_within`, `X_expecting_in`); its body is checked
        # through the loader it binds.
        if name.endswith("_retained") or (
            "_expecting" in name and "RetainedArtifactIdentity" in args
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


# These bound forms bind the artifact's invariant section, not the whole byte string, so they
# read the container and pick that section out first. Only the calls named here may precede the
# binding; any other call before it is still refused.
SECTION_BOUND_PREFIX = {
    ("crates/antecedent-io-core/src/compiled_study.rs", "open"): {"read_from", "invariant_section"},
}
RAW_READERS = {"read_bounded_artifact_input", "open_bounded_file", "open_raw_file", "default", "read_bounded_hashed_input", "read_bounded_hashed_file", "stream_position",
               "saturating_add", "take", "read_to_end", "read", "as_ref", "len", "new",
               "map_err", "let", "if", "is_some", "Some", "Ok", "Err"}


DIRECT_WRAPPER = re.compile(
    r"\s*(?:(?:antecedent_io(?:_core)?|crate::retained_artifact)::)?load_expecting\("
    r"|\s*(?:(?:antecedent_io(?:_core)?|crate)::)?compiled_study::load_family_expecting\("
    r"|\s*open_family\(bytes, Some\(kind\), Some\(retained\)\)\s*$"
)
# Delegations with preparation beyond a simple forwarding call. These prefixes
# acquire raw inputs only. The destination still has to pass the binding check.
READER_PREPARATION = {
    ("crates/antecedent-io-core/src/reader.rs", "open_path_mapped_with_limits"):
        "let file = open_bounded_file(path.as_ref(), &limits)?; "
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
        expression = " ".join(body.split())
        # Only the post-validation projection may discard the source.
        if ((rel, loader) in SECTION_BOUND_PREFIX and
                expression == "open_expecting_with_source(bytes, retained, resolve, caller_supplied).map(|(opened, _)| opened)"):
            destination = forms.get("open_expecting_with_source")
            if not destination:
                return "has no invariant-binding destination"
            helper = re.search(r"fn open_expecting_artifact\([^{]*\{(.*?)\n\}\n",
                               (ROOT / rel).read_text(encoding="utf-8"), re.S)
            if not helper or not " ".join(helper[1].split()).startswith(
                "let invariant = invariant_section(artifact)?; "
                "bind_retained_artifact(invariant, retained).map_err(invariant_identity_refusal)?;"
            ):
                return "does not bind the retained invariant before validation"
            for target in destination:
                if not " ".join(target.split()).startswith(
                    "let artifact = EncodedArtifact::read_from(bytes)?; "
                    "open_expecting_artifact(&artifact, retained, "
                ):
                    return "does not bind the retained invariant before validation"
            continue
        if loader in {"load_distribution", "bind_scope_record"} and not re.match(
                r"(?:\w+::)*(?:load_expecting|load_family_expecting|bind_retained_artifact)\(bytes, retained[,)]", expression):
            return "does not forward bytes and retained identity"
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
            disallowed = set(prefixes) - RAW_READERS - SECTION_BOUND_PREFIX.get((rel, loader), set())
            if disallowed:
                return "calls code before binding the retained identity"
        if bind:
            call = re.search(rf"\b{re.escape(loader)}\s*\(", body)
            if call and call.start() < bind.start():
                return "reads the bytes before binding them"
            continue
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
            candidates = bound_candidates(loader)
            want = FACADE_ALTERNATIVES.get((rel, loader))
            if want is None:
                want = next((name for name in candidates if name in forms), candidates[0])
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


def errors(root: Path = ROOT) -> list[str]:
    """Every loader problem as a line, for the formal group's single entry point."""
    return problems(root)[0]


def main(argv: list[str]) -> int:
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
