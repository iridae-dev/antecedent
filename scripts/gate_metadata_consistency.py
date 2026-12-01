#!/usr/bin/env python3
"""Cross-file metadata consistency: version, citation and release metadata.

Every check here exists because a fact stated in two places drifted apart and nothing
caught it. The rule is: one canonical machine-readable source, and every restatement
validated against it, never two hand-maintained copies.
"""
import json
import re
import sys
from pathlib import Path

from _repo import ensure_scripts_on_path, load_toml_binary
from metadata_integrity import author_orcid_problems

root = Path(".")
fail = []

# ---------------------------------------------------------------- 1. version
# Canonical: [workspace.package].version in Cargo.toml.
cargo = load_toml_binary("Cargo.toml")
version = cargo["workspace"]["package"]["version"]

pyproject = load_toml_binary("python/pyproject.toml")
if pyproject["project"]["version"] != version:
    fail.append(
        f"python/pyproject.toml version {pyproject['project']['version']!r} != Cargo.toml {version!r}"
    )

citation = Path("CITATION.cff").read_text(encoding="utf-8")
m = re.search(r"^version:\s*['\"]?([^'\"\s]+)", citation, re.M)
if not m:
    fail.append("CITATION.cff has no version field")
elif m.group(1) != version:
    fail.append(f"CITATION.cff version {m.group(1)!r} != Cargo.toml {version!r}")

# Supported lines live in release/release.toml.
# scripts/set_version.py writes the generated blocks. This gate compares those
# blocks to the renderer; it does not read a version out of the surrounding prose.
ensure_scripts_on_path()
import set_version  # noqa: E402

fail.extend(set_version.release_snippet_problems(root, version))

# .zenodo.json is what Zenodo actually ingests (it ignores CITATION.cff when
# present); CITATION.cff carries the CFF-schema-valid license list for GitHub's
# citation widget and cffconvert. Zenodo rejects both the list form and the
# SPDX OR-expression (zenodo/zenodo#2515), so removing either file — or letting
# their shared facts drift — re-breaks a release consumer.
zenodo_path = Path(".zenodo.json")
if not zenodo_path.is_file():
    fail.append(
        ".zenodo.json missing: Zenodo would fall back to parsing CITATION.cff, whose license list it rejects"
    )
else:
    try:
        zenodo = json.loads(zenodo_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        fail.append(f".zenodo.json is not valid JSON: {e}")
    else:
        if zenodo.get("upload_type") != "software":
            fail.append('.zenodo.json upload_type must be "software"')
        if not zenodo.get("license"):
            fail.append(".zenodo.json has no license (Zenodo would guess from the repo)")
        elif zenodo["license"] != zenodo["license"].lower():
            fail.append(f".zenodo.json license {zenodo['license']!r} must be a lowercase Zenodo id")
        fail.extend(author_orcid_problems(citation, zenodo.get("creators")))

# ------------------------------------------------------- 2. library name
# The workspace is `antecedent`; parity manifests that declare a `library` key
# must name it.
for path in sorted(root.glob("release/*.toml")):
    data = load_toml_binary(path)
    lib = data.get("library")
    if lib is not None and lib != "antecedent":
        fail.append(f"{path} declares library = {lib!r}; expected 'antecedent'")

if fail:
    print("Metadata consistency gate FAILED:")
    for f in fail:
        print(" -", f)
    sys.exit(1)

print(f"Metadata consistency OK (version {version})")
