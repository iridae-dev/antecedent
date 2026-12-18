"""The files the steps after an evidence trace write, declared once.

After `scripts/evidence_links.py run`, `evidence_links.py link`, `scripts/unit_index.py`,
`scripts/generate_support_matrix_docs.py` and `scripts/verification_tests.py --write`
regenerate files from the trace (`assurance/evidence_links.json`) and the unit index built
from it. Those files are functions of the trace, so they cannot be inputs to it: the trace key
(`evidence_trace_receipts.TraceInputs`) hashes each of them as one constant, and the
generators take their output paths from here. A file one of those generators writes from the
sources alone stays a trace input and is listed in `SOURCE_OUTPUTS`.

`scripts/test_derived_outputs.py` fails when a post-trace generator writes a file that is in
neither list, and when the trace key watches a file in `TRACE_OUTPUTS`.

Nothing from assurance binds the results of assurance. `ASSURANCE_OUTPUTS` names every
committed file an assurance step writes from records or from an assurance run (an earn, a
collection, the trace, or a generator that reads them), with the generator that writes it.
No record binds one: no verification, measurement, probe or formal manifest, no surface
fingerprint and no test fingerprint hashes its content (`unbound`). The code that reads such a
file at run time stays bound; only the written data is left out. A file generated from the
sources or declarations alone (`SOURCE_OUTPUTS`, the support axes, the surface listing) stays
bound. `scripts/test_derived_outputs.py` fails when one of `ASSURANCE_GENERATORS` writes a file
this module does not declare, and when any binding path hashes a listed file.
"""

from __future__ import annotations

# Written by `evidence_links.py link` from the trace receipts.
EVIDENCE_LINKS = "assurance/evidence_links.json"
# Written by `unit_index.py` and `generate_support_matrix_docs.py` from the links.
UNIT_INDEX = "assurance/unit_index.json"
# Written by `verification_tests.py --write` from the test sources and the links.
VERIFICATION_TESTS = "assurance/verification/generated/verification_tests.toml"
# Written by `generate_support_matrix_docs.py` from the unit index and the ledgers.
SUPPORT_MATRIX_DOC = "docs/support-matrix.md"
SUPPORT_SNAPSHOT = "crates/antecedent/data/support_matrix.json"
MATRIX_ADMISSION = "crates/antecedent/data/matrix_admission.rs"
UNIT_STATUS_SNAPSHOT = "crates/antecedent-io-core/data/unit_support_status.json"
UNIT_ADMISSION = "crates/antecedent-io-core/data/unit_admission.rs"
GRAPHLESS_ADMISSION = "crates/antecedent-io-core/data/graphless_admission.rs"
MEASUREMENT_STANDING = "crates/antecedent-io-core/data/measurement_standing.rs"
# Written by `surfaces.py generate` from the surface records: the formats the container decode
# reads, and the units entry points reach, which only the facade's release gate reads.
SURFACE_FORMATS = "crates/antecedent-io-core/data/surface_formats.rs"
SURFACE_ENTRIES = "crates/antecedent/data/surface_entries.rs"
COVERAGE_SNAPSHOT = "crates/antecedent-io-core/data/coverage_records.json"
# Written by `generate_graphless_support.py` from the tests the trace saw verify each unit.
GRAPHLESS_CLAIMS = "crates/antecedent-io-core/src/support_graphless_data.rs"
GRAPHLESS_DOC = "docs/graphless-support-matrix.md"

# Trace builds bind the three ledger-free structural snapshots by content. Admission tables are
# compiled only without `antecedent_trace_attribution`, and measurement standing describes release
# refusals. Graphless claims describe observed evidence while graphless admission uses its own
# route thresholds, so restating the claims cannot change which route the trace executes.
TRACE_OUTPUTS: frozenset[str] = frozenset({
    EVIDENCE_LINKS,
    UNIT_INDEX,
    VERIFICATION_TESTS,
    SUPPORT_MATRIX_DOC,
    SUPPORT_SNAPSHOT,
    MATRIX_ADMISSION,
    UNIT_STATUS_SNAPSHOT,
    UNIT_ADMISSION,
    GRAPHLESS_ADMISSION,
    GRAPHLESS_CLAIMS,
    GRAPHLESS_DOC,
    MEASUREMENT_STANDING,
    COVERAGE_SNAPSHOT,
    SURFACE_FORMATS,
    SURFACE_ENTRIES,
})

# Written by `generate_support_matrix_docs.py` from `contract/` alone: a trace never changes
# them, and the trace build compiles them, so they stay inputs of its key.
RECIPE_REFUSALS = "crates/antecedent/data/recipe_refusals.rs"
REASON_CODES = "crates/antecedent-core/src/reason_codes_data.rs"
# Written by `surfaces.py generate` from the code alone (the surfaces, not their records).
SURFACE_LISTING = "assurance/support/generated/surfaces.toml"
SOURCE_OUTPUTS: frozenset[str] = frozenset({RECIPE_REFUSALS, REASON_CODES, SURFACE_LISTING})

# The release notes' generated block; no build reads a page under docs/.
RELEASE_NOTES_DIR = "docs/release-notes"

# The scripts that run after a trace and write the files above.
POST_TRACE_GENERATORS = (
    "evidence_links",
    "unit_index",
    "generate_support_matrix_docs",
    "generate_graphless_support",
    "verification_tests",
)


# Written by `short_series_thresholds.py write` from a short-series measurement sweep.
SHORT_SERIES_REGISTRY = "assurance/measurement/short_series_thresholds.toml"
SHORT_SERIES_THRESHOLDS = "crates/antecedent-estimate/data/short_series_thresholds.rs"
SHORT_SERIES_DOC = "docs/short-series-thresholds.md"
# Written by `run_joint_panel_experiment_acceptance.py` from the acceptance runs.
EXPERIMENT_ACCEPTANCE_REPORT = (
    "assurance/verification/conformance/response/joint_panel/experiment_acceptance_report.json")
# The ledgers the earns and collections write.
VERIFICATION_LEDGER = "assurance/verification/records.toml"
MEASUREMENT_LEDGER = "assurance/measurement/records.toml"
MEASUREMENT_GATES = "assurance/measurement/measurement_gates.toml"
PROBE_ATTESTATIONS = "assurance/measurement/measurement_probe_attestations.toml"
SURFACE_LEDGER = "assurance/surfaces/records.toml"
PASS_INDEX = "assurance/passes.json"
EVIDENCE_OBJECTS = "assurance/evidence_objects"

# Every committed file an assurance step writes from records or runs -> the generator (a module
# under scripts/ or assurance/) that writes it. None of them is an input of any record.
ASSURANCE_OUTPUTS: dict[str, str] = {
    EVIDENCE_LINKS: "evidence_links",
    UNIT_INDEX: "unit_index",
    VERIFICATION_TESTS: "verification_tests",
    SUPPORT_MATRIX_DOC: "generate_support_matrix_docs",
    SUPPORT_SNAPSHOT: "generate_support_matrix_docs",
    MATRIX_ADMISSION: "generate_support_matrix_docs",
    UNIT_STATUS_SNAPSHOT: "generate_support_matrix_docs",
    UNIT_ADMISSION: "generate_support_matrix_docs",
    GRAPHLESS_ADMISSION: "generate_support_matrix_docs",
    MEASUREMENT_STANDING: "generate_support_matrix_docs",
    COVERAGE_SNAPSHOT: "generate_support_matrix_docs",
    SURFACE_FORMATS: "surfaces",
    SURFACE_ENTRIES: "surfaces",
    GRAPHLESS_CLAIMS: "generate_graphless_support",
    GRAPHLESS_DOC: "generate_graphless_support",
    SHORT_SERIES_REGISTRY: "short_series_thresholds",
    SHORT_SERIES_THRESHOLDS: "short_series_thresholds",
    SHORT_SERIES_DOC: "short_series_thresholds",
    EXPERIMENT_ACCEPTANCE_REPORT: "run_joint_panel_experiment_acceptance",
    VERIFICATION_LEDGER: "verification_records",
    MEASUREMENT_LEDGER: "collect_coverage_records",
    MEASUREMENT_GATES: "collect_coverage_records",
    PROBE_ATTESTATIONS: "measurement_probe",
    SURFACE_LEDGER: "surfaces",
    PASS_INDEX: "claim_passes",
}
# Directories every file of which an assurance step writes -> that generator.
ASSURANCE_OUTPUT_DIRS: dict[str, str] = {
    EVIDENCE_OBJECTS: "evidence_objects",
}

# The generators that write from records or runs: every file they write is declared above, in
# `SOURCE_OUTPUTS`, or under a directory no build reads.
ASSURANCE_GENERATORS = tuple(sorted({*ASSURANCE_OUTPUTS.values(), *ASSURANCE_OUTPUT_DIRS.values()}))


def unbound(path: str) -> bool:
    """Whether `path` (repository-relative, POSIX) is an assurance output no record may bind."""
    return path in ASSURANCE_OUTPUTS or any(
        path == directory or path.startswith(directory + "/") for directory in ASSURANCE_OUTPUT_DIRS)
