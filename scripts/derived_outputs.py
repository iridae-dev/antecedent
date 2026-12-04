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
COVERAGE_SNAPSHOT = "crates/antecedent-io-core/data/coverage_records.json"

# A trace build compiles none of these as written: the three JSON snapshots are substituted by
# the ledger-free structural tables the trace binds by content (`evidence_links.SNAPSHOT_PATHS`),
# the admission tables are compiled only without `antecedent_trace_attribution`, and the
# measurement standing only lists what a release build would refuse, which a development build
# records and runs.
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
    MEASUREMENT_STANDING,
    COVERAGE_SNAPSHOT,
})

# Written by `generate_support_matrix_docs.py` from `contract/` alone: a trace never changes
# them, and the trace build compiles them, so they stay inputs of its key.
RECIPE_REFUSALS = "crates/antecedent/data/recipe_refusals.rs"
REASON_CODES = "crates/antecedent-core/src/reason_codes_data.rs"
SOURCE_OUTPUTS: frozenset[str] = frozenset({RECIPE_REFUSALS, REASON_CODES})

# The release notes' generated block; no build reads a page under docs/.
RELEASE_NOTES_DIR = "docs/release-notes"

# The scripts that run after a trace and write the files above.
POST_TRACE_GENERATORS = (
    "evidence_links",
    "unit_index",
    "generate_support_matrix_docs",
    "verification_tests",
)
