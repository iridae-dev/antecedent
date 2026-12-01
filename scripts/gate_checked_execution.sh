#!/usr/bin/env bash
# Every supported estimator must execute from a retained checked operation after
# its builder is gone. The Python gate rejects a cell with no citation, a
# citation that does not run the retained program, and a citation that builds
# a public Study again before that run. Public behavioral assertions additionally
# exercise Gaussian resource/design/refresh guarantees and dose-grid/cyclic
# retained-fit reuse, invalidation and replay. It adds the compiler-path,
# lowered-dispatch and lowering-registry assertions to the evidence rows. The
# static lowering, builder re-entry and raw-entry scans are scripts/gate_compiled_path.py.
# Resolve every citation to a non-ignored libtest identity
# without running it: the engineering lane runs the ordinary assertions and
# assurance/verification/scientific_records.py run (owed only) runs the scientific ones.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [[ $# -ne 0 ]]; then
  echo "usage: $0" >&2
  exit 2
fi

EVIDENCE="$(mktemp)"
trap 'rm -f "$EVIDENCE"' EXIT
python3 "$ROOT/scripts/gate_checked_execution.py" "$EVIDENCE" all

python3 scripts/run_evidence_rows.py "$ROOT" "$EVIDENCE" fixture_evidence gate_checked_execution
