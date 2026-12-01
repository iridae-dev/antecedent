#!/usr/bin/env bash
# Conformance rows for programmable interventions, mechanism selection, graph falsification,
# batch noise replay and intrinsic causal influence: assurance/verification/gcm_conformance.toml
# drives every invocation.
#
# Every [[conformance]] row is resolved by the shared row runner (--static) to an exact,
# non-ignored test. The engineering lane runs them (the tree-provider rows with the
# optional-feature step of scripts/test.sh); scientific rows run through
# assurance/verification/scientific_records.py run (owed only).
#
# The registry contract (every clause cited, every cited test and benchmark present, every
# owned acceptance case bound to a test the lanes run) is the static check
# `python3 scripts/check_gcm_conformance.py`, and the bound acceptance cases are checked by
# `python3 scripts/check_acceptance_manifest.py --require-bound`; both run on their own in
# the static section of scripts/gate_release.sh. The [[performance]] benchmarks run in
# Criterion's smoke mode in the benches section of scripts/gate_release.sh; a full timing
# run is `cargo bench -p <package> --bench <bench>`.
#
#   bash scripts/gate_gcm_conformance.sh              # resolve the conformance rows
#   bash scripts/gate_gcm_conformance.sh --self-test  # broken registries must fail
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
REGISTRY=assurance/verification/gcm_conformance.toml

if [[ "${1:-}" == "--self-test" ]]; then
  python3 scripts/check_gcm_conformance.py --self-test
  exit $?
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--self-test]" >&2
  exit 2
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "FAIL: uv is required; unexecuted Python rows are not conformance evidence"
  exit 1
fi

echo "== conformance tests resolve to exact tests =="
python3 scripts/run_evidence_rows.py "$ROOT" "$REGISTRY" conformance gate_gcm_conformance

echo "revision: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "gate_gcm_conformance: ok"
