#!/usr/bin/env bash
# Composition exit gate: complete only when seven end-to-end user stories pass from clean
# preparation through independent artifact consumption.
#
#   bash scripts/gate_composition_exit.sh                         # run everything, print the per-story table
#   bash scripts/gate_composition_exit.sh --self-test             # cheap: the verdict logic
#
# It runs the seven Rust stories (crates/antecedent/tests/composition_exit_gate.rs) and the Python stories
# (python/tests/test_composition_exit_gate.py, against the extension already built into python/.venv; build
# it first with `cd python && uv run maturin develop --release`, or set COMPOSITION_EXIT_BUILD_PYTHON=1),
# and joins them with scripts/composition_exit_report.py.
#
# Status per story: PASS / FAIL. Exit status is nonzero on any FAIL. Measurement is printed afterwards
# as an annotation (assurance/measurement/measurement_status.py intervals) and never changes the verdict.
# The stories are ordinary engineering tests that tier 2 of scripts/gate_release.sh already runs and
# fails on; this script only prints their per-story table on demand.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

for arg in "$@"; do
  case "$arg" in
    --self-test)
      python3 scripts/composition_exit_report.py --self-test
      echo "gate_composition_exit self-test: ok"
      exit 0
      ;;
    *) echo "usage: gate_composition_exit.sh [--self-test]" >&2; exit 2 ;;
  esac
done

if ! command -v uv >/dev/null 2>&1; then
  echo "FAIL: uv is required; unexecuted Python stories are not exit evidence"
  exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

echo "== composition exit: seven Rust stories =="
rust_rc=0
cargo test -p antecedent --test composition_exit_gate >"$tmp/rust.log" 2>&1 || rust_rc=$?
cat "$tmp/rust.log"

echo "== composition exit: seven Python stories =="
if [[ "${COMPOSITION_EXIT_BUILD_PYTHON:-0}" == "1" ]]; then
  (cd python && uv run maturin develop --release)
fi
python_rc=0
(cd python && uv run pytest -v -p no:cacheprovider tests/test_composition_exit_gate.py) >"$tmp/python.log" 2>&1 || python_rc=$?
cat "$tmp/python.log"

echo
status=0
python3 scripts/composition_exit_report.py --rust "$tmp/rust.log" --python "$tmp/python.log" \
  --rust-rc "$rust_rc" --python-rc "$python_rc" || status=$?

echo
echo "== calibration annotation (informational) =="
annotation_rc=0
python3 assurance/measurement/measurement_status.py intervals || annotation_rc=$?
if [[ "$annotation_rc" -ne 0 ]]; then
  echo "(annotation exited $annotation_rc; informational, the verdict above stands)"
fi
exit "$status"
