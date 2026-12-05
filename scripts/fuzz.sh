#!/usr/bin/env bash
# Build the cargo-fuzz targets and run each for a bounded time, on a development machine.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT/assurance/fuzz"

usage() {
  cat <<'EOF'
Usage: bash scripts/fuzz.sh [build [TARGET...] | run [SECONDS] [TARGET...]]

  (none)  Build every target, then run each for 60 seconds.
  build   Build the named targets, or every target when none are named.
  run     Run the named targets (default: all) for SECONDS each (default: 60).

Needs a nightly toolchain and cargo-fuzz (`cargo +nightly install cargo-fuzz`).
A target that panics, aborts, exceeds its allocation cap or spends more than
FUZZ_INPUT_TIMEOUT seconds (default: 10) on one input stops the run; the
offending input is under assurance/fuzz/artifacts/<target>/.
EOF
}

build() {
  if [[ $# -eq 0 ]]; then
    cargo +nightly fuzz build --fuzz-dir "$PWD"
  else
    local target
    for target in "$@"; do
      cargo +nightly fuzz build --fuzz-dir "$PWD" "$target"
    done
  fi
}

run() {
  local seconds="${1:-60}"
  local input_timeout="${FUZZ_INPUT_TIMEOUT:-10}"
  shift || true
  local targets=("$@")
  if [[ $# -eq 0 ]]; then
    while IFS= read -r target; do
      targets+=("$target")
    done < <(cargo +nightly fuzz list --fuzz-dir "$PWD")
  fi
  for target in "${targets[@]}"; do
    echo "== ${target} (${seconds}s)"
    cargo +nightly fuzz run --fuzz-dir "$PWD" "${target}" -- -max_total_time="${seconds}" -timeout="${input_timeout}"
  done
}

case "${1:-}" in
  "") build && run 60 ;;
  build) shift && build "$@" ;;
  run) shift && run "$@" ;;
  -h | --help) usage ;;
  *) usage >&2 && exit 2 ;;
esac
