#!/usr/bin/env bash
# The pull-request gate, in the order CI runs it. Cheap checks first, so a failure
# is reported before an expensive step starts:
#
#   tier 0  static         engineering checks that read source; no build        (section: static)
#   tier 1  builds         compile, list or lint; run no test                  (sections: public-api,
#                                                                                benches, deny)
#   tier 2  engineering    tests of the software, no verification claim        (sections: python-lint,
#                                                                                engineering, development)
#   tier 3  records        every verification and measurement record is current (section: records)
#                          nothing is executed
#
# The static and records sections are the checks of engineering/gates.toml, run by
# `python3 scripts/gates.py run --section NAME`; this script only sequences them with the
# build and test sections. Records are earned on development machines and committed; the
# gate checks that they are current and never executes or re-earns one.
#
# Tier 4 is the release candidate (scripts/gate_release_candidate.sh): this gate, then the
# CI-run check, scale cases and the installed wheel.
#
#   bash scripts/gate_release.sh                    # every section, in tier order
#   bash scripts/gate_release.sh --section NAME     # one section (CI runs them as parallel jobs)
#
# cargo deny check runs when cargo-deny is on PATH and is mandatory with
# REQUIRE_CARGO_DENY=1 (set by the release-candidate gate; CI has its own job).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SECTIONS="static public-api benches deny python-lint engineering development records"
section=all
if [[ "${1:-}" == "--section" && $# -eq 2 ]]; then
  section="$2"
elif [[ $# -ne 0 ]]; then
  echo "usage: $0 [--section ${SECTIONS// /|}]" >&2
  exit 2
fi
case "$section" in all|static|public-api|benches|deny|python-lint|engineering|development|records) ;; *)
  echo "unknown gate section: $section" >&2; exit 2 ;;
esac
wanted() { [[ "$section" == all || "$section" == "$1" ]]; }
section_since=0
section_start() { section_since=$SECONDS; echo "== $1 started $(date -u +%FT%TZ) =="; }
section_end() { echo "== $1 finished in $((SECONDS - section_since))s =="; }

if wanted static; then
python3 scripts/gates.py run --section static
fi

# ---------------------------------------------------------------------------------------
# Tier 1: builds. Compile, list or lint; no test runs.
# ---------------------------------------------------------------------------------------
if wanted public-api; then
section_start public-api
# Every published crate's public surface matches release/public_api/*.txt, so an
# API change is a reviewed snapshot diff, not a side effect.
bash scripts/gate_public_api.sh
section_end public-api
fi

if wanted benches; then
section_start benches
# One cargo invocation, so a bench added to a manifest cannot ship unexecuted.
# Pull requests skip it unless they touch a bench file or a [[bench]] entry;
# main and a local run always smoke. The extension module and the optional Burn
# provider have no bench targets.
run_criterion_smoke=1
if [[ "${GITHUB_EVENT_NAME:-}" == "pull_request" ]]; then
  base="${PR_BASE_SHA:-}"
  if [[ -z "$base" ]]; then
    echo "pull request base SHA is missing; running the criterion smoke" >&2
  elif ! changed_files="$(git diff --name-only "$base" HEAD)" \
    || ! manifest_diff="$(git diff -U0 "$base" HEAD -- '*Cargo.toml')"; then
    echo "git diff against the pull request base failed; running the criterion smoke" >&2
  elif grep -Eq '(^|/)benches/' <<<"$changed_files" \
    || grep -Eq '^[+-]\[\[bench\]\]' <<<"$manifest_diff"; then
    echo "== criterion smoke (bench files changed) =="
  else
    echo "== criterion smoke skipped (no bench file or [[bench]] change; main runs it) =="
    run_criterion_smoke=0
  fi
else
  echo "== criterion smoke (every bench target of the workspace) =="
fi
if [[ "$run_criterion_smoke" -eq 1 ]]; then
  bench_targets="$(python3 scripts/bench_targets.py)"
  if awk '{print $1}' <<<"$bench_targets" | grep -Eq '^(antecedent-py|antecedent-learn-burn)$'; then
    echo "criterion smoke excludes a package that now has a bench target" >&2
    exit 1
  fi
  # `--bench '*'` selects bench targets only: plain `cargo bench` and `--benches`
  # also run every library's unit tests under the bench profile (lib is bench = true).
  # Criterion smoke checks execution before scientific measurement is earned, as do
  # the other engineering lanes. The release-candidate gate checks measurement separately.
  cargo bench --workspace --exclude antecedent-py --exclude antecedent-learn-burn \
    --features antecedent/development --bench '*' -- --test
  # The conformance benchmarks run in Criterion's smoke mode, which executes their in-process
  # regression and reuse assertions.
  while IFS=' ' read -r package bench; do
    bench_features=()
    if [[ "$package" == "antecedent" ]]; then
      bench_features=(--features development)
    fi
    cargo bench -p "$package" "${bench_features[@]+"${bench_features[@]}"}" --bench "$bench" -- --test
  done < <(python3 - <<'PY'
import tomllib

for row in tomllib.load(open("assurance/verification/gcm_conformance.toml", "rb"))["performance"]:
    print(row["package"], row["bench"])
PY
  )
fi
section_end benches
fi

if wanted deny; then
section_start deny
if command -v cargo-deny >/dev/null 2>&1; then
  cargo deny check
elif [[ "${REQUIRE_CARGO_DENY:-0}" == "1" ]]; then
  echo "FAIL: cargo-deny is required (REQUIRE_CARGO_DENY=1) and is not installed" >&2
  exit 1
else
  echo "WARN: cargo-deny not installed; skipping deny check (the CI deny job and the release-candidate gate enforce it)."
fi
section_end deny
fi

# ---------------------------------------------------------------------------------------
# Tier 2: engineering tests. No verification assertion, no measurement.
# ---------------------------------------------------------------------------------------
if wanted python-lint; then
section_start python-lint
bash scripts/gate_python_lint.sh
section_end python-lint
fi

if wanted engineering; then
section_start engineering
# Script tests, Rust tests and doctests, optional-feature tests, Python tests.
bash scripts/test.sh engineering
section_end engineering
fi

if wanted development; then
section_start development
# The development build runs `not_supported` routes and lists `would_refuse`.
cargo nextest run -P development -p antecedent --features development --test development_build
cargo nextest run -P development -p antecedent-core --features development --lib
section_end development
fi

# ---------------------------------------------------------------------------------------
# Tier 3: record currency. Nothing executes; an owed record fails the change.
# ---------------------------------------------------------------------------------------
if wanted records; then
python3 scripts/gates.py run --section records
fi

if [[ "$section" == all ]]; then
  echo "Pull-request gate PASSED (not a release candidate)."
  echo "Cut with: CI_RUN_ID=<run> bash scripts/gate_release_candidate.sh"
fi
