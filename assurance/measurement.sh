#!/usr/bin/env bash
# Measure statistical calibration on this machine, before upload.
#
# CI never measures: it runs `assurance/measurement/measurement_status.py --check`, which fails while
# a coverage record, study, route, ledger entry or pass/fail gate owes evidence.
# Calibration status never changes support. Measurement is measured here, from a clean
# checkout of the commit being uploaded (`bash scripts/test.sh measurement` runs the owed part):
#
#   1. find the records that are not current (`assurance/measurement/measurement_status.py
#      status`, through assurance/measurement/measurement_groups.py) and the gate groups that
#      measure them. Try `python3 assurance/measurement/measurement_probe.py bounded` first: a
#      record whose stored replicate digests reproduce at HEAD becomes current;
#   2. build those groups' test binaries in one Nix derivation and run them through
#      the shared evidence runner (assurance/measurement/measurement_runner.py), in parallel,
#      one job per sample-size grid point of a record-emitting group, including
#      the 2000-replicate recheck of each point; logs land in
#      target/measurement-records/ (`<group>.p<k>.log`), where the collector
#      reads them;
#   3. collect them with scripts/collect_coverage_records.py, which merges each
#      record's grid points into its measured range and stamps it with the
#      commit it was measured at;
#   4. print the calibration status of the collected registry.
#
# Then commit the registry and the files the collector regenerates, and push.
#
#   bash assurance/measurement.sh                # only what is owed
#   bash assurance/measurement.sh --owed         # exactly the list `measurement_status.py status --owed`
#                                                      # prints (coverage, route, ledger and pass/fail obligations),
#                                                      # and no other group; --dry-run shows it
#   bash assurance/measurement.sh --owed --only PATTERN
#                                                      # iterate: only owed work whose group label, record id/test
#                                                      # or route contains PATTERN (or matches it as a glob)
#   bash assurance/measurement.sh --all          # every Rust group (manual)
#   bash assurance/measurement.sh --missing-only # only missing records/gate evidence; preserve prior evidence
#   bash assurance/measurement.sh --missing-only --group 'weighted_interval_measurement:*'
#   bash assurance/measurement.sh --jobs 6       # default: one job per core, one worker thread each
#   bash assurance/measurement.sh --dry-run      # list the groups, rough duration
#   bash assurance/measurement.sh --owed --only 'raw_native.*' # owed Rust product assays
#   bash assurance/measurement.sh --estimates target/calibration-estimates.tsv --shards
#                                                      # no timings yet: order longest first by the estimates, and split
#                                                      # tasks longer than total work / jobs into parallel replicate shards
#   bash assurance/measurement.sh --pilot        # smoke-time selected jobs; no coverage evidence
#   bash assurance/measurement.sh --owed --preflight
#                                                      # the same smoke run, checked end to end: emitted record ids,
#                                                      # owners, products and grid points, publication traces and
#                                                      # collector acceptance; a real run refuses any selected
#                                                      # group that has not passed it at HEAD
#   bash assurance/measurement.sh --owed --harvest
#                                                      # collect the completed jobs of an interrupted run at HEAD
#                                                      # without running anything; rerunning the same command
#                                                      # resumes it, scheduling only the jobs that did not finish
#
# Before any build, the selection must close every owed item: each route, slot, record and
# study names a selected group and the record it emits (`measurement_groups.owed_closure`).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

usage() {
  sed -n '2,55p' "$0" | sed 's/^# \{0,1\}//'
}

ALL=""
OWED=0
MISSING_ONLY=0
FILTERS=()
ONLY=()
REPLACEMENTS=()
HAVE_FILTERS=0
HAVE_REPLACEMENTS=0
REPLICATES=()
SCHEDULE=()
DRY_RUN=0
PILOT=0
PREFLIGHT=0
HARVEST=0
JOBS=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --all) ALL="--all" ;;
    --owed) OWED=1 ;;
    --missing-only) MISSING_ONLY=1 ;;
    --only)
      [[ $# -ge 2 ]] || { echo "--only needs a pattern" >&2; exit 2; }
      ONLY+=(--only "$2")
      shift
      ;;
    --only=*) ONLY+=(--only "${1#--only=}") ;;
    --group)
      [[ $# -ge 2 ]] || { echo "--group needs a full-label glob" >&2; exit 2; }
      FILTERS+=(--group "$2")
      HAVE_FILTERS=1
      shift
      ;;
    --group=*) FILTERS+=(--group "${1#--group=}"); HAVE_FILTERS=1 ;;
    --replace-record)
      [[ $# -ge 2 ]] || { echo "--replace-record needs a record ID" >&2; exit 2; }
      REPLACEMENTS+=(--replace-record "$2")
      HAVE_REPLACEMENTS=1
      shift
      ;;
    --replace-record=*) REPLACEMENTS+=(--replace-record "${1#--replace-record=}"); HAVE_REPLACEMENTS=1 ;;
    --replicates)
      [[ $# -ge 2 ]] || { echo "--replicates needs an integer" >&2; exit 2; }
      REPLICATES=(--replicates "$2")
      shift
      ;;
    --replicates=*) REPLICATES=(--replicates "${1#--replicates=}") ;;
    --dry-run) DRY_RUN=1 ;;
    --pilot) PILOT=1 ;;
    --preflight) PREFLIGHT=1 ;;
    --harvest) HARVEST=1 ;;
    --shards) SCHEDULE+=(--shards) ;;
    --estimates)
      [[ $# -ge 2 ]] || { echo "--estimates needs a file" >&2; exit 2; }
      SCHEDULE+=(--estimates "$2")
      shift
      ;;
    --estimates=*) SCHEDULE+=(--estimates "${1#--estimates=}") ;;
    --jobs)
      [[ $# -ge 2 ]] || { echo "--jobs needs a number" >&2; exit 2; }
      JOBS="$2"
      shift
      ;;
    --jobs=*) JOBS="${1#--jobs=}" ;;
    --check)
      shift
      exec python3 assurance/measurement/measurement_status.py --check "$@"
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
if [[ "$MISSING_ONLY" == "1" && -n "$ALL" ]]; then
  echo "--all and --missing-only are mutually exclusive" >&2
  exit 2
fi
if [[ ${#ONLY[@]} -gt 0 && "$OWED" != "1" ]]; then
  echo "--only requires --owed" >&2
  exit 2
fi
if [[ "$OWED" == "1" && ( "$MISSING_ONLY" == "1" || -n "$ALL" ) ]]; then
  echo "--owed excludes --all and --missing-only" >&2
  exit 2
fi
MODE=()
if [[ "$MISSING_ONLY" == "1" ]]; then MODE+=(--missing-only); fi
if [[ -n "$ALL" ]]; then MODE+=(--all); fi
if [[ "$OWED" == "1" ]]; then MODE+=(--owed); fi

if [[ -z "$JOBS" ]]; then
  # One job per core: assurance/measurement/measurement_groups.py gives each job
  # floor(cores / jobs), at least one, simulation workers, so the
  # jobs share the machine instead of each taking all of it, and scheduling
  # the many heterogeneous groups one per core packs it best.
  JOBS="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"
fi
case "$JOBS" in ''|*[!0-9]*|0) echo "--jobs must be a positive integer, got '$JOBS'" >&2; exit 2 ;; esac

# The record files are outputs of the lanes, not inputs to a measurement (the fingerprint drops
# their derived fields), so a just-updated ledger does not make the tree dirty for measurement.
record_outputs_excluded() {
  git status --porcelain --untracked-files=normal |
    grep -vE '^.. (assurance/verification/records\.toml|assurance/measurement/records\.toml|crates/antecedent-io-core/data/coverage_records\.json)$' || true
}
DIRTY="$(record_outputs_excluded)"
if [[ "$DRY_RUN" == "1" ]]; then
  if [[ -n "$DIRTY" ]]; then
    echo "note: the working tree is dirty; a real measurement will refuse to run until it is clean."
  fi
  # Exits 1 when the selection cannot close every owed item.
  python3 assurance/measurement/measurement_groups.py plan ${MODE[@]+"${MODE[@]}"} ${FILTERS[@]+"${FILTERS[@]}"} ${ONLY[@]+"${ONLY[@]}"} ${REPLICATES[@]+"${REPLICATES[@]}"} --jobs "$JOBS"
  exit $?
fi

if [[ "$PILOT" == "1" || "$PREFLIGHT" == "1" ]]; then
  if [[ -n "$DIRTY" ]]; then
    echo "FAIL: commit the measurement implementation before its pilot or preflight." >&2
    exit 1
  fi
  SMOKE_COMMAND=pilot
  if [[ "$PREFLIGHT" == "1" ]]; then SMOKE_COMMAND=preflight; fi
  python3 assurance/measurement/measurement_groups.py "$SMOKE_COMMAND" ${MODE[@]+"${MODE[@]}"} ${FILTERS[@]+"${FILTERS[@]}"} ${ONLY[@]+"${ONLY[@]}"} ${REPLICATES[@]+"${REPLICATES[@]}"} --jobs "$JOBS"
  exit $?
fi

if [[ -n "$DIRTY" ]]; then
  echo "FAIL: the working tree is dirty. A measurement must correspond to a real commit;"
  echo "commit or remove these first:"
  printf '%s\n' "$DIRTY" | sed 's/^/  /'
  exit 1
fi
# The same host environment must be accepted when binding the finished Nix evidence.
python3 - <<'PREFLIGHT'
import sys
from pathlib import Path

sys.path.insert(0, "scripts")
from evidence_earning import require_compile_environment

try:
    require_compile_environment(Path.cwd())
except RuntimeError as exc:
    raise SystemExit(str(exc)) from exc
PREFLIGHT
HEAD_SHA="$(git rev-parse HEAD)"
# The run in target/measurement-records, if it measured HEAD: its timings offset bounds an
# owed harvest to its completions, including those of an interrupted earlier invocation.
run_offset() {
  python3 - "$HEAD_SHA" <<'STATE'
import json, sys
try:
    state = json.load(open("target/measurement-records/run.json", encoding="utf-8"))
except (OSError, ValueError):
    raise SystemExit(1)
if state.get("sha") != sys.argv[1] or type(state.get("timings_offset")) is not int:
    raise SystemExit(1)
print(state["timings_offset"])
STATE
}
if [[ "$HARVEST" == "1" ]]; then
  if ! offset="$(run_offset)" || [[ ! "$offset" =~ ^[0-9]+$ ]]; then
    echo "FAIL: no run of ${HEAD_SHA} in target/measurement-records to harvest" >&2
    exit 1
  fi
  echo "== harvesting the completed jobs of the run at ${HEAD_SHA} =="
  python3 scripts/collect_coverage_records.py --keep-existing --passing-only --owed-completions-from "$offset" ${REPLACEMENTS[@]+"${REPLACEMENTS[@]}"}
  exit $?
fi
echo "== measuring measurement at ${HEAD_SHA} with ${JOBS} parallel job(s) =="
# The group driver validates the frozen family and selected allocation before
# archiving logs, building or starting any measurement; it supplies the decision
# context to each gate child rather than trusting an inherited caller value.
RUN_STATUS=0
OWED_COLLECTION=()
if [[ "$OWED" == 1 ]]; then
  # The runner appends a verdict only after the test, recheck and coverage capture finish.
  # Limit the harvest to this invocation, including after a partial run or prebuild failure.
  offset=0
  if [[ -f target/measurement-timings.tsv ]]; then
    offset="$(wc -c < target/measurement-timings.tsv)"
  fi
  OWED_COLLECTION=(--owed-completions-from "$offset")
fi
python3 assurance/measurement/measurement_groups.py run ${MODE[@]+"${MODE[@]}"} ${FILTERS[@]+"${FILTERS[@]}"} ${ONLY[@]+"${ONLY[@]}"} ${REPLICATES[@]+"${REPLICATES[@]}"} ${SCHEDULE[@]+"${SCHEDULE[@]}"} --jobs "$JOBS" || RUN_STATUS=$?
if [[ "$OWED" == 1 ]] && offset="$(run_offset)" && [[ "$offset" =~ ^[0-9]+$ ]]; then
  # A resumed run harvests its earlier invocation's completions too (never another commit's).
  OWED_COLLECTION=(--owed-completions-from "$offset")
fi
if [[ "$RUN_STATUS" != "0" && "$OWED" != 1 && "$MISSING_ONLY" != "1" && "$HAVE_FILTERS" == 0 ]]; then
  exit "$RUN_STATUS"
fi

# The logs describe HEAD_SHA only if nothing moved while the measurement ran.
if [[ "$(git rev-parse HEAD)" != "$HEAD_SHA" || -n "$(record_outputs_excluded)" ]]; then
  echo "FAIL: HEAD or the working tree changed during the measurement; the logs describe"
  echo "${HEAD_SHA}. Check it out cleanly and collect by hand (the logs name their commit,"
  echo "and the collector refuses them at any other):"
  if [[ "$MISSING_ONLY" == "1" ]]; then
    echo "  python3 scripts/collect_coverage_records.py --keep-existing"
  elif [[ -n "$ALL" ]]; then
    echo "  python3 scripts/collect_coverage_records.py"
  else
    echo "  python3 scripts/collect_coverage_records.py --keep-not_measured"
  fi
  exit 1
fi

echo "== collecting coverage records at ${HEAD_SHA} =="
if [[ "$OWED" == 1 || "$MISSING_ONLY" == "1" || "$HAVE_FILTERS" == 1 || "$HAVE_REPLACEMENTS" == 1 ]]; then
  python3 scripts/collect_coverage_records.py --keep-existing --passing-only ${OWED_COLLECTION[@]+"${OWED_COLLECTION[@]}"} ${REPLACEMENTS[@]+"${REPLACEMENTS[@]}"}
elif [[ -n "$ALL" ]]; then
  python3 scripts/collect_coverage_records.py
else
  python3 scripts/collect_coverage_records.py --keep-not_measured
fi

if [[ "$RUN_STATUS" != "0" ]]; then
  echo "FAIL: some measurement groups failed. Completed passing groups were collected;"
  echo "all earlier evidence and failed/incomplete group logs are preserved."
  exit "$RUN_STATUS"
fi

echo "== calibration status of the collected registry =="
python3 assurance/measurement/measurement_status.py status

echo "measure_calibration: ok. Commit the updated registry and the files the collector"
echo "regenerated (git status lists them), then push."
