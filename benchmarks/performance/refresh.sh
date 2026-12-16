#!/usr/bin/env bash
# Run from the repository root with a matching staged package and release rlib.
set -Eeuo pipefail
: "${ENGINE_REVISION:?Set the measured engine commit}"
: "${FACADE:?Set the matching libantecedent rlib path}"
: "${STAGE:?Set the directory containing the staged antecedent package}"
CPU=${CPU:-$(sysctl -n machdep.cpu.brand_string)}
export CPU
P=benchmarks/performance
PY=${PY:-python/.venv/bin/python}
SP=${SP:-$PY}
D=$(mktemp -d)
export ENGINE_REVISION FACADE D
trap 'echo "Probe failed at line $LINENO. See $D for logs." >&2' ERR
echo "Working directory $D"
mkdir "$D/data"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$STAGE:$PWD/benchmarks/comparative"
"$PY" "$P/build_probes.py" "$D/bin" "$FACADE" compiler_expression_probe native_scaling kernel_limits kernel_workflows resampling capability_gap_native compiler_route_probe event_process_probe workflow_hotspots/declarations

function measure_case() {
 local name=$1
 shift
 echo "$(date +%T) $name"
 "$PY" "$@" --output "$D/data/$name.json" >"$D/$name.log" 2>&1
}
for c in parquet-answer resident-answer parquet-read refresh artifact-save artifact-replay; do
 measure_case "$c" "$P/workflows.py" "$c"
done
for c in parquet-answer resident-answer; do measure_case "$c-none" "$P/workflows.py" "$c" --refute none; done
for n in 1 30; do measure_case "estimates-$n" "$P/python_workflows.py" --covariates "$n"; done
measure_case capabilities "$P/capability_workflows.py" --measure
for mode in stages records bridge; do
 args=("$P/workflow_hotspots/python_regime_rd.py")
 if [ "$mode" != stages ]; then args+=("--$mode");fi
 "$SP" "${args[@]}" > "$D/data/$mode.txt" 2>"$D/$mode.log"
done
for area in derivatives frontdoor local_ratio synthetic iv longitudinal recovery measurement_error predictive_laws adaptive reliability; do
 measure_case "public-$area" "$P/capability_gap_workflows.py" "$area"
done
for scale in 1 4; do
 for area in transport decision predictive hawkes survival; do
 measure_case "route-$area-$scale" "$P/route_stages.py" "$area" --scale "$scale"
 done
done
measure_case route-survival-16 "$P/route_stages.py" survival --scale 16
for c in application_component experiment_to_next_study joint_intervention_program observational_study programmable_policies replay_and_current_decisions research_from_day_zero when_assumptions_change; do
 measure_case "tutorial-$c" "$P/tutorial_workflows.py" "$c"
done
measure_case tutorial-beyond_marketing_mix "$P/tutorial_workflows.py" beyond_marketing_mix --repeats 3 --heap-repeats 1

export PYTHONPATH="$PYTHONPATH:$PWD/examples/python:$PWD/python/tests"
mkdir -p "$D/data/hotspots"
for script in $P/workflow_hotspots/python_*.py; do
 name=$(basename "$script" .py)
 if [ "$name" = python_regime_rd ]; then continue;fi
 echo "$(date +%T) $name"
 "$PY" "$script" >"$D/data/hotspots/${name#python_}.txt" 2>"$D/$name.log"
done
"$PY" $P/capability_gap_workflows.py --export-inputs "$D/fixtures"
"$PY" - <<'PY'
import json, os
from event_driven_launch import CUTOFF, contract, synthetic_history, worlds
with open(os.environ["D"]+"/hawkes.json",'w') as f:json.dump([synthetic_history(),worlds(CUTOFF),json.dumps(contract()._wire())],f)
PY

for name in boundary columns returns; do
 "$PY" "$P/python_$name.py" > "$D/data/$name.txt" 2>"$D/$name.log"
done
"$PY" "$P/python_returns.py" --memory >"$D/data/heap.txt" 2>"$D/heap.log"
(
cd "$D"
mkdir -p records
for p in compiler_expression_probe native_scaling kernel_limits kernel_workflows resampling capability_gap_native compiler_route_probe event_process_probe declarations; do
 echo "$(date +%T) $p"
 case $p in
 kernel_workflows) bin/$p 7 > "$p.hashes" 2>"data/$p.txt" ;;
 declarations) bin/$p records > "data/$p.txt"; shasum -a 256 records/* >data/declarations.sha256 ;;
 capability_gap_native) bin/$p fixtures >"data/$p.csv" ;;
 event_process_probe) bin/$p hawkes.json >"data/$p.csv" ;;
 compiler*) bin/$p >"data/$p.txt" ;;
 resampling) for i in {1..7}; do bin/$p > "resampling$i" 2>>data/resampling.csv; cmp resampling1 "resampling$i"; done ;;
 *) bin/$p > "data/$p.csv" ;;
 esac
done
)
"$PY" "$P/report.py" --collect "$D"
