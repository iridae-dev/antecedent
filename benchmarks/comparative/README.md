# Comparative Python and direct Rust benchmarks

[Headline results for optimized 3.2.0](report.md) · [Raw timings](report.json)

The 3.2.0 comparison covers 14 workloads at 1,000 and 10,000 rows. The table counts workloads where Antecedent was faster than the external baseline, using the median of 120 paired timing ratios per workload.

| Execution path | 1,000 rows | 10,000 rows |
| --- | ---: | ---: |
| Fresh Python | 11 of 14 | 11 of 14 |
| Fresh Rust | 12 of 14 | 12 of 14 |
| Prepared Python | 9 of 12 | 10 of 12 |
| Prepared Rust | 12 of 12 | 12 of 12 |

Prepared runs reuse the same inputs and can reuse intermediate results. Conformal prediction and posterior inference were timed only as standalone calls. The NumPy mediation and statsmodels adjustment references perform narrower regression calculations. These timings come from optimized development builds on macOS arm64.

The same report includes [HMC and NUTS effective samples per second](report.md#bayesian-sampling) and [33 specialist comparisons](report.md#specialist-comparisons) covering dynamics, regression, quasi-experiments, longitudinal regimes, identification, matching, attribution and decisions. See the [matched outputs and limitations](specialist.md).

The [discovery scaling and Kalman report](scaling.md) covers graphs with 10–100 variables, conditioning depth, latent confounding, temporal lags and missing observations. These exploratory runs are separate from the counts above.

Each headline cell shows median milliseconds followed by speed relative to the
external baseline in parentheses. Lower times and higher multiples are faster.
✅ marks the lowest median time in each row.
Each round runs all measured paths on the same fixture. A dash means no
separate prepared path was timed. The five-v2 report covers 12 reusable
workflows and two standalone operations at each size.

Run from the repository root with uv, Python 3.11 and the repository Rust toolchain.
Build from the checkout after every native change. Keep the environment separate from
the development extension. The runner requires an optimized **development** extension. Cargo's release profile
controls optimization. The development feature lets routes without assurance
records run and report what they would refuse. Timings do not establish release
support.

```sh
D=$(mktemp -d)
uv venv --python 3.11 "$D/env"
PY="$D/env/bin/python"
uv pip install --python "$PY" -r benchmarks/comparative/requirements.txt
PYO3_PYTHON="$PY" cargo build --locked --release -p antecedent-py -p antecedent \
  --features development,measurement-internal,ml-full,ml-neural --lib --example comparative
# Stage the clean checkout and its extension outside the development environment.
git archive HEAD python/antecedent | tar -x -C "$D"
export PYTHONPATH="$D/python"
case "$(uname)" in
  Darwin) LIB=target/release/lib_native.dylib ;;
  Linux) LIB=target/release/lib_native.so ;;
esac
cp "$LIB" "$PYTHONPATH/antecedent/_native.so"
"$PY" -m unittest discover -s benchmarks/comparative
"$PY" benchmarks/comparative/run.py --output /tmp/comparative.json --repeats 120 \
  --rust target/release/examples/comparative
"$PY" benchmarks/comparative/report.py /tmp/comparative.json > /tmp/comparative.md
```

Omit `--rust` for Python-only comparisons and skip the five-column report command.
For a quick check use `--rows 1000 --repeats 2`. Select workloads with
`--cases pcmci pc`. Defaults are 1,000 and 10,000 rows and 120 measured rounds.
The output file is replaced after each case. A failed check or missing comparator
produces an error row without timings and a nonzero final exit code. Check the
error before interpreting the other rows. At new sizes sampling variation can
change discovery results even when implementations agree.

## What one call measures

The suite has three kinds of comparison. **Workflow** compares two ways to obtain
the requested output, including each library's own bookkeeping. **Reference**
compares a scientific analysis to a shorter numerical calculation that assumes
the model or design has already been chosen. **Summary** takes sufficient
statistics, so increasing n does not increase the input length. Compare timings
within a row only. There is no aggregate leaderboard.

| Case | Comparator | Timed work | Required agreement |
|---|---|---|---|
| intervention | DoWhy GCM | Draw n rows under do(a=1) on a fitted a → b → c chain | Constant root, means within six standard errors of fitted targets and relative SD error ≤ 6/√n |
| counterfactual | DoWhy GCM | Compute all three variables under the same assignment for n observed units | Every value within 1e-6 absolute of the OLS residual solution |
| pcmci | Tigramite | Lag-one PCMCI on three series with partial correlation, α=0.001, no FDR | Exactly a[t−1] → b[t] and b[t−1] → c[t] |
| pc | causal-learn | PC on three variables with α=0.001 and no FDR | Exactly a → c ← b, including orientation |
| ges | causal-learn | Greedy equivalence search with BIC | Same directed collider as PC |
| fci | causal-learn | FCI with α=0.001 | a ○→ c ←○ b with both endpoint marks checked |
| lingam | LiNGAM | DirectLiNGAM on a fully connected ordered three-node system with Laplace noise | All three directed edges, excluding coefficients |
| adjustment | statsmodels | Linear ATE adjustment vs OLS on a prepared design (reference) | Both equal the treatment coefficient from NumPy to 1e-7 |
| mediation | NumPy | Lagged mediation vs three least squares fits (reference) | Direct, indirect and total effects within 1e-8 |
| aipw | DoubleML | Four-fold binary-treatment AIPW vs DoubleMLIRM | Each within 2/√n of adjusted OLS and 10/√n of the true effect 2 |
| survival | lifelines | Two randomized arms with independent censoring, Kaplan–Meier curves and restricted means through time 30 | Both arms at every returned time and both integrated means |
| conformal | MAPIE | 90% split interval, fixed zero predictor, n calibration scores and one test row | Both endpoints match the finite-sample corrected absolute residual rank |
| posterior | SciPy | Beta(2,3) update from floor(n/3) successes in n trials (summary) | Mean, 90% equal-tail limits and all 33 predictive probabilities for 32 future trials |
| forecast | HierarchicalForecast | Draw n forecasts from a prepared three-series Gaussian and reconcile a total and two children using identity covariance | Every draw sums, means and covariance match analytic OLS projection within 5/√n |

The chain uses linear Gaussian data with slopes 1.5 and 0.8. Intervening on the
root removes differences in root modeling. Empirical and Gaussian noise draws
can differ, so only moments are checked for sampling. Antecedent uses stored
observations for counterfactuals and DoWhy receives the prepared frame.
Discovery uses Antecedent's public Python search methods. PC uses Antecedent partial
correlation and causal-learn Fisher Z. These are workflow comparisons with
different tests, search details and result objects. Matching edges on these
fixtures does not establish equivalence of p-values or general discovery accuracy.

The treatment data have one measured common cause and a constant additive
effect. DoubleML uses ridge and logistic regression. Antecedent uses its ridge
learner. Fold allocation, regularization and inference details can differ.
The AIPW check tests recovery on this fixture, not identical cross-fit scores.
For survival, lifelines also computes default confidence intervals while
Antecedent returns point estimates. Reconciliation includes Gaussian sampling
on both sides using independent implementations. The nowcast fit is excluded.
LiNGAM uses the version in the benchmark lock, which can differ from assurance pins.

## Direct Rust timing

The driver passes the same little-endian f64 columns, declared law or nowcast
artifact to a standalone Cargo example. No Python interpreter runs inside the
executable. Rust uses a single-worker production context. It times a fresh call
with `Instant` and keeps the result alive through the clock read. Process startup,
IPC, input construction, encoding and output checks are untimed. Rust sends the
first result to the common Python validator and checks every deterministic replay
against that result. A mismatch fails the row. The Python paths retain their
normal binding and return-type costs.

### What is retained

Direct Rust starts from an existing declaration and times both `Study::prepare`
and `PreparedStudy::estimate_retained`. Prepared Rust calls `Study::prepare` once
outside timing, then times just `estimate_retained`. Both run on the same rows
with default diagnostics enabled. The Rust worker enables `CachePolicy::enabled(Some(4_000_000))` for both paths.
A retained study can reuse intermediate products across rounds. In particular,
compare the fresh adjustment and mediation columns when asking about a new fit.
The external regression references refit each round on the supplied design.
Python includes fresh declaration and first execution for the four analyses below.
Prepared Python excludes both steps and times a new estimate on the retained study.

- Both languages run discovery again for every call. Python uses the public
  method on the table or repeats the search on a prepared discovery plan.
  Timing ends before inspecting edges. No proposed graph is accepted.
- Intervention and counterfactual use fitted models on both sides. Rust attaches
  the fit with `MechanismProgram::with_prefit`. Python calls `sample_do` or
  `counterfactual_policy` directly and compares with `prepare_policy` followed
  by repeated sampling or counterfactual evaluation on the same assignment.
- For adjustment, AIPW, mediation and survival, Python calls `ant.prepare` once,
  then uses the first successful estimate's `outcome.study` so materialization
  is complete before timing `ant.estimate`. Result conversion stays timed.
- Direct Rust loads the nowcast on every call. Prepared Rust loads it once. Python calls
  `result.reconcile` directly or binds the artifact once with `result.prepare`. Both reconcile each time.
  The fixed seed allows reuse of standard normals on eligible repeated calls.
  Python delivers checked NumPy draws inside the timer. Reading the report
  can trigger additional Rust encoding. The [forecast probe](https://github.com/iridae-dev/antecedent/blob/25ba0f24023b0052d5c2fc01192357e95a75cdc3/benchmarks/performance/workflow_hotspots.md#python-forecast-delivery-and-evidence-access)
  measures full report access, changing seeds and disabled caching separately.
- The standalone posterior and conformal cases have no general study preparation
  phase. The posterior computes the interval and predictive mass function from counts.
  Conformal calibration and interval production remain timed on both sides.

Every stateful external estimator receives a fresh instance outside the clock,
including DoubleML's data and folds, statsmodels' OLS design and Tigramite's
engine. Fitting or search stays timed. This avoids returning a cached fit or
independence test. The regression references cover fewer scientific outputs.
These measurements answer a same-data repeat question, not the cost of a new
dataset, and cannot measure interpreter overhead by subtraction.

The setup observations retained in the raw JSON are single wall readings for each retained path. They exclude fixture generation, GCM fitting and external setup.
Use the separate repeated execution medians for performance comparisons.

## Reading the report

Data generation, input formatting, GCM fitting, imports, seeding and checks are
outside the clock. Each discovery call starts a fresh search. Calls include
library-specific result construction. The runner sets common numerical thread
limits to one before imports, requests one discovery worker, resets seeds,
warms each side twice and cycles through all execution orders. All rounds are checked.
Use an idle machine and a multiple of 120 rounds to cover all permutations for three, four or five paths.

For Antecedent columns the ratio is the median of paired external time divided by Antecedent time.
Above one favors Antecedent. Inspect the raw wall times in nanoseconds and
per-library medians in milliseconds. The checkout and working changes describe
the run directory. The binary hash identifies the installed extension.
These small fixed graphs probe row scaling only. Avoid extrapolating to wider
graphs, other seeds, fitting time, memory use or whole-library performance.

To add a case, register a factory in `cases.py` returning two calls and a
validator plus the shared input columns and optional artifact bytes. Add a matching
Rust case and output adapter. Pin new packages in `requirements.in` and regenerate with
`uv pip compile --python 3.11 benchmarks/comparative/requirements.in -o benchmarks/comparative/requirements.txt`.
