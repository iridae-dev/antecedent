<!-- generated from benches/baselines/baselines.toml (temporal_response); do not edit -->
# temporal response baselines

Established: 2026-09-07 (the first measurement date the note below states)
Machine class: macOS arm64 development host, as the measurement note below states; the chip model was not written down
Commit: 87e9a12e (the commit that added this file; the measured commit was not written down)

Criterion benches (run with `--test` in release / feature gates):

- `antecedent-estimate` bench `temporal_response`:
  `temporal_response_multi_horizon_n800`,
  `temporal_response_intervention_shift_n100000`

**Budgets (local regression, Apple M1 class):**

| Case | Soft latency budget |
|------|---------------------|
| temporal_response_multi_horizon_n800 | asserted gate **25 ms** (2× headroom for `--test` noise) |
| temporal_response_intervention_shift_n100000 | asserted gate **200 ms** (measured ~10.7 ms steady state; wide headroom is deliberate — see below) |
| bayesian_temporal_response_n2000_draws512_h6_grid5 (cold) | asserted gate **40 ms** (see below) |

Allocation / memory contract: prepare-once identification + indexer are reused
across estimate clicks on the facade `PreparedStudy::estimate_series` path;
this bench pins the shared estimator hot path that those clicks call for a
multi-horizon dose grid without re-unfolding identification.

`temporal_response_intervention_shift_n100000` covers the `InterventionResponse`
additive-shift path specifically, which `temporal_response_multi_horizon_n800`
does not exercise at all (it only benches `MeanCurve`). This path was previously
O(n^2 * p) — it averaged g-computation over every observed treatment level — and
was collapsed to an O(n*p) closed form `mu_hat(Abar + delta)` (an O(p) evaluation
per horizon on top of the unavoidable O(n*p) design fit). n = 100,000 is large
enough that a reintroduced per-observation averaging loop would push wall time
from ~10 ms to well over the 200 ms budget, while the closed-form path stays
comfortably within it. This repo already suffered one silent O(n^2) response-curve
regression (0.5.2, 77× fix); this bench exists so that class of regression on the
temporal `InterventionResponse` path fails the gate instead of shipping unnoticed.

`bayesian_temporal_response_n2000_draws512_h6_grid5` covers the Bayesian curve
at six horizons and five doses on `n = 2000` rows. Every horizon is its own
lag-aligned design, and each design's likelihood is tempered by the
serial-dependence factor of `antecedent_estimate::serial_dependence`, whose
REML AR(q) residual fit (Nelder–Mead over the partial autocorrelations at four
candidate orders with a Newton polish, the projected trace, the observed
information) is the expensive part: it is computed once per design and cached
by row content, so the Criterion loop measures the warm path (per-dose
quadratic forms, the score HAC bound of the driving doses, the conjugate fits)
while the asserted cold budget runs first, before any bench has touched the
series, and pays all six residual fits. Before the per-design fit and the
O(q²p²) likelihood from precomputed lagged cross-products, the fit cost
~15–30 ms per design at `n = 800`–`2000` (measured 2026-09-15 before the
change: the n = 800 response bench at 16.9 ms, the sustained window at 70 ms,
mediation at 32 ms, all min-of-5 interleaved); now each likelihood evaluation is O(q²p²) whatever `n`,
and a design costs ~1–6 ms cold depending on the selected order and the
simplex iteration count (the whole cold curve measured 18.7–21.7 ms across
five runs, of which the six residual fits are most), which is what the 40 ms
gate (2× headroom) protects. Warm, the curve measures ~1.7 ms and the n = 800
response bench ~142 µs (1.5× its reference below; with tempering
short-circuited it measures ~145 µs, so the warm tempering path is within
noise).

## Posterior and sustained-window reference

Measured locally on macOS 26.5.2 arm64, 2026-09-07, optimized Criterion build,
10 samples, 1 s warm-up and 1 s measurement. Values are Criterion means and
95% bootstrap confidence intervals; these short local runs are regression
references, not portable latency guarantees.

| Case | Mean (95% interval) | Optional local mean gate |
|------|---------------------|--------------------------|
| sustained_window_n800_bootstrap20 | 443.4 µs (436.0–450.8 µs) | ≤ **5 ms** |
| sustained_window_n800_draws512 | 187.6 µs (173.9–210.9 µs) | ≤ **5 ms** |
| bayesian_temporal_response_n800_draws512_grid4 | 96.5 µs (93.7–100.9 µs) | ≤ **2 ms** |

The window fixture intervenes at both lagged treatment times. Its Frequentist
fit refits mechanisms on 20 shared moving-block samples; its Bayesian fit
retains 512 composed effects. The response fixture fits one identified horizon
and evaluates four doses. Identification/indexer construction is outside the
timed loops; fitting and posterior composition are inside. Output assertions
pin 512 effects or four surface means, without retaining a row-by-draw result.
They do not measure peak working allocation. The optional mean gates use
`GATE_CRITERION_MEANS=1 python3 scripts/gate_hot_path_baselines.py`; release smokes
always execute the cases and their shape assertions.
