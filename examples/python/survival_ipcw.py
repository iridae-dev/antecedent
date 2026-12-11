#!/usr/bin/env python3
"""Survival and cumulative incidence when censoring depends on a covariate (IPCW).

Question: a randomized treatment lowers an event hazard, but a risky subgroup is also censored
sooner, so follow-up thins out for exactly the subjects most likely to fail. A Kaplan-Meier curve
that treats censoring as independent then reads too high. If the probability that each subject is
still uncensored (the censoring survival `G`) is known, can inverse-`G` weighting recover the
survival curve?

The data are simulated: a binary risk marker `z` (half the subjects) scales the event hazard by
exp(1.6 z), treatment multiplies it by 0.6, and censoring has rate 0.3 for `z = 1` and 0.01 for
`z = 0`, with everyone administratively censored at tau = 10. Because the simulation draws
censoring from those rates, `G` is exact here: `G_i(t) = exp(-rate_i t)`. The truth is closed-form
(the average over `z` of an exponential survival curve), so every estimate is checked against it.

The example does four things: estimate survival and RMST with weights, show the naive
independent-censoring curve (the same estimator with `G = 1`) is biased, estimate a cause-specific
cumulative incidence with a competing event, and show the refusal of a `G` below the positivity
floor. In real data `G` must be fitted and checked by you; here it is supplied and never fitted
or verified, the results carry no interval, and nothing is claimed about delayed entry.

Run: `python examples/python/survival_ipcw.py`.
"""

from __future__ import annotations

# %%
import antecedent as ant
import numpy as np
from antecedent.errors import CausalUnsupportedError
from antecedent.observation import IndependentGiven
from antecedent.outcomes import require_success
from antecedent.survival import (
    CompetingRisksOutcome,
    KnownCensoringSurvival,
    SurvivalOutcome,
)

rng = np.random.default_rng(20261106)
TAU = 10.0
BASE_HAZARD, RISK_LOG_HR, TREATMENT_HR = 0.06, 1.6, 0.6
COMPETING_HAZARD = 0.04
CENSOR_RATE = {0: 0.01, 1: 0.3}
MILD_CENSOR_RATE = {0: 0.01, 1: 0.12}


def hazard(z, treated):
    return BASE_HAZARD * np.exp(RISK_LOG_HR * z) * np.where(treated, TREATMENT_HR, 1.0)


def true_survival(t: float, treated: bool) -> float:
    """Marginal survival at t: the average over the risk marker of exp(-h t)."""
    return float(np.mean([np.exp(-hazard(z, treated) * t) for z in (0, 1)]))


def true_rmst(treated: bool) -> float:
    rates = [hazard(z, treated) for z in (0, 1)]
    return float(np.mean([(1 - np.exp(-h * TAU)) / h for h in rates]))


def true_incidence(treated: bool) -> float:
    """Cause-1 cumulative incidence at tau with a competing cause at a constant hazard."""
    out = []
    for z in (0, 1):
        h1 = hazard(z, treated)
        total = h1 + COMPETING_HAZARD
        out.append(h1 / total * (1 - np.exp(-total * TAU)))
    return float(np.mean(out))


def simulate(n: int, competing: bool = False, rates=CENSOR_RATE) -> dict[str, np.ndarray]:
    z = (rng.random(n) < 0.5).astype(int)
    treated = rng.random(n) < 0.5
    t1 = rng.exponential(1.0 / hazard(z, treated))
    rate = np.where(z == 1, rates[1], rates[0])
    censor = rng.exponential(1.0 / rate)
    if competing:
        t2 = rng.exponential(1.0 / COMPETING_HAZARD, size=n)
        failure = np.minimum(t1, t2)
        cause = np.where(t1 <= t2, 1, 2)
    else:
        failure, cause = t1, np.ones(n, dtype=int)
    duration = np.minimum.reduce([failure, censor, np.full(n, TAU)])
    observed = failure <= np.minimum(censor, TAU)
    return {
        "duration": duration,
        "event": observed.astype(float),
        "cause": np.where(observed, cause, 0),
        "treated": treated.astype(float),
        "z": z,
        "rate": rate,
    }


def censoring_survival(data: dict[str, np.ndarray], times: np.ndarray) -> np.ndarray:
    """The exact subject-specific G(t) of the simulation, one row per subject."""
    return np.exp(-data["rate"][:, None] * times[None, :])


def with_censoring_columns(data: dict[str, np.ndarray], times: np.ndarray, survival=None):
    """The data table with one censoring-survival column per grid time, and the matching spec."""
    g = censoring_survival(data, times) if survival is None else survival
    columns = tuple(f"g{j}" for j in range(len(times)))
    table = {name: values for name, values in data.items() if name != "rate"}
    table.update({column: g[:, j] for j, column in enumerate(columns)})
    return table, KnownCensoringSurvival(tuple(float(t) for t in times), columns)


def grid(data: dict[str, np.ndarray]) -> np.ndarray:
    """Strictly increasing from zero, containing every observed duration."""
    return np.unique(np.concatenate([[0.0], data["duration"]]))


# %% [markdown]
# ## Simulate the study
#
# 2,500 subjects, individually randomized. The risk marker is not a confounder (treatment is
# randomized); it matters only because it drives censoring.

# %%
data = simulate(2500)
times = grid(data)
censored_share = {z: 1 - data["event"][data["z"] == z].mean() for z in (0, 1)}
print(f"{len(times)} grid times; share not observed to fail: {censored_share}")

def survival_query(known):
    return SurvivalOutcome(
        "duration",
        "event",
        "treated",
        TAU,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=known,
    )


# %% [markdown]
# ## Weight by the censoring survival
#
# Each subject's row of `G` gives the probability they were still uncensored at every grid time.
# The weighted Kaplan-Meier curve and RMST are compared with the closed-form truth at the grid time
# nearest 6.

# %%
table, known = with_censoring_columns(data, times)
weighted_outcome = ant.analyze(table, query=survival_query(known), refute="none")
weighted = require_success(weighted_outcome).survival
k = int(np.argmin(np.abs(np.array(weighted.times) - 6.0)))
t_star = weighted.times[k]
truth_c, truth_t = true_survival(t_star, False), true_survival(t_star, True)
truth_rmst_diff = true_rmst(True) - true_rmst(False)
print(f"survival at t={t_star:.2f}:")
print(f"  control {weighted.control_survival[k]:.3f} (truth {truth_c:.3f})")
print(f"  treated {weighted.treated_survival[k]:.3f} (truth {truth_t:.3f})")
print(f"RMST difference {weighted.rmst_difference:.3f} (truth {truth_rmst_diff:.3f})")
print("minimum G supplied:", round(float(censoring_survival(data, times).min()), 3))
print("provenance:", weighted.censoring_survival_provenance)
print("uncertainty:", weighted.uncertainty, "| support:", weighted.support_status)
print("Measurement:", weighted_outcome.measurement)

assert abs(weighted.control_survival[k] - truth_c) < 0.07
assert abs(weighted.treated_survival[k] - truth_t) < 0.07
assert abs(weighted.rmst_difference - truth_rmst_diff) < 0.7
assert weighted.uncertainty == "point_only_no_interval"

# %% [markdown]
# ## The independent-censoring curve is biased
#
# The same estimator with `G = 1` for everyone is the ordinary Kaplan-Meier curve. High-risk
# subjects leave the risk set faster, so the survivors that remain are low-risk and the curve
# reads high.

# %%
naive_table, naive_known = with_censoring_columns(
    data, times, np.ones((len(data["duration"]), len(times)))
)
naive = require_success(
    ant.analyze(naive_table, query=survival_query(naive_known), refute="none")
).survival
truth_control = true_survival(t_star, False)
naive_error = naive.control_survival[k] - truth_control
weighted_error = weighted.control_survival[k] - truth_control
print(f"control survival error at t={t_star:.2f}:")
print(f"  naive {naive_error:+.3f}, IPCW {weighted_error:+.3f}")
assert naive_error > 0.06
assert abs(weighted_error) < 0.6 * naive_error

# %% [markdown]
# ## Cumulative incidence with a competing event
#
# A second cause removes subjects at a constant hazard of 0.04 and is not treated as censoring. The
# cause-specific incidence of cause 1 at tau is compared with its closed form. Censoring here is
# milder (rate 0.12 for `z = 1`) so the weights stay small and the estimate is tight.

# %%
cdata = simulate(3500, competing=True, rates=MILD_CENSOR_RATE)
ctimes = grid(cdata)
ctable, cknown = with_censoring_columns(cdata, ctimes)
cif_outcome = ant.analyze(
    ctable,
    query=CompetingRisksOutcome(
        "duration",
        "cause",
        "treated",
        target_cause=1,
        tau=TAU,
        randomized=True,
        observation_assumption=IndependentGiven(()),
        known_censoring=cknown,
    ),
    refute="none",
)
cif = require_success(cif_outcome).survival
truth_difference = true_incidence(True) - true_incidence(False)
truth_ctl, truth_trt = true_incidence(False), true_incidence(True)
print(f"incidence at tau: control {cif.control_incidence[-1]:.3f} (truth {truth_ctl:.3f})")
print(f"                  treated {cif.treated_incidence[-1]:.3f} (truth {truth_trt:.3f})")
print(f"incidence difference {cif.incidence_difference:.3f} (truth {truth_difference:.3f})")
assert abs(cif.control_incidence[-1] - truth_ctl) < 0.04
assert abs(cif.treated_incidence[-1] - truth_trt) < 0.04
assert abs(cif.incidence_difference - truth_difference) < 0.05
print("Measurement:", cif_outcome.measurement)

# %% [markdown]
# ## A `G` below the positivity floor is refused
#
# If a subject's supplied probability of remaining uncensored is almost zero, its weight would
# dominate the curve. The compiled study refuses it rather than returning a number.

# %%
bad = censoring_survival(data, times)
bad[0, len(times) // 2 :] = 0.001
bad_table, bad_known = with_censoring_columns(data, times, bad)
try:
    require_success(ant.analyze(bad_table, query=survival_query(bad_known), refute="none"))
except CausalUnsupportedError as refusal:
    code = getattr(refusal, "reason_code", None)
    label = type(refusal).__name__ + (f" [{code}]" if code else "")
    print(f"refused: {label}: {str(refusal).splitlines()[0]}")
    assert "positivity" in str(refusal)
else:
    raise AssertionError("a G below the floor should be refused")
