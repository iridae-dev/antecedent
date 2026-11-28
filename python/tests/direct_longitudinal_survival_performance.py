"""Synthetic known-truth assays for direct longitudinal and IPCW point results."""

from random import Random

from antecedent import regimes, survival


def _plan(field, sizes, tolerance, seed, trial):
    return {
        "field": [field],
        "criterion": "absolute_error",
        "tolerance": tolerance,
        "minimum_success": 0.9,
        "sizes": sizes,
        "replicates": 400,
        "seed": seed,
        "trial": trial,
    }


def test_regime_ipw_performance():
    return _plan("value", [32, 64, 128], 0.25, 562130, regime_ipw_trial)


def test_regime_gformula_performance():
    return _plan("value", [32, 64, 128], 0.20, 562297, regime_gformula_trial)


def test_regime_sequential_dr_performance():
    return _plan("value", [32, 64, 128], 0.25, 562397, regime_dr_trial)


def test_ipcw_rmst_performance():
    return _plan("rmst_difference", [128, 256, 512], 0.20, 521995, ipcw_rmst_trial)


def test_ipcw_incidence_performance():
    return _plan("incidence_difference", [128, 256, 512], 0.20, 522043, ipcw_incidence_trial)


def _treatment_paths(size, rng):
    paths = [(False, False), (False, True), (True, False), (True, True)] * (size // 4)
    rng.shuffle(paths)
    return paths


def _terminal_rewards(paths, rng):
    return [2.0 + 0.7 * first - 0.5 * second + rng.gauss(0, 0.25) for first, second in paths]


def regime_ipw_trial(size, seed):
    rng = Random(seed)
    paths = _treatment_paths(size, rng)
    outcomes = _terminal_rewards(paths, rng)
    result = regimes.evaluate_regime_value(outcomes, paths, (False, False), [(0.5, 0.5)] * size)
    # Under the all-zero regime both treatment terms vanish and Gaussian noise has mean zero.
    return result, 2.0


def regime_gformula_trial(size, seed):
    rng = Random(seed)
    paths = _treatment_paths(size, rng)
    covariates = [rng.gauss(0, 0.4) for _ in paths]
    conditional_means = [(1 + 0.5 * value, 1 + 0.7 * value) for value in covariates]
    result = regimes.evaluate_sequential_gformula(
        conditional_means,
        paths,
        (False, False),
        [(0.5, 0.5)] * size,
        subject_ids=[f"s{i}" for i in range(size)],
        fold_ids=[i % 2 for i in range(size)],
    )
    # The conditional reward models are oracle predictions, and the covariate is centered.
    return result, 2.0


def regime_dr_trial(size, seed):
    rng = Random(seed)
    paths = _treatment_paths(size, rng)
    outcomes = _terminal_rewards(paths, rng)
    folds = [i % 2 for i in range(size)]
    result = regimes.evaluate_sequential_doubly_robust(
        outcomes,
        [True] * size,
        [(True, True)] * size,
        paths,
        (False, False),
        [(2.0, 2.0)] * size,
        [(0.5, 0.5)] * size,
        subject_ids=[f"s{i}" for i in range(size)],
        fold_ids=folds,
        prediction_fold_ids=folds,
    )
    return result, 2.0


def _survival_data(size, seed, risk, competing):
    rng = Random(seed)
    duration, cause, treated = [], [], []
    for i in range(size):
        arm = i >= size // 2
        failure = rng.random()
        primary = risk[arm]
        if rng.random() < 0.2:
            time, event = 1.0, 0
        elif failure < primary:
            time, event = 2.0, 1
        elif failure < primary + competing:
            time, event = 2.0, 2
        else:
            time, event = 3.0, 0
        duration.append(time)
        cause.append(event)
        treated.append(arm)
    return {"duration": duration, "cause": cause, "treated": treated}


def ipcw_rmst_trial(size, seed):
    risk = (0.25, 0.50)
    data = _survival_data(size, seed, risk, 0)
    query = survival.SurvivalOutcome("duration", "cause", "treated", 3, randomized=True)
    result = survival.estimate_survival_ipcw(
        data,
        query,
        times=[0.0, 1.0, 2.0, 3.0],
        censoring_survival=[(1.0, 1.0, 0.8, 0.8)] * size,
    )
    # Everyone survives to time 2; each arm contributes its survival probability through time 3.
    return result, risk[0] - risk[1]


def ipcw_incidence_trial(size, seed):
    risk = (0.20, 0.40)
    data = _survival_data(size, seed, risk, 0.20)
    query = survival.CompetingRisksOutcome(
        "duration", "cause", "treated", target_cause=1, tau=3, randomized=True
    )
    result = survival.estimate_cumulative_incidence_ipcw(
        data,
        query,
        times=[0.0, 1.0, 2.0, 3.0],
        censoring_survival=[(1.0, 1.0, 0.8, 0.8)] * size,
    )
    # All first events occur at time 2, so incidence at time 3 equals the primary-event risk.
    return result, risk[1] - risk[0]
