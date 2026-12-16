"""The direct discovery validators warn, and the compiled ``DiscoveryValidation`` check reproduces
them number for number on the same data, parameters and execution seed."""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import Execution, validation
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.discovery_validation import validate_discovery


def _series(n: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.empty(n)
    y[0] = rng.normal()
    for t in range(1, n):
        y[t] = 0.8 * x[t - 1] + 0.2 * rng.normal()
    return {"x": x, "y": y}


DATA = _series(160, 5)


def _execution() -> Execution:
    return Execution(seed=7)


def _same(direct: dict, compiled: dict, check: str) -> None:
    for key, value in direct.items():
        assert compiled[key] == value, key
    assert compiled["check"] == check
    assert compiled["route"] == "DiscoveryValidation"
    assert len(compiled["program"]) == 64


_ENVIRONMENTS = [_series(120, seed) for seed in (11, 12, 13)]
_LONG = _series(240, 17)
_REGIMES = [0] * 120 + [1] * 120

# (deprecated validator, its positional args and kwargs, check kind, compiled data and kwargs)
_DEPRECATED_PARITY = {
    "block_bootstrap": (
        "validate_pcmci_block_bootstrap",
        (DATA,),
        {"alpha": 0.1, "replicates": 6, "block_size": 15},
        DATA,
        {"alpha": 0.1, "replicates": 6, "block_size": 15},
    ),
    "false_positive_permute": (
        "validate_pcmci_false_positive",
        (DATA,),
        {"transform": "permute", "replicates": 5},
        DATA,
        {"transform": "permute", "replicates": 5},
    ),
    "false_positive_phase": (
        "validate_pcmci_false_positive",
        (DATA,),
        {"transform": "phase", "replicates": 5},
        DATA,
        {"transform": "phase", "replicates": 5},
    ),
    "alpha": (
        "validate_pcmci_alpha_sensitivity",
        (DATA, [0.01, 0.1]),
        {},
        DATA,
        {"alphas": [0.01, 0.1]},
    ),
    "lag_window": (
        "validate_pcmci_lag_sensitivity",
        (DATA, [1, 2]),
        {"alpha": 0.1},
        DATA,
        {"max_lags": [1, 2], "alpha": 0.1},
    ),
    "ci_test": (
        "validate_pcmci_ci_sensitivity",
        (DATA, ["parcorr", "robust_parcorr"]),
        {},
        DATA,
        {"ci_names": ["parcorr", "robust_parcorr"]},
    ),
    "orientation": (
        "validate_pcmci_plus_orientation",
        (DATA,),
        {"replicates": 5, "block_size": 15},
        DATA,
        {"replicates": 5, "block_size": 15},
    ),
    "synthetic_null": (
        "validate_synthetic_null_calibration",
        (),
        {"alpha": 0.1, "n_sim": 4, "n_obs": 60, "n_vars": 2},
        DATA,
        {"alpha": 0.1, "n_sim": 4, "n_obs": 60, "n_vars": 2},
    ),
    "environment_holdout": (
        "validate_environment_holdout",
        (_ENVIRONMENTS,),
        {"n_discovery": 2},
        _ENVIRONMENTS,
        {"n_discovery": 2},
    ),
    "regime_stability": (
        "validate_regime_stability",
        (_LONG, _REGIMES),
        {"replicates": 4, "block_size": 20},
        _LONG,
        {"regimes": _REGIMES, "replicates": 4, "block_size": 20},
    ),
}


@pytest.mark.parametrize("case", list(_DEPRECATED_PARITY), ids=list(_DEPRECATED_PARITY))
def test_each_deprecated_validator_warns_and_the_compiled_check_matches(case):
    function, args, kwargs, data, compiled_kwargs = _DEPRECATED_PARITY[case]
    kind = "false_positive" if case.startswith("false_positive") else case
    with pytest.warns(AntecedentDeprecationWarning, match=function):
        direct = getattr(validation, function)(*args, **kwargs, execution=_execution())
    compiled = validate_discovery(data, kind, **compiled_kwargs, execution=_execution())
    _same(direct, compiled, kind)


def test_a_grid_check_without_its_grid_is_refused():
    with pytest.raises(ValueError, match="needs alphas"):
        validate_discovery(DATA, "alpha", execution=_execution())


def _bits(value):
    import struct

    if isinstance(value, float):
        return struct.pack("!d", value)
    if isinstance(value, dict):
        return {key: _bits(v) for key, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_bits(v) for v in value)
    return value


@pytest.mark.parametrize("case", list(_DEPRECATED_PARITY))
def test_retained_validation_recomputes_each_report(case):
    from copy import deepcopy

    from antecedent.discovery_validation import prepare

    _, _, _, data, options = _DEPRECATED_PARITY[case]
    kind = "false_positive" if case.startswith("false_positive") else case
    snapshot = deepcopy(data)
    study = prepare(snapshot, kind, execution=_execution(), **options)
    for table in snapshot if isinstance(snapshot, list) else [snapshot]:
        for column in table.values():
            column[:] = 0
    for policy in (_execution(), Execution(seed=91, threads=1)):
        expected = validate_discovery(data, kind, execution=policy, **options)
        assert _bits(study.run(execution=policy)) == _bits(expected)


def test_validation_rechecks_replicate_admission():
    from antecedent.discovery_validation import prepare
    from antecedent.errors import CausalResourceError

    plan = prepare(DATA, "block_bootstrap", replicates=6, block_size=15)
    with pytest.raises(CausalResourceError, match="replicates"):
        plan.run(execution=Execution(fit_work_limit=4))
    assert plan.run()["check"] == "block_bootstrap"
