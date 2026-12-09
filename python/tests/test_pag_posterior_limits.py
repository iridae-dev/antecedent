"""PAG posterior sampling is bounded by the execution's fit work limit."""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import Execution
from antecedent.discovery import PagMcmc
from antecedent.errors import CausalResourceError


def test_pag_mcmc_work_comes_from_the_execution_not_a_fixed_budget() -> None:
    rng = np.random.default_rng(5)
    a = rng.normal(size=400)
    data = {name: a + rng.normal(size=400) for name in "abcde"}
    with pytest.raises(CausalResourceError):
        PagMcmc(n_chains=2, n_warmup=50, n_draws=100).run(
            data, execution=Execution(seed=1, threads=1, fit_work_limit=1_000)
        )
