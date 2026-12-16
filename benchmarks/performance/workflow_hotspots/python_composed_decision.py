"""Measure root decision compilation and reuse with python/tests on PYTHONPATH."""

import json
from statistics import median
from timeit import repeat

import antecedent as ant
from antecedent.outcomes import require_success
from test_decision_compile import (
    DOSES,
    _dose_contract,
    _dose_table,
    _prepared,
    _priced_contract,
    _priced_value,
)

for rows in (240, 10000):
    data = _dose_table(rows=rows)
    estimate = ant.Estimate(
        data,
        ant.ResponseCurve("t", "y", grid=DOSES),
        graph=[("t", "y")],
        refute="none",
        inference=ant.Bayesian(backend="conjugate", n_draws=64),
        execution=ant.Execution(seed=11),
    )
    for contract in (_dose_contract(), _priced_contract(_priced_value())):
        request = ant.Decide(estimate, contract)
        prepared = ant.prepare(request)
        reference = contract.prepare(_prepared(data))
        assert reference.inspect() == prepared.inspect()
        expected = json.dumps(
            require_success(reference.execute())._body, sort_keys=True
        )
        for _ in range(2):
            assert (
                json.dumps(require_success(prepared.run())._body, sort_keys=True)
                == expected
            )
        operations = (
            lambda request=request: ant.prepare(request),
            lambda request=request: require_success(ant.prepare(request).run()),
            lambda prepared=prepared: require_success(prepared.run()),
        )
        times = [median(repeat(op, number=5, repeat=7)) * 200000 for op in operations]
        print(
            rows,
            prepared.form,
            *(round(t, 1) for t in times),
            round(times[1] / times[2], 2),
        )
