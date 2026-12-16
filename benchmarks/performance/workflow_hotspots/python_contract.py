"""Use the prepared response fixture with python/tests on PYTHONPATH."""

import json
from statistics import median
from time import perf_counter_ns

from antecedent.outcomes import require_success
from test_decision_compile import _dose_table, _hand_dose_contract, _prepared

for rows in (240, 10000):
    study = _prepared(_dose_table(rows=rows))
    contract = _hand_dose_contract()
    plan = contract.prepare(study)
    expected = json.dumps(require_success(plan.execute())._body, sort_keys=True)
    samples = [[], [], []]
    for i in range(24):
        for offset in range(3):
            case = (i + offset) % 3
            start = perf_counter_ns()
            if case == 0:
                current = require_success(contract.compile(study))
                result = require_success(current.execute())
            elif case == 1:
                result = require_success(plan.execute())
            else:
                result = require_success(plan.run())
            samples[case].append((perf_counter_ns() - start) / 1000)
            assert json.dumps(result._body, sort_keys=True) == expected
            del result
            if case == 0:
                del current
    print(rows, *map(median, samples))
