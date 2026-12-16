"""Reselect the graph for each completed table. Include python/tests on PYTHONPATH."""

import hashlib
import json
import sys
from dataclasses import asdict
from statistics import median
from time import perf_counter_ns

import numpy as np
from antecedent import Execution, missing
from test_missing_imputation import _selection_data


def signature(result):
    return json.dumps(asdict(result), sort_keys=True, allow_nan=False).encode()


operation = missing.multiple_imputation_with_graph_selection
for rows in (500, 2000):
    data = _selection_data(rows, 3)
    data["t"][::10] = np.nan
    options = {
        "treatment": "t",
        "outcome": "y",
        "imputations": 4,
        "iterations": 3,
        "domains": (("t", "binary"),),
        "n_draws": 200,
        "execution": Execution(seed=2, threads=1),
    }
    expected = signature(operation(data, **options))
    if "--signatures" in sys.argv:
        print(rows, hashlib.sha256(expected).hexdigest())
        continue
    setup = []
    for _ in range(9):
        start = perf_counter_ns()
        study = missing.prepare(operation, data, **options)
        setup.append((perf_counter_ns() - start) / 1000)
        del study
    study = missing.prepare(operation, data, **options)
    pairs = [[], []]
    for i in range(16):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            result = study.run() if j else operation(data, **options)
            pairs[j].append((perf_counter_ns() - start) / 1000)
            assert signature(result) == expected
            del result
    a, b = map(median, pairs)
    print(f"| {rows} | {median(setup):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |")
