"""Fresh and retained graph selection under declared bounded support."""

from statistics import median
from time import perf_counter_ns

from antecedent import Execution, missing

for repeats in (1, 10):
    data = {
        "t": [0, 1] * (6 * repeats),
        "y": [0.2, 1.3, -0.1, 0.8, 0.3, 1.0, None, 1.4, -0.3, 0.9, 0.1, 1.1] * repeats,
    }
    options = {
        "treatment": "t",
        "outcome": "y",
        "graph_support": "treatment_root_direct_effect",
        "domains": {"t": "binary", "y": "continuous"},
        "imputations": 2,
        "iterations": 2,
        "n_draws": 100,
        "execution": Execution(seed=14, threads=1),
    }
    study = missing.prepare(data, **options)
    reference = missing.PreparedGraphImputation(data, **options)
    expected = reference.execute()
    artifact = reference.export()
    pairs = [[], []]
    for i in range(16):
        for j in (i % 2, 1 - i % 2):
            start = perf_counter_ns()
            current = study if j else missing.PreparedGraphImputation(data, **options)
            result = current.run() if j else current.execute()
            pairs[j].append((perf_counter_ns() - start) / 1000)
            assert result == expected and current.export() == artifact
            del current, result
    a, b = map(median, pairs)
    print(len(data["t"]), a, b, a / b)
