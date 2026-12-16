"""Joint-law propagation, with python/tests on PYTHONPATH. --baseline for prior bindings."""

import hashlib
import json
import sys
from functools import partial
from statistics import median
from timeit import repeat

from antecedent import joint_law_propagation as jl
from antecedent.outcomes import require_success
from test_joint_law_propagation import _artifact, _draws, _gaussian_pair
from test_prepared_joint_law import cases


def measure(call):
    return round(median(repeat(call, repeat=7, number=7)) * 1e6 / 7, 2)


def signature(call):
    return hashlib.sha256(bytes(require_success(call()).export())).hexdigest()


def bench(name, operation, args, kwargs):
    direct = partial(operation, *args, **kwargs)
    expected = signature(direct)
    row = [name, expected, measure(direct)]
    if "--baseline" not in sys.argv:
        bind = partial(jl.prepare, operation, *args, **kwargs)
        plan = bind()
        assert signature(plan.run) == signature(plan.run) == expected
        row.extend([measure(bind), measure(plan.run)])
    print(json.dumps(row))


for operation, args, kwargs in cases():
    bench(operation.__name__, operation, args, kwargs)
for rows in (1000, 10000):
    x, y, *_ = _gaussian_pair(rows, 923)
    dx, dy = _draws(_artifact("joint-benchmark", x, y))
    bench(f"product-{rows}", jl.aligned_functional, ("product", dx, dy, "product"), {})
