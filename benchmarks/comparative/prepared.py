"""Timing boundaries for retained studies and stateful third-party estimators."""

import time
from collections.abc import Callable
from dataclasses import dataclass

import antecedent as ant
from antecedent.outcomes import require_success


@dataclass
class Fresh:
    """Construct an unfitted external model before each timed fit to avoid cached results."""

    prepare: Callable[[], Callable[[], object]]


class Bound:
    """Time one binding separately and run the checked operation every round."""

    def __init__(self, fresh, bind, execute):
        self.fresh = fresh
        self.execute = execute
        start = time.perf_counter_ns()
        self.plan = bind()
        self.setup_ms = {"declaration": (time.perf_counter_ns() - start) / 1e6}

    def __call__(self):
        return self.execute(self.plan)


def search(columns, method, seed):
    data = dict(zip("abc", columns, strict=True))
    execution = ant.Execution(seed=seed, threads=1)
    return Bound(
        lambda: method.run(data, execution=execution),
        lambda: ant.discovery.prepare(data, method=method, execution=execution),
        lambda plan: plan.run(),
    )


class Retained:
    """Keep the executed branch so deferred materialization is paid once."""

    def __init__(self, field, data, **kwargs):
        self.field = field
        self.data = data
        self.kwargs = kwargs
        start = time.perf_counter_ns()
        declaration = ant.prepare(data, **kwargs)
        declared = time.perf_counter_ns()
        first = ant.estimate(declaration)
        require_success(first)
        self.study = first.study
        materialized = time.perf_counter_ns()
        self.setup_ms = {
            "declaration": (declared - start) / 1e6,
            "first_execution": (materialized - declared) / 1e6,
        }

    def fresh(self):
        declaration = ant.prepare(self.data, **self.kwargs)
        return getattr(require_success(ant.estimate(declaration)), self.field)

    def __call__(self):
        return getattr(require_success(ant.estimate(self.study)), self.field)


def python_path(case):
    if case in {"adjustment", "mediation", "survival", "aipw"}:
        return "retained study"
    if case in {"intervention", "counterfactual"}:
        return "fitted model"
    if case in {"pc", "fci", "ges", "pcmci", "lingam"}:
        return "fresh search"
    if case == "forecast":
        return "nowcast artifact"
    return "operation"
