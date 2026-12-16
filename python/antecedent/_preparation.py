"""Compile scientific declarations at the public boundary."""

from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from typing import Any

from .prepared import prepare as _study


@dataclass(frozen=True, slots=True, eq=False)
class Discover:
    """Declare a structure search. Preparation snapshots the observations."""

    data: Any
    method: Any


@dataclass(frozen=True, slots=True, eq=False)
class Estimate:
    """Declare a causal estimate using an explicit graph and question."""

    data: Any
    query: Any
    graph: Any


@wraps(_study)
def prepare(*args: Any, **kwargs: Any) -> Any:
    if len(args) == 1 and "query" not in kwargs:
        declaration = args[0]
        if isinstance(declaration, Discover):
            from . import discovery

            return discovery.prepare(declaration.data, method=declaration.method, **kwargs)
        if isinstance(declaration, Estimate):
            return _study(
                declaration.data, graph=declaration.graph, query=declaration.query, **kwargs
            )
        if type(declaration).__module__ == "antecedent.nowcast":
            from . import nowcast

            if isinstance(declaration, nowcast.NowcastDeclaration):
                return nowcast.prepare(declaration, **kwargs)
        if type(declaration).__module__ == "antecedent.law_plan":
            from .law_plan import LawPlan

            if isinstance(declaration, LawPlan):
                return declaration.prepare(**kwargs)
    return _study(*args, **kwargs)


prepare.__doc__ = """Compile a declaration for repeated execution with plan.run().

Use prepare(Discover(data, method=method)) for a structure search or
prepare(Estimate(data, query=question, graph=graph)) for causal estimation.
A discovery result still requires review before use in estimation.
The original prepare(data, query=question, ...) form remains available.

Estimation arguments
--------------------
""" + (_study.__doc__ or "")
