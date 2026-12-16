"""Compile scientific declarations at the public boundary."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import wraps
from typing import TYPE_CHECKING, Any

from .errors import CausalTypeError
from .prepared import prepare as _study

if TYPE_CHECKING:
    from .decision import Contract
    from .joint_distribution import ScientificQuantity
    from .law_plan import LawPlan
    from .nowcast import NowcastDeclaration, ReconciliationPlan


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


@dataclass(frozen=True, slots=True, eq=False)
class Forecast:
    """Produce a predictive law from a nowcast declaration."""

    declaration: NowcastDeclaration
    name: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Reconcile:
    """Constrain a prediction using a declared aggregation structure."""

    source: Forecast | Reconcile
    plan: ReconciliationPlan
    name: str | None = None


@dataclass(frozen=True, slots=True, eq=False)
class Decide:
    """Evaluate a contract against ordered laws and explicit regime assumptions."""

    inputs: Sequence[Forecast | Reconcile]
    contract: Contract
    laws: Sequence[Sequence[ScientificQuantity]]
    assumed_regimes: Sequence[Sequence[str]] | None = None
    draws: int = 256
    seed: int = 0
    name: str | None = None


def _law_plan(output: Forecast | Reconcile | Decide) -> LawPlan:
    from .law_plan import DecideNode, LawPlan, NowcastNode, ReconcileNode

    nodes: list[NowcastNode | ReconcileNode | DecideNode] = []
    names: dict[Forecast | Reconcile, str] = {}
    active: set[Reconcile] = set()

    def visit(source: Forecast | Reconcile) -> str:
        if not isinstance(source, (Forecast, Reconcile)):
            raise CausalTypeError("expected a predictive law from Forecast or Reconcile")
        if source in names:
            return names[source]
        if isinstance(source, Forecast):
            name = source.name if source.name is not None else f"forecast_{len(nodes)}"
            nodes.append(NowcastNode(name, source.declaration))
        else:
            if source in active:
                raise CausalTypeError("cycle in reconciliation inputs")
            active.add(source)
            parent = visit(source.source)
            active.remove(source)
            name = source.name if source.name is not None else f"reconcile_{len(nodes)}"
            nodes.append(ReconcileNode(name, parent, source.plan))
        names[source] = name
        return name

    if isinstance(output, Decide):
        inputs = [visit(source) for source in output.inputs]
        name = output.name if output.name is not None else f"decide_{len(nodes)}"
        nodes.append(
            DecideNode(
                name,
                inputs,
                output.contract,
                output.laws,
                output.assumed_regimes,
                output.draws,
                output.seed,
            )
        )
    else:
        name = visit(output)
    return LawPlan(nodes, output=name)


@wraps(_study)
def prepare(*args: Any, **kwargs: Any) -> Any:
    if len(args) == 1 and "query" not in kwargs:
        declaration = args[0]
        if isinstance(declaration, (Forecast, Reconcile, Decide)):
            return _law_plan(declaration).prepare(**kwargs)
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
