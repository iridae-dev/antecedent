"""Compile scientific declarations at the public boundary."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from types import MappingProxyType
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


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Estimate:
    """Declare a causal estimate using an explicit graph and question."""

    data: Any
    query: Any
    graph: Any
    options: Mapping[str, Any]

    def __init__(self, data: Any, query: Any, graph: Any = None, **options: Any) -> None:
        object.__setattr__(self, "data", data)
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "graph", graph)
        object.__setattr__(self, "options", MappingProxyType(options))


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
    """Score a contract against estimates, supplied evidence or declared predictive laws."""

    inputs: Any
    contract: Contract
    laws: Sequence[Sequence[ScientificQuantity]] | None = None
    assumed_regimes: Sequence[Sequence[str]] | None = None
    draws: int | None = None
    seed: int | None = None
    name: str | None = None
    shared: Mapping[tuple[int, int], Any] | None = None
    refits: int | None = None
    sampling: str | None = None


def _prepare_decision(request: Decide, *, execution: Any = None) -> Any:
    from .decision import Contract

    if not isinstance(request.contract, Contract):
        raise CausalTypeError("Decide requires a decision Contract")
    source = request.inputs
    sequence = isinstance(source, (list, tuple))
    items = source if sequence else (source,)
    if any(isinstance(item, (Forecast, Reconcile)) for item in items):
        if request.shared is not None or request.refits is not None or request.sampling is not None:
            raise CausalTypeError("study sampling options cannot bind predictive laws")
        return _law_plan(request).prepare(execution=execution)
    if request.laws is not None or request.assumed_regimes is not None or request.name is not None:
        raise CausalTypeError("laws, assumed_regimes and node names require predictive inputs")

    # Preserve repeated references for evidence checks. Never fit a child here.
    bound: dict[Estimate, Any] = {}

    def bind(item: Any) -> Any:
        if isinstance(item, Discover):
            raise CausalTypeError("discovery requires graph review before estimation")
        if not isinstance(item, Estimate):
            return item
        if item not in bound:
            options = {} if execution is None else {"execution": execution}
            bound[item] = prepare(item, **options)
        return bound[item]

    if any(isinstance(item, (Estimate, Discover)) for item in items):
        source = [bind(item) for item in items] if sequence else bind(source)
    return request.contract.prepare(
        source,
        execution=execution,
        draws=request.draws,
        seed=request.seed,
        shared=request.shared,
        refits=request.refits,
        sampling=request.sampling,
    )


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
        if output.laws is None:
            raise CausalTypeError("predictive decisions require explicit quantity bindings in laws")
        sources = output.inputs
        if isinstance(sources, (Forecast, Reconcile)):
            sources = (sources,)
        inputs = [visit(source) for source in sources]
        name = output.name if output.name is not None else f"decide_{len(nodes)}"
        nodes.append(
            DecideNode(
                name,
                inputs,
                output.contract,
                output.laws,
                output.assumed_regimes,
                256 if output.draws is None else output.draws,
                0 if output.seed is None else output.seed,
            )
        )
    else:
        name = visit(output)
    return LawPlan(nodes, output=name)


@wraps(_study)
def prepare(*args: Any, **kwargs: Any) -> Any:
    """Prepare a declaration, or a data set with a graph and a query, for analysis."""
    if len(args) == 1 and "query" not in kwargs:
        declaration = args[0]
        if isinstance(declaration, Decide):
            return _prepare_decision(declaration, **kwargs)
        if isinstance(declaration, (Forecast, Reconcile)):
            return _law_plan(declaration).prepare(**kwargs)
        if isinstance(declaration, Discover):
            from . import discovery

            return discovery.prepare(declaration.data, method=declaration.method, **kwargs)
        if isinstance(declaration, Estimate):
            return _study(
                declaration.data,
                graph=declaration.graph,
                query=declaration.query,
                **declaration.options,
                **kwargs,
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
