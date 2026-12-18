"""Compile scientific declarations at the public boundary."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Callable, Mapping, Sequence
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


class _FamilyMeta(type):
    """Expose the retained family's own signature as the declaration's signature."""

    @property
    def __signature__(cls) -> inspect.Signature | None:  # type: ignore[override]
        target = getattr(cls, "_target", None)
        return None if target is None else cls._declared_signature()


class _Family(metaclass=_FamilyMeta):
    """A single-operation declaration prepared by the family's retained program.

    The arguments are exactly those of the family's own ``prepare`` function, except the
    execution policy, which is given to ``ant.prepare``. Preparation calls that function, so the
    prepared handle, its result, its refusals and its repeated runs are the family's own.
    """

    __slots__ = ("args", "options")
    _target: tuple[str, str]
    args: tuple[Any, ...]
    options: Mapping[str, Any]

    def __init__(self, *args: Any, **options: Any) -> None:
        type(self)._declared_signature().bind(*args, **options)
        object.__setattr__(self, "args", args)
        object.__setattr__(self, "options", MappingProxyType(options))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    @classmethod
    def _resolve(cls) -> Callable[..., Any]:
        module, function = cls._target
        resolved: Callable[..., Any] = getattr(
            importlib.import_module(f"antecedent.{module}"), function
        )
        return resolved

    @classmethod
    def _declared_signature(cls) -> inspect.Signature:
        signature = inspect.signature(cls._resolve())
        return signature.replace(
            parameters=[p for p in signature.parameters.values() if p.name != "execution"]
        )

    def _prepare(self, **kwargs: Any) -> Any:
        return type(self)._resolve()(*self.args, **self.options, **kwargs)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(...)"


class CompareLevels(_Family):
    """Declare a categorical-treatment comparison (``categorical_treatment.prepare``)."""

    _target = ("categorical_treatment", "prepare")


class JointTreatments(_Family):
    """Declare a joint vector-treatment estimate (``vector_treatment.prepare``)."""

    _target = ("vector_treatment", "prepare")


class MultiLevelEffect(_Family):
    """Declare a multi-level treatment effect (``multi_level_treatment.prepare``)."""

    _target = ("multi_level_treatment", "prepare")


class SurvivalEffect(_Family):
    """Declare an observational survival effect (``observational_survival.prepare``)."""

    _target = ("observational_survival", "prepare")


class LatentClasses(_Family):
    """Declare a latent-class effect estimate (``latent_class.prepare``)."""

    _target = ("latent_class", "prepare")


class Mediate(_Family):
    """Declare a nonlinear mediation estimate (``nonlinear_mediation.prepare``)."""

    _target = ("nonlinear_mediation", "prepare")


class DoseResponse(_Family):
    """Declare a smoothed dose-response functional (``dose_grid.prepare``)."""

    _target = ("dose_grid", "prepare")


class QuadraticDoseResponse(_Family):
    """Declare a quadratic dose-response functional (``dose_grid.prepare_quadratic``)."""

    _target = ("dose_grid", "prepare_quadratic")


class CheckConstancy(_Family):
    """Declare an effect-constancy test over partitions (``temporal.prepare_effect_constancy``)."""

    _target = ("temporal", "prepare_effect_constancy")


class FixedPopulation(_Family):
    """Declare a temporal counterfactual on a fixed population."""

    _target = ("temporal_counterfactual", "prepare_fixed_population")


class ReviewTransport(_Family):
    """Declare a transport diagnostic over an effect-constancy source."""

    _target = ("effect_constancy_review", "prepare_transport_diagnostic")


class RankPriors(_Family):
    """Declare a prior-source ranking over an effect-constancy source."""

    _target = ("effect_constancy_review", "prepare_prior_ranking")


class ReviewPolicy(_Family):
    """Declare a policy review over an effect-constancy source."""

    _target = ("effect_constancy_review", "prepare_policy_review")


class RankDesigns(_Family):
    """Declare a design ranking (``design.prepare_ranking``)."""

    _target = ("design", "prepare_ranking")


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
        if isinstance(declaration, _Family):
            return declaration._prepare(**kwargs)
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
