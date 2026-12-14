"""A verified provider law placed in a composed model.

:func:`~antecedent.provider_law.verify_provider_law` checks a provider's conditional law against
its own declaration. This module places such a law beside declared linear-Gaussian mechanisms in
one model that is sampled, intervened on and queried through the library's compiled path::

    from antecedent import mechanism_composition as mc
    from antecedent import provider_composition as pc

    prepared = pc.compose_with_provider_laws(
        [x_mechanism],                      # a mechanism_composition.Mechanism
        [pc.ProviderLawPlacement(declaration, law)],
        target_population_id="pop",
        edges=[("X", "Y")],
        admit_declared_mechanisms=True,
    )
    prepared.sample({"X": 2.0}, n_rows=1000)
    prepared.interventional_mean("Y", {"X": 2.0}, n_rows=20_000)   # mean with standard error

What is decided here, and what is not:

* **Exact-request verification only.** A law runs only when it was verified by a library run, and
  only for the provider object, version, snapshot and request the composition names
  (``expected_identity``, defaulting to the identity the law was verified at). A law verified for
  another identity or quantity is refused.
* **Declared operations only.** :meth:`~PreparedProviderComposition.conditional` calls only the
  operations the declaration lists. An undeclared one is refused by name; nothing is built from
  the draws or from another operation.
* **Regions.** A parent value outside the declared parent domain, and a produced or observed
  value outside the declared output support, are refused before evaluation.
* **Counterfactuals** need the declared disturbance coupling and the operations it needs.
* **What an executed law is not.** It exposes no parameters, so a declared parameter law, a joint
  or cross-parameter dependence and shared latent causes are refused rather than ignored.
* **The interval of a contrast** is model-based: :meth:`~PreparedProviderComposition.interval`
  returns the central interval of the law of the contrast at ``level`` (the median is the point),
  from a declared quantile where the law has one and the arm sets its parents, otherwise from the
  empirical quantiles of rows drawn together under every arm. It assumes that each provider law is
  the law of its quantity, which the verification receipt does not test; it represents no
  estimation uncertainty of the laws' parameters (``standard_error`` is zero) and its calibration
  slot is ``not_measured``. A law that declares neither the operations a draw needs nor a quantile
  is refused, naming the assumption that would supply a distribution.
* **Closed form.** :meth:`~PreparedProviderComposition.closed_form` returns the closed form a law
  was verified against, with the residual standard deviation and one named coefficient per parent.
  Rebuilding the composition from those forms alone
  (:meth:`~PreparedProviderComposition.into_closed_form_composition`) is refused: a closed-form
  composition carries no provider, version, snapshot or request identity, so its results would
  read as native.
* **Identity.** :attr:`~PreparedProviderComposition.plan_identity` follows the declaration and
  receipt digests of every law and the plan; :attr:`~PreparedProviderComposition.identity` also
  follows the numbers of every linear mechanism. Draws never enter an identity.

Every result carries the provider origins (identity, digests, trust, what one draw means and the
declared operations): a result that ran a provider law is not native to this library.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import _native
from ._freeze import thaw
from ._refusal import raise_refusal
from ._scientific import ScientificResult
from ._validate import count as _count
from ._validate import finite_number as _number
from ._validate import name as _name
from .errors import CausalTypeError
from .execution import Execution, native_controls, resolve_execution
from .mechanism_composition import (
    Admission,
    Dependence,
    FirstOrderInterval,
    MeanContrast,
    Mechanism,
    MechanismCompositionRefusal,
    MechanismDeclaration,
    PreparedMechanismComposition,
    _first_order_interval,
    _prepared,
)
from .provider_law import ProviderIdentity, VerifiedProviderLaw

__all__ = [
    "LinearGaussianForm",
    "PreparedProviderComposition",
    "ProviderLawOrigin",
    "ProviderLawPlacement",
    "ProviderMonteCarloMean",
    "TabularForm",
    "TabularFormRow",
    "compose_with_provider_laws",
]

OPERATIONS = ("mean", "cdf", "quantile", "log_probability")


def _dumps(value: object) -> str:
    return json.dumps(thaw(value), allow_nan=False, separators=(",", ":"))


def _unwrap(pair: tuple[Any, str | None]) -> Any:
    value, refusal = pair
    raise_refusal(refusal, MechanismCompositionRefusal)
    return value


def _pairs(values: Mapping[str, float] | None, what: str) -> dict[str, Any]:
    return {
        "interventions": [
            [_name(name, what), _number(value, f"{what} value")]
            for name, value in (values or {}).items()
        ]
    }


@dataclass(frozen=True, slots=True)
class ProviderLawPlacement:
    """A verified provider law placed as the mechanism of one variable.

    ``declaration`` names the quantity the law produces and the quantities it consumes, in
    semantic coordinates; its origin, artifact and evidence identities are overwritten from the
    law (the artifact is the declaration digest and the evidence is the receipt digest).
    ``expected_identity`` is the provider object, version, snapshot and exact request the
    composition is made for; it defaults to the identity the law was verified at.
    """

    declaration: MechanismDeclaration
    law: VerifiedProviderLaw
    expected_identity: ProviderIdentity | None = None


@dataclass(frozen=True, slots=True)
class ProviderLawOrigin:
    """What a result says about one provider law it ran."""

    variable: str
    identity: ProviderIdentity
    declaration_digest: str
    receipt_digest: str
    trust: str
    meaning: str
    operations: tuple[str, ...]


def _origin(wire: Mapping[str, Any]) -> ProviderLawOrigin:
    identity = wire["identity"]
    return ProviderLawOrigin(
        variable=str(wire["variable"]),
        identity=ProviderIdentity(
            identity["provider_id"],
            identity["object_id"],
            identity["version_id"],
            identity["snapshot_id"],
            identity["request_id"],
        ),
        declaration_digest=str(wire["declaration_digest"]),
        receipt_digest=str(wire["receipt_digest"]),
        trust=str(wire["trust"]),
        meaning=str(wire["meaning"]),
        operations=tuple(str(op) for op in wire["operations"]),
    )


@dataclass(frozen=True, slots=True)
class LinearGaussianForm:
    """The linear-Gaussian closed form a provider law was verified against.

    ``sigma`` is the residual standard deviation. ``coefficients`` names each parent in the
    declared order.
    """

    intercept: float
    sigma: float
    coefficients: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class TabularFormRow:
    """One parent configuration of a finite closed form, and the probability of each level."""

    parent_levels: tuple[tuple[str, str], ...]
    probabilities: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class TabularForm:
    """The finite conditional table a provider law was verified against."""

    levels: tuple[str, ...]
    rows: tuple[TabularFormRow, ...]


def _closed_form(wire: Mapping[str, Any]) -> LinearGaussianForm | TabularForm:
    kind = wire["kind"]
    if kind == "linear_gaussian":
        return LinearGaussianForm(
            intercept=float(wire["intercept"]),
            sigma=float(wire["sigma"]),
            coefficients=tuple(
                (str(name), float(value)) for name, value in wire["coefficients"]
            ),
        )
    if kind == "tabular":
        return TabularForm(
            levels=tuple(str(level) for level in wire["levels"]),
            rows=tuple(
                TabularFormRow(
                    parent_levels=tuple(
                        (str(name), str(level)) for name, level in row["parent_levels"]
                    ),
                    probabilities=tuple(
                        (str(level), float(probability))
                        for level, probability in row["probabilities"]
                    ),
                )
                for row in wire["rows"]
            ),
        )
    raise CausalTypeError(f"unknown closed form kind {kind!r}")


@dataclass(repr=False, frozen=True, slots=True)
class ProviderMonteCarloMean(ScientificResult):
    """An interventional mean estimated by drawing through the composed model.

    ``standard_error`` is the Monte Carlo standard error of ``mean`` over ``draws``.
    ``providers`` lists every provider law the draws ran through.
    """

    mean: float
    standard_error: float
    draws: int
    providers: tuple[ProviderLawOrigin, ...]
    plan_identity: str


@dataclass(frozen=True, slots=True)
class ProviderInterval:
    """A provider interval: the released first-order interval, plus what that struct cannot carry.

    ``method`` is ``declared_law_quantile``. ``premise`` is
    ``provider_law_is_the_law_of_its_quantity``: each provider law is taken as the law of its
    quantity, and the verification receipt does not test that. ``interval`` is the released
    interval unchanged.
    """

    interval: FirstOrderInterval
    method: str
    premise: str

    @property
    def point(self) -> float:
        return self.interval.point

    @property
    def standard_error(self) -> float:
        return self.interval.standard_error

    @property
    def lower(self) -> float:
        return self.interval.lower

    @property
    def upper(self) -> float:
        return self.interval.upper

    @property
    def level(self) -> float:
        return self.interval.level

    @property
    def calibration(self) -> Mapping[str, Any]:
        return self.interval.calibration


def _provider_interval(wire: Mapping[str, Any]) -> ProviderInterval:
    return ProviderInterval(
        interval=_first_order_interval(wire),
        method=str(wire["method"]),
        premise=str(wire["premise"]),
    )


class PreparedProviderComposition:
    """A composition of linear-Gaussian mechanisms and verified provider laws that compiled."""

    __slots__ = ("_handle",)

    def __init__(self, handle: Any) -> None:
        self._handle = handle

    def __repr__(self) -> str:
        return f"PreparedProviderComposition(identity={self.identity[:12]}...)"

    @property
    def plan_identity(self) -> str:
        """Canonical identity of the plan, including every declaration and receipt digest."""
        return str(self._handle.plan_identity())

    @property
    def identity(self) -> str:
        """Identity of the whole composition, including the numbers of every linear mechanism."""
        return str(self._handle.identity())

    @property
    def variables(self) -> tuple[str, ...]:
        """The variables of the model, in canonical order."""
        return tuple(self._handle.variables())

    @property
    def provider_variables(self) -> tuple[str, ...]:
        """The variables produced by a provider law."""
        return tuple(self._handle.provider_variables())

    @property
    def provider_origins(self) -> tuple[ProviderLawOrigin, ...]:
        """What a result says about each provider law of the composition."""
        return tuple(_origin(item) for item in json.loads(self._handle.provider_origins()))

    def sample(
        self,
        interventions: Mapping[str, float] | None = None,
        *,
        n_rows: int,
        execution: Execution | None = None,
    ) -> dict[str, np.ndarray]:
        """Draw ``n_rows`` units under hard interventions (none: the observational law).

        Each provider law is called only for the operations its declaration lists. The seed of
        ``execution`` fixes the table; the run is admitted against its work and memory limits.

        Raises:
            MechanismCompositionRefusal: an unknown variable; a value outside a declared region
                (``route_not_supported``); a provider failure; ``execution_resource_limit``
                with ``mechanism_composition.provider_law_resource_refused``; ``cancelled_no_claim``.
        """
        controls = resolve_execution(execution)
        variables, columns, _providers = _unwrap(
            controls._call(
                self._handle.sample,
                _dumps(_pairs(interventions, "variable")),
                _count(
                    n_rows, "n_rows", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"
                ),
                controls.seed,
                **native_controls(controls, cancel="cancel", memory="memory_limit_bytes"),
            )
        )
        return {
            name: np.asarray(column, dtype=np.float64)
            for name, column in zip(variables, columns, strict=True)
        }

    def interventional_mean(
        self,
        outcome: str,
        interventions: Mapping[str, float] | None = None,
        *,
        n_rows: int,
        execution: Execution | None = None,
    ) -> ProviderMonteCarloMean:
        """The mean of ``outcome`` under hard interventions, by ``n_rows`` draws, with its
        Monte Carlo standard error and the provider origins of the run."""
        controls = resolve_execution(execution)
        payload = _unwrap(
            controls._call(
                self._handle.interventional_mean,
                _name(outcome, "outcome"),
                _dumps(_pairs(interventions, "variable")),
                _count(
                    n_rows, "n_rows", minimum=0, maximum=2**64 - 1, reason_code="invalid_argument"
                ),
                controls.seed,
                **native_controls(controls, cancel="cancel", memory="memory_limit_bytes"),
            )
        )
        wire = json.loads(payload)
        return ProviderMonteCarloMean(
            mean=float(wire["mean"]),
            standard_error=float(wire["standard_error"]),
            draws=int(wire["draws"]),
            providers=tuple(_origin(item) for item in wire["providers"]),
            plan_identity=str(wire["plan_identity"]),
        )

    def conditional(
        self,
        variable: str,
        operation: str,
        parents: Mapping[str, float],
        arguments: Sequence[float] = (),
        *,
        execution: Execution | None = None,
    ) -> np.ndarray:
        """One declared operation of the law of ``variable`` at stated parent values.

        ``operation`` is ``mean`` (no arguments), ``cdf`` or ``log_probability`` (values) or
        ``quantile`` (probabilities). The parents are read in the declared order whatever order
        they are given in.

        Raises:
            MechanismCompositionRefusal: ``external_capability_missing``
                (``mechanism_composition.provider_law_operation_undeclared``) for an operation
                the declaration does not list, naming the law; ``route_not_supported``
                (``provider_law_region_violated``) for a value outside a declared region.
        """
        if operation not in OPERATIONS:
            raise CausalTypeError(f"operation must be one of {', '.join(OPERATIONS)}")
        controls = resolve_execution(execution)
        values = _unwrap(
            controls._call(
                self._handle.conditional,
                _name(variable, "variable"),
                operation,
                _dumps(_pairs(parents, "parent")),
                [_number(a, "argument") for a in arguments],
                cancel=controls.cancel,
            )
        )
        return np.asarray(values, dtype=np.float64)

    def counterfactual(
        self,
        factual: Mapping[str, float],
        interventions: Mapping[str, float],
        *,
        execution: Execution | None = None,
    ) -> dict[str, float]:
        """The value of every variable in the world where ``interventions`` were made, given a
        factual row that names every variable once.

        Raises:
            MechanismCompositionRefusal: ``route_not_supported``
                (``provider_law_coupling_undeclared``) for a law with no declared disturbance
                coupling, or one whose coupling needs an operation the declaration omits.
        """
        controls = resolve_execution(execution)
        row = _unwrap(
            controls._call(
                self._handle.counterfactual,
                _dumps(_pairs(factual, "variable")),
                _dumps(_pairs(interventions, "variable")),
                cancel=controls.cancel,
            )
        )
        return {name: float(value) for name, value in row}

    def interval(
        self,
        contrast: MeanContrast,
        level: float = 0.95,
        *,
        draws: int | None = None,
        execution: Execution | None = None,
    ) -> ProviderInterval:
        """The model-based central interval of the law of a contrast at ``level``.

        The point is the median of the law. ``draws`` is the number of rows per arm when the
        bounds come from draws (default: the execution context's); a count is part of the
        interval's identity. No estimation uncertainty of the provider laws' parameters is
        represented, and the calibration slot is ``not_measured``. The result names the method
        ``declared_law_quantile`` and the premise that each provider law is the law of its
        quantity.

        Raises:
            MechanismCompositionRefusal: ``external_capability_missing``
                (``mechanism_composition.provider_law_operation_undeclared``) for a law that
                declares neither an operation to draw from nor a quantile, or
                ``invalid_argument`` for a level outside
                ``(0, 1)``.
        """
        if not isinstance(contrast, MeanContrast):
            raise CausalTypeError("contrast must be a MeanContrast")
        controls = resolve_execution(execution)
        count = (
            None
            if draws is None
            else _count(
                draws, "draws", minimum=2, maximum=2**64 - 1, reason_code="invalid_argument"
            )
        )
        payload = _unwrap(
            controls._call(
                self._handle.interval,
                _dumps(contrast.to_wire()),
                float(level),
                draws=count,
                cancel=controls.cancel,
            )
        )
        return _provider_interval(json.loads(payload))

    def closed_form(self, variable: str) -> LinearGaussianForm | TabularForm:
        """The closed form the law of ``variable`` was verified against.

        A linear form names each parent and gives the residual standard deviation. A finite
        table names the output levels and one probability row per parent configuration. The
        form belongs to the law only when verification presented it and the provider agreed
        with it at the probe points. No form is fitted to the law's draws.

        Raises:
            MechanismCompositionRefusal: a variable that is not a provider law, or a law
                whose declaration carries no closed form (``route_not_supported``,
                ``mechanism_composition.provider_law_closed_form_absent``).
        """
        payload = _unwrap(self._handle.closed_form(_name(variable, "variable")))
        return _closed_form(json.loads(payload))

    def into_closed_form_composition(self) -> PreparedMechanismComposition:
        """Rebuild this composition from the closed forms the laws were verified against.

        Raises:
            MechanismCompositionRefusal: a law with no verified closed form
                (``route_not_supported``,
                ``mechanism_composition.provider_law_closed_form_absent``). When every law
                has one, ``mechanism_composition_incoherent``
                (``mechanism_composition.provider_law_origin_not_preserved``): a closed-form
                composition carries no provider, version, snapshot or request identity.
        """
        handle = _unwrap(self._handle.into_closed_form_composition())
        return _prepared(handle)


def compose_with_provider_laws(
    mechanisms: Sequence[Mechanism],
    provider_laws: Sequence[ProviderLawPlacement],
    *,
    target_population_id: str,
    target_regime_id: str = "observational",
    edges: Sequence[tuple[str, str]],
    admissions: Sequence[Admission] = (),
    dependence: Dependence | None = None,
    admit_declared_mechanisms: bool = False,
    execution: Execution | None = None,
) -> PreparedProviderComposition:
    """Compose linear-Gaussian mechanisms with at least one verified provider law.

    ``edges`` is the declared graph as ``(parent, child)`` pairs. The semantic coordinates of
    every mechanism and law are checked before any number is formed.

    Raises:
        MechanismCompositionRefusal: a law that is not exact-request verified or was verified for
            another provider identity (``external_verification_failed``,
            ``provider_transport.receipt_does_not_cover``) or quantity
            (``external_binding_mismatch``); every semantic refusal of the declared coordinates;
            a declared parameter law, joint dependence or shared latent cause, which an executed
            law cannot honour (``route_not_supported``,
            ``mechanism_composition.provider_law_input_not_honoured``); cancellation.
    """
    if not provider_laws:
        raise CausalTypeError("a provider composition needs at least one provider law")
    if not all(isinstance(m, Mechanism) for m in mechanisms):
        raise CausalTypeError("mechanisms must be Mechanism objects")
    if not all(isinstance(p, ProviderLawPlacement) for p in provider_laws):
        raise CausalTypeError("provider_laws must be ProviderLawPlacement objects")
    natives = []
    placed = []
    for index, placement in enumerate(provider_laws):
        native = getattr(placement.law, "_native_law", None)
        if native is None:
            raise CausalTypeError("a provider law must come from verify_provider_law")
        natives.append(native)
        entry: dict[str, Any] = {"law": index, "declaration": placement.declaration.to_wire()}
        if placement.expected_identity is not None:
            entry["expected_identity"] = placement.expected_identity.to_wire()
        placed.append(entry)
    wire = {
        "target_population_id": _name(target_population_id, "target_population_id"),
        "target_regime_id": _name(target_regime_id, "target_regime_id"),
        "mechanisms": [m.to_wire() for m in mechanisms],
        "provider_laws": placed,
        "edges": [[_name(p, "edge parent"), _name(c, "edge child")] for p, c in edges],
        "admissions": [a.to_wire() for a in admissions],
        "dependence": (dependence or Dependence.unknown()).to_wire(),
        "admit_declared_mechanisms": bool(admit_declared_mechanisms),
    }
    controls = resolve_execution(execution)
    handle = _unwrap(
        controls._call(
            _native.provider_composition_prepare,
            _dumps(wire),
            natives,
            **native_controls(controls, cancel="cancel", memory="memory_limit_bytes"),
        )
    )
    return PreparedProviderComposition(handle)
