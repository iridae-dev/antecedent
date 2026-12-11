"""Verification of a conditional law a provider supplies.

A *provider law* is a Python object that answers the operations its declaration lists for one
variable given its parents. The declaration says what the law is; the library runs the provider
at probe points placed over the declared parent domains and checks the provider against its own
declaration::

    import numpy as np
    from antecedent import mechanism_composition as mc
    from antecedent import provider_law as pl

    class Normal:
        def mean(self, parents):                  # one float64 array per declared parent
            return 0.5 * parents[0]

        def sample(self, parents, seeds):         # one uint64 seed per row
            noise = [np.random.default_rng(int(seed)).standard_normal() for seed in seeds]
            return 0.5 * parents[0] + np.asarray(noise)

    declaration = pl.ProviderLawDeclaration(
        identity=pl.ProviderIdentity("my-provider", "y-given-x", "v1", "snapshot-1", "request-1"),
        quantities=(mc.Quantity("Y", units="u", population_id="pop", role="outcome"),),
        operations=("mean", "sample"),
        parents=("X",),
    )
    law = pl.verify_provider_law(declaration, Normal(), plan=pl.ProbePlan(draws=2048))
    law.trust, law.declaration_digest, law.receipt_digest

What passing means, and does not:

* **Coherence, not truth.** The probes show that the provider agrees with its own declaration at
  the probe points: the quantile inverts the distribution function, the mean agrees with the
  draws within their standard error, a seeded call repeats, outputs stay in the declared support,
  a declared coupling round-trips, a declared closed form agrees, and a declared log probability
  has total mass one. They show nothing about whether the law is scientifically right.
* **Only declared operations.** An operation the declaration does not list is never looked up on
  the provider object. A provider needs the methods of the operations it declares, each taking
  a list of float64 arrays (one per parent, in the declared order) and, for ``sample``, a uint64
  array of seeds or, for ``cdf``, ``quantile`` and ``log_probability``, a float64 array of values
  or levels; each returns a float64 array with one value per row.
* **A closed form is presented, not carried.** A declaration names a closed form by its digest
  (:meth:`ClosedForm.digest`); the form itself is passed as ``closed_form=``.
* **Refusals are typed.** A provider that raises, returns the wrong shape, or disagrees with its
  declaration is refused with an :class:`~antecedent.external.ExternalRefusal` naming the
  operation or the probe and the parent point.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from . import _native
from . import mechanism_composition as _mc
from ._refusal import raise_refusal
from .errors import CausalTypeError, CausalValueError
from .execution import Execution, native_controls, resolve_execution
from .external import ExternalRefusal

__all__ = [
    "ClosedForm",
    "ProbePlan",
    "ProviderIdentity",
    "ProviderLawDeclaration",
    "Support",
    "VerifiedProviderLaw",
    "verify_provider_law",
]

_OPERATIONS = ("mean", "sample", "cdf", "quantile", "log_probability")
_COUPLINGS = ("none", "additive_residual", "rank_preserving")
_MEANINGS = (
    "parameter_posterior",
    "causal_functional_posterior",
    "posterior_predictive",
    "interventional_predictive",
    "estimator_sampling",
    "bootstrap",
    "empirical_outcome",
)
_PLAIN_SUPPORTS = ("real", "non_negative", "binary")


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise CausalTypeError(f"{name} must be a number")
    if not math.isfinite(value):
        raise CausalValueError(f"{name} must be finite")
    return float(value)


def _count(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CausalTypeError(f"{name} must be an integer")
    if value < minimum:
        raise CausalValueError(f"{name} must be at least {minimum}")
    return value


def _texts(values: Sequence[str], name: str) -> list[str]:
    if isinstance(values, str) or not isinstance(values, Sequence):
        raise CausalTypeError(f"{name} must be a sequence of strings")
    if not all(isinstance(item, str) for item in values):
        raise CausalTypeError(f"{name} must hold only strings")
    return list(values)


@dataclass(frozen=True, slots=True)
class Support:
    """Where a value lies: the whole real line, the non-negative reals, ``{0, 1}``, a closed
    interval or a set of named levels (coded by their position).

    The plain kinds may be written as the strings ``"real"``, ``"non_negative"`` and
    ``"binary"``.
    """

    kind: str
    lower: float | None = None
    upper: float | None = None
    levels: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in (*_PLAIN_SUPPORTS, "interval", "categorical"):
            raise CausalValueError(f"unknown support kind {self.kind!r}")
        if self.kind == "interval":
            if self.lower is None or self.upper is None:
                raise CausalValueError("an interval support names its lower and upper ends")
            if _finite(self.lower, "lower") >= _finite(self.upper, "upper"):
                raise CausalValueError("an interval support needs lower < upper")
        if self.kind == "categorical" and not self.levels:
            raise CausalValueError("a categorical support names its levels")

    @classmethod
    def real(cls) -> Support:
        """The whole real line."""
        return cls("real")

    @classmethod
    def non_negative(cls) -> Support:
        """The non-negative reals."""
        return cls("non_negative")

    @classmethod
    def binary(cls) -> Support:
        """The two values 0 and 1."""
        return cls("binary")

    @classmethod
    def interval(cls, lower: float, upper: float) -> Support:
        """The closed interval ``[lower, upper]``."""
        return cls("interval", lower=lower, upper=upper)

    @classmethod
    def categorical(cls, levels: Sequence[str]) -> Support:
        """Named levels, coded ``0, 1, ...`` by their position."""
        return cls("categorical", levels=tuple(_texts(levels, "levels")))

    def to_wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        wire: dict[str, Any] = {"kind": self.kind}
        if self.kind == "interval":
            wire["lower"] = self.lower
            wire["upper"] = self.upper
        if self.kind == "categorical":
            wire["levels"] = list(self.levels)
        return wire


def _support(value: Support | str, name: str) -> Support:
    if isinstance(value, Support):
        return value
    if isinstance(value, str) and value in _PLAIN_SUPPORTS:
        return Support(value)
    raise CausalValueError(
        f"{name} must be a Support or one of {', '.join(_PLAIN_SUPPORTS)}; got {value!r}"
    )


@dataclass(frozen=True, slots=True)
class ProviderIdentity:
    """The exact provider object and request a law is verified at."""

    provider_id: str
    object_id: str
    version_id: str
    snapshot_id: str
    request_id: str

    def to_wire(self) -> dict[str, str]:
        """The declaration the native layer reads."""
        return {
            "provider_id": self.provider_id,
            "object_id": self.object_id,
            "version_id": self.version_id,
            "snapshot_id": self.snapshot_id,
            "request_id": self.request_id,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderLawDeclaration:
    """What a provider declares about one conditional law.

    * ``identity`` and ``quantities``: the provider object and request, and the scientific
      quantity the law produces.
    * ``operations``: the operations the provider answers, among ``"mean"``, ``"sample"``,
      ``"cdf"``, ``"quantile"`` and ``"log_probability"``. Only these are called.
    * ``parents`` and ``parent_domains``: the variables the law is conditional on, in the order
      the provider reads them, and the domain over which the law is valid for each (the whole
      real line by default).
    * ``output_support``: where the produced value lies; ``integer_valued`` declares a count
      law within it; ``atoms`` the values with positive mass of an otherwise continuous law.
    * ``coupling``: ``"none"``, ``"additive_residual"`` (with ``residual_reference``, the parent
      values at which the residual is drawn) or ``"rank_preserving"``. A coupling is declared,
      never inferred from the operations.
    * ``closed_form_digest``: the digest of a closed form the provider declares
      (:meth:`ClosedForm.digest`); the form is then passed to :func:`verify_provider_law`.
    * ``meaning`` and ``invariance``: the meaning of one draw, and what the provider describes
      as invariant across regimes or populations (information, never an admission).
    """

    identity: ProviderIdentity
    quantities: tuple[_mc.Quantity, ...]
    operations: tuple[str, ...]
    parents: tuple[str, ...] = ()
    parent_domains: tuple[Support | str, ...] | None = None
    output_support: Support | str = "real"
    integer_valued: bool = False
    atoms: tuple[float, ...] = ()
    coupling: str = "none"
    residual_reference: tuple[float, ...] | None = None
    closed_form_digest: str | None = None
    meaning: str = "interventional_predictive"
    invariance: tuple[_mc.Admission, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.identity, ProviderIdentity):
            raise CausalTypeError("identity must be a ProviderIdentity")
        if not self.quantities:
            raise CausalValueError("a law declares the quantity it produces")
        unknown = [name for name in self.operations if name not in _OPERATIONS]
        if unknown:
            raise CausalValueError(
                f"unknown provider operation(s) {', '.join(map(repr, unknown))}; "
                f"the operations are {', '.join(_OPERATIONS)}"
            )
        if not self.operations:
            raise CausalValueError("a law declares at least one operation")
        if len(set(self.operations)) != len(self.operations):
            raise CausalValueError("an operation is declared once")
        if self.coupling not in _COUPLINGS:
            raise CausalValueError(f"coupling must be one of {', '.join(_COUPLINGS)}")
        if self.meaning not in _MEANINGS:
            raise CausalValueError(f"meaning must be one of {', '.join(_MEANINGS)}")
        _texts(self.parents, "parents")
        if self.parent_domains is not None and len(self.parent_domains) != len(self.parents):
            raise CausalValueError("each parent has exactly one domain")
        for domain in self.parent_domains or ():
            _support(domain, "a parent domain")
        _support(self.output_support, "output_support")
        for atom in self.atoms:
            _finite(atom, "an atom")
        if self.residual_reference is not None:
            for value in self.residual_reference:
                _finite(value, "a residual reference value")

    def wire(self) -> dict[str, Any]:
        """The declaration the native layer reads."""
        domains = self.parent_domains
        if domains is None:
            domains = tuple("real" for _ in self.parents)
        return {
            "identity": self.identity.to_wire(),
            "quantities": [quantity.to_wire() for quantity in self.quantities],
            "meaning": self.meaning,
            "operations": list(self.operations),
            "parents": list(self.parents),
            "parent_domains": [
                _support(domain, "a parent domain").to_wire() for domain in domains
            ],
            "output_support": _support(self.output_support, "output_support").to_wire(),
            "integer_valued": bool(self.integer_valued),
            "atoms": [float(atom) for atom in self.atoms],
            "coupling": self.coupling,
            "residual_reference": (
                None
                if self.residual_reference is None
                else [float(value) for value in self.residual_reference]
            ),
            "closed_form_digest": self.closed_form_digest,
            "invariance": [admission.to_wire() for admission in self.invariance],
        }

    def digest(self) -> str:
        """The canonical digest of the declaration, every declared field included.

        Raises:
            ExternalRefusal: when the declaration is structurally invalid (an additive residual
                without a reference, atoms on a support that admits none, a coupling without the
                operations it needs, ...).
        """
        digest, refusal = _native.provider_law_declaration_digest(_dumps(self.wire()))
        raise_refusal(refusal, ExternalRefusal)
        assert digest is not None
        return digest


@dataclass(frozen=True, slots=True)
class ClosedForm:
    """A closed form a declaration names by its digest.

    Build one with :meth:`linear_gaussian` or :meth:`finite_table`; the numbers are validated
    when it is built, and checked against the declaration when the law is verified.
    """

    kind: str
    intercept: float = 0.0
    coefficients: tuple[float, ...] = ()
    residual_variance: float = 1.0
    levels: tuple[str, ...] = ()
    rows: tuple[tuple[tuple[str, ...], tuple[float, ...]], ...] = ()

    @classmethod
    def linear_gaussian(
        cls, *, intercept: float, coefficients: Sequence[float], residual_variance: float
    ) -> ClosedForm:
        """``Y | parents ~ Normal(intercept + sum_i coefficients[i] * parent_i, variance)``,
        one coefficient per declared parent in the declared order."""
        form = cls(
            "linear_gaussian",
            intercept=_finite(intercept, "intercept"),
            coefficients=tuple(_finite(c, "a coefficient") for c in coefficients),
            residual_variance=_finite(residual_variance, "residual_variance"),
        )
        form.digest()
        return form

    @classmethod
    def finite_table(
        cls,
        *,
        levels: Sequence[str],
        rows: Sequence[tuple[Sequence[str], Sequence[float]]],
    ) -> ClosedForm:
        """A finite conditional table: the output ``levels`` and, for each configuration of
        the parents (their levels in the declared order), the probability of each output level
        in the order of ``levels``."""
        form = cls(
            "finite_table",
            levels=tuple(_texts(levels, "levels")),
            rows=tuple(
                (
                    tuple(_texts(parents, "a row's parent levels")),
                    tuple(_finite(p, "a probability") for p in probabilities),
                )
                for parents, probabilities in rows
            ),
        )
        form.digest()
        return form

    def wire(self) -> dict[str, Any]:
        """The form the native layer reads."""
        if self.kind == "linear_gaussian":
            return {
                "kind": self.kind,
                "intercept": self.intercept,
                "coefficients": list(self.coefficients),
                "residual_variance": self.residual_variance,
            }
        return {
            "kind": self.kind,
            "levels": list(self.levels),
            "rows": [
                {"parents": list(parents), "probabilities": list(probabilities)}
                for parents, probabilities in self.rows
            ],
        }

    def digest(self) -> str:
        """The canonical digest a declaration's ``closed_form_digest`` holds when it names this
        form.

        Raises:
            ExternalRefusal: when the numbers describe no law.
        """
        digest, refusal = _native.provider_law_closed_form_digest(_dumps(self.wire()))
        raise_refusal(refusal, ExternalRefusal)
        assert digest is not None
        return digest


@dataclass(frozen=True, slots=True)
class ProbePlan:
    """How a provider law is probed.

    ``points_per_parent`` probe values per parent, ``draws`` seeded draws per sampling probe,
    ``seed`` of the draws (an explicit plan seed wins; with ``seed=None`` the seed of the
    ``execution`` the law is verified under is used), at most ``corners`` corners of the parent
    box, ``levels``
    probability levels for the quantile and distribution function, ``standard_errors`` of the
    draws a sampled mean may differ from its declared value, the absolute ``tolerance`` of the
    exact checks, and ``probe_range`` for the unbounded side of a real or non-negative parent
    (and of an unbounded continuous output whose log density is integrated).
    """

    points_per_parent: int = 5
    draws: int = 4096
    seed: int | None = None
    corners: int = 8
    levels: int = 9
    standard_errors: float = 5.0
    tolerance: float = 1e-9
    probe_range: tuple[float, float] = (-3.0, 3.0)

    def __post_init__(self) -> None:
        _count(self.points_per_parent, "points_per_parent", minimum=1)
        _count(self.draws, "draws", minimum=2)
        if self.seed is not None:
            _count(self.seed, "seed", minimum=0)
        _count(self.corners, "corners", minimum=0)
        _count(self.levels, "levels", minimum=1)
        if _finite(self.standard_errors, "standard_errors") <= 0.0:
            raise CausalValueError("standard_errors must be positive")
        if _finite(self.tolerance, "tolerance") <= 0.0:
            raise CausalValueError("tolerance must be positive")
        if len(self.probe_range) != 2:
            raise CausalValueError("probe_range is a (lower, upper) pair")
        lower, upper = (_finite(end, "a probe range end") for end in self.probe_range)
        if lower >= upper:
            raise CausalValueError("probe_range needs lower < upper")

    def wire(self, default_seed: int = 1) -> dict[str, Any]:
        """The plan the native layer reads; ``default_seed`` stands in for an absent ``seed``."""
        return {
            "points_per_parent": self.points_per_parent,
            "draws": self.draws,
            "seed": _count(default_seed if self.seed is None else self.seed, "seed", minimum=0),
            "corners": self.corners,
            "levels": self.levels,
            "standard_errors": float(self.standard_errors),
            "tolerance": float(self.tolerance),
            "probe_range": [float(end) for end in self.probe_range],
        }


@dataclass(frozen=True, slots=True)
class VerifiedProviderLaw:
    """A provider's law paired with the receipt the library produced by running it.

    The receipt covers the declaration it was produced for and no other: a change to any
    declared field is a different declaration with a different digest. ``trust`` is
    ``"verified_extension"``: exact-request verification by a library run, never native support.

    ``observation_origin`` says who produced the observations the receipt records:
    ``"library_run"`` for a law :func:`verify_provider_law` or :meth:`reverify` verified by running
    the provider. A caller cannot state it: only a run of the library verifies a law.
    ``declaration`` is the declaration the receipt covers.
    """

    declaration_digest: str
    receipt_digest: str
    provider_identity: ProviderIdentity
    trust: str
    observation_origin: str
    declaration: ProviderLawDeclaration = field(repr=False)
    _native_law: Any = field(default=None, repr=False, compare=False)

    def reverify(
        self,
        provider: Any,
        *,
        declaration: ProviderLawDeclaration | None = None,
        plan: ProbePlan | None = None,
        execution: Execution | None = None,
    ) -> VerifiedProviderLaw:
        """Run the probes again for a re-presented provider, such as one that was reloaded.

        The provider is verified afresh under ``plan`` (the default :class:`ProbePlan` when
        omitted; its seed follows the rule of :func:`verify_provider_law`), against the
        declaration this law covers and the closed form it was verified with. A ``declaration``
        that differs in any declared field has another digest and is refused.

        Raises:
            ExternalRefusal: a declaration whose digest differs from this law's, or any
                refusal of :func:`verify_provider_law`.
        """
        presented = self.declaration if declaration is None else declaration
        if not isinstance(presented, ProviderLawDeclaration):
            raise CausalTypeError("declaration must be a ProviderLawDeclaration")
        if plan is not None and not isinstance(plan, ProbePlan):
            raise CausalTypeError("plan must be a ProbePlan")
        run = resolve_execution(execution)
        handle, refusal = self._native_law.reverify(
            _dumps(presented.wire()),
            provider,
            _dumps((plan or ProbePlan()).wire(default_seed=run.seed)),
            **native_controls(run, seed="seed", cancel="cancel", memory="memory_bytes"),
        )
        raise_refusal(refusal, ExternalRefusal)
        assert handle is not None
        return _verified(handle, presented)


def _verified(handle: Any, declaration: ProviderLawDeclaration) -> VerifiedProviderLaw:
    return VerifiedProviderLaw(
        declaration_digest=handle.declaration_digest,
        receipt_digest=handle.receipt_digest,
        provider_identity=ProviderIdentity(*handle.provider_identity),
        trust=handle.trust,
        observation_origin=handle.observation_origin,
        declaration=declaration,
        _native_law=handle,
    )


def _dumps(value: Mapping[str, Any]) -> str:
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def verify_provider_law(
    declaration: ProviderLawDeclaration,
    provider: Any,
    *,
    plan: ProbePlan | None = None,
    closed_form: ClosedForm | None = None,
    execution: Execution | None = None,
) -> VerifiedProviderLaw:
    """Verify a provider's conditional law by running the provider under a probe plan.

    Args:
        declaration: What the provider declares.
        provider: An object with one method per declared operation (``mean``, ``sample``,
            ``cdf``, ``quantile``, ``log_probability``), each taking a list of float64 arrays
            (the parents, in the declared order) and, except ``mean``, a second array (uint64
            seeds for ``sample``; values or levels otherwise), and returning a float64 array
            with one value per row. Undeclared operations are never looked up.
        plan: The probe plan; the default :class:`ProbePlan` when omitted.
        closed_form: The closed form the declaration names by ``closed_form_digest``. A
            declaration that names one is refused without it, and a form whose digest differs
            from the declared one is refused.
        execution: Seed, memory limit and cancellation of the run. The seed of the draws is the
            plan's ``seed`` when it states one, else ``execution.seed``; the same seed gives the
            same probes.

    Returns:
        The :class:`VerifiedProviderLaw`.

    Raises:
        ExternalRefusal: an invalid declaration or plan, a provider that raises or returns an
            unusable value (the provider-failure refusal), a failed probe (naming the probe and
            the parent point), a missing or mismatched closed form, cancellation or a resource
            limit.
    """
    if not isinstance(declaration, ProviderLawDeclaration):
        raise CausalTypeError("declaration must be a ProviderLawDeclaration")
    if plan is not None and not isinstance(plan, ProbePlan):
        raise CausalTypeError("plan must be a ProbePlan")
    if closed_form is not None and not isinstance(closed_form, ClosedForm):
        raise CausalTypeError("closed_form must be a ClosedForm")
    run = resolve_execution(execution)
    handle, refusal = _native.provider_law_verify(
        _dumps(declaration.wire()),
        provider,
        _dumps((plan or ProbePlan()).wire(default_seed=run.seed)),
        None if closed_form is None else _dumps(closed_form.wire()),
        **native_controls(run, seed="seed", cancel="cancel", memory="memory_bytes"),
    )
    raise_refusal(refusal, ExternalRefusal)
    assert handle is not None
    return _verified(handle, declaration)
