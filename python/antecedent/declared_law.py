"""A declared Gaussian law and the compiled consumers that take one."""

from __future__ import annotations

import json
from collections.abc import Sequence

from . import _native
from ._refusal import raise_refusal
from .decision import Contract
from .errors import CausalTypeError
from .joint_distribution import ScientificQuantity
from .nowcast import NowcastRefusal, ReconciliationPlan

__all__ = ["DeclaredLaw"]


class DeclaredLawRefusal(NowcastRefusal):
    """A refusal while building or consuming a declared law."""


def _ok(text: str | None, refusal: str | None) -> dict:
    raise_refusal(refusal, DeclaredLawRefusal)
    assert text is not None
    return json.loads(text)


class DeclaredLaw:
    """A Gaussian law declared on one quantity per column.

    ``reading``, ``subject`` and ``basis`` are the declaration. ``quantities`` name the columns
    in order. The law is built in Rust; this object only carries the declaration.
    """

    def __init__(
        self,
        mean: Sequence[float],
        covariance: Sequence[float],
        quantities: Sequence[ScientificQuantity],
        *,
        reading: str = "observational",
        subject: str = "outcome",
        basis: str = "predictive",
    ) -> None:
        if any(not isinstance(quantity, ScientificQuantity) for quantity in quantities):
            raise CausalTypeError("quantities must be ScientificQuantity values")
        self._wire = {
            "mean": [float(value) for value in mean],
            "covariance": [float(value) for value in covariance],
            "quantities": [quantity._wire() for quantity in quantities],
            "reading": reading,
            "subject": subject,
            "basis": basis,
        }

    def _json(self) -> str:
        return json.dumps(self._wire)

    def declaration(self) -> dict:
        """Reading, subject, basis, operations, obligations and evidence, as Rust declares them."""
        return _ok(*_native.declared_law_describe(self._json()))

    def to_distribution(self, draws: int = 32, seed: int = 0) -> tuple[bytes, dict]:
        """Sample the law into a stored distribution and the identity a consumer retains."""
        stored, refusal = _native.declared_law_store(self._json(), draws, seed)
        raise_refusal(refusal, DeclaredLawRefusal)
        assert stored is not None
        data, identity = stored
        return bytes(data), json.loads(identity)

    @staticmethod
    def from_distribution(data: bytes, identity: dict) -> dict:
        """The declaration of a stored distribution."""
        return _ok(*_native.declared_law_load(data, json.dumps(identity)))

    def reconcile(self, plan: ReconciliationPlan) -> dict:
        """Reconcile the law over ``plan``."""
        if not isinstance(plan, ReconciliationPlan):
            raise CausalTypeError("plan must be a ReconciliationPlan")
        return _ok(*_native.declared_law_reconcile(self._json(), json.dumps(plan.to_wire())))

    def decide(self, contract: Contract, *, draws: int = 256, seed: int = 1) -> dict:
        """Decide ``contract`` on this law."""
        if not isinstance(contract, Contract):
            raise CausalTypeError("contract must be a Contract")
        return _ok(
            *_native.declared_law_decide(
                self._json(), bytes(contract.export()), contract.identity, draws, seed
            )
        )

    def conformal(self, outcomes: Sequence[float], *, alpha: float = 0.2) -> dict:
        """A split conformal interval calibrated on ``outcomes``."""
        return _ok(
            *_native.declared_law_conformal(
                self._json(), [float(value) for value in outcomes], alpha
            )
        )

    def assess(self, outcomes: Sequence[float]) -> dict:
        """The mean CRPS of this law on ``outcomes``."""
        return _ok(*_native.declared_law_assess(self._json(), [float(value) for value in outcomes]))

    def as_set(self) -> dict:
        """The law as one member-class of a two-member set."""
        return _ok(*_native.declared_law_set(self._json()))

    def state_family(self) -> dict:
        """The state-indexed family of a one-step rollout with no initial state."""
        return _ok(*_native.declared_law_state_family(self._json()))
