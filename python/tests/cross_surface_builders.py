"""In-process builders shared by the cross-surface tests and the assurance generators.

Every artifact is built here, in process, on each surface. The ``rust`` surface calls the native
producer through the binding (the call the Python export wraps), which writes the study container;
the ``python`` surface is the Python API export. Nothing is read from committed records.

The fixtures are enumerated, not simulated:

* external claim: ``E[Y | do(a)] = 1 + 2a`` over ``a`` in ``0, 1, 2`` -> ``[1, 3, 5]``;
* decision: risky utility ``P * Q`` over rows ``p=[1,3,2,0]``, ``q=[4,0,2,6]``
  against a safe action worth 3, so ``EU = 2`` vs ``3``, ``EVPI = 0.5`` and the
  verdict is uniquely optimal ``safe``.
"""

from __future__ import annotations

import json
from typing import Any

import antecedent as ac
import numpy as np
from antecedent import _native, decision, external
from antecedent._artifact_protocol import container_bytes
from antecedent.joint_distribution import (
    DistributionIdentity,
    JointDistributionArtifact,
    ScientificQuantity,
)
from antecedent.outcomes import require_success

GRID = [0.0, 1.0, 2.0]
EDGES = [("x", "a"), ("x", "y"), ("a", "y")]
NAMES = ["x", "a", "y"]
EXTERNAL_VALUES = [1.0, 3.0, 5.0]
SUPPORT = ("supported", "supported", "outside_empirical_support")
P = [1.0, 3.0, 2.0, 0.0]
Q = [4.0, 0.0, 2.0, 6.0]


def external_spec() -> external.ExternalSpec:
    """The spec of the Rust fixture: contract ``checked-contract`` over graph ``graph-1``."""
    ident = ac.identify(graph=EDGES, names=NAMES, query=ac.ResponseCurve("a", "y", grid=GRID))
    return external.response(
        ident,
        outcome_units="mmHg",
        population="target",
        graph_id="graph-1",
        contract_id="checked-contract",
        require_evidence=("factor:z",),
        require_assumptions=("ignorability",),
    )


def external_provider(**kwargs: Any) -> external.ProviderObject:
    fields: dict[str, Any] = {
        "provider_id": "lab",
        "object_id": "curve",
        "version": "v3",
        "snapshot": "snap-9",
        "request": "req-1",
        "meaning": "interventional_predictive",
        "capabilities": ("mean",),
    }
    return external.ProviderObject(**{**fields, **kwargs})


def external_response(**kwargs: Any) -> external.Response:
    fields: dict[str, Any] = {
        "provider": external_provider(),
        "values": EXTERNAL_VALUES,
        "evidence": ("factor:z",),
        "assumptions": ("ignorability",),
        "attested_by": "lab",
        "support": SUPPORT,
    }
    return external.Response(**{**fields, **kwargs})


def external_claim() -> external.BoundExternalClaim:
    return external_spec().bind(external_response())


def _quantity(variable: str, regime: str) -> ScientificQuantity:
    return ScientificQuantity(
        variable_id=variable,
        variable_name=variable,
        role="outcome",
        units="units",
        population_id="target",
        regime_id=regime,
        horizon=0,
        functional_id="outcome",
    )


COLUMNS = (_quantity("p", "do(a=1)"), _quantity("q", "do(a=1)"), _quantity("safe", "do(a=0)"))


def source_identity() -> DistributionIdentity:
    return DistributionIdentity(
        semantic="interventional_predictive",
        quantities=COLUMNS,
        alignment="joint",
        source_id="enumerated",
        provider_id="exact-law",
        rng_id="deterministic_exact",
        snapshot_id="enumeration-1",
        causal_contract_id="checked-contract",
    )


def decision_source() -> JointDistributionArtifact:
    draws = np.array([[a, b, 3.0] for a, b in zip(P, Q, strict=True)], dtype=np.float64)
    return JointDistributionArtifact(source_identity(), draws, calibration="exact")


def decision_contract() -> decision.Contract:
    """The ``P*Q`` contract of ``crates/antecedent-design/tests/decision_artifact.rs``."""
    return decision.Contract(
        actions=(
            decision.Action(
                "risky", inputs=(COLUMNS[0], COLUMNS[1]), utility=decision.x(0) * decision.x(1)
            ),
            decision.Action(
                "safe",
                inputs=(COLUMNS[2],),
                utility=decision.maximum(decision.x(0), 0.0),
                kind="policy",
            ),
        ),
        utility_units="units",
        criterion=decision.Criterion.expected_utility(),
        target_population="target",
        constraints=(
            decision.Constraint(
                "q-cap",
                decision.x(1),
                bound=5.0,
                units="units",
                min_probability=0.75,
                applies_to=("risky",),
            ),
        ),
    )


def joint_law_identity(
    *, semantic: str = "interventional_predictive", alignment: str = "joint", second: str = "y"
) -> DistributionIdentity:
    """The two-coordinate enumerated law's identity, written from constants."""
    quantities = tuple(
        ScientificQuantity(
            variable_id=name,
            variable_name=name,
            role="outcome",
            units="units",
            population_id="target",
            regime_id="do(a=1)",
            horizon=0,
            functional_id="outcome",
        )
        for name in ("x", second)
    )
    return DistributionIdentity(
        semantic=semantic,  # type: ignore[arg-type]
        quantities=quantities,
        alignment=alignment,  # type: ignore[arg-type]
        source_id="enumerated-law",
        provider_id="exact-law",
        rng_id="deterministic_exact",
        snapshot_id="law-snapshot",
        causal_contract_id="checked-contract",
    )


def joint_law() -> JointDistributionArtifact:
    """Two equally weighted aligned draws (0, 0) and (1, 2): means (1/2, 1), covariance 1/2."""
    draws = np.array([[0.0, 0.0], [1.0, 2.0]], dtype=np.float64)
    return JointDistributionArtifact(joint_law_identity(), draws, calibration="exact")


def _native_container(receipt: Any) -> bytes:
    """The study container a native producer wrote."""
    return bytes(
        container_bytes(
            receipt if isinstance(receipt, (bytes, bytearray, memoryview)) else receipt.artifact
        )
    )


def rust_built() -> dict[str, bytes]:
    """Each family's container, as the native producer writes it through the binding."""
    contract, source = decision_contract(), decision_source()
    wire = json.dumps(contract._wire())
    return {
        "external_claim": _native_container(external_claim()._native.export("claim")),
        "decision_contract": _native_container(
            _native.export_decision_contract(wire, "decision-contract")
        ),
        "decision_result": _native_container(
            _native.export_decision_result(wire, source._native, "decision-result")
        ),
        "decision_source": _native_container(source._native.export("source")),
        "joint_law": _native_container(joint_law()._native.export("joint-law")),
    }


def python_built() -> dict[str, bytes]:
    """Each family's container, as the Python API export returns it."""
    contract, source = decision_contract(), decision_source()
    return {
        "external_claim": bytes(external_claim().export(artifact_id="claim")),
        "decision_contract": bytes(contract.export(artifact_id="decision-contract")),
        "decision_result": bytes(
            require_success(contract.evaluate(source)).export(artifact_id="decision-result")
        ),
        "decision_source": bytes(source.export("source")),
        "joint_law": bytes(joint_law().export("joint-law")),
    }


def artifact_set() -> dict[str, bytes]:
    """Both surfaces' containers keyed ``rust_<family>.bin`` / ``py_<family>.bin``."""
    built = {f"rust_{k}.bin": v for k, v in rust_built().items()}
    built.update({f"py_{k}.bin": v for k, v in python_built().items()})
    return built
