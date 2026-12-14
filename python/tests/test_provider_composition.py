"""A verified provider law placed in a composed model, through the Python facade.

Hand-computed oracle. ``X = 1 + 2 e_X`` (declared linear), and the provider law is
``Y | x ~ Normal(0.5 + 2 x, 0.5^2)``:

* ``E[Y | do(X=2)] = 4.5`` and ``E[Y] = 0.5 + 2 E[X] = 2.5``; ``Var(Y | x) = 0.25``.
* Factual ``(X=1, Y=3.0)``: the residual is ``3.0 - 2.5 = 0.5``, so under ``do(X=2)`` the
  counterfactual ``Y`` is ``4.5 + 0.5 = 5.0``.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import mechanism_composition as mc
from antecedent import provider_composition as pc
from antecedent import provider_law as pl
from antecedent.errors import CausalTypeError
from antecedent.execution import Execution, ResourceLimits
from antecedent.mechanism_composition import MechanismCompositionRefusal

from _refusal import assert_registered_refusal

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)


def _uniform(words: np.ndarray) -> np.ndarray:
    return ((words >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53


def _standard_normal(seeds: np.ndarray) -> np.ndarray:
    first = _uniform(seeds)
    second = _uniform(seeds * _GOLDEN)
    return np.sqrt(-2.0 * np.log(first)) * np.cos(2.0 * np.pi * second)


class NormalLaw:
    """``Y | x ~ Normal(0.5 + 2 x, 0.5^2)``."""

    def mean(self, parents):
        return 0.5 + 2.0 * parents[0]

    def sample(self, parents, seeds):
        return 0.5 + 2.0 * parents[0] + 0.5 * _standard_normal(seeds)


def identity(version: str = "v1") -> pl.ProviderIdentity:
    return pl.ProviderIdentity("provider", "law", version, "snapshot", "request")


def provider_declaration(version="v1", **changes) -> pl.ProviderLawDeclaration:
    fields = {
        "identity": identity(version),
        "quantities": (mc.Quantity("Y", units="u", population_id="pop", role="outcome"),),
        "operations": ("sample", "mean"),
        "parents": ("X",),
        "coupling": "additive_residual",
        "residual_reference": (0.0,),
    }
    fields.update(changes)
    return pl.ProviderLawDeclaration(**fields)


def verified(declaration=None, seed=17) -> pl.VerifiedProviderLaw:
    return pl.verify_provider_law(
        declaration or provider_declaration(),
        NormalLaw(),
        plan=pl.ProbePlan(points_per_parent=5, draws=2048, seed=seed, probe_range=(-2.0, 2.0)),
    )


def quantity(variable: str) -> mc.Quantity:
    return mc.Quantity(
        variable,
        units="u",
        population_id="pop",
        role="outcome" if variable == "Y" else "treatment",
    )


def x_mechanism(intercept: float = 1.0) -> mc.Mechanism:
    return mc.Mechanism.declared_linear(
        mc.MechanismDeclaration(
            output=quantity("X"), parents=(), artifact_id="fit:X", evidence_id="data:X"
        ),
        intercept=intercept,
        sigma=2.0,
        coefficients={},
    )


def placement(law, **changes) -> pc.ProviderLawPlacement:
    return pc.ProviderLawPlacement(
        mc.MechanismDeclaration(
            output=quantity("Y"),
            parents=(quantity("X"),),
            artifact_id="overwritten",
            evidence_id="overwritten",
        ),
        law,
        **changes,
    )


def compose(law, mechanisms=None, **changes) -> pc.PreparedProviderComposition:
    fields = {
        "target_population_id": "pop",
        "edges": [("X", "Y")],
        "admit_declared_mechanisms": True,
    }
    fields.update(changes)
    return pc.compose_with_provider_laws(mechanisms or [x_mechanism()], [placement(law)], **fields)


def refused(call) -> MechanismCompositionRefusal:
    with pytest.raises(MechanismCompositionRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def expect(error, code: str, detail: str) -> None:
    assert error.reason_code == code, (error.reason_code, str(error))
    assert error.details == (detail,), (error.details, str(error))


def test_a_verified_law_runs_under_observation_and_intervention_and_matches_hand_values():
    law = verified()
    composition = compose(law)
    assert composition.variables == ("X", "Y")
    assert composition.provider_variables == ("Y",)

    rows = 20_000
    observed = composition.sample(n_rows=rows, execution=Execution(seed=5))
    assert observed["X"].mean() == pytest.approx(1.0, abs=0.1)
    assert observed["Y"].mean() == pytest.approx(2.5, abs=0.2)
    residual = observed["Y"] - (0.5 + 2.0 * observed["X"])
    assert abs(residual.mean()) < 0.02
    assert residual.var() == pytest.approx(0.25, abs=0.02)

    intervened = composition.interventional_mean(
        "Y", {"X": 2.0}, n_rows=rows, execution=Execution(seed=5)
    )
    assert intervened.draws == rows
    assert 0.0 < intervened.standard_error < 0.01
    assert abs(intervened.mean - 4.5) < 5.0 * intervened.standard_error
    held = composition.sample({"X": 2.0}, n_rows=10)
    assert np.all(held["X"] == 2.0)
    # The seed fixes the table.
    again = composition.sample(n_rows=50, execution=Execution(seed=5))
    assert np.array_equal(
        again["Y"], composition.sample(n_rows=50, execution=Execution(seed=5))["Y"]
    )

    # The declared mean evaluated at stated parents is exact.
    assert list(composition.conditional("Y", "mean", {"X": 2.0})) == [4.5]
    # The additive coupling carries the factual residual into the other world.
    assert composition.counterfactual({"X": 1.0, "Y": 3.0}, {"X": 2.0}) == {"X": 2.0, "Y": 5.0}

    # The result keeps the provider identity, what one draw means and the trust.
    assert intervened.plan_identity == composition.plan_identity
    (origin,) = intervened.providers
    assert origin.variable == "Y" and origin.identity == identity()
    assert origin.declaration_digest == law.declaration_digest
    assert origin.receipt_digest == law.receipt_digest
    assert origin.trust == "exact_request_verified"
    assert origin.operations == ("sample", "mean")
    assert composition.provider_origins == (origin,)


def test_an_operation_the_law_did_not_declare_is_a_typed_refusal():
    composition = compose(verified())
    for operation, arguments in (("quantile", [0.5]), ("cdf", [4.5]), ("log_probability", [4.5])):
        error = refused(
            lambda op=operation, args=arguments: composition.conditional("Y", op, {"X": 2.0}, args)
        )
        expect(
            error,
            "external_capability_missing",
            reason_details.mechanism_composition.PROVIDER_LAW_OPERATION_UNDECLARED,
        )
        assert "Y" in str(error)
    with pytest.raises(CausalTypeError):
        composition.conditional("Y", "median", {"X": 2.0})


def test_a_law_not_verified_for_the_exact_request_is_refused():
    law = verified()
    other_request = pl.ProviderIdentity("provider", "law", "v1", "snapshot", "another request")
    error = refused(
        lambda: pc.compose_with_provider_laws(
            [x_mechanism()],
            [placement(law, expected_identity=other_request)],
            target_population_id="pop",
            edges=[("X", "Y")],
            admit_declared_mechanisms=True,
        )
    )
    expect(
        error,
        "external_verification_failed",
        reason_details.provider_transport.RECEIPT_DOES_NOT_COVER,
    )
    wrong_quantity = pc.ProviderLawPlacement(
        mc.MechanismDeclaration(
            output=quantity("Z"),
            parents=(quantity("X"),),
            artifact_id="overwritten",
            evidence_id="overwritten",
        ),
        law,
    )
    error = refused(
        lambda: pc.compose_with_provider_laws(
            [x_mechanism()],
            [wrong_quantity],
            target_population_id="pop",
            edges=[("X", "Z")],
            admit_declared_mechanisms=True,
        )
    )
    expect(
        error, "external_binding_mismatch", reason_details.provider_transport.QUANTITY_NOT_DECLARED
    )
    with pytest.raises(CausalTypeError):
        pc.compose_with_provider_laws([x_mechanism()], [], target_population_id="pop", edges=[])


def test_the_plan_identity_follows_the_declaration_and_the_receipt_and_nothing_else():
    base = compose(verified())
    again = compose(verified())
    assert base.plan_identity == again.plan_identity and base.identity == again.identity

    other_declaration = compose(verified(provider_declaration("v2")))
    assert other_declaration.plan_identity != base.plan_identity
    assert other_declaration.identity != base.identity

    first, second = verified(seed=17), verified(seed=18)
    assert first.declaration_digest == second.declaration_digest
    assert first.receipt_digest != second.receipt_digest
    other_receipt = compose(second)
    assert other_receipt.plan_identity != base.plan_identity

    # A number of the linear mechanism is not part of the plan, and is part of the identity.
    shifted = compose(verified(), [x_mechanism(1.5)])
    assert shifted.plan_identity == base.plan_identity
    assert shifted.identity != base.identity


def test_a_small_budget_refuses_with_the_resource_limit_and_the_registered_detail():
    composition = compose(verified())
    tight = Execution(limits=ResourceLimits(memory_bytes=1_024))
    error = refused(lambda: composition.sample(n_rows=10_000, execution=tight))
    expect(
        error,
        "execution_resource_limit",
        reason_details.mechanism_composition.PROVIDER_LAW_RESOURCE_REFUSED,
    )
    error = refused(
        lambda: composition.interventional_mean("Y", {"X": 2.0}, n_rows=10_000, execution=tight)
    )
    assert error.details == (reason_details.mechanism_composition.PROVIDER_LAW_RESOURCE_REFUSED,)
    # The same run under the default budget is fine.
    assert composition.sample(n_rows=1_000)["Y"].shape == (1_000,)


def test_a_value_outside_the_declared_region_is_refused_and_never_evaluated():
    declaration = provider_declaration(parent_domains=(pl.Support.interval(0.0, 1.0),))
    composition = compose(verified(declaration))
    assert composition.sample({"X": 0.5}, n_rows=100)["X"].shape == (100,)
    region = reason_details.mechanism_composition.PROVIDER_LAW_REGION_VIOLATED
    expect(
        refused(lambda: composition.sample({"X": 5.0}, n_rows=100)), "route_not_supported", region
    )
    expect(refused(lambda: composition.sample(n_rows=100)), "route_not_supported", region)
    expect(
        refused(lambda: composition.conditional("Y", "mean", {"X": -1.0})),
        "route_not_supported",
        region,
    )


def test_what_an_executed_law_cannot_honour_is_refused_not_ignored():
    law = verified()
    composition = compose(law)
    error = refused(
        lambda: compose(
            law,
            dependence=mc.Dependence.aligned_joint_law(
                "joint", parameters=[], covariance=[], meaning="posterior"
            ),
        )
    )
    expect(
        error,
        "route_not_supported",
        reason_details.mechanism_composition.PROVIDER_LAW_INPUT_NOT_HONOURED,
    )
    # The interval is the central interval of the law of Y under do(X=1), N(2.5, 0.5^2): bounds
    # 2.5 -/+ 1.96 * 0.5 = 1.52 and 3.48. The quantile of 20_000 draws at 0.025 has standard error
    # sqrt(.025 * .975 / 20_000) / (phi(1.96) / 0.5) = 0.0095, so 0.06 is over six of them.
    contrast = mc.MeanContrast.mean_at("Y", {"X": 1.0})
    interval = composition.interval(contrast, 0.95, draws=20_000)
    assert abs(interval.point - 2.5) < 0.06
    assert abs(interval.lower - 1.52) < 0.06
    assert abs(interval.upper - 3.48) < 0.06
    assert interval.standard_error == 0.0
    assert interval.calibration["status"] == "not_measured"
    assert interval.method == "declared_law_quantile"
    assert interval.premise == "provider_law_is_the_law_of_its_quantity"
    assert interval.interval.point == interval.point
    error = refused(lambda: composition.interval(contrast, 1.5))
    assert error.details == (reason_details.mechanism_composition.INTERVAL_INVALID,)


def test_a_composition_reads_the_closed_form_the_law_was_verified_against():
    # Y | x ~ Normal(0.5 + 2 x, 0.5^2). The composition reports the residual standard deviation.
    form = pl.ClosedForm.linear_gaussian(
        intercept=0.5, coefficients=[2.0], residual_variance=0.25
    )
    named = provider_declaration(closed_form_digest=form.digest())
    law = pl.verify_provider_law(
        named,
        NormalLaw(),
        plan=pl.ProbePlan(points_per_parent=5, draws=2048, seed=17, probe_range=(-2.0, 2.0)),
        closed_form=form,
    )
    composition = compose(law)
    read = composition.closed_form("Y")
    assert isinstance(read, pc.LinearGaussianForm)
    assert read.intercept == 0.5
    assert read.sigma == 0.5
    assert read.coefficients == (("X", 2.0),)
    error = refused(composition.into_closed_form_composition)
    expect(
        error,
        "mechanism_composition_incoherent",
        reason_details.mechanism_composition.PROVIDER_LAW_ORIGIN_NOT_PRESERVED,
    )

    without = compose(verified())
    error = refused(lambda: without.closed_form("Y"))
    expect(
        error,
        "route_not_supported",
        reason_details.mechanism_composition.PROVIDER_LAW_CLOSED_FORM_ABSENT,
    )
    error = refused(without.into_closed_form_composition)
    expect(
        error,
        "route_not_supported",
        reason_details.mechanism_composition.PROVIDER_LAW_CLOSED_FORM_ABSENT,
    )


def test_a_counterfactual_needs_a_declared_coupling():
    uncoupled = provider_declaration(coupling="none", residual_reference=None)
    composition = compose(verified(uncoupled))
    # Forward draws and interventions work without a coupling.
    assert composition.sample({"X": 2.0}, n_rows=100)["Y"].shape == (100,)
    error = refused(lambda: composition.counterfactual({"X": 1.0, "Y": 3.0}, {"X": 2.0}))
    expect(
        error,
        "route_not_supported",
        reason_details.mechanism_composition.PROVIDER_LAW_COUPLING_UNDECLARED,
    )
