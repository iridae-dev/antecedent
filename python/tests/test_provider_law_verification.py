"""Verification of a conditional law a Python provider supplies.

The stand-in provider is a NumPy normal law: ``Y | x ~ Normal(0.5 x, 1)``. Its draws come from
the seed of each row, so a seeded call repeats and the oracle is arithmetic.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import mechanism_composition as mc
from antecedent import provider_law as pl
from antecedent.errors import CausalValueError
from antecedent.external import ExternalRefusal

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_OPERATIONS = ("mean", "sample", "cdf", "quantile", "log_probability")


def _uniform(words: np.ndarray) -> np.ndarray:
    return ((words >> np.uint64(11)).astype(np.float64) + 0.5) / 2.0**53


def _standard_normal(seeds: np.ndarray) -> np.ndarray:
    first = _uniform(seeds)
    second = _uniform(seeds * _GOLDEN)
    return np.sqrt(-2.0 * np.log(first)) * np.cos(2.0 * np.pi * second)


class Normal:
    """``Y | x ~ Normal(slope * x + bias, 1)``."""

    def __init__(self, slope: float = 0.5, bias: float = 0.0) -> None:
        self.slope = slope
        self.bias = bias

    def mean(self, parents):
        return self.slope * parents[0] + self.bias

    def sample(self, parents, seeds):
        return 0.5 * parents[0] + _standard_normal(seeds)


class Spy(Normal):
    """Records every operation looked up on it; the undeclared ones fail when called."""

    def __init__(self) -> None:
        super().__init__()
        object.__setattr__(self, "looked_up", [])

    def __getattribute__(self, name):
        if name in _OPERATIONS:
            object.__getattribute__(self, "looked_up").append(name)
        return object.__getattribute__(self, name)

    def cdf(self, parents, values):
        raise AssertionError("an undeclared distribution function was called")

    def quantile(self, parents, levels):
        raise AssertionError("an undeclared quantile function was called")

    def log_probability(self, parents, values):
        raise AssertionError("an undeclared log probability was called")


class Raising(Normal):
    def sample(self, parents, seeds):
        raise RuntimeError("the model server went away")


IDENTITY = pl.ProviderIdentity("stand-in", "y-given-x", "v1", "snapshot-1", "request-1")
PLAN = pl.ProbePlan(points_per_parent=5, draws=2048, seed=17, probe_range=(-2.0, 2.0))


def declaration(**changes):
    fields = {
        "identity": IDENTITY,
        "quantities": (mc.Quantity("Y", units="u", population_id="pop", role="outcome"),),
        "operations": ("mean", "sample"),
        "parents": ("X",),
    }
    fields.update(changes)
    return pl.ProviderLawDeclaration(**fields)


def form(slope: float) -> pl.ClosedForm:
    return pl.ClosedForm.linear_gaussian(
        intercept=0.0, coefficients=[slope], residual_variance=1.0
    )


def test_a_coherent_normal_law_verifies_and_carries_its_identity():
    law = pl.verify_provider_law(declaration(), Normal(), plan=PLAN)
    assert law.trust == "verified_extension"
    assert law.provider_identity == IDENTITY
    assert law.declaration_digest == declaration().digest()
    assert len(law.receipt_digest) == 64
    assert law.receipt_digest != law.declaration_digest


def test_a_change_to_a_declared_field_changes_the_declaration_digest():
    base = declaration().digest()
    assert declaration(operations=("mean", "sample", "cdf", "quantile")).digest() != base
    assert declaration(parent_domains=(pl.Support.interval(0.0, 1.0),)).digest() != base
    assert declaration(identity=pl.ProviderIdentity("other", "y", "v1", "s", "r")).digest() != base


def test_a_mean_that_disagrees_with_the_sampler_is_refused_naming_the_probe():
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(), Normal(bias=0.5), plan=PLAN)
    refusal = caught.value
    assert refusal.code == "external_verification_failed"
    assert refusal.detail == "external_object_verification.failed_probe"
    assert refusal.offending.startswith("moments")
    assert "X=" in refusal.offending
    assert refusal.expected is not None and refusal.supplied is not None


def test_an_undeclared_method_is_never_looked_up_or_called():
    spy = Spy()
    pl.verify_provider_law(declaration(), spy, plan=PLAN)
    assert set(spy.looked_up) == {"mean", "sample"}


def test_a_provider_that_raises_surfaces_as_the_provider_failure_refusal():
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(), Raising(), plan=PLAN)
    refusal = caught.value
    assert refusal.code == "callback_provider_unavailable"
    assert refusal.detail == "callback_protocol.provider_failed"
    assert refusal.offending == "sample"
    assert "the model server went away" in refusal.supplied


def test_a_provider_missing_a_declared_method_is_the_provider_failure_refusal():
    class OnlyMean:
        def mean(self, parents):
            return 0.5 * parents[0]

    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(), OnlyMean(), plan=PLAN)
    assert caught.value.detail == "callback_protocol.provider_failed"
    assert caught.value.offending == "sample"


def test_a_provider_returning_the_wrong_shape_is_refused():
    class Short(Normal):
        def sample(self, parents, seeds):
            return np.zeros(len(seeds) - 1)

    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(), Short(), plan=PLAN)
    assert caught.value.detail == "callback_protocol.provider_failed"
    assert "values for" in caught.value.supplied


def test_a_closed_form_is_presented_and_checked_against_the_provider():
    named = declaration(closed_form_digest=form(0.5).digest())
    law = pl.verify_provider_law(named, Normal(), plan=PLAN, closed_form=form(0.5))
    assert law.declaration_digest == named.digest()

    # The form has to be presented: the declaration names it by digest only.
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(named, Normal(), plan=PLAN)
    assert caught.value.detail == "external_object_verification.missing_probe"
    assert caught.value.offending == "closed_form_agreement"
    assert "closed_form" in (caught.value.remedy or "")

    # A form whose digest is not the declared one is another identity.
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(named, Normal(), plan=PLAN, closed_form=form(2.0))
    assert caught.value.detail == "provider_transport.identity_mismatch"
    assert caught.value.expected == form(0.5).digest()
    assert caught.value.supplied == form(2.0).digest()

    # A declaration that names a form the provider disagrees with fails the probe.
    wrong = declaration(closed_form_digest=form(2.0).digest())
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(wrong, Normal(), plan=PLAN, closed_form=form(2.0))
    assert caught.value.detail == "external_object_verification.failed_probe"
    assert caught.value.offending.startswith("closed_form_agreement")
    assert "X=" in caught.value.offending


def test_a_finite_table_form_has_a_digest_and_validates_its_numbers():
    table = pl.ClosedForm.finite_table(
        levels=["0", "1"], rows=[(["0"], [0.7, 0.3]), (["1"], [0.4, 0.6])]
    )
    assert len(table.digest()) == 64
    assert table.digest() != form(0.5).digest()
    with pytest.raises(ExternalRefusal):
        pl.ClosedForm.finite_table(levels=["0", "1"], rows=[(["0"], [0.7, 0.7])])
    with pytest.raises(ExternalRefusal):
        pl.ClosedForm.linear_gaussian(intercept=0.0, coefficients=[1.0], residual_variance=0.0)


def test_arguments_are_validated_as_typed_errors():
    with pytest.raises(CausalValueError):
        declaration(operations=("mean", "median"))
    with pytest.raises(CausalValueError):
        declaration(coupling="always")
    with pytest.raises(CausalValueError):
        declaration(parent_domains=("real", "real"))
    with pytest.raises(CausalValueError):
        pl.ProbePlan(draws=1)
    with pytest.raises(CausalValueError):
        pl.ProbePlan(probe_range=(1.0, 1.0))
    # A structurally invalid declaration is the library's refusal.
    with pytest.raises(ExternalRefusal):
        declaration(coupling="additive_residual").digest()
