"""Verification of a conditional law a Python provider supplies.

The stand-in provider is a NumPy normal law: ``Y | x ~ Normal(0.5 x, 1)``. Its draws come from
the seed of each row, so a seeded call repeats and the oracle is arithmetic.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import mechanism_composition as mc
from antecedent import provider_law as pl
from antecedent.errors import CausalResourceError, CausalValueError
from antecedent.execution import Execution, ResourceLimits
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
    return pl.ClosedForm.linear_gaussian(intercept=0.0, coefficients=[slope], residual_variance=1.0)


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
    assert refusal.detail == reason_details.external_object_verification.FAILED_PROBE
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
    assert refusal.detail == reason_details.callback_protocol.PROVIDER_FAILED
    assert refusal.offending == "sample"
    assert "the model server went away" in refusal.supplied


def test_a_provider_missing_a_declared_method_is_the_provider_failure_refusal():
    class OnlyMean:
        def mean(self, parents):
            return 0.5 * parents[0]

    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(), OnlyMean(), plan=PLAN)
    assert caught.value.detail == reason_details.callback_protocol.PROVIDER_FAILED
    assert caught.value.offending == "sample"


def test_a_provider_returning_the_wrong_shape_is_refused():
    class Short(Normal):
        def sample(self, parents, seeds):
            return np.zeros(len(seeds) - 1)

    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(), Short(), plan=PLAN)
    assert caught.value.detail == reason_details.callback_protocol.PROVIDER_FAILED
    assert "values for" in caught.value.supplied


def test_a_closed_form_is_presented_and_checked_against_the_provider():
    named = declaration(closed_form_digest=form(0.5).digest())
    law = pl.verify_provider_law(named, Normal(), plan=PLAN, closed_form=form(0.5))
    assert law.declaration_digest == named.digest()

    # The form has to be presented: the declaration names it by digest only.
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(named, Normal(), plan=PLAN)
    assert caught.value.detail == reason_details.external_object_verification.MISSING_PROBE
    assert caught.value.offending == "closed_form_agreement"
    assert "closed_form" in (caught.value.remedy or "")

    # A form whose digest is not the declared one is another identity.
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(named, Normal(), plan=PLAN, closed_form=form(2.0))
    assert caught.value.detail == reason_details.provider_transport.IDENTITY_MISMATCH
    assert caught.value.expected == form(0.5).digest()
    assert caught.value.supplied == form(2.0).digest()

    # A declaration that names a form the provider disagrees with fails the probe.
    wrong = declaration(closed_form_digest=form(2.0).digest())
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(wrong, Normal(), plan=PLAN, closed_form=form(2.0))
    assert caught.value.detail == reason_details.external_object_verification.FAILED_PROBE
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


# --- laws that answer every operation ---------------------------------------------------------

_NORMAL = NormalDist()
_FAILED_PROBE = reason_details.external_object_verification.FAILED_PROBE


def _inverse_normal(levels) -> np.ndarray:
    return np.array([_NORMAL.inv_cdf(min(max(float(p), 1e-16), 1.0 - 1e-16)) for p in levels])


class Gaussian:
    """``Y | x ~ Normal(0.5 x, (1 + growth |x|)^2)`` answering all but the log probability.

    A draw is the quantile at the uniform of its seed, so the sampler and the quantile function
    agree as a rank-preserving law requires. Every call is recorded.
    """

    def __init__(self, growth: float = 0.0, quantile_skew: float = 0.0) -> None:
        self.growth = growth
        self.quantile_skew = quantile_skew
        self.calls: list[str] = []

    def _scale(self, x):
        return 1.0 + self.growth * np.abs(x)

    def mean(self, parents):
        self.calls.append("mean")
        return 0.5 * parents[0]

    def sample(self, parents, seeds):
        self.calls.append("sample")
        x = parents[0]
        return 0.5 * x + self._scale(x) * _inverse_normal(_uniform(seeds))

    def cdf(self, parents, values):
        self.calls.append("cdf")
        x = parents[0]
        return np.array(
            [
                _NORMAL.cdf((value - 0.5 * point) / scale)
                for point, value, scale in zip(x, values, self._scale(x), strict=True)
            ]
        )

    def quantile(self, parents, levels):
        self.calls.append("quantile")
        x = parents[0]
        skew = np.where(levels > 0.5, self.quantile_skew, 0.0)
        return 0.5 * x + self._scale(x) * _inverse_normal(levels) + skew


class Bernoulli:
    """``Y | x ~ Bernoulli(0.2 + 0.6 x)`` for ``x`` in ``[0, 1]``, with every operation."""

    log_offset = 0.0

    @staticmethod
    def _p(x):
        return 0.2 + 0.6 * x

    def mean(self, parents):
        return self._p(parents[0])

    def sample(self, parents, seeds):
        return (_uniform(seeds) > 1.0 - self._p(parents[0])).astype(np.float64)

    def cdf(self, parents, values):
        p = self._p(parents[0])
        return np.where(values < 0.0, 0.0, np.where(values < 1.0, 1.0 - p, 1.0))

    def quantile(self, parents, levels):
        return (levels > 1.0 - self._p(parents[0])).astype(np.float64)

    def log_probability(self, parents, values):
        p = self._p(parents[0])
        return np.where(values > 0.5, np.log(p), np.log(1.0 - p)) + self.log_offset


def _poisson_cdf(rate: float, count: float) -> float:
    if count < 0.0:
        return 0.0
    term, total = math.exp(-rate), 0.0
    for i in range(int(count) + 1):
        total += term
        term *= rate / (i + 1)
    return min(total, 1.0)


def _poisson_quantile(rate: float, level: float) -> float:
    count = 0.0
    while count < 1000.0 and _poisson_cdf(rate, count) < level:
        count += 1.0
    return count


class Poisson:
    """``Y | x ~ Poisson(1 + x)`` for ``x`` in ``[0, 3]``, with every operation."""

    def mean(self, parents):
        return 1.0 + parents[0]

    def sample(self, parents, seeds):
        draws = _uniform(seeds)
        return np.array(
            [_poisson_quantile(1.0 + x, u) for x, u in zip(parents[0], draws, strict=True)]
        )

    def cdf(self, parents, values):
        return np.array(
            [_poisson_cdf(1.0 + x, math.floor(v)) for x, v in zip(parents[0], values, strict=True)]
        )

    def quantile(self, parents, levels):
        return np.array(
            [_poisson_quantile(1.0 + x, p) for x, p in zip(parents[0], levels, strict=True)]
        )

    def log_probability(self, parents, values):
        def one(x, k):
            rate = 1.0 + x
            return k * math.log(rate) - rate - sum(math.log(i) for i in range(2, int(k) + 1))

        return np.array([one(x, v) for x, v in zip(parents[0], values, strict=True)])


_OPERATIONS_BY_COUPLING = {
    "none": {"operations": ("mean", "sample", "cdf", "quantile")},
    "additive_residual": {"operations": ("mean", "sample"), "residual_reference": (0.0,)},
    "rank_preserving": {"operations": ("mean", "sample", "cdf", "quantile")},
}


@pytest.mark.parametrize("coupling", list(_OPERATIONS_BY_COUPLING))
def test_a_coherent_law_verifies_under_each_coupling_kind(coupling):
    law = pl.verify_provider_law(
        declaration(coupling=coupling, **_OPERATIONS_BY_COUPLING[coupling]), Gaussian(), plan=PLAN
    )
    assert law.trust == "verified_extension"
    assert law.observation_origin == "library_run"
    assert law.declaration.coupling == coupling


def test_a_scale_that_grows_with_the_parent_fails_an_additive_coupling_only():
    kind = "additive_residual"
    additive = declaration(coupling=kind, **_OPERATIONS_BY_COUPLING[kind])
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(additive, Gaussian(growth=1.0), plan=PLAN)
    assert caught.value.detail == _FAILED_PROBE
    assert caught.value.offending.startswith("moments")
    assert "parent-independence" in caught.value.offending

    ranked = declaration(coupling="rank_preserving", **_OPERATIONS_BY_COUPLING["rank_preserving"])
    law = pl.verify_provider_law(ranked, Gaussian(growth=1.0), plan=PLAN)
    assert law.trust == "verified_extension"


def test_a_quantile_function_that_does_not_invert_the_distribution_function_is_refused():
    ranked = declaration(coupling="rank_preserving", **_OPERATIONS_BY_COUPLING["rank_preserving"])
    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(ranked, Gaussian(quantile_skew=0.4), plan=PLAN)
    assert caught.value.detail == _FAILED_PROBE
    assert caught.value.offending.startswith("normalization")
    assert "X=" in caught.value.offending


_BERNOULLI = {
    "operations": _OPERATIONS,
    "coupling": "rank_preserving",
    "parent_domains": (pl.Support.interval(0.0, 1.0),),
    "output_support": pl.Support.binary(),
}
_POISSON = {
    "operations": _OPERATIONS,
    "coupling": "rank_preserving",
    "parent_domains": (pl.Support.interval(0.0, 3.0),),
    "output_support": pl.Support.non_negative(),
    "integer_valued": True,
}


def test_discrete_and_integer_valued_laws_verify_through_every_operation():
    bernoulli = pl.verify_provider_law(declaration(**_BERNOULLI), Bernoulli(), plan=PLAN)
    assert bernoulli.observation_origin == "library_run"
    poisson = pl.verify_provider_law(declaration(**_POISSON), Poisson(), plan=PLAN)
    assert poisson.declaration.integer_valued
    continuous = declaration(**{**_POISSON, "integer_valued": False})
    assert poisson.declaration_digest != continuous.digest()


def test_a_log_probability_that_does_not_sum_to_one_is_refused():
    class Scaled(Bernoulli):
        log_offset = 0.1

    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(**_BERNOULLI), Scaled(), plan=PLAN)
    assert caught.value.detail == _FAILED_PROBE
    # The scaled mass at a level disagrees with the jump of the distribution function, which
    # the known-truth probe compares before the mass is summed.
    assert caught.value.offending.startswith("known_truth")
    assert "jump of the distribution function" in caught.value.offending


def test_a_count_law_that_returns_fractions_is_refused():
    class Fractional(Poisson):
        def sample(self, parents, seeds):
            return super().sample(parents, seeds) + 0.5

    with pytest.raises(ExternalRefusal) as caught:
        pl.verify_provider_law(declaration(**_POISSON), Fractional(), plan=PLAN)
    assert caught.value.detail == _FAILED_PROBE


# --- limits, seeds, re-verification and the origin of the observations --------------------------


def test_probe_buffers_above_the_memory_limit_are_refused_before_the_provider_runs():
    provider = Gaussian()
    tight = Execution(limits=ResourceLimits(memory_bytes=64))
    with pytest.raises(CausalResourceError) as caught:
        pl.verify_provider_law(declaration(), provider, plan=PLAN, execution=tight)
    assert isinstance(caught.value, ExternalRefusal)
    assert caught.value.reason_code == "execution_resource_limit"
    assert caught.value.detail == reason_details.mechanism_composition.PROVIDER_LAW_RESOURCE_REFUSED
    assert provider.calls == []


def test_an_explicit_plan_seed_wins_and_an_absent_one_follows_the_execution():
    explicit = pl.ProbePlan(points_per_parent=5, draws=2048, seed=17, probe_range=(-2.0, 2.0))
    unseeded = pl.ProbePlan(points_per_parent=5, draws=2048, probe_range=(-2.0, 2.0))
    assert unseeded.seed is None

    def receipt(plan, seed):
        return pl.verify_provider_law(
            declaration(), Normal(), plan=plan, execution=Execution(seed=seed)
        ).receipt_digest

    # An explicit seed is the draws' seed whatever the execution's.
    assert receipt(explicit, 3) == receipt(explicit, 4)
    # Without one the execution's seed is the draws' seed.
    assert receipt(unseeded, 17) == receipt(explicit, 4)
    assert receipt(unseeded, 17) != receipt(unseeded, 18)


def test_a_reloaded_provider_is_verified_afresh_against_the_same_declaration():
    law = pl.verify_provider_law(declaration(), Normal(), plan=PLAN)
    again = law.reverify(Normal(), plan=PLAN)
    assert again.declaration_digest == law.declaration_digest
    assert again.receipt_digest == law.receipt_digest
    assert again.observation_origin == "library_run"
    assert again.provider_identity == law.provider_identity

    # A provider that no longer agrees with its declaration is refused on the same probes.
    with pytest.raises(ExternalRefusal) as caught:
        law.reverify(Normal(bias=0.5), plan=PLAN)
    assert caught.value.detail == _FAILED_PROBE
    assert caught.value.offending.startswith("moments")


def test_a_changed_declaration_is_not_this_law_and_cannot_be_reverified_as_it():
    law = pl.verify_provider_law(declaration(), Normal(), plan=PLAN)
    other = declaration(parent_domains=(pl.Support.interval(0.0, 1.0),))
    with pytest.raises(ExternalRefusal) as caught:
        law.reverify(Normal(), declaration=other, plan=PLAN)
    assert caught.value.reason_code == "external_binding_mismatch"
    assert caught.value.detail == reason_details.provider_transport.IDENTITY_MISMATCH
    assert caught.value.expected == law.declaration_digest
    assert caught.value.supplied == other.digest()


def test_reverification_keeps_the_closed_form_the_law_was_verified_with():
    named = declaration(closed_form_digest=form(0.5).digest())
    law = pl.verify_provider_law(named, Normal(), plan=PLAN, closed_form=form(0.5))
    assert law.reverify(Normal(), plan=PLAN).declaration_digest == named.digest()
    # The closed form is still checked: a provider that departs from it fails that probe.
    with pytest.raises(ExternalRefusal) as caught:
        law.reverify(Normal(slope=2.0), plan=PLAN)
    assert caught.value.detail == _FAILED_PROBE


def test_the_origin_of_the_observations_is_read_only():
    law = pl.verify_provider_law(declaration(), Normal(), plan=PLAN)
    assert law.observation_origin == "library_run"
    with pytest.raises(AttributeError):
        law.observation_origin = "caller_reported"  # type: ignore[misc]
