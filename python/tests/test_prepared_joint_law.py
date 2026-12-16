"""Fresh and retained joint-law propagation must preserve all scientific commitments."""

import numpy as np
import pytest
from antecedent import Execution
from antecedent import joint_law_propagation as jl
from antecedent.errors import CausalCancelledError, CausalTypeError
from antecedent.outcomes import require_success
from antecedent.state import CancellationToken

from test_composed_uncertainty import _piece_draws
from test_joint_law_propagation import _artifact, _draws, _gaussian_pair


def cases():
    x, y, *_ = _gaussian_pair(256, 923)
    dx, dy = _draws(_artifact("joint-preparation", x, y))
    yield jl.aligned_functional, ("product", dx, dy, "product"), {}
    yield jl.spread, ("product", dx, dy, "product"), {}
    yield jl.aligned_linear, ("contrast", (1.0, -1.0), dx, dy), {}
    yield jl.aligned_linear_spread, ("contrast", (1.0, -1.0), dx, dy), {}
    yield jl.composed_exceedance, ("product", dx, dy, "product"), dict(threshold=1.0, cutoff=0.15)
    moments = [jl.MomentInput("a", "s1", 1.0), jl.MomentInput("b", "s2", 2.0)]
    for operation in (jl.linear_moments, jl.linear_moments_spread):
        yield (
            operation,
            ("contrast", moments, [1.0, -1.0], np.eye(2)),
            dict(dependence="declared_independent"),
        )
    yield (
        jl.mixture,
        (
            [
                jl.MixtureComponent("a", "s1", 0.25, 0.0, 1.0),
                jl.MixtureComponent("b", "s2", 0.75, 4.0, 4.0),
            ],
        ),
        {},
    )
    yield (
        jl.mixture_exceedance,
        ([jl.MixtureDraws("a", "s1", 0.25, x), jl.MixtureDraws("b", "s2", 0.75, y)],),
        dict(threshold=1.0),
    )
    mx = jl.PropagationDraws.independent_marginal("x", x, evidence_id="s1")
    my = jl.PropagationDraws.independent_marginal("y", y, evidence_id="s2")
    yield jl.dependence_envelope, ("sum", jl.EnvelopeQuery.sum_cdf(1.0), mx, my), {}
    yield (
        jl.correlation_range,
        ("sum", ("x", "s1"), ("y", "s2")),
        dict(x_mean=1.0, x_sd=2.0, y_mean=3.0, y_sd=0.5, rho_lo=-0.5, rho_hi=0.5),
    )
    pieces = [
        jl.MomentInput(role, role, 0.0, role=role)
        for role in ("source_sampling", "target_sampling", "transport_functional")
    ]
    yield (
        jl.transported_spread,
        (pieces, [1.0, 1.0, 1.0], np.eye(3)),
        dict(covariance_id="covariance"),
    )
    yield jl.transported_spread_aligned, _piece_draws("joint-prepared"), {}


def test_repeated_claims_and_cancellation():
    token = CancellationToken()
    token.cancel()
    covered = set()
    for operation, args, kwargs in cases():
        covered.add(operation)
        direct = require_success(operation(*args, **kwargs))
        plan = jl.prepare(operation, *args, **kwargs)
        with pytest.raises(CausalCancelledError):
            require_success(plan.run(execution=Execution(cancel=token)))
        for _ in range(2):
            claim = require_success(plan.run())
            assert claim is not direct
            assert claim.identity == direct.identity
            assert bytes(claim.export()) == bytes(direct.export()), operation
            assert claim.label == direct.label
    assert covered == set(jl._BUILDERS)


def test_snapshot_unknown_dependence_and_unregistered_callable():
    moments = [jl.MomentInput("a", "snap", 1.0), jl.MomentInput("b", "snap", 2.0)]
    covariance = np.eye(2)
    args = ("sum", moments, [1.0, 1.0], covariance)
    options = dict(dependence="covariance", covariance_id="cov")
    expected = require_success(jl.linear_moments(*args, **options))
    retained = jl.prepare(jl.linear_moments, *args, **options)
    for dependence in ("unknown", "declared_independent"):
        plan = jl.prepare(jl.linear_moments, *args, dependence=dependence)
        with pytest.raises(jl.JointLawPropagationRefusal) as fresh:
            require_success(jl.linear_moments(*args, dependence=dependence))
        with pytest.raises(jl.JointLawPropagationRefusal) as repeated:
            require_success(plan.run())
        assert fresh.value.reason_code == repeated.value.reason_code
        assert fresh.value.detail == repeated.value.detail
    moments.clear()
    covariance[:] = np.nan
    assert bytes(require_success(retained.run()).export()) == bytes(expected.export())
    with pytest.raises(CausalTypeError):
        jl.prepare(lambda: pytest.fail("unregistered callable executed"))


def test_preparation_does_not_pair_unrelated_artifacts():
    x, y, *_ = _gaussian_pair(256, 38)
    a, _ = _draws(_artifact("left", x, y))
    _, b = _draws(_artifact("right", x, y))
    with pytest.raises(jl.JointLawPropagationRefusal) as exc:
        jl.prepare(jl.aligned_functional, "product", a, b, "product")
    assert exc.value.reason_code == "joint_law_required"
