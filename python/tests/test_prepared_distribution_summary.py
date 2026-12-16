"""Checked publication of moments, exceedance and posterior intervals."""

from __future__ import annotations

from dataclasses import replace
from struct import pack

import numpy as np
import pytest
from antecedent import CancellationToken, Execution, ResourceLimits
from antecedent import joint_distribution as jd
from antecedent.artifacts import artifact_identity
from antecedent.errors import CausalCancelledError, CausalResourceError, CausalSerializationError

from test_joint_distribution_artifact import identity as outcome_identity
from test_joint_law_propagation import _artifact, _gaussian_pair


def test_prepared_moments_match_native_bits_and_keep_the_retained_identity_check() -> None:
    x, y, _, _ = _gaussian_pair(1024, 87)
    law = jd.JointDistributionArtifact(outcome_identity(), np.column_stack((x, y)))
    expected = pack(
        "4d", law.mean(0), law.mean(1), law.covariance(0, 1), law.joint_product_expectation(0, 1)
    )
    above = float(np.count_nonzero(x > x[5])) / len(x)
    assert jd.prepare_exceedance(law, 0, x[5]).run() == above
    assert pack("5d", *jd.prepare_moments(law, exceedance=(0, x[5])).run()) == expected + pack(
        "d", above
    )
    assert pack("4d", *jd.prepare_moments(law).run()) == expected

    data = bytes(law.export("fixture"))
    for retained in (None, artifact_identity(data)):
        program = jd.prepare_loaded_moments(
            data, expected_identity=law.identity, retained_identity=retained
        )
        assert program.acceptance is not None and program.acceptance.identity_bound
        assert program._artifact_bytes == data
        assert pack("4d", *program.run()) == expected
        with pytest.raises(CausalResourceError):
            program.run(execution=Execution(limits=ResourceLimits(memory_bytes=1)))
        assert pack("4d", *program.run()) == expected
    with pytest.raises(CausalSerializationError):
        jd.prepare_loaded_moments(
            data, expected_identity=law.identity, retained_identity=artifact_identity(b"other")
        )
    with pytest.raises(CausalSerializationError):
        jd.prepare_loaded_moments(
            data, expected_identity=replace(law.identity, source_id="different")
        )


@pytest.mark.parametrize("semantic", ["parameter_posterior", "causal_functional_posterior"])
def test_prepared_interval_checks_meaning_and_uses_equal_tails(
    semantic: jd.DistributionMeaning,
) -> None:
    x = np.arange(9, dtype=np.float64)
    law = _artifact("predictive", x, -x)
    with pytest.raises(CausalSerializationError):
        jd.prepare_posterior_interval(law, 0, 0.5).run()

    posterior = jd.JointDistributionArtifact(
        replace(law.identity, semantic=semantic), np.column_stack((x, -x))
    )
    program = jd.prepare_posterior_interval(posterior, 0, 0.5)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        program.run(execution=Execution(cancel=token))
    assert program.run() == (2.0, 6.0)
    with pytest.raises(CausalSerializationError):
        jd.prepare_exceedance(posterior, 0, 0.0).run()


def test_prepared_moments_keep_weights_support_and_alignment() -> None:
    x = np.array([0.0, 1.0])
    draws = np.column_stack((x, 2 * x))
    identity = outcome_identity()
    weighted = jd.JointDistributionArtifact(identity, draws, weights=(1.0, 3.0))
    assert jd.prepare_moments(weighted, exceedance=(0, 0.0)).run() == (0.75, 1.5, 0.375, 1.5, 0.75)
    masked = jd.JointDistributionArtifact(identity, draws, supported=(True, False))
    marginals = jd.JointDistributionArtifact(
        replace(identity, alignment="independent_marginals"), draws
    )
    for law in (masked, marginals):
        with pytest.raises(CausalSerializationError):
            jd.prepare_moments(law).run()
