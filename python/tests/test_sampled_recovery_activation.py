"""Prepared public candidate lifecycle, with independent whole-row recovery algebra.

These are release-acceptance preparations in a measurement-internal wheel. They
do not measure coverage or activate a default release route.
"""

import itertools
import json
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from antecedent import Admg, _native
from antecedent import _reason_details as reason_details
from antecedent.errors import (
    CausalError,
    CausalResourceError,
    CausalSerializationError,
    CausalTypeError,
    CausalValueError,
)
from antecedent.execution import Execution, ResourceLimits
from antecedent.transport import advanced as transport
from antecedent.transport._advanced_producers import _sampled_observation_recovery_candidate

from test_observation_recovery import catalog, graph, query


def rows():
    """Frozen confounded missingness SCM, probabilities enumerated independently."""
    probabilities = Counter()
    bern = lambda p, value: p if value else 1 - p  # noqa: E731
    for t, y, z, rt, ry in itertools.product((0, 1), repeat=5):
        p = (
            bern(0.4, z)
            * bern((0.3, 0.7)[z], t)
            * bern(((0.2, 0.5), (0.6, 0.8))[t][z], y)
            * bern((0.5, 0.8)[z], rt)
            * bern((0.6, 0.9)[t], ry)
        )
        probabilities[(rt | (ry << 1), (rt & t) | ((ry & y) << 1), z)] += p
    counts = {pattern: round(2000 * p) for pattern, p in sorted(probabilities.items())}
    counts[max(counts, key=counts.get)] += 2000 - sum(counts.values())
    result = []
    for pattern, n in counts.items():
        offset = len(result)
        result.extend((offset + i, *pattern) for i in range(n))
    return result


def oracle(sample):
    """Empirical complete-case cell / observed response ratios, then backdoor mean."""
    counts = Counter(tuple(row[1:]) for row in sample)
    n = len(sample)
    rt_by_z = [
        sum(c for (r, _, z0), c in counts.items() if z0 == z and r & 1)
        / sum(c for (_, _, z0), c in counts.items() if z0 == z)
        for z in (0, 1)
    ]
    ry_by_t = [
        sum(c for (r, p, _), c in counts.items() if r & 1 and p & 1 == t and r & 2)
        / sum(c for (r, p, _), c in counts.items() if r & 1 and p & 1 == t)
        for t in (0, 1)
    ]
    law = np.array(
        [
            counts[(3, t | (y << 1), z)] / n / rt_by_z[z] / ry_by_t[t]
            for t, y, z in itertools.product((0, 1), repeat=3)
        ]
    ).reshape(2, 2, 2)
    z_mass = law.sum(axis=(0, 1)) / law.sum()
    y_given_tz = law[:, 1, :] / law.sum(axis=1)
    effect = np.dot(z_mass, y_given_tz[1] - y_given_tz[0])
    return law.ravel(), effect


def mix(value):
    """Reference SplitMix64 finalizer; only the primitive RNG is shared mathematically."""
    mask = (1 << 64) - 1
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def resample(sample, replicate, seed):
    gamma, mask = 0x9E3779B97F4A7C15, (1 << 64) - 1
    state = mix(((seed ^ mix(replicate + 1)) + gamma) & mask)
    result = []
    for _ in sample:
        state = (state + gamma) & mask
        result.append(sample[(mix(state) * len(sample)) >> 64])
    return result


def produce(*, seed=7, sample=None, declaration=None, snapshot="snap-1", execution=None):
    stage = transport.identify_observation_recovery(
        graph=graph(),
        query=query(),
        catalog=catalog(),
        effect_outcomes=["y"],
        effect_treatments=["t"],
    )
    return _sampled_observation_recovery_candidate(
        stage=stage,
        query=query() if declaration is None else declaration,
        rows=rows() if sample is None else sample,
        snapshot=snapshot,
        replicates=2000,
        interval_method="bootstrap_bca",
        seed=seed,
        execution=execution,
    )


def test_public_sampled_recovery_whole_method_matches_independent_oracle(tmp_path):
    sample = rows()
    result = produce(sample=sample)
    law, point = oracle(sample)
    evidence = result.inspect()
    assert result.calibration == "not_measured"
    assert result.level == 0.95
    assert result.effect == pytest.approx(point, abs=1e-12)
    assert result.effect == pytest.approx(0.36, abs=0.01)
    assert evidence["result"]["recovered"]["probabilities"] == pytest.approx(law, abs=1e-12)
    replicate_laws, effects = zip(
        *(oracle(resample(sample, r, 7)) for r in range(2000)), strict=True
    )
    assert evidence["result"]["failed_replicates"] == 0
    assert evidence["result"]["replicate_effects"] == pytest.approx(effects, abs=1e-12)
    assert result.interval == pytest.approx(
        np.quantile(effects, evidence["receipt"]["bca"]["adjusted_probabilities"]), abs=1e-12
    )
    assert result.effect_standard_error == pytest.approx(np.std(effects, ddof=1), abs=1e-12)
    assert evidence["result"]["recovered_cell_covariance"] == pytest.approx(
        np.cov(np.array(replicate_laws).T, ddof=1).ravel(), abs=1e-12
    )
    artifact = tmp_path / "recovery.cbor"
    artifact.write_bytes(bytes(result.export()))
    identity = result.expected_identity
    script = """
import json, pathlib, sys
from antecedent.transport.advanced import SampledRecoveryCandidate, SampledRecoveryIdentity
result=SampledRecoveryCandidate.load(pathlib.Path(sys.argv[1]).read_bytes(),
    expected=SampledRecoveryIdentity(sys.argv[2],sys.argv[3]))
print(json.dumps(result.inspect(),sort_keys=True))
"""
    replayed = subprocess.check_output(
        [
            sys.executable,
            "-c",
            script,
            str(artifact),
            identity.premises_digest,
            identity.data_digest,
        ],
        text=True,
    )
    assert json.loads(replayed) == evidence


def test_changed_seed_or_rows_cannot_replace_retained_artifact_identity():
    original = produce()
    sample = rows()
    sample[0] = (sample[0][0], 3, 0, 0)
    for changed in (produce(seed=8), produce(sample=sample)):
        with pytest.raises(CausalValueError, match="identity"):
            transport.SampledRecoveryCandidate.load(
                bytes(changed.export()), expected=original.expected_identity
            )


def test_reordered_query_roles_and_bits_preserve_original_canonical_authority():
    original = produce()
    swapped = [
        (row_id, ((r & 1) << 1) | ((r >> 1) & 1), ((p & 1) << 1) | ((p >> 1) & 1), full)
        for row_id, r, p, full in rows()
    ]
    declaration = query(partially=list(reversed(query().partially_observed)))
    reordered = produce(sample=swapped, declaration=declaration)
    assert reordered.expected_identity == original.expected_identity
    assert bytes(reordered.export()) == bytes(original.export())
    assert reordered.inspect() == original.inspect()


def _refuse_changed_query():
    changed = transport.ObservationRecoveryQuery(
        "clinic", "observed", query().partially_observed, fully_observed=["t"]
    )
    produce(declaration=changed)


def _refuse_direct_construction():
    transport.SampledRecoveryCandidate()


def _refuse_fake_stage():
    calls = []
    fake = SimpleNamespace(outcome="recovered", sampled_candidate=lambda *args: calls.append(args))
    try:
        _sampled_observation_recovery_candidate(
            stage=fake,
            query=query(),
            rows=rows(),
            snapshot="snap-1",
            replicates=2000,
            interval_method="bootstrap_bca",
            seed=7,
        )
    finally:
        assert calls == [], "the fake stage callback was invoked"


@pytest.mark.parametrize(
    ("attempt", "error", "message"),
    [
        (_refuse_changed_query, CausalValueError, "query differs"),
        (_refuse_direct_construction, CausalTypeError, "use the internal candidate hook"),
        (_refuse_fake_stage, CausalTypeError, "original native recovery stage"),
    ],
    ids=["query_mismatch", "direct_construction", "fake_stage"],
)
def test_candidate_authority_is_refused_without_the_original_native_stage(attempt, error, message):
    with pytest.raises(error, match=message):
        attempt()


def test_row_volume_is_bounded_by_the_execution_memory_limit():
    base = rows()
    oversized = [(i, *base[i % len(base)][1:]) for i in range(1_000_001)]
    with pytest.raises(CausalValueError, match="replay work"):
        produce(
            sample=oversized,
            execution=Execution(limits=ResourceLimits(memory_bytes=1 << 20)),
        )


@pytest.mark.parametrize(
    "change", ["duplicate_ids", "invalid_proxy", "stray_full_bit", "oversized_id", "boolean_id"]
)
def test_malformed_rows_refuse_before_original_candidate_execution(change):
    sample = rows()
    row_id, responses, proxies, fully = sample[0]
    if change == "duplicate_ids":
        row_id = sample[1][0]
    elif change == "invalid_proxy":
        proxies |= 4
    elif change == "stray_full_bit":
        fully |= 2
    elif change == "oversized_id":
        row_id = 2**64
    else:
        row_id = True
    sample[0] = (row_id, responses, proxies, fully)
    with pytest.raises((CausalTypeError, CausalValueError)):
        produce(sample=sample)


def test_changed_snapshot_and_oversized_seed_do_not_bypass_retained_input_contract():
    with pytest.raises(CausalValueError, match="snapshot"):
        produce(snapshot="changed-snapshot")
    with pytest.raises(CausalValueError, match="64-bit"):
        produce(seed=2**64)
    with pytest.raises(CausalTypeError):
        produce(seed=True)


@pytest.mark.parametrize("digest", ["", "0" * 32, "A" * 64, "g" * 64])
def test_malformed_retained_recovery_identity_is_typed(digest):
    with pytest.raises(CausalValueError, match="64 lowercase hex"):
        transport.SampledRecoveryIdentity(digest, "0" * 64)


def test_original_recovery_consumer_refuses_a_foreign_identity_and_malformed_bytes():
    result = produce()
    with pytest.raises(CausalValueError, match="identity"):
        transport.SampledRecoveryCandidate.load(
            bytes(result.export()),
            expected=transport.SampledRecoveryIdentity("0" * 64, "0" * 64),
        )
    with pytest.raises(CausalValueError, match="not a study container"):
        transport.SampledRecoveryCandidate.load(b"not-cbor", expected=result.expected_identity)
    with pytest.raises(CausalSerializationError):
        transport.SampledRecoveryCandidate.load(
            bytes(result.export())[:-17], expected=result.expected_identity
        )


@pytest.mark.parametrize(
    "limits",
    [{"max_rows": 1999}, {"max_rows": 2000, "max_replicates": 1999}],
    ids=["row_cap", "replicate_cap"],
)
def test_original_recovery_consumer_refuses_replay_work_above_the_stored_work(limits):
    # The replay work is replicates times rows (2000 x 2000 here): the row cap alone, or a
    # replicate cap whose product with the row cap falls below the stored work, refuses.
    result = produce()
    with pytest.raises(CausalValueError, match="consumer limit exceeded") as caught:
        transport.SampledRecoveryCandidate.load(
            bytes(result.export()), expected=result.expected_identity, **limits
        )
    assert caught.value.reason_code == "invalid_argument"


def test_original_recovery_consumer_refuses_a_memory_budget_below_the_replay():
    # The stored derivation names the memory its search used; a consumer whose budget is
    # below it refuses before any replay work.
    result = produce()
    with pytest.raises(CausalResourceError, match="execution memory limit of 1 bytes"):
        transport.SampledRecoveryCandidate.load(
            bytes(result.export()),
            expected=result.expected_identity,
            execution=Execution(limits=ResourceLimits(memory_bytes=1)),
        )


def test_original_recovery_consumer_refuses_a_cancelled_token():
    result = produce()
    token = _native.CancellationToken()
    token.cancel()
    with pytest.raises(CausalError, match="budget") as caught:
        transport.SampledRecoveryCandidate.load(
            bytes(result.export()),
            expected=result.expected_identity,
            execution=Execution(cancel=token),
        )
    assert caught.value.reason_code == "transport_budget_cancel"


@pytest.mark.parametrize(
    "limits",
    [{"max_rows": True}, {"max_rows": 0}, {"max_replicates": 0}, {"max_replicates": True}],
    ids=["boolean_rows", "zero_rows", "zero_replicates", "boolean_replicates"],
)
def test_original_recovery_consumer_validates_its_limit_arguments(limits):
    result = produce()
    with pytest.raises(CausalValueError):
        transport.SampledRecoveryCandidate.load(
            bytes(result.export()), expected=result.expected_identity, **limits
        )


def test_resource_limits_are_validated_when_the_execution_is_built():
    # Physical controls are owned by Execution and validated when it is built.
    with pytest.raises(CausalTypeError):
        ResourceLimits(memory_bytes=True)
    with pytest.raises(CausalValueError):
        ResourceLimits(memory_bytes=2**64)


def test_candidate_scalar_reads_reuse_immutable_original_report(monkeypatch):
    import antecedent.transport._sampled_candidate as candidate_module

    result = produce()
    artifact = bytes(result.export())
    expected = (
        result.effect,
        result.effect_standard_error,
        result.interval,
        result.level,
        result.expected_identity,
    )
    report = result.inspect()
    report["result"]["effect"] = 999.0
    report["result"]["interval"]["lower"] = 999.0
    with pytest.raises(TypeError, match="does not support item assignment"):
        result._body["result"]["effect"] = 999.0

    def no_reparse(*args, **kwargs):
        raise AssertionError("scalar reads must not reparse the full native report")

    with monkeypatch.context() as patched:
        patched.setattr(candidate_module.json, "loads", no_reparse)
        for _ in range(3):
            assert (
                result.effect,
                result.effect_standard_error,
                result.interval,
                result.level,
                result.expected_identity,
            ) == expected
            assert result.inspect()["result"]["effect"] == expected[0]
    assert bytes(result.export()) == artifact


def test_sampled_bca_candidate_independent_jackknife_and_normal_transform(tmp_path):
    from statistics import NormalDist

    sample = rows()
    stage = transport.identify_observation_recovery(
        graph=graph(),
        query=query(),
        catalog=catalog(),
        effect_outcomes=["y"],
        effect_treatments=["t"],
    )
    candidate = _sampled_observation_recovery_candidate(
        stage=stage,
        query=query(),
        rows=sample,
        snapshot="snap-1",
        seed=7,
    )
    assert candidate.interval_method == "bootstrap_bca"
    assert candidate.calibration == "not_measured"
    receipt = candidate.inspect()["receipt"]
    assert receipt["config"]["replicates"] == 2000
    assert receipt["config"]["max_failed_fraction"] == 0
    assert len(receipt["replicates"]) == 2000
    assert all(r["failure"] is None and r["effect"] is not None for r in receipt["replicates"])
    bca = receipt["bca"]
    assert bca["convention"] == "midrank_exact_ties:type7:delete_one_row"
    jack = np.array([oracle(sample[:i] + sample[i + 1 :])[1] for i in range(len(sample))])
    for row in bca["jackknife"]:
        indexes = [i for i, value in enumerate(sample) if tuple(value[1:]) == tuple(row["pattern"])]
        assert row["multiplicity"] == len(indexes)
        assert jack[indexes] == pytest.approx(row["effect"], abs=1e-12)
    differences = jack.mean() - jack
    acceleration = np.sum(differences**3) / (6 * np.sum(differences**2) ** 1.5)
    assert bca["acceleration"] == pytest.approx(acceleration, abs=1e-10)
    effects = np.array([oracle(resample(sample, r, 7))[1] for r in range(2000)])
    point = oracle(sample)[1]
    normal = NormalDist()
    z0 = normal.inv_cdf(
        (np.count_nonzero(effects < point) + 0.5 * np.count_nonzero(effects == point)) / 2000
    )
    assert bca["bias_correction"] == pytest.approx(z0, abs=1e-7)
    adjusted = []
    for tail in (0.025, 0.975):
        z = z0 + normal.inv_cdf(tail)
        adjusted.append(normal.cdf(z0 + z / (1 - acceleration * z)))
    assert bca["adjusted_probabilities"] == pytest.approx(adjusted, abs=1e-7)
    assert candidate.interval == pytest.approx(np.quantile(effects, adjusted), abs=1e-7)
    artifact = tmp_path / "bca.cbor"
    artifact.write_bytes(bytes(candidate.export()))
    identity = candidate.expected_identity
    replayed = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """
import pathlib, sys
from antecedent.transport.advanced import SampledRecoveryCandidate, SampledRecoveryIdentity
r=SampledRecoveryCandidate.load(pathlib.Path(sys.argv[1]).read_bytes(),expected=SampledRecoveryIdentity(sys.argv[2],sys.argv[3]))
assert r.interval_method=='bootstrap_bca'
print(r.interval)
""",
            str(artifact),
            identity.premises_digest,
            identity.data_digest,
        ],
        text=True,
    )
    assert replayed.strip() == str(candidate.interval)
    # No replicate count is fixed: 500 draws still form the BCa interval, and calibration only
    # annotates it. Fewer than two draws cannot form it.
    fewer = _sampled_observation_recovery_candidate(
        stage=stage, query=query(), rows=sample, snapshot="snap-1", replicates=500
    )
    assert fewer.interval_method == "bootstrap_bca"
    assert fewer.interval[0] < fewer.interval[1]
    with pytest.raises(CausalValueError, match="at least 2"):
        _sampled_observation_recovery_candidate(
            stage=stage, query=query(), rows=sample, snapshot="snap-1", replicates=1
        )


def _without_full_roles():
    """Two item-missing variables and no fully observed role (m = 0)."""
    names = ["t", "y", "rt", "ry", "t_obs", "y_obs"]
    graph = Admg.from_edges(
        names,
        [
            ("t", "y"),
            ("t", "ry"),
            ("t", "t_obs"),
            ("rt", "t_obs"),
            ("y", "y_obs"),
            ("ry", "y_obs"),
        ],
        [],
    )
    catalog = transport.EvidenceCatalog(
        environments=(
            transport.Environment(
                "clinic",
                tuple(
                    transport.VariableCoordinate(name, "categorical", cardinality=3)
                    if name.endswith("_obs")
                    else transport.VariableCoordinate(name, "binary")
                    for name in names
                ),
            ),
        ),
        regimes=(
            transport.EvidenceRegime(
                "observed",
                "clinic",
                measured=["rt", "ry", "t_obs", "y_obs"],
                distribution="joint",
            ),
        ),
        bindings=(transport.RegimeBinding("observed", "snap-1", sampling="independent"),),
    )
    declared = transport.ObservationRecoveryQuery(
        population="clinic",
        observed_regime="observed",
        partially_observed=[
            transport.PartiallyObservedVariable("t", "rt", "t_obs"),
            transport.PartiallyObservedVariable("y", "ry", "y_obs"),
        ],
        fully_observed=[],
    )
    stage = transport.identify_observation_recovery(
        graph=graph,
        query=declared,
        catalog=catalog,
        effect_outcomes=["y"],
        effect_treatments=["t"],
    )
    return stage, declared


def test_a_stray_bit_in_the_full_column_is_refused_when_no_role_is_fully_observed():
    stage, declared = _without_full_roles()
    patterns = [
        (responses, proxies & responses)
        for responses in range(4)
        for proxies in range(4)
        if proxies & ~responses == 0
    ]
    sample = [(i, r, p, 0) for i, (r, p) in enumerate(patterns * 40)]
    sample[0] = (sample[0][0], sample[0][1], sample[0][2], 1)
    with pytest.raises(CausalValueError, match=reason_details.sampled_recovery.INVALID_INPUT):
        _sampled_observation_recovery_candidate(
            stage=stage,
            query=declared,
            rows=sample,
            snapshot="snap-1",
            replicates=20,
            interval_method="bootstrap_bca",
            seed=7,
        )
