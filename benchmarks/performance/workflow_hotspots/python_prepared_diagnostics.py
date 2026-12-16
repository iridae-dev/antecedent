"""Time fixed declarations separately from execution. Put python/tests on PYTHONPATH."""

import hashlib
import json
import sys
from dataclasses import replace
from functools import partial
from statistics import median
from struct import pack
from timeit import repeat

import numpy as np
from antecedent import Execution
from antecedent import experiment as exp
from antecedent import joint_distribution as jd
from antecedent import mechanism_discrepancy as md
from antecedent import rpcmci_portable as portable
from antecedent import selective_discovery as sd
from antecedent.artifacts import artifact_identity
from antecedent.discovery import RPCMCI
from test_joint_distribution_artifact import identity as outcome_identity
from test_joint_law_propagation import _gaussian_pair
from test_mechanism_discrepancy import _protocol
from test_prepared_supplied_calculations import quantile_bits, stability_bits
from test_rpcmci_regime_learning import _series
from test_sample_split_analysis import CONTRACT

BASELINE = "--baseline" in sys.argv


def measure(call):
    return round(median(repeat(call, repeat=7, number=3)) * 1e6 / 3, 2)


def signature(result):
    if isinstance(result, sd.SampleSplit):
        result.verify()
        content = b"".join(
            [
                result._handle.receipt_json().encode(),
                result._handle.outcome_json().encode(),
                result.discovery_row_ids.tobytes(),
                result.analysis_row_ids.tobytes(),
            ]
        )
    elif not BASELINE and isinstance(result, sd.StabilityFrequencies):
        content = repr(stability_bits(result)).encode()
    elif hasattr(result, "control_quantile"):
        content = quantile_bits(result)
    elif isinstance(result, tuple):
        content = pack(f"{len(result)}d", *result)
    elif isinstance(result, float):
        content = pack("d", result)
    else:
        content = bytes(result.export())
    return hashlib.sha256(content).hexdigest()


def bench(name, fresh, bind):
    if BASELINE:
        print(json.dumps([name, signature(fresh()), measure(fresh)]))
        return
    plan = bind()
    if fresh is None:
        # No prior published Python entry. Measure the complete checked operation.
        def fresh():
            return bind().run()

    expected = signature(fresh())
    assert signature(plan.run()) == signature(plan.run()) == expected
    print(
        json.dumps([name, expected, measure(fresh), measure(bind), measure(plan.run)])
    )


def diagnostics(n):
    rng = np.random.default_rng(2163)
    x = rng.normal(size=n)
    y = 0.8 * x + 0.6 * rng.normal(size=n)
    data = {"x": x, "y": y, "z": 0.8 * y + 0.6 * rng.normal(size=n)}
    samples = {
        "source": md.Sample("source", outcome=y, parents={"x": x}),
        "target": md.Sample(
            "target", outcome=1.1 * x + rng.normal(size=n), parents={"x": x}
        ),
        "protocol": _protocol(),
    }
    bench(
        f"discrepancy-{n}",
        partial(md.diagnose_mechanism_discrepancy, **samples),
        lambda: md.prepare(**samples),
    )
    bench(
        f"split-{n}",
        partial(
            sd.discover_on_split, CONTRACT, data, discovery_fraction=0.4, split_seed=5
        ),
        lambda: sd.prepare_split(CONTRACT, data, discovery_fraction=0.4, split_seed=5),
    )


def readings(n):
    x, y, *_ = _gaussian_pair(n, 923)
    law = jd.JointDistributionArtifact(outcome_identity(), np.column_stack((x, y)))
    posterior = jd.JointDistributionArtifact(
        replace(law.identity, semantic="parameter_posterior"), np.column_stack((x, y))
    )
    data = bytes(law.export("fixture"))
    retained = artifact_identity(data)
    for name, bind in [
        ("moments", partial(jd.prepare_moments, law)),
        ("aligned", partial(jd.prepare_moments, law, exceedance=(0, 0.5))),
        (
            "loaded",
            partial(jd.prepare_loaded_moments, data, expected_identity=law.identity),
        ),
        (
            "retained",
            partial(
                jd.prepare_loaded_moments,
                data,
                expected_identity=law.identity,
                retained_identity=retained,
            ),
        ),
        ("probability", partial(jd.prepare_exceedance, law, 0, 0.5)),
        ("interval", partial(jd.prepare_posterior_interval, posterior, 0, 0.95)),
    ]:
        bench(f"{name}-{n}", None, bind)


def search():
    series = _series(540, 248, 0.0, seed=312)
    series["y"][248:] += 3.0
    config = RPCMCI(
        n_regimes=2, min_regime_len=55, starts=4, alpha=0.002, switch_penalty=18.0
    )
    policy = Execution(seed=22, threads=1)
    bench(
        "portable-540",
        partial(config.run_portable, series, execution=policy),
        lambda: portable.prepare(config, series, execution=policy),
    )


def quantile(n):
    rng = np.random.default_rng(2163)
    assignment = np.arange(n) % 2 == 1
    outcome = rng.normal(size=n) + 0.25 * assignment
    grid = np.linspace(-2, 2, 41)
    bench(
        f"quantile-{n}",
        None,
        partial(
            exp.prepare_randomized_quantile_on_grid,
            outcome,
            assignment,
            thresholds=grid,
            tau=0.5,
        ),
    )


def frequencies():
    # Build every successful search outside timing. Two of 22 resamples failed.
    from test_sample_split_analysis import table

    sessions = [sd.SelectiveDiscovery("static") for _ in range(21)]
    for i, session in enumerate(sessions):
        session.run(CONTRACT, table(i))
    bench(
        "frequencies-20",
        None,
        partial(
            sd.prepare_stability_frequencies, sessions[0], sessions[1:], requested=22
        ),
    )


for size in (1_000, 10_000):
    diagnostics(size)
search()
if not BASELINE:
    for size in (1_000, 10_000):
        readings(size)
        quantile(size)
    frequencies()
