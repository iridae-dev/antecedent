"""Measure Rust return paths using the development bindings and Python test fixtures."""

import sys
import tracemalloc
from hashlib import sha256
from statistics import median
from timeit import repeat

import numpy as np
import test_nowcast as nc
import test_recalc as rc
import test_recalc_bayesian as bayes
import test_recalc_cell as cell
import test_recalc_dr as dr
import test_transport_decisions as td
from antecedent import Execution
from antecedent import _native as native
from antecedent._posterior_artifact import consume_posterior
from antecedent.outcomes import require_success
from antecedent.state import RetainedBootstrap

assert native.build_flavor() == "development"
print(native.__file__)


def encode(value):
    if isinstance(value, dict):
        return b"".join(str(k).encode() + encode(v) for k, v in value.items())
    if isinstance(value, str):
        return value.encode()
    assert value is not None
    array = np.asarray(value)
    assert not array.dtype.hasobject
    return (
        repr(
            (type(value).__name__, array.dtype.str, array.shape, array.flags.writeable)
        ).encode()
        + array.tobytes()
    )


def measure(name, call, count=10):
    digest = sha256(encode(call())).hexdigest()
    if "--memory" in sys.argv:
        peaks = []
        for _ in range(7):
            tracemalloc.start()
            value = call()
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
            del value
        print(name, median(peaks), digest, flush=True)
        return
    micros = median(repeat(call, number=count, repeat=7)) * 1e6 / count
    print(name, round(micros, 3), digest, flush=True)


width = 1024
names = [f"q{i}" for i in range(width)]
means = np.arange(width, dtype=float)
artifact = native.PosteriorArtifact.from_moments(
    32,
    means,
    np.ones(width),
    means - 2,
    means + 2,
    "conjugate",
    "NonparametricallyIdentified",
    names,
)
record = consume_posterior(bytes(native.encode_posterior_artifact(artifact)))
q = record.quantity(names[-1])
measure("select", lambda: record.quantity(names[-1])._index, 20)
for key in ("name", "mean", "sd", "q025", "q975"):
    measure(key, lambda k=key: getattr(q, k), 50)
measure("posterior_dict", lambda: record.to_dict()["mean"])

for module, cls, seed in [
    (rc, rc.RecalcSession, rc.SEED),
    (cell, cell.CellSession, cell.SEED),
    (dr, dr.DrSession, 3),
    (bayes, bayes.BayesianSession, 41),
]:
    session = cls()
    require_success(session.execute(module.request(), execution=Execution(seed=seed)))
    if module is rc:
        measure("contrast", session.score_contrast)
    elif module is cell:
        measure("cell", session.score_columns)
        resumed = require_success(
            session.export_frozen_scores().resume(
                variables=cell.VARIABLES, edges=cell.BASE_EDGES, utility=cell.UTILITY
            )
        )
        measure("resumed", resumed.score_columns)
        measure("row_ids", lambda s=resumed: s.row_ids)
    elif module is dr:
        measure("dr_ids", lambda s=session: s.row_ids)
        measure("dr_scores", session.score_contrast)
    else:
        measure("bayes", lambda s=session: s.effect_draws)

boot = RetainedBootstrap(np.arange(16384.0))
measure("bootstrap", lambda: boot.estimates)
outcome = np.random.default_rng(42).normal(size=8192).tolist()
outcome[3] = float("nan")
thresholds = [-1.0, 0.0, 1.0, 2.0]
measure(
    "events",
    lambda: np.column_stack(
        [np.asarray(e) for e in native.exceedance_outcome(outcome, thresholds)]
    ),
    2,
)


def trial(predictive):
    graph, query = td.structure()
    if predictive:
        pair = td.decisions.outcome_worlds(graph=graph, query=query, units="score")
        args = {
            "worlds": pair,
            "contract": td.worlds_contract(*pair, td.decision.x(0) * td.decision.x(0)),
            "independent_potential_outcomes": True,
        }
    else:
        effect = td.decisions.effect_quantity(
            graph=graph, query=query, units="score", name="effect"
        )
        args = {
            "effect": effect,
            "contract": td.effect_contract(effect, td.decision.x(0)),
        }
    return td.decisions.compile_trial_ipw_decision(
        graph=graph,
        query=query,
        rows=td.trial_rows(lambda i: float(i % 4) if i < 40 else 0.0),
        draws=2048,
        execution=Execution(seed=31),
        **args,
    ).run()


def read(result):
    obj = td.decisions._decision_result(result._native, handle=None, verified=False)
    return obj.effect_draws if obj.effect_draws is not None else obj.predictive_draws


for predictive in (False, True):
    fitted = trial(predictive)
    measure(
        "predictive" if predictive else "effect", lambda result=fitted: read(result), 3
    )

_, joint = td.joint_effect()
measure("joint_effect", lambda: read(joint), 3)
graph, query = td.structure()
sources, target, priors = td.joint_inputs()
worlds = td.decisions.outcome_worlds(graph=graph, query=query, units="score")
joint_prediction = td.decisions.compile_joint_transport_decision(
    graph=graph,
    query=query,
    sources=sources,
    target=target,
    priors=priors,
    contract=td.worlds_contract(*worlds, td.decision.x(0) - 1.0),
    worlds=worlds,
    target_noise_variance=0.1,
    target_noise_correlation=1.0,
    sharing="shared_varying_block",
    draws=1024,
    execution=Execution(seed=92),
).run()
measure("joint_predictive", lambda: read(joint_prediction), 3)

base = nc.nc.nowcast(nc.pair_declaration())
plan = nc.plan(draws=512)
composed = nc.nc.nowcast(nc.pair_declaration(plan))
measure("forecast", lambda: base.draws(512, seed=11), 1)
measure("reconcile", lambda: base.reconcile(plan).draws, 1)
measure("law", lambda: nc.nc.reconcile_law(base._artifact_bytes, plan).draws, 1)
measure(
    "replay",
    lambda: np.asarray(native.nowcast_reconciled_draws(composed._artifact_bytes)[0][0]),
    1,
)
