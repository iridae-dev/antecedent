"""Typed transport lifecycle. Use --baseline on the prior optimized binding."""

import hashlib
import json
import statistics
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import antecedent as ant
from antecedent import typed_mechanism_transport as tmt

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "assurance/verification/conformance/transport/typed_mechanism_shift/data.json"
)


def signature(result):
    if isinstance(result, tmt.FittedTypedMechanism):
        raw = (
            result._handle.summary_json().encode()
            + result.parameters.tobytes()
            + result.covariance.tobytes()
        )
    elif isinstance(result, tmt.TypedTransportedComposition):
        raw = result.identity.encode() + result._handle.receipt_json().encode()
    else:
        raw = json.dumps(asdict(result), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def measure(op, count, expected=None):
    timings = []
    for _ in range(count):
        start = time.perf_counter_ns()
        value = op()
        timings.append(time.perf_counter_ns() - start)
        if expected is not None:
            assert signature(value) == expected
        del value
    return statistics.median(timings) / 1000


def compare(name, operation, *args, **kwargs):
    fresh = partial(operation, *args, **kwargs)
    result = fresh()
    expected = signature(result)
    print(name, expected)
    print("fresh", measure(fresh, 21, expected))
    if "--baseline" not in sys.argv:
        bind = partial(tmt._prepare, operation, *args, **kwargs)
        plan = bind()
        assert signature(plan.run()) == expected
        print("prepare", measure(bind, 9))
        print("run", measure(plan.run, 21, expected))
    return result


def main():
    data = json.loads(FIXTURE.read_text())
    specs = [
        tmt.MechanismSpecification("income"),
        tmt.MechanismSpecification("price", parents=("income",)),
        tmt.MechanismSpecification(
            "demand", parents=("price", "income"), mean=tmt.Polynomial(degree=2)
        ),
        tmt.MechanismSpecification(
            "orders",
            parents=("price", "income"),
            family="poisson",
            mean=tmt.Polynomial(degree=2),
        ),
    ]
    source = []
    target = []
    for spec in specs:
        if spec.variable in ("income", "price"):
            fit = tmt.fit_typed_mechanism(spec, data["source"], population="source")
            refit = fit.refit_in_target(data["target"], population="target")
        else:
            fit = compare(
                f"fit-{spec.variable}",
                tmt.fit_typed_mechanism,
                spec,
                data["source"],
                population="source",
            )
            refit = compare(
                f"refit-{spec.variable}",
                fit.refit_in_target,
                data["target"],
                population="target",
            )
        source.append(fit)
        target.append(refit)
    declaration = tmt.TypedTransport(
        source_population="source",
        target_population="target",
        selection_nodes=(tmt.SelectionNode("S", ("demand", "orders")),),
        dependence=tmt.TypedDependence.independent_by_design(
            "disjoint independently generated samples"
        ),
    )
    model = compare(
        "transport", tmt.transport_typed_mechanisms, declaration, source, target
    )
    tmt.verify_typed_transport(
        declaration, source, target, expected_identity=model.identity
    )
    question = tmt.MeanContrast.mean_at("demand", {"price": 1.0})
    for op in (model.mean_contrast, model.mean_contrast_uncertainty, model.interval):
        for draws in (256, 10000):
            compare(
                f"{op.__name__}-{draws}",
                op,
                question,
                draws=draws,
                execution=ant.Execution(seed=73),
            )


if __name__ == "__main__":
    main()
