"""Transport preparation. Run with python/tests on PYTHONPATH and --baseline for prior builds."""

import hashlib
import json
import sys
import time
from statistics import median

from antecedent import transported_response as tr
from antecedent.outcomes import require_success
from antecedent.transport import sensitivity
from test_transport_z import fixture
from test_transported_decision import (
    accepting,
    contract,
    effect,
    point,
    prepared_analysis,
)


def check(label, fresh, prepare, signature):
    previous = "--baseline" in sys.argv
    expected = signature(require_success(fresh()))
    samples = [[], [], []]
    if not previous:
        for _ in range(11):
            start = time.perf_counter_ns()
            program = prepare()
            samples[0].append(time.perf_counter_ns() - start)
    for i in range(31):
        for slot in [1] if previous else ([1, 2] if i % 2 else [2, 1]):
            op = fresh if slot == 1 else program.run
            start = time.perf_counter_ns()
            value = require_success(op())
            samples[slot].append(time.perf_counter_ns() - start)
            assert signature(value) == expected
    print(
        label,
        hashlib.sha256(expected).hexdigest(),
        *(round(median(series) / 1000, 2) if series else "-" for series in samples),
    )


def encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def main():
    analysis = prepared_analysis()
    question = contract()
    response = point(2.0)
    options = {"analysis": analysis, "support_policy": accepting()}
    check(
        "bound",
        lambda: tr.evaluate_transported(question, response, **options),
        lambda: tr.prepare(question, response, **options),
        lambda decision: (
            bytes(decision.export())
            + encoded([decision.identity, decision.bound_identity])
        ),
    )
    if "--baseline" not in sys.argv:
        check(
            "supplied",
            lambda: tr.prepare_supplied(
                question, response, support_policy=accepting()
            ).run(),
            lambda: tr.prepare_supplied(question, response, support_policy=accepting()),
            lambda decision: encoded(
                [decision.identity, decision.decision.outcome("treat").expected_utility]
            ),
        )
    for count in (3, 101):
        config = {
            "family": "additive_shift",
            "bound": 0.5,
            "grid_points": count,
            "reference": effect("clinic_b", "keep"),
            "reference_value": 2.2,
            "route": "cohort_decision",
        }
        check(
            f"range-{count}",
            lambda config=config: sensitivity.transport_sensitivity(response, **config),
            lambda config=config: sensitivity.prepare(response, **config),
            lambda result: bytes(result.export()),
        )
    for empirical in (False, True):
        stage = fixture(empirical)[3]
        require_success(stage.estimate())
        check(
            f"mechanism-{empirical}",
            lambda stage=stage: stage.mechanism_sensitivity(0.2, 0.4),
            lambda stage=stage: stage.prepare_mechanism_sensitivity(0.2, 0.4),
            encoded,
        )


if __name__ == "__main__":
    main()
