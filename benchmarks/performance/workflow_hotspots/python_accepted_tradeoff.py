"""Measure accepted preference decisions with python/tests on PYTHONPATH."""

import hashlib
import json
from statistics import median
from time import perf_counter_ns

import test_preference_learning as fixture
from antecedent import decision
from antecedent import decision_learning as dl
from antecedent.outcomes import require_success


def compare(label, contract):
    law = fixture._source()

    def signature(value):
        return json.dumps(
            value._body, sort_keys=True, allow_nan=False
        ).encode() + bytes(value.export())

    def fresh():
        return require_success(contract.evaluate(law))

    expected = signature(fresh())
    print(label, hashlib.sha256(expected).hexdigest())
    for name in ("fresh", "retained"):
        preparation = []
        for _ in range(9):
            start = perf_counter_ns()
            program = contract.prepare(law)
            preparation.append((perf_counter_ns() - start) / 1000)
        if name == "retained":
            print("prepare", median(preparation))
        samples = []
        for _ in range(31):
            start = perf_counter_ns()
            value = fresh() if name == "fresh" else require_success(program.run())
            samples.append((perf_counter_ns() - start) / 1000)
            assert signature(value) == expected
            del value
        print(name, median(samples))


records = dl.Records((fixture.AT_MOST_ONE,), "target", fixture.POOLED)
accepted = dl.CompatibleSet().accept(fixture.MODEL, records)
compare("Reviewed", fixture._contract(accepted.acknowledge(*accepted.pending)))
estimated = dl.ChoiceModel(draws=500, seed=7).accept(
    fixture.TWO, fixture._noisy_records()
)
compare(
    "Weighted",
    fixture._contract(
        estimated, with_cost=False, policy=decision.TradeoffPolicy.weighted()
    ),
)
