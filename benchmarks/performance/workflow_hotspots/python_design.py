"""Measure checked planning, with the optimized binding and python/tests on PYTHONPATH."""

import json
from dataclasses import asdict
from statistics import median
from time import perf_counter_ns

import test_design_objectives as objectives
import test_design_ranking as rankings
import test_evidence_plan as evidence
from antecedent import Admg, design


def signature(result):
    if isinstance(result, design.StructurePrior):
        return result
    if isinstance(result, design.StudyRanking):
        return json.dumps(asdict(result), sort_keys=True, allow_nan=False)
    report = json.dumps(result.to_dict(), sort_keys=True, allow_nan=False)
    if isinstance(result, design.EvidencePlan) or result.basis in {"evsi", "net_value"}:
        return report, bytes(result.export())
    return report


def compare(name, method, *args, **kwargs):
    def fresh():
        return method(*args, **kwargs)

    expected = signature(fresh())
    preparation = []
    calls = [fresh]
    if hasattr(design, "prepare") and (
        method is not design.rank_studies or hasattr(design, "prepare_study_ranking")
    ):
        for _ in range(9):
            start = perf_counter_ns()
            program = design.prepare(method, *args, **kwargs)
            preparation.append((perf_counter_ns() - start) / 1000)
        calls.append(program.run)
    times = [[] for _ in calls]
    for i in range(31):
        for j in range(len(calls)) if i % 2 else reversed(range(len(calls))):
            start = perf_counter_ns()
            result = calls[j]()
            times[j].append((perf_counter_ns() - start) / 1000)
            assert signature(result) == expected
            del result
    if len(calls) == 1:
        print(name, round(median(times[0]), 1))
    else:
        a, b = map(median, times)
        print(
            f"| {name} | {median(preparation):.1f} | {a:.1f} | {b:.1f} | {a / b:.2f}× |"
        )


graphs = [
    Admg.from_edges(["t", "y"], [("t", "y")], [("t", "y")]),
    Admg.from_edges(["y", "t"], [("t", "y")]),
]
for n in (2, 100):
    compare(
        f"{n} structures",
        design.StructurePrior.from_graphs,
        graphs * (n // 2),
        treatment="t",
        outcome="y",
        interventions=["t"],
    )
contract = evidence.backdoor_contract()
template = evidence.template_measuring(contract, {"t", "y", "z"})
studies = [
    evidence.complete(template, 1, n=2, label="cheap"),
    evidence.complete(template, 3, n=4, label="large"),
]
value = design.EvidenceValue(
    decision=evidence._bet(),
    studies={
        c.label: design.StudyValue(design.BinomialSignal(), evidence._signal())
        for c in studies
    },
    cost_map=design.CostMap("usd", "utility", 0.01),
    rng_seed=5,
)
compare("Theorem search", design.evidence_plan, contract, studies)
compare("Search and valuation", design.evidence_plan, contract, studies, value=value)
compare(
    "Information value",
    design.rank_designs,
    rankings._frozen(),
    decision=rankings.GUESS,
    signal=rankings._signal(),
)
compare(
    "Identification gate and value",
    design.rank_designs,
    [
        rankings._guess_candidate("cand-1", 0.75, plan=design.Measurement([3])),
        rankings._guess_candidate("cand-2", 0.625, plan=design.Sampling(10)),
    ],
    decision=rankings.GUESS,
    signal=rankings._signal(),
    prior=design.StructurePrior.uniform([True, False]),
    variable_unlocks={0: [3]},
    min_identification=0.75,
    monte_carlo=design.MonteCarlo(2, 4, 4, 1.0),
)
for study in (None, objectives._supported_study()):
    compare(
        "Bound plans" if study else "Declared plans",
        design.rank_designs,
        [design.Sampling(1, id="base"), design.Measurement((5,), id="unlock")],
        prior=design.StructurePrior.uniform([True, False]),
        variable_unlocks={0: [5]},
        study=study,
    )
compare(
    "Structural costs",
    design.rank_designs,
    [design.StructuralCandidate(str(i), i % 2 == 0, i + 1) for i in range(100)],
)

for count in (1, 4, 8):
    compare(
        f"Repair and rank ({count + 1} studies)",
        design.rank_studies,
        evidence.supported_study(),
        contract,
        [evidence.complete(template, i + 1, n=i + 3, label=str(i)) for i in range(count)]
        + [evidence.obs("blind", ["t", "y"], 1)],
        design.StructurePrior((1.0, 1.0), (True, False), (1, 2)),
        route="backdoor",
    )
