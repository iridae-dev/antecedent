"""Time setup and execution separately. Add python/tests to PYTHONPATH."""

from dataclasses import asdict
from functools import partial
from statistics import median
from timeit import repeat

from antecedent import Execution
from antecedent import choice_inference as ci
from antecedent import composition as comp
from antecedent.outcomes import require_success
from test_choice_inference import _hierarchical, _hierarchical_session, study
from test_composition import joint, joint_contract
from test_prepared_choice_ranking import numerical


def measure(call):
    return round(median(repeat(call, number=5, repeat=7)) * 2e5, 2)


def bench(name, reference, prepare, signature):
    run = prepare().run
    assert signature(require_success(reference())) == signature(require_success(run()))
    print(
        name,
        *(measure(call) for call in (reference, prepare, lambda: prepare().run(), run)),
        flush=True,
    )


def main():
    session = ci.ChoiceInferenceSession.prepare(study())
    alpha = require_success(session.analyze(ci.Posterior(look=0))).alpha
    values = (1.0, 0.5, 0.0)
    for size in (5, 400):
        candidates = [ci.Candidate("study", size, 0.2)]
        bench(
            f"pooled-{size}",
            partial(session.rank_studies, 0, values, candidates, seed=13),
            partial(
                ci.prepare_ranking,
                values,
                candidates,
                alpha=alpha,
                execution=Execution(seed=13),
            ),
            numerical,
        )
    prior = _hierarchical()
    args = asdict(prior)
    del args["look"]
    values = (1.0, 1.0)
    candidates = [ci.Candidate("one", 1), ci.Candidate("two", 2)]
    bench(
        "hierarchical",
        partial(
            _hierarchical_session().rank_hierarchical_studies, prior, values, candidates
        ),
        partial(
            ci.prepare_ranking,
            values,
            candidates,
            respondents=[(3, 1), (1, 3), (2, 2), (4, 0), (0, 4), (3, 1), (2, 2)],
            **args,
        ),
        numerical,
    )
    law = joint(supported=(True, True, True))
    source = comp.DecisionInput.from_distribution("law", law)
    for name, functional in (
        ("variance", comp.Functional.variance()),
        ("quantile", comp.Functional.quantile(0.75)),
    ):
        request = (joint_contract(), "treat", functional)
        bench(
            name,
            partial(comp.evaluate_functional, *request, source),
            partial(comp.prepare_distribution_functional, *request, law),
            lambda r: (r.value.hex(), bytes(r.source_artifact.export())),
        )


if __name__ == "__main__":
    main()
