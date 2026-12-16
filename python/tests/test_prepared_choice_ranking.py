"""A supplied posterior is a separate publication from a session at a look."""

from dataclasses import asdict

import pytest
from antecedent import Execution
from antecedent import choice_inference as ci
from antecedent.errors import CausalCancelledError, CausalTypeError
from antecedent.outcomes import require_success
from antecedent.state import CancellationToken

from test_choice_inference import _hierarchical, _hierarchical_session, study


def numerical(rows):
    return [
        (
            r.label,
            r.observations,
            r.cost.hex(),
            r.evsi.hex(),
            r.standard_error.hex(),
            r.net_value.hex(),
            r.rank_uncertain,
            r.method,
        )
        for r in rows
    ]


@pytest.mark.parametrize("size", [5, 400])
def test_supplied_pooled_ranking_reproduces_look_and_seed(size):
    session = ci.ChoiceInferenceSession.prepare(study())
    alpha = list(require_success(session.analyze(ci.Posterior(look=0))).alpha)
    values = (1.0, 0.5, 0.0)
    candidates = [ci.Candidate("study", size, 0.2)]
    expected = require_success(session.rank_studies(0, values, candidates, seed=13))
    plan = ci.prepare_ranking(values, candidates, alpha=alpha, execution=Execution(seed=13))
    alpha[0] = 100
    candidates.clear()
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        plan.run(execution=Execution(cancel=token))
    for _ in range(2):
        rows = require_success(plan.run())
        assert numerical(rows) == numerical(expected)
        assert rows[0].measurement.unit == "capability:planning.choice_study_ranking"


def test_supplied_hierarchical_ranking_reproduces_session():
    prior = _hierarchical()
    values = (1.0, 1.0)
    candidates = (ci.Candidate("one", 1), ci.Candidate("two", 2))
    expected = require_success(
        _hierarchical_session().rank_hierarchical_studies(prior, values, candidates)
    )
    args = asdict(prior)
    del args["look"]
    plan = ci.prepare_ranking(
        values,
        candidates,
        respondents=[(3, 1), (1, 3), (2, 2), (4, 0), (0, 4), (3, 1), (2, 2)],
        **args,
    )
    assert numerical(require_success(plan.run())) == numerical(expected)


def test_pooled_refuses_mixed_or_invalid_posterior():
    with pytest.raises(CausalTypeError):
        ci.prepare_ranking([1, 2], [], alpha=[1, 1], respondents=[])
    plan = ci.prepare_ranking([1, 2], [ci.Candidate("study", 1)], alpha=[1, -1])
    first = plan.run().refusal
    assert first is not None
    assert first == plan.run().refusal
