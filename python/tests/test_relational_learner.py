"""A relational fold refuses a held-out label and a post-cutoff column on every path."""

from __future__ import annotations

import pytest
from antecedent import relational_learner as rl

DECLARATION = dict(
    tables=["visits", "labs"],
    relationships=[
        {
            "parent_table": "visits",
            "parent_key": "entity",
            "child_table": "labs",
            "child_key": "entity",
        }
    ],
    cutoffs=[{"entity": "patient", "cutoff": 10}],
    inputs=[
        {"table": "visits", "name": "age", "value": 2.0},
        {"table": "labs", "name": "marker", "entity": "patient", "time": 10, "value": 3.0},
        {"table": "labs", "name": "later", "entity": "patient", "time": 11, "value": 9.0},
    ],
    label={"table": "visits", "name": "outcome"},
)


@pytest.mark.parametrize("path", rl.PATHS)
def test_every_fold_path_refuses_a_held_out_label_and_a_post_cutoff_column(path):
    view = rl.read_fold(
        snapshot="snap-1", path=path, read={"table": "visits", "name": "age"}, **DECLARATION
    )
    assert view.snapshot == "snap-1"
    assert ("visits", "outcome") in view.excluded
    assert ("labs", "later") in view.excluded
    assert view.value == 2.0

    with pytest.raises(rl.RelationalLearnerRefusal) as held_out:
        rl.read_fold(
            snapshot="snap-1", path=path, read={"table": "visits", "name": "outcome"}, **DECLARATION
        )
    assert held_out.value.reason == "relational_learner.held_out_label"
    assert held_out.value.view is not None
    assert held_out.value.view.snapshot == "snap-1"
    assert ("visits", "outcome") in held_out.value.view.excluded

    with pytest.raises(rl.RelationalLearnerRefusal) as later:
        rl.read_fold(
            snapshot="snap-1", path=path, read={"table": "labs", "name": "later"}, **DECLARATION
        )
    assert later.value.reason == "relational_learner.post_cutoff_column"
    assert later.value.view is not None
    assert ("labs", "later") in later.value.view.excluded


@pytest.mark.parametrize("path", rl.PATHS)
def test_label_in_input_list_cannot_enter_fold(path):
    label = DECLARATION["label"]
    for extra in ({}, {"entity": "patient", "time": 10}, {"entity": "patient", "time": 11}):
        listed = {**label, **extra, "value": 100.0}
        request = {**DECLARATION, "inputs": [*DECLARATION["inputs"], listed]}
        with pytest.raises(rl.RelationalLearnerRefusal) as error:
            rl.read_fold(snapshot="snap-1", path=path, read=label, **request)
        assert error.value.reason == "relational_learner.held_out_label"
        view = error.value.view
        assert view is not None
        assert ("visits", "outcome") in view.excluded
        assert set(view.readable) == {("visits", "age"), ("labs", "marker")}
        assert set(view.readable).isdisjoint(view.excluded)
