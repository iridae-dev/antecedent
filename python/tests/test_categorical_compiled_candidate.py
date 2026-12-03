"""Compiler-owned categorical candidate: bounded shapes, replay, and support by record."""

import pytest
from antecedent.categorical_treatment import PreparedCategoricalPosteriorCandidate
from antecedent.errors import CausalUnsupportedError, CausalValueError


def _request(counts=(20, 20)):
    declared = [f"level-{i}" for i in range(len(counts))]
    levels = [declared[i] for i, count in enumerate(counts) for _ in range(count)]
    rows = len(levels)
    return {
        "outcome": [float(i) for i in range(rows)],
        "levels": levels,
        "declared_levels": declared,
        "subject_ids": [f"subject-{i}" for i in range(rows)],
        "snapshot": "source-a",
        "sampling_design": "independent_subject_trajectories",
    }


def test_unit_support_reads_the_unit_the_route_runs_under():
    support = PreparedCategoricalPosteriorCandidate(**_request()).unit_support
    assert support is not None
    assert support["unit"] == "categorical_posterior_candidate.categorical_posterior_candidate"
    assert support["status"] == "supported" and support["supported"] is True
    assert support["missing_evidence"] == []


def test_compiled_candidate_replays_source_and_refuses_without_a_covering_record():
    prepared = PreparedCategoricalPosteriorCandidate(**_request())
    inspection = prepared.inspect()
    assert inspection["route"] == "CategoricalPosteriorCandidate"
    assert inspection["supported"] is False
    # Support is a record lookup at measurement: with no covering record the route
    # refuses, and once one exists the same call returns a calibrated result.
    for call in (prepared.interval, prepared.measured_interval):
        try:
            call()
        except CausalUnsupportedError as refused:
            assert refused.reason_code == "not_supported"
    artifact = prepared.export_source()
    del prepared
    replayed = PreparedCategoricalPosteriorCandidate.consume_source(
        artifact.source, expected=artifact.expectation
    )
    assert replayed.inspect() == inspection
    changed = bytearray(artifact.source)
    changed[20] ^= 1
    with pytest.raises(ValueError, match="categorical_posterior"):
        PreparedCategoricalPosteriorCandidate.consume_source(
            bytes(changed), expected=artifact.expectation
        )
    with pytest.raises(CausalValueError, match="invalid candidate source or expectation size"):
        PreparedCategoricalPosteriorCandidate.consume_source(artifact.source, expected=b"bad")


@pytest.mark.parametrize("counts", [(15, 15), (10, 10, 10), (2, 2, 26), (4,) * 8, (3, 2, 5, 40)])
def test_general_shapes_compile_replay_and_differ_by_design(counts):
    prepared = PreparedCategoricalPosteriorCandidate(**_request(counts))
    artifact = prepared.export_source()
    replayed = PreparedCategoricalPosteriorCandidate.consume_source(
        artifact.source, expected=artifact.expectation
    )
    assert replayed.inspect() == prepared.inspect()


@pytest.mark.parametrize("counts", [(14, 15), (2, 2), (4,) * 9, (4_095, 2)])
def test_compiled_candidate_has_no_row_or_level_cap(counts):
    assert PreparedCategoricalPosteriorCandidate(**_request(counts)) is not None


def _repeated_subject(request):
    request["subject_ids"][1] = request["subject_ids"][0]


def _dependent_design(request):
    request["sampling_design"] = "dependent_time_series"


def _nonfinite_outcome(request):
    request["outcome"][3] = float("nan")


def _undeclared_level(request):
    request["levels"][0] = "other"


@pytest.mark.parametrize(
    ("counts", "edit", "error", "match"),
    [
        ((20, 20), _repeated_subject, ValueError, "subject identities"),
        (
            (20, 20),
            _dependent_design,
            CausalValueError,
            "declare independent_subject_trajectories",
        ),
        # Designs the estimator cannot define.
        ((1, 29), None, ValueError, "categorical_posterior"),
        ((29, 1), None, ValueError, "categorical_posterior"),
        ((30,), None, ValueError, "categorical_posterior"),
        ((20, 20), _nonfinite_outcome, ValueError, "categorical_posterior"),
        ((20, 20), _undeclared_level, ValueError, "categorical_posterior"),
    ],
    ids=[
        "repeated-subject",
        "dependent-design",
        "one-row-level",
        "one-row-other-level",
        "single-level",
        "nonfinite-outcome",
        "undeclared-level",
    ],
)
def test_compiled_candidate_refuses_requests_it_cannot_define(counts, edit, error, match):
    request = _request(counts)
    if edit is not None:
        edit(request)
    with pytest.raises(error, match=match):
        PreparedCategoricalPosteriorCandidate(**request)
