"""Conditional odds ratio of matched case-control sets through the Python surface.

Truth is hand-enumerated: with 1:1 matching the conditional MLE is the discordant-pair
ratio b / c, and a single type of 1:2 set has theta = 2a / (m - a). The profile-likelihood
oracle below is a separate pure-Python implementation (subset enumeration), not the
hypergeometric-weight solver under test.
"""

from __future__ import annotations

import itertools
import json
import math

import pytest
from antecedent import Execution, ResourceLimits
from antecedent import _reason_details as reason_details
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.errors import (
    CausalResourceError,
    CausalSerializationError,
    CausalTypeError,
    CausalUnsupportedError,
)
from antecedent.matched import matched_case_control_odds_ratio, replay_matched_case_control
from antecedent.state import CancellationToken

from _refusal import assert_registered_refusal
from container_edit import edit_family

DECLARED = "matched_case_control"


def test_missing_strata_are_rejected_before_grouping():
    pd = pytest.importorskip("pandas")
    for missing in (None, float("nan"), pd.NA):
        with pytest.raises(ValueError, match="stratum labels must not be missing"):
            matched_case_control_odds_ratio(
                stratum=[missing, missing],
                case=[1, 0],
                exposed=[1, 0],
                sampling="matched_case_control",
            )


def rows(sets):
    """Flatten ``[[(case, exposed), ...], ...]`` into parallel row lists."""
    stratum, case, exposed = [], [], []
    for i, members in enumerate(sets):
        for y, x in members:
            stratum.append(f"set{i}")
            case.append(y)
            exposed.append(x)
    return stratum, case, exposed


def fit(sets, **options):
    stratum, case, exposed = rows(sets)
    return matched_case_control_odds_ratio(
        stratum=stratum, case=case, exposed=exposed, sampling=DECLARED, **options
    )


def pairs(b, c, both=0, neither=0):
    return (
        [[(1, 1), (0, 0)]] * b
        + [[(1, 0), (0, 1)]] * c
        + [[(1, 1), (0, 1)]] * both
        + [[(1, 0), (0, 0)]] * neither
    )


def profile_log_odds(sets):
    """Brute-force argmax of the conditional log likelihood (case subsets of each set)."""

    def loglik(beta):
        total = 0.0
        for members in sets:
            k = sum(y for y, _ in members)
            observed = sum(x for y, x in members if y)
            denominator = sum(
                math.exp(beta * sum(members[j][1] for j in subset))
                for subset in itertools.combinations(range(len(members)), k)
            )
            total += beta * observed - math.log(denominator)
        return total

    lo, hi = -8.0, 8.0
    for _ in range(200):
        a, b = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if loglik(a) < loglik(b):
            lo = a
        else:
            hi = b
    return 0.5 * (lo + hi)


def test_one_to_one_matching_is_the_discordant_pair_ratio():
    sets = [*pairs(7, 3, both=4, neither=5), [(1, 1)], [(0, 1), (0, 0)]]
    result = fit(sets)
    assert result.odds_ratio == pytest.approx(7 / 3, abs=1e-9)
    assert result.log_odds_ratio == pytest.approx(math.log(7 / 3), abs=1e-9)
    counts = result.counts
    assert (counts.total, counts.informative) == (21, 10)
    assert (counts.exposure_concordant, counts.outcome_degenerate, counts.singleton) == (9, 2, 1)
    assert counts.informative + counts.exposure_concordant + counts.outcome_degenerate == (
        counts.total
    )
    assert result.claim == "point_only"
    assert result.estimand == "conditional_odds_ratio"


@pytest.mark.parametrize(("a", "m", "truth"), [(3, 5, 3.0), (1, 4, 2 / 3), (4, 6, 4.0)])
def test_one_to_two_sets_of_one_type_have_the_closed_form(a, m, truth):
    sets = [[(1, 1), (0, 0), (0, 0)]] * a + [[(1, 0), (0, 1), (0, 0)]] * (m - a)
    assert fit(sets).odds_ratio == pytest.approx(truth, abs=1e-8)


def test_mixed_set_sizes_match_the_brute_force_profile_likelihood():
    sets = (
        [[(1, 1), (0, 0), (0, 0)]] * 3
        + [[(1, 0), (0, 1), (0, 0)]] * 2
        + [[(1, 1), (0, 1), (0, 0)]] * 2
        + [[(1, 1), (0, 0), (0, 0), (0, 0)]]
        + [[(1, 0), (0, 1), (0, 0), (0, 0)]] * 2
        + [[(1, 1), (0, 1), (0, 1), (0, 0)]]
        + [[(1, 1), (1, 0), (0, 0), (0, 0)]]
        + [[(1, 0), (1, 0), (0, 1), (0, 0)]]
        + [[(1, 1), (1, 1), (0, 0), (0, 1)]]
        + [[(1, 0), (0, 0), (0, 0)], [(1, 1), (0, 1)], [(0, 1), (0, 0)], [(1, 1)]]
    )
    result = fit(sets)
    assert result.log_odds_ratio == pytest.approx(profile_log_odds(sets), abs=1e-6)
    assert result.counts.informative == 14


def test_uninformative_sets_are_counted_and_leave_the_estimate_unchanged():
    base = fit([[(1, 1), (0, 0), (0, 0)]] * 3 + [[(1, 0), (0, 1), (0, 0)]] * 2)
    padded = fit(
        [[(1, 1), (0, 0), (0, 0)]] * 3
        + [[(1, 0), (0, 1), (0, 0)]] * 2
        + [[(1, 1), (0, 1), (0, 1)]] * 50
        + [[(1, 0), (0, 0), (0, 0)]] * 50
        + [[(0, 1), (0, 0)]] * 20
        + [[(1, 1)]] * 10
    )
    assert padded.log_odds_ratio == base.log_odds_ratio
    assert padded.counts.exposure_concordant == 100
    assert padded.counts.outcome_degenerate == 30
    assert padded.counts.singleton == 10


def test_stratum_labels_are_compared_as_strings_and_order_is_irrelevant():
    stratum, case, exposed = rows(pairs(2, 1))
    ids = [int(label.removeprefix("set")) for label in stratum]
    forward = matched_case_control_odds_ratio(
        stratum=ids, case=case, exposed=exposed, sampling=DECLARED
    )
    backward = matched_case_control_odds_ratio(
        stratum=[str(i) for i in ids[::-1]],
        case=case[::-1],
        exposed=exposed[::-1],
        sampling=DECLARED,
    )
    assert forward.odds_ratio == pytest.approx(2.0, abs=1e-9)
    assert backward.log_odds_ratio == forward.log_odds_ratio


def refusal(call):
    with pytest.raises(CausalUnsupportedError) as caught:
        call()
    assert_registered_refusal(caught.value)
    return caught.value


def test_an_interval_is_reported_with_its_calibration_status():
    result = fit(pairs(7, 3), level=0.95)
    lower, upper = result.interval
    assert result.interval_level == 0.95
    assert lower < result.odds_ratio < upper
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert result.interval_calibration["status"] == "not_measured"
    assert fit(pairs(7, 3)).interval is None


def _matched_rows():
    return rows(pairs(7, 3))


def _undeclared_sampling():
    stratum, case, exposed = _matched_rows()
    return matched_case_control_odds_ratio(stratum=stratum, case=case, exposed=exposed)


def _cohort_sampling():
    stratum, case, exposed = _matched_rows()
    return matched_case_control_odds_ratio(
        stratum=stratum, case=case, exposed=exposed, sampling="cohort"
    )


def _malformed(**override):
    base = {"stratum": ["a", "a"], "case": [1, 0], "exposed": [1, 0], "sampling": DECLARED}
    return lambda: matched_case_control_odds_ratio(**{**base, **override})


_RISK = reason_details.matched_case_control.ABSOLUTE_RISK_NOT_IDENTIFIED
_INVALID_DATA = reason_details.matched_case_control.INVALID_DATA


@pytest.mark.parametrize(
    ("run", "error_type", "reason_code", "detail"),
    [
        *[
            pytest.param(
                lambda estimand=estimand: fit(pairs(7, 3), estimand=estimand),
                CausalUnsupportedError,
                "effect_not_identified",
                _RISK,
                id=f"{estimand}-without-prevalence",
            )
            for estimand in ("population_risk", "absolute_risk", "risk_difference", "risk_ratio")
        ],
        pytest.param(
            lambda: fit(pairs(7, 3), estimand="hazard_ratio"),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.matched_case_control.ESTIMAND_NOT_SUPPORTED,
            id="another-estimand",
        ),
        pytest.param(_undeclared_sampling, TypeError, None, "sampling", id="sampling-not-declared"),
        pytest.param(
            _cohort_sampling,
            CausalUnsupportedError,
            "invalid_argument",
            reason_details.matched_case_control.SAMPLING_DESIGN,
            id="sampling-not-the-matched-design",
        ),
        pytest.param(
            lambda: fit(pairs(0, 0, both=3, neither=2) + [[(1, 1)]]),
            CausalUnsupportedError,
            "effect_not_identified",
            reason_details.matched_case_control.NO_INFORMATIVE_SETS,
            id="no-informative-set",
        ),
        pytest.param(
            lambda: fit(pairs(4, 0)),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.matched_case_control.ESTIMATE_NOT_FINITE,
            id="monotone-likelihood-all-cases-exposed",
        ),
        pytest.param(
            lambda: fit(pairs(0, 4)),
            CausalUnsupportedError,
            "route_not_supported",
            reason_details.matched_case_control.ESTIMATE_NOT_FINITE,
            id="monotone-likelihood-no-case-exposed",
        ),
        pytest.param(
            _malformed(exposed=[1]),
            CausalUnsupportedError,
            "invalid_argument",
            _INVALID_DATA,
            id="unequal-lengths",
        ),
        pytest.param(
            _malformed(case=[1, 2]),
            CausalUnsupportedError,
            "invalid_argument",
            _INVALID_DATA,
            id="case-not-binary",
        ),
        pytest.param(
            _malformed(exposed=[float("nan"), 0]),
            CausalUnsupportedError,
            "invalid_argument",
            _INVALID_DATA,
            id="exposed-nan",
        ),
        pytest.param(
            _malformed(case=[1, 0.5]),
            CausalUnsupportedError,
            "invalid_argument",
            _INVALID_DATA,
            id="case-fractional",
        ),
        pytest.param(
            _malformed(stratum=[], case=[], exposed=[]),
            CausalUnsupportedError,
            "invalid_argument",
            _INVALID_DATA,
            id="no-rows",
        ),
        pytest.param(
            _malformed(case=[1, None]), CausalTypeError, None, None, id="case-missing-value"
        ),
    ],
)
def test_an_invalid_matched_case_control_request_is_refused_with_its_code_and_detail(
    run, error_type, reason_code, detail
):
    with pytest.raises(error_type) as caught:
        run()
    if error_type is CausalUnsupportedError:
        assert_registered_refusal(caught.value)
    if reason_code is not None:
        assert caught.value.reason_code == reason_code
    if detail is not None:
        assert detail in str(caught.value)


def test_a_cancelled_solve_is_a_budget_stop_never_a_verdict():
    token = CancellationToken()
    token.cancel()
    error = refusal(lambda: fit(pairs(7, 3), execution=Execution(cancel=token)))
    assert error.reason_code == "transport_budget_cancel"
    assert reason_details.matched_case_control.BUDGET in str(error)
    assert fit(pairs(7, 3)).odds_ratio == pytest.approx(7 / 3, abs=1e-9)


def sealed(body):
    """Re-seal an edited artifact body with a correct digest (a forged but consistent file)."""
    from antecedent._digest import canonical_digest

    body = {k: v for k, v in body.items() if k != "digest"}
    return json.dumps({**body, "digest": canonical_digest("antecedent.matched.result.v2", body)})


def test_an_exported_result_is_replayed_by_an_independent_consumer():
    sets = [*pairs(7, 3, both=4, neither=5), [(1, 1)], [(0, 1), (0, 0)]]
    sets += [[(1, 1), (0, 0), (0, 0)]] * 3 + [[(1, 0), (0, 1), (0, 0)]] * 2
    result = fit(sets)
    assert result.set_types == (
        (1, 1, 1, 1, 1),
        (2, 0, 1, 0, 1),
        (2, 1, 0, 0, 5),
        (2, 1, 1, 0, 3),
        (2, 1, 1, 1, 7),
        (2, 1, 2, 1, 4),
        (3, 1, 1, 0, 2),
        (3, 1, 1, 1, 3),
    )
    again = replay_matched_case_control(bytes(result.export()))
    assert again.log_odds_ratio == result.log_odds_ratio
    assert again.counts == result.counts
    assert again.set_types == result.set_types
    assert bytes(replay_matched_case_control(bytes(again.export())).export()) == bytes(
        result.export()
    )
    body = json.loads(result.export().family_data)
    assert body["claim"] == "point_only" and "interval" not in body


def _reseal(container, family_text):
    """``container`` with its one family artifact replaced by the text ``family_text``."""
    return edit_family(bytes(container), lambda _: family_text.encode())


def test_a_tampered_artifact_is_refused_for_the_right_reason():
    container = fit(pairs(7, 3)).export()
    body = json.loads(container.family_data)
    for edit in (
        {"log_odds_ratio": body["log_odds_ratio"] + 1e-9},
        {"counts": {**body["counts"], "informative": 11}},
        {"set_types": [[2, 1, 1, 1, 8], [2, 1, 1, 0, 2]]},
    ):
        with pytest.raises(CausalSerializationError, match="digest"):
            replay_matched_case_control(_reseal(container.data, json.dumps({**body, **edit})))
        # Re-sealed edits keep a valid digest but no longer reproduce.
        with pytest.raises(CausalSerializationError, match="reproduce"):
            replay_matched_case_control(_reseal(container.data, sealed({**body, **edit})))
    for forged in (
        {"format": "matched_case_control_v2"},
        {"claim": "calibrated"},
        {"interval": [0.5, 2.0]},
        {"set_types": [[2, 1, 1, 2, 1]]},
        {"set_types": "nope"},
        {"sampling": 3},
    ):
        with pytest.raises(CausalSerializationError):
            replay_matched_case_control(_reseal(container.data, sealed({**body, **forged})))
    # Bytes that are no study container are the retired format, refused before any family reader.
    with pytest.raises(CausalSerializationError, match="not a study container"):
        replay_matched_case_control("not json")
    with pytest.raises(CausalSerializationError, match="not a study container"):
        replay_matched_case_control(container.family_data)


def test_a_replay_that_would_expand_past_the_row_cap_is_refused_before_work():
    container = fit(pairs(7, 3)).export()
    body = json.loads(container.family_data)
    # The expansion is admitted against the execution's memory limit.
    bounded = Execution(limits=ResourceLimits(memory_bytes=1 << 30))
    with pytest.raises(CausalResourceError):
        replay_matched_case_control(
            _reseal(container.data, sealed({**body, "set_types": [[2, 1, 1, 1, 10**12]]})),
            execution=bounded,
        )
    with pytest.raises(CausalResourceError):
        replay_matched_case_control(bytes(fit(pairs(7, 3)).export()), max_rows=19)
    assert (
        replay_matched_case_control(bytes(fit(pairs(7, 3)).export()), max_rows=20).counts.total
        == 10
    )
