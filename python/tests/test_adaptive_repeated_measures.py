"""Derived uncertainty of repeated-measures and clustered adaptive procedures.

Truth is computed here in pure Python, never by native code:

* the variance of a unit's mean measurement under compound symmetry,
  ``sigma^2 (1 + (m - 1) rho) / m`` (design effect ``1 + (m - 1) rho``);
* the variance ``tau^2 + sigma^2 / m`` of a cluster mean with a unit-level random effect;
* the enumerated binomial mixture of a two-unit fixed 50/50 allocation (one unit in each arm with
  probability 1/2; the contrast is then normal with variance ``2 v``);
* the martingale property of the adaptively weighted score (unbiased under epsilon-greedy
  assignment), with its Monte Carlo standard error.

Every result is ``derived_not_measured``; every refusal is ``adaptive_assumption_violated`` (premise) or
``adaptive_contract_incomplete`` / ``invalid_argument`` (declaration) with its own detail.
"""

from __future__ import annotations

import pytest
from antecedent import _reason_details as reason_details
from antecedent import adaptive_inference as ai
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.adaptive_inference import AdaptiveInferenceRefusal
from antecedent.outcomes import require_success

from _refusal import assert_registered_refusal

TOL = 1e-9
FIXED_CELL = "fixed_randomization/repeated_measures/final_analysis_only/no_stopping"
GREEDY_CELL = "epsilon_greedy/repeated_measures/final_analysis_only/no_stopping"


def declare(
    *,
    assignment: ai.UnitAssignment | None,
    enrolment: tuple[int, ...] | None,
    structure: ai.OutcomeStructure | None,
    analysis: ai.FinalAnalysis | None,
    lag_looks: int = 0,
) -> ai.RepeatedMeasuresProcedure:
    return ai.RepeatedMeasuresProcedure.declare(
        ai.RepeatedMeasuresDeclaration(
            arms=2,
            assignment=assignment,
            enrolment=enrolment,
            structure=structure,
            analysis=analysis,
            stopping=ai.ProcedureStopping.no_stopping(),
            lag_looks=lag_looks,
        )
    )


def rm(measurements: int, variance: float, rho: float | None) -> ai.OutcomeStructure:
    correlation = None if rho is None else ai.WithinUnitCorrelation.compound_symmetric(rho)
    return ai.OutcomeStructure.repeated_measures(measurements, variance, correlation)


EVEN = ai.UnitAssignment.fixed((0.5, 0.5))
GREEDY = ai.UnitAssignment.epsilon_greedy(0.4)


def refused(
    call, detail: str, code: str = "adaptive_assumption_violated"
) -> AdaptiveInferenceRefusal:
    with pytest.raises(AdaptiveInferenceRefusal) as caught:
        call()
    assert_registered_refusal(caught.value)
    assert caught.value.reason_code == code
    assert caught.value.detail == detail
    return caught.value


_DECLARE_REFUSALS = {
    "missing-within-unit-correlation": (
        lambda: declare(
            assignment=EVEN,
            enrolment=(10,),
            structure=rm(4, 1.0, None),
            analysis=ai.FinalAnalysis.cluster_robust(),
        ),
        (reason_details.adaptive_inference.WITHIN_UNIT_CORRELATION_MISSING,),
        "adaptive_contract_incomplete",
    ),
    "every-element-missing": (
        lambda: ai.RepeatedMeasuresProcedure.declare(ai.RepeatedMeasuresDeclaration(arms=2)),
        (
            reason_details.adaptive_inference.POLICY_HISTORY_MISSING,
            reason_details.adaptive_inference.INTERIM_ANALYSES_MISSING,
            reason_details.adaptive_inference.OUTCOME_STRUCTURE_MISSING,
            reason_details.adaptive_inference.FINAL_ANALYSIS_MISSING,
            reason_details.adaptive_inference.STOPPING_RULE_MISSING,
        ),
        "adaptive_contract_incomplete",
    ),
    "missing-cluster-variance-components": (
        lambda: declare(
            assignment=EVEN,
            enrolment=(10,),
            structure=ai.OutcomeStructure.hierarchical(4),
            analysis=ai.FinalAnalysis.cluster_robust(),
        ),
        (
            reason_details.adaptive_inference.BETWEEN_UNIT_VARIANCE_MISSING,
            reason_details.adaptive_inference.WITHIN_UNIT_VARIANCE_MISSING,
        ),
        None,
    ),
    "invalid-correlation": (
        lambda: declare(
            assignment=EVEN,
            enrolment=(10,),
            structure=rm(4, 1.0, 1.0),
            analysis=ai.FinalAnalysis.cluster_robust(),
        ),
        (reason_details.adaptive_inference.CORRELATION_INVALID,),
        "invalid_argument",
    ),
}


@pytest.mark.parametrize("case", list(_DECLARE_REFUSALS), ids=list(_DECLARE_REFUSALS))
def test_a_declaration_missing_or_invalidating_an_element_is_refused_with_its_own_details(case):
    declare_call, details, reason_code = _DECLARE_REFUSALS[case]
    with pytest.raises(AdaptiveInferenceRefusal) as caught:
        declare_call()
    assert caught.value.details == details
    if reason_code is not None:
        assert caught.value.reason_code == reason_code
    if case == "missing-within-unit-correlation":
        assert_registered_refusal(caught.value)


def test_the_closed_forms_are_the_design_effect_and_the_enumerated_mixture():
    # m = 4, sigma^2 = 2, rho = 0.3: v = 2 * (1 + 3 * 0.3) / 4 = 0.95; two units, 50/50.
    procedure = declare(
        assignment=EVEN,
        enrolment=(2,),
        structure=rm(4, 2.0, 0.3),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    assert procedure.cell["id"] == FIXED_CELL
    report = procedure.closed_form((0.0, 0.5))
    assert report.claim == ai.DERIVED_NOT_MEASURED
    assert report.measurement.unit == "capability:propagation_chain.adaptive_repeated_measures"
    assert report.procedure_identity == procedure.identity
    assert report.route == "cluster_robust_unit_summaries"
    body = report.body
    assert body["unit_summary_variance"] == pytest.approx(0.95, abs=TOL)
    assert body["design_effect"] == pytest.approx(1.9, abs=TOL)
    assert body["marginal_variance"] == pytest.approx(2.0, abs=TOL)
    assert body["measurements"] == 4
    assert body["revealed_units"] == 2
    assert body["contrast_value"] == pytest.approx(0.5, abs=TOL)
    law = body["exact_law"]
    assert law["undefined_mass"] == pytest.approx(0.5, abs=TOL)
    assert len(law["components"]) == 1
    assert law["components"][0]["weight"] == pytest.approx(0.5, abs=TOL)
    assert law["components"][0]["variance"] == pytest.approx(1.9, abs=TOL)
    assert law["mean"] == pytest.approx(0.5, abs=TOL)


def test_a_cluster_mean_has_variance_between_plus_within_over_members():
    procedure = declare(
        assignment=EVEN,
        enrolment=(2,),
        structure=ai.OutcomeStructure.hierarchical(5, 0.5, 1.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    assert procedure.cell["outcome"] == "hierarchical_clustered"
    body = procedure.closed_form((1.0, 1.0)).body
    assert body["unit_summary_variance"] == pytest.approx(0.5 + 1.5 / 5, abs=TOL)
    assert body["design_effect"] == pytest.approx(2.0, abs=TOL)


def test_autoregressive_gls_has_the_closed_form_variance():
    # m = 3, rho = 0.5, sigma^2 = 1: GLS (1 + rho) / (2 + (m - 2)(1 - rho)) = 0.6;
    # the mean has 5.5 / 9.
    def variance(summary: str) -> float:
        procedure = declare(
            assignment=EVEN,
            enrolment=(4,),
            structure=ai.OutcomeStructure.repeated_measures(
                3, 1.0, ai.WithinUnitCorrelation.autoregressive(0.5)
            ),
            analysis=ai.FinalAnalysis.cluster_robust(summary),
        )
        return procedure.closed_form((0.0, 0.0)).body["unit_summary_variance"]

    assert variance("gls") == pytest.approx(0.6, abs=TOL)
    assert variance("mean") == pytest.approx(5.5 / 9.0, abs=TOL)


def test_the_derived_fixed_sample_report_separates_exact_values_from_monte_carlo_error():
    procedure = declare(
        assignment=EVEN,
        enrolment=(12,),
        structure=rm(3, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    report = require_success(procedure.derive((0.0, 0.25), replications=4000, seed=13))
    assert report.claim == ai.DERIVED_NOT_MEASURED
    body = report.body
    assert body["kind"] == "derived"
    assert body["paradigm"] == "frequentist_fixed_sample"
    assert body["unit_summary_variance"] == pytest.approx(2.0 * 2.0 / 3.0, abs=TOL)
    assert body["design_effect"] == pytest.approx(2.0, abs=TOL)
    exact = body["exact_law"]
    simulated = body["simulated"]
    assert simulated["monte_carlo_standard_error"] > 0.0
    assert abs(simulated["bias"]) <= 5.0 * simulated["monte_carlo_standard_error"]
    assert simulated["variance"] == pytest.approx(exact["variance"], rel=0.1)


def test_the_weighting_route_is_labelled_under_epsilon_greedy():
    procedure = declare(
        assignment=GREEDY,
        enrolment=(1,) * 30,
        structure=rm(3, 1.0, 0.4),
        analysis=ai.FinalAnalysis.adaptively_weighted(),
    )
    assert procedure.cell["id"] == GREEDY_CELL
    assert procedure.cell["paradigm"] == "frequentist_adaptive_weighting"
    report = require_success(procedure.derive((0.0, 0.5), replications=2000, seed=13))
    assert report.route == "adaptively_weighted_unit_scores"
    body = report.body
    assert body["paradigm"] == "frequentist_adaptive_weighting"
    assert body["exact_law"] is None
    assert body["enrolled"] == 30


def test_a_fixed_sample_analysis_after_adaptive_assignment_is_refused():
    procedure = declare(
        assignment=GREEDY,
        enrolment=(1,) * 20,
        structure=rm(3, 1.0, 0.4),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    detail = reason_details.adaptive_inference.FIXED_SAMPLE_DESIGN_ADAPTIVE
    refused(lambda: require_success(procedure.derive((0.0, 0.5), replications=10, seed=1)), detail)
    refused(
        lambda: procedure.derive_paradigm(
            "frequentist_fixed_sample", (0.0, 0.5), replications=10, seed=1
        ),
        detail,
    )


def test_an_independence_assumption_for_dependent_measurements_is_refused():
    procedure = declare(
        assignment=EVEN,
        enrolment=(10,),
        structure=rm(4, 1.0, 0.3),
        analysis=ai.FinalAnalysis.pooled_independent(),
    )
    refused(
        lambda: require_success(procedure.derive((0.0, 0.0), replications=10, seed=1)),
        reason_details.adaptive_inference.INDEPENDENCE_ASSUMED_FOR_DEPENDENT_MEASUREMENTS,
    )
    # Independence declared as a zero correlation is admitted.
    independent = declare(
        assignment=EVEN,
        enrolment=(10,),
        structure=rm(4, 1.0, 0.0),
        analysis=ai.FinalAnalysis.pooled_independent(),
    )
    report = require_success(independent.derive((0.0, 0.0), replications=200, seed=1))
    assert report.claim == ai.DERIVED_NOT_MEASURED
    assert report.body["design_effect"] == pytest.approx(1.0, abs=TOL)


def test_a_paradigm_that_is_not_derived_for_the_cell_is_refused():
    procedure = declare(
        assignment=GREEDY,
        enrolment=(1,) * 20,
        structure=rm(3, 1.0, 0.4),
        analysis=ai.FinalAnalysis.adaptively_weighted(),
    )
    refused(
        lambda: procedure.derive_paradigm(
            "anytime_valid_frequentist", (0.0, 0.5), replications=10, seed=1
        ),
        reason_details.adaptive_inference.REPEATED_MEASURES_PARADIGM_NOT_DERIVED,
    )


def test_a_guarantee_is_not_paired_across_cells():
    procedure = declare(
        assignment=GREEDY,
        enrolment=(1,) * 20,
        structure=rm(3, 1.0, 0.4),
        analysis=ai.FinalAnalysis.adaptively_weighted(),
    )
    accepted = procedure.transfer_guarantee(GREEDY_CELL, "frequentist_adaptive_weighting")
    assert accepted.body == {"kind": "cell_transfer", "cell_id": GREEDY_CELL}
    for cell_id, paradigm in (
        (
            "epsilon_greedy/single_outcome/final_analysis_only/no_stopping",
            "frequentist_adaptive_weighting",
        ),
        (
            "epsilon_greedy/hierarchical_clustered/final_analysis_only/no_stopping",
            "frequentist_adaptive_weighting",
        ),
        (
            "epsilon_greedy/repeated_measures/fixed_interim_looks/no_stopping",
            "frequentist_adaptive_weighting",
        ),
        (GREEDY_CELL, "anytime_valid_frequentist"),
    ):
        refused(
            lambda cell_id=cell_id, paradigm=paradigm: procedure.transfer_guarantee(
                cell_id, paradigm
            ),
            reason_details.adaptive_inference.GUARANTEE_NOT_TRANSFERABLE,
        )


def test_the_identity_changes_with_the_declared_dependence_at_unchanged_shape():
    def at(rho: float) -> str:
        return declare(
            assignment=EVEN,
            enrolment=(10,),
            structure=rm(4, 1.0, rho),
            analysis=ai.FinalAnalysis.cluster_robust(),
        ).identity

    assert at(0.3) == at(0.3)
    assert at(0.3) != at(0.4)


# ------------------------------------------------------------------ posterior of the arm means
#
# Oracle in pure Python: two compound-symmetric measurements per unit (variance 2, correlation
# 1/2) give the unit-mean variance v = 2 * 1.5 / 2 = 1.5; arm k has precision 1/prior_var + n_k/v
# and mean (prior_mean/prior_var + sum_k/v)/precision over the unit means.

POSTERIOR_PRIORS = ((0.0, 4.0), (1.0, 2.0))
POSTERIOR_UNITS = (
    (0, (1.0, 3.0)),
    (0, (2.0, 2.0)),
    (1, (4.0, 6.0)),
    (1, (5.0, 7.0)),
    (1, (3.0, 5.0)),
)


def _posterior_units(probabilities):
    return [(arm, y, p) for (arm, y), p in zip(POSTERIOR_UNITS, probabilities, strict=True)]


def _hand_posterior():
    v = 1.5
    out = []
    for arm, (m0, v0) in enumerate(POSTERIOR_PRIORS):
        means = [sum(y) / 2.0 for a, y in POSTERIOR_UNITS if a == arm]
        precision = 1.0 / v0 + len(means) / v
        out.append(((m0 / v0 + sum(means) / v) / precision, precision**-0.5))
    return out


def test_the_posterior_matches_the_hand_calculation_and_is_unsupported():
    from statistics import NormalDist

    procedure = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    posterior = require_success(
        procedure.posterior(
            priors=POSTERIOR_PRIORS, units=_posterior_units([0.5] * 5), credible_level=0.95
        )
    )
    (m0, s0), (m1, s1) = _hand_posterior()
    assert posterior.arms[0]["mean"] == pytest.approx(m0, abs=TOL)
    assert posterior.arms[1]["mean"] == pytest.approx(m1, abs=TOL)
    assert posterior.arms[0]["standard_deviation"] == pytest.approx(s0, abs=TOL)
    contrast = posterior.contrast
    sd = (s0**2 + s1**2) ** 0.5
    z = NormalDist().inv_cdf(0.975)
    assert contrast["mean"] == pytest.approx(m1 - m0, abs=TOL)
    assert contrast["standard_deviation"] == pytest.approx(sd, abs=TOL)
    assert contrast["interval"][0] == pytest.approx(m1 - m0 - z * sd, abs=1e-8)
    assert contrast["interval"][1] == pytest.approx(m1 - m0 + z * sd, abs=1e-8)
    assert contrast["probability_positive"] == pytest.approx(
        NormalDist().cdf((m1 - m0) / sd), abs=1e-9
    )
    assert posterior.estimator_id == "bayesian.repeated_measures_arm_contrast"
    assert posterior.supported is False
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert posterior.calibration == "not_measured"
    assert posterior.measurement.unit == "capability:propagation_chain.adaptive_repeated_measures"


def test_the_posterior_is_independent_of_the_assignment_probabilities_and_keeps_them():
    fixed = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    greedy = declare(
        assignment=GREEDY,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.adaptively_weighted(),
    )
    probabilities = [0.9, 0.2, 0.35, 0.8, 0.6]
    a = require_success(fixed.posterior(priors=POSTERIOR_PRIORS, units=_posterior_units([0.5] * 5)))
    b = require_success(
        greedy.posterior(priors=POSTERIOR_PRIORS, units=_posterior_units(probabilities))
    )
    assert a.contrast == b.contrast
    assert a.arms == b.arms
    assert b.selection_evidence["adaptive"] is True
    assert b.selection_evidence["assignment_probabilities"] == probabilities


def test_an_unobserved_selection_and_an_unobserved_arm_are_refused():
    procedure = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    refused(
        lambda: require_success(
            procedure.posterior(
                priors=POSTERIOR_PRIORS,
                units=_posterior_units([0.5] * 5),
                selection="depends_on_unobserved",
            )
        ),
        reason_details.adaptive_inference.SELECTION_NOT_IGNORABLE,
    )
    only_one_arm = [(1, y, 0.5) for arm, y in POSTERIOR_UNITS if arm == 1]
    refused(
        lambda: require_success(procedure.posterior(priors=POSTERIOR_PRIORS, units=only_one_arm)),
        reason_details.adaptive_inference.ARM_NOT_OBSERVED,
    )


def test_the_posterior_artifact_round_trips_and_refuses_a_forgery():
    procedure = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    posterior = require_success(
        procedure.posterior(priors=POSTERIOR_PRIORS, units=_posterior_units([0.5] * 5))
    )
    # Historical envelope compatibility remains tested independently of the
    # additive self-contained canonical export.
    import json

    from antecedent._freeze import thaw

    text, refusal = procedure._handle.posterior_artifact(json.dumps(thaw(posterior.report)))
    assert refusal is None
    from antecedent._artifact_protocol import inspect_artifact

    historical = inspect_artifact(text.encode("utf-8"))
    assert historical.acceptance.unresolved == ("declared_repeated_measures_procedure",)
    assert not historical.acceptance.replayed and not historical.acceptance.replayable
    # An independently re-declared procedure loads and recomputes it.
    again = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    ).load_posterior(text)
    assert again.contrast == posterior.contrast
    edited = text.replace('"supported":false', '"supported":true')
    assert edited != text
    with pytest.raises(AdaptiveInferenceRefusal):
        procedure.load_posterior(edited)
    other = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 3.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    with pytest.raises(AdaptiveInferenceRefusal):
        other.load_posterior(text)


def test_self_contained_posterior_exports_replay_in_fresh_process_and_bind_exact_premises(tmp_path):
    import json
    import subprocess
    import sys

    from antecedent._artifact_protocol import ExportedArtifact, load_scientific

    procedure = declare(
        assignment=EVEN,
        enrolment=(5,),
        structure=rm(2, 2.0, 0.5),
        analysis=ai.FinalAnalysis.cluster_robust(),
    )
    posterior = require_success(
        procedure.posterior(priors=POSTERIOR_PRIORS, units=_posterior_units([0.5] * 5))
    )
    from antecedent.outcomes import as_outcome

    outcome = as_outcome(posterior)
    assert outcome.answer.kind == "distribution"
    assert outcome.uncertainty.summary == "posterior_equal_tailed_credible_interval"
    assert outcome.uncertainty.reason == "uncalibrated_posterior"
    assert not outcome.support.available
    assert outcome.identities["procedure_identity"] == procedure.identity
    artifact = outcome.export()
    assert isinstance(artifact, ExportedArtifact)
    assert artifact.kind == "antecedent.repeated_measures_posterior_bundle"
    assert artifact.family_identity != procedure.identity
    assert bytes(procedure.export(posterior)) == bytes(artifact)
    restored = require_success(
        ai.consume_repeated_measures_posterior_artifact(
            artifact,
            artifact.family_identity,
        )
    )
    assert restored.contrast == posterior.contrast
    assert restored.arms == posterior.arms
    assert restored.acceptance.status == "replayed"
    assert restored.acceptance.replayable
    assert not restored.supported
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert restored.calibration == "not_measured"
    assert bytes(restored.export()) == bytes(artifact)
    generic = load_scientific(artifact, expected=artifact.expectation)
    assert generic.contrast == posterior.contrast
    assert generic.acceptance.identity_bound

    path = tmp_path / "posterior.json"
    path.write_bytes(bytes(artifact))
    script = (
        "import json,sys\n"
        "from antecedent.adaptive_inference import consume_repeated_measures_posterior_artifact\n"
        "from antecedent.outcomes import require_success\n"
        "r=require_success(consume_repeated_measures_posterior_artifact(open(sys.argv[1],'rb').read(),sys.argv[2]))\n"
        "print(json.dumps({'contrast':r.contrast,'status':r.acceptance.status,'replayable':r.acceptance.replayable}))\n"
    )
    output = subprocess.run(
        [sys.executable, "-c", script, str(path), artifact.family_identity],
        check=True,
        capture_output=True,
        text=True,
    )
    fresh = json.loads(output.stdout)
    expected_contrast = dict(posterior.contrast)
    expected_contrast["interval"] = list(expected_contrast["interval"])
    assert fresh["contrast"] == expected_contrast
    assert fresh["status"] == "replayed"
    assert fresh["replayable"]

    from antecedent.errors import CausalSerializationError

    with pytest.raises(CausalSerializationError):
        ai.consume_repeated_measures_posterior_artifact(artifact, "0" * 64)
    envelope = json.loads(artifact.family_data)
    expected = artifact.family_identity

    # JSON object member order, including nested declaration objects, does
    # not carry scientific meaning. Supply the retained expectation so a
    # refusal cannot pass this test merely because no identity was provided.
    def reverse_members(value):
        if isinstance(value, dict):
            return {key: reverse_members(value[key]) for key in reversed(value)}
        if isinstance(value, list):
            return [reverse_members(item) for item in value]
        return value

    reordered = json.dumps(reverse_members(envelope)).encode()
    assert reordered != artifact.family_data
    from container_edit import edit_family

    replayed = require_success(
        ai.consume_repeated_measures_posterior_artifact(
            edit_family(artifact.data, lambda _family: reordered), expected
        )
    )
    assert replayed.contrast == posterior.contrast

    # The posterior is an opaque string inside the bundle. Even whitespace
    # in that string changes its bytes. Vary both parts independently and
    # together, with and without a forged embedded identity.
    for change_premise in (False, True):
        for change_text in (False, True):
            for change_identity in (False, True):
                if not (change_premise or change_text or change_identity):
                    continue
                candidate = json.loads(reordered)
                if change_premise:
                    candidate["declaration"]["structure"]["variance"] = 3.0
                if change_text:
                    candidate["posterior"] += " "
                if change_identity:
                    candidate["identity"] = "0" * 64
                with pytest.raises(
                    CausalSerializationError, match="posterior bundle identity mismatch"
                ):
                    ai.consume_repeated_measures_posterior_artifact(
                        edit_family(
                            artifact.data, lambda _family, c=candidate: json.dumps(c).encode()
                        ),
                        expected,
                    )
