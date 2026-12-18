"""Smoothed dose-response transport grid."""

import dataclasses

import antecedent as ac
import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent._artifact_protocol import family_bytes
from antecedent.errors import (
    CausalCancelledError,
    CausalError,
    CausalResourceError,
    CausalSerializationError,
    CausalUnsupportedError,
    CausalValueError,
)
from antecedent.outcomes import require_success
from antecedent.transport import advanced

DESIGNS = ("nested_cohort", "independent_samples")
H = 0.5
GRID = (1.0, 2.0, 3.0)


def density(a, z):
    """The known conditional dose density on [0, 4]."""
    return 0.25 * (1.0 + 0.6 * np.tanh(z) * (a - 2.0) / 2.0)


def truth(a, h=H, mean=0.6):
    """psi_h(a) = a^2 + h^2/5 + m_T (1 + a/2) for y = a^2 + z (1 + a/2) + e."""
    return a * a + h * h / 5.0 + mean * (1.0 + a / 2.0)


def fixture(
    design="independent_samples",
    shift=0.6,
    n_trial=2000,
    n_target=1500,
    seed=3,
    grid=GRID,
    provenance="known",
):
    rng = np.random.default_rng(seed)
    total = n_trial + n_target
    if design == "nested_cohort":
        source = rng.random(total) < n_trial / total
    else:
        source = np.arange(total) < n_trial
    z = np.where(source, rng.normal(size=total), shift + rng.normal(size=total))
    # Exact draws from pi(. | z) by rejection from the uniform law on [0, 4].
    a = np.empty(total)
    pending = np.arange(total)
    while pending.size:
        candidate = 4.0 * rng.random(pending.size)
        accept = rng.random(pending.size) * 0.4 < density(candidate, z[pending])
        a[pending[accept]] = candidate[accept]
        pending = pending[~accept]
    y = a * a + z * (1.0 + a / 2.0) + rng.normal(size=total)
    data = advanced.SmoothedDoseData(
        {"z": z},
        np.where(source, y, 0.0),
        np.where(source, a, 0.0),
        np.where(source, density(a, z), 0.0),
        [bool(v) for v in source],
        design,
    )
    graph = ac.Admg.from_edges(["z", "a", "y"], [("z", "y"), ("a", "y")])
    query = advanced.SmoothedDoseQuery(
        graph,
        advanced.SelectionDiagram("trial", "target", ["z"]),
        "a",
        "y",
        grid,
        H,
        (0.0, 4.0),
        density_provenance=provenance,
    )
    return query, data


def options(**kwargs):
    return advanced.SmoothedDoseOptions(folds=3, **kwargs)


@pytest.mark.parametrize("design", DESIGNS)
def test_known_truth_grid_under_each_design(design):
    query, data = fixture(design)
    result = require_success(
        advanced.prepare_smoothed_dose(
            query, data, options=options(), execution=ac.Execution(seed=5)
        ).estimate()
    )
    assert [p.dose for p in result.grid] == list(GRID)
    for point in result.grid:
        assert point.estimate == pytest.approx(truth(point.dose), abs=0.1)
        assert point.quadrature["estimate_error"] < 1e-9
        assert point.estimate == pytest.approx(point.plug_in + point.augmentation, abs=1e-12)
    assert result.interval is None
    assert result.uncertainty["status"] == "point_only"
    assert result.sampling == design
    assert result.query["bandwidth"] == H and result.query["kernel"] == "epanechnikov"
    assert len(result.provenance) == 6
    assert result.folds["scheme"] == "stratified_seeded_source_and_target"
    assert result.certificate["formula"] == "standardize"


def test_prepare_smoothed_dose_retains_a_checked_plan_after_builder_disposal():
    builder_query, builder_data = fixture()
    study = advanced.prepare_smoothed_dose(
        builder_query, builder_data, options=options(), execution=ac.Execution(seed=7)
    )
    del builder_query, builder_data
    # The retained plan holds the certificate and the query: estimating never identifies.
    plan = require_success(study.estimate())
    assert plan.certificate["formula"] == "standardize"
    assert plan.certificate["over"] == (0,)
    assert plan.query["grid"] == GRID
    assert plan[2.0].estimate == pytest.approx(truth(2.0), abs=0.1)


@pytest.mark.parametrize("design", DESIGNS)
def test_estimate_executes_the_retained_plan_after_builder_disposal(design):
    builder_query, builder_data = fixture(design)
    study = advanced.prepare_smoothed_dose(
        builder_query, builder_data, options=options(), execution=ac.Execution(seed=7)
    )
    del builder_query, builder_data
    plan = require_success(study.estimate())
    assert require_success(study.estimate()).execution_id == plan.execution_id
    assert plan.sampling == design
    assert all(
        p.smoothing_bias["local_quadratic_bias"] == pytest.approx(H * H / 5, abs=0.005)
        for p in plan.grid
    )


def test_rebinding_rows_re_executes_the_retained_plan_on_a_new_branch():
    builder_query, builder_data = fixture()
    study = advanced.prepare_smoothed_dose(
        builder_query, builder_data, options=options(), execution=ac.Execution(seed=7)
    )
    first = require_success(study.estimate())
    del builder_query, builder_data
    _, fresh = fixture(seed=9)
    rebound = study.bind_snapshot(fresh)
    plan = require_success(rebound.estimate())
    assert plan.execution_id != first.execution_id
    assert plan.premises_digest == first.premises_digest
    assert plan.certificate == first.certificate
    # The original branch keeps its rows and its answer.
    assert require_success(study.estimate()).execution_id == first.execution_id
    with pytest.raises((ValueError, CausalUnsupportedError), match="reprepare_required"):
        study.bind_snapshot(dataclasses.replace(fresh, sampling="nested_cohort"))
    with pytest.raises(TypeError, match="bind_snapshot requires SmoothedDoseData"):
        study.bind_snapshot(object())


@pytest.mark.parametrize("design", DESIGNS)
def test_prepare_once_estimate_export_and_independent_consume_after_builder_disposal(design):
    builder_query, builder_data = fixture(design)
    study = advanced.prepare_smoothed_dose(
        builder_query, builder_data, options=options(), execution=ac.Execution(seed=7)
    )
    del builder_query, builder_data
    result = require_success(study.estimate())
    artifact = bytes(result.export())
    plan = advanced.consume_smoothed_dose(artifact)
    assert plan.grid == result.grid
    assert plan.execution_id == result.execution_id
    assert plan.premises_digest == result.premises_digest
    assert plan.evidence_digest == result.evidence_digest
    assert plan.variable_names == ("z", "a", "y")
    assert plan.provenance == result.provenance


def test_consumer_replays_the_grid_after_builder_disposal():
    builder_query, builder_data = fixture()
    study = advanced.prepare_smoothed_dose(
        builder_query, builder_data, options=options(), execution=ac.Execution(seed=7)
    )
    result = require_success(study.estimate())
    artifact = bytes(result.export())
    del builder_query, builder_data, study
    # The artifact alone (certificate, rows, fold models) replays the plan's grid.
    plan = advanced.consume_smoothed_dose(artifact)
    assert [p.estimate for p in plan.grid] == [p.estimate for p in result.grid]
    assert plan.folds == result.folds
    assert plan.to_dict()["interval"] is None


def test_smoothed_dose_estimator_menu_reads_the_retained_plan_after_builder_disposal():
    builder_query, builder_data = fixture()
    menu = advanced.smoothed_dose_estimator_menu(builder_query)
    assert menu.selection == "manual"
    assert menu.eligible == ("smoothed_dose_transport_aipw",)
    assert (
        menu["kennedy_local_linear_point_curve"].refusal["detail"]
        == reason_details.dose_response.TARGET_NOT_SMOOTHED
    )
    assert (
        menu["generalized_propensity_estimated_density"].refusal["detail"]
        == reason_details.dose_response.ESTIMATED_DOSE_DENSITY
    )
    assert not any("recommend" in repr(entry).lower() for entry in menu.entries)
    tuned = advanced.smoothed_dose_estimator_menu(
        builder_query, options=options(quadrature_nodes=32)
    )
    assert any("32-node" in s for s in tuned["smoothed_dose_transport_aipw"].support_requirements)
    study = advanced.prepare_smoothed_dose(
        builder_query, builder_data, options=options(), execution=ac.Execution(seed=7)
    )
    del builder_query, builder_data
    # The retained plan carries the certificate, query and options the menu is derived from.
    plan = study.estimator_menu()
    assert plan["smoothed_dose_transport_aipw"].refusal is None
    assert plan["smoothed_dose_transport_aipw"].sampling_design == ("independent_samples",)
    assert require_success(study.estimate())[2.0].estimate == pytest.approx(truth(2.0), abs=0.1)


def test_refusals_carry_their_reason_codes():
    query, data = fixture()
    with pytest.raises(
        CausalUnsupportedError, match=reason_details.dose_response.GRID_OUTSIDE_DOSE_SUPPORT
    ) as info:
        advanced.prepare_smoothed_dose(
            dataclasses.replace(query, grid=(3.8,)), data, options=options()
        )
    assert info.value.reason_code == "transport_support_failure"
    with pytest.raises(
        CausalUnsupportedError, match=reason_details.dose_response.ESTIMATED_DOSE_DENSITY
    ) as info:
        advanced.prepare_smoothed_dose(
            dataclasses.replace(query, density_provenance="estimated"), data, options=options()
        )
    assert info.value.reason_code == "route_not_supported"
    for target, detail in (
        ("point_curve", reason_details.dose_response.TARGET_NOT_SMOOTHED),
        ("derivative", reason_details.dose_response.TARGET_NOT_SMOOTHED),
        ("simultaneous_band", reason_details.dose_response.CATE_OR_SIMULTANEOUS),
    ):
        with pytest.raises(CausalUnsupportedError, match=detail) as info:
            advanced.prepare_smoothed_dose(query, data, options=options(), target=target)
        assert info.value.reason_code == "route_not_supported"
    with pytest.raises(
        CausalUnsupportedError, match=reason_details.dose_response.KERNEL_NOT_SUPPORTED
    ) as info:
        advanced.prepare_smoothed_dose(
            dataclasses.replace(query, kernel="gaussian"), data, options=options()
        )
    assert info.value.reason_code == "route_not_supported"
    with pytest.raises(
        CausalUnsupportedError, match=reason_details.dose_response.NON_IID_DESIGN
    ) as info:
        advanced.prepare_smoothed_dose(
            query, dataclasses.replace(data, sampling="clustered"), options=options()
        )
    assert info.value.reason_code == "sampling_dependence_unknown"
    with pytest.raises(
        CausalUnsupportedError, match=reason_details.dose_response.BOUNDS_EXCEEDED
    ) as info:
        advanced.prepare_smoothed_dose(query, data, options=options(quadrature_nodes=64))
    assert info.value.reason_code == "route_not_supported"
    with pytest.raises(CausalValueError):
        advanced.SmoothedDoseOptions(min_membership_probability=0.7)
    # Weak membership overlap refuses rather than extrapolating.
    far_query, far = fixture(shift=3.0)
    study = advanced.prepare_smoothed_dose(far_query, far, options=options())
    with pytest.raises(
        CausalUnsupportedError, match=reason_details.dose_response.MEMBERSHIP_OVERLAP
    ) as info:
        require_success(study.estimate())
    assert info.value.reason_code == "transport_support_failure"
    # Below the replicate floor the point is kept and the interval withheld.
    below = require_success(
        advanced.prepare_smoothed_dose(
            query, data, options=options(bootstrap=1), execution=ac.Execution(seed=2)
        ).estimate()
    )
    assert below.uncertainty["detail"] == reason_details.dose_response.BOOTSTRAP_BELOW_FLOOR


def _with_source_edit(data, field, edit):
    """A copy of ``data`` with ``edit(values, first_source_row)`` applied to one field."""
    values = np.array(getattr(data, field), dtype=float)
    edit(values, data.source.index(True))
    return dataclasses.replace(data, **{field: values})


def _refusal(call):
    """Run a refused call and return its (reason code, namespaced detail)."""
    with pytest.raises(CausalUnsupportedError, match="dose_response[.]") as info:
        call()
    detail = next(w for w in str(info.value).split() if w.startswith("dose_response."))
    return info.value.reason_code, detail.rstrip(":")


def test_support_learner_and_quadrature_refusals_carry_code_and_detail():
    query, data = fixture()

    def prepare(data=data, **kwargs):
        return lambda: advanced.prepare_smoothed_dose(query, data, options=options(**kwargs))

    def floor(values, row):
        values[row] = 1e-4

    def invalid(values, row):
        values[row] = 0.0

    assert _refusal(prepare(_with_source_edit(data, "dose_density", floor))) == (
        "transport_support_failure",
        reason_details.dose_response.DOSE_DENSITY_FLOOR,
    )
    assert _refusal(prepare(_with_source_edit(data, "dose_density", invalid))) == (
        "transport_support_failure",
        reason_details.dose_response.DOSE_DENSITY_INVALID,
    )
    assert _refusal(prepare(min_local_ess=1e6)) == (
        "transport_support_failure",
        reason_details.dose_response.LOCAL_DOSE_ESS,
    )
    rounded = dataclasses.replace(
        data, dose=[round(a) if s else a for a, s in zip(data.dose, data.source, strict=True)]
    )
    assert _refusal(prepare(rounded)) == (
        "treatment_support_too_discrete",
        reason_details.dose_response.DOSE_TOO_DISCRETE,
    )
    assert _refusal(prepare(outcome=ac.learners.NeuralNet())) == (
        "route_not_supported",
        reason_details.dose_response.LEARNER_NOT_PORTABLE,
    )
    # A tree learner's fitted curve is not piecewise polynomial in the dose: the two
    # quadrature rules are compared on every target row and a tight tolerance refuses.
    trees = ac.learners.GradientBoostedTrees(trees=5, depth=2)
    study = advanced.prepare_smoothed_dose(
        query,
        data,
        options=options(outcome=trees, quadrature_tolerance=1e-12),
        execution=ac.Execution(seed=3),
    )
    assert _refusal(lambda: require_success(study.estimate())) == (
        "transport_numerical_failure",
        reason_details.dose_response.QUADRATURE_TOLERANCE,
    )
    # A linear fit is integrated exactly, so the same tolerance is never gated.
    exact = require_success(
        advanced.prepare_smoothed_dose(
            query,
            data,
            options=options(quadrature_tolerance=1e-300),
            execution=ac.Execution(seed=3),
        ).estimate()
    )
    assert all(p.quadrature["exact"] and p.quadrature["pieces"] == 1 for p in exact.grid)


def test_consumer_limits_cancellation_and_replay_refusals_are_typed():
    query, data = fixture()
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(), execution=ac.Execution(seed=7)
    )
    artifact = bytes(require_success(study.estimate()).export())
    roomy = ac.Execution(limits=ac.ResourceLimits(memory_bytes=512 * 1024 * 1024))
    assert advanced.consume_smoothed_dose(artifact, execution=roomy).grid
    # The memory limit also bounds admission of untrusted bytes: well below the artifact's size
    # it is refused before replay, and one that admits the bytes leaves too little for the replay.
    below = ac.Execution(limits=ac.ResourceLimits(memory_bytes=len(artifact) // 2))
    with pytest.raises(CausalSerializationError, match="untrusted artifact ceiling"):
        advanced.consume_smoothed_dose(artifact, execution=below)
    # The ceiling is on the family bytes the native reader sees, not on the container around them.
    tight = ac.Execution(limits=ac.ResourceLimits(memory_bytes=len(family_bytes(artifact))))
    with pytest.raises(CausalResourceError, match="replay workspace above the memory limit"):
        advanced.consume_smoothed_dose(artifact, execution=tight)
    with pytest.raises(CausalValueError, match="memory_bytes"):
        ac.Execution(limits=ac.ResourceLimits(memory_bytes=-1))
    # A cancelled token reaches the replay: a reason-coded replay refusal.
    token = ac.state.CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError, match="cancelled") as info:
        advanced.consume_smoothed_dose(artifact, execution=ac.Execution(cancel=token))
    assert info.value.reason_code == "transport_budget_cancel"


def test_a_tampered_artifact_or_relabelled_names_fail_consumption_with_typed_errors():
    query, data = fixture()
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(), execution=ac.Execution(seed=7)
    )
    # A preparation owns no artifact: only a completed estimate exports one.
    assert "export" not in study.inspect().operations
    with pytest.raises(CausalUnsupportedError, match="no portable artifact"):
        study.export()
    # The tamper cases edit the family's own frame, which is what the family reader takes.
    artifact = require_success(study.estimate()).export().family_data
    with pytest.raises(CausalSerializationError):
        advanced.consume_smoothed_dose(artifact[:-40])
    with pytest.raises(CausalSerializationError):
        advanced.consume_smoothed_dose(b"not an artifact")
    tampered = bytearray(artifact)
    for offset in (len(artifact) // 2, len(artifact) // 3, len(artifact) - 200):
        tampered[offset] ^= 0x55
    with pytest.raises(CausalSerializationError):
        advanced.consume_smoothed_dose(bytes(tampered))
    with pytest.raises(CausalResourceError, match="row count"):
        advanced.consume_smoothed_dose(artifact, max_rows=10)
    # A foreign learned-continuous frame is not a smoothed-dose artifact.
    with pytest.raises(CausalSerializationError, match="smoothed dose"):
        advanced.consume_smoothed_dose(b"ANTECEDENT-LEARNED-CONTINUOUS\x01" + artifact[25:])
    # The frame carries the variable names as a CBOR array right after the prefix; swapping
    # "z" and "y" there (same length) leaves the inner artifact intact, and consumption
    # refuses the names against the verified name mapping.
    names = b"\x83\x61z\x61a\x61y"
    assert artifact.count(names) == 1
    relabelled = artifact.replace(names, b"\x83\x61y\x61a\x61z")
    with pytest.raises(CausalSerializationError, match="variable names do not match"):
        advanced.consume_smoothed_dose(relabelled)


def test_the_interval_route_reports_the_bootstrap_interval_with_its_calibration():
    query, data = fixture()
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(bootstrap=199), execution=ac.Execution(seed=4)
    )
    interval = require_success(study.interval())
    # A pointwise interval about each grid dose, or the stated reason none was produced.
    if interval["reason"] is not None:
        assert interval["reason"]
    else:
        assert all(lo <= hi for lo, hi in interval["intervals"])
    assert len(interval["doses"]) == len(interval["intervals"])
    # Failed replicates are reported as (replicate, reason) tuples, none when all succeeded.
    failures = interval["failure_reasons"]
    assert isinstance(failures, list)
    assert all(
        isinstance(item, tuple) and isinstance(item[0], int) and item[1] for item in failures
    )
    assert not failures or interval["reason"] is not None
    assert interval["calibration"]["status"] in {
        "calibrated",
        "outside_measured_scope",
        "measured_below_nominal",
        "not_measured",
    }
    # The point result records the request; the interval is formed by the interval route.
    result = require_success(study.estimate())
    assert result.uncertainty["status"] == "bootstrap_interval_requested"
    assert result.uncertainty["reason"] == "joint_outer_bootstrap"
    assert result.interval is None
    consumed = advanced.consume_smoothed_dose(bytes(result.export()))
    assert consumed.uncertainty == result.uncertainty
    assert consumed.interval is None


def test_failed_bootstrap_replicates_are_reported_and_withhold_the_interval():
    query, data = fixture(n_trial=1200, n_target=600)
    dose = np.asarray(data.dose)[np.asarray(data.source, dtype=bool)]
    # Distinct source doses under each grid kernel (Epanechnikov weight is positive strictly
    # inside the bandwidth); the point run passes at the smallest count, a resample that
    # drops any of those doses falls below it.
    floor = min(np.unique(dose[np.abs(dose - grid) < H]).size for grid in GRID)
    study = advanced.prepare_smoothed_dose(
        query,
        data,
        options=options(bootstrap=20, min_distinct_doses=floor),
        execution=ac.Execution(seed=4),
    )
    interval = require_success(study.interval())
    failures = interval["failure_reasons"]
    assert failures, "no replicate fell below the distinct-dose floor"
    replicates = [replicate for replicate, _ in failures]
    assert replicates == sorted(set(replicates))
    assert all(0 <= replicate < 20 for replicate in replicates)
    assert all(isinstance(reason, str) and reason for _, reason in failures)
    assert all(band is None for band in interval["intervals"])
    assert interval["reason"] == "bootstrap_replicate_failure"


def posterior_model(**kwargs):
    arguments = {
        "intercept_scale": 10.0,
        "coefficient_scale": 10.0,
        "residual_variance": 1.0,
        "min_local_rows": 50,
        "draws": 20_000,
    }
    arguments.update(kwargs)
    return advanced.SmoothedDosePosteriorModel(**arguments)


@pytest.mark.parametrize("design", DESIGNS)
def test_posterior_covers_the_closed_form_target_with_the_joint_covariance(design):
    query, data = fixture(design)
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(), execution=ac.Execution(seed=7)
    )
    result = require_success(study.posterior(posterior_model()))
    row = result.posterior
    assert row.estimator == "bayesian.smoothed_dose"
    assert (row.uncertainty, row.calibration, row.supported) == ("posterior", "not_measured", False)
    assert row.coordinates == ("psi_h(1)", "psi_h(2)", "psi_h(3)")
    # psi_h(a) = a^2 + h^2/5 + mean_T(z) (1 + a/2) for the observed target sample.
    target = np.asarray(data.covariates["z"])[~np.asarray(data.source)]
    exact = np.asarray(row.exact_mean)
    sd = np.sqrt(np.diag(row.exact_covariance_matrix()))
    for index, dose in enumerate(GRID):
        reference = truth(dose, mean=float(target.mean()))
        assert abs(exact[index] - reference) < 4.0 * sd[index] + 0.02
        # The reported interval is the exact Gaussian 95% interval. Whether it covers the
        # target is a property of the rate over data sets (next test), not of one data set.
        assert row.lower[index] == pytest.approx(exact[index] - 1.959964 * sd[index], abs=0.01)
        assert row.upper[index] == pytest.approx(exact[index] + 1.959964 * sd[index], abs=0.01)
        assert row.mean[index] == pytest.approx(exact[index], abs=0.01)
    # The retained joint draws reproduce the exact Gaussian covariance across the grid.
    joint = row.covariance_matrix()
    scale = np.sqrt(np.outer(np.diag(joint), np.diag(joint)))
    assert np.all(np.abs(joint - row.exact_covariance_matrix()) < 0.05 * scale)
    assert result.certificate["formula"] == "standardize"


@pytest.mark.parametrize("design", DESIGNS)
@pytest.mark.measurement_simulation
def test_posterior_intervals_cover_the_closed_form_target_at_the_nominal_rate(design):
    covered = total = 0
    for data_seed in range(3, 15):
        query, data = fixture(design, seed=data_seed)
        row = require_success(
            advanced.prepare_smoothed_dose(
                query, data, options=options(), execution=ac.Execution(seed=7)
            ).posterior(posterior_model(draws=4_000))
        ).posterior
        mean_z = float(np.asarray(data.covariates["z"])[~np.asarray(data.source)].mean())
        for index, dose in enumerate(GRID):
            reference = truth(dose, mean=mean_z)
            covered += int(row.lower[index] < reference < row.upper[index])
            total += 1
    # 36 intervals at 95%: fewer than 31 covering would be a miscalibrated posterior.
    assert covered >= 31, (covered, total)


def test_posterior_artifact_is_consumed_independently_and_refuses_changes():
    query, data = fixture()
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(), execution=ac.Execution(seed=7)
    )
    result = require_success(study.posterior(posterior_model(draws=2_000)))
    artifact = bytes(result.export())
    expected_posterior, expected_certificate = result.posterior, result.certificate
    del query, data, study, result
    consumed = advanced.consume_smoothed_dose_posterior(artifact)
    assert consumed.posterior == expected_posterior
    assert consumed.certificate == expected_certificate
    with pytest.raises(CausalSerializationError):
        advanced.consume_smoothed_dose_posterior(b"not a smoothed dose posterior")
    with pytest.raises(CausalSerializationError, match="smoothed dose posterior"):
        advanced.consume_smoothed_dose_posterior(
            b"ANTECEDENT-SMOOTHED-DOSE\x01"
            + artifact[len(b"ANTECEDENT-SMOOTHED-DOSE-POSTERIOR\x01") :]
        )


def test_posterior_consumer_runs_under_the_callers_execution():
    query, data = fixture()
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(), execution=ac.Execution(seed=7)
    )
    artifact = bytes(require_success(study.posterior(posterior_model(draws=500))).export())
    roomy = ac.Execution(limits=ac.ResourceLimits(memory_bytes=512 * 1024 * 1024))
    assert advanced.consume_smoothed_dose_posterior(artifact, execution=roomy).posterior
    # A memory limit well below the artifact's size refuses its untrusted bytes at admission.
    below = ac.Execution(limits=ac.ResourceLimits(memory_bytes=len(artifact) // 2))
    with pytest.raises(CausalSerializationError, match="untrusted artifact ceiling"):
        advanced.consume_smoothed_dose_posterior(artifact, execution=below)
    # A limit that admits the bytes but not the replay's allocation is a coded resource refusal.
    # The ceiling is on the family bytes the native reader sees, not on the container around them.
    tight = ac.Execution(limits=ac.ResourceLimits(memory_bytes=len(family_bytes(artifact))))
    with pytest.raises((CausalResourceError, CausalCancelledError)) as limited:
        advanced.consume_smoothed_dose_posterior(artifact, execution=tight)
    assert limited.value.reason_code == "transport_budget_cancel"
    # A cancelled token reaches the replay before any work.
    token = ac.state.CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError) as cancelled:
        advanced.consume_smoothed_dose_posterior(artifact, execution=ac.Execution(cancel=token))
    assert cancelled.value.reason_code == "transport_budget_cancel"
    # The replay limits remain typed refusals, and bad limits are rejected up front.
    with pytest.raises(CausalError):
        advanced.consume_smoothed_dose_posterior(artifact, max_rows=1)
    with pytest.raises(CausalValueError, match="max_points"):
        advanced.consume_smoothed_dose_posterior(artifact, max_points=-1)


def test_posterior_refuses_thin_windows_and_undeclared_residual_priors():
    query, data = fixture()
    study = advanced.prepare_smoothed_dose(
        query, data, options=options(), execution=ac.Execution(seed=7)
    )
    with pytest.raises(CausalError, match="local support failure"):
        require_success(study.posterior(posterior_model(min_local_rows=100_000)))
    with pytest.raises(CausalError, match="residual_variance"):
        require_success(study.posterior(posterior_model(residual_variance=None)))
