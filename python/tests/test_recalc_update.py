"""Incremental updates of retained likelihood state, against independent oracles.

The hierarchical normal oracle is a direct numpy evaluation of the marginal likelihood over the
declared grid of between-group scales; the logistic oracle is exact enumeration of the posterior
over a fine coefficient grid. Batch recomputation (starting a fresh session on old plus new
observations) is the oracle for the update itself.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import evidence_ledger as el
from antecedent.errors import CausalResourceError
from antecedent.execution import Execution, ResourceLimits
from antecedent.outcomes import require_success
from antecedent.recalc import RecalcRefusal, Stage, Utility, session_standing
from antecedent.recalc_capabilities import (
    Family,
    Operation,
    RetainedKind,
    require_adapter,
    retained_kind,
)
from antecedent.recalc_update import (
    GlmObservations,
    GroupedObservations,
    HierarchicalNormal,
    ReweightedGlm,
    UpdateRequest,
    UpdateSession,
)

SIGMA2 = 1.0
TAUS = (0.0, 0.5, 1.0, 2.0)
PROBS = (0.25, 0.25, 0.25, 0.25)
M0, V0 = 0.0, 25.0


def hierarchical_model(target="g1"):
    return HierarchicalNormal(SIGMA2, TAUS, PROBS, grand_mean_prior=(M0, V0), target=target)


def draw_groups(rng, offsets, per_group, first_id):
    ids, groups, values = [], [], []
    next_id = first_id
    for label, offset in offsets.items():
        for _ in range(per_group):
            ids.append(next_id)
            groups.append(label)
            values.append(offset + rng.normal(0.0, 1.0))
            next_id += 1
    return GroupedObservations(ids, groups, values)


def concat(first, second):
    return GroupedObservations(
        [*first.ids, *second.ids],
        [*first.groups, *second.groups],
        [*first.values, *second.values],
    )


def oracle_hierarchical(observations, target):
    """Posterior mean and sd of one group (or the grand mean) by direct grid evaluation."""
    by_group = {}
    for group, value in zip(observations.groups, observations.values, strict=True):
        by_group.setdefault(group, []).append(value)
    labels = sorted(by_group)
    ybar = np.array([np.mean(by_group[g]) for g in labels])
    var = np.array([SIGMA2 / len(by_group[g]) for g in labels])
    log_post, mu_mean, mu_var = [], [], []
    for tau, prob in zip(TAUS, PROBS, strict=True):
        v = var + tau**2
        covariance = np.diag(v) + V0 * np.ones((len(v), len(v)))
        resid = ybar - M0
        _, logdet = np.linalg.slogdet(covariance)
        log_post.append(
            np.log(prob) - 0.5 * logdet - 0.5 * resid @ np.linalg.solve(covariance, resid)
        )
        w = 1.0 / v
        precision = 1.0 / V0 + w.sum()
        mu_mean.append(M0 + (w * resid).sum() / precision)
        mu_var.append(1.0 / precision)
    log_post = np.array(log_post)
    pi = np.exp(log_post - log_post.max())
    pi /= pi.sum()
    means, seconds = 0.0, 0.0
    for k, tau in enumerate(TAUS):
        if target is None:
            mean_k, var_k = mu_mean[k], mu_var[k]
        else:
            i = labels.index(target)
            b = tau**2 / (tau**2 + var[i])
            mean_k = b * ybar[i] + (1 - b) * mu_mean[k]
            var_k = b * var[i] + (1 - b) ** 2 * mu_var[k]
        means += pi[k] * mean_k
        seconds += pi[k] * (var_k + mean_k**2)
    return means, float(np.sqrt(seconds - means**2))


def test_hierarchical_update_equals_batch_recomputation_and_the_grid_oracle():
    rng = np.random.default_rng(5)
    first = draw_groups(rng, {"g0": 0.3, "g1": 1.2, "g2": -0.8}, 6, 0)
    second = draw_groups(rng, {"g1": 1.2, "g2": -0.8, "g3": 0.5}, 4, 1000)
    utility = Utility(2.0, 0.1)
    session = UpdateSession()
    started = require_success(
        session.execute(
            UpdateRequest(hierarchical_model(), "cohort", first, utility),
            execution=Execution(seed=3),
        )
    )
    assert started.receipt.totals.identifications == 1
    updated = require_success(
        session.execute(
            UpdateRequest(hierarchical_model(), "cohort", second, utility, step="append"),
            execution=Execution(seed=3),
        )
    )
    # An update is not a refit: no identification, one retained-state solve, work only on new rows.
    assert updated.receipt.totals.identifications == 0
    assert updated.receipt.totals.model_fits == 1
    assert updated.work.refit is False
    assert (updated.work.observations_absorbed, updated.work.observations_total) == (12, 30)
    assert updated.law.kind == "exact_mixture" and updated.law.support_points == len(TAUS)

    union = concat(first, second)
    batch = require_success(
        UpdateSession().execute(
            UpdateRequest(hierarchical_model(), "cohort", union, utility),
            execution=Execution(seed=3),
        )
    )
    assert updated.law.mean == pytest.approx(batch.law.mean, rel=1e-12)
    assert updated.law.standard_deviation == pytest.approx(batch.law.standard_deviation, rel=1e-12)
    mean, sd = oracle_hierarchical(union, "g1")
    assert updated.law.mean == pytest.approx(mean, rel=1e-9)
    assert updated.law.standard_deviation == pytest.approx(sd, rel=1e-9)
    assert updated.decision.net_benefit == pytest.approx(2.0 * mean - 0.1, rel=1e-9)
    session.check_against_batch()
    assert set(session.observation_ids) == set(union.ids)


def test_hierarchical_update_refuses_each_broken_premise_and_keeps_the_state():
    rng = np.random.default_rng(8)
    first = draw_groups(rng, {"g0": 0.0, "g1": 1.0}, 5, 0)
    fresh = draw_groups(rng, {"g0": 0.0, "g1": 1.0}, 2, 500)
    utility = Utility(1.0, 0.0)
    run = Execution(seed=1)

    def refusal(session, request):
        with pytest.raises(RecalcRefusal) as error:
            require_success(session.execute(request, execution=run))
        return error.value

    no_state = UpdateSession()
    error = refusal(no_state, UpdateRequest(hierarchical_model(), "c", fresh, utility, "append"))
    assert error.detail == reason_details.recalc.UPDATE_NO_RETAINED_STATE

    session = UpdateSession()
    require_success(
        session.execute(UpdateRequest(hierarchical_model(), "c", first, utility), execution=run)
    )
    before = session.observation_ids

    reused = GroupedObservations([3, 600], ["g0", "g1"], [0.0, 1.0])
    error = refusal(session, UpdateRequest(hierarchical_model(), "c", reused, utility, "append"))
    assert (error.reason_code, error.detail, error.stage) == (
        "invalid_argument",
        reason_details.recalc.UPDATE_OBSERVATIONS_REUSED,
        "data_snapshot",
    )
    error = refusal(session, UpdateRequest(hierarchical_model(), "other", fresh, utility, "append"))
    assert (error.detail, error.stage) == (
        reason_details.recalc.UPDATE_LINEAGE_CHANGED,
        "evidence",
    )
    respecified = HierarchicalNormal(2.0, TAUS, PROBS, grand_mean_prior=(M0, V0), target="g1")
    error = refusal(session, UpdateRequest(respecified, "c", fresh, utility, "append"))
    assert error.detail == reason_details.recalc.UPDATE_SPECIFICATION_CHANGED
    empty = GroupedObservations([], [], [])
    error = refusal(session, UpdateRequest(hierarchical_model(), "c", empty, utility, "append"))
    assert error.detail == reason_details.recalc.UPDATE_INVALID_OBSERVATIONS

    assert session.observation_ids == before
    ok = require_success(
        session.execute(
            UpdateRequest(hierarchical_model(), "c", fresh, utility, "append"), execution=run
        )
    )
    assert ok.work.observations_total == len(before) + 4

    # Starting again with a different specification is the refit: it discards the old state.
    refit = require_success(
        session.execute(UpdateRequest(respecified, "c", first, utility), execution=run)
    )
    assert refit.work.refit is True and refit.work.observations_total == len(first.ids)


def logistic_data(first_id, count):
    ids = list(range(first_id, first_id + count))
    x = [((i * 37) % 101) / 50.0 - 1.0 for i in ids]
    u = [((i * 7919 + 13) % 1000) / 1000.0 for i in ids]
    p = [1.0 / (1.0 + np.exp(-(0.4 + 1.1 * v))) for v in x]
    design = [[1.0, v] for v in x]
    outcomes = [float(draw < prob) for draw, prob in zip(u, p, strict=True)]
    return GlmObservations(ids, design, outcomes)


def exact_slope_posterior(observations):
    """Posterior mean and sd of the slope by enumeration over a fine two-dimensional grid."""
    grid = np.linspace(-6.0, 6.0, 241)
    b0, b1 = np.meshgrid(grid, grid, indexing="ij")
    log_density = -0.5 * (b0**2 + b1**2) / 4.0
    for row, y in zip(observations.design, observations.outcomes, strict=True):
        eta = b0 * row[0] + b1 * row[1]
        log_density += y * eta - np.logaddexp(0.0, eta)
    weights = np.exp(log_density - log_density.max())
    weights /= weights.sum()
    mean = float((weights * b1).sum())
    return mean, float(np.sqrt((weights * (b1 - mean) ** 2).sum()))


def glm_model(min_ess_fraction=0.05):
    return ReweightedGlm(
        "logistic",
        [0.0, 0.0],
        [4.0, 4.0],
        n_draws=4000,
        min_ess_fraction=min_ess_fraction,
        target=1,
    )


def merge_glm(first, second):
    return GlmObservations(
        [*first.ids, *second.ids],
        [*first.design, *second.design],
        [*first.outcomes, *second.outcomes],
    )


def test_reweighted_logistic_update_matches_batch_weights_and_exact_enumeration():
    first, second = logistic_data(0, 40), logistic_data(40, 20)
    utility = Utility(1.0, 0.0)
    session = UpdateSession()
    started = require_success(
        session.execute(
            UpdateRequest(glm_model(), "trial", first, utility), execution=Execution(seed=11)
        )
    )
    # Only the start emits draws; an append reweights the retained draws and emits none.
    assert started.receipt.totals.posterior_draws == 4000
    updated = require_success(
        session.execute(
            UpdateRequest(glm_model(), "trial", second, utility, step="append"),
            execution=Execution(seed=11),
        )
    )
    assert updated.receipt.totals.identifications == 0
    assert updated.receipt.totals.posterior_draws == 0
    assert updated.work.refit is False
    assert updated.law.kind == "weighted_draws" and updated.law.draws == 4000
    # Exact at the retained draws: the weights equal the batch weights over every observation.
    session.check_against_batch()
    # Monte Carlo agreement with exact enumeration over all 60 observations (documented
    # tolerance: well below the posterior sd times a few Monte Carlo standard errors).
    mean, sd = exact_slope_posterior(merge_glm(first, second))
    assert abs(updated.law.mean - mean) < 0.08
    assert abs(updated.law.standard_deviation - sd) < 0.08
    assert updated.law.lower_quantile < updated.law.mean < updated.law.upper_quantile
    assert updated.law.effective_sample_size > 200

    # A refit on the union (fresh draws) agrees with the update within the same tolerance.
    batch = require_success(
        UpdateSession().execute(
            UpdateRequest(glm_model(), "trial", merge_glm(first, second), utility),
            execution=Execution(seed=11),
        )
    )
    assert abs(updated.law.mean - batch.law.mean) < 0.1


def test_degenerate_reweighting_requires_a_refit_and_the_refit_recovers():
    first, huge = logistic_data(0, 6), logistic_data(6, 394)
    utility = Utility(1.0, 0.0)
    run = Execution(seed=11)
    session = UpdateSession()
    model = glm_model(min_ess_fraction=0.3)
    require_success(session.execute(UpdateRequest(model, "trial", first, utility), execution=run))
    before = session.observation_ids
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(UpdateRequest(model, "trial", huge, utility, "append"), execution=run)
        )
    assert error.value.detail == reason_details.recalc.UPDATE_REQUIRES_REFIT
    assert session.observation_ids == before
    refit = require_success(
        session.execute(
            UpdateRequest(model, "trial", merge_glm(first, huge), utility), execution=run
        )
    )
    assert refit.work.refit is True and refit.work.observations_total == 400
    mean, _ = exact_slope_posterior(merge_glm(first, huge))
    assert abs(refit.law.mean - mean) < 0.08


def test_glm_update_premises_are_typed():
    first = logistic_data(0, 30)
    utility = Utility(1.0, 0.0)
    run = Execution(seed=2)
    session = UpdateSession()
    require_success(session.execute(UpdateRequest(glm_model(), "t", first, utility), execution=run))
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(
                UpdateRequest(glm_model(), "t", logistic_data(20, 10), utility, "append"),
                execution=run,
            )
        )
    assert error.value.detail == reason_details.recalc.UPDATE_OBSERVATIONS_REUSED
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(
                UpdateRequest(glm_model(0.2), "t", logistic_data(30, 5), utility, "append"),
                execution=run,
            )
        )
    assert error.value.detail == reason_details.recalc.UPDATE_SPECIFICATION_CHANGED
    # The retained draw count is part of the specification.
    redrawn = ReweightedGlm(
        "logistic", [0.0, 0.0], [4.0, 4.0], n_draws=2000, min_ess_fraction=0.05, target=1
    )
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(
                UpdateRequest(redrawn, "t", logistic_data(30, 5), utility, "append"),
                execution=run,
            )
        )
    assert error.value.detail == reason_details.recalc.UPDATE_SPECIFICATION_CHANGED


def poisson_data(first_id, count):
    ids = list(range(first_id, first_id + count))
    x = [((i * 37) % 101) / 50.0 - 1.0 for i in ids]
    u = [((i * 7919 + 13) % 1000) / 1000.0 for i in ids]
    rate = [np.exp(0.3 + 0.5 * v) for v in x]
    design = [[1.0, v] for v in x]
    outcomes = [float(np.round(r * (0.5 + draw))) for r, draw in zip(rate, u, strict=True)]
    return GlmObservations(ids, design, outcomes)


def exact_poisson_slope_posterior(observations):
    """Posterior mean and sd of the Poisson slope by enumeration over a fine grid."""
    grid = np.linspace(-3.0, 3.0, 481)
    b0, b1 = np.meshgrid(grid, grid, indexing="ij")
    log_density = -0.5 * (b0**2 + b1**2) / 4.0
    for row, y in zip(observations.design, observations.outcomes, strict=True):
        eta = b0 * row[0] + b1 * row[1]
        log_density += y * eta - np.exp(eta)
    weights = np.exp(log_density - log_density.max())
    weights /= weights.sum()
    mean = float((weights * b1).sum())
    return mean, float(np.sqrt((weights * (b1 - mean) ** 2).sum()))


def test_reweighted_poisson_update_matches_batch_weights_and_exact_enumeration():
    first, second = poisson_data(0, 40), poisson_data(40, 20)
    utility = Utility(1.0, 0.0)
    model = ReweightedGlm(
        "poisson", [0.0, 0.0], [4.0, 4.0], n_draws=4000, min_ess_fraction=0.05, target=1
    )
    session = UpdateSession()
    started = require_success(
        session.execute(
            UpdateRequest(model, "counts", first, utility), execution=Execution(seed=11)
        )
    )
    assert started.receipt.totals.posterior_draws == 4000
    updated = require_success(
        session.execute(
            UpdateRequest(model, "counts", second, utility, step="append"),
            execution=Execution(seed=11),
        )
    )
    assert updated.receipt.totals.identifications == 0
    assert updated.receipt.totals.posterior_draws == 0
    assert updated.work.refit is False and updated.work.observations_total == 60
    session.check_against_batch()
    mean, sd = exact_poisson_slope_posterior(merge_glm(first, second))
    assert abs(updated.law.mean - mean) < 0.05
    assert abs(updated.law.standard_deviation - sd) < 0.05
    assert updated.law.effective_sample_size > 200


def test_poisson_update_refuses_an_overflowing_likelihood_and_an_unsupported_outcome():
    utility = Utility(1.0, 0.0)
    run = Execution(seed=3)
    model = ReweightedGlm(
        "poisson", [0.0, 0.0], [4.0, 4.0], n_draws=500, min_ess_fraction=0.05, target=1
    )
    session = UpdateSession()
    require_success(
        session.execute(UpdateRequest(model, "counts", poisson_data(0, 30), utility), execution=run)
    )
    before = session.observation_ids
    extreme = GlmObservations([100], [[1.0, 1.0e6]], [1.0])
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(
                UpdateRequest(model, "counts", extreme, utility, "append"), execution=run
            )
        )
    assert error.value.detail == reason_details.recalc.UPDATE_LIKELIHOOD_NOT_FINITE
    negative = GlmObservations([101], [[1.0, 0.5]], [-1.0])
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(
                UpdateRequest(model, "counts", negative, utility, "append"), execution=run
            )
        )
    assert error.value.detail == reason_details.recalc.UPDATE_INVALID_OBSERVATIONS
    assert session.observation_ids == before


def test_a_single_group_is_refused_with_its_own_detail_and_the_work_bound_is_typed():
    utility = Utility(1.0, 0.0)
    run = Execution(seed=5)
    single = GroupedObservations([0, 1], ["g0", "g0"], [0.1, 0.4])
    session = UpdateSession()
    with pytest.raises(RecalcRefusal) as error:
        require_success(
            session.execute(
                UpdateRequest(hierarchical_model(), "c", single, utility), execution=run
            )
        )
    assert error.value.detail == reason_details.recalc.UPDATE_TOO_FEW_GROUPS
    big = ReweightedGlm(
        "logistic", [0.0, 0.0], [4.0, 4.0], n_draws=100_000, min_ess_fraction=0.05, target=1
    )
    rows = logistic_data(0, 12_000)
    # The bound is the execution's memory limit, not a constant: the same request is refused
    # under a small limit and runs without one.
    bounded = Execution(seed=5, limits=ResourceLimits(memory_bytes=1_000_000))
    with pytest.raises(CausalResourceError, match="exceed the execution memory limit"):
        require_success(
            session.execute(UpdateRequest(big, "trial", rows, utility), execution=bounded)
        )


def test_update_binds_into_the_evidence_ledger_standing_and_capabilities():
    rng = np.random.default_rng(13)
    first = draw_groups(rng, {"g0": 0.0, "g1": 1.0}, 5, 0)
    second = draw_groups(rng, {"g0": 0.0, "g1": 1.0}, 3, 100)
    utility = Utility(1.0, 0.0)
    run = Execution(seed=4)
    session = UpdateSession()
    started = require_success(
        session.execute(
            UpdateRequest(hierarchical_model(), "cohort", first, utility), execution=run
        )
    )
    updated = require_success(
        session.execute(
            UpdateRequest(hierarchical_model(), "cohort", second, utility, step="append"),
            execution=run,
        )
    )
    # Standing carries: the declarations are the family's, and the evidence stage names the lineage.
    assert session.standing == session_standing("incremental")
    assert session.standing.calibration.status == "declared"
    assert started.plan.recomputed_computations != ()
    evidence = session.identities[Stage.EVIDENCE]
    other = UpdateSession()
    require_success(
        other.execute(
            UpdateRequest(hierarchical_model(), "elsewhere", first, utility), execution=run
        )
    )
    assert other.identities[Stage.EVIDENCE] != evidence

    # The ledger sees the absorbed identities: disjoint batches pool; a re-entered batch is refused.
    ledger = el.EvidenceLedger()
    batch_one = ledger.add_source(
        el.SourceDeclaration(
            "batch_one", "observation_set", observations=el.rows("cohort", first.ids)
        )
    )
    batch_two = ledger.add_source(
        el.SourceDeclaration(
            "batch_two", "observation_set", observations=el.rows("cohort", second.ids)
        )
    )
    reentered = ledger.add_source(
        el.SourceDeclaration(
            "reentered",
            "observation_set",
            observations=el.rows("cohort", [*second.ids, first.ids[0]]),
        )
    )
    assert set(updated.observation_ids) == set(first.ids) | set(second.ids)
    assert set(map(lambda row: row[1], updated.ledger_observations())) == set(
        updated.observation_ids
    )
    ok = ledger.pool_summaries(
        "pool", [el.StudySummary(batch_one, 1.0, 1.0), el.StudySummary(batch_two, 2.0, 1.0)]
    )
    assert ok.refusal is None
    refused = ledger.pool_summaries(
        "pool_again", [el.StudySummary(batch_one, 1.0, 1.0), el.StudySummary(reentered, 2.0, 1.0)]
    )
    assert refused.refusal is not None

    adapter = require_adapter(Family.BAYESIAN, Operation.DATA, session)
    assert retained_kind(session) == RetainedKind.LIVE_LIKELIHOOD
    assert adapter.python_path == "antecedent.recalc_update.UpdateSession.execute"


def test_an_undeclared_draw_count_and_ess_fraction_are_left_to_the_engine():
    bare = ReweightedGlm("logistic", [0.0, 0.0], [4.0, 4.0], target=1)
    wire = bare._wire()
    assert "n_draws" not in wire
    assert "min_ess_fraction" not in wire
    declared = ReweightedGlm(
        "logistic", [0.0, 0.0], [4.0, 4.0], n_draws=500, min_ess_fraction=0.2, target=1
    )._wire()
    assert declared["n_draws"] == 500
    assert declared["min_ess_fraction"] == 0.2
