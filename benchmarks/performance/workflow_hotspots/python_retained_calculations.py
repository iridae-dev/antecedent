"""Time Python supplied-input calculations. Include python/tests on PYTHONPATH."""

from functools import partial
from statistics import median
from timeit import timeit

from antecedent import Execution
from antecedent import msm_sensitivity as msm
from antecedent import posterior_point as point
from antecedent.outcomes import require_success
from test_joint_panel import declarations, request
from test_msm_sensitivity import _two_strata
from test_prepared_posterior_point import bits
from test_recalc_composite import conditional_policy, fixture


def measure(label, calls, number=20):
    samples = [[] for _ in calls]
    for i in range(9):
        for j in range(len(calls)):
            position = (i + j) % len(calls)
            samples[position].append(
                timeit(calls[position], number=number) * 1e6 / number
            )
    print(label, *(round(median(series), 2) for series in samples), flush=True)


def bench(label, bind, signature, direct=None):
    run = bind().run

    def fresh():
        return bind().run()

    expected = signature(fresh())
    assert expected == signature(run())
    if direct:
        assert expected == signature(direct())
    measure(label, [bind, fresh, run] + ([direct] if direct else []))


def main():
    for n in (100, 10000):
        data = [float(i % 37) for i in range(n)]
        bench(
            f"normal-{n}",
            partial(point.prepare, point.NormalMean(data, "refresh"), scale=2.0),
            bits,
        )
    strata = _two_strata()
    bench("coordinate", partial(msm.prepare_point, strata, 2.0), repr)
    for count in (3, 101):
        args = {"grid_points": count, "decision_threshold": 0.0}
        bench(
            f"grid-{count}",
            partial(msm.prepare, strata, 3.0, **args),
            repr,
            partial(msm.msm_ate_sensitivity, strata, 3.0, **args),
        )
    _, session, req, providers, calls = fixture(selected_providers=True)
    require_success(session.execute(req, providers=providers))
    before = [len(c) for c in calls]
    policy = conditional_policy()
    bench(
        "conditional",
        partial(session.prepare_ranking, policy),
        lambda r: bytes(require_success(r).export()),
        partial(session.rank_studies, policy),
    )
    assert before == [len(c) for c in calls]
    groups, worlds = declarations()
    panel = request(groups, worlds)
    execution = Execution(seed=20261021)
    regular = partial(panel.estimate, execution=execution)
    observed = partial(panel.estimate_with_nuts_diagnostics, execution=execution)
    reference = require_success(regular()).report()
    result, telemetry = observed()
    assert telemetry is None
    assert result.report()["point_parameters"] == reference["point_parameters"]
    measure("panel-cached-regular-and-observed", [regular, observed], number=3)
    assert panel.inspect()["fits_performed"] == 1


if __name__ == "__main__":
    main()
