"""Cross-library workflow comparisons beyond graph discovery and simulation."""

from functools import partial

import antecedent as ant
import numpy as np
from prepared import Bound, Fresh, Retained, search


def effects(n, seed, dml):
    import pandas as pd

    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    t = rng.binomial(1, 1 / (1 + np.exp(-0.4 * z))).astype(float)
    y = 2 * t + z + rng.normal(size=n)
    data = {"z": z, "t": t, "y": y}
    graph = [("z", "t"), ("z", "y"), ("t", "y")]
    query = ant.AverageEffect(treatment="t", outcome="y")
    inference = ant.Frequentist(bootstrap=0)
    execution = ant.Execution(seed=seed, threads=1)
    if dml:
        from antecedent.estimators import DML
        from doubleml import DoubleMLData, DoubleMLIRM
        from sklearn.linear_model import LogisticRegression, Ridge

        estimator = DML(learner="ridge", folds=4)
        frame = pd.DataFrame(data)

        def make_dml():
            dataset = DoubleMLData(frame, "y", "t", x_cols=["z"])
            estimator = DoubleMLIRM(dataset, Ridge(), LogisticRegression(), n_folds=4)
            return lambda: estimator.fit(n_jobs_cv=1).coef[0]

        external = Fresh(make_dml)
    else:
        import statsmodels.api as sm

        estimator = "linear.adjustment.ate"
        design = np.column_stack([np.ones(n), t, z])

        def make_ols():
            model = sm.OLS(y, design)
            return lambda: model.fit().params[1]

        external = Fresh(make_ols)

    native = Retained(
        "ate",
        data,
        graph=graph,
        query=query,
        estimator=estimator,
        inference=inference,
        refute=False,
        execution=execution,
    )

    ols = np.linalg.lstsq(np.column_stack([np.ones(n), t, z]), y, rcond=None)[0][1]

    def check(a, b):
        np.testing.assert_allclose(
            [a, b], ols, atol=2 / np.sqrt(n) if dml else 1e-7, rtol=0
        )
        if dml:
            np.testing.assert_allclose([a, b], 2, atol=10 / np.sqrt(n), rtol=0)

    return native, external, check, (list(data.values()),)


def survival(n, seed):
    from antecedent.observation import IndependentGiven
    from antecedent.survival import SurvivalOutcome
    from lifelines import KaplanMeierFitter
    from lifelines.utils import restricted_mean_survival_time

    rng = np.random.default_rng(seed)
    arm = np.arange(n) % 2
    times = rng.integers(1, 32, n)
    event = rng.binomial(1, 0.7, n)
    data = {
        "time": times.astype(float),
        "event": event.astype(float),
        "arm": arm.astype(float),
    }
    query = SurvivalOutcome(
        "time",
        "event",
        "arm",
        30.0,
        randomized=True,
        observation_assumption=IndependentGiven(()),
    )

    execution = ant.Execution(seed=seed, threads=1)

    native = Retained("survival", data, query=query, execution=execution)
    arms = [(times[arm == i], event[arm == i]) for i in (0, 1)]

    def prepare_external():
        fitters = [KaplanMeierFitter(), KaplanMeierFitter()]

        def execute():
            results = []
            for fitter, args in zip(fitters, arms, strict=True):
                fit = fitter.fit(*args)
                results.append((fit, restricted_mean_survival_time(fit, t=30.0)))
            return results

        return execute

    external = Fresh(prepare_external)

    def check(a, b):
        for (fit, area), curve, rmst in zip(
            b,
            [a.control_survival, a.treated_survival],
            [a.rmst_control, a.rmst_treated],
        ):
            np.testing.assert_allclose(curve, fit.predict(a.times), atol=1e-9)
            np.testing.assert_allclose(rmst, area, atol=1e-9)

    return native, external, check, (list(data.values()),)


def conformal(n, seed):
    from antecedent.declared_law import DeclaredLaw
    from antecedent.joint_distribution import ScientificQuantity
    from mapie.regression import SplitConformalRegressor
    from sklearn.dummy import DummyRegressor

    q = ScientificQuantity(
        variable_id="y",
        variable_name="y",
        role="outcome",
        units="units",
        population_id="target",
        regime_id="do(a=1)",
        horizon=0,
        functional_id="outcome",
    )
    law = DeclaredLaw([0.0], [1.0], [q], reading="interventional")
    y = np.random.default_rng(seed).normal(size=n)
    outcomes = y.tolist()
    x = np.zeros((n, 1))
    predictor = DummyRegressor(strategy="constant", constant=0.0).fit(x, y)

    def external():
        reg = SplitConformalRegressor(
            estimator=predictor, confidence_level=0.9, prefit=True
        )

        def execute():
            reg.conformalize(x, y)
            return reg.predict_interval(x[:1])[1][0, :, 0]

        return execute

    width = np.sort(abs(y))[int(np.ceil((n + 1) * 0.9)) - 1]

    def check(a, b):
        np.testing.assert_allclose(
            [[a["lower"], a["upper"]], b], [[-width, width]] * 2, atol=1e-10
        )

    return (
        lambda: law.conformal(outcomes, alpha=0.1),
        Fresh(external),
        check,
        ([y], law._json().encode()),
    )


def posterior(n, seed):
    from antecedent import priors
    from scipy.stats import beta, betabinom

    prior = priors.BetaHyperparameters(alpha=2.0, beta=3.0)
    successes = n // 3
    grid = np.arange(33)

    def external():
        a, b = successes + 2, n - successes + 3
        return beta.mean(a, b), beta.interval(0.9, a, b), betabinom.pmf(grid, 32, a, b)

    def check(a, b):
        np.testing.assert_allclose([a.mean, a.lower, a.upper], [b[0], *b[1]], atol=1e-9)
        np.testing.assert_allclose(a.predictive.pmf, b[2], atol=1e-9)

    return (
        lambda: priors.beta_binomial_posterior(
            successes, n, prior=prior, level=0.9, predictive_trials=32
        ),
        external,
        check,
        ([],),
    )


def lingam(n, seed):
    from lingam import DirectLiNGAM

    x = np.random.default_rng(seed).laplace(size=(3, n))
    x[1] += 1.4 * x[0]
    x[2] += 1.3 * x[1] + 0.9 * x[0]
    columns, matrix = list(x), x.T.copy()

    def check(a, b):
        ours = {(e.source, e.target) for e in a.links}
        theirs = {
            ("abc"[j], "abc"[i])
            for i, j in np.argwhere(abs(b.adjacency_matrix_) > 1e-8)
        }
        if not ours == theirs == {("a", "b"), ("b", "c"), ("a", "c")}:
            raise ValueError(f"{ours=} {theirs=}")

    return (
        search(columns, ant.discovery.LiNGAM(), seed),
        Fresh(lambda: partial(DirectLiNGAM(random_state=seed).fit, matrix)),
        check,
        (columns,),
    )


def forecast(n, seed):
    from antecedent import nowcast as nc
    from hierarchicalforecast.methods import MinTrace

    eye = np.eye(3)
    names = ["total", "a", "b"]
    declaration = nc.NowcastDeclaration(
        model=nc.StateSpace(
            transition=eye,
            disturbance_loading=eye,
            state_cov=eye,
            initial_mean=[0.0, 0.0, 0.0],
            initial_cov=eye,
        ),
        clock=1,
        latent=[nc.LatentSeries.selecting(name, 3, i) for i, name in enumerate(names)],
        observed=[
            nc.ObservedSeries(
                "obs" + name, name, "end_of_window", values=[v], variance=1.0
            )
            for name, v in zip(names, [6.0, 1.0, 3.0])
        ],
        targets=[nc.WeightedTarget(name, [(name, 0, 1.0)]) for name in names],
        scope=nc.Scope("population", "regime", "units"),
    )
    execution = ant.Execution(seed=seed, threads=1)
    result = nc.nowcast(declaration, execution=execution)
    plan = nc.ReconciliationPlan(
        ["a", "b"], [nc.StructureRow.sum_of("total", ["a", "b"])], draws=n, seed=seed
    )
    matrix = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    projection = matrix @ np.linalg.pinv(matrix)
    mean, cov = result.mean, result.covariance

    def external():
        model = MinTrace(method="ols")
        rng = np.random.default_rng(seed)

        def execute():
            samples = rng.multivariate_normal(mean, cov, size=n)
            return model.fit_predict(S=matrix, y_hat=samples.T)["mean"].T

        return execute

    def check(a, b):
        for draws in (a.draws, b):
            np.testing.assert_equal(draws.shape, (n, 3))
            np.testing.assert_allclose(
                draws[:, 0], draws[:, 1] + draws[:, 2], atol=1e-8
            )
            np.testing.assert_allclose(
                draws.mean(0), projection @ mean, atol=5 / np.sqrt(n)
            )
            np.testing.assert_allclose(
                np.cov(draws.T), projection @ cov @ projection.T, atol=5 / np.sqrt(n)
            )

    return (
        Bound(
            lambda: result.reconcile(plan, execution=execution),
            lambda: result.prepare(execution=execution),
            lambda forecast: forecast.reconcile(plan),
        ),
        Fresh(external),
        check,
        ([], bytes(result.export())),
    )


def mediation(n, seed):
    rng = np.random.default_rng(seed)
    t, m, y = rng.normal(size=(3, n))
    m[1:] += 0.8 * t[:-1]
    y += 0.5 * m
    data = {"t": t, "m": m, "y": y}
    graph = [("t", 1, "m", 0), ("m", 0, "y", 0)]
    query = ant.TemporalMediationEffect("t", "m", "y", contrast="mediated")
    inference = ant.Frequentist(bootstrap=0)
    execution = ant.Execution(seed=seed, threads=1)

    native = Retained(
        "mediation",
        data,
        graph=graph,
        query=query,
        refute=False,
        inference=inference,
        execution=execution,
    )
    x = np.column_stack([np.ones(n - 1), t[:-1]])
    design = np.column_stack([x, m[1:]])

    def external():
        slope = np.linalg.lstsq(x, m[1:], rcond=None)[0][1]
        _, direct, via = np.linalg.lstsq(design, y[1:], rcond=None)[0]
        total = np.linalg.lstsq(x, y[1:], rcond=None)[0][1]
        return direct, slope * via, total

    def check(a, b):
        np.testing.assert_allclose(
            [a.direct, a.mediated, a.total], b, rtol=0, atol=1e-8
        )

    return native, external, check, (list(data.values()),)
