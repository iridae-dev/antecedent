"""Each factory prepares two zero-argument calls and a result check and Rust inputs."""

import domains
import numpy as np
from antecedent import Execution, model
from antecedent import discovery as algorithms
from prepared import Bound, Fresh, search

SEED = 9766501
NAMES = list("abc")
ALPHA = 0.001


def discovery(n, method):
    temporal = method == "pcmci"
    x = np.random.default_rng(SEED).normal(size=(3, n))
    if temporal:
        x[1, 1:] += 1.5 * x[0, :-1]
        x[2, 1:] += 1.2 * x[1, :-1]
    else:
        x[2] += x[0] + x[1]
    columns, matrix = list(x), x.T.copy()
    options = {"alpha": ALPHA, "fdr": False}
    if temporal:
        from tigramite.data_processing import DataFrame
        from tigramite.independence_tests.parcorr import ParCorr
        from tigramite.pcmci import PCMCI

        frame = DataFrame(matrix)

        def tigramite():
            engine = PCMCI(
                dataframe=frame, cond_ind_test=ParCorr(significance="analytic")
            )
            return lambda: engine.run_pcmci(
                tau_min=1,
                tau_max=1,
                pc_alpha=ALPHA,
                alpha_level=ALPHA,
                max_conds_dim=2,
                fdr_method="none",
            )

        def check_lags(a, b):
            ours = {(e.source, e.target, e.source_lag) for e in a.links}
            theirs = {
                (NAMES[i], NAMES[j], 1)
                for i, j in np.argwhere(b["graph"][:, :, 1] != "")
            }
            check_edges(ours, theirs, {("a", "b", 1), ("b", "c", 1)})

        return (
            search(columns, algorithms.PCMCI(max_lag=1, **options), SEED),
            Fresh(tigramite),
            check_lags,
            (columns,),
        )

    if method == "ges":
        from causallearn.search.ScoreBased.GES import ges

        def external():
            return ges(matrix)["G"].graph
    elif method == "fci":
        from causallearn.search.ConstraintBased.FCI import fci

        def external():
            return fci(matrix, alpha=ALPHA, show_progress=False)[0].graph
    else:
        from causallearn.search.ConstraintBased.PC import pc

        def external():
            return pc(
                matrix,
                alpha=ALPHA,
                indep_test="fisherz",
                stable=True,
                show_progress=False,
            ).G.graph

    algorithm = {
        "pc": algorithms.PC,
        "ges": algorithms.GES,
        "fci": algorithms.FCI,
    }[method]
    source_mark, code = ("circle", 2) if method == "fci" else ("tail", -1)

    def check_static(a, graph):
        ours = {
            (e.source, e.target) if e.at_source == source_mark else (e.target, e.source)
            for e in a.graph_edges
            if {e.at_source, e.at_target} == {source_mark, "arrow"}
        }
        theirs = {
            (NAMES[i], NAMES[j])
            for i, j in np.argwhere((graph == code) & (graph.T == 1))
        }
        if len(a.graph_edges) != 2 or np.count_nonzero(graph) != 4:
            raise ValueError(f"Unexpected {method} adjacency count")
        check_edges(ours, theirs, {("a", "c"), ("b", "c")})

    return (
        search(columns, algorithm(**options), SEED),
        external,
        check_static,
        (columns,),
    )


def check_edges(ours, theirs, expected):
    if not ours == theirs == expected:
        raise ValueError(f"{ours=} {theirs=} {expected=}")


def chain(n, counterfactual):
    import networkx as nx
    import pandas as pd
    from antecedent.intervention_programs import (
        assign,
        const,
        counterfactual_policy,
        prepare_policy,
    )
    from dowhy import gcm

    gcm.config.disable_progress_bars()
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=n)
    b = 1.5 * a + rng.normal(size=n)
    c = 0.8 * b + 0.5 * rng.normal(size=n)
    edges = [("a", "b"), ("b", "c")]
    frame = pd.DataFrame({"a": a, "b": b, "c": c})
    ours = model.fit_gcm(NAMES, [a, b, c], edges)
    other = gcm.InvertibleStructuralCausalModel(nx.DiGraph(edges))
    other.set_causal_mechanism("a", gcm.EmpiricalDistribution())
    for name in ("b", "c"):
        other.set_causal_mechanism(
            name, gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor())
        )
    gcm.fit(other, frame)
    execution = Execution(seed=SEED, threads=1)
    intervention = {"a": lambda _: 1.0}

    def slope(x, y):
        return np.dot(x - x.mean(), y - y.mean()) / np.sum((x - x.mean()) ** 2)

    delta = (1 - a) * slope(a, b)
    expected = [np.ones(n), b + delta, c + delta * slope(b, c)]
    policy = [assign("a", const(1.0))]
    if counterfactual:

        def check_units(left, right):
            for name, target in zip(NAMES, expected):
                for output in (left, right):
                    np.testing.assert_allclose(output[name], target, atol=1e-6, rtol=0)

        return (
            Bound(
                lambda: counterfactual_policy(ours, policy, NAMES, execution=execution),
                lambda: prepare_policy(ours, policy),
                lambda plan: plan.counterfactual(NAMES, execution=execution),
            ),
            lambda: gcm.counterfactual_samples(
                other, intervention, observed_data=frame
            ),
            check_units,
            ([a, b, c],),
        )

    def check_samples(left, right):
        for result in (left.draws, right.to_numpy().T):
            np.testing.assert_equal(np.shape(result), (3, n))
            np.testing.assert_allclose(result[0], 1.0)
            for values, target in zip(result[1:], expected[1:]):
                values = np.asarray(values)
                np.testing.assert_allclose(
                    values.mean(),
                    target.mean(),
                    atol=6 * target.std() / np.sqrt(n),
                    rtol=0,
                )
                np.testing.assert_allclose(
                    values.std(), target.std(), rtol=6 / np.sqrt(n)
                )

    return (
        Bound(
            lambda: ours.sample_do({"a": 1.0}, n, execution=execution),
            lambda: prepare_policy(ours, policy),
            lambda plan: plan.sample(n, execution=execution),
        ),
        lambda: gcm.interventional_samples(other, intervention, num_samples_to_draw=n),
        check_samples,
        ([a, b, c],),
    )


CASES = {
    "intervention": ("dowhy", lambda n: chain(n, False)),
    "counterfactual": ("dowhy", lambda n: chain(n, True)),
    "pcmci": ("tigramite", lambda n: discovery(n, "pcmci")),
    "ges": ("causal-learn", lambda n: discovery(n, "ges")),
    "fci": ("causal-learn", lambda n: discovery(n, "fci")),
    "mediation": ("numpy", lambda n: domains.mediation(n, SEED)),
    "pc": ("causal-learn", lambda n: discovery(n, "pc")),
    "adjustment": ("statsmodels", lambda n: domains.effects(n, SEED, False)),
    "aipw": ("doubleml", lambda n: domains.effects(n, SEED, True)),
    "survival": ("lifelines", lambda n: domains.survival(n, SEED)),
    "conformal": ("mapie", lambda n: domains.conformal(n, SEED)),
    "posterior": ("scipy", lambda n: domains.posterior(n, SEED)),
    "lingam": ("lingam", lambda n: domains.lingam(n, SEED)),
    "forecast": ("hierarchicalforecast", lambda n: domains.forecast(n, SEED)),
}
