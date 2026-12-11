"""Do a fitted learner and a transported estimate survive export and load unchanged?

A doubly robust learner's fitted effect model is exported and loaded, and the loaded model must
predict exactly what the fitted one does. A trial is then transported to a target population:
the trial's effect is exactly 2, the transported effect must equal it, and the loaded result
keeps the same answer. Loading checks integrity and recomputes nothing. Each reported interval
carries its own calibration status.

Run: ``python examples/python/cohesive_ml_transport.py``.
"""

import antecedent as ac
import numpy as np
from antecedent import transport as tr
from antecedent.estimators import DRLearner
from antecedent.learners import Linear, Logistic, Ridge
from antecedent.outcomes import require_success
from antecedent.prediction import FittedEffectModel


def ml_prepare():
    rng = np.random.default_rng(18)
    z = rng.normal(size=300)
    treatment = rng.binomial(1, 0.5, size=300).astype(float)
    data = {
        "z": z,
        "a": treatment,
        "y": z + treatment * (2 + z) + rng.normal(size=300) * 0.1,
    }
    study = ac.prepare(
        data,
        graph=[("z", "a"), ("z", "y"), ("a", "y")],
        query=ac.AverageEffect(treatment="a", outcome="y"),
        estimator=DRLearner(outcome=Ridge(0.1), treatment=Logistic(), final_learner=Linear()),
        inference=ac.Frequentist(bootstrap=0),
        refute=False,
        execution=ac.Execution(seed=9, threads=1),
    )
    return study, data


def ml_example():
    study, data = ml_prepare()
    result = require_success(ac.estimate(study))
    # The portable fitted model contains the source rows; share it accordingly.
    fitted = result.fitted_model_from_source(data)
    exported = fitted.export()
    kept = ac.artifacts.artifact_identity(exported)
    model = FittedEffectModel.load(exported, retained_identity=kept)
    predictions = model.predict({"z": [-1.0, 0.0, 1.0]})
    assert predictions == fitted.predict({"z": [-1.0, 0.0, 1.0]})
    return study, result, model


def transport_example():
    data = tr.TrialAipwData(
        covariates={},
        outcome=[1.0, 3.0] * 60 + [0.0] * 80,
        treatment=[False, True] * 60 + [False] * 80,
        source=[True] * 120 + [False] * 80,
        randomization=[0.5] * 200,
        sampling="independent_samples",
    )
    query = tr.Transport(
        ac.AverageEffect("a", "y"),
        target="target",
        evidence=tr.Evidence(
            source=tr.Source(
                "trial",
                kind="experimental",
                interventions=["a"],
                sampling="independent",
            ),
            target_sampling="representative_sample",
        ),
    )
    result = ac.analyze(
        data,
        graph=ac.Admg.from_edges(["a", "y"], [("a", "y")]),
        query=query,
        provider=tr.TrialAipw(outcome=Linear(), folds=3),
        inference=tr.TransportInference(bootstrap=9),
        execution=ac.Execution(seed=8),
    )
    artifact = result.export()
    kept = ac.artifacts.artifact_identity(artifact)
    loaded = ac.load(artifact, expected=artifact.expectation, retained_identity=kept)
    assert loaded.answer.kind == result.answer.kind
    assert loaded.answer.value == result.answer.value
    assert abs(result.answer.value - 2.0) < 1e-10
    return result.study, result


if __name__ == "__main__":
    _, ml, model = ml_example()
    _, trial = transport_example()
    print(model.predict({"z": [-1.0, 0.0, 1.0]}).to_dict())
    print(trial.inspect().to_dict())
