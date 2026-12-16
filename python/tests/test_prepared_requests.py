"""Supplied-input programs must reproduce complete artifacts and non-artifact reports."""

import dataclasses
import json
import warnings

import numpy as np
import pytest
from antecedent import (
    Execution,
    categorical_treatment,
    dose_grid,
    effect_constancy_review,
    latent_class,
    multi_level_treatment,
    nonlinear_mediation,
    observational_survival,
    temporal,
    temporal_counterfactual,
    vector_treatment,
)
from antecedent._deprecation import AntecedentDeprecationWarning
from antecedent.decision import Decision
from antecedent.errors import CausalCancelledError, CausalValueError
from antecedent.state import CancellationToken

import test_categorical_treatment as cat
import test_compiled_dose_grid_bias_aware as band
import test_dose_grid as dose
import test_effect_constancy_review as review
import test_latent_class as latent
import test_multi_level_treatment as multi
import test_nonlinear_mediation as mediation
import test_observational_survival as survival
import test_temporal_counterfactual as counter
import test_vector_treatment as vector


@dataclasses.dataclass
class Case:
    name: str
    module: object
    function: str
    args: tuple
    kwargs: dict
    factory: str = "prepare"

    def fresh(self):
        return getattr(self.module, self.function)(*self.args, **self.kwargs)

    def prepare(self):
        return getattr(self.module, self.factory)(*self.args, **self.kwargs)


def cases():
    yield Case(
        "categorical",
        categorical_treatment,
        "categorical_effects",
        (cat.OUTCOME, cat.LEVELS),
        {"categories": ["a", "b", "c"], "reference": "a"},
    )
    yield Case(
        "vector",
        vector_treatment,
        "joint_effects",
        (vector.Y, {"t1": vector.X1, "t2": vector.X2}),
        {},
    )
    shared = Execution(threads=1)
    yield Case(
        "categorical-9000",
        categorical_treatment,
        "categorical_effects",
        (np.tile(cat.OUTCOME, 1000), cat.LEVELS * 1000),
        {"categories": ["a", "b", "c"], "reference": "a", "execution": shared},
    )
    yield Case(
        "vector-6000",
        vector_treatment,
        "joint_effects",
        (np.tile(vector.Y, 1000), {"t1": np.tile(vector.X1, 1000), "t2": np.tile(vector.X2, 1000)}),
        {"execution": shared},
    )
    data = multi._draw(1200)
    yield Case(
        "multi-1200",
        multi_level_treatment,
        "multi_level_effect",
        (data["y"], data["t"]),
        {
            "adjust": {"z": data["z"]},
            "active": 2.0,
            "control": 0.0,
            "target": "full_population",
            "levels": [0.0, 1.0, 2.0],
            "execution": Execution(seed=9),
        },
    )
    data = survival._draw(1200)
    yield Case(
        "survival-1200",
        observational_survival,
        "survival_effect",
        (data["duration"], data["event"], data["treatment"]),
        {
            "adjust": {"z1": data["z1"], "z2": data["z2"]},
            "active": 1.0,
            "control": 0.0,
            "horizon": survival.HORIZON,
            "censoring": "at_random_given_covariates",
            "execution": Execution(seed=4),
        },
    )
    data = latent.build()
    yield Case(
        "latent",
        latent_class,
        "latent_class_effects",
        (data["y"], data["a"], {"x": data["x"]}),
        {"classes": 2, "within_class_randomization": True, "seed": 11, "bootstrap_replicates": 0},
    )
    data = mediation.grid(mediation.scm())
    yield Case(
        "mediation",
        nonlinear_mediation,
        "mediation_effects",
        (data["treatment"], data["mediator"], data["outcome"], {"x": data["x"]}),
        {"premises": mediation.IGNORABLE, "quadrature_nodes": 8, "bootstrap_replicates": 0},
    )
    args = dose.design()
    options = {
        "grid": dose.GRID,
        "bandwidth": 0.4,
        "bandwidth_range": (0.1, 1.0),
        "minimum_local_ess": 10.0,
    }
    yield Case("smoother", dose_grid, "dose_functional", args, options)
    yield Case(
        "quadratic", dose_grid, "quadratic_dose_functional", args, options, "prepare_quadratic"
    )
    yield Case(
        "band",
        dose_grid,
        "dose_functional",
        args,
        dict(options, curvature_bound=0.2, band_replicates=500, band_seed=7),
    )
    yield Case(
        "fixed",
        temporal_counterfactual,
        "temporal_fixed_population",
        (counter.histories(),),
        {
            "plus": counter.ActionHistory("always_treat", counter.PLUS),
            "minus": counter.ActionHistory("never_treat", counter.MINUS),
            "mechanisms": counter.mechanisms(),
            "snapshot": "snapshot-1",
        },
        "prepare_fixed_population",
    )
    yield Case(
        "constancy",
        temporal,
        "effect_constancy",
        ([("p0", 1.0, 0.5), ("p1", 2.0, 0.5)],),
        {
            "estimand": temporal.EffectEstimand(
                "ate_difference", "outcome_units", "treat_vs_control", "all_observed_h2"
            ),
            "covariance": [[0.25, 0.125], [0.125, 0.25]],
        },
        "prepare_effect_constancy",
    )
    source = review.source()
    yield Case(
        "review-transport",
        effect_constancy_review,
        "transport_diagnostic",
        (source,),
        {"left": "p0", "right": "p1"},
        "prepare_transport_diagnostic",
    )
    target = review.EstimandFingerprint("ate", "A", "Y")
    catalog = review.PriorCatalog(
        [
            review.PriorSource(
                review.PriorSourceMeta(
                    name,
                    target,
                    "nonparametrically_identified",
                    design=(
                        review.DesignVariable("A", "treatment"),
                        review.DesignVariable("Y", "outcome"),
                    ),
                )
            )
            for name in ("far", "near")
        ]
    )
    yield Case(
        "review-prior",
        effect_constancy_review,
        "rank_prior_sources",
        (review.source((1, 2, 2.1)),),
        {
            "catalog": catalog,
            "target": target,
            "target_partition": "p2",
            "partitions": {"far": "p0", "near": "p1"},
        },
        "prepare_prior_ranking",
    )
    yield Case(
        "review-policy",
        effect_constancy_review,
        "policy_review",
        (source,),
        {"contract": review.contract(), "effect": review.quantity()},
        "prepare_policy_review",
    )


def _encode(obj):
    if isinstance(obj, Decision):
        return obj._body
    if dataclasses.is_dataclass(obj):
        # Include the deprecated calibration field in the exact report comparison.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r".*\.calibration is deprecated",
                category=AntecedentDeprecationWarning,
            )
            return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}
    raise TypeError(type(obj))


def signature(value):
    if hasattr(value, "export"):
        return bytes(value.export())
    return json.dumps(value, default=_encode, sort_keys=True, allow_nan=False).encode()


def test_supplied_programs_repeat_without_caching_a_result():
    for case in cases():
        expected = signature(case.fresh())
        program = case.prepare()
        first = program.run()
        second = program.run()
        assert first is not second
        assert signature(first) == signature(second) == expected, case.name


def test_preparation_snapshots_the_data_and_rechecks_cancellation():
    y = np.array(vector.Y, dtype=float)
    program = vector_treatment.prepare(y, {"t1": vector.X1, "t2": vector.X2})
    expected = signature(vector.fit())
    y.fill(0.0)
    token = CancellationToken()
    token.cancel()
    with pytest.raises(CausalCancelledError):
        program.run(execution=Execution(cancel=token))
    assert signature(program.run()) == expected


def test_prepared_review_does_not_invert_a_missing_contrast():
    program = effect_constancy_review.prepare_transport_diagnostic(
        review.source(), left="p1", right="p0"
    )
    with pytest.raises(CausalValueError, match="contrast_missing"):
        program.run()


@pytest.mark.parametrize("name", sorted(band.CASES))
def test_retained_bias_aware_grid_preserves_program_and_direct_row_bits(name, monkeypatch):
    options = band.CASES[name]
    direct = band.direct(monkeypatch, **options)
    compiled = band.run(**options)
    program = dose_grid.prepare(
        *band.rows(),
        bandwidth=0.4,
        bandwidth_range=(0.1, 1.0),
        **options,
    )
    for run in (program.run(), program.run(execution=Execution(seed=999, threads=1))):
        assert run.program == compiled.program
        band.assert_same_numbers(run, direct)


def test_declared_folds_survive_a_physical_execution_override():
    case = next(case for case in cases() if case.name == "multi-1200")
    expected = signature(case.fresh())
    program = case.prepare()
    case.args[0].fill(0.0)
    assert signature(program.run(execution=Execution(seed=123, threads=1))) == expected


def test_retained_categorical_refusal_repeats_the_absent_arm_evidence():
    categories = ["a", "b", "c", "d"]
    with pytest.raises(cat.CategoricalTreatmentRefusal) as fresh:
        cat.abc(categories=categories)
    program = categorical_treatment.prepare(
        cat.OUTCOME, cat.LEVELS, categories=categories, reference="a"
    )
    categories.pop()
    for _ in range(2):
        with pytest.raises(cat.CategoricalTreatmentRefusal) as refusal:
            program.run()
        assert refusal.value.reason_code == fresh.value.reason_code == "arm_not_populated"
        assert refusal.value.detail == fresh.value.detail
        assert str(refusal.value) == str(fresh.value)


def test_constancy_fresh_and_prepared_preserve_measurement_and_covariance_refusals():
    case = next(case for case in cases() if case.name == "constancy")
    actual = case.fresh()
    retained = case.prepare().run()
    assert actual.measurement == retained.measurement
    assert actual.identity == retained.identity
    assert actual.contrasts == retained.contrasts
    for variance in (float("nan"), 0.125):
        case.kwargs["covariance"] = [[variance, 0.0], [0.0, 0.25]]
        with pytest.raises(temporal.TemporalRefusal) as fresh:
            case.fresh()
        with pytest.raises(temporal.TemporalRefusal) as prepared:
            case.prepare().run()
        assert fresh.value.reason_code == prepared.value.reason_code
        assert fresh.value.detail == prepared.value.detail
        assert str(fresh.value) == str(prepared.value)
