"""Typed root preparation of single operations must equal each family's retained path."""

import inspect

import antecedent as ant
import pytest
from antecedent import categorical_treatment, temporal
from antecedent.errors import CausalValueError

import test_categorical_treatment as cat
from test_prepared_requests import cases, signature

DECLARATIONS = {
    "categorical": ant.CompareLevels,
    "categorical-9000": ant.CompareLevels,
    "vector": ant.JointTreatments,
    "vector-6000": ant.JointTreatments,
    "multi-1200": ant.MultiLevelEffect,
    "survival-1200": ant.SurvivalEffect,
    "latent": ant.LatentClasses,
    "mediation": ant.Mediate,
    "smoother": ant.DoseResponse,
    "band": ant.DoseResponse,
    "quadratic": ant.QuadraticDoseResponse,
    "fixed": ant.FixedPopulation,
    "constancy": ant.CheckConstancy,
    "review-transport": ant.ReviewTransport,
    "review-prior": ant.RankPriors,
    "review-policy": ant.ReviewPolicy,
}


def root(case):
    kwargs = dict(case.kwargs)
    execution = kwargs.pop("execution", None)
    declaration = DECLARATIONS[case.name](*case.args, **kwargs)
    return ant.prepare(declaration, **({} if execution is None else {"execution": execution}))


def test_every_supplied_family_case_has_a_root_declaration():
    assert {case.name for case in cases()} == set(DECLARATIONS)


def test_root_preparation_repeats_and_matches_the_family_result():
    for case in cases():
        expected = signature(case.fresh())
        program = root(case)
        first = program.run()
        second = program.run()
        assert first is not second
        assert signature(first) == signature(second) == expected, case.name
        assert type(program) is type(case.prepare()), case.name


def test_declaration_signature_is_the_family_signature_without_execution():
    for case in cases():
        family = inspect.signature(getattr(case.module, case.factory))
        declared = inspect.signature(DECLARATIONS[case.name])
        names = [name for name in family.parameters if name != "execution"]
        assert list(declared.parameters) == names, case.name
        for name in names:
            assert declared.parameters[name] == family.parameters[name]


def test_declaration_refuses_arguments_the_family_would_refuse():
    with pytest.raises(TypeError):
        ant.CompareLevels(cat.OUTCOME)
    with pytest.raises(TypeError):
        ant.CompareLevels(cat.OUTCOME, cat.LEVELS, execution=ant.Execution())
    with pytest.raises(AttributeError):
        ant.CompareLevels(cat.OUTCOME, cat.LEVELS).args = ()


def test_root_categorical_refusal_matches_the_family_path():
    categories = ["a", "b", "c", "d"]
    with pytest.raises(cat.CategoricalTreatmentRefusal) as family:
        categorical_treatment.prepare(
            cat.OUTCOME, cat.LEVELS, categories=categories, reference="a"
        ).run()
    program = ant.prepare(
        ant.CompareLevels(cat.OUTCOME, cat.LEVELS, categories=categories, reference="a")
    )
    for _ in range(2):
        with pytest.raises(cat.CategoricalTreatmentRefusal) as refusal:
            program.run()
        assert refusal.value.reason_code == family.value.reason_code == "arm_not_populated"
        assert refusal.value.detail == family.value.detail
        assert str(refusal.value) == str(family.value)


def test_root_constancy_refusal_matches_the_family_path():
    case = next(case for case in cases() if case.name == "constancy")
    case.kwargs["covariance"] = [[float("nan"), 0.0], [0.0, 0.25]]
    with pytest.raises(temporal.TemporalRefusal) as family:
        case.prepare().run()
    with pytest.raises(temporal.TemporalRefusal) as declared:
        root(case).run()
    assert family.value.reason_code == declared.value.reason_code
    assert family.value.detail == declared.value.detail
    assert str(family.value) == str(declared.value)


def test_unknown_declarations_still_refuse_without_running():
    with pytest.raises((TypeError, CausalValueError)):
        ant.prepare(object())
