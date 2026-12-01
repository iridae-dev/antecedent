"""Shared treatment encodings preserve displayed contrasts and native row scope."""

import antecedent as ant
import numpy as np
import pytest
from antecedent.errors import CausalValueError
from antecedent.estimation import CandidateScreen, analyze_many, prepare_many
from antecedent.outcomes import require_success


def test_pandas_na_in_label_treatment_remains_missing():
    from antecedent._treatment_labels import TreatmentLabels

    pd = pytest.importorskip("pandas")
    encoded = TreatmentLabels("t", "control", "active").encode({"t": ["control", pd.NA, "active"]})
    assert np.isnan(encoded["t"][1])
    assert encoded["t"][[0, 2]].tolist() == [0.0, 1.0]


def inputs(n=400):
    rng = np.random.default_rng(82)
    z = rng.normal(size=n)
    t = (rng.random(n) < 0.5).astype(float)
    s = (rng.random(n) < 0.5).astype(float)
    numeric = {"z": z, "t": t, "s": s, "y": 3 * t - 2 * s + z + rng.normal(0, 0.1, n)}
    labelled = {
        **numeric,
        "t": np.where(t == 0, "control", "treated"),
        "s": np.where(s == 0, "off", "on"),
    }
    return numeric, labelled


GRAPH = [("z", "t"), ("z", "s"), ("z", "y"), ("t", "y"), ("s", "y")]
OPTIONS = dict(graph=GRAPH, estimator="aipw", inference=ant.Frequentist(bootstrap=0), refute=False)


def query(treatment="t", control="control", active="treated"):
    return ant.AverageEffect(treatment, "y", control_level=control, active_level=active)


def effects(batch):
    return tuple(require_success(member).effect for member in batch.members)


def _contrast_pair():
    numeric, labelled = inputs()
    # One label column avoids asking scalar numeric ingestion to encode unrelated labels.
    labelled["s"] = numeric["s"]
    source = ant.data.table(labelled)
    queries = [query(), query(control="treated", active="control")]
    return numeric, source, queries


def test_label_batches_share_native_numeric_storage():
    _, source, queries = _contrast_pair()
    study = prepare_many(source, queries=queries, **OPTIONS)
    assert study._native.materialized_plan_count() == 0
    assert study._source_data is not None
    assert tuple(study._source_data["t"]) == tuple(source["t"])
    assert np.shares_memory(study._data["z"], source["z"])
    assert np.shares_memory(study._data["y"], source["y"])
    assert not study._data["t"].flags.writeable


def test_label_batches_preserve_the_displayed_contrasts_and_their_orientation():
    numeric, source, queries = _contrast_pair()
    actual = require_success(prepare_many(source, queries=queries, **OPTIONS).estimate())
    expected = require_success(
        analyze_many(
            numeric,
            queries=[
                ant.AverageEffect("t", "y"),
                ant.AverageEffect("t", "y", control_level=1, active_level=0),
            ],
            **OPTIONS,
        )
    )
    assert effects(actual) == effects(expected)
    # y = 3 t - 2 s + z + noise: control -> treated is +3, the reversed contrast -3.
    assert effects(actual) == pytest.approx((3.0, -3.0), abs=0.3)  # sampling deviation 0.11
    assert effects(actual)[0] == pytest.approx(-effects(actual)[1], abs=1e-10)


def test_label_batches_keep_each_declared_query_on_its_member():
    _, source, queries = _contrast_pair()
    study = prepare_many(source, queries=queries, **OPTIONS)
    assert study.queries == tuple(queries)
    actual = require_success(study.estimate())
    assert actual.member(0).study.query == queries[0]
    assert actual.member(1).study.query == queries[1]


def test_different_labelled_treatments_use_independent_shared_mappings():
    numeric, labelled = inputs()
    declared = [query(), query("s", "off", "on")]
    batch = require_success(analyze_many(labelled, queries=declared, **OPTIONS))
    expected = require_success(
        analyze_many(
            numeric, queries=[ant.AverageEffect("t", "y"), ant.AverageEffect("s", "y")], **OPTIONS
        )
    )
    assert effects(batch) == effects(expected)
    # y = 3 t - 2 s + z: each labelled treatment keeps its own coefficient and orientation.
    assert effects(batch) == pytest.approx((3.0, -2.0), abs=0.3)  # sampling deviation 0.19
    # Rebinding a member must encode both its treatment and the other labelled covariate.
    branch = ant.rebind(batch.member(0).study, data=labelled)
    assert require_success(ant.estimate(branch)).effect == effects(batch)[0]


def test_numeric_member_retains_the_other_treatments_label_encoding_on_branches():
    numeric, labelled = inputs()
    labelled["s"] = numeric["s"]
    declared = [query(), ant.AverageEffect("s", "y")]
    batch = require_success(analyze_many(labelled, queries=declared, **OPTIONS))
    member = batch.member(1)
    rebound = ant.rebind(member.study, data=labelled)
    assert require_success(ant.estimate(rebound)).effect == effects(batch)[1]
    changed = ant.reconfigure(member.study, estimator="linear.adjustment.ate")
    expected = require_success(
        ant.analyze(numeric, query=declared[1], **{**OPTIONS, "estimator": "linear.adjustment.ate"})
    )
    assert require_success(ant.estimate(changed)).effect == expected.effect


def test_label_inputs_are_owned_and_batch_branches_retain_their_declarations():
    numeric, labelled = inputs()
    labelled["s"] = numeric["s"]
    study = prepare_many(labelled, queries=[query()], **OPTIONS)
    labelled["t"][:] = "other"
    initial = require_success(study.estimate())
    assert effects(initial)[0] == pytest.approx(3, abs=0.3)
    fresh_numeric, fresh = inputs(260)
    fresh["s"] = fresh_numeric["s"]
    rebound = ant.rebind(initial.study, data=fresh)
    assert rebound.queries == study.queries
    assert rebound._native.materialized_plan_count() == 0
    changed = require_success(rebound.estimate())
    assert effects(changed)[0] == pytest.approx(3, abs=0.3)
    reversed_study = ant.reconfigure(
        initial.study, queries=[query(control="treated", active="control")]
    )
    assert reversed_study._data is initial.study._data
    execution_branch = ant.reconfigure(initial.study, execution=ant.Execution(seed=93, threads=1))
    assert execution_branch._data is initial.study._data
    reversed_batch = require_success(reversed_study.estimate())
    assert effects(reversed_batch)[0] == pytest.approx(-effects(initial)[0], abs=1e-10)
    assert effects(initial)[0] == pytest.approx(3, abs=0.3)


def test_screened_label_member_reconfiguration_preserves_actual_native_row_scope():
    numeric, labelled = inputs()
    labelled["s"] = numeric["s"]
    labelled["y"] = labelled["y"] + 4 * numeric["t"] * (np.arange(400) >= 200)
    screen = CandidateScreen("labels", "unrecorded", tuple(range(200)), tuple(range(200, 400)))
    batch = require_success(
        analyze_many(labelled, queries=[query()], candidate_screen=screen, **OPTIONS)
    )
    member = batch.member(0)
    branch = ant.reconfigure(member.study, estimator="linear.adjustment.ate")
    changed = require_success(ant.estimate(branch))
    expected = require_success(
        ant.analyze(
            {name: values[200:] for name, values in labelled.items()},
            query=query(),
            **{**OPTIONS, "estimator": "linear.adjustment.ate"},
        )
    )
    assert changed.effect == expected.effect
    assert changed.effect == pytest.approx(7, abs=0.3)
    assert batch.retarget_rows() == tuple(range(200, 400))
    assert member.study._data.num_rows == 400
    assert np.shares_memory(branch._data._encoded_data["y"], batch.study._data["y"])


@pytest.mark.parametrize("missing", [None, np.nan])
def test_missing_label_cells_match_numeric_missingness(missing):
    numeric, labelled = inputs()
    labelled["s"] = numeric["s"]
    labelled["t"] = labelled["t"].astype(object)
    labelled["t"][0] = missing
    numeric["t"][0] = np.nan
    source = ant.data.table(labelled)
    prepared = prepare_many(source, queries=[query()], **OPTIONS)
    assert np.isnan(prepared._data["t"][0])
    assert "nan" not in dict(dict(prepared._source_data._treatment_codes)["t"])
    actual = analyze_many(labelled, queries=[query()], **OPTIONS)
    expected = analyze_many(numeric, queries=[ant.AverageEffect("t", "y")], **OPTIONS)
    assert actual.accepted == expected.accepted
    if actual.refusal is not None:
        assert actual.refusal.code == expected.refusal.code
    else:
        assert effects(require_success(actual)) == effects(require_success(expected))


@pytest.mark.parametrize(
    ("row0_label", "second_active", "mapping_entries", "scalar_parity"),
    [
        # A literal "nan" label is a level of its own, not a missing value.
        ("nan", None, {"nan": 2.0}, False),
        ("unexpected", None, None, True),
        # 'other' is never observed, so it cannot be mapped to a seen level.
        (None, "other", {"control": 0.0, "treated": 1.0, "other": 2.0}, False),
    ],
    ids=["literal-nan-label", "undeclared-label", "declared-but-unobserved-level"],
)
def test_undeclared_treatment_labels_refuse_with_the_native_undeclared_level_code(
    row0_label, second_active, mapping_entries, scalar_parity
):
    numeric, labelled = inputs()
    labelled["s"] = numeric["s"]
    if row0_label is not None:
        labelled["t"][0] = row0_label
    queries = [query()] if second_active is None else [query(), query(active=second_active)]
    if mapping_entries is not None:
        study = prepare_many(labelled, queries=queries, **OPTIONS)
        mapping = dict(dict(study._source_data._treatment_codes)["t"])
        if second_active is None:
            assert study._data["t"][0] == 2.0
            assert all(mapping[name] == code for name, code in mapping_entries.items())
        else:
            assert study.queries[1].active_level == second_active
            assert mapping == mapping_entries
        outcome = study.estimate()
    else:
        outcome = analyze_many(labelled, queries=queries, **OPTIONS)
    assert outcome.refusal is not None
    assert outcome.refusal.code == "treatment_level_undeclared"
    if scalar_parity:
        scalar = ant.analyze(labelled, query=query(), **OPTIONS)
        assert scalar.refusal is not None
        assert scalar.refusal.code == outcome.refusal.code


def test_numeric_and_label_contrasts_on_one_column_are_explicitly_ambiguous():
    _, labelled = inputs()
    with pytest.raises(CausalValueError, match="mixes numeric levels"):
        prepare_many(labelled, queries=[query(), ant.AverageEffect("t", "y")], **OPTIONS)
