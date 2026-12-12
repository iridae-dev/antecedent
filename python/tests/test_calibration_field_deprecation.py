"""A deprecated result field keeps its stored value and every library path, and warns on a read.

``fields_deprecated`` replaces the class attribute of a dataclass or pydantic field with a data
descriptor. Reading the field from user code warns and names ``measurement``; construction,
``repr``, ``==``, ``dataclasses.asdict`` and ``replace``, serialization, pickling, copying,
``match`` class patterns and reads by this package do not, and the stored value is unchanged.
"""

from __future__ import annotations

import copy
import dataclasses
import pickle
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from antecedent._deprecation import AntecedentDeprecationWarning, fields_deprecated
from pydantic import BaseModel, ConfigDict


@fields_deprecated(calibration="measurement")
@dataclasses.dataclass(frozen=True, slots=True)
class _Slotted:
    value: float
    calibration: str = "not_measured"


@fields_deprecated(calibration="measurement")
@dataclasses.dataclass(frozen=True)
class _Plain:
    value: float
    calibration: str = "not_measured"


@fields_deprecated(calibration="measurement")
@dataclasses.dataclass
class _Mutable:
    value: float
    calibration: str = "not_measured"


@fields_deprecated(calibration="measurement")
class _Model(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float
    calibration: str = "not_measured"


@fields_deprecated(first="measurement", second="measurement")
@dataclasses.dataclass(frozen=True, slots=True)
class _Two:
    first: str
    second: str
    other: str = "kept"


def _dataclass_cases() -> list[type]:
    return [_Slotted, _Plain, _Mutable]


@contextmanager
def _recorded() -> Iterator[list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield caught


@pytest.mark.parametrize("cls", _dataclass_cases())
def test_reading_the_field_warns_and_names_measurement(cls: type) -> None:
    item = cls(1.0, "point_only")
    with pytest.warns(AntecedentDeprecationWarning, match="measurement") as caught:
        value = item.calibration
    assert value == "point_only"
    message = str(caught[0].message)
    assert message.startswith(f"{cls.__name__}.calibration is deprecated")
    assert "removed in 4.0" in message
    assert caught[0].filename == __file__


def test_a_pydantic_field_warns_on_a_read_and_keeps_its_value() -> None:
    item = _Model(value=1.0, calibration="point_only")
    with pytest.warns(AntecedentDeprecationWarning, match="measurement"):
        assert item.calibration == "point_only"


def test_the_default_is_stored_and_other_fields_never_warn() -> None:
    with _recorded() as caught:
        item = _Slotted(2.0)
        assert item.value == 2.0
        assert _Plain(2.0).value == 2.0
    assert caught == []
    with pytest.warns(AntecedentDeprecationWarning):
        assert item.calibration == "not_measured"


def test_only_the_named_fields_warn() -> None:
    item = _Two("a", "b")
    with _recorded() as caught:
        assert item.other == "kept"
    assert caught == []
    with pytest.warns(AntecedentDeprecationWarning, match="_Two.first"):
        assert item.first == "a"
    with pytest.warns(AntecedentDeprecationWarning, match="_Two.second"):
        assert item.second == "b"


@pytest.mark.parametrize("cls", _dataclass_cases())
def test_library_paths_are_silent_and_unchanged(cls: type) -> None:
    item = cls(1.0, "point_only")
    with _recorded() as caught:
        assert cls(1.0, "point_only") == item
        assert cls(1.0, "other") != item
        assert "calibration='point_only'" in repr(item)
        assert dataclasses.asdict(item) == {"value": 1.0, "calibration": "point_only"}
        assert dataclasses.replace(item, value=3.0) == cls(3.0, "point_only")
        assert dataclasses.replace(item, calibration="x") == cls(1.0, "x")
        assert [f.name for f in dataclasses.fields(item)] == ["value", "calibration"]
        for clone in (
            pickle.loads(pickle.dumps(item)),
            copy.copy(item),
            copy.deepcopy(item),
        ):
            assert clone == item
            assert clone is not item
    assert caught == []


def test_a_class_pattern_does_not_warn() -> None:
    with _recorded() as caught:
        match _Slotted(1.0, "point_only"):
            case _Slotted(value, label):
                assert (value, label) == (1.0, "point_only")
            case _:
                raise AssertionError("the class pattern did not match")
        match _Plain(1.0, "point_only"):
            case _Plain(value=value):
                assert value == 1.0
    assert caught == []


def test_a_pydantic_model_is_silent_on_every_library_path() -> None:
    item = _Model(value=1.0, calibration="point_only")
    with _recorded() as caught:
        assert item == _Model(value=1.0, calibration="point_only")
        assert "calibration='point_only'" in repr(item)
        assert item.model_dump() == {"value": 1.0, "calibration": "point_only"}
        assert '"calibration":"point_only"' in item.model_dump_json()
        assert pickle.loads(pickle.dumps(item)) == item
        assert copy.copy(item) == item
        assert copy.deepcopy(item) == item
        assert item.model_copy(update={"value": 2.0}).value == 2.0
        assert _Model.model_validate({"value": 1.0, "calibration": "x"}).value == 1.0
    assert caught == []


def test_reads_by_this_package_are_silent() -> None:
    from antecedent._freeze import thaw

    item = _Slotted(1.0, "point_only")
    with _recorded() as caught:
        assert thaw(item) is not None
        assert getattr(item, "value") == 1.0  # noqa: B009
    assert caught == []


def test_a_slotted_class_keeps_its_slots_and_stays_frozen() -> None:
    item = _Slotted(1.0)
    assert not hasattr(item, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.value = 2.0  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        item.calibration = "x"  # type: ignore[misc]
    assert _Slotted.__slots__ == ("value", "calibration")


def test_a_mutable_dataclass_assigns_through_the_field() -> None:
    item = _Mutable(1.0)
    item.calibration = "point_only"
    with pytest.warns(AntecedentDeprecationWarning):
        assert item.calibration == "point_only"
    assert vars(item) == {"value": 1.0, "calibration": "point_only"}


def test_the_class_attribute_still_answers_the_default() -> None:
    assert _Plain.calibration == "not_measured"
    assert "calibration" in _Slotted.__dataclass_fields__


def test_an_undeclared_name_is_refused_when_the_class_is_built() -> None:
    with pytest.raises(TypeError, match="not a declared field"):

        @fields_deprecated(missing="measurement")
        @dataclasses.dataclass
        class _Bad:
            value: float
