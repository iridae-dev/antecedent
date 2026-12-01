"""Design payloads refuse an absent identifier instead of spelling it as text."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from antecedent.errors import CausalValueError
from antecedent.estimation import _panel_did_payload
from antecedent.quasi import PanelDifferenceInDifferences


def _data(subjects):
    return {
        "y": np.arange(4.0),
        "id": subjects,
        "group": np.array([1.0, 1.0, 0.0, 0.0]),
        "after": np.array([0.0, 1.0, 0.0, 1.0]),
    }


@pytest.mark.parametrize(
    "subjects",
    [
        np.array(["a", None, "b", "b"], dtype=object),
        np.array(["a", np.nan, "b", "b"], dtype=object),
        np.array(["a", pd.NA, "b", "b"], dtype=object),
        np.array(["a", "a", "b", "b"], dtype=object),
    ],
    ids=["none", "nan", "pd_na", "all_present"],
)
def test_an_absent_subject_id_is_refused_and_present_ids_are_kept(subjects):
    query = PanelDifferenceInDifferences("y", "id", "group", "after")
    if all(isinstance(subject, str) for subject in subjects):
        _, _, design = _panel_did_payload(_data(subjects), query)
        assert design["subjects"] == ("a", "a", "b", "b")
    else:
        with pytest.raises(CausalValueError, match="missing identifier"):
            _panel_did_payload(_data(subjects), query)
