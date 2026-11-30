"""Mechanical Rust↔Python parity for the identifier and estimator wire-id mirrors.

``antecedent.ids.Identifier`` / ``Estimator`` are hand-written Python mirrors of the
Rust ``IdentifierId`` / ``EstimatorId`` wire ids. Nothing stopped them drifting: one release
added 26 Rust estimator ids and only 4 reached ``ids.py``, so
``Estimator(result.estimate.estimator_id)`` raised on ids the result itself reported.
This test derives the authoritative sets from the Rust source and fails if either
mirror is missing or has an extra id, so the two stay in lockstep by construction.
"""

from __future__ import annotations

import re

import pytest
from antecedent.ids import Estimator, Identifier

from _repo_text import REPO_ROOT

_IDS_RS = REPO_ROOT / "crates" / "antecedent" / "src" / "strategy_table" / "ids.rs"


def _rust_wire_ids() -> tuple[set[str], set[str]]:
    """Wire ids from the two ``*_data`` tables: identifiers, then estimators."""
    text = _IDS_RS.read_text(encoding="utf-8")
    split = text.index("fn estimator_data")
    name = re.compile(r'name:\s*"([a-z0-9_.]+)"')
    identifiers = set(name.findall(text[:split]))
    estimators = set(name.findall(text[split:]))
    return identifiers, estimators


@pytest.mark.parametrize(
    "mirror, rust_index",
    [(Identifier, 0), (Estimator, 1)],
    ids=["identifier", "estimator"],
)
def test_python_enum_mirror_matches_rust_wire_ids(mirror, rust_index) -> None:
    rust_ids = _rust_wire_ids()[rust_index]
    python = {member.value for member in mirror}
    assert python == rust_ids, {
        "missing_from_python": sorted(rust_ids - python),
        "extra_in_python": sorted(python - rust_ids),
    }
