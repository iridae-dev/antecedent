"""Scoped static discovery through the Python surface.

The generating structure is ``a -> b -> c <- d``: ``a - b`` stays undirected and the collider
``b -> c <- d`` is compelled. A scope that affects ``d`` fixes the three pairs among ``a``,
``b`` and ``c``; only the three pairs with ``d`` are searched, so at conditioning size zero the
scoped search runs ``C(4,2) - C(3,2) = 3`` tests against ``6`` for the full search.
"""

from __future__ import annotations

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import selective_discovery as sd
from antecedent.evidence_ledger import EvidenceLedger

from _refusal import assert_registered_refusal

N = 4000
VARIABLES = ("a", "b", "c", "d")


def data(seed: int = 3) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=N)
    b = 0.8 * a + 0.6 * rng.normal(size=N)
    d = rng.normal(size=N)
    c = 0.7 * b + 0.7 * d + 0.5 * rng.normal(size=N)
    return {"a": a, "b": b, "c": c, "d": d}


def contract(max_cond: int = 3) -> sd.StaticContract:
    return sd.StaticContract(
        variables=VARIABLES, alpha=0.001, fdr=None, seed=9, max_cond_size=max_cond
    )


def true_scope() -> sd.ScopeReceipt:
    note = "declared by the analyst"
    return sd.ScopeReceipt(
        affected=("d",),
        fixed=(
            sd.FixedPair.present("a", "b", assumption=note),
            sd.FixedPair.present("b", "c", assumption=note),
            sd.FixedPair.absent("a", "c", separating_set=("b",), assumption=note),
        ),
    )


def marks(outcome: sd.Outcome) -> list[tuple[str, str, str, str]]:
    return [(str(e.a), str(e.b), e.at_a, e.at_b) for e in outcome.edges]


def test_the_scoped_search_returns_the_full_structure_when_the_fixed_pairs_are_true() -> None:
    adapter = sd.SelectiveDiscovery("static")
    adapter.run(contract(), data())
    full = adapter.outcome
    assert full is not None

    scoped = sd.scoped_search(contract(), true_scope(), data())
    assert marks(scoped.outcome) == marks(full)
    assert [(a, b) for a, b, _, _ in marks(scoped.outcome)] == [("a", "b"), ("b", "c"), ("c", "d")]
    assert scoped.report.retained_statistics >= 0


def test_the_scoped_search_runs_the_hand_counted_number_of_tests() -> None:
    adapter = sd.SelectiveDiscovery("static")
    full = adapter.run(contract(0), data())
    scoped = sd.scoped_search(contract(0), true_scope(), data())
    assert full.work.ci_tests_attempted == 6
    assert scoped.report.work.ci_tests_attempted == 3


def test_a_pair_with_an_affected_endpoint_cannot_be_fixed() -> None:
    scope = sd.ScopeReceipt(
        affected=("d",), fixed=(sd.FixedPair.present("b", "d", assumption="declared"),)
    )
    with pytest.raises(sd.SelectiveDiscoveryRefusal) as caught:
        sd.scoped_search(contract(), scope, data())
    assert_registered_refusal(caught.value)
    assert caught.value.detail == reason_details.selective_discovery.SCOPE_FIXED_CONTRADICTION


def test_a_justification_from_the_rows_the_search_reads_is_refused() -> None:
    ledger = EvidenceLedger()
    rows = ledger.add_source(
        sd.discovery_data_source("rows the search reads", b"snapshot", range(100))
    )
    shared = ledger.add_source(
        sd.discovery_data_source("an earlier discovery", b"snapshot", range(50, 150))
    )
    scope = sd.ScopeReceipt(affected=("d",), fixed=(sd.FixedPair.present("a", "b", source=shared),))
    with pytest.raises(sd.SelectiveDiscoveryRefusal) as caught:
        sd.scoped_search(contract(), scope, data(), ledger=ledger, data_sources=[rows])
    assert caught.value.detail == reason_details.selective_discovery.KNOWLEDGE_FROM_SAME_DATA
    assert_registered_refusal(caught.value)
    assert caught.value.reason_code == "evidence_double_counted"
