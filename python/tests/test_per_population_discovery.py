"""Per-population discovery through the Python surface.

Known graphs (large linear-Gaussian samples, strict threshold so the skeleton is the true one):

* ``north``: the chain ``x -> y -> z``; no v-structure, so both edges stay undirected;
* ``south``: the collider ``x -> y <- z``; the unshielded collider compels both edges.

By hand: both edges are present in both populations and both are marked differently.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from antecedent import _reason_details as reason_details
from antecedent import selective_discovery as sd
from antecedent.errors import CausalValueError

from _refusal import assert_registered_refusal

N = 4000


def chain(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    y = 0.8 * x + 0.6 * rng.normal(size=N)
    z = 0.8 * y + 0.6 * rng.normal(size=N)
    return {"x": x, "y": y, "z": z}


def collider(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=N)
    z = rng.normal(size=N)
    y = 0.8 * x + 0.8 * z + 0.5 * rng.normal(size=N)
    return {"x": x, "y": y, "z": z}


CONTRACT = sd.StaticContract(variables=("x", "y", "z"), alpha=0.001, fdr=None, seed=5)


def test_each_population_is_discovered_on_its_own_rows_and_the_edges_are_lined_up() -> None:
    driver = sd.PerPopulationDiscovery()
    report = driver.run(CONTRACT, {"south": collider(2), "north": chain(1)})

    assert report.label == "descriptive_comparison"
    assert [p.population for p in report.populations] == ["north", "south"]
    assert report.population("north").unresolved_edges == 2
    assert report.population("south").unresolved_edges == 0
    assert all(not p.search_incomplete and p.retained_statistics > 0 for p in report.populations)
    assert (
        report.population("north").structure_identity
        != report.population("south").structure_identity
    )
    assert report.population("north").data_identity != report.population("south").data_identity

    assert [(str(e.a), str(e.b)) for e in report.edges] == [("x", "y"), ("y", "z")]
    assert len(report.differing_edges) == 2
    assert report.edges[0].marks["south"] == ("tail", "arrow")
    assert report.edges[1].marks["south"] == ("arrow", "tail")
    assert all(e.marks["north"] != e.marks["south"] for e in report.edges)

    north = driver.outcome("north")
    assert north is not None and len(north.unresolved_edges) == 2
    assert driver.retained_statistics("south") > 0
    assert driver.outcome("east") is None
    assert driver.report is not None and driver.report.identity == report.identity


def test_a_changed_population_recomputes_itself_and_the_other_is_served_from_its_store() -> None:
    driver = sd.PerPopulationDiscovery()
    first = driver.run(CONTRACT, {"north": chain(1), "south": collider(2)})
    second = driver.run(CONTRACT, {"north": chain(9), "south": collider(2)})

    assert second.population("north").data_identity != first.population("north").data_identity
    assert second.population("north").result_identity != first.population("north").result_identity
    south_first, south_second = first.population("south"), second.population("south")
    assert south_second.data_identity == south_first.data_identity
    assert south_second.result_identity == south_first.result_identity
    assert south_second.report.pure_reuse
    assert south_second.report.work.is_pure_reuse
    assert second.identity != first.identity


@pytest.mark.parametrize(
    ("populations", "contract", "code", "detail"),
    [
        (
            {"north": chain(1), "south": chain(1)},
            CONTRACT,
            "invalid_argument",
            reason_details.selective_discovery.POOLED_POPULATION_DATA,
        ),
        (
            {"north": chain(1), "south": collider(2)},
            replace(CONTRACT, additional_populations=("south",)),
            "route_not_supported",
            reason_details.selective_discovery.POOLED_POPULATION_SEARCH,
        ),
        (
            {"north": chain(1)},
            CONTRACT,
            "invalid_argument",
            reason_details.selective_discovery.POPULATIONS_MISSING,
        ),
    ],
)
def test_pooled_and_malformed_requests_are_refused_without_retaining_anything(
    populations: dict[str, dict[str, np.ndarray]],
    contract: sd.StaticContract,
    code: str,
    detail: str,
) -> None:
    driver = sd.PerPopulationDiscovery()
    with pytest.raises(sd.SelectiveDiscoveryRefusal) as info:
        driver.run(contract, populations)
    assert_registered_refusal(info.value)
    assert info.value.reason_code == code
    assert info.value.detail == detail
    assert driver.report is None
    assert driver.outcome("north") is None


def test_differences_between_populations_are_not_selection_targets() -> None:
    driver = sd.PerPopulationDiscovery()
    driver.run(CONTRACT, {"north": chain(1), "south": collider(2)})
    with pytest.raises(sd.SelectiveDiscoveryRefusal) as info:
        driver.request_selection_targets(["y"])
    assert_registered_refusal(info.value)
    assert info.value.reason_code == "discovered_structure_unresolved"
    assert (
        info.value.detail
        == reason_details.selective_discovery.DIFFERENCES_ARE_NOT_SELECTION_TARGETS
    )
    assert "2 edge(s) differ" in str(info.value.remedy)
    with pytest.raises(CausalValueError):
        driver.request_selection_targets(["nope"])


def test_every_population_adds_its_own_discovery_stages_to_a_composition_graph() -> None:
    driver = sd.PerPopulationDiscovery()
    assert driver.add_claims(None, "pp").keys == {}

    driver.run(CONTRACT, {"north": chain(1), "south": collider(2)})
    claims = driver.add_claims(None, "pp")

    assert sorted(claims.keys) == ["north", "south"]
    assert claims.keys["north"].data == "pp.north.data"
    assert claims.keys["north"].completion is None
    assert claims.keys["north"].downstream_anchor == "pp.north.graph"
    assert len(claims.graph.nodes) == 6
    for label in ("north", "south"):
        outcome = driver.outcome(label)
        assert outcome is not None
        node = claims.graph.node(f"pp.{label}.graph")
        assert node.structure == outcome.structure_identity
        assert node.identity == outcome.result_identity
    # The population label is part of every coordinate: the two populations never share one.
    assert (
        claims.graph.node("pp.north.data").coordinate
        != claims.graph.node("pp.south.data").coordinate
    )

    with pytest.raises(sd.SelectiveDiscoveryRefusal) as info:
        driver.add_claims(claims.graph, "pp")
    assert_registered_refusal(info.value)
    assert info.value.detail == reason_details.composition_verification.GRAPH_INVALID


def test_prepared_population_search_commits_only_successful_fresh_reports() -> None:
    from antecedent import Execution
    from antecedent.state import CancellationToken

    groups = {"north": chain(1), "south": collider(2)}
    reference = sd.PerPopulationDiscovery()
    expected = reference.compiled_run(CONTRACT, groups)
    driver = sd.PerPopulationDiscovery()
    plan = driver.prepare(CONTRACT, groups)
    assert driver.report is None
    groups["north"]["x"][:] = 0.0
    for _ in range(2):
        assert plan.run() == expected
        assert driver.report == expected
        for label in groups:
            assert driver.outcome(label) == reference.outcome(label)
    token = CancellationToken()
    token.cancel()
    from antecedent.errors import CausalError

    with pytest.raises(CausalError, match="cancelled"):
        plan.run(execution=Execution(cancel=token))
    assert driver.report == expected
    assert plan.run() == expected
