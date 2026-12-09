#!/usr/bin/env python3
"""Interval routes resolve to the lowered unit that produces them, or are reported."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = (
    _assurance_here.parents[2]
    if _assurance_here.parent.name in {"measurement", "verification", "identity"}
    else _assurance_here.parents[1]
)
for _assurance_rel in (
    "scripts",
    "assurance",
    "assurance/measurement",
    "assurance/verification",
    "assurance/identity",
):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)

import io
import unittest
from contextlib import redirect_stdout
from functools import cache
from unittest.mock import patch

import interval_producers as producers
import measurement_status as status
from interval_producers import Code, Entry


def code(entries=(), python=None, bindings=None, returns=None) -> Code:
    return Code(
        entries=list(entries),
        route_units={
            "PoolRoute": {("capability", "chain.pool")},
            "ModelRoute": {("capability", "assoc.model")},
            "SetRoute": {("capability", "assoc.set")},
            "MatrixRoute": {("matrix", "Effect/Dag/a"), ("matrix", "Effect/Dag/b")},
        },
        capabilities={"chain.pool", "assoc.model", "assoc.set"},
        crates={"facade", "kernel"},
        python=python or {},
        bindings=bindings or {},
        returns=returns or {},
    )


def record(rid: str, *routes: str, claim: str = "interval") -> dict:
    return {
        "id": rid,
        "inference_claim": "none",
        "routes": [{"name": r, "claim": claim} for r in routes],
    }


PROGRAMS = [
    # Both methods sit in a file that names two routes; the owner rows of each type name one.
    Entry(
        "facade",
        "facade::programs",
        "CompiledModel",
        "accept",
        frozenset({"ModelRoute", "SetRoute"}),
    ),
    Entry(
        "facade",
        "facade::programs",
        "CompiledSet",
        "accept",
        frozenset({"ModelRoute", "SetRoute"}),
    ),
    Entry(
        "facade",
        "facade::programs",
        "CompiledModel",
        "execute",
        frozenset({"ModelRoute"}),
    ),
    Entry(
        "facade", "facade::programs", "CompiledSet", "execute", frozenset({"SetRoute"})
    ),
]


class ResolutionTests(unittest.TestCase):
    def test_a_lowered_record_owns_its_routes(self):
        row = producers.resolve("chain.pool", "anything", {"chain.pool"}, code())
        self.assertTrue(row.lowered and row.resolved)
        self.assertEqual(row.units, ())

    def test_a_classified_rust_entry_resolves_to_its_lowered_units(self):
        entries = [
            Entry(
                "kernel", "kernel", "Estimator", "interval", frozenset({"MatrixRoute"})
            )
        ]
        row = producers.resolve(
            "rec", "kernel.module.Estimator.interval", set(), code(entries)
        )
        self.assertTrue(row.resolved)
        self.assertEqual(
            row.units, (("matrix", "Effect/Dag/a"), ("matrix", "Effect/Dag/b"))
        )

    def test_a_method_is_narrowed_to_the_routes_of_its_own_type(self):
        row = producers.resolve(
            "rec", "facade.programs.CompiledModel.accept", set(), code(PROGRAMS)
        )
        self.assertEqual(row.targets, ("ModelRoute",))
        self.assertEqual(row.units, (("capability", "assoc.model"),))

    def test_a_python_binding_resolves_through_the_types_its_free_calls_return(self):
        python = {"python/antecedent/learning.py::Model.accept": {"accept_model"}}
        bindings = {
            "accept_model": "{ accept_through(compile_model(m, &ctx), |p| p.accept(d, &ctx)) }"
        }
        returns = {"compile_model": {"CompiledModel"}}
        row = producers.resolve(
            "rec",
            "antecedent.learning.Model.accept",
            set(),
            code(PROGRAMS, python, bindings, returns),
        )
        self.assertEqual(row.units, (("capability", "assoc.model"),))

    def test_an_ambiguous_method_call_resolves_to_nothing(self):
        python = {"python/antecedent/learning.py::Model.accept": {"accept_model"}}
        bindings = {"accept_model": "{ p.accept(d) }"}
        row = producers.resolve(
            "rec",
            "antecedent.learning.Model.accept",
            set(),
            code(PROGRAMS, python, bindings),
        )
        self.assertFalse(row.resolved)

    def test_a_python_handle_method_resolves_through_its_native_method(self):
        entries = [
            Entry(
                "facade",
                "facade::ledger",
                "Session",
                "pooled",
                frozenset({"PoolRoute"}),
            )
        ]
        python = {
            "python/antecedent/ledger/__init__.py::Ledger.pooled": {
                "LedgerHandle.pooled"
            }
        }
        bindings = {
            "LedgerHandle.pooled": "{ catch_ffi(|| self.inner.pooled(result_id(r)?)) }"
        }
        row = producers.resolve(
            "rec",
            "antecedent.ledger.Ledger.pooled",
            set(),
            code(entries, python, bindings),
        )
        self.assertEqual(row.units, (("capability", "chain.pool"),))

    def test_a_route_naming_no_code_or_an_unlowered_target_is_unresolved(self):
        entries = [Entry("kernel", "kernel", None, "direct", frozenset({"NotARoute"}))]
        for name in (
            "antecedent.fixture.composed_interval",
            "antecedent.results.IntervalView",
            "kernel.direct",
            "kernel.unclassified",
        ):
            with self.subTest(name=name):
                self.assertFalse(
                    producers.resolve("rec", name, set(), code(entries)).resolved
                )
        python = {"python/antecedent/results.py::View.interval": set()}
        self.assertFalse(
            producers.resolve(
                "rec", "antecedent.results.View.interval", set(), code(python=python)
            ).resolved
        )

    def test_only_unresolved_supported_interval_routes_are_listed(self):
        capability = [
            record("unit", "facade.programs.CompiledModel.accept", "kernel.anything"),
            record("forwarding", "facade.programs.CompiledModel.accept"),
            record("orphan", "antecedent.fixture.composed_interval"),
            record("point", "antecedent.fixture.composed_point", claim="point_only"),
            {
                "id": "refused",
                "inference_claim": "interval",
                "routes": [
                    {
                        "name": "antecedent.fixture.refused",
                        "reason_code": "not_supported",
                    }
                ],
            },
        ]
        self.assertEqual(
            producers.unresolved_interval_routes(capability, {"unit"}, code(PROGRAMS)),
            ["orphan/antecedent.fixture.composed_interval"],
        )

    def test_check_fails_on_an_unresolved_interval_route(self):
        out = io.StringIO()
        with (
            patch.object(status, "shape_problems", return_value=[]),
            patch.object(
                status,
                "interval_route_problems",
                return_value=["capability_records.toml orphan/r: unresolved"],
            ),
            patch.object(
                status, "current_owed", return_value=([], {}, {status.CURRENT: 0})
            ),
            redirect_stdout(out),
        ):
            self.assertEqual(status.main(["--check"]), 1)
        self.assertIn("orphan/r", out.getvalue())


@cache
def checkout() -> tuple:
    return tuple(producers.checkout_resolutions())


class CheckoutTests(unittest.TestCase):
    """The shipped capability records against the compiler's classification of this checkout."""

    def test_every_interval_route_belongs_to_or_resolves_to_a_lowered_unit(self):
        unresolved = [
            f"{row.record}/{row.route} ({row.via})"
            for row in checkout()
            if not row.resolved
        ]
        self.assertEqual(unresolved, [])

    def test_forwarded_intervals_resolve_to_their_producers(self):
        rows = {(row.record, row.route): row for row in checkout()}
        expected = {
            (
                "evidence_ledger.overlap_accounting",
                "antecedent.evidence_ledger.EvidenceLedger.pooled_interval",
            ): "propagation_chain.evidence_ledger_pooled_interval",
            (
                "preference_learning.accepted_preferences",
                "antecedent.analysis.preference_learning_programs.CompiledPreferenceChoiceModel.accept",
            ): "associational.preference_choice_model",
            (
                "preference_learning.accepted_preferences",
                "antecedent.decision_learning.ChoiceModel.accept",
            ): "associational.preference_choice_model",
        }
        for key, producer in expected.items():
            with self.subTest(route=key[1]):
                self.assertIn(key, rows)
                self.assertEqual(rows[key].units, (("capability", producer),))

    def test_measurement_owes_no_route_of_a_record_that_is_not_a_lowered_unit(self):
        capability = producers.load_capability()
        lowered = status.lowered_units()
        rows = status.interval_routes(
            capability, [], status.load_unit_index(), set(), lowered
        )
        self.assertTrue(rows)
        self.assertEqual({row["record"] for row in rows} - lowered, set())


if __name__ == "__main__":
    unittest.main()
