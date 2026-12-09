"""Measurement selection/prebuild ownership checks; never run a measurement."""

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


import os
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from _repo import ensure_scripts_on_path

ensure_scripts_on_path()
import measurement_groups as groups


class SimulationBudgetTest(unittest.TestCase):
    def test_non_divisible_job_count_does_not_round_workers_up(self):
        with patch.object(groups, "CORES", 12):
            self.assertEqual(groups.threads_per_job(5), 2)
            self.assertEqual(groups.threads_per_job(20), 1)

    def test_widened_job_waits_for_enough_workers_and_returns_them(self):
        budget = groups.SimulationBudget(4)
        started, acquired = threading.Event(), threading.Event()

        def other():
            started.set()
            with budget.claim(2):
                acquired.set()
                self.assertEqual(budget.available, 2)

        with ThreadPoolExecutor(max_workers=1) as pool:
            with budget.claim(3):
                future = pool.submit(other)
                self.assertTrue(started.wait(5))
                self.assertFalse(acquired.wait(0.05))
                self.assertEqual(budget.available, 1)
            future.result(timeout=5)
        self.assertEqual(budget.available, 4)
        with self.assertRaisesRegex(RuntimeError, "failed job"), budget.claim(4):
            raise RuntimeError("failed job")
        self.assertEqual(budget.available, 4)
        with self.assertRaises(ValueError), budget.claim(5):
            self.fail("over-budget job was admitted")

    def test_tail_widening_never_reduces_base_workers(self):
        group = groups.Group(1, "suite: long", False, False)
        with (
            patch.object(groups, "CORES", 12),
            patch.object(groups, "last_durations", return_value={group.label: 100}),
        ):
            self.assertEqual(
                groups.tail_threads([(group, None)], 2, 6), {group.label: 6}
            )


class OwedSelectionTest(unittest.TestCase):
    """`--owed` runs exactly the owed list: owed records' groups and the groups named for a route."""

    LABELS = (
        "facade_current: existing",  # its record is current
        "facade_stale: old_test",  # its record is owed
        "facade_new: brand_new_test",  # no record; a route names it
        "facade_unrelated: extra",  # no record, no route
        "antecedent-prob: sbc",  # a pass/fail gate
    )

    def candidates(self) -> list[groups.Group]:
        return [
            groups.Group(i, label, False, True)
            for i, label in enumerate(self.LABELS, 1)
        ]

    def facets(self, items):
        records = [
            {
                "id": "cur",
                "test": "crates/antecedent/tests/facade_current.rs::existing",
            },
            {
                "id": "stale",
                "test": "crates/antecedent/tests/facade_stale.rs::old_test",
            },
        ]
        return SimpleNamespace(
            current_owed=lambda: (items, {}, {}),
            load_records=lambda: records,
            split_group=lambda spec: (spec.partition(": ")[0], spec.partition(": ")[2]),
        )

    def select(self, items):
        with patch.dict(sys.modules, {"measurement_status": self.facets(items)}):
            return groups.select_owed(self.candidates())

    def test_only_the_groups_of_owed_records_and_named_routes_run(self):
        items = [
            {"kind": "record", "id": "stale", "reason": "inputs_changed", "groups": []},
            {
                "kind": "route",
                "id": "route:cap/new",
                "reason": "no_record",
                "groups": ["facade_new: brand_new_test"],
            },
        ]
        selection = self.select(items)
        self.assertEqual([g.index for g in selection.groups], [2, 3])
        self.assertEqual(selection.reasons[2], "1 record(s) owed")
        self.assertEqual(selection.reasons[3], "1 interval route(s) with no record")
        self.assertEqual(selection.owed_records, 2)

    def test_owed_assay_can_be_selected_by_its_id_before_a_record_exists(self):
        group = groups.Group(
            1, "example: measure", False, True, required_records=("cov.first",)
        )
        item = {
            "kind": "coverage",
            "id": "coverage:example: measure",
            "claim": "",
            "detail": "missing coverage: cov.first",
            "groups": [group.label],
        }
        with patch("measurement_status.current_owed", return_value=([item], {}, {})):
            self.assertEqual(groups.select_owed([group], ["cov.first"]).groups, [group])
            with self.assertRaisesRegex(SystemExit, "matches no owed"):
                groups.select_owed([group], ["cov.sibling"])

    def test_nothing_owed_selects_nothing_not_even_the_pass_fail_gates(self):
        self.assertEqual(self.select([]).groups, [])

    def test_a_current_record_does_not_select_its_group(self):
        items = [
            {"kind": "record", "id": "stale", "reason": "probe_mismatch", "groups": []}
        ]
        self.assertNotIn(1, [g.index for g in self.select(items).groups])

    def test_a_route_spec_matches_by_file_and_filter_substring(self):
        group = groups.Group(1, "facade_new: brand_new_test_l95", False, True)
        self.assertTrue(
            groups.route_group_matches(group, ("facade_new", "brand_new_test"))
        )
        self.assertTrue(groups.route_group_matches(group, ("facade_new", "")))
        self.assertFalse(groups.route_group_matches(group, ("facade_other", "")))
        self.assertFalse(groups.route_group_matches(group, ("facade_new", "different")))

    def test_an_owed_item_no_group_can_run_is_reported_not_silently_dropped(self):
        items = [
            {"kind": "record", "id": "ghost", "reason": "inputs_changed", "groups": []},
            {
                "kind": "route",
                "id": "route:cap/lost",
                "reason": "no_record",
                "groups": [],
            },
            {
                "kind": "route",
                "id": "route:cap/typo",
                "reason": "no_record",
                "groups": ["nobody: x"],
            },
        ]
        import contextlib
        import io

        selection = self.select(items)
        self.assertEqual(selection.groups, [])
        # Every item no selected group can close is listed, and the complete owed run refuses.
        unclosed = "\n".join(selection.unclosed)
        self.assertIn("ghost: its record is not in the registry", unclosed)
        self.assertIn(
            "route:cap/lost: no selected group declares an assay owned by capability:cap",
            unclosed,
        )
        self.assertIn(
            "route:cap/typo: no selected group declares an assay owned by capability:cap or is one "
            "of its groups ['nobody: x']",
            unclosed,
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertFalse(groups.require_closure(selection))
        self.assertIn("FAIL: 3 owed item(s)", err.getvalue())
        # A narrowed run reports them and proceeds.
        narrowed = groups.Selection(
            [], 3, {}, unclosed=selection.unclosed, complete=False
        )
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertTrue(groups.require_closure(narrowed))

    def test_closure_names_each_items_producer_and_expected_record(self):
        point_id = "cov.effect.dag.frequentist.none.l95.point_fixture"
        assay = groups.Group(
            6,
            "other_file: assay_test",
            False,
            True,
            SimpleNamespace(
                package="antecedent",
                target="other_file",
                tests=("assay_test",),
                assays=(
                    ("capability:cap", "product", "cov.cap.first"),
                    ("capability:cap", "point", point_id),
                ),
            ),
            required_records=("cov.cap.first", point_id),
        )
        slot = groups.Group(
            7, "weighted: slot_test", False, True, required_records=("cov.slot",)
        )
        items = [
            {"kind": "route", "id": "route:cap/r", "reason": "no_record", "groups": []},
            {
                "kind": "coverage",
                "id": "coverage:other_file: assay_test",
                "groups": [assay.label],
            },
            {"kind": "slot", "id": "cov.slot", "reason": "no_record", "groups": []},
            {
                "kind": "coverage",
                "id": "coverage:weighted: slot_test",
                "groups": ["weighted: slot_test"],
            },
            {
                "kind": "ledger",
                "id": "pending:x",
                "reason": "no_record",
                "groups": ["other_file: assay_test"],
            },
            {"kind": "slot", "id": "cov.orphan", "reason": "no_record", "groups": []},
        ]
        with patch.dict(sys.modules, {"measurement_status": self.facets(items)}):
            closure, unclosed = groups.owed_closure(items, [assay, slot], {})
        # The route closes through a record another file's group declares for its unit.
        self.assertEqual(
            closure["route:cap/r"], [("other_file: assay_test", "cov.cap.first")]
        )
        self.assertEqual(
            closure["coverage:other_file: assay_test"],
            [
                (assay.label, "cov.cap.first"),
                (assay.label, point_id),
            ],
        )
        self.assertEqual(closure["cov.slot"], [("weighted: slot_test", "cov.slot")])
        self.assertEqual(
            closure["coverage:weighted: slot_test"],
            [("weighted: slot_test", "cov.slot")],
        )
        self.assertEqual(closure["pending:x"], [("other_file: assay_test", None)])
        self.assertEqual(
            unclosed,
            [
                "cov.orphan: no selected group's required records name this allocated slot"
            ],
        )

    def test_graphless_claim_keys_resolve_to_published_design_methods(self):
        import derived_units

        support = list(derived_units.graphless().values())
        # A claim is a graphless row's family, design and method, plus its inference claim where
        # one design method publishes several (a pointwise interval and a band), or a capability
        # record followed by the construction it measures.
        keys = {
            " / ".join(row[key] for key in axes)
            for row in support
            for axes in (
                ("family", "design", "method"),
                ("family", "design", "method", "inference_claim"),
            )
        }
        capabilities = set(derived_units.capabilities())
        unowned = sorted(
            {
                f"{group.claim} ({group.label})"
                for group in groups.gate_groups()
                if group.claim
                and group.head != "joint_panel_measurement"
                and group.claim not in keys
                and group.claim.split(" / ", 1)[0] not in capabilities
            }
        )
        self.assertEqual(
            unowned, [], "measurement obligations naming no graphless row or capability"
        )

    def test_both_arm_median_records_are_required(self):
        group = next(
            group
            for group in groups.gate_groups()
            if group.test_filter
            == "temporal_design_quantile_arm_median_bootstrap_intervals"
        )
        # A source-declared assay counts only with its declared product and owner.
        test = f"crates/antecedent/tests/{group.head}.rs::{group.test_filter}"
        records = [
            {
                "id": rid,
                "test": test,
                "functional": product,
                "result_unit": owner.split(":", 1),
            }
            for owner, product, rid in group.spec.assays
        ]
        self.assertEqual([r["id"] for r in records], list(group.required_records))
        self.assertEqual(len(records), 2)
        self.assertEqual(groups.group_items([group], records), [])
        unscored = [{"id": r["id"], "test": test} for r in records]
        self.assertEqual(len(groups.group_items([group], unscored)), 1)
        self.assertIn(
            records[1]["id"], groups.group_items([group], records[:1])[0]["detail"]
        )

    def test_owed_is_exclusive_with_all_and_missing_only(self):
        with (
            patch.object(
                sys, "argv", ["measurement_groups.py", "plan", "--owed", "--all"]
            ),
            self.assertRaises(SystemExit),
        ):
            groups.main()


class WorkspaceSuiteOwnershipTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.environment = patch.dict(
            "os.environ", {"CARGO_TARGET_DIR": str(self.root / "target")}
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        (self.root / "Cargo.toml").write_text(
            '[workspace]\nmembers=["crates/*"]\n', encoding="utf-8", newline="\n"
        )
        self.member("antecedent", "antecedent", ["facade_current", "facade_new"])
        # Cargo package names, rather than directory spelling, own the command.
        self.member("io-folder", "antecedent-io", ["nested_bayesian"])
        self.member(
            "estimate-folder", "antecedent-estimate", ["nested_fisher", "recovery"]
        )
        self.member("antecedent-prob", "antecedent-prob", [])
        self.addCleanup(groups._workspace_packages.cache_clear)
        self.addCleanup(groups._suite_owner.cache_clear)
        self.root_patch = patch.object(groups, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def member(
        self, folder: str, name: str, suites: list[str], extra: str = ""
    ) -> None:
        path = self.root / "crates" / folder
        (path / "tests").mkdir(parents=True)
        (path / "Cargo.toml").write_text(
            f'[package]\nname="{name}"\nversion="1.0.0"\n' + extra,
            encoding="utf-8",
            newline="\n",
        )
        for suite in suites:
            (path / "tests" / f"{suite}.rs").write_text(
                "// record-emitting fixture\n", encoding="utf-8", newline="\n"
            )

    def candidates(self) -> list[groups.Group]:
        return [
            groups.Group(i, label, False, True)
            for i, label in enumerate(
                [
                    "facade_current: existing",
                    "facade_new: missing",
                    "nested_bayesian: missing",
                    "nested_fisher: missing",
                    "recovery: missing",
                    "antecedent-prob: sbc",
                    "external_gate",
                ],
                1,
            )
        ]

    def test_coverage_receipt_cannot_replace_measurement_or_a_sibling_study(self):
        from measurement_runner import GroupSpec

        spec = GroupSpec(
            1, "suite: effect", "a", "suite", (), ("effect",), False, False
        )
        group = groups.Group(1, spec.label, spec.ignored, spec.grid, spec=spec)
        sibling = {"test": "crates/a/tests/suite.rs::effect_wide"}
        with (
            patch("gate_carry.gate_rows", return_value={group.safe: {"passed": 1}}),
            patch.object(
                groups,
                "measurement_selector",
                side_effect=lambda test: ("a", "suite", test.rsplit("::", 1)[-1]),
            ),
        ):
            items = groups.group_items([group], [sibling])
            self.assertEqual([i["groups"] for i in items], [[group.label]])
            self.assertEqual(
                groups.group_items(
                    [group], [{"test": "crates/a/tests/suite.rs::effect"}]
                ),
                [],
            )

    def test_stale_gate_is_owed_even_when_all_coverage_is_current(self):
        group = groups.Group(1, "suite: effect", False, False, evidence="gate")
        record = {"id": "cov.effect", "test": "crates/a/tests/suite.rs::effect"}
        ledger = {group.safe: {"group": group.safe, "passed": 1}}
        with patch("gate_carry.gate_rows", return_value=ledger):
            items = groups.group_items([group], [record])
        self.assertEqual([item["reason"] for item in items], ["stale_gate"])
        facets = SimpleNamespace(
            current_owed=lambda: (items, {}, {}), load_records=lambda: [record]
        )
        with patch.dict(sys.modules, {"measurement_status": facets}):
            self.assertEqual(groups.select([group], False), groups.select_owed([group]))
            self.assertEqual(groups.select_owed([group]).groups, [group])

    def test_missing_only_preserves_stale_records_and_skips_drift_and_recordless_gates(
        self,
    ) -> None:
        records = [
            {
                "id": "stale",
                "test": "crates/antecedent/tests/facade_current.rs::existing",
            }
        ]
        facets = SimpleNamespace(load_records=lambda records=records: records)
        ledger = self.root / "gates.toml"
        ledger.write_text(
            '[[gate]]\ngroup="antecedent-prob__sbc.p0"\npassed=1\n[[gate]]\ngroup="antecedent-prob__sbc.p1"\npassed=1\n[[gate]]\ngroup="antecedent-prob__sbc.p2"\npassed=1\n[[gate]]\ngroup="external_gate.p0"\npassed=1\n[[gate]]\ngroup="external_gate.p1"\npassed=1\n[[gate]]\ngroup="external_gate.p2"\npassed=1\n',
            encoding="utf-8",
        )
        with (
            patch.dict(sys.modules, {"measurement_status": facets}),
            patch.object(groups, "GATE_REGISTRY", ledger),
        ):
            candidates = self.candidates()
            for group in candidates[5:]:
                group.evidence = "gate"
            selection = groups.select(candidates, False, missing_only=True)
        self.assertEqual([g.index for g in selection.groups], [2, 3, 4, 5])
        narrowed = groups.filter_selection(selection, ["nested_*: missing"])
        self.assertEqual([g.index for g in narrowed.groups], [3, 4])
        with self.assertRaisesRegex(SystemExit, "matches no selected group"):
            groups.filter_selection(selection, ["facade_current: existing"])

    def test_exact_schedule_matches_module_and_target_instead_of_historical_label(
        self,
    ) -> None:
        from unittest.mock import patch

        from measurement_runner import GroupSpec

        spec = GroupSpec(
            1,
            "measurement_binding: example",
            "antecedent",
            "suite_01",
            (),
            ("measurement_binding::example",),
            True,
            True,
        )
        group = groups.Group(1, spec.label, spec.ignored, spec.grid, spec=spec)
        record = {"test": "crates/antecedent/tests/measurement_binding.rs::example"}
        with patch.object(groups, "measurement_selector") as resolve:
            resolve.return_value = (
                "antecedent",
                "suite_01",
                "measurement_binding::example",
            )
            self.assertTrue(groups.measures_current_protocol(group, record))
            resolve.return_value = ("antecedent", "suite_01", "sibling::example")
            self.assertFalse(groups.measures_current_protocol(group, record))
            resolve.return_value = (
                "antecedent",
                "suite_02",
                "measurement_binding::example",
            )
            self.assertFalse(groups.measures_current_protocol(group, record))

    def test_package_label_matches_sampled_transport_integration_records(self) -> None:
        record = {
            "test": "crates/antecedent-estimate/tests/counterfactual_transport_sampled.rs::sampled_mediation_covariate_shift"
        }
        self.assertTrue(
            groups.measures(
                "antecedent-estimate", "sampled_mediation_covariate_shift", record
            )
        )
        self.assertFalse(
            groups.measures("antecedent-estimate", "sampled_latent_district", record)
        )

    def test_legacy_parent_record_does_not_attest_default_version_two_measurement(
        self,
    ) -> None:
        group = groups.Group(
            1, "sample_split_parent_set_effect_measurement: parent_case", False, True
        )
        legacy = {
            "id": "legacy",
            "test": "crates/antecedent/tests/sample_split_parent_set_effect_measurement.rs::parent_case",
            "functional": "total_effect.variables_10.max_degree_4",
        }
        current = {
            **legacy,
            "id": "current",
            "functional": legacy["functional"] + ".discovery_fraction_0_75",
        }
        self.assertTrue(groups.measures(group.head, group.test_filter, legacy))
        self.assertFalse(groups.measures_current_protocol(group, legacy))
        self.assertTrue(groups.measures_current_protocol(group, current))
        ledger = self.root / "empty-gates.toml"
        ledger.write_text(
            "".join(
                f'[[gate]]\ngroup="{group.safe}.p{point}"\npassed=1\nmeasurement_sha="legacy-sha"\n'
                for point in range(3)
            ),
            encoding="utf-8",
        )
        for record, expected in ((legacy, [group]), (current, [])):
            facets = SimpleNamespace(load_records=lambda record=record: [record])
            with (
                patch.dict(sys.modules, {"measurement_status": facets}),
                patch.object(groups, "GATE_REGISTRY", ledger),
            ):
                self.assertEqual(
                    groups.select([group], False, missing_only=True).groups, expected
                )

    def test_pag_trial_shift_requires_its_distinct_functional_and_record(self) -> None:
        group = groups.Group(
            684,
            "discovered_transport_measurement: discovered_pag_transport_contrast_complete_procedure_coverage",
            False,
            True,
        )
        legacy = {
            "id": "cov.legacy_v1",
            "test": "crates/antecedent/tests/discovered_transport_measurement.rs::discovered_pag_transport_contrast_complete_procedure_coverage",
            "functional": "target_interventional_contrast.v1",
            "interval_method": "percentile_bootstrap",
        }
        marker = "declared_selection_joint_pretreatment_standardization_bounded_outcome_confidence_set"
        current = {
            **legacy,
            "functional": "target_interventional_contrast.declared_selection_joint_pretreatment_standardization.bounded_outcome_confidence_set",
            "id": "cov.new_" + marker,
            "interval_method": "percentile_bootstrap_or_logical_support",
        }
        self.assertFalse(groups.measures_current_protocol(group, legacy))
        self.assertTrue(groups.measures_current_protocol(group, current))
        self.assertFalse(
            groups.measures_current_protocol(group, {**current, "id": legacy["id"]})
        )
        self.assertFalse(
            groups.measures_current_protocol(
                group, {**current, "interval_method": "percentile_bootstrap"}
            )
        )

    def test_upgraded_weighted_protocols_require_new_records_despite_old_gate_success(
        self,
    ) -> None:
        for name, marker in (
            ("weighted_matching_interval", "matching=population_linear"),
            ("weighted_distance_matching_interval", "matching=population_linear"),
            (
                "weighted_stratification_interval",
                "stratification=regression_linear_hc3",
            ),
            ("weighted_ipw_hajek_interval", "weighting=balanced_linear_hc3"),
            ("weighted_ipw_hajek_cluster_interval", "weighting=balanced_linear_hc3"),
        ):
            group = groups.Group(
                1, f"weighted_interval_measurement: {name}", False, True
            )
            old = {
                "id": "old",
                "test": f"crates/antecedent/tests/weighted_interval_measurement.rs::{name}",
                "functional": "all_observed.mean",
                "interval_method": "analytic_se",
            }
            new = {
                **old,
                "id": "new." + marker.partition("=")[2],
                "functional": old["functional"] + "+" + marker,
                "interval_method": (
                    "balanced_population_linear_score"
                    if name == "weighted_ipw_hajek_interval"
                    else "balanced_population_score"
                )
                if "weighting=" in marker
                else "analytic_se",
            }
            if name == "weighted_ipw_hajek_interval":
                new["functional"] += (
                    "+interval_variance=homoskedastic_gaussian_arm_linear_population"
                )
                new["se_kind"] = "population_linear_homoskedastic"
            ledger = self.root / "weighted-gates.toml"
            ledger.write_text(
                "".join(
                    f'[[gate]]\ngroup="{group.safe}.p{point}"\npassed=1\n'
                    for point in range(3)
                ),
                encoding="utf-8",
            )
            self.assertTrue(groups.measures(group.head, group.test_filter, old))
            for records, expected in (([old], [group]), ([old, new], [])):
                with (
                    self.subTest(name=name, current=len(records) == 2),
                    patch.dict(
                        sys.modules,
                        {
                            "measurement_status": SimpleNamespace(
                                load_records=lambda records=records: records
                            )
                        },
                    ),
                    patch.object(groups, "GATE_REGISTRY", ledger),
                ):
                    self.assertEqual(
                        groups.select([group], False, missing_only=True).groups,
                        expected,
                    )
            if "weighting=" in marker:
                self.assertFalse(
                    groups.measures_current_protocol(
                        group, {**new, "interval_method": "analytic_se"}
                    )
                )
                if name == "weighted_ipw_hajek_interval":
                    self.assertFalse(
                        groups.measures_current_protocol(
                            group,
                            {**new, "interval_method": "balanced_population_score"},
                        )
                    )
                    self.assertFalse(
                        groups.measures_current_protocol(
                            group, {**new, "se_kind": "homoskedastic"}
                        )
                    )
                    self.assertFalse(
                        groups.measures_current_protocol(
                            group,
                            {**new, "functional": old["functional"] + "+" + marker},
                        )
                    )
            else:
                self.assertFalse(
                    groups.measures_current_protocol(group, {**new, "id": old["id"]})
                )

    def test_population_aipw_protocol_requires_actual_model_and_corrected_point_identity(
        self,
    ) -> None:
        for name in (
            "weighted_aipw_population_linear_interval",
            "weighted_dml_aipw_population_linear_interval",
            "weighted_dr_learner_population_linear_interval",
        ):
            group = groups.Group(
                1, f"weighted_interval_measurement: {name}", False, True
            )
            record = {
                "id": "new",
                "test": f"crates/antecedent/tests/weighted_interval_measurement.rs::{name}",
                "interval_method": "population_linear_aipw_score",
                "se_kind": "population_linear_homoskedastic",
                "functional": "all_observed.mean+interval_variance=homoskedastic_gaussian_arm_linear_population+point_correction=arm_linear_projection",
            }
            self.assertTrue(groups.measures_current_protocol(group, record))
            for field, value in (
                ("interval_method", "analytic_se"),
                ("se_kind", "homoskedastic"),
                (
                    "functional",
                    "all_observed.mean+point_correction=arm_linear_projection",
                ),
                (
                    "functional",
                    "all_observed.mean+interval_variance=homoskedastic_gaussian_arm_linear_population",
                ),
            ):
                self.assertFalse(
                    groups.measures_current_protocol(group, {**record, field: value})
                )

    def test_weighted_split_new_method_requires_current_fraction_and_conflict_rule(
        self,
    ) -> None:
        name = "weighted_split_effect_interval_calibrated"
        group = groups.Group(
            1, "sample_split_weighted_effect_measurement: " + name, False, True
        )
        marker = "discovery_fraction_0_75.conflict_resolution_treatment_invariant.variance_hc3"
        old = {
            "id": "old",
            "test": "crates/antecedent/tests/sample_split_weighted_effect_measurement.rs::"
            + name,
            "functional": "weighted_population_total_effect",
        }
        new = {
            **old,
            "id": "new." + marker.replace(".", "_"),
            "functional": old["functional"] + "." + marker,
            "interval_method": "student_t_sandwich_effective_n",
            "se_kind": "hc3_sampling_weighted",
        }
        intermediate = {
            **new,
            "functional": new["functional"].removesuffix(".variance_hc3"),
            "se_kind": "hc1_sampling_weighted",
        }
        self.assertFalse(groups.measures_current_protocol(group, intermediate))
        self.assertFalse(
            groups.measures_current_protocol(
                group, {**new, "se_kind": "hc1_sampling_weighted"}
            )
        )
        self.assertFalse(groups.measures_current_protocol(group, old))
        self.assertTrue(groups.measures_current_protocol(group, new))
        self.assertFalse(groups.measures_current_protocol(group, {**new, "id": "old"}))
        ledger = self.root / "old-weighted-split-gates.toml"
        ledger.write_text(
            "".join(
                f'[[gate]]\ngroup="{group.safe}.p{point}"\npassed=1\n'
                for point in range(3)
            ),
            encoding="utf-8",
        )
        with (
            patch.dict(
                sys.modules,
                {"measurement_status": SimpleNamespace(load_records=lambda: [old])},
            ),
            patch.object(groups, "GATE_REGISTRY", ledger),
        ):
            self.assertEqual(
                groups.select([group], False, missing_only=True).groups, [group]
            )
        with patch.dict(
            sys.modules,
            {"measurement_status": SimpleNamespace(load_records=lambda: [new])},
        ):
            self.assertEqual(
                groups.select([group], False, missing_only=True).groups, []
            )

    def test_actual_cluster_reference_is_a_new_protocol(self) -> None:
        for name in (
            "weighted_aipw_cluster_dml_interval",
            "weighted_dml_cluster_interval",
            "weighted_dr_learner_cluster_interval",
        ):
            group = groups.Group(
                1, f"weighted_interval_measurement: {name}", False, True
            )
            record = {
                "test": f"crates/antecedent/tests/weighted_interval_measurement.rs::{name}",
                "interval_method": "student_analytic",
                "functional": "all_observed.mean+reference=cluster_df",
            }
            self.assertTrue(groups.measures_current_protocol(group, record))
            self.assertFalse(
                groups.measures_current_protocol(
                    group, {**record, "interval_method": "analytic_se"}
                )
            )
            self.assertFalse(
                groups.measures_current_protocol(
                    group, {**record, "functional": "all_observed.mean"}
                )
            )

    def test_atc_model_protocol_requires_heteroskedastic_control_target(self) -> None:
        group = groups.Group(
            1, "weighted_interval_measurement: weighted_aipw_atc_interval", False, True
        )
        record = {
            "test": "crates/antecedent/tests/weighted_interval_measurement.rs::weighted_aipw_atc_interval",
            "interval_method": "population_linear_atc_hc3",
            "se_kind": "population_linear_heteroskedastic_hc3",
            "functional": "untreated.mean+interval_variance=heteroskedastic_arm_linear_training_hc3",
        }
        self.assertTrue(groups.measures_current_protocol(group, record))
        for field, value in (
            ("interval_method", "analytic_se"),
            ("se_kind", "homoskedastic"),
            (
                "functional",
                "all_observed.mean+interval_variance=heteroskedastic_arm_linear_training_hc3",
            ),
            ("functional", "untreated.mean"),
        ):
            self.assertFalse(
                groups.measures_current_protocol(group, {**record, field: value})
            )

    def test_gaussian_study_current_protocol_keeps_fixed_effect_and_requires_distinct_role(
        self,
    ) -> None:
        for name in (
            "pooled_random_effects_five_studies",
            "pooled_random_effects_strong_heterogeneity_five_studies",
            "pooled_random_effects_homogeneous_five_studies",
        ):
            group = groups.Group(
                1, f"evidence_synthesis_measurement: {name}", False, True
            )
            old = {
                "id": "old",
                "test": f"crates/antecedent/tests/evidence_synthesis_measurement.rs::{name}",
                "interval_method": "hksj_t",
                "role": "point",
            }
            new = {
                **old,
                "id": "new",
                "interval_method": "independent_gaussian_study_t",
                "role": "conservative_point",
            }
            self.assertFalse(groups.measures_current_protocol(group, old))
            self.assertTrue(groups.measures_current_protocol(group, new))
            self.assertFalse(
                groups.measures_current_protocol(group, {**new, "role": "point"})
            )
            self.assertFalse(
                groups.measures_current_protocol(
                    group, {**new, "interval_method": "hksj_t"}
                )
            )
        fixed = groups.Group(
            1,
            "evidence_synthesis_measurement: pooled_fixed_effect_five_studies",
            False,
            True,
        )
        record = {
            "test": "crates/antecedent/tests/evidence_synthesis_measurement.rs::pooled_fixed_effect_five_studies",
            "interval_method": "analytic_se",
        }
        self.assertTrue(groups.measures_current_protocol(fixed, record))

    def test_recordless_knn_requires_protocol_marker_at_every_grid_point(self) -> None:
        group = groups.Group(
            1,
            "knn_matching_measurement: knn_matching_interval_ci_coverage",
            False,
            True,
            evidence="gate",
        )
        ledger = self.root / "knn-gates.toml"
        for markers, expected in ((0, [group]), (2, [group]), (3, [])):
            ledger.write_text(
                "".join(
                    f'[[gate]]\ngroup="{group.safe}.p{point}"\npassed=1\n'
                    + ('protocol="population_linear"\n' if point < markers else "")
                    for point in range(3)
                ),
                encoding="utf-8",
            )
            with (
                patch.dict(
                    sys.modules,
                    {"measurement_status": SimpleNamespace(load_records=list)},
                ),
                patch.object(groups, "GATE_REGISTRY", ledger),
            ):
                self.assertEqual(
                    groups.select([group], False, missing_only=True).groups, expected
                )

    def test_explicit_test_target_and_ambiguous_owner(self) -> None:
        self.member(
            "custom",
            "custom-package",
            [],
            '\nautotests=false\n[[test]]\nname="custom_suite"\npath="oracle.rs"\n',
        )
        (self.root / "crates/custom/oracle.rs").write_text(
            "// explicit integration target\n", encoding="utf-8", newline="\n"
        )
        groups._workspace_packages.cache_clear()
        self.assertEqual(
            groups._suite_owner(self.root, "custom_suite"), "custom-package"
        )
        self.member("duplicate", "duplicate-package", ["nested_bayesian"])
        groups._workspace_packages.cache_clear()
        with self.assertRaisesRegex(SystemExit, "ambiguous measurement test target"):
            groups._suite_owner(self.root, "nested_bayesian")


def _spec(index: int, label: str):
    from measurement_runner import GroupSpec

    return GroupSpec(
        index,
        label,
        "antecedent",
        label.partition(": ")[0],
        (),
        (label.partition(": ")[2],),
        True,
        False,
    )


class AutomaticShardingTest(unittest.TestCase):
    def test_slow_family_is_sharded_even_when_pilot_underestimates_it(self):
        label = (
            "grid_mechanism_design_measurement: "
            "anomaly_attribution_temporal_dag_given_frequentist_coverage"
        )
        long = groups.Group(1267, label, False, True, _spec(1267, label))
        short = groups.Group(1, "suite: quick", False, True, _spec(1, "suite: quick"))
        with (
            patch.object(groups, "CORES", 4),
            patch.object(
                groups,
                "last_durations",
                return_value={groups.task_label(long, 0): 18.0},
            ),
        ):
            self.assertEqual(
                groups.automatic_shard_counts([(long, 0), (short, 0)], 4),
                {groups.task_label(long, 0): 3},
            )
            self.assertEqual(
                groups.automatic_shard_counts([(long, 0)], 4),
                {groups.task_label(long, 0): 4},
            )

    def test_recorded_long_jobs_are_split_but_whole_and_short_jobs_are_not(self):
        slow = groups.Group(1, "suite: slow", False, False, _spec(1, "suite: slow"))
        short = groups.Group(2, "suite: quick", False, False, _spec(2, "suite: quick"))
        whole = groups.Group(
            3, "suite: whole", False, False, SimpleNamespace(whole=True)
        )
        durations = {slow.label: 2000.0, short.label: 10.0, whole.label: 2000.0}
        with (
            patch.object(groups, "CORES", 8),
            patch.object(groups, "last_durations", return_value=durations),
        ):
            self.assertEqual(
                groups.automatic_shard_counts(
                    [(slow, None), (short, None), (whole, None)], 8
                ),
                {slow.label: 4},
            )
            self.assertEqual(groups.automatic_shard_counts([(slow, None)], 1), {})


class EvidenceArchiveTest(unittest.TestCase):
    def test_two_runs_keep_evidence_and_console_in_unique_sha_archives(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs, consoles, archive = (
                root / name for name in ("records", "console", "archive")
            )
            sha = "a" * 40
            with (
                patch.object(groups, "LOG_DIR", logs),
                patch.object(groups, "CONSOLE_DIR", consoles),
                patch.object(groups, "ARCHIVE_DIR", archive),
            ):
                for index in range(2):
                    logs.mkdir()
                    consoles.mkdir()
                    (logs / "design.log").write_text(
                        f"result {index}\nmeasurement-measured-at {sha}\n",
                        encoding="utf-8",
                    )
                    (logs / "design.tallies.jsonl").write_text(
                        f"tally {index}\n", encoding="utf-8"
                    )
                    (consoles / "design.txt").write_text(
                        f"console {index}\n", encoding="utf-8"
                    )
                    groups.archive_logs()
                runs = list((archive / sha).iterdir())
                self.assertEqual(len(runs), 2)
                self.assertEqual(
                    {
                        (p / "records/design.tallies.jsonl").read_text(encoding="utf-8")
                        for p in runs
                    },
                    {"tally 0\n", "tally 1\n"},
                )
                self.assertEqual(
                    {
                        (p / "console/design.txt").read_text(encoding="utf-8")
                        for p in runs
                    },
                    {"console 0\n", "console 1\n"},
                )
                self.assertFalse(logs.exists())

    def test_explicit_replicate_budget_reaches_only_selected_measurement(self) -> None:
        group = groups.Group(
            1, "suite: selected", False, False, _spec(1, "suite: selected")
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(groups, "measurement_source_sha", return_value="a" * 40),
                patch.object(groups, "formal_decision_environment", return_value={}),
                patch.dict(
                    groups.os.environ,
                    {
                        "ANTECEDENT_PARENT_PROTOCOL_VERSION": "1",
                        "ANTECEDENT_WEIGHTED_SPLIT_PROTOCOL": "1",
                    },
                ),
                patch.object(groups, "FIRST_NSIM", 20000),
                patch.object(groups, "RECHECK_NSIM", 20001),
                patch.object(groups, "last_durations", return_value={}),
                patch.object(groups, "archive_logs"),
                patch("measurement_runner.execute", return_value={}) as execute,
                patch.object(groups, "LOG_DIR", root / "records"),
                patch.object(groups, "TIMINGS", root / "times.tsv"),
            ):
                self.assertEqual(
                    groups.run(groups.Selection([group], 0, {1: "selected"}), 2, 1), 0
                )
                self.assertEqual(execute.call_count, 1)
                tasks = execute.call_args.args[1]
                self.assertEqual([(t.group.index, t.point) for t in tasks], [(1, None)])
                kwargs = execute.call_args.kwargs
                self.assertEqual(
                    (kwargs["first_nsim"], kwargs["recheck_nsim"]), (20000, 20001)
                )
                self.assertNotIn("ANTECEDENT_PARENT_PROTOCOL_VERSION", kwargs["env"])
                self.assertNotIn("ANTECEDENT_WEIGHTED_SPLIT_PROTOCOL", kwargs["env"])

    def test_run_preserves_historical_longest_first_without_current_pilot(self) -> None:
        short = groups.Group(1, "suite: short", False, False, _spec(1, "suite: short"))
        long = groups.Group(2, "suite: long", False, False, _spec(2, "suite: long"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(groups, "measurement_source_sha", return_value="a" * 40),
                patch.object(groups, "formal_decision_environment", return_value={}),
                patch.object(
                    groups,
                    "last_durations",
                    return_value={short.label: 1, long.label: 100},
                ),
                patch.object(groups, "pilot_timings", return_value={}),
                patch.object(groups, "archive_logs"),
                patch("measurement_runner.execute", return_value={}) as execute,
                patch.object(groups, "LOG_DIR", root / "records"),
            ):
                selection = groups.Selection(
                    [short, long], 0, {1: "missing", 2: "missing"}
                )
                self.assertEqual(groups.run(selection, 2, 2), 0)
                scheduled = [
                    (t.group.index, t.point) for t in execute.call_args.args[1]
                ]
                self.assertEqual(scheduled, [(2, None), (1, None)])

    def test_recovered_verdict_keeps_the_earlier_simulation_duration(self) -> None:
        group = groups.Group(
            1, "suite: recovered", False, False, _spec(1, "suite: recovered")
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            timings = root / "times.tsv"
            previous = f"{group.label}\t101.5\t0\t{'b' * 40}\t1\t400\n"
            timings.write_text(previous, encoding="utf-8")

            def execute(_root, tasks, *, on_done, **_kwargs):
                (task,) = tasks
                on_done(
                    task,
                    {
                        "status": 0,
                        "seconds": 0.4,
                        "recovered": True,
                        "rechecked": False,
                    },
                )

            with (
                patch.object(groups, "measurement_source_sha", return_value="a" * 40),
                patch.object(groups, "formal_decision_environment", return_value={}),
                patch.object(groups, "archive_logs"),
                patch.object(groups, "estimated_durations", return_value={}),
                patch.object(groups, "PILOT_TIMINGS", root / "pilot.tsv"),
                patch.object(groups, "LOG_DIR", root / "records"),
                patch.object(groups, "TIMINGS", timings),
                patch("measurement_runner.execute", side_effect=execute),
            ):
                selection = groups.Selection([group], 0, {1: "selected"})
                self.assertEqual(
                    groups.run(selection, 1, 1, resume_publications=True), 0
                )
                self.assertEqual(groups.last_durations(), {group.label: 101.5})
            saved = timings.read_text(encoding="utf-8")
            self.assertTrue(saved.startswith(previous))
            self.assertEqual(
                saved.splitlines()[-1].split("\t")[:4], [group.label, "", "0", "a" * 40]
            )


def _record_line(rid: str, point: int, **extra) -> str:
    import json

    return (
        "measurement-record "
        + json.dumps(
            {
                "id": rid,
                "grid_point": point,
                "smoke": True,
                "interval_method": "wald",
                **extra,
            }
        )
        + "\n"
    )


class PreflightTest(unittest.TestCase):
    """The smoke run of each selected group is checked end to end before a formal run."""

    def setUp(self):
        from dataclasses import replace

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.logs = Path(directory.name)
        self.grid = groups.Group(
            1,
            "suite: grid_test",
            False,
            True,
            replace(_spec(1, "suite: grid_test"), grid=True),
        )
        self.once = groups.Group(
            2, "suite: once_test", False, False, _spec(2, "suite: once_test")
        )
        closure = {
            "cov.grid": [(self.grid.label, "cov.grid")],
            "route:cap/r": [(self.once.label, "cov.once")],
        }
        self.selection = groups.Selection(
            [self.grid, self.once], 2, {1: "x", 2: "y"}, closure
        )
        self.results = {(1, p): {"status": 0, "problems": []} for p in (0, 1, 2)}
        self.results[2, None] = {"status": 0, "problems": []}

    def write(self, group, point, lines):
        suffix = "" if point is None else f".p{point}"
        (self.logs / f"{group.safe}{suffix}.log").write_text(
            "".join(lines)
            + "test result: ok. 1 passed; 0 failed; 0 ignored\n"
            + "measurement-measured-at "
            + "a" * 40
            + "\n",
            encoding="utf-8",
        )

    def problems(self, merged=None):
        import collect_coverage_records as collect

        with (
            patch.object(collect, "required_records_at", return_value={}),
            patch.object(collect, "source_assays", return_value={}),
            patch.object(
                collect, "merged_records", side_effect=merged or (lambda *a, **k: {})
            ) as call,
        ):
            found = groups.preflight_problems(
                self.selection, self.logs, self.results, "a" * 40
            )
        self.calls = call.call_args_list
        return found

    def write_clean(self):
        for point in (0, 1, 2):
            self.write(self.grid, point, [_record_line("cov.grid", point)])
        # A one-run group leaves the grid point unset: the harness measures base point 1.
        self.write(self.once, None, [_record_line("cov.once", 1)])

    def test_a_clean_smoke_run_passes_and_the_collector_sees_each_groups_logs(self):
        self.write_clean()
        self.assertEqual(self.problems(), {})
        self.assertEqual([len(c.args[0]) for c in self.calls], [3, 1])
        self.assertTrue(all(c.kwargs["smoke"] for c in self.calls))

    def test_each_point_is_validated(self):
        self.write_clean()
        self.write(self.grid, 2, [_record_line("cov.grid", 1)])
        self.write(self.once, None, [_record_line("cov.once", 0)])
        found = self.problems()
        self.assertIn(
            "suite: grid_test [grid point 2]: cov.grid reports grid point 1, not 2",
            found[self.grid.label],
        )
        self.assertIn(
            "suite: once_test: cov.once reports grid point 0, not 1",
            found[self.once.label],
        )

    def test_an_expected_record_missing_at_one_point_fails(self):
        self.write_clean()
        self.write(self.grid, 1, [])
        found = self.problems()
        self.assertEqual(
            found[self.grid.label],
            [
                "suite: grid_test [grid point 1]: expected record(s) not emitted: ['cov.grid']"
            ],
        )

    def test_scoped_point_group_can_pass_before_its_route_interval_group_runs(self):
        self.write_clean()
        self.write(
            self.once, None, [_record_line("cov.once", 1, interval_method="none")]
        )
        producers = [(self.once.label, "cov.once"), (self.grid.label, "cov.grid")]
        self.selection.closure["route:cap/r"] = producers
        full = self.selection
        self.selection = groups.filter_selection(full, [self.once.label])
        self.assertEqual(self.selection.closure["route:cap/r"], producers)
        self.assertEqual(self.problems(), {})
        self.selection = full
        for point in (0, 1, 2):
            self.write(
                self.grid,
                point,
                [_record_line("cov.grid", point, interval_method="none")],
            )
        self.assertIn(
            "route:cap/r: none of its expected records carries an interval",
            self.problems()[self.once.label],
        )

    def test_runner_verdicts_collector_refusals_and_point_records_route_intervals(self):
        self.write_clean()
        self.results[1, 0] = {
            "status": 1,
            "problems": ["cov.grid: scored tally has no matching publication receipt"],
        }
        self.write(
            self.once, None, [_record_line("cov.once", 1, interval_method="none")]
        )

        def merged(logs, **kwargs):
            if "grid_test" in logs[0].name:
                raise SystemExit(
                    "record cov.grid was not measured at grid point(s) [2]"
                )
            kwargs["rejected"]["suite__once_test"] = {
                "reasons": ["differs from its defining Rust assay"],
                "ids": set(),
            }
            return {}

        found = self.problems(merged)
        grid = "\n".join(found[self.grid.label])
        self.assertIn(
            "[grid point 0]: cov.grid: scored tally has no matching publication receipt",
            grid,
        )
        self.assertIn(
            "collector refuses its lines: record cov.grid was not measured", grid
        )
        once = "\n".join(found[self.once.label])
        self.assertIn(
            "collector rejects the group: differs from its defining Rust assay", once
        )
        self.assertIn(
            "route:cap/r: none of its expected records carries an interval", once
        )

    def test_a_job_that_did_not_run_or_left_no_log_fails(self):
        self.write_clean()
        del self.results[2, None]
        (self.logs / f"{self.grid.safe}.p1.log").unlink()
        found = self.problems()
        self.assertIn("suite: once_test: did not run", found[self.once.label])
        self.assertIn("suite: grid_test [grid point 1]: no log", found[self.grid.label])

    def test_the_preflight_result_is_bound_to_its_commit(self):
        receipt = self.logs / "preflight.json"
        with patch.object(groups, "PREFLIGHT", receipt):
            groups.record_preflight("a" * 40, {self.grid.label}, set())
            groups.record_preflight("a" * 40, {self.once.label}, set())
            self.assertEqual(
                groups.preflight_passed("a" * 40), {self.grid.label, self.once.label}
            )
            # A failing group loses its earlier pass; another commit has passed nothing.
            groups.record_preflight("a" * 40, set(), {self.once.label})
            self.assertEqual(groups.preflight_passed("a" * 40), {self.grid.label})
            self.assertEqual(groups.preflight_passed("b" * 40), set())

    def test_formal_earning_can_start_with_no_preflight_receipt(self):
        selected = self.selection.groups
        for extra in ([], ["--capture-first"], ["--resume-publications"]):
            with (
                self.subTest(extra=extra),
                patch.object(groups, "PREFLIGHT", self.logs / "missing.json"),
                patch.object(
                    sys,
                    "argv",
                    ["measurement_groups.py", "run", "--owed", "--jobs", "1", *extra],
                ),
                patch.object(groups, "gate_groups", return_value=selected),
                patch.object(groups, "select_owed", return_value=self.selection),
                patch.object(groups, "print_plan"),
                patch.object(groups, "run", return_value=0) as run,
            ):
                self.assertEqual(groups.main(), 0)
                run.assert_called_once_with(
                    self.selection,
                    len(selected),
                    1,
                    shard=False,
                    shard_seconds=None,
                    specs=[group.spec for group in selected],
                    capture_first="--capture-first" in extra,
                    resume_publications="--resume-publications" in extra,
                )


class ResumeTest(unittest.TestCase):
    """A killed run is resumed at its own commit and decision context, never another's."""

    def setUp(self):
        from dataclasses import replace

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.grid = groups.Group(
            1,
            "suite: grid_test",
            False,
            True,
            replace(_spec(1, "suite: grid_test"), grid=True),
        )
        self.once = groups.Group(
            2, "suite: once_test", False, False, _spec(2, "suite: once_test")
        )
        self.patches = [
            patch.object(groups, "LOG_DIR", self.root / "records"),
            patch.object(groups, "TIMINGS", self.root / "timings.tsv"),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        groups.LOG_DIR.mkdir()
        groups.TIMINGS.write_text(
            "earlier\t1.0\t0\t" + "c" * 40 + "\t1\t400\n", encoding="utf-8"
        )

    def finish(
        self, group, point, sha="a" * 40, context="ctx", status=0, recheck=False
    ):
        from measurement_runner import coverage_path, stem_of

        stem = stem_of(groups.LOG_DIR, group.spec, point, False)
        lines = (
            ("measurement-recheck x\n" if recheck else "")
            + f"measurement-measured-at {sha}\n"
            + f"measurement-decision-context {context}\n"
        )
        stem.with_name(stem.name + ".log").write_text(lines, encoding="utf-8")
        coverage_path(stem).write_text("{}", encoding="utf-8")
        with groups.TIMINGS.open("a", encoding="utf-8") as timings:
            timings.write(
                f"{groups.task_label(group, point)}\t2.0\t{status}\t{sha}\t1\t400\n"
            )

    def test_only_completed_jobs_of_the_same_commit_and_context_are_kept(self):
        groups.start_run_state("a" * 40, "ctx")
        state = groups.resumable_run("a" * 40, "ctx")
        self.assertIsNotNone(state)
        self.finish(self.grid, 0)
        self.finish(self.grid, 1, status=1)  # failed: rescheduled
        self.finish(self.grid, 2, recheck=True)  # asked for a recheck that never ran
        self.finish(self.once, None)
        self.assertEqual(
            groups.completed_tasks([self.grid, self.once], state), {(1, 0), (2, None)}
        )
        # Another commit, context or replicate count is a new run: its logs are archived.
        self.assertIsNone(groups.resumable_run("b" * 40, "ctx"))
        self.assertIsNone(groups.resumable_run("a" * 40, "other"))
        with patch.object(groups, "FIRST_NSIM", 2000):
            self.assertIsNone(groups.resumable_run("a" * 40, "ctx"))

    def test_a_log_stamped_with_another_commit_is_not_reused(self):
        groups.start_run_state("a" * 40, "ctx")
        state = groups.resumable_run("a" * 40, "ctx")
        self.finish(self.once, None, sha="b" * 40)
        with groups.TIMINGS.open("a", encoding="utf-8") as timings:
            timings.write(f"{self.once.label}\t2.0\t0\t{'a' * 40}\t1\t400\n")
        self.assertEqual(groups.completed_tasks([self.once], state), set())

    def test_run_schedules_only_the_unfinished_jobs(self):
        groups.start_run_state("a" * 40, None)
        self.finish(self.grid, 0, context="")
        selection = groups.Selection([self.grid, self.once], 0, {1: "x", 2: "y"})
        with (
            patch.object(groups, "measurement_source_sha", return_value="a" * 40),
            patch.object(groups, "formal_decision_environment", return_value={}),
            patch.object(groups, "last_durations", return_value={}),
            patch.object(groups, "archive_logs") as archive,
            patch("measurement_runner.execute", return_value={}) as execute,
        ):
            self.assertEqual(groups.run(selection, 2, 1), 0)
        archive.assert_not_called()
        scheduled = sorted(
            (t.group.index, -1 if t.point is None else t.point)
            for t in execute.call_args.args[1]
        )
        self.assertEqual(scheduled, [(1, 1), (1, 2), (2, -1)])


class FormalDecisionEnvironmentTest(unittest.TestCase):
    def test_followup_foreign_group_stops_before_archiving_build_or_draws(self):
        import json

        import measurement_decision as decision
        import measurement_family as family

        roster = json.loads(
            family.read_source(
                groups.ROOT, family.MANIFEST_PATH, family.allocations.ORIGINAL_SOURCE
            )
        )["groups"]
        config = decision.config_for_manifest(
            {"groups": roster, "validation_domain": decision.PAG_CONFIDENCE_SET_DOMAIN}
        )
        foreign = groups.Group(1, roster[0]["label"], False, True)
        with (
            patch.object(groups, "measurement_source_sha", return_value="a" * 40),
            patch.object(family, "current_config", return_value=config),
            patch.object(groups, "archive_logs") as archive,
            patch("measurement_runner.execute") as build,
            self.assertRaisesRegex(ValueError, "allocated group"),
        ):
            groups.run(groups.Selection([foreign], 0, {1: "selected"}), len(roster), 1)
        archive.assert_not_called()
        build.assert_not_called()

    def test_direct_run_source_binding_rejects_dirty_source(self):
        with (
            patch.object(
                groups.subprocess, "check_output", return_value=" M numerical.rs\n"
            ),
            self.assertRaisesRegex(SystemExit, "clean committed source"),
        ):
            groups.measurement_source_sha()
        with patch.object(
            groups.subprocess, "check_output", side_effect=["", "a" * 40]
        ):
            self.assertEqual(groups.measurement_source_sha(), "a" * 40)

    def test_complete_family_overrides_foreign_selected_config(self):
        import json

        import measurement_decision as decision
        import measurement_family as family

        config = decision.config_for_manifest(
            {"groups": [{"label": "one"}, {"label": "two"}]}
        )
        with (
            patch.object(family, "current_config", return_value=config) as validate,
            patch.dict(groups.os.environ, {decision.ENV: "foreign small family"}),
            patch.object(groups, "FIRST_NSIM", 400),
        ):
            result = groups.formal_decision_environment()
        validate.assert_called_once_with(groups.ROOT)
        self.assertEqual(json.loads(result[decision.ENV]), config)
        self.assertEqual(config["family_cells"], 2 * 3 * 256)

    def test_confirmation_and_unregistered_budget_fail_closed(self):
        with (
            patch.dict(groups.os.environ, {"ANTECEDENT_MEASUREMENT_CONFIRMATION": "1"}),
            self.assertRaisesRegex(SystemExit, "confirmation"),
        ):
            groups.formal_decision_environment()
        import measurement_decision as decision
        import measurement_family as family

        config = decision.config_for_manifest({"groups": [{"label": "one"}]})
        with (
            patch.object(family, "current_config", return_value=config),
            patch.object(groups, "FIRST_NSIM", 401),
            self.assertRaisesRegex(SystemExit, "registered"),
        ):
            groups.formal_decision_environment()

    def test_a_first_pass_must_be_a_look_of_the_frozen_protocol(self):
        import measurement_decision as decision
        import measurement_family as family

        current = decision.config_for_manifest({"groups": [{"label": "one"}]})
        retained = decision.config_for_manifest(
            {"decision_protocol": decision.RETAINED_ID, "groups": [{"label": "one"}]}
        )
        for config, first, ok in (
            (current, 1000, True),
            (retained, 1000, False),
            (retained, 400, True),
            (current, 400, True),
        ):
            with (
                patch.object(family, "current_config", return_value=config),
                patch.object(groups, "FIRST_NSIM", first),
            ):
                if ok:
                    groups.formal_decision_environment()
                else:
                    with self.assertRaisesRegex(SystemExit, "registered"):
                        groups.formal_decision_environment()


class InterimLookPlanTest(unittest.TestCase):
    def context(self, protocol):
        import measurement_decision as decision

        return decision.canonical_json(
            decision.config_for_manifest(
                {"decision_protocol": protocol, "groups": [{"label": "one"}]}
            )
        )

    def test_the_interim_look_is_the_protocols_own(self):
        import measurement_decision as decision

        with (
            patch.object(groups, "FIRST_NSIM", 400),
            patch.object(groups, "RECHECK_NSIM", 2000),
        ):
            self.assertEqual(groups.interim_nsim(self.context(decision.ID)), 1000)
            self.assertEqual(groups.interim_nsim(self.context(decision.RETAINED_ID)), 0)
        with (
            patch.object(groups, "FIRST_NSIM", 1000),
            patch.object(groups, "RECHECK_NSIM", 2000),
        ):
            self.assertEqual(groups.interim_nsim(self.context(decision.ID)), 0)
        with (
            patch.object(groups, "FIRST_NSIM", 400),
            patch.object(groups, "RECHECK_NSIM", 20000),
        ):
            with self.assertRaisesRegex(SystemExit, "at most one"):
                groups.interim_nsim(self.context(decision.ID))
        with self.assertRaisesRegex(SystemExit, "cannot read the registered looks"):
            groups.interim_nsim("not json")
        import measurement_family as family

        missing = FileNotFoundError(
            2, "No such file", str(groups.ROOT / family.MANIFEST_PATH)
        )
        with patch("measurement_family.current_config", side_effect=missing):
            self.assertEqual(groups.interim_nsim(), 0)
        no_git = FileNotFoundError(2, "No such file or directory", "git")
        with patch("measurement_family.current_config", side_effect=no_git):
            with self.assertRaisesRegex(SystemExit, "cannot read the registered looks"):
                groups.interim_nsim()
        with patch("measurement_family.current_config", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(SystemExit, "cannot read the registered looks"):
                groups.interim_nsim()
        with patch(
            "measurement_family.current_config", side_effect=ValueError("bad manifest")
        ):
            with self.assertRaisesRegex(SystemExit, "bad manifest"):
                groups.interim_nsim()

    def test_the_default_looks_come_from_the_registry(self):
        import measurement_decision as decision

        self.assertEqual(
            groups.FIRST_NSIM,
            int(
                os.environ.get(
                    "ANTECEDENT_MEASUREMENT_NSIM",
                    decision.LOOKS[0]["planned_replicates"],
                )
            ),
        )
        self.assertEqual(
            groups.RECHECK_NSIM,
            int(
                os.environ.get(
                    "ANTECEDENT_MEASUREMENT_RECHECK_NSIM",
                    decision.LOOKS[2]["planned_replicates"],
                )
            ),
        )

    def registry(self, directory, replicates):
        path = Path(directory) / "records.toml"
        rows = "".join(
            f'[[record]]\ntest = "crates/a/tests/suite.rs::t"\n'
            + "".join(f"[[record.grid]]\nreplicates = {n}\n" for n in grid)
            for grid in replicates
        )
        path.write_text(rows, encoding="utf-8")
        return path

    def test_the_recheck_rate_books_each_look_only_for_the_points_that_reached_it(self):
        import tempfile

        import measurement_decision as decision

        grids = [[400, 400, 400], [1000, 400, 400], [2000, 400, 400], [1989, 996, 400]]
        with tempfile.TemporaryDirectory() as directory:
            registry = self.registry(directory, grids)
            with (
                patch.object(groups, "REGISTRY", registry),
                patch.object(groups, "FIRST_NSIM", 400),
                patch.object(groups, "RECHECK_NSIM", 2000),
            ):
                with patch.object(groups, "interim_nsim", return_value=1000):
                    rate = groups.recheck_rates()["suite"]
                    # 12 points: 4 rechecked at least to 1000 (600 extra replicates each), 2 of them
                    # to 2000 (1000 more), over the full 1600-replicate extension.
                    self.assertAlmostEqual(rate, (4 * 600 + 2 * 1000) / (1600 * 12))
                with patch.object(groups, "interim_nsim", return_value=0):
                    # Without an interim look every rechecked point paid the whole extension.
                    self.assertAlmostEqual(groups.recheck_rates()["suite"], 4 / 12)
        self.assertEqual(decision.interim_looks({"id": decision.ID}, 400, 2000), [1000])


if __name__ == "__main__":
    unittest.main()
