"""Measurement selection/prebuild ownership checks; never run a measurement."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from _repo import ensure_scripts_on_path, load_toml

ensure_scripts_on_path()
import measurement_groups as groups  # noqa: E402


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
            self.assertEqual(groups.tail_threads([(group, None)], 2, 6), {group.label: 6})


class OwedSelectionTest(unittest.TestCase):
    """`--owed` runs exactly the owed list: owed records' groups and the groups named for a route."""

    LABELS = [
        "facade_current: existing",  # its record is current
        "facade_stale: old_test",  # its record is owed
        "facade_new: brand_new_test",  # no record; a route names it
        "facade_unrelated: extra",  # no record, no route
        "antecedent-prob: sbc",  # a pass/fail gate
    ]

    def candidates(self) -> list[groups.Group]:
        return [groups.Group(i, label, False, True) for i, label in enumerate(self.LABELS, 1)]

    def facets(self, items):
        records = [
            {"id": "cur", "test": "crates/antecedent/tests/facade_current.rs::existing"},
            {"id": "stale", "test": "crates/antecedent/tests/facade_stale.rs::old_test"},
        ]
        return SimpleNamespace(
            current_owed=lambda: (items, {}, {}),
            load_records=lambda: records,
            split_group=lambda spec: tuple((spec.partition(": ")[0], spec.partition(": ")[2])),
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
        group = groups.Group(1, "example: measure", False, True, required_records=("cov.first",))
        item = {"kind": "coverage", "id": "coverage:example: measure", "claim": "",
                "detail": "missing coverage: cov.first", "groups": [group.label]}
        with patch("measurement_status.current_owed", return_value=([item], {}, {})):
            self.assertEqual(groups.select_owed([group], ["cov.first"]).groups, [group])
            with self.assertRaisesRegex(SystemExit, "matches no owed"):
                groups.select_owed([group], ["cov.sibling"])

    def test_nothing_owed_selects_nothing_not_even_the_pass_fail_gates(self):
        self.assertEqual(self.select([]).groups, [])

    def test_a_current_record_does_not_select_its_group(self):
        items = [{"kind": "record", "id": "stale", "reason": "probe_mismatch", "groups": []}]
        self.assertNotIn(1, [g.index for g in self.select(items).groups])

    def test_a_route_spec_matches_by_file_and_filter_substring(self):
        group = groups.Group(1, "facade_new: brand_new_test_l95", False, True)
        self.assertTrue(groups.route_group_matches(group, ("facade_new", "brand_new_test")))
        self.assertTrue(groups.route_group_matches(group, ("facade_new", "")))
        self.assertFalse(groups.route_group_matches(group, ("facade_other", "")))
        self.assertFalse(groups.route_group_matches(group, ("facade_new", "different")))

    def test_an_owed_item_no_group_can_run_is_reported_not_silently_dropped(self):
        items = [
            {"kind": "record", "id": "ghost", "reason": "inputs_changed", "groups": []},
            {"kind": "route", "id": "route:cap/lost", "reason": "no_record", "groups": []},
            {"kind": "route", "id": "route:cap/typo", "reason": "no_record", "groups": ["nobody: x"]},
        ]
        import contextlib
        import io

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            selection = self.select(items)
        self.assertEqual(selection.groups, [])
        text = err.getvalue()
        self.assertIn("no gate group measures owed record ghost", text)
        self.assertIn("route:cap/lost names no gate group", text)
        self.assertIn("no gate group 'nobody: x' for route:cap/typo", text)

    def test_graphless_claim_keys_resolve_to_published_design_methods(self):
        import derived_units

        support = list(derived_units.graphless().values())
        # A claim is a graphless row's family, design and method, plus its inference claim where
        # one design method publishes several (a pointwise interval and a band), or a capability
        # record followed by the construction it measures.
        keys = {" / ".join(row[key] for key in axes) for row in support
                for axes in (("family", "design", "method"), ("family", "design", "method", "inference_claim"))}
        capabilities = set(derived_units.capabilities())
        unowned = sorted({f"{group.claim} ({group.label})" for group in groups.gate_groups()
                          if group.claim and group.head != "joint_panel_measurement"
                          and group.claim not in keys
                          and group.claim.split(" / ", 1)[0] not in capabilities})
        self.assertEqual(unowned, [], "measurement obligations naming no graphless row or capability")

    def test_both_arm_median_records_are_required(self):
        group = next(group for group in groups.gate_groups()
                     if group.test_filter == "temporal_design_quantile_arm_median_bootstrap_intervals")
        # A source-declared assay counts only with its declared product and owner.
        test = f"crates/antecedent/tests/{group.head}.rs::{group.test_filter}"
        records = [{"id": rid, "test": test, "functional": product, "result_unit": owner.split(":", 1)}
                   for owner, product, rid in group.spec.assays]
        self.assertEqual([r["id"] for r in records], list(group.required_records))
        self.assertEqual(len(records), 2)
        self.assertEqual(groups.group_items([group], records), [])
        unscored = [{"id": r["id"], "test": test} for r in records]
        self.assertEqual(len(groups.group_items([group], unscored)), 1)
        self.assertIn(records[1]["id"], groups.group_items([group], records[:1])[0]["detail"])

    def test_owed_is_exclusive_with_all_and_missing_only(self):
        with (
            patch.object(sys, "argv", ["measurement_groups.py", "plan", "--owed", "--all"]),
            self.assertRaises(SystemExit),
        ):
            groups.main()


class WorkspaceSuiteOwnershipTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.environment = patch.dict("os.environ", {"CARGO_TARGET_DIR": str(self.root / "target")})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        (self.root / "Cargo.toml").write_text(
            '[workspace]\nmembers=["crates/*"]\n', encoding="utf-8", newline="\n"
        )
        self.member("antecedent", "antecedent", ["facade_current", "facade_new"])
        # Cargo package names, rather than directory spelling, own the command.
        self.member("io-folder", "antecedent-io", ["nested_bayesian"])
        self.member("estimate-folder", "antecedent-estimate", ["nested_fisher", "recovery"])
        self.member("antecedent-prob", "antecedent-prob", [])
        self.addCleanup(groups._workspace_packages.cache_clear)
        self.addCleanup(groups._suite_owner.cache_clear)
        self.root_patch = patch.object(groups, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def member(self, folder: str, name: str, suites: list[str], extra: str = "") -> None:
        path = self.root / "crates" / folder
        (path / "tests").mkdir(parents=True)
        (path / "Cargo.toml").write_text(
            f'[package]\nname="{name}"\nversion="1.0.0"\n' + extra, encoding="utf-8", newline="\n"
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

        spec = GroupSpec(1, "suite: effect", "a", "suite", (), ("effect",), False, False)
        group = groups.Group(1, spec.label, spec.ignored, spec.grid, spec=spec)
        sibling = {"test": "crates/a/tests/suite.rs::effect_wide"}
        with (
            patch("gate_carry.gate_rows", return_value={group.safe: {"passed": 1}}),
            patch.object(groups, "measurement_selector",
                         side_effect=lambda test: ("a", "suite", test.rsplit("::", 1)[-1])),
        ):
            items = groups.group_items([group], [sibling])
            self.assertEqual([i["groups"] for i in items], [[group.label]])
            self.assertEqual(groups.group_items([group], [{"test": "crates/a/tests/suite.rs::effect"}]), [])

    def test_stale_gate_is_owed_even_when_all_coverage_is_current(self):
        group = groups.Group(1, "suite: effect", False, False, evidence="gate")
        record = {"id": "cov.effect", "test": "crates/a/tests/suite.rs::effect"}
        ledger = {group.safe: {"group": group.safe, "passed": 1}}
        with patch("gate_carry.gate_rows", return_value=ledger):
            items = groups.group_items([group], [record])
        self.assertEqual([item["reason"] for item in items], ["stale_gate"])
        facets = SimpleNamespace(current_owed=lambda: (items, {}, {}), load_records=lambda: [record])
        with patch.dict(sys.modules, {"measurement_status": facets}):
            self.assertEqual(groups.select([group], False), groups.select_owed([group]))
            self.assertEqual(groups.select_owed([group]).groups, [group])

    def test_missing_only_preserves_stale_records_and_skips_drift_and_recordless_gates(
        self,
    ) -> None:
        records = [{"id": "stale", "test": "crates/antecedent/tests/facade_current.rs::existing"}]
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

    def test_exact_schedule_matches_module_and_target_instead_of_historical_label(self) -> None:
        from measurement_runner import GroupSpec
        from unittest.mock import patch

        spec = GroupSpec(1, "measurement_binding: example", "antecedent", "suite_01", (),
                         ("measurement_binding::example",), True, True)
        group = groups.Group(1, spec.label, spec.ignored, spec.grid, spec=spec)
        record = {"test": "crates/antecedent/tests/measurement_binding.rs::example"}
        with patch.object(groups, "measurement_selector") as resolve:
            resolve.return_value = ("antecedent", "suite_01", "measurement_binding::example")
            self.assertTrue(groups.measures_current_protocol(group, record))
            resolve.return_value = ("antecedent", "suite_01", "sibling::example")
            self.assertFalse(groups.measures_current_protocol(group, record))
            resolve.return_value = ("antecedent", "suite_02", "measurement_binding::example")
            self.assertFalse(groups.measures_current_protocol(group, record))

    def test_package_label_matches_sampled_transport_integration_records(self) -> None:
        record = {
            "test": "crates/antecedent-estimate/tests/counterfactual_transport_sampled.rs::sampled_mediation_covariate_shift"
        }
        self.assertTrue(
            groups.measures("antecedent-estimate", "sampled_mediation_covariate_shift", record)
        )
        self.assertFalse(groups.measures("antecedent-estimate", "sampled_latent_district", record))

    def test_legacy_parent_record_does_not_attest_default_version_two_measurement(self) -> None:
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
                self.assertEqual(groups.select([group], False, missing_only=True).groups, expected)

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
        self.assertFalse(groups.measures_current_protocol(group, {**current, "id": legacy["id"]}))
        self.assertFalse(
            groups.measures_current_protocol(group, {**current, "interval_method": "percentile_bootstrap"})
        )

    def test_upgraded_weighted_protocols_require_new_records_despite_old_gate_success(self) -> None:
        for name, marker in (
            ("weighted_matching_interval", "matching=population_linear"),
            ("weighted_distance_matching_interval", "matching=population_linear"),
            ("weighted_stratification_interval", "stratification=regression_linear_hc3"),
            ("weighted_ipw_hajek_interval", "weighting=balanced_linear_hc3"),
            ("weighted_ipw_hajek_cluster_interval", "weighting=balanced_linear_hc3"),
        ):
            group = groups.Group(1, f"weighted_interval_measurement: {name}", False, True)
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
                    f'[[gate]]\ngroup="{group.safe}.p{point}"\npassed=1\n' for point in range(3)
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
                        groups.select([group], False, missing_only=True).groups, expected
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
                            group, {**new, "interval_method": "balanced_population_score"}
                        )
                    )
                    self.assertFalse(
                        groups.measures_current_protocol(group, {**new, "se_kind": "homoskedastic"})
                    )
                    self.assertFalse(
                        groups.measures_current_protocol(
                            group, {**new, "functional": old["functional"] + "+" + marker}
                        )
                    )
            else:
                self.assertFalse(groups.measures_current_protocol(group, {**new, "id": old["id"]}))

    def test_population_aipw_protocol_requires_actual_model_and_corrected_point_identity(
        self,
    ) -> None:
        for name in (
            "weighted_aipw_population_linear_interval",
            "weighted_dml_aipw_population_linear_interval",
            "weighted_dr_learner_population_linear_interval",
        ):
            group = groups.Group(1, f"weighted_interval_measurement: {name}", False, True)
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
                ("functional", "all_observed.mean+point_correction=arm_linear_projection"),
                (
                    "functional",
                    "all_observed.mean+interval_variance=homoskedastic_gaussian_arm_linear_population",
                ),
            ):
                self.assertFalse(groups.measures_current_protocol(group, {**record, field: value}))

    def test_weighted_split_new_method_requires_current_fraction_and_conflict_rule(self) -> None:
        name = "weighted_split_effect_interval_calibrated"
        group = groups.Group(1, "sample_split_weighted_effect_measurement: " + name, False, True)
        marker = "discovery_fraction_0_75.conflict_resolution_treatment_invariant.variance_hc3"
        old = {
            "id": "old",
            "test": "crates/antecedent/tests/sample_split_weighted_effect_measurement.rs::" + name,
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
            groups.measures_current_protocol(group, {**new, "se_kind": "hc1_sampling_weighted"})
        )
        self.assertFalse(groups.measures_current_protocol(group, old))
        self.assertTrue(groups.measures_current_protocol(group, new))
        self.assertFalse(groups.measures_current_protocol(group, {**new, "id": "old"}))
        ledger = self.root / "old-weighted-split-gates.toml"
        ledger.write_text(
            "".join(f'[[gate]]\ngroup="{group.safe}.p{point}"\npassed=1\n' for point in range(3)),
            encoding="utf-8",
        )
        with (
            patch.dict(
                sys.modules, {"measurement_status": SimpleNamespace(load_records=lambda: [old])}
            ),
            patch.object(groups, "GATE_REGISTRY", ledger),
        ):
            self.assertEqual(groups.select([group], False, missing_only=True).groups, [group])
        with patch.dict(
            sys.modules, {"measurement_status": SimpleNamespace(load_records=lambda: [new])}
        ):
            self.assertEqual(groups.select([group], False, missing_only=True).groups, [])

    def test_actual_cluster_reference_is_a_new_protocol(self) -> None:
        for name in (
            "weighted_aipw_cluster_dml_interval",
            "weighted_dml_cluster_interval",
            "weighted_dr_learner_cluster_interval",
        ):
            group = groups.Group(1, f"weighted_interval_measurement: {name}", False, True)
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
            self.assertFalse(groups.measures_current_protocol(group, {**record, field: value}))

    def test_gaussian_study_current_protocol_keeps_fixed_effect_and_requires_distinct_role(
        self,
    ) -> None:
        for name in (
            "pooled_random_effects_five_studies",
            "pooled_random_effects_strong_heterogeneity_five_studies",
            "pooled_random_effects_homogeneous_five_studies",
        ):
            group = groups.Group(1, f"evidence_synthesis_measurement: {name}", False, True)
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
            self.assertFalse(groups.measures_current_protocol(group, {**new, "role": "point"}))
            self.assertFalse(
                groups.measures_current_protocol(group, {**new, "interval_method": "hksj_t"})
            )
        fixed = groups.Group(
            1, "evidence_synthesis_measurement: pooled_fixed_effect_five_studies", False, True
        )
        record = {
            "test": "crates/antecedent/tests/evidence_synthesis_measurement.rs::pooled_fixed_effect_five_studies",
            "interval_method": "analytic_se",
        }
        self.assertTrue(groups.measures_current_protocol(fixed, record))

    def test_recordless_knn_requires_protocol_marker_at_every_grid_point(self) -> None:
        group = groups.Group(
            1, "knn_matching_measurement: knn_matching_interval_ci_coverage", False, True, evidence="gate"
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
                    sys.modules, {"measurement_status": SimpleNamespace(load_records=lambda: [])}
                ),
                patch.object(groups, "GATE_REGISTRY", ledger),
            ):
                self.assertEqual(groups.select([group], False, missing_only=True).groups, expected)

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
        self.assertEqual(groups._suite_owner(self.root, "custom_suite"), "custom-package")
        self.member("duplicate", "duplicate-package", ["nested_bayesian"])
        groups._workspace_packages.cache_clear()
        with self.assertRaisesRegex(SystemExit, "ambiguous measurement test target"):
            groups._suite_owner(self.root, "nested_bayesian")


def _spec(index: int, label: str):
    from measurement_runner import GroupSpec

    return GroupSpec(index, label, "antecedent", label.partition(": ")[0], (),
                     (label.partition(": ")[2],), True, False)


class EvidenceArchiveTest(unittest.TestCase):
    def test_two_runs_keep_evidence_and_console_in_unique_sha_archives(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs, consoles, archive = (root / name for name in ("records", "console", "archive"))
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
                        f"result {index}\nmeasurement-measured-at {sha}\n", encoding="utf-8"
                    )
                    (logs / "design.tallies.jsonl").write_text(f"tally {index}\n", encoding="utf-8")
                    (consoles / "design.txt").write_text(f"console {index}\n", encoding="utf-8")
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
                    {(p / "console/design.txt").read_text(encoding="utf-8") for p in runs},
                    {"console 0\n", "console 1\n"},
                )
                self.assertFalse(logs.exists())

    def test_explicit_replicate_budget_reaches_only_selected_measurement(self) -> None:
        group = groups.Group(1, "suite: selected", False, False, _spec(1, "suite: selected"))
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
                self.assertEqual(groups.run(groups.Selection([group], 0, {1: "selected"}), 2, 1), 0)
                self.assertEqual(execute.call_count, 1)
                tasks = execute.call_args.args[1]
                self.assertEqual([(t.group.index, t.point) for t in tasks], [(1, None)])
                kwargs = execute.call_args.kwargs
                self.assertEqual((kwargs["first_nsim"], kwargs["recheck_nsim"]), (20000, 20001))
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
                    groups, "last_durations", return_value={short.label: 1, long.label: 100}
                ),
                patch.object(groups, "pilot_timings", return_value={}),
                patch.object(groups, "archive_logs"),
                patch("measurement_runner.execute", return_value={}) as execute,
                patch.object(groups, "LOG_DIR", root / "records"),
            ):
                selection = groups.Selection([short, long], 0, {1: "missing", 2: "missing"})
                self.assertEqual(groups.run(selection, 2, 2), 0)
                scheduled = [(t.group.index, t.point) for t in execute.call_args.args[1]]
                self.assertEqual(scheduled, [(2, None), (1, None)])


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
            patch.object(groups.subprocess, "check_output", return_value=" M numerical.rs\n"),
            self.assertRaisesRegex(SystemExit, "clean committed source"),
        ):
            groups.measurement_source_sha()
        with patch.object(groups.subprocess, "check_output", side_effect=["", "a" * 40]):
            self.assertEqual(groups.measurement_source_sha(), "a" * 40)

    def test_complete_family_overrides_foreign_selected_config(self):
        import json

        import measurement_decision as decision
        import measurement_family as family

        config = decision.config_for_manifest({"groups": [{"label": "one"}, {"label": "two"}]})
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
        with (
            patch.object(groups, "FIRST_NSIM", 401),
            self.assertRaisesRegex(SystemExit, "registered"),
        ):
            groups.formal_decision_environment()


if __name__ == "__main__":
    unittest.main()
