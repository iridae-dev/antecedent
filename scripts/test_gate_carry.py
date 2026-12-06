"""A pass/fail measurement gate pass is carried while nothing it executed changed."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gate_carry as carry
import measurement_groups as groups

SHA = "a" * 40
FILES = [
    "crates/antecedent-discovery/src/structure_mcmc.rs",
    "crates/antecedent-core/src/ids.rs",
]


def row(name="g", files=FILES, passed=1, sha=SHA):
    out = {"group": name, "passed": passed, "measurement_sha": sha}
    if files is not None:
        out["executed_files"] = files
    return out


class StaleInputs(unittest.TestCase):
    def stale(self, *changed):
        return carry.stale_inputs(FILES, SHA, frozenset(changed))

    def test_only_executed_files_and_build_inputs_stale_a_pass(self):
        build_inputs = (
            "Cargo.lock",
            "rust-toolchain.toml",
            ".cargo/config.toml",
            "crates/antecedent-core/Cargo.toml",
            "crates/antecedent-core/build.rs",
        )
        cases = [
            (
                "unrelated changes do not stale a pass",
                (
                    "crates/antecedent-discovery/src/ci_screened_posterior.rs",
                    "crates/antecedent-io-core/data/coverage_records.json",
                    "assurance/measurement/records.toml",
                    "docs/graph_uncertainty.md",
                ),
                [],
            ),
            ("an executed file stales it", (FILES[0],), [FILES[0]]),
            *(
                (f"a workspace or executed crate build input stales it ({path})", (path,), [path])
                for path in build_inputs
            ),
            (
                "a build input of a crate it did not execute does not",
                ("crates/antecedent-io-core/Cargo.toml",),
                [],
            ),
        ]
        for name, changed, expected in cases:
            with self.subTest(name):
                self.assertEqual(self.stale(*changed), expected, name)

    def test_executed_files_come_from_workspace_sources_only(self):
        coverage = {
            "/antecedent-source/crates/a/src/x.rs": [[1, 1]],
            "/antecedent-source/crates/a/src/empty.rs": [],
            "/rustc/abc/library/std/src/lib.rs": [[1, 1]],
        }
        self.assertEqual(carry.executed_files(coverage), ["crates/a/src/x.rs"])

    def test_assurance_projections_carry_even_in_executed_crates(self):
        from derived_outputs import (
            COVERAGE_SNAPSHOT,
            UNIT_ADMISSION,
            UNIT_STATUS_SNAPSHOT,
        )

        files = [*FILES, "crates/antecedent-io-core/src/calibration.rs", UNIT_ADMISSION]
        changed = frozenset({
            COVERAGE_SNAPSHOT, UNIT_ADMISSION, UNIT_STATUS_SNAPSHOT,
            "crates/antecedent-io-core/src/calibration.rs",
        })
        self.assertEqual(carry.stale_inputs(files, SHA, changed), [
            "crates/antecedent-io-core/src/calibration.rs",
        ])

    def test_only_the_changed_crate_test_targets_stale_their_gate(self):
        path = "crates/antecedent-core/Cargo.toml"
        old = {"package": {"name": "antecedent-core"}, "test": [{"name": "kept"}]}
        current = {**old, "test": [*old["test"], {"name": "moved", "path": "tests/moved.rs"}]}
        with (
            patch.object(carry.subprocess, "check_output", return_value=(
                '[package]\nname = "antecedent-core"\n[[test]]\nname = "kept"\n'
            )),
            patch.object(carry, "load_toml", side_effect=lambda _: dict(current)),
        ):
            carry.changed_test_targets.cache_clear()
            self.addCleanup(carry.changed_test_targets.cache_clear)
            changed = frozenset({path})
            for package, target, expected in (
                ("antecedent-core", "kept", []),
                ("antecedent-core", "moved", [path]),
                ("another-crate", "moved", []),
            ):
                definition = {"package": package, "target": target}
                self.assertEqual(carry.stale_inputs(FILES, SHA, changed, definition=definition), expected)
            current["features"] = {"feature": []}
            carry.changed_test_targets.cache_clear()
            self.assertEqual(carry.stale_inputs(FILES, SHA, changed, definition=definition), [path])


class GroupCarried(unittest.TestCase):
    def test_metadata_refresh_and_post_scoring_binding_preserve_a_review(self):
        receipt = [row("g")]
        definition = {"label": "g", "tests": ["original"]}
        reviewed = "b" * 40
        reviews = {("g", carry.receipt_digest(definition, receipt)): (reviewed, frozenset())}
        manifest = {"source_groups_sha256": "a", "label_audit_sha256": "a", "family_alpha": 0.05}
        refreshed = {**manifest, "source_groups_sha256": "b", "label_audit_sha256": "b"}
        runner = "def score():\n    return 1\n\ndef bind_records(items):\n    return items\n"
        cases = [
            (carry.FAMILY_MANIFEST, json.dumps(manifest), json.dumps(refreshed), True),
            (carry.FAMILY_MANIFEST, json.dumps(manifest), json.dumps({**refreshed, "family_alpha": 0.1}), False),
            (carry.MEASUREMENT_RUNNER, runner, runner.replace("return items", "return sorted(items)"), True),
            (carry.MEASUREMENT_RUNNER, runner, runner.replace("return 1", "return 2"), False),
        ]
        self.addCleanup(carry.review_input_changed.cache_clear)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(carry, "ROOT", Path(tmp)),
            patch.object(carry, "gate_definitions", return_value={"g": definition}),
            patch.object(carry, "reviewed_receipts", return_value=reviews),
        ):
            for path, before, after, expected in cases:
                with self.subTest(path=path, expected=expected):
                    carry.review_input_changed.cache_clear()
                    file = Path(tmp) / path
                    file.parent.mkdir(parents=True, exist_ok=True)
                    file.write_text(after, encoding="utf-8")
                    with patch.object(carry.subprocess, "check_output", return_value=before):
                        valid, _ = carry.group_carried(receipt, {reviewed: frozenset({path})})
                    self.assertEqual(valid, expected)

    def test_source_declared_gate_uses_its_exact_selection_for_review(self):
        definition = {"label": "panel: bias", "package": "antecedent", "target": "panel",
                      "ignored": True, "grid": False, "tests": ["bias"]}
        receipt = [row("panel__bias")]
        reviewed = "b" * 40
        reviews = {("panel: bias", carry.receipt_digest(definition, receipt)): (reviewed, frozenset())}
        changes = {SHA: frozenset(FILES), reviewed: frozenset()}
        carry.gate_definitions.cache_clear()
        self.addCleanup(carry.gate_definitions.cache_clear)
        with (
            patch.object(carry, "load_toml", return_value={"group": []}),
            patch("measurement_source_groups.source_groups", return_value={1: definition}),
            patch.object(carry, "reviewed_receipts", return_value=reviews),
        ):
            self.assertTrue(carry.group_carried(receipt, changes)[0])
            definition["tests"] = ["other_test"]
            self.assertFalse(carry.group_carried(receipt, changes)[0])

    def test_carried_only_when_every_point_passed_and_is_bound(self):
        none = {SHA: frozenset()}
        self.assertTrue(carry.group_carried([row("a.p0"), row("a.p1")], none)[0])
        self.assertFalse(carry.group_carried([row("a.p0"), None], none)[0])
        self.assertFalse(carry.group_carried([row("a.p0", passed=0)], none)[0])
        why = carry.group_carried([row("a.p0", files=None)], none)[1]
        self.assertIn("commit only", why)
        stale = carry.group_carried([row("a")], {SHA: frozenset({FILES[1]})})
        self.assertFalse(stale[0])
        self.assertIn(FILES[1], stale[1])


    def test_review_carries_only_the_original_receipts_and_reviewed_inputs(self):
        receipt = [row("g.p0"), row("g.p1")]
        definition = {"label": "g", "tests": ["original"]}
        sha = "b" * 40
        fixture = "assurance/verification/conformance/science/fixture.json"
        reviews = {("g", carry.receipt_digest(definition, receipt)): (sha, frozenset({fixture}))}
        changes = {SHA: frozenset(FILES), sha: frozenset({"docs/notes.md"})}
        with (
            patch.object(carry, "gate_definitions", return_value={"g": definition}),
            patch.object(carry, "reviewed_receipts", return_value=reviews),
        ):
            self.assertTrue(carry.group_carried(receipt, changes)[0])
            for path in (FILES[0], "Cargo.lock", fixture, "assurance/measurement/measurement_family_manifest.json"):
                self.assertFalse(carry.group_carried(receipt, changes | {sha: frozenset({path})})[0])
            self.assertFalse(carry.group_carried(receipt[:1], changes)[0])
            self.assertFalse(carry.group_carried([receipt[0], row("g.p1", passed=2)], changes)[0])
            definition["tests"] = ["different"]
            self.assertFalse(carry.group_carried(receipt, changes)[0])


class SelectSkipsCarriedGates(unittest.TestCase):
    def test_a_carried_recordless_group_is_not_planned(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "gates.toml"
            ledger.write_text(
                f'[[gate]]\ngroup = "crate__t"\npassed = 1\nmeasurement_sha = "{SHA}"\nexecuted_files = ["x/y.rs"]\n',
                encoding="utf-8",
            )
            unbound = groups.Group(2, "crate: other", False, False)
            carried = groups.Group(3, "crate: t", False, False)
            suite = groups.Group(1, "suite_measurement: s", False, False)
            for group in [unbound, carried]:
                group.evidence = "gate"
            with (
                patch.object(groups, "GATE_REGISTRY", ledger),
                patch.object(carry, "changed_since", return_value=frozenset()),
            ):
                items = groups.group_items([suite, unbound, carried], [])
        self.assertEqual([i["groups"] for i in items], [[suite.label], [unbound.label]])


class Collector(unittest.TestCase):
    def test_ledger_row_round_trips_executed_files(self):
        import collect_coverage_records as collector

        rows = {"g": {**row("g"), "decision_protocol": None}}
        del rows["g"]["decision_protocol"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gates.toml"
            with patch.object(collector, "GATES", path):
                collector.write_gate_ledger(rows)
            self.assertEqual(carry.gate_rows(path)["g"]["executed_files"], FILES)


if __name__ == "__main__":
    unittest.main()
