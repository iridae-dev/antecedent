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

import json
import tempfile
import unittest
from pathlib import Path

import measurement_decision as decision
from measurement_decision_logs import audit_logs


class DecisionLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sha = "a" * 40
        self.roster = [{"index": 1, "label": "suite: test", "grid": True}]
        self.config = decision.config_for_manifest(
            {"groups": self.roster, "validation_domain": decision.LEGACY_DOMAIN}
        )

    def write(
        self, name="suite__test.p0.log", planned=400, covered=380, record=True, skip=0
    ):
        log = self.root / name
        value = decision.evaluate(self.config, planned, planned, covered, 0.95, False)
        row = {
            "test": "test",
            "name": "tally",
            "nominal": 0.95,
            "record_id": "record" if record else None,
            "grid_point": 0,
            "measured_at": self.sha,
            "decision_protocol": value,
        }
        lines = ["measurement-decision " + json.dumps(row)]
        if record:
            lines += [
                "measurement-record "
                + json.dumps(
                    {
                        "id": "record",
                        "nominal": 0.95,
                        "measured_at": self.sha,
                        "grid_point": 0,
                        "replicates": planned,
                        "observed": covered / planned,
                        "decision_protocol": value,
                    }
                )
            ]
        lines += [
            "measurement-measured-at " + self.sha,
            "measurement-decision-context " + json.dumps(self.config),
        ]
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log.with_suffix(".tallies.jsonl").write_text(
            json.dumps(
                {
                    "key": "test::tally@0.950000",
                    "covered": covered,
                    "scored": planned - skip,
                    "skipped": skip,
                    "map_end": planned,
                    "decision_context": {
                        "config": self.config,
                        "measured_at": self.sha,
                        "grid_point": 0,
                    },
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return log

    def audit(self, logs):
        return audit_logs(
            logs, self.sha, expected_config=self.config, roster=self.roster
        )

    def test_exact_comparison_must_match_the_frozen_source_and_grid(self):
        record = {
            "id": "record",
            "role": "exact_fixture",
            "interval_method": "none",
            "replicates": 1,
            "bound_replicates": 1,
            "observed": 1.0,
            "mcse": 0.0,
            "boundary": False,
            "prefix_digests": {"1": "a" * 32},
            "measured_at": self.sha,
            "grid_point": 0,
        }
        log = self.root / "suite__test.p0.log"

        def write(row):
            log.write_text(
                f"measurement-measured-at {self.sha}\n"
                f"measurement-decision-context {json.dumps(self.config)}\n"
                f"measurement-record {json.dumps(row)}\n",
                encoding="utf-8",
            )

        write(record)
        self.assertEqual(self.audit([log]), {log.name: []})
        for change in ({"grid_point": 1}, {"measured_at": "b" * 40}):
            write({**record, **change})
            with self.assertRaisesRegex(ValueError, "record source/grid differs"):
                self.audit([log])

    def test_followup_receipt_cannot_collect_another_construction_or_recordless_cell(
        self,
    ):
        import measurement_family as family

        self.roster = json.loads(
            family.read_source(
                family.ROOT, family.MANIFEST_PATH, family.allocations.ORIGINAL_SOURCE
            )
        )["groups"]
        self.config = decision.config_for_manifest(
            {
                "groups": self.roster,
                "validation_domain": decision.PAG_CONFIDENCE_SET_DOMAIN,
            }
        )
        label, construction = family.followup_allocation(self.config)
        stem = label.translate(str.maketrans(" /:", "___"))
        log = self.write(name=stem + ".p0.log")
        with self.assertRaisesRegex(ValueError, "unallocated"):
            self.audit([log])
        lines = []
        for line in log.read_text(encoding="utf-8").splitlines():
            if line.startswith("measurement-record "):
                row = json.loads(line.partition(" ")[2])
                row.update(
                    {
                        k: construction[k]
                        for k in ("functional", "interval_method", "se_kind", "nominal")
                    }
                )
                row["id"] = construction["record_id"]
                line = "measurement-record " + json.dumps(row)
            elif line.startswith("measurement-decision "):
                row = json.loads(line.partition(" ")[2])
                row["record_id"] = construction["record_id"]
                line = "measurement-decision " + json.dumps(row)
            lines.append(line)
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertTrue(self.audit([log]))
        log = self.write(name=stem + ".p0.log", record=False)
        with self.assertRaisesRegex(ValueError, "absent construction"):
            self.audit([log])

    def test_raw_record_binding_preserves_valid_cross_language_roundoff(self):
        log = self.write(planned=20000, covered=19000)
        lines = log.read_text(encoding="utf-8").splitlines()
        for index, line in enumerate(lines):
            if line.startswith(("measurement-decision ", "measurement-record ")):
                prefix, _, payload = line.partition(" ")
                row = json.loads(payload)
                row["decision_protocol"]["p_value"] *= 1 - 1e-12
                lines[index] = prefix + " " + json.dumps(row)
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.assertIn(log.name, self.audit([log]))
        record = json.loads(lines[1].partition(" ")[2])
        record["decision_protocol"]["p_value"] *= 1 - 1e-12
        lines[1] = "measurement-record " + json.dumps(record)
        log.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "not bound"):
            self.audit([log])

    def test_all_looks_and_recordless_decisions_audited(self):
        first = self.write(record=False, skip=2)
        second = self.write(
            "suite__test.p0.recheck.log", planned=2000, covered=1900, record=False
        )
        self.assertEqual(len(self.audit([first, second])), 2)

    def test_incompatible_intermediate_is_not_discarded(self):
        first = self.write(covered=300)
        second = self.write("suite__test.p0.recheck.log", planned=2000, covered=1900)
        rows = self.audit([first, second])
        self.assertFalse(rows[first.name][0]["decision_protocol"]["compatible"])
        self.assertTrue(rows[second.name][0]["decision_protocol"]["compatible"])

    def test_raw_record_binding_and_complete_attempt_state_required(self):
        for mutation in ("sidecar", "record", "source", "group"):
            with self.subTest(mutation=mutation):
                log = self.write()
                if mutation == "sidecar":
                    log.with_suffix(".tallies.jsonl").unlink()
                elif mutation == "record":
                    log.write_text(
                        log.read_text(encoding="utf-8").replace(
                            '"record_id": "record"', '"record_id": null'
                        ),
                        encoding="utf-8",
                    )
                elif mutation == "source":
                    log.write_text(
                        log.read_text(encoding="utf-8").replace(self.sha, "b" * 40),
                        encoding="utf-8",
                    )
                else:
                    new = log.with_name("unknown.p0.log")
                    log.rename(new)
                    log = new
                with self.assertRaises(ValueError):
                    self.audit([log])

    def test_same_look_different_counts_and_fresh_confirmation_rejected(self):
        first = self.write()
        conflicting = self.write("suite__test.p0.recheck.log", covered=381)
        with self.assertRaisesRegex(ValueError, "conflicting repeat"):
            self.audit([first, conflicting])
        confirmation = self.write("suite__test.p0.confirm.log")
        with self.assertRaisesRegex(ValueError, "confirmation"):
            self.audit([confirmation])

    def test_legacy_shared_tally_label_requires_each_returned_variant(self):
        log = self.write()
        raw_line, record_line, *stamps = log.read_text(encoding="utf-8").splitlines()
        source_row = json.loads(raw_line.partition(" ")[2])
        receipt = json.loads(record_line.partition(" ")[2])
        sidecar = log.with_suffix(".tallies.jsonl")
        state = json.loads(sidecar.read_text(encoding="utf-8"))
        raw, records, states = [], [], []
        for variant in ("none", "cheap"):
            unit = ["matrix", f"query/{variant}"]
            prefix = {"400": "f" * 32}
            raw.append({**source_row, "record_id": variant})
            records.append(
                {
                    **receipt,
                    "id": variant,
                    "result_unit": unit,
                    "validation": variant,
                    "bound_replicates": 400,
                    "prefix_digests": prefix,
                }
            )
            states.append(
                {
                    **state,
                    "prefix_digests": prefix,
                    "record": {
                        "observed_units": ["\t".join(unit)],
                        "validation": variant,
                        "bound": 400,
                    },
                }
            )
        sidecar.write_text(
            "".join(json.dumps(item) + "\n" for item in reversed(states)),
            encoding="utf-8",
        )

        def write_variants():
            lines = [
                *("measurement-decision " + json.dumps(row) for row in raw),
                *("measurement-record " + json.dumps(row) for row in records),
                *stamps,
            ]
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")

        write_variants()
        self.assertEqual(self.audit([log]), {log.name: raw})
        records[0]["prefix_digests"] = {"400": "a" * 32}
        write_variants()
        with self.assertRaisesRegex(ValueError, "conflicting repeated tally state"):
            self.audit([log])
        del raw[0], records[0]
        write_variants()
        with self.assertRaisesRegex(ValueError, "unmatched repeated tally state"):
            self.audit([log])

    def test_a_recheck_request_needs_a_matching_successor(self):
        def recordless_final_and_successor():
            log = self.write(record=False, covered=300)
            with self.assertRaisesRegex(ValueError, "final recordless"):
                self.audit([log])
            log.write_text(
                log.read_text(encoding="utf-8")
                + "measurement-recheck reason\nmeasurement-recheck-test test\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "successor"):
                self.audit([log])
            successor = self.write(
                "suite__test.p0.recheck.log", planned=2000, covered=1900, record=False
            )
            self.audit([log, successor])

        def qualified_test_request_cannot_disappear():
            log = self.write(record=False)
            log.write_text(
                log.read_text(encoding="utf-8").replace(
                    '"test": "test"', '"test": "module::tests::test"'
                )
                + "measurement-recheck reason\nmeasurement-recheck-test module::tests::test\n",
                encoding="utf-8",
            )
            side = log.with_suffix(".tallies.jsonl")
            side.write_text(
                side.read_text(encoding="utf-8").replace(
                    "test::tally@", "module::tests::test::tally@"
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "successor"):
                self.audit([log])

        def successor_in_the_same_group_may_arrive_first():
            first = self.write(record=False)
            first.write_text(
                first.read_text(encoding="utf-8") + "measurement-recheck reason\n",
                encoding="utf-8",
            )
            other = self.write(
                "other__test.p0.recheck.log", planned=2000, covered=1900, record=False
            )
            self.roster.append({"index": 2, "label": "other: test", "grid": True})
            with self.assertRaisesRegex(ValueError, "successor"):
                self.audit([other, first])
            successor = self.write(
                "suite__test.p0.recheck.log", planned=2000, covered=1900, record=False
            )
            self.assertEqual(len(self.audit([successor, first])), 2)

        scenarios = [
            ("recordless final decision and successor", recordless_final_and_successor),
            (
                "qualified test request cannot disappear",
                qualified_test_request_cannot_disappear,
            ),
            (
                "successor in the same group may arrive first",
                successor_in_the_same_group_may_arrive_first,
            ),
        ]
        for name, scenario in scenarios:
            with self.subTest(name):
                # Each scenario writes its own logs; start from a clean directory.
                for stale in self.root.iterdir():
                    stale.unlink()
                self.roster[:] = [{"index": 1, "label": "suite: test", "grid": True}]
                scenario()

    def test_named_boundary_is_separate_from_coverage_family(self):
        nominal = self.write()
        boundary = self.root / "suite__test.p1.log"
        boundary.write_text(
            "measurement-record "
            + json.dumps({"id": "boundary", "role": "named_boundary"})
            + "\nmeasurement-measured-at "
            + self.sha
            + "\nmeasurement-decision-context "
            + json.dumps(self.config)
            + "\n",
            encoding="utf-8",
        )
        self.audit([nominal, boundary])
        nominal.write_text(
            nominal.read_text(encoding="utf-8")
            + "measurement-record "
            + json.dumps({"id": "boundary", "role": "named_boundary"})
            + "\n",
            encoding="utf-8",
        )
        self.audit([nominal])

    def test_domain_context_and_grid_owner_are_not_interchangeable(self):
        log = self.write()
        side = log.with_suffix(".tallies.jsonl")
        state = json.loads(side.read_text(encoding="utf-8"))
        state["decision_context"]["config"]["validation_domain"] = "another_domain"
        side.write_text(json.dumps(state) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "context"):
            self.audit([log])

    def test_nongrid_receipt_uses_the_actual_common_base_grid_point(self):
        from measurement_decision_logs import validate_ledger

        self.roster[0]["grid"] = False
        log = self.write("suite__test.log", record=False, planned=2000, covered=1900)
        for path in (log, log.with_suffix(".tallies.jsonl")):
            path.write_text(
                path.read_text(encoding="utf-8").replace(
                    '"grid_point": 0', '"grid_point": 1'
                ),
                encoding="utf-8",
            )
        audited = self.audit([log])
        row = {
            "group": "suite__test",
            "measurement_sha": self.sha,
            "decision_protocol": self.config,
            "coverage_decisions": [
                {"log": name, **item, "record_id": ""}
                for name, items in audited.items()
                for item in items
            ],
        }
        validate_ledger(row, self.config, self.roster)
        self.assertEqual(row["coverage_decisions"][0]["grid_point"], 1)
        row["coverage_decisions"][0]["grid_point"] = 0
        with self.assertRaisesRegex(ValueError, "owner"):
            validate_ledger(row, self.config, self.roster)

    def test_durable_ledger_retains_all_counts_and_checks_final_decision(self):
        from measurement_decision_logs import validate_ledger

        first = self.write(record=False)
        successor = self.write(
            "suite__test.p0.recheck.log", planned=2000, covered=1900, record=False
        )
        audited = self.audit([first, successor])
        row = {
            "group": "suite__test.p0",
            "measurement_sha": self.sha,
            "decision_protocol": self.config,
            "coverage_decisions": [
                {"log": name, **item, "record_id": ""}
                for name, items in audited.items()
                for item in items
            ],
        }
        validate_ledger(row, self.config, self.roster)
        row["coverage_decisions"][0]["measured_at"] = "b" * 40
        with self.assertRaisesRegex(ValueError, "owner"):
            validate_ledger(row, self.config, self.roster)

    def test_noncoverage_group_preserves_domain_without_inventing_a_coverage_claim(
        self,
    ):
        from measurement_decision_logs import validate_ledger

        log = self.root / "suite__test.p0.log"
        log.write_text(
            "measurement-measured-at "
            + self.sha
            + "\nmeasurement-decision-context "
            + json.dumps(self.config)
            + "\n",
            encoding="utf-8",
        )
        self.assertEqual(self.audit([log]), {log.name: []})
        validate_ledger(
            {
                "group": "suite__test.p0",
                "measurement_sha": self.sha,
                "decision_protocol": self.config,
                "coverage_decisions": [],
            },
            self.config,
            self.roster,
        )

    def test_legacy_logs_stay_legacy(self):
        log = self.root / "legacy.log"
        log.write_text("test result: ok. 1 passed; 0 failed;\n", encoding="utf-8")
        self.assertEqual(audit_logs([log], self.sha), {})


if __name__ == "__main__":
    unittest.main()
