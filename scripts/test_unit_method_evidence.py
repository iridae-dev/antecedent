"""The tests a unit's claim names are concrete, run, and exercise that unit."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from method_evidence import Evidence
from unit_method_evidence import (
    GRAPHLESS,
    MATRIX,
    ROUTES,
    claim_units,
    findings,
    unit_findings,
)

TEST = """// Widget
#[test]
fn works() {}
#[test]
#[ignore = "verification: earned by its pass record"]
fn earned() {}
fn helper() {}
"""


def write(root: Path, rel: str, body: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


class UnitMethodEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write(self.root, "crates/c/Cargo.toml", '[package]\nname = "c"\n')
        write(self.root, "crates/c/tests/t.rs", TEST)
        write(self.root, "crates/c/src/reader.rs", "pub fn read_artifact() {}\n")
        write(self.root, "engineering/test_registry.toml", "schema = 1\n")
        self.ev = Evidence(self.root)
        self.base = {
            "id": "matrix:Widget",
            "fixtures": ["crates/c/tests/t.rs::works"],
            "anchors": {"Widget"},
            "consumer": ["crates/c/src/reader.rs::read_artifact"],
        }

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_a_concrete_unit_passes_and_an_ignored_verification_test_is_admitted(self):
        self.assertEqual(unit_findings(self.ev, self.base), [])
        earned = self.base | {"fixtures": ["crates/c/tests/t.rs::earned"]}
        self.assertEqual(unit_findings(self.ev, earned), [])

    def test_each_broken_link_is_reported(self):
        for field, value, needle in (
            ("fixtures", ["unlisted"], "no concrete test"),
            ("fixtures", ["crates/c/tests/t.rs::"], "no concrete test"),
            ("fixtures", ["crates/c/tests/t.rs::helper"], "not a test function"),
            ("fixtures", ["crates/c/tests/t.rs::missing"], "defines no"),
            ("consumer", ["FAMILY"], "not a path"),
            ("consumer", ["crates/c/tests/t.rs"], "every consumer is a test"),
            ("consumer", ["crates/c/src/reader.rs::absent"], "does not mention"),
            ("anchors", {"Gadget"}, "mentions the unit"),
        ):
            got = findings(self.ev, [self.base | {field: value}])
            self.assertTrue(any(needle in line for line in got), (field, value, got))

    def test_claim_units_read_the_tests_each_unit_names(self):
        write(self.root, MATRIX, """
[[cell]]
query = "Widget"
graph_class = "Dag"
structure = "explicit"
inference = "Frequentist"
validation = "none"
estimators = ["widget.fit"]
evidence_test = "crates/c/tests/t.rs"
evidence_assertion = "works"
checked_execution = [{ estimator = "widget.fit", test = "crates/c/tests/t.rs" }]
""")
        write(self.root, GRAPHLESS, """
[[support]]
family = "gadget"
design = "two_arm"
method = "plain"
inference_claim = "point"
known_truth_test = "crates/c/tests/t.rs::earned"
retained_route_test = "crates/c/tests/t.rs::works"
""")
        write(self.root, ROUTES, '[[route]]\ncoordinate = "Widget:Dag:explicit:Frequentist:none"\nidentifier = "widget.id"\n')
        units = {u["id"]: u for u in claim_units(self.root)}
        matrix = units["matrix:Widget:Dag:explicit:Frequentist:none"]
        self.assertEqual(matrix["fixtures"], ["crates/c/tests/t.rs::works", "crates/c/tests/t.rs"])
        self.assertTrue({"Widget", "widget.fit", "widget.id"} <= matrix["anchors"])
        graphless = units["graphless:gadget:two_arm:plain:point"]
        self.assertEqual(graphless["fixtures"], ["crates/c/tests/t.rs::earned", "crates/c/tests/t.rs::works"])
        self.assertEqual(findings(self.ev, [matrix]), [])
        # Nothing naming the graphless unit appears in the file: the tests are borrowed.
        self.assertTrue(any("mentions the unit" in line for line in findings(self.ev, [graphless])))


if __name__ == "__main__":
    unittest.main()
