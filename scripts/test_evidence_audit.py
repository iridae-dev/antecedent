"""Fault controls for classification, reference integrity and local build reuse."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import ast
import importlib.machinery
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_audit as audit
import native_build_identity as native
import provenance_links
import run_dowhy_comparison as comparator
import test_evidence as evidence
import verify_provenance_citations as citations
from evidence_kinds import (
    evidence_roles,
    inline_reference_problems,
    kind_problems,
    reference_review_problems,
    software_only_roles,
)
from reference_compare import values_close
from review_items import artifact_digest


class Classification(unittest.TestCase):
    def test_split_id_assertions_resolve_to_the_registered_libtest_identity(self):
        path = "crates/antecedent-identify/src/id/tests.rs"
        rows = evidence.registered_rust_assertions(
            [(path, "frontdoor_admg_identified"), (path, "hedge_not_identified")]
        )
        self.assertEqual(
            [row["libtest_name"] for row in rows],
            ["id::tests::frontdoor_admg_identified", "id::tests::hedge_not_identified"],
        )

    def test_reason_namespaces_keep_prose_and_device_fallbacks_out_of_scientific_codes(self):
        from parity_rows import reason_obligation, runtime_code_literals

        for name in ("python_facade_surface.toml", "slow_correctness_tests.toml"):
            self.assertIsNone(reason_obligation(Path(name), "reason"))
            self.assertEqual(reason_obligation(Path(name), "measurement_reason"), "measurement")
            self.assertEqual(reason_obligation(Path(name), "reason_code"), "runtime_refusal")
        self.assertEqual(reason_obligation(Path("python_products.toml"), "reason"), "python_product")
        self.assertEqual(reason_obligation(Path("unit_claims.toml"), "measurement_reason"), "measurement")
        body = "pub const fn code(&self) -> &'static str {\n        match self { Self::Missing => \"no_device\" }\n    }"
        fallback = "impl FallbackReason {\n    " + body + "\n}"
        path = Path("crates/antecedent-learn-burn/src/policy.rs")
        self.assertEqual(runtime_code_literals(path, fallback), [])
        self.assertEqual(runtime_code_literals(path, fallback + "\nimpl ScientificError {\n    " + body + "\n}"), ["no_device"])
        self.assertEqual(runtime_code_literals(Path("crates/other/src/error.rs"), fallback), ["no_device"])
        self.assertEqual(runtime_code_literals(path, "// " + body.splitlines()[0] + "\n"), [])
        self.assertEqual(runtime_code_literals(path, 'const DECOY: &str = r#"' + body + '"#;'), [])
        self.assertEqual(runtime_code_literals(Path("crates/other/src/error.rs"), fallback.replace("fn code(&self)", "fn   code ( &self )")), ["no_device"])

    def test_raw_reason_scanner_follows_test_modules_and_keeps_later_product_code(self):
        from parity_rows import raw_reason_emissions

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src"
            src.mkdir()
            product = src / "lib.rs"
            tests = src / "checks.rs"
            product.write_text(
                '#[cfg(test)]\nmod checks;\n'
                '#[cfg(test)] mod inline { fn fixture() { let _ = "reason=test"; } }\n'
                'fn product() { let _ = "reason=unchecked"; }\n'
                '// "reason=comment"\n', encoding="utf-8")
            tests.write_text('fn fixture() { let _ = "reason=test"; }\n', encoding="utf-8")
            self.assertEqual(raw_reason_emissions(tests), [])
            self.assertEqual(raw_reason_emissions(product), [4])

    def test_registered_rust_acceptance_requires_exact_live_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crate = root / "crates/p"
            (crate / "src").mkdir(parents=True)
            (root / "assurance/verification").mkdir(parents=True)
            (root / "engineering").mkdir()
            (crate / "Cargo.toml").write_text('[package]\nname="p"\nversion="0.1.0"\nautotests=false\n', encoding="utf-8")
            source = crate / "src/lib.rs"
            text = '#[cfg(test)] mod tests { #[test] fn truth() { assert_eq!(actual(), 2); } }'
            source.write_text(text, encoding="utf-8")
            registry = root / "engineering/test_registry.toml"
            registry.write_text('[[test]]\npath="crates/p/src/lib.rs"\ncrate="p"\ncargo_target="lib"\ncalibration_acceptance_assertions=["truth"]\n', encoding="utf-8")
            rows = evidence.registered_measurement_acceptance(root)
            self.assertEqual(rows[0]["libtest_name"], "tests::truth")
            (root / "assurance/verification/claim.toml").write_text('[[claim]]\nevidence_kind="internal_known_truth"\nevidence_test="crates/p/src/lib.rs"\nevidence_assertion="truth"\n', encoding="utf-8")
            claim, = audit.claim_rows(root)
            self.assertEqual(claim["evidence_activity"], "measurement_acceptance")
            with self.assertRaisesRegex(ValueError, "empty"):
                audit.verification_rows([claim])
            listing = {"rust-suites": {"p": {"testcases": {"tests::truth": {"ignored": False, "filter-match": {"status": "matches"}}}}}}
            self.assertEqual(evidence.measurement_discovery_problems(rows, listing), [])
            for mutation in ({}, {"rust-suites": {"wrong": listing["rust-suites"]["p"]}},
                             {"rust-suites": {"p": {"testcases": {"tests::truth": {"ignored": True}}}}},
                             {"rust-suites": {"p": {"testcases": {"tests::truth": {"ignored": False, "filter-match": {"status": "mismatch"}}}}}}):
                self.assertTrue(evidence.measurement_discovery_problems(rows, mutation))
            for changed in (text.replace("#[test]", "#[test] #[ignore]"), text.replace("fn truth", "fn removed")):
                source.write_text(changed, encoding="utf-8")
                with self.assertRaises(ValueError):
                    evidence.registered_measurement_acceptance(root)

    def test_verification_lane_resolves_exact_rust_assertions_and_rejects_unregistered_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            crate = root / "crates/p"
            (crate / "src").mkdir(parents=True)
            (root / "parity").mkdir()
            (root / "engineering").mkdir()
            (crate / "Cargo.toml").write_text('[package]\nname="p"\nversion="0.1.0"\nautotests=false\n', encoding="utf-8")
            source = crate / "src/lib.rs"
            text = '#[cfg(test)] mod tests { #[test] fn truth() { assert_eq!(actual(), 2); } }'
            source.write_text(text, encoding="utf-8")
            registry = root / "engineering/test_registry.toml"
            registry.write_text('[[test]]\npath="crates/p/src/lib.rs"\ncrate="p"\ncargo_target="lib"\n', encoding="utf-8")
            rows = evidence.registered_rust_assertions([("crates/p/src/lib.rs", "truth")] * 2, root)
            self.assertEqual([r["libtest_name"] for r in rows], ["tests::truth"])
            self.assertEqual(
                evidence.nextest_selection(rows),
                "(package(=p) and kind(lib) and test(=tests::truth))",
            )
            listing = {"rust-suites": {"p": {"testcases": {"tests::truth": {"ignored": False, "filter-match": {"status": "matches"}}}}}}
            self.assertEqual(evidence.measurement_discovery_problems(rows, listing), [])
            self.assertTrue(evidence.measurement_discovery_problems(rows, {"rust-suites": {}}))
            with self.assertRaisesRegex(ValueError, "not in engineering/test_registry"):
                evidence.registered_rust_assertions([("crates/p/src/other.rs", "truth")], root)
            for changed in (text.replace("#[test]", "#[test] #[ignore]"), text.replace("fn truth", "fn removed")):
                source.write_text(changed, encoding="utf-8")
                with self.assertRaises(ValueError):
                    evidence.registered_rust_assertions([("crates/p/src/lib.rs", "truth")], root)

    def test_script_runner_rejects_failed_skipped_and_missing_required_assertions(self):
        import contextlib
        import io

        import run_script_tests as runner

        def passing():
            self.assertEqual(2 + 2, 4)

        def failing():
            self.fail("injected incorrect output")

        def skipped():
            raise unittest.SkipTest("injected required skip")

        class ExpectedFailure(unittest.TestCase):
            @unittest.expectedFailure
            def runTest(self):
                self.fail("a required assertion cannot be waived")

        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "receipt.json"
            def run(functions, *extra):
                suite = unittest.TestSuite(fn if isinstance(fn, unittest.TestCase) else unittest.FunctionTestCase(fn) for fn in functions)
                with (
                    patch.object(sys, "argv", ["runner", "--report", str(report), "--jobs", "1", *extra]),
                    patch.object(runner.unittest.defaultTestLoader, "discover", return_value=suite),
                    patch.object(runner, "checkout", return_value={"commit": "fixture"}),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    return runner.main()

            self.assertEqual(run([passing]), 0)
            self.assertEqual(run([failing]), 1)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["failures"], ["failing"])
            self.assertEqual(run([skipped]), 1)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["unexpected_skips"], ["skipped"])
            expected = ExpectedFailure()
            self.assertEqual(run([expected]), 1)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["expected_failures"], [expected.id()])
            self.assertEqual(run([]), 1)
            self.assertEqual(run([passing], "--exclude-module", "passing"), 1)
            self.assertEqual(json.loads(report.read_text(encoding="utf-8"))["explicit_deselections"], ["passing"])
            with self.assertRaises(SystemExit) as unknown:
                run([passing], "--exclude-module", "unknown")
            self.assertEqual(unknown.exception.code, 2)

    def test_cached_source_rejects_same_process_assertion_and_helper_changes(self):
        from _source_cache import source_cache

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.rs"
            path.write_text("#[test] fn truth() { helper(); }\nfn helper() { assert_eq!(output(), 2); }", encoding="utf-8")
            self.assertIn("assert_eq!", evidence.source_masked(path).code)
            evidence.rust_items(path)
            path.write_text("#[ignore] #[test] fn truth() { helper(); }\nfn helper() { assert_eq!(output(), 3); }", encoding="utf-8")
            masked, items = evidence.rust_items(path)
            self.assertIn("output(), 3", masked.code)
            self.assertIn("#[ignore]", next(i for i in items if i.name == "truth").attrs)
            helper = Path(tmp) / "helper.rs"
            helper.write_text("first", encoding="utf-8")

            @source_cache
            def read(source):
                return source.read_text(encoding="utf-8")

            @source_cache
            def transitive(source):
                return read(source), read(helper)

            self.assertEqual(transitive(path)[1], "first")
            helper.write_text("other", encoding="utf-8")
            self.assertEqual(transitive(path)[1], "other")

    def test_script_inventory_names_exact_unittest_assertions_and_rejects_helpers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_control.py"
            path.write_text(
                "import unittest\nclass Control(unittest.TestCase):\n"
                "    def test_actual(self):\n        self.assertEqual(run(), 2)\n"
                "    @unittest.skip('required assertion skipped')\n"
                "    def test_skipped(self):\n        self.assertTrue(run())\n"
                "class Helper:\n    def test_fake(self):\n        assert True\n",
                encoding="utf-8",
            )
            self.assertEqual(evidence.script_test_declaration_problems(path, "Control.test_actual"), [])
            for name in ["Helper.test_fake", "Control.test_skipped", "Control.missing"]:
                self.assertTrue(evidence.script_test_declaration_problems(path, name))
            rows = evidence.python_test_declarations(path)
            self.assertEqual(rows[0]["assertion_nodes"], 1)
            self.assertFalse(rows[0]["discovery_verified"])
            path.write_text(path.read_text(encoding="utf-8") +
                "\nclass Control(unittest.TestCase):\n    def test_actual(self):\n        self.assertTrue(run())\n", encoding="utf-8")
            self.assertTrue(evidence.script_test_declaration_problems(path, "Control.test_actual"))

    def test_primary_review_rejects_stale_code_and_altered_citation_sections(self):

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = []
            for role, rel in [
                ("implementation", "method.rs"),
                ("assertion", "test.rs"),
            ]:
                path = root / rel
                path.write_text("pub fn run() -> u32 { 1 }\n", encoding="utf-8")
                artifact = {"role": role, "path": rel, "items": ["fn run"]}
                artifact["sha256"] = artifact_digest(root, artifact)[0]
                artifacts.append(artifact)
            record = {
                "feature_id": "control",
                "papers": [{"sections": ["reviewed section"]}],
            }
            record["method_review"] = {
                "status": "reviewed_with_limits",
                "record_sha256": provenance_links.method_review_digest(record),
                "artifacts": artifacts,
                **{
                    key: "synthetic integrity control"
                    for key in (
                        "scope",
                        "historical_exposure",
                        "redistribution",
                        "limitations",
                    )
                },
                **{
                    key: ["synthetic integrity control"]
                    for key in ("assumptions", "sources", "findings_resolved")
                },
            }
            self.assertEqual(provenance_links.method_review_problems(root, record), [])
            record["papers"][0]["sections"] = ["unreviewed section"]
            self.assertTrue(provenance_links.method_review_problems(root, record))
            record["papers"][0]["sections"] = ["reviewed section"]
            (root / "unrelated.rs").write_text("pub fn other() {}\n", encoding="utf-8")
            (root / "method.rs").write_text(
                "pub fn run() -> u32 { 1 }\npub fn extra() {}\n", encoding="utf-8"
            )
            self.assertEqual(provenance_links.method_review_problems(root, record), [])
            (root / "method.rs").write_text(
                "pub fn run() -> u32 { 2 }\n", encoding="utf-8"
            )
            self.assertTrue(provenance_links.method_review_problems(root, record))

    def test_non_algorithm_mapping_rejects_missing_targets_stale_digests_and_overreach(self):
        def digest(path):
            return artifact_digest(path.parent, {"path": path.name, "items": ["fn run"]})[0]

        def bound(role, path, root):
            return {"role": role, "path": path, "items": ["fn run"], "sha256": digest(root / path)}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "m.rs").write_text("pub fn run() {}\n", encoding="utf-8")
            (root / "t.rs").write_text("pub fn run() {}\n", encoding="utf-8")
            known = {"control", "other"}

            def build(kind="wrapper", **changes):
                record = {"feature_id": "control", "papers": [], "implementation_deviations": ["d"]}
                review = {
                    "status": "justified_non_algorithm",
                    "kind": kind,
                    "rationale": "synthetic control",
                    "no_independent_algorithm": "synthetic control",
                    "covered_by": ["other"],
                    "derivation": "synthetic control",
                    "artifacts": [
                        bound("implementation", "m.rs", root),
                        bound("assertion", "t.rs", root),
                    ],
                }
                review.update(changes)
                record["non_algorithm_review"] = review
                review["record_sha256"] = provenance_links.non_algorithm_digest(record)
                return record

            def problems(record):
                return provenance_links.non_algorithm_review_problems(root, record, known)

            self.assertEqual(problems(build()), [])
            self.assertEqual(problems(build("derivation")), [])
            # A record that carries no mapping is not a finding: absence is reported by the triage.
            self.assertEqual(problems({"feature_id": "control", "papers": []}), [])
            # Mapping to a record that does not exist, or to itself.
            self.assertTrue(problems(build(covered_by=["missing.record"])))
            self.assertTrue(problems(build(covered_by=["control"])))
            # A wrapper that names no covering record, an unknown kind, a missing rationale.
            self.assertTrue(problems(build(covered_by=[])))
            self.assertTrue(problems(build(kind="folklore")))
            self.assertTrue(problems(build(rationale="  ")))
            self.assertTrue(problems(build(no_independent_algorithm="")))
            # A derivation without its statement, or without an executing assertion.
            self.assertTrue(problems(build("derivation", derivation="")))
            record = build("unsupported_variant")
            record["non_algorithm_review"]["artifacts"].pop()
            record["non_algorithm_review"]["record_sha256"] = provenance_links.non_algorithm_digest(record)
            self.assertTrue(problems(record))
            # Mapping to a module that does not exist.
            record = build()
            record["non_algorithm_review"]["artifacts"][0]["path"] = "gone.rs"
            self.assertTrue(problems(record))
            # No mapped implementation at all.
            self.assertTrue(problems(build(artifacts=[])))
            # A record that lists a paper is for method_review, not for this mapping.
            record = build()
            record["papers"] = [{"title": "t", "sections": ["s"]}]
            self.assertTrue(problems(record))
            # Edited record text stales the mapping.
            record = build()
            record["implementation_deviations"] = ["edited"]
            self.assertTrue(problems(record))
            # Inline tests are checked, not trusted.
            self.assertTrue(problems(build("derivation", inline_tests=True, artifacts=[
                bound("implementation", "m.rs", root)])))
            # Changed mapped implementation stales the digest.
            record = build()
            (root / "m.rs").write_text("pub fn other() {}\npub fn run() {}\n", encoding="utf-8")
            self.assertEqual(problems(record), [])
            (root / "m.rs").write_text("pub fn run() { let _ = 1; }\n", encoding="utf-8")
            self.assertTrue(problems(record))

    def test_software_fixture_cannot_be_raised_to_known_truth_by_an_origin_tag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "expected.json"
            path.write_text(
                json.dumps(
                    {
                        "evidence_roles": ["software"],
                        "oracle": {"kind": "external_package"},
                    }
                ),
                encoding="utf-8",
            )
            row = {
                "evidence_kind": "frozen_external_oracle",
                "known_truth_fixture": "expected.json",
            }
            self.assertIn("software-only", evidence.fixture_kind_problems(root, row)[0])
            path.write_text(json.dumps({"evidence_roles": None}), encoding="utf-8")
            self.assertTrue(evidence.fixture_kind_problems(root, row))

    def test_unclassified_fixture_is_reported_and_software_declarations_need_a_live_assertion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "test_live.py").write_text(
                "def test_live():\n    assert 1 == 1\n", encoding="utf-8"
            )
            path = root / "expected.json"
            declared = {
                "evidence_roles": ["software"],
                "evidence_kind": "regression_pin",
                "evidence_source": "test_live.py::test_live",
                "evidence_proposition": "A declared proposition.",
                "limitations": "A declared limit.",
            }

            def gaps(document):
                path.write_text(json.dumps(document), encoding="utf-8")
                return audit.fixture_report(root, path)["gaps"]

            self.assertIn("oracle_origin_unrecorded", gaps({"tolerance": 1.0}))
            self.assertEqual(gaps(declared), [])
            self.assertEqual(
                gaps({**declared, "evidence_roles": ["software", "statistical_smoke"]}), []
            )
            self.assertIn(
                "software_fixture_missing_exact_assertion",
                gaps({**declared, "evidence_source": "test_live.py"}),
            )
            self.assertTrue(
                gaps({**declared, "evidence_source": "test_live.py::test_removed"})
            )
            (root / "test_live.py").write_text(
                "import pytest\n@pytest.mark.skip\ndef test_live():\n    assert 1 == 1\n",
                encoding="utf-8",
            )
            self.assertTrue(gaps(declared))
            (root / "test_live.py").write_text(
                "def test_live():\n    assert 1 == 1\n", encoding="utf-8"
            )
            for field in ("evidence_proposition", "limitations"):
                self.assertIn(
                    f"software_fixture_missing_{field}", gaps({**declared, field: " "})
                )
            self.assertIn(
                "invalid_fixture_evidence_roles",
                gaps({**declared, "evidence_roles": ["software", "verified"]}),
            )
            # A verification role is not a software-only declaration, so it needs an origin.
            self.assertIn(
                "oracle_origin_unrecorded",
                gaps({**declared, "evidence_roles": ["software", "verification"]}),
            )

    def test_known_truth_claim_must_cite_a_test_that_names_its_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "tests").mkdir()
            test = root / "tests" / "it.rs"
            claim = {
                "evidence_kind": "internal_known_truth",
                "evidence_test": "tests/it.rs",
                "known_truth_fixture": "assurance/verification/conformance/area/case",
            }
            test.write_text("#[test]\nfn other() {}\n", encoding="utf-8")
            self.assertEqual(
                audit.fixture_load_problems(root, claim),
                ["known_truth_fixture_not_named_by_cited_test"],
            )
            test.write_text('const F: &str = "assurance/verification/conformance/area/case/expected.json";\n', encoding="utf-8")
            self.assertEqual(audit.fixture_load_problems(root, claim), [])
            (root / "tests" / "common").mkdir()
            test.write_text("#[test]\nfn other() {}\n", encoding="utf-8")
            (root / "tests" / "common" / "load.rs").write_text('fn f() { fixture_dir("assurance/verification/conformance/area/case"); }\n', encoding="utf-8")
            self.assertEqual(audit.fixture_load_problems(root, claim), ["known_truth_fixture_not_named_by_cited_test"])
            test.write_text('const F: &str = "assurance/verification/conformance/area/case_extra/expected.json";\n', encoding="utf-8")
            self.assertEqual(audit.fixture_load_problems(root, claim), ["known_truth_fixture_not_named_by_cited_test"])
            test.write_text('const F: &str = "prefixconformance/area/case/expected.json";\n', encoding="utf-8")
            self.assertEqual(audit.fixture_load_problems(root, claim), ["known_truth_fixture_not_named_by_cited_test"])
            nested = root / "tests" / "it"
            nested.mkdir()
            (nested / "test.rs").write_text('const F: &str = "assurance/verification/conformance/area/case/expected.json";\n', encoding="utf-8")
            self.assertEqual(audit.fixture_load_problems(root, claim), [])
            self.assertEqual(
                audit.fixture_load_problems(root, {**claim, "evidence_kind": "regression_pin"}), []
            )

    def test_reviews_that_contradict_their_independence_claim_are_rejected(self):

        def build(root, generator_source, generator_path="reference.py", kind="closed_form",
                  assertion_path="test_truth.py"):
            artifacts = []
            for role, rel, text in (
                ("generator", generator_path, generator_source),
                ("environment_lock", "reference.py.lock", "v = 1\n"),
                ("assertion_source", assertion_path, "def test_t():\n    assert 1\n"),
            ):
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    target.write_text(text, encoding="utf-8")
                artifact = {"role": role, "path": rel}
                if role == "assertion_source":
                    artifact["items"] = ["fn test_t"]
                artifact["sha256"] = artifact_digest(root, artifact)[0] or ""
                artifacts.append(artifact)
            review = {
                key: "reviewed scope, with explicit limits"
                for key in ("scope", "independence_basis", "historical_exposure", "redistribution", "limitations")
            }
            return {"kind": kind, "reference_review": {**review, "artifacts": artifacts}}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(reference_review_problems(root, build(root, "import numpy\n")), [])
        for name, source, kwargs, expected in (
            ("imports product", "import antecedent\n", {}, "depends on product code"),
            ("invokes cargo", "import subprocess\nsubprocess.run('cargo test', shell=True)\n", {}, "depends on product code"),
            ("regression pin", "import numpy\n", {"kind": "regression_pin"}, "regression_pin"),
            ("product source", "fn main() {}\n", {"generator_path": "crates/antecedent-stats/src/lib.rs"}, "product source"),
            ("test as generator", "import numpy\n", {"generator_path": "test_truth.py"}, "also the asserting test"),
        ):
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                problems = reference_review_problems(root, build(root, source, **kwargs))
                self.assertTrue(any(expected in p for p in problems), problems)

    def test_review_must_bind_the_generator_and_lock_the_oracle_declares(self):

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = []
            for role, rel in (
                ("generator", "other_reference.py"),
                ("environment_lock", "other_reference.py.lock"),
                ("assertion_source", "test_truth.py"),
            ):
                (root / rel).write_text("def test_truth():\n    assert 1\n", encoding="utf-8")
                artifact = {"role": role, "path": rel}
                if role == "assertion_source":
                    artifact["items"] = ["fn test_truth"]
                artifact["sha256"] = artifact_digest(root, artifact)[0]
                artifacts.append(artifact)
            oracle = {
                "kind": "closed_form",
                "generator": "reference.py",
                "environment_lock": "reference.py.lock",
                "reference_review": {
                    **{
                        key: "reviewed scope, with explicit limits"
                        for key in ("scope", "independence_basis", "historical_exposure", "redistribution", "limitations")
                    },
                    "artifacts": artifacts,
                },
            }
            problems = reference_review_problems(root, oracle)
            self.assertTrue(any("declared generator" in p for p in problems), problems)
            self.assertTrue(any("declared environment_lock" in p for p in problems), problems)
            oracle["generator"] = "other_reference.py"
            oracle["environment_lock"] = "other_reference.py.lock"
            self.assertEqual(reference_review_problems(root, oracle), [])

    def test_software_only_claim_must_state_its_limits(self):
        claim = {"roles": ["software"], "evidence_kind": "implementation_exists"}
        self.assertEqual(
            audit.software_claim_problems(claim), ["software_claim_missing_limitations"]
        )
        self.assertTrue(audit.software_claim_problems({**claim, "limitations": "  "}))
        self.assertFalse(audit.software_claim_problems({**claim, "limitations": "Smoke only."}))
        self.assertFalse(
            audit.software_claim_problems({"roles": ["software", "verification"], "evidence_kind": "internal_known_truth"})
        )

    def test_every_consumer_shares_one_software_only_predicate(self):
        self.assertTrue(software_only_roles(["software"]))
        self.assertTrue(software_only_roles(["software", "statistical_smoke"]))
        for roles in (None, [], ["verification"], ["software", "verification"], ["process"]):
            self.assertFalse(software_only_roles(roles))

    def test_known_truth_claim_cannot_rest_on_a_software_only_fixture(self):
        for roles in (["software"], ["software", "statistical_smoke"]):
            for kind in ("internal_known_truth", "frozen_external_oracle", "behavioral_parity"):
                self.assertTrue(
                    audit.software_fixture_claim_problems(
                        {"evidence_kind": kind}, {"evidence_roles": roles}
                    )
                )
        self.assertFalse(
            audit.software_fixture_claim_problems(
                {"evidence_kind": "regression_pin"}, {"evidence_roles": ["software"]}
            )
        )
        self.assertFalse(
            audit.software_fixture_claim_problems(
                {"evidence_kind": "internal_known_truth"},
                {"evidence_roles": ["software", "verification"]},
            )
        )

    def test_altered_tolerance_or_false_independence_invalidates_a_retained_review(self):

        from evidence_kinds import fixture_payload_digest, fixture_review_problems

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = []
            for role, rel in (
                ("generator", "reference.py"),
                ("environment_lock", "reference.py.lock"),
                ("assertion_source", "test_truth.py"),
            ):
                (root / rel).write_text("def test_truth():\n    assert 1\n", encoding="utf-8")
                artifact = {"role": role, "path": rel}
                if role == "assertion_source":
                    artifact["items"] = ["fn test_truth"]
                artifact["sha256"] = artifact_digest(root, artifact)[0]
                artifacts.append(artifact)
            review = {
                key: "reviewed scope, with explicit limits"
                for key in (
                    "scope",
                    "independence_basis",
                    "historical_exposure",
                    "redistribution",
                    "limitations",
                )
            }
            review["artifacts"] = artifacts
            document = {
                "oracle": {"kind": "external_package", "reference_review": review},
                "tolerance": {"absolute": 1e-9},
            }
            review["fixture_payload_sha256"] = fixture_payload_digest(document)
            self.assertEqual(fixture_review_problems(root, document), [])
            loosened = {**document, "tolerance": {"absolute": 1e-3}}
            self.assertTrue(fixture_review_problems(root, loosened))
            # Re-declaring the origin cannot reuse a review recorded for another origin.
            relabelled = {
                **document,
                "oracle": {**document["oracle"], "kind": "closed_form"},
            }
            self.assertTrue(fixture_review_problems(root, relabelled))
            # A review that states no independence basis is not a review.
            blank = {**review, "independence_basis": " "}
            self.assertTrue(
                fixture_review_problems(
                    root, {"oracle": {"reference_review": blank}, "tolerance": 0}
                )
            )

    def test_retained_review_rejects_removed_assertions_and_changed_helpers(self):

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifacts = []
            for role, rel, source in [
                ("generator", "reference.py", "import numpy\n"),
                (
                    "comparison_helper",
                    "compare.py",
                    "def compare(x,y): return x == y\n",
                ),
                ("environment_lock", "reference.py.lock", "version = 1\n"),
                ("input_fixture", "data.csv", "x,y\n1,2\n"),
                (
                    "assertion_source",
                    "test_truth.py",
                    "def test_truth():\n    assert actual() == 2\n",
                ),
            ]:
                path = root / rel
                path.write_text(source, encoding="utf-8")
                artifact = {"role": role, "path": rel}
                if role == "assertion_source":
                    artifact["items"] = ["fn test_truth"]
                artifact["sha256"] = artifact_digest(root, artifact)[0]
                artifacts.append(artifact)
            review = {
                key: "reviewed scope, with explicit limits"
                for key in (
                    "scope",
                    "independence_basis",
                    "historical_exposure",
                    "redistribution",
                    "limitations",
                )
            }
            oracle = {"reference_review": {**review, "artifacts": artifacts}}
            self.assertEqual(reference_review_problems(root, oracle), [])
            from evidence_kinds import fixture_payload_digest, fixture_review_problems

            document = {"oracle": oracle, "expected": 2.0}
            oracle["reference_review"]["fixture_payload_sha256"] = (
                fixture_payload_digest(document)
            )
            self.assertEqual(fixture_review_problems(root, document), [])
            self.assertTrue(
                fixture_review_problems(root, {**document, "expected": 3.0})
            )
            for rel in ["test_truth.py", "compare.py", "data.csv"]:
                path = root / rel
                original = path.read_text(encoding="utf-8")
                path.write_text("# removed or changed\n", encoding="utf-8")
                self.assertTrue(reference_review_problems(root, oracle))
                path.write_text(original, encoding="utf-8")
            (root / "data.csv").unlink()
            self.assertIn(
                "reference_review missing artifact: data.csv",
                reference_review_problems(root, oracle),
            )
            oracle["reference_review"]["artifacts"] = []
            self.assertTrue(reference_review_problems(root, oracle))

    def test_mixed_fixture_cannot_relabel_regression_fields_as_independent_truth(self):
        mixed = {"kind": "external_package", "independent_fields": ["basis"]}
        self.assertTrue(kind_problems("frozen_external_oracle", mixed))
        self.assertTrue(
            kind_problems("frozen_external_oracle", mixed, fields=["fitted"])
        )
        self.assertEqual(
            kind_problems("frozen_external_oracle", mixed, fields=["basis"]), []
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "expected.json"
            path.write_text(json.dumps({"oracle": mixed}), encoding="utf-8")
            row = {
                "known_truth_fixture": "expected.json",
                "evidence_kind": "frozen_external_oracle",
                "evidence_fields": ["fitted"],
            }
            self.assertTrue(evidence.fixture_kind_problems(root, row))
            row["evidence_fields"] = ["basis"]
            self.assertEqual(evidence.fixture_kind_problems(root, row), [])
            row["known_truth_fixture"] = "missing.json"
            self.assertTrue(evidence.fixture_kind_problems(root, row))

    def test_external_comparison_requires_each_named_case_and_rejects_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "result.xml"
            self.assertTrue(comparator.result_problems(report, {"truth"}))
            for contents, must_fail in (
                ('<testsuite><testcase name="truth"/></testsuite>', False),
                (
                    '<testsuite><testcase name="truth"><skipped/></testcase></testsuite>',
                    True,
                ),
                ('<testsuite><testcase name="other"/></testsuite>', True),
                ("<testsuite/>", True),
            ):
                report.write_text(contents, encoding="utf-8")
                problems = comparator.result_problems(report, {"truth"})
                self.assertEqual(bool(problems), must_fail)

    def test_inline_truth_is_bound_to_its_assertion_and_smoke_does_not_become_conformance(
        self,
    ):
        row = {
            "evidence_test": "test.rs",
            "evidence_assertion": "truth",
            "known_truth_reference": {
                "kind": "closed_form",
                "source": "test.rs::truth",
                "proposition": "effect=2",
                "tolerance": "absolute 1e-9",
                "limitations": "fixed linear model",
            },
        }
        self.assertEqual(inline_reference_problems(row), [])
        row["known_truth_reference"]["source"] = "other.rs::unrelated"
        self.assertTrue(inline_reference_problems(row))
        row["known_truth_reference"]["kind"] = "regression_pin"
        self.assertTrue(inline_reference_problems(row))
        self.assertEqual(
            evidence_roles("internal_known_truth", "statistical_smoke"),
            ["software", "statistical_smoke"],
        )

    def test_external_claim_cannot_use_enumeration_or_a_regression_pin(self):
        for kind in ("frozen_external_oracle", "behavioral_parity"):
            for origin in ("enumeration", "regression_pin", "closed_form"):
                self.assertTrue(kind_problems(kind, {"kind": origin}))
            self.assertEqual(kind_problems(kind, {"kind": "external_package"}), [])

    def test_consistency_does_not_acquire_a_verification_role(self):
        for kind in ("internal_cross_check", "regression_pin", "implementation_exists"):
            self.assertEqual(evidence_roles(kind), ["software"])
        self.assertEqual(
            evidence_roles("internal_known_truth"), ["software", "verification"]
        )
        self.assertTrue(kind_problems("invented", None))
        self.assertTrue(
            kind_problems("internal_known_truth", {"kind": "regression_pin"})
        )
        mixed = {"kind": "regression_pin", "independent_inferences": ["Frequentist"]}
        self.assertEqual(
            kind_problems("internal_known_truth", mixed, "Frequentist"), []
        )
        self.assertTrue(kind_problems("internal_known_truth", mixed, "Bayesian"))

    def test_empty_selection_fails_and_duplicate_assertions_execute_once(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            audit.verification_rows([])
        row = {
            "key": "one",
            "roles": ["verification"],
            "evidence_test": "crates/c/tests/truth.rs",
            "evidence_assertion": "truth",
        }
        selected = audit.verification_rows([row, {**row, "key": "two"}])
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["evidence_assertion"], "truth")
        with self.assertRaisesRegex(ValueError, "empty"):
            audit.verification_rows(
                [{**row, "evidence_activity": "measurement_acceptance"}]
            )
        # The verification engine is Rust: a claim citing a Python test is refused.
        with self.assertRaisesRegex(ValueError, "Rust test"):
            audit.verification_rows([{**row, "evidence_test": "python/tests/test_x.py"}])

    def test_claim_reader_classifies_calibration_for_every_report_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assurance/verification").mkdir(parents=True)
            (root / "engineering").mkdir()
            (root / "engineering/test_registry.toml").write_text("test = []\n", encoding="utf-8")
            (root / "python/tests").mkdir(parents=True)
            (root / "assurance/verification/example.toml").write_text(
                '[[claim]]\nevidence_kind = "internal_known_truth"\n'
                'evidence_test = "python/tests/test_example.py"\n'
                'evidence_assertion = "test_acceptance"\n', encoding="utf-8"
            )
            (root / "python/tests/test_example.py").write_text(
                'import pytest\n@pytest.mark.requires_measurement\n'
                'def test_acceptance():\n    assert measured() == expected\n',
                encoding="utf-8",
            )
            row, = audit.claim_rows(root)
            self.assertEqual(row["evidence_activity"], "measurement_acceptance")
            self.assertEqual(row["roles"], ["software", "verification"])
            with self.assertRaisesRegex(ValueError, "empty"):
                audit.verification_rows([row])

    def test_calibration_marker_is_explicit_and_never_a_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_activity.py"
            path.write_text(
                "import pytest\n"
                "# @pytest.mark.requires_measurement\n"
                "def test_ordinary():\n    assert 1 == 1\n"
                "@pytest.mark.requires_measurement\n"
                "def test_measured():\n    assert 1 == 1\n",
                encoding="utf-8",
            )
            marks = evidence.python_test_markers(path)
            self.assertNotIn("requires_measurement", marks["test_ordinary"])
            self.assertIn("requires_measurement", marks["test_measured"])
            self.assertEqual(evidence.static_python_test(path, "test_measured"), [])
        runner = (Path(__file__).parents[1] / "scripts/test.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn("python_engineering_selection --durations=30", runner)
        self.assertNotIn("pytest.skip", runner)

    def test_default_nextest_filter_is_the_generated_engineering_filter(self):
        root = Path(__file__).parents[1]
        selection = subprocess.check_output(
            [sys.executable, str(root / "scripts/evidence_audit.py"), "rust-engineering-filter"],
            cwd=root,
            text=True,
        ).strip()
        config = tomllib.loads((root / ".config/nextest.toml").read_text(encoding="utf-8"))
        actual = " ".join(config["profile"]["default"]["default-filter"].split())
        self.assertEqual(actual, selection)
        self.assertIsNone(audit.engineering_filter_drift(root))
        self.assertEqual(
            subprocess.run(
                [sys.executable, str(root / "scripts/evidence_audit.py"), "rust-engineering-filter", "--check"],
                cwd=root,
            ).returncode,
            0,
        )
        runner = (root / "scripts/test.sh").read_text(encoding="utf-8")
        self.assertNotIn("rust-software-exclusion-filter", runner)

    def test_source_declared_assay_is_excluded_from_engineering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            suite = root / "crates/fixture/tests/source_assay.rs"
            suite.parent.mkdir(parents=True)
            suite.write_text(
                '#[doc = "antecedent-measurement-group 1 once"]\n'
                '#[test]\nfn registered_here() { assert_eq!(1, 1); }\n', encoding="utf-8",
            )
            suite.parents[1].joinpath("Cargo.toml").write_text(
                '[package]\nname = "fixture"\nversion = "0.1.0"\n'
                '[[test]]\nname = "source_assay"\n', encoding="utf-8",
            )
            (root / "engineering").mkdir()
            (root / "engineering/test_registry.toml").write_text("test = []\n", encoding="utf-8")
            self.assertEqual(
                audit.grouped_selection(audit.calibration_rows(root)),
                ["(package(=fixture) and binary(=source_assay) and test(=registered_here))"],
            )

    def test_engineering_filter_excludes_exactly_the_verification_and_calibration_tests(self):
        rows = [
            {"crate": "p", "cargo_target": "lib", "libtest_name": "m::a"},
            {"crate": "p", "cargo_target": "lib", "libtest_name": "m::b"},
            {"crate": "p", "cargo_target": "suite_01", "libtest_name": "f::c"},
        ]
        self.assertEqual(
            audit.grouped_selection(rows),
            [
                "(package(=p) and kind(lib) and test(/^(?:m::a|m::b)$/))",
                "(package(=p) and binary(=suite_01) and test(=f::c))",
            ],
        )
        root = Path(__file__).parents[1]
        engineering = audit.engineering_filter(root)
        measurement = {r["libtest_name"] for r in audit.calibration_rows(root)}
        verification = {r["libtest_name"] for r in audit.verification_rust_rows(root)}
        self.assertTrue(measurement and verification)
        self.assertFalse(measurement & verification)
        for name in sorted(measurement | verification)[:25]:
            self.assertIn(name, engineering)

    def _registry_root(self, tmp: str, registry: str) -> Path:
        root = Path(tmp)
        crate = root / "crates/p"
        (crate / "src").mkdir(parents=True)
        (root / "parity").mkdir()
        (root / "engineering").mkdir()
        (root / "assurance/verification/conformance/fx").mkdir(parents=True)
        (root / "assurance/verification/conformance/fx/expected.json").write_text("{}", encoding="utf-8")
        (crate / "Cargo.toml").write_text(
            '[package]\nname="p"\nversion="0.1.0"\nautotests=false\n', encoding="utf-8")
        (crate / "src/lib.rs").write_text(
            "#[cfg(test)] mod tests {\n"
            "#[test] fn cal() { assert_eq!(a(), 1); }\n"
            "#[test] fn slow_truth() { assert_eq!(b(), 2); }\n"
            "#[test] fn plain() { assert_eq!(c(), 3); }\n}\n", encoding="utf-8")
        (root / "engineering/test_registry.toml").write_text(
            '[[test]]\npath="crates/p/src/lib.rs"\ncrate="p"\ncargo_target="lib"\n'
            'calibration_acceptance_assertions=["cal"]\n', encoding="utf-8")
        (root / "assurance/verification/generated").mkdir(parents=True)
        (root / audit.VERIFICATION_TESTS).write_text(registry, encoding="utf-8")
        return root

    ROW = ('[[test]]\nevidence_test="crates/p/src/lib.rs"\nevidence_assertion="{name}"\n'
           'basis=["declares"]\nfixtures=["assurance/verification/conformance/fx"]\nwhy="checks b"\n')

    def test_registry_row_is_a_verification_row_excluded_from_the_engineering_filter(self):
        # The fixture repository has no support registries, so the support rule cites nothing.
        with tempfile.TemporaryDirectory() as tmp, patch("gate_support.cited_checks", return_value=[]):
            root = self._registry_root(tmp, self.ROW.format(name="slow_truth"))
            rows = audit.verification_rows(audit.claim_rows(root), audit.registered_verification_tests(root))
            self.assertEqual([(r["evidence_assertion"], r["roles"], r["fixtures"]) for r in rows],
                             [("slow_truth", ["verification"], ["assurance/verification/conformance/fx"])])
            self.assertEqual([r["libtest_name"] for r in audit.verification_rust_rows(root)], ["tests::slow_truth"])
            engineering = audit.engineering_filter(root)
            self.assertIn("tests::slow_truth", engineering)
            self.assertIn("tests::cal", engineering)
            self.assertNotIn("tests::plain", engineering)
            # A citing claim and the derived set name one assertion: it is one row.
            claim = {"key": "c", "roles": ["verification"], "evidence_test": "crates/p/src/lib.rs",
                     "evidence_assertion": "slow_truth", "known_truth_fixture": "assurance/verification/conformance/other"}
            merged, = audit.verification_rows([claim], audit.registered_verification_tests(root))
            self.assertEqual(merged["fixtures"], ["assurance/verification/conformance/fx", "assurance/verification/conformance/other"])

    def test_a_verification_test_in_the_engineering_lane_fails_the_filter(self):
        rows = [
            {"evidence_test": "crates/p/tests/a_engineering.rs", "evidence_assertion": "x",
             "crate": "p", "cargo_target": "suite_engineering_01", "libtest_name": "a_engineering::x"},
            {"evidence_test": "crates/p/tests/b.rs", "evidence_assertion": "y",
             "crate": "p", "cargo_target": "suite_engineering_02", "libtest_name": "b::y"},
            {"crate": "p", "cargo_target": "c_engineering", "libtest_name": "z"},
            {"evidence_test": "crates/p/tests/d.rs", "evidence_assertion": "w",
             "crate": "p", "cargo_target": "suite_01", "libtest_name": "d::w"},
            {"evidence_test": "crates/p/src/lib.rs", "evidence_assertion": "v",
             "crate": "p", "cargo_target": "lib", "libtest_name": "tests::v"},
        ]
        problems = audit.engineering_lane_verification_problems(rows)
        self.assertEqual(len(problems), 3)
        self.assertTrue(all("engineering lane" in p for p in problems))
        self.assertFalse(any("d.rs" in p or "lib.rs" in p for p in problems))
        with (
            patch.object(audit, "calibration_rows", return_value=[{"crate": "p", "cargo_target": "m", "libtest_name": "m"}]),
            patch.object(audit, "verification_rust_rows", return_value=rows[:1]),
            patch.object(audit, "recorded_verification_rows", return_value=[]),
            self.assertRaisesRegex(ValueError, "engineering lane"),
        ):
            audit.engineering_filter_lines(Path("."))

    def test_binding_assertions_cannot_enter_the_verification_inventory(self):
        import verification_records

        direct = {"id": "direct-assay", "evidence_test": "python/tests/test_producer.py",
                  "evidence_assertion": "test_exact", "roles": ["verification"],
                  "fixtures": ["assurance/verification/conformance/fx"], "direct_units": ["direct.producer"]}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("gate_support.cited_checks", return_value=[]),
        ):
            root = self._registry_root(tmp, self.ROW.format(name="slow_truth"))
            rows = audit.all_verification_rows(root)
            self.assertEqual(verification_records.all_verification_rows(root), rows)
            self.assertFalse(any(r.get("direct_units") for r in rows))
            with self.assertRaisesRegex(ValueError, "Rust test"):
                audit.verification_rows([], [direct])
            self.assertEqual([r["libtest_name"] for r in audit.verification_rust_rows(root)],
                             ["tests::slow_truth"])

    def test_derived_row_with_a_missing_assertion_fixture_or_basis_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = (self.ROW.format(name="removed")
                   + self.ROW.format(name="slow_truth").replace("assurance/verification/conformance/fx", "assurance/verification/conformance/gone")
                   + self.ROW.format(name="plain").replace('"declares"', '"vibes"'))
            root = self._registry_root(tmp, bad)
            problems = "\n".join(audit.scientific_test_problems(root))
            self.assertIn("removed", problems)
            self.assertIn("no fn removed", problems)
            self.assertIn("fixture assurance/verification/conformance/gone does not exist", problems)
            self.assertIn("basis must name", problems)
            self.assertEqual(audit.build_report(root)["verification_test_registry_findings"],
                             audit.scientific_test_problems(root))
            with self.assertRaisesRegex(ValueError, "invalid derived verification tests"):
                audit.registered_verification_tests(root)

    def test_measurement_simulations_are_distinct_and_explicitly_selectable(self):
        root = Path(__file__).parents[1]
        simulations = evidence.registered_measurement_simulations(root)
        acceptance = evidence.registered_measurement_acceptance(root)
        self.assertTrue(simulations)
        self.assertFalse({(r["evidence_test"], r["evidence_assertion"]) for r in simulations}
                         & {(r["evidence_test"], r["evidence_assertion"]) for r in acceptance})
        selected = subprocess.check_output(
            [sys.executable, str(root / "scripts/evidence_audit.py"), "rust-measurement-simulation-filter"],
            cwd=root, text=True,
        ).strip()
        self.assertEqual(selected, evidence.nextest_selection(simulations))
        rows = [
            {"key": "sim", "roles": ["verification"], "evidence_test": "sim.rs",
             "evidence_assertion": "simulation", "measurement_simulation": True},
            {"key": "reference", "roles": ["verification"], "evidence_test": "reference.rs",
             "evidence_assertion": "reference"},
        ]
        with self.assertRaisesRegex(ValueError, "verification evidence incomplete"):
            audit.verification_rows(rows)
        runner = (root / "scripts/test.sh").read_text(encoding="utf-8")
        self.assertIn('"$ROOT/scripts/evidence_audit.py" rust-measurement-filter', runner)

    def test_python_engineering_selection_preserves_a_caller_marker(self):
        runner = (Path(__file__).parents[1] / "scripts/test.sh").read_text(encoding="utf-8")
        start = runner.index("python_engineering_selection() {")
        end = runner.index("\n\ncase \"$suite\" in", start)
        helpers = runner[start:end]
        command = helpers + '\npython_tests() { printf "%s\\n" "$@"; }\n'
        command += "python_engineering_tests -m 'slow or integration' tests/test_example.py\n"
        args = subprocess.check_output(["bash", "-c", command], text=True).splitlines()
        self.assertEqual(
            args,
            ["tests/test_example.py", "-m",
             "(slow or integration) and not verification and not requires_measurement and not measurement_simulation"],
        )

    def test_pytest_defaults_to_the_software_lane(self):
        root = Path(__file__).parents[1]
        config = tomllib.loads((root / "python/pyproject.toml").read_text(encoding="utf-8"))
        addopts = config["tool"]["pytest"]["ini_options"]["addopts"]
        for excluded in ("verification", "requires_measurement", "measurement_simulation"):
            self.assertIn(f"not {excluded}", addopts)
            self.assertIn(excluded, [m.split(":")[0] for m in config["tool"]["pytest"]["ini_options"]["markers"]])
        workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        self.assertEqual(
            workflow.count("-m 'not verification and not requires_measurement and not measurement_simulation'"),
            2,
        )

    def test_generator_presence_requires_an_explicit_retained_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture = root / "assurance/verification/conformance/demo/truth"
            fixture.mkdir(parents=True)
            (fixture / "reference.py").write_text(
                "# a nearby file proves nothing\n", encoding="utf-8"
            )
            path = fixture / "expected.json"
            doc = {
                "oracle": {"kind": "external_package"},
                "reference": {
                    "command": "python /tmp/deleted.py",
                    "generator_retained": False,
                },
            }
            path.write_text(json.dumps(doc), encoding="utf-8")
            result = audit.fixture_report(root, path)
            self.assertIn("external_generator_not_retained", result["gaps"])
            self.assertIn("historical_generator_deleted", result["gaps"])
            self.assertEqual(result["generators"], {})
            doc["reference"] = {"command": "python assurance/verification/conformance/demo/truth/reference.py"}
            path.write_text(json.dumps(doc), encoding="utf-8")
            result = audit.fixture_report(root, path)
            self.assertEqual(result["gaps"], [])
            self.assertEqual(len(result["generators"]), 1)
            self.assertNotEqual(result["independence_review"], "verified")


class ReferenceComparison(unittest.TestCase):
    def test_small_roundoff_passes_but_numpy_default_tolerance_drift_fails(self):
        self.assertTrue(values_close([2.0], [2.0 + 1e-12], rtol=1e-9, atol=0))
        self.assertFalse(values_close([2.0], [2.0 + 1e-6], rtol=1e-9, atol=0))

    def test_metadata_shapes_and_nonfinite_truth_cannot_pass(self):
        for left, right in (
            (True, 1),
            ({"n": 100000}, {"n": 100001}),
            ([1.0], [1.0, 2.0]),
            ({"a": 1}, {"b": 1}),
            (float("nan"), float("nan")),
            (float("inf"), float("inf")),
        ):
            self.assertFalse(values_close(left, right, rtol=1e-3, atol=1e-3))
        for tolerance in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                values_close(1, 1, rtol=tolerance, atol=0)

    def test_actual_generators_reject_perturbed_expectations(self):
        root = Path(__file__).resolve().parents[1]
        for name in ("rd_sharp", "path_specific_edge_gformula"):
            path = root / "assurance/verification/conformance/estimate" / name / "reference.py"
            tree = ast.parse(path.read_text(encoding="utf-8"))
            function = next(
                n
                for n in tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "values_close"
            )
            # Load the actual comparison function without importing numerical
            # dependencies or recomputing fixture truth in this gate self-test.
            namespace = {"compare_values": values_close}
            exec(  # noqa: S102
                compile(
                    ast.Module(body=[function], type_ignores=[]), str(path), "exec"
                ),
                namespace,
            )
            compare = namespace["values_close"]
            self.assertTrue(compare({"truth": 2.0}, {"truth": 2.0 + 1e-12}))
            self.assertFalse(compare({"truth": 2.0}, {"truth": 2.0 + 1e-6}))


class NativeBuildIdentity(unittest.TestCase):
    def test_other_interpreter_abi_caches_do_not_replace_the_current_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "python/antecedent"
            package.mkdir(parents=True)
            current = package / ("_native" + importlib.machinery.EXTENSION_SUFFIXES[0])
            current.write_bytes(b"current ABI")
            (package / "_native.cpython-000-unused.so").write_bytes(b"other ABI")
            self.assertEqual(native.extension(root), current)
            native.begin_build(root)
            native.finish_build(root)
            native.check(root)

    def test_sources_changed_during_a_build_cannot_receive_a_fresh_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "python/antecedent"
            package.mkdir(parents=True)
            (
                package / ("_native" + importlib.machinery.EXTENSION_SUFFIXES[0])
            ).write_bytes(b"new build")
            source = root / "Cargo.toml"
            source.write_text("before build", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "snapshot missing"):
                native.finish_build(root)
            native.begin_build(root)
            source.write_text("edited during build", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed during"):
                native.finish_build(root)
            self.assertFalse((root / native.STAMP).exists())
            native.begin_build(root)
            native.finish_build(root)
            native.check(root)

    def test_dirty_sources_binary_replacement_and_removed_inputs_fail_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "python/antecedent"
            package.mkdir(parents=True)
            binary = package / ("_native" + importlib.machinery.EXTENSION_SUFFIXES[0])
            binary.write_bytes(b"binary one")
            source = root / "crates/demo/src/lib.rs"
            source.parent.mkdir(parents=True)
            source.write_text("fn original() {}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing"):
                native.check(root)
            native.begin_build(root)
            native.finish_build(root)
            native.check(root)
            source.write_text("fn changed() {}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "stale"):
                native.check(root)

            source.write_text("fn original() {}", encoding="utf-8")
            native.check(root)
            binary.write_bytes(b"binary two")
            with self.assertRaisesRegex(ValueError, "stale"):
                native.check(root)
            binary.write_bytes(b"binary one")
            source.unlink()
            with self.assertRaisesRegex(ValueError, "stale"):
                native.check(root)

    def test_a_removed_or_foreign_extension_fails_even_with_a_fresh_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root / "python/antecedent"
            package.mkdir(parents=True)
            binary = package / ("_native" + importlib.machinery.EXTENSION_SUFFIXES[0])
            binary.write_bytes(b"binary one")
            (root / "Cargo.toml").write_text("input", encoding="utf-8")
            native.begin_build(root)
            native.finish_build(root)
            native.check(root)
            # The stamp is fresh but the extension for this interpreter is gone.
            binary.unlink()
            with self.assertRaisesRegex(ValueError, "no native extension matches"):
                native.check(root)
            # An extension built for another interpreter ABI is not a substitute.
            (package / "_native.cpython-000-unused.so").write_bytes(b"other ABI")
            with self.assertRaisesRegex(ValueError, "no native extension matches"):
                native.check(root)


class PythonSkipGuard(unittest.TestCase):
    def run_session(self, tests: str, *args: str) -> subprocess.CompletedProcess:
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "conftest.py").write_text(
                (repo / "python/tests/conftest.py").read_text(encoding="utf-8"), encoding="utf-8"
            )
            (root / "_repo_text.py").write_text(f"from pathlib import Path\nREPO_ROOT = Path({str(repo)!r})\n", encoding="utf-8")
            (root / "test_session.py").write_text(tests, encoding="utf-8")
            return subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args],
                cwd=root, capture_output=True, text=True, check=False,
            )

    def test_a_session_that_mostly_skips_or_selects_nothing_fails(self):
        def session(skipped: int) -> str:
            lines = ["import pytest"]
            for i in range(30):
                action = "pytest.skip('injected')" if i < skipped else "assert 1 + 1 == 2"
                lines.append(f"def test_{i}():\n    {action}")
            return "\n".join(lines) + "\n"

        body = session(3)
        failed = self.run_session(body)
        self.assertNotEqual(failed.returncode, 0, failed.stdout)
        self.assertIn("collected tests skipped", failed.stdout)
        few = session(1)
        self.assertEqual(self.run_session(few).returncode, 0)
        self.assertEqual(self.run_session(few, "-k", "no_such_test").returncode, 5)


class CitationIdentity(unittest.TestCase):
    def test_offline_gate_rejects_corrupted_or_missing_primary_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "assurance/verification/provenance").mkdir(parents=True)
            (root / "assurance/verification/provenance/test.toml").write_text(
                'papers = [{title = "Independent causal inference", doi = "10.1000/test", sections = ["Theorem 1"]}]\n',
                encoding="utf-8",
            )
            cache = root / "cache.json"
            record = {
                "10.1000/test": {
                    "doi": "10.1000/test",
                    "titles": ["Independent causal inference"],
                }
            }
            cache.write_text(json.dumps(record), encoding="utf-8")
            command = [
                sys.executable,
                str(Path(citations.__file__)),
                "--root",
                str(root),
                "--cache",
                str(cache),
                "--check",
            ]
            self.assertEqual(
                subprocess.run(command, capture_output=True, check=False).returncode, 0
            )
            record["10.1000/test"]["titles"] = ["An unrelated paper"]
            cache.write_text(json.dumps(record), encoding="utf-8")
            failed = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(failed.returncode, 1)
            self.assertIn("title_mismatch", failed.stdout)
            cache.unlink()
            failed = subprocess.run(
                command, capture_output=True, text=True, check=False
            )
            self.assertEqual(failed.returncode, 1)
            self.assertIn("not_resolved", failed.stdout)

    def test_resolving_a_doi_to_an_unrelated_paper_never_verifies_it(self):
        row = {"doi": "10.1000/test", "title": "A causal identification algorithm"}
        cache = {
            row["doi"]: {"doi": row["doi"], "titles": ["Learning Lagrangian dynamics"]}
        }
        self.assertEqual(citations.verdict(row, cache), "title_mismatch")
        cache[row["doi"]]["titles"] = ["A Causal Identification Algorithm"]
        self.assertEqual(
            citations.verdict(row, cache), "bibliographic_identity_verified"
        )
        cache[row["doi"]]["doi"] = "10.1000/other"
        self.assertEqual(citations.verdict(row, cache), "doi_mismatch")
        self.assertEqual(citations.verdict(row, {}), "not_resolved")

    def test_arxiv_uses_datacite_and_publisher_uses_crossref(self):
        self.assertTrue(
            citations.registry_url("10.48550/arXiv.1234.5678").startswith(
                "https://api.datacite.org/dois/"
            )
        )
        self.assertTrue(
            citations.registry_url("10.2307/1234").startswith(
                "https://api.crossref.org/works/"
            )
        )


class TargetDiscovery(unittest.TestCase):
    def test_native_python_crate_closure_uses_its_own_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package = root / "python"
            (package / "src").mkdir(parents=True)
            (package / "Cargo.toml").write_text(
                '[package]\nname = "antecedent-py"\n', encoding="utf-8"
            )
            path = package / "src/lib.rs"
            path.write_text(
                "#[cfg(test)] mod tests {\n"
                "#[test] fn native_boundary() { assert_eq!(reference_value(), 5); }\n"
                "fn reference_value() -> i32 { 2 + 3 }\n}\n",
                encoding="utf-8",
            )
            with patch.object(evidence, "ROOT", root):
                self.assertIn("2 + 3", evidence.rust_closure(path, "native_boundary"))

    def test_symlinked_python_source_resolves_to_overlay_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "source_python"
            (source / "src").mkdir(parents=True)
            (source / "Cargo.toml").write_text('[package]\nname = "native"\n', encoding="utf-8")
            (source / "src/lib.rs").write_text("", encoding="utf-8")
            overlay = root / "overlay"
            overlay.mkdir()
            (overlay / "python").symlink_to(source, target_is_directory=True)
            outside = root / "unrelated.rs"
            outside.write_text("", encoding="utf-8")
            with patch.object(evidence, "ROOT", overlay):
                expected = (overlay / "python/src/lib.rs", "native", ["--lib"])
                self.assertEqual(evidence.target_root(overlay / "python/src/lib.rs"), expected)
                self.assertEqual(evidence.target_root(source / "src/lib.rs"), expected)
                self.assertIsNone(evidence.target_root(outside))

    def test_nested_include_has_its_actual_target_and_orphans_have_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            crate = root / "crates/demo"
            tests = crate / "tests"
            (tests / "sub").mkdir(parents=True)
            (crate / "Cargo.toml").write_text(
                '[package]\nname = "demo"\nautotests = false\n'
                '[[test]]\nname = "chain"\npath = "tests/outer.rs"\n',
                encoding="utf-8",
            )
            (tests / "outer.rs").write_text(
                '#[path = "sub/middle.rs"] mod middle;\n', encoding="utf-8"
            )
            (tests / "sub/middle.rs").write_text(
                '#[path = "inner.rs"] mod inner;\n', encoding="utf-8"
            )
            inner = tests / "sub/inner.rs"
            inner.write_text(
                "#[test] fn actually_compiled() { assert_eq!(2 + 2, 4); }",
                encoding="utf-8",
            )
            orphan = tests / "orphan.rs"
            orphan.write_text("#[test] fn never_compiled() {}", encoding="utf-8")
            with patch.object(evidence, "ROOT", root):
                resolved = evidence.target_root(inner)
                self.assertEqual(
                    resolved, (tests / "outer.rs", "demo", ["--test", "chain"])
                )
                self.assertIsNone(evidence.target_root(orphan))


class EngineeringTargets(unittest.TestCase):
    """The engineering lane builds only the integration targets that hold an engineering test."""

    def tree(self, root: Path) -> None:
        (root / "Cargo.toml").write_text(
            '[workspace]\nmembers = ["crates/demo", "crates/host"]\n', encoding="utf-8"
        )
        crate = root / "crates/demo"
        (crate / "tests").mkdir(parents=True)
        (crate / "Cargo.toml").write_text(
            '[package]\nname = "demo"\nautotests = false\n'
            '[features]\ndefault = []\nmeasurement = []\nslow = []\n'
            + "".join(
                f'[[test]]\nname = "{name}"\n'
                for name in ("measurement_only", "engineering", "ignored_only", "macro_made", "gated_test")
            )
            + '[[test]]\nname = "needs_measurement"\nrequired-features = ["measurement"]\n',
            encoding="utf-8",
        )
        tests = crate / "tests"
        (tests / "measurement_only.rs").write_text(
            "#[test]\nfn coverage_holds() {}\n#[test]\n#[ignore = \"slow\"]\nfn sweep() {}\n",
            encoding="utf-8",
        )
        (tests / "engineering.rs").write_text(
            "#[test]\nfn coverage_holds() {}\nmod inner {\n    #[test]\n    fn shape() {}\n}\n",
            encoding="utf-8",
        )
        (tests / "ignored_only.rs").write_text(
            "#[test]\n#[ignore = \"exhaustive\"]\nfn sweep() {}\n"
            "#[cfg(feature = \"slow\")]\n#[test]\nfn only_when_slow() {}\n",
            encoding="utf-8",
        )
        (tests / "macro_made.rs").write_text(
            "macro_rules! case {\n    ($name:ident) => {\n        #[test]\n        fn $name() {}\n    };\n}\n"
            "case!(generated);\n",
            encoding="utf-8",
        )
        (tests / "gated_test.rs").write_text(
            "#[cfg(feature = \"measurement\")]\n#[test]\nfn gated() {}\n", encoding="utf-8"
        )
        (tests / "needs_measurement.rs").write_text("#[test]\nfn runs() {}\n", encoding="utf-8")
        host = root / "crates/host"
        (host / "src").mkdir(parents=True)
        (host / "src/lib.rs").write_text("", encoding="utf-8")
        (host / "Cargo.toml").write_text(
            '[package]\nname = "host"\n[features]\nfull = ["demo/measurement"]\n'
            '[dependencies]\ndemo = { path = "../demo" }\n',
            encoding="utf-8",
        )
        (root / ".config").mkdir()
        (root / ".config/nextest.toml").write_text(
            '[profile.default]\ndefault-filter = """\nnot (\n'
            "  (package(=demo) and binary(=measurement_only) and test(=coverage_holds)) or\n"
            "  (package(=demo) and binary(=engineering) and test(/^(?:coverage_holds|other)$/))\n"
            ') and\nnot (\n  (package(=demo) and kind(lib) and test(=unit))\n)\n"""\n',
            encoding="utf-8",
        )

    def selected(self, root: Path, packages: list[str], features: list[str]) -> dict[str, dict]:
        report = audit.engineering_targets(root, packages, features)
        return {row["target"]: row for row in report["demo"]}

    def test_targets_follow_the_default_filter_ignore_and_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.tree(root)
            rows = self.selected(root, ["demo"], [])
            self.assertFalse(rows["measurement_only"]["selected"])
            self.assertTrue(rows["engineering"]["selected"])
            self.assertEqual(rows["engineering"]["engineering"], 1)
            self.assertFalse(rows["ignored_only"]["selected"])
            self.assertFalse(rows["gated_test"]["selected"])
            self.assertIn("skipped", rows["needs_measurement"])
            self.assertFalse(rows["needs_measurement"]["selected"])
            # A macro-generated, non-ignored test is not expanded: its target is kept.
            self.assertTrue(rows["macro_made"]["selected"])
            self.assertTrue(rows["macro_made"]["unsure"])
            self.assertEqual(
                audit.engineering_target_args(audit.engineering_targets(root, ["demo"], [])),
                ["--lib", "--bins", "--examples", "--test", "engineering", "--test", "macro_made"],
            )

    def test_required_features_follow_the_lane_and_member_feature_chains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.tree(root)
            for packages, features in ((["demo"], ["measurement"]), (["demo", "host"], ["host/full"])):
                rows = self.selected(root, packages, features)
                self.assertTrue(rows["needs_measurement"]["selected"], (packages, features))
                self.assertTrue(rows["gated_test"]["selected"], (packages, features))
                self.assertFalse(rows["measurement_only"]["selected"])

    def test_junit_names_a_dropped_target_that_ran_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.tree(root)
            junit = root / "junit.xml"
            junit.write_text(
                '<testsuites><testsuite name="demo" tests="3"/>'
                '<testsuite name="demo::engineering" tests="1"/>'
                '<testsuite name="demo::ignored_only" tests="1"/>'
                '<testsuite name="demo::measurement_only" tests="0"/></testsuites>',
                encoding="utf-8",
            )
            report = audit.engineering_targets(root, ["demo"], [])
            self.assertEqual(audit.junit_dropped(report, junit), ["demo::ignored_only"])

    def test_an_unreadable_default_filter_clause_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            self.tree(root)
            config = root / ".config/nextest.toml"
            config.write_text(
                config.read_text(encoding="utf-8").replace("kind(lib)", "kind(proc-macro)"),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                audit.default_filter_exclusions(root)


class CalibrationBoundary(unittest.TestCase):
    def test_full_learner_measurement_is_explicit_and_point_conformance_remains_selected(
        self,
    ):
        root = Path(__file__).resolve().parents[1]
        path = root / "crates/antecedent-estimate/src/dml.rs"
        self.assertTrue(
            any(
                "ignore" in p
                for p in evidence.rust_test_declaration_problems(
                    path, "learner_ate_known_truth_coverage"
                )
            )
        )
        self.assertEqual(
            evidence.rust_test_declaration_problems(
                path, "learner_ate_known_truth_point_conformance"
            ),
            [],
        )
        import measurement_runner

        labels = {g.label for g in measurement_runner.load_groups(root)}
        self.assertIn("learner_ate_known_truth: coverage", labels)


if __name__ == "__main__":
    unittest.main()
