"""Operation records reject deliberately broken inputs, each for the reason the case names."""

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import copy
import unittest

import operation_records as records
from _repo import REPO_ROOT, load_toml


class OperationRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = REPO_ROOT
        cls.src = records.Sources(cls.root)
        cls.data = load_toml(cls.root / records.RECORDS)
        cls.ops = cls.data["operations"]

    def test_the_committed_records_pass(self):
        self.assertEqual(records.validate(self.src, self.data), [])
        self.assertEqual(records.errors(self.root), [])

    def broken(self, i, fn):
        data = copy.deepcopy(self.data)
        fn(data["operations"][i])
        return data

    def index(self, pred):
        return next(i for i, op in enumerate(self.ops) if pred(op))

    def unbind(self, target):
        assurance = copy.deepcopy(self.src.assurance)
        for record in assurance["records"]:
            for check in record["checks"]:
                for field in ("rust_items", "model_items"):
                    for b in check.get(field, []):
                        if b["file"] == target["file"]:
                            b["items"] = [i for i in b["items"] if i != target["item"]]
        return records.Sources(self.root, assurance)

    def unlist(self, target, only_binding):
        assurance = copy.deepcopy(self.src.assurance)
        for record in assurance["records"]:
            if not only_binding or records._binds(record, target):
                record["operations"] = [o for o in record["operations"] if o != target["id"]]
                if only_binding:
                    break
        return records.Sources(self.root, assurance)

    def test_broken_records_are_rejected_for_their_reason(self):
        src, data, ops = self.src, self.data, self.ops
        with_premise = self.index(lambda op: any("refused_with" in p for p in op["premises"]))
        with_empty = self.index(lambda op: op.get("empty"))
        with_limitation = self.index(lambda op: op["limitations"])
        bound = self.index(lambda op: any(records._binds(r, op) for r in src.assurance["records"]))
        modeled = self.index(lambda op: any(records._binding(c, op) == "model"
                                            for r in src.assurance["records"] for c in r["checks"]))
        verified = records.verified_operations(src.assurance)
        tested = self.index(lambda op: op.get("verification_tests") and op["id"] not in verified)
        python_op = self.index(lambda op: records.item_kind(op) == "python")
        spec_op = self.index(lambda op: records.item_kind(op) == "spec")
        # Two operations in one file, and two methods of one name on different types.
        sibling = self.index(lambda op: any(o is not op and o["file"] == op["file"] and "impl:" not in o["item"]
                                            and "impl:" not in op["item"] for o in ops))
        sibling_item = next(o["item"] for o in ops if o["file"] == ops[sibling]["file"]
                            and o is not ops[sibling] and "impl:" not in o["item"])
        same_name = [(i, j) for i, a in enumerate(ops) for j, b in enumerate(ops)
                     if i != j and a["file"] == b["file"] and "impl:" in a["item"] and "impl:" in b["item"]
                     and a["id"].rsplit("::", 1)[-1] == b["id"].rsplit("::", 1)[-1]][0]

        def without(i):
            d = copy.deepcopy(data)
            del d["operations"][i]
            return d

        def premise(fn):
            return lambda op: fn(next(p for p in op["premises"] if "refused_with" in p))

        def first_empty(op):
            del op["empty"][next(iter(op["empty"]))]

        def stale(op):
            op["justification"] = op["justification"][1:]

        cases = [
            ("a verified operation without a record", src, without(0), "has no operation record"),
            ("an empty field without a reason", src, self.broken(with_empty, first_empty),
             "is empty without a stated reason"),
            ("a reason for a field that is not empty", src,
             self.broken(with_limitation, lambda op: op.setdefault("empty", {}).update(limitations="none apply")),
             "is not empty but `empty.limitations` gives a reason"),
            ("an empty output", src, self.broken(0, lambda op: op.update(output=" ")), "`output` is empty"),
            ("an item that does not exist", src,
             self.broken(0, lambda op: op.update(item="fn:no_such_operation#0")), "no Rust item fn:no_such_operation#0"),
            ("an item of another name", src,
             self.broken(sibling, lambda op: op.update(item=sibling_item)), "is not fn"),
            ("a method of another type", src,
             self.broken(same_name[0], lambda op: op.update(item=ops[same_name[1]]["item"])), "is a method of"),
            ("a refusal token absent from the item", src,
             self.broken(with_premise, premise(lambda p: p.update(refused_with="no_such_refusal_token"))),
             "refusal token 'no_such_refusal_token' does not occur"),
            ("a premise neither refused nor explained", src,
             self.broken(with_premise, premise(lambda p: p.pop("refused_with"))), "names exactly one of"),
            ("a test that does not exist", src,
             self.broken(with_premise, premise(lambda p: p.update(tests=["adversarial:no.such.case"]))),
             "test 'adversarial:no.such.case' does not exist"),
            ("a test of a kind a premise cannot cite", src,
             self.broken(with_premise, premise(lambda p: p.update(tests=["assurance:acceptance.retained_artifact"]))),
             "does not exist"),
            ("a route that does not exist", src, self.broken(0, lambda op: op.update(route="NoSuchRoute")),
             "route 'NoSuchRoute' is not a PlanRoute"),
            ("a stale generated field", src, self.broken(0, stale), "generated field `justification` is stale"),
            ("an obligation carrier absent from the item", src,
             self.broken(0, lambda op: op["obligations"].append(
                 {"obligation": "something owed", "carried_in": "no_such_carrier"})),
             "obligation carrier 'no_such_carrier' does not occur"),
            ("a verification test that does not exist", src,
             self.broken(tested, lambda op: op["verification_tests"].append(
                 "unit:crates/antecedent-contract/tests/adaptive_design.rs::no_such_test")),
             "names no #[test] fn"),
            ("a Python verification test that does not exist", src,
             self.broken(tested, lambda op: op["verification_tests"].append(
                 "python:python/tests/test_adaptive_inference.py::test_no_such_test")),
             "names no test function"),
            ("a verification test of an unknown kind", src,
             self.broken(tested, lambda op: op["verification_tests"].append("adversarial:claims.relay_raising_domain_refused")),
             "unknown verification-test kind"),
            ("a verification test named twice", src,
             self.broken(tested, lambda op: op["verification_tests"].append(op["verification_tests"][0])),
             "names a test twice"),
            ("an operation with no justification", src,
             self.broken(tested, lambda op: op.update(verification_tests=[])),
             "no verification test justifies it"),
            ("a stale verification-test justification", src,
             self.broken(tested, lambda op: op["justification"].pop()),
             "generated field `justification` is stale"),
            ("a Python function that does not exist", src,
             self.broken(python_op, lambda op: op.update(item="py:no_such_function")), "no python item py:no_such_function"),
            ("a Python record keyed by another path", src,
             self.broken(python_op, lambda op: op.update(id="python::antecedent::elsewhere::capability_matrix")),
             "a python record is keyed"),
            ("a Python record outside the package", src,
             self.broken(python_op, lambda op: op.update(file="scripts/operation_records.py", item="py:check")),
             "a python record is keyed"),
            ("a specification file that does not exist", src,
             self.broken(spec_op, lambda op: op.update(file="spec/no_such_file.md")), "no spec item spec:file"),
            ("a specification record keyed by another path", src,
             self.broken(spec_op, lambda op: op.update(id="spec::consumer::other")), "a spec record is keyed"),
            ("a Python premise token absent from the function", src,
             self.broken(python_op, lambda op: op["premises"].append(
                 {"premise": "x", "refused_with": "no_such_refusal_token"})), "does not occur"),
            ("a record of an operation no assurance record lists", self.unlist(ops[0], False), data,
             "no assurance record lists it"),
            ("an assurance record binding an item it does not list", self.unlist(ops[bound], True), data,
             "binds its item but does not list it"),
            ("a verified operation whose item no check binds", self.unbind(ops[modeled]), data,
             "no check binds its item by digest"),
        ]
        for name, case_src, case_data, reason in cases:
            with self.subTest(name):
                found = records.validate(case_src, case_data)
                self.assertTrue(any(reason in e for e in found), f"not rejected for its reason: {found[:2]}")

    def test_proof_and_verification_test_justifications_are_never_merged(self):
        verified = records.verified_operations(self.src.assurance)
        both = [op for op in self.ops if op["id"] in verified and op.get("verification_tests")]
        tests_only = [op for op in self.ops if op["id"] not in verified and op.get("verification_tests")]
        self.assertTrue(both and tests_only)
        for op in both:
            proofs = [e for e in op["justification"] if e["kind"] != records.TEST_KIND]
            tests = [e for e in op["justification"] if e["kind"] == records.TEST_KIND]
            self.assertTrue(proofs and len(tests) == len(op["verification_tests"]))
            self.assertTrue(all("record" in e and "tool" in e and "binds" in e for e in proofs if "site" not in e))
            self.assertTrue(all(set(e) == {"kind", "test"} for e in tests))
        for op in tests_only:
            self.assertEqual(op["implementation"]["bound_by"], [])
            self.assertEqual({e["kind"] for e in op["justification"]}, {records.TEST_KIND})

    def test_a_capability_route_supplies_inputs_output_and_transformation(self):
        src = self.src
        route, row = next((r, u) for r, u in sorted(src.unit_routes.items())
                          if u["unit_kind"] == "capability" and u["unit"] in src.capabilities)
        derived = records.generate(src, {**self.ops[0], "route": route})
        capability = src.capabilities[row["unit"]]
        self.assertEqual(derived["inputs"], [capability["evidence_family"]])
        self.assertEqual(derived["implementation"].get("unit"), row["unit"])
        self.assertLessEqual({"inputs", "output", "transformation"}, set(derived["generated"]))


if __name__ == "__main__":
    unittest.main()
