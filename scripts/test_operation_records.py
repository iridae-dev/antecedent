"""Operation records reject deliberately broken inputs, each for the reason the case names.

The records and the tree they describe are built here, in a temporary root, so no case
depends on the repository's own operation or assurance records.
"""


import copy
import tempfile
import unittest
from pathlib import Path

import _paths  # noqa: F401
import operation_records as records
from formal_index import Index

LIB = "crates/antecedent-demo/src/lib.rs"
PY_TESTS = "python/tests/test_demo.py"
RUST = """\
pub fn alpha(x: f64) -> Result<f64, Refusal> {
    if x < 0.0 {
        return Err(Refusal::NegativeInput);
    }
    let owed = pending_check(x);
    Ok(owed)
}

pub fn beta(x: f64) -> f64 {
    x + 1.0
}

pub fn gamma(x: f64) -> f64 {
    x * 2.0
}

pub struct Widget;
pub struct Gadget;

impl Widget {
    pub fn run(&self) -> f64 {
        1.0
    }
}

impl Gadget {
    pub fn run(&self) -> f64 {
        2.0
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn alpha_refuses_negative() {}
}
"""
PYTHON = "def test_beta():\n    pass\n"
PUBLIC_API = ["pub fn antecedent_demo::alpha(x: f64) -> f64",
              "pub use antecedent::alpha = antecedent_demo::alpha"]


def assurance_records() -> dict:
    def check(kind, tool, **fields):
        return {"kind": kind, "tool": tool, **fields}

    return {"records": [
        {"id": "demo.kani", "scope": "bounded inputs", "trusted": ["rustc"],
         "operations": ["antecedent_demo::alpha"],
         "checks": [check("bounded_model_check", "kani",
                          harnesses=[{"file": "assurance/proofs/kani/src/demo.rs", "name": "alpha_holds"}],
                          rust_items=[{"file": LIB, "items": ["fn:alpha#0"]}])]},
        {"id": "demo.proof", "scope": "the specification", "trusted": ["the model"],
         "operations": ["antecedent_demo::beta"],
         "checks": [check("machine_checked_proof", "lean", theorems=["Demo.beta_spec"],
                          model_items=[{"file": LIB, "items": ["fn:beta#0"]}])]},
        {"id": "demo.methods", "scope": "the translation", "trusted": ["aeneas"],
         "operations": ["antecedent_demo::Widget::run", "antecedent_demo::Gadget::run"],
         "checks": [check("verified_implementation", "lean+aeneas", theorems=["Demo.run_spec"],
                          rust_items=[{"file": LIB, "items": ["impl:Widget#0/fn:run#0",
                                                              "impl:Gadget#0/fn:run#0"]}])]},
    ]}


def operation(op_id: str, item: str, **fields) -> dict:
    return {"id": op_id, "file": LIB, "item": item, "inputs": ["a number"], "output": "a number",
            "premises": [], "transformation": "a formula", "justification": [], "implementation": {},
            "obligations": [], "limitations": [], "generated": [], **fields}


def operation_data() -> list[dict]:
    unchecked = {"premise": "the input is finite", "unchecked": "the caller states it"}
    return [
        operation("antecedent_demo::alpha", "fn:alpha#0",
                  premises=[{"premise": "the input is not negative", "refused_with": "NegativeInput"}],
                  obligations=[{"obligation": "a check is still owed", "carried_in": "pending_check"}],
                  limitations=["finite fixtures"]),
        operation("antecedent_demo::beta", "fn:beta#0", premises=[unchecked],
                  tests=[f"python:{PY_TESTS}::test_beta"],
                  empty={"obligations": "none are carried", "limitations": "none apply"}),
        operation("antecedent_demo::gamma", "fn:gamma#0", premises=[unchecked],
                  tests=[f"unit:{LIB}::alpha_refuses_negative"],
                  empty={"obligations": "none are carried", "limitations": "none apply"}),
        operation("antecedent_demo::Widget::run", "impl:Widget#0/fn:run#0", premises=[unchecked],
                  empty={"obligations": "none are carried", "limitations": "none apply"}),
        operation("antecedent_demo::Gadget::run", "impl:Gadget#0/fn:run#0", premises=[unchecked],
                  empty={"obligations": "none are carried", "limitations": "none apply"}),
    ]


class OperationRecordsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        for rel, text in ((LIB, RUST), (PY_TESTS, PYTHON)):
            (cls.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (cls.root / rel).write_text(text, encoding="utf-8")
        cls.src = cls.sources(assurance_records())
        cls.data = {"schema": 1, "operations": [records.generate(cls.src, op) for op in operation_data()]}
        cls.ops = cls.data["operations"]

    @classmethod
    def sources(cls, assurance: dict) -> records.Sources:
        """The registries of the synthetic tree, without reading the repository's own."""
        src = records.Sources.__new__(records.Sources)
        src.root = cls.root
        src.index = Index(cls.root, campaign={"cases": [{"id": "demo.case"}]}, records=assurance)
        src.assurance = assurance
        src.campaign = src.index.names("adversarial")
        src.harnesses = {"alpha_holds"}
        src.compiled_rows = {"antecedent_demo::alpha": {"path": "antecedent_demo::alpha", "disposition": "compiled"}}
        src.unit_routes = {"DemoRoute": {"unit": "demo.capability", "unit_kind": "capability"}}
        src.capabilities = {"demo.capability": {
            "id": "demo.capability", "evidence_family": "a demo family", "estimand": "a demo quantity",
            "inference_claim": "interval", "provider": "the demo provider"}}
        src.routes = {"DemoRoute"}
        src.family_units = {}
        src._public = records.PublicApi(PUBLIC_API)
        return src

    def test_the_synthetic_records_pass(self):
        self.assertEqual(records.validate(self.src, self.data), [])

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
        return self.sources(assurance)

    def unlist(self, target, only_binding):
        assurance = copy.deepcopy(self.src.assurance)
        for record in assurance["records"]:
            if not only_binding or records._binds(record, target):
                record["operations"] = [o for o in record["operations"] if o != target["id"]]
                if only_binding:
                    break
        return self.sources(assurance)

    def test_broken_records_are_rejected_for_their_reason(self):
        src, data, ops = self.src, self.data, self.ops
        with_premise = self.index(lambda op: any("refused_with" in p for p in op["premises"]))
        with_empty = self.index(lambda op: op.get("empty"))
        with_limitation = self.index(lambda op: op["limitations"])
        bound = self.index(lambda op: any(records._binds(r, op) for r in src.assurance["records"]))
        modeled = self.index(lambda op: any(records._binding(c, op) == "model"
                                            for r in src.assurance["records"] for c in r["checks"]))
        verified = records.verified_operations(src.assurance)
        tested = self.index(lambda op: op.get("tests") and op["id"] not in verified)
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
            ("a test that does not exist", src,
             self.broken(tested, lambda op: op["tests"].append(
                 f"unit:{LIB}::no_such_test")),
             "names no #[test] fn"),
            ("a Python verification test that does not exist", src,
             self.broken(tested, lambda op: op["tests"].append(
                 f"python:{PY_TESTS}::test_no_such_test")),
             "names no test function"),
            ("a test of an unknown kind", src,
             self.broken(tested, lambda op: op["tests"].append("adversarial:claims.relay_raising_domain_refused")),
             "unknown verification-test kind"),
            ("a test named twice", src,
             self.broken(tested, lambda op: op["tests"].append(op["tests"][0])),
             "names a test twice"),
            ("an operation with no justification", src,
             self.broken(tested, lambda op: op.update(tests=[])),
             "no test justifies it"),
            ("a stale verification-test justification", src,
             self.broken(tested, lambda op: op["justification"].pop()),
             "generated field `justification` is stale"),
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

    def test_limitations_may_be_strings_or_structured_entries(self):
        i = self.index(lambda op: op["limitations"])
        text = self.ops[i]["limitations"][0]
        text = text if isinstance(text, str) else text["text"]

        def errors(entry):
            data = self.broken(i, lambda op: op["limitations"].append(entry))
            return [e for e in records.validate(self.src, data) if e not in baseline]

        baseline = set(records.validate(self.src, self.data))

        self.assertEqual(errors(dict(text="finite fixtures", disposition="bounded")), [])
        self.assertEqual(errors(dict(text=text, disposition="assigned", owner="FA-14")), [])
        for bad in (dict(text="x", disposition="waived"), dict(text="x", disposition="assigned"),
                    dict(text=" ", disposition="external"), dict(text="x"), " "):
            with self.subTest(bad):
                self.assertTrue(errors(bad))

    def test_proof_and_test_justifications_are_never_merged(self):
        verified = records.verified_operations(self.src.assurance)
        both = [op for op in self.ops if op["id"] in verified and op.get("tests")]
        tests_only = [op for op in self.ops if op["id"] not in verified and op.get("tests")]
        self.assertTrue(both and tests_only)
        for op in both:
            proofs = [e for e in op["justification"] if e["kind"] != records.TEST_KIND]
            tests = [e for e in op["justification"] if e["kind"] == records.TEST_KIND]
            self.assertTrue(proofs and len(tests) == len(op["tests"]))
            self.assertTrue(all("record" in e and "tool" in e and "binds" in e for e in proofs))
            self.assertTrue(all(set(e) == {"kind", "test"} for e in tests))
        for op in tests_only:
            self.assertEqual(op["implementation"]["bound_by"], [])
            kinds = {e["kind"] for e in op["justification"]}
            self.assertIn(records.TEST_KIND, kinds)
            self.assertLessEqual(kinds, {records.TEST_KIND})

    def test_review_annotations_do_not_supply_justification(self):
        op = copy.deepcopy(self.ops[0])
        expected = records.justification(self.src, op)
        op["justification"].append({"site": "fabricated", "kind": "identity_site", "names": ["fake"]})
        result = records.justification(self.src, op)
        self.assertEqual(result, expected)
        self.assertTrue(result, "proof or explicitly selected tests must still justify the operation")
        self.assertTrue(all(entry["kind"] != "identity_site" for entry in result))
        self.assertTrue(all("record" in entry or entry["kind"] == records.TEST_KIND for entry in result))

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
