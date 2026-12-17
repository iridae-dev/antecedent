"""The standing operators derive their mutations from the Rust text of a site, never from a list."""

import unittest

import _paths  # noqa: F401
import adversarial
import standing_operators as so
from _repo import REPO_ROOT


def apply(text: str, edit: so.Edit) -> str:
    return text[:edit.start] + edit.new + text[edit.end:]


def results(text: str, edits: list[so.Edit]) -> list[str]:
    return [apply(text, edit) for edit in edits]


def whole(text: str) -> tuple[int, int]:
    return 0, len(text)


class DropParentTest(unittest.TestCase):
    def edits(self, text: str) -> list[so.Edit]:
        return so.drop_parent_edits(text, *whole(text))

    def test_each_element_of_a_literal_parent_array_is_dropped_once(self):
        text = "fn f() { let out = compose_claims(&[&left, &right, &third], op, None, None); }"
        got = results(text, self.edits(text))
        self.assertEqual(
            sorted(got),
            sorted(
                [
                    "fn f() { let out = compose_claims(&[&right, &third], op, None, None); }",
                    "fn f() { let out = compose_claims(&[&left, &third], op, None, None); }",
                    "fn f() { let out = compose_claims(&[&left, &right], op, None, None); }",
                ]
            ),
        )
        self.assertEqual({edit.property for edit in self.edits(text)}, {"elevation"})

    def test_an_array_of_obligations_loses_a_premise_and_a_single_element_is_not_a_collection(self):
        text = "fn f() { compose_obligation_records([first, second]); compose_claims(&[only], a, b, c); }"
        edits = self.edits(text)
        self.assertEqual({edit.property for edit in edits}, {"premise"})
        self.assertEqual(len(edits), 2)

    def test_a_vec_literal_loses_one_parent(self):
        text = "fn f() { derive_claim(vec![a, b]); }"
        self.assertEqual(
            sorted(results(text, self.edits(text))),
            ["fn f() { derive_claim(vec![a]); }", "fn f() { derive_claim(vec![b]); }"],
        )

    def test_iteration_over_a_named_parent_collection_skips_the_first(self):
        text = (
            "fn f(parents: &[X]) { parents.iter().all(|p| p.ok()); "
            "for parent in parents { check(parent); } for q in &ordered { use_it(q); } "
            "items.iter().count(); }"
        )
        got = results(text, self.edits(text))
        self.assertEqual(
            sorted(got),
            sorted(
                [
                    text.replace("parents.iter()", "parents.iter().skip(1)"),
                    text.replace("in parents {", "in parents.iter().skip(1) {"),
                    text.replace("in &ordered {", "in ordered.iter().skip(1) {"),
                ]
            ),
        )

    def test_a_bare_parent_slice_passed_to_a_composer_is_dropped_from(self):
        text = "fn f(parents: &[X]) { compose_claims(parents, op, d, None); other(parents); }"
        self.assertEqual(
            results(text, self.edits(text)),
            ["fn f(parents: &[X]) { compose_claims(&parents[1..], op, d, None); other(parents); }"],
        )

    def test_names_that_are_not_parents_and_signatures_are_untouched(self):
        text = (
            "fn compose_claims(parents: &[&X], operation: Op) -> Out { items.iter().len(); "
            "merge(&[a, b]); format!(\"{}\", parents.iter().count()); }"
        )
        edits = self.edits(text)
        # Only the literal array in `merge` is a candidate: the signature is not a parent read,
        # and a macro's input is not parsed.
        self.assertEqual(
            sorted(results(text, edits)),
            sorted([text.replace("merge(&[a, b])", "merge(&[b])"), text.replace("merge(&[a, b])", "merge(&[a])")]),
        )

    def test_the_item_span_bounds_the_candidates(self):
        text = "fn one() { compose_claims(&[a, b], o, d, n); } fn two() { compose_claims(&[c, d], o, d, n); }"
        start = text.index("fn two")
        edits = so.drop_parent_edits(text, start, len(text))
        self.assertEqual(len(edits), 2)
        self.assertTrue(all(edit.start >= start for edit in edits))


class DefaultFacetTest(unittest.TestCase):
    def edits(self, text: str, facets=None) -> list[so.Edit]:
        return so.default_facet_edits(text, *whole(text), facets)

    def test_each_domain_argument_takes_the_strongest_value_of_its_axis(self):
        text = (
            "fn f() { ClaimDomains::new(DomainStatus::Unknown, DomainStatus::NotClaimed, "
            "DomainStatus::Limited) }"
        )
        self.assertEqual(
            sorted(results(text, self.edits(text, {"domains"}))),
            sorted(
                [
                    text.replace("Unknown,", "Identified,", 1),
                    text.replace("NotClaimed,", "Supported,", 1),
                    text.replace("Limited)", "Evaluated)", 1),
                ]
            ),
        )

    def test_field_initializers_and_assignments_follow_their_field_name(self):
        text = (
            "fn f(c: &mut C) { let d = Domains { support: DomainStatus::Unknown, "
            "evaluated: DomainStatus::Unknown }; c.domains.identification = DomainStatus::Unknown; }"
        )
        got = results(text, self.edits(text))
        self.assertEqual(len(got), 3)
        self.assertIn(text.replace("support: DomainStatus::Unknown", "support: DomainStatus::Supported"), got)
        self.assertIn(text.replace("evaluated: DomainStatus::Unknown", "evaluated: DomainStatus::Evaluated"), got)
        self.assertIn(
            text.replace("identification = DomainStatus::Unknown", "identification = DomainStatus::Identified"), got
        )

    def test_patterns_comparisons_and_macros_are_not_values(self):
        text = (
            "fn f(s: DomainStatus) -> bool { match s { DomainStatus::Unknown => true, "
            "DomainStatus::Limited | DomainStatus::NotClaimed => false, _ => false }; "
            "if s == DomainStatus::Unknown { return false; } if s != DomainStatus::Limited { return true; } "
            "if let Some(DomainStatus::Unknown) = other() { return true; } "
            "let (DomainStatus::Unknown, _) = pair(); matches!(s, DomainStatus::Unknown) }"
        )
        self.assertEqual(self.edits(text), [])

    def test_match_arm_results_and_returns_are_values(self):
        text = (
            "fn f(k: K) -> Revalidation { match k { K::A => Revalidation::Recompute, "
            "K::B => Revalidation::Withdrawn, K::C => Revalidation::StillValid } }"
        )
        self.assertEqual(
            sorted(results(text, self.edits(text, {"revalidation"}))),
            sorted(
                [
                    text.replace("Revalidation::Recompute", "Revalidation::StillValid"),
                    text.replace("Revalidation::Withdrawn", "Revalidation::StillValid"),
                ]
            ),
        )
        returned = "fn g() -> TrustStanding { if x { return TrustStanding::Withdrawn; } TrustStanding::Held }"
        self.assertEqual(
            results(returned, self.edits(returned, {"trust"})),
            [returned.replace("TrustStanding::Withdrawn", "TrustStanding::Held")],
        )

    def test_a_site_owes_only_the_facets_it_declares(self):
        text = "fn f() { S { trust: TrustStanding::Withdrawn, support: SupportStatus::MissingEvidence } }"
        self.assertEqual(
            results(text, self.edits(text, {"support"})),
            [text.replace("MissingEvidence", "Supported")],
        )
        self.assertEqual(len(self.edits(text, {"trust", "support"})), 2)

    def test_the_default_calibration_and_its_literal_status_are_replaced_by_calibrated(self):
        text = (
            "fn f() -> V { V { calibration: CalibrationView::default(), "
            "status: Arc::from(\"not_measured\"), other: Arc::from(\"kept\") } }"
        )
        got = results(text, self.edits(text, {"calibration"}))
        self.assertEqual(len(got), 2)
        self.assertTrue(any('Arc::from("calibrated")' in item for item in got))
        self.assertTrue(any('..CalibrationView::default() }' in item for item in got))

    def test_the_strongest_value_is_not_a_mutation_and_other_enums_are_ignored(self):
        text = "fn f() { S { kind: ClaimKind::Point, trust: Other::Held, effect: StandingEffect::Preserves } }"
        self.assertEqual(self.edits(text), [])

    def test_a_locally_declared_enum_of_the_same_name_is_not_the_contract_enum(self):
        text = (
            "enum ClaimKind { Diagnostic, Mixture } fn f() -> ClaimKind { ClaimKind::Mixture }"
        )
        self.assertEqual(self.edits(text, {"kind"}), [])
        contract = "fn f() -> ClaimKind { ClaimKind::Mixture }"
        self.assertEqual(
            len(so.default_facet_edits(contract, *whole(contract), {"kind"}, "crates/antecedent-contract/src/x.rs")),
            1,
        )
        elsewhere = "fn f() -> ClaimKind { ClaimKind::Mixture }"
        self.assertEqual(
            so.default_facet_edits(elsewhere, *whole(elsewhere), {"kind"}, "crates/antecedent-design/src/x.rs"), []
        )


SPEC = """
const TRANSPORT: OperationSpec = OperationSpec {
    operation: TableOperation::Transport,
    groups: &[group("", &[], effect(
        ReadingChange::Unchanged,
        AlignmentChange::Derived,
        StandingEffect::Breaks,
        OutputStanding::NotMeasured,
        &[], &[], &[],
    ))],
};
const DECIDE: OperationSpec = OperationSpec {
    operation: TableOperation::Decide,
    groups: &[group("", &[], effect(
        ReadingChange::Terminal,
        AlignmentChange::Kept,
        StandingEffect::Preserves,
        OutputStanding::Terminal,
        &[], &[], &[],
    ))],
};
const FLOOR: [Operation; 2] = [Operation::Mean, Operation::Quantile];
impl TableOperation {
    pub const fn specification(self) -> &'static OperationSpec {
        match self {
            Self::Transport => &TRANSPORT,
            Self::Decide => &DECIDE,
        }
    }
}
"""


class DeclaredEffectTest(unittest.TestCase):
    def test_each_declared_effect_takes_each_other_effect(self):
        edits = so.declared_effect_edits(SPEC, *whole(SPEC))
        got = {(edit.label, edit.property) for edit in edits}
        self.assertEqual(
            got,
            {
                ("effect:Breaks->Preserves", "elevation"),
                ("effect:Breaks->Unmeasurable", "premise"),
                ("effect:Preserves->Breaks", "premise"),
                ("effect:Preserves->Unmeasurable", "premise"),
            },
        )
        mutated = results(SPEC, edits)
        self.assertEqual(len(mutated), 4)
        for text in mutated:
            self.assertEqual(text.count("StandingEffect::"), SPEC.count("StandingEffect::"))
            self.assertNotEqual(text, SPEC)

    def test_dispatch_names_every_declaration_once(self):
        self.assertEqual(so.operation_constants(SPEC), {"TRANSPORT": "Transport", "DECIDE": "Decide"})
        self.assertEqual(so.dispatch(SPEC), {"Transport": "TRANSPORT", "Decide": "DECIDE"})
        self.assertEqual(so.dispatch_problems(SPEC), [])
        undispatched = SPEC.replace("Self::Decide => &DECIDE,", "")
        self.assertEqual(so.dispatch_problems(undispatched), ["DECIDE is reached 0 times by the dispatch"])
        crossed = SPEC.replace("&TRANSPORT", "&TEMP").replace("&DECIDE", "&TRANSPORT").replace("&TEMP", "&DECIDE")
        self.assertEqual(
            so.dispatch_problems(crossed),
            ["DECIDE declares Decide, dispatched as TRANSPORT", "TRANSPORT declares Transport, dispatched as DECIDE"],
        )

    def test_the_production_table_is_dispatched_one_to_one_and_every_effect_is_replaced(self):
        text = (REPO_ROOT / "crates/antecedent-stats/src/result_law/specification.rs").read_text(encoding="utf-8")
        self.assertEqual(so.dispatch_problems(text), [])
        constants = so.operation_constants(text)
        self.assertEqual(len(constants), 13)
        edits = so.declared_effect_edits(text, *whole(text))
        # Thirteen operations, the interval having two groups, each with two other effects.
        self.assertEqual(len(edits), 14 * 2)

        records = so.declared_effect(REPO_ROOT)
        self.assertEqual(len(records), 14 * 2)
        self.assertEqual({record["caught_by"][0] for record in records}, {so.EFFECT_CASE})
        sites = {record["site"] for record in records}
        self.assertEqual(sites, {f"standing/stats.result_law.{name}" for name in constants})


class RecordTest(unittest.TestCase):
    def test_a_record_anchors_one_place_and_names_its_site(self):
        text = "fn f() { merge(&[a, b]); } fn g() { merge(&[a, b]); }"
        site = {"id": "x.y", "file": "crates/x.rs"}
        start = text.index("fn g")
        edits = so.drop_parent_edits(text, start, len(text))
        tokens = adversarial.lex(text)
        records = [so._record("drop_parent", site, text, tokens, edit, start, len(text), 0) for edit in edits]
        for record, edit in zip(records, edits, strict=True):
            self.assertEqual(text.count(record["old"]), 1)
            self.assertEqual(text.replace(record["old"], record["new"]), apply(text, edit))
            self.assertEqual(record["site"], "standing/x.y")
            self.assertEqual(record["generated"], "drop_parent")
            self.assertTrue(record["id"].startswith("generated.drop_parent.x.y."))
            self.assertEqual(len(record["id"].rsplit(".", 1)[1]), 12)
        self.assertEqual(len({record["id"] for record in records}), 2)

    def test_the_id_follows_the_edit_not_its_position(self):
        site = {"id": "x.y", "file": "crates/x.rs"}
        first = "fn f() { merge(&[a, b]); }"
        second = "// moved\n\nfn f() { merge(&[a, b]); }"
        ids = []
        for text in (first, second):
            tokens = adversarial.lex(text)
            edits = so.drop_parent_edits(text, *whole(text))
            ids.append([so._record("drop_parent", site, text, tokens, e, 0, len(text), 0)["id"] for e in edits])
        self.assertEqual(ids[0], ids[1])


class GeneratedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = {name: operator(REPO_ROOT) for name, operator in so.OPERATORS.items()}

    def test_every_operator_derives_mutations_from_the_inventory_sites(self):
        for name, records in self.records.items():
            self.assertTrue(records, name)
            for record in records:
                self.assertEqual(record["generated"], name)
                self.assertTrue(record["site"].startswith("standing/"))
                self.assertIn(record["property"], {"elevation", "premise"})
                self.assertNotEqual(record["old"], record["new"])
        # The same site derives several mutants and no id repeats.
        every = [record["id"] for records in self.records.values() for record in records]
        self.assertEqual(len(every), len(set(every)))

    def test_every_mutation_applies_at_one_place_and_leaves_balanced_brackets(self):
        texts = {}
        for records in self.records.values():
            for record in records:
                text = texts.setdefault(record["file"], (REPO_ROOT / record["file"]).read_text(encoding="utf-8"))
                self.assertEqual(text.count(record["old"]), 1, record["id"])
                mutated = text.replace(record["old"], record["new"])
                adversarial._pairs(adversarial.lex(mutated))

    def test_the_known_composition_sites_derive_a_drop_parent_mutation(self):
        sites = {record["site"] for record in self.records["drop_parent"]}
        for site in (
            "contract.claim.compose_claims",
            "contract.claim.derived_exceeds_parents",
            "facade.checked_claim_composition.finish_checked_claim",
            "contract.world_point.compose_checked_world_points",
        ):
            self.assertIn(f"standing/{site}", sites)

    def test_the_claim_constructor_derives_a_calibration_and_domain_default(self):
        ids = {record["id"] for record in self.records["default_facet"]}
        self.assertTrue(any(i.startswith("generated.default_facet.contract.claim.ClaimEnvelope.new.") for i in ids))
        self.assertTrue(any(i.startswith("generated.default_facet.contract.bridge.bridged_domains.") for i in ids))


if __name__ == "__main__":
    unittest.main()
