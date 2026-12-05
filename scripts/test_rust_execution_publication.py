"""Regressions for exact Rust compiler publication boundaries in the census."""

import unittest
from pathlib import Path

from rust_execution_audit import (
    _forward,
    _gated_output,
    _supplied_output,
    _supplied_preparation,
    borrowed_publication,
)


class IndependentPublicationTests(unittest.TestCase):
    def test_two_input_product_cannot_publish_through_the_left_input(self):
        body = """
            let publication = left.gate(ctx)?;
            let _right_admission = right.gate(ctx)?;
            publication.finish(combine(left.prepared(), right.prepared(), ctx))
        """
        self.assertTrue(borrowed_publication(body))
        exact = body.replace("left.gate(ctx)?", "gate_named_program(ctx, COMPOSITE)?", 1)
        self.assertFalse(borrowed_publication(exact))
        identity = body.replace("combine(left.prepared(), right.prepared(), ctx)", "left.estimate(ctx)")
        self.assertFalse(borrowed_publication(identity))


class ForwardedValueTests(unittest.TestCase):
    def test_only_the_unmodified_success_value_is_forwarded(self):
        self.assertEqual(_forward("Self::run_with_limits(input, limits)"), "run_with_limits")
        self.assertEqual(_forward("Ok(self.run(ctx)?)"), "run")
        self.assertEqual(_forward("self.run(ctx).map_err(Error::from)"), "run")
        self.assertIsNone(_forward("self.run(ctx).map(transform)"))
        self.assertIsNone(_forward("self.run(ctx)?.point"))
        self.assertIsNone(_forward("if enabled { self.run(ctx) } else { self.sibling(ctx) }"))


class SuppliedPreparationTests(unittest.TestCase):
    def test_preparation_retains_only_its_checked_lowering(self):
        root = Path(__file__).resolve().parents[1]
        source = """
            use crate::analysis::supplied_terminal::{TerminalSpec, compiled_terminal, lower};
            compiled_terminal! { CompiledAnswer { request: Request } }
        """
        result = "core::result::Result<antecedent::analysis::CompiledAnswer, Error>"
        body = "let lowered = lower(TerminalSpec { cell })?; Ok(CompiledAnswer { lowered, request })"
        self.assertIsNotNone(_supplied_preparation(root, body, source, result))
        self.assertIsNone(_supplied_preparation(
            root, body.replace("lowered, request", "lowered: sibling, request"), source, result,
        ))
        self.assertIsNone(_supplied_preparation(
            root, body.replace("let lowered", "other.execute(ctx)?; let lowered"), source, result,
        ))


class GatePublicationTests(unittest.TestCase):
    direct = "use crate::analysis::program_handle::gate_program;"
    parent = "use crate::analysis::attached_decision::{ParentDecisionProgram, ParentSpec};"
    owner = "antecedent::analysis::selected::OutputMode<antecedent::Mode>"

    def test_err_validation_and_closure_computation_publish_through_the_selected_gate(self):
        body = """
            let scoped = ctx.enter_lowered_dispatch(self.lowered.identity());
            let publication = gate_program(&scoped, self).map_err(|error| {
                let explanation = error.to_string();
                Invalid(explanation)
            })?;
            if !self.check() { return Err(Invalid("bad")); }
            publication.finish((|| {
                let value = self.compute()?;
                Ok(value)
            })())
        """
        self.assertIsNotNone(_gated_output(body, self.direct, self.owner))

    def test_success_from_a_branch_cannot_bypass_finish(self):
        variants = (
            "if choose { return Ok(child.value); } publication.finish(self.compute())",
            "if choose { publication.finish(self.compute()) } else { child.compute() }",
            "drop(publication); alternate.finish(self.compute())",
            "let publication = alternate; publication.finish(self.compute())",
            "child.value + publication.finish(self.compute())",
            "let ctx = child.ctx(); publication.finish(self.compute(ctx))",
        )
        for tail in variants:
            with self.subTest(tail=tail):
                self.assertIsNone(_gated_output(
                    "let publication = gate_program(ctx, self)?; " + tail, self.direct, self.owner,
                ))
        body = "let publication = gate_program(ctx, self)?; if bad { return Err(value); } publication.finish(result)"
        self.assertIsNone(_gated_output(body, self.direct + " use other::returns_ok as Err;", self.owner))

    def test_gate_failure_must_propagate(self):
        for binding in (
            "let publication = gate_program(ctx, self).or(Ok(other))?;",
            "if choose { let publication = gate_program(ctx, self)?;",
            "let ctx = child.ctx(); let publication = gate_program(ctx, self)?;",
            "let scoped = ctx.enter_lowered_dispatch(child.lowered.identity()); "
            "let publication = gate_program(&scoped, self)?;",
            "let publication = sibling::gate_program(ctx, self)?;",
        ):
            with self.subTest(binding=binding):
                self.assertIsNone(_gated_output(
                    binding + " publication.finish(self.compute())", self.direct, self.owner,
                ))

    def test_handle_field_must_belong_to_selected_concrete_receiver(self):
        body = "let publication = self.parent.gate(ctx)?; publication.finish(self.compute())"
        self.assertIsNotNone(_gated_output(
            body, self.parent + " struct OutputMode<T> { parent: ParentDecisionProgram, input: T }",
            self.owner,
        ))
        for declaration in (
            "struct Sibling { parent: ParentDecisionProgram } struct OutputMode<T> { parent: T }",
            "struct OutputMode<T> { parent: ParentDecisionProgram, sibling: ParentDecisionProgram }",
            "struct OutputMode<T> { parent: ParentDecisionProgram } "
            "mod shadow { struct OutputMode<T> { parent: T } }",
            "struct ParentDecisionProgram {} struct OutputMode<T> { parent: ParentDecisionProgram }",
        ):
            with self.subTest(declaration=declaration):
                self.assertIsNone(_gated_output(body, self.parent + " " + declaration, self.owner))

    def test_supplied_terminal_publishes_the_same_success_through_its_generated_gate(self):
        root = Path(__file__).resolve().parents[1]
        source = "use crate::analysis::supplied_terminal::{TerminalSpec, compiled_terminal};"
        body = "let (scoped, publication) = self.enter(ctx)?; publication.finish(compute(&scoped))"
        actual = source + " compiled_terminal! { OutputMode { input: Input } }"
        self.assertIsNotNone(_supplied_output(root, body, actual, self.owner))
        self.assertIsNone(_supplied_output(root, body, source, self.owner))
        self.assertIsNone(_supplied_output(root, body, actual + " macro_rules! compiled_terminal", self.owner))
        self.assertIsNone(_supplied_output(root, body.replace("publication.finish(", "other.finish("),
                                           actual, self.owner))


if __name__ == "__main__":
    unittest.main()
