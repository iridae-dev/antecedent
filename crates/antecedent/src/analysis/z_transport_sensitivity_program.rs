//! The compiled outcome-kernel contamination range of a checked z-transport formula.
//!
//! [`compile_z_transport_mechanism_sensitivity`] compiles the one-factor sensitivity analysis of
//! the registered surrogate z-transport formula `sum_w P(Y | w, X, do(Z)) P(w | do(Z))`: the
//! selection diagram, the catalog-bound functional and the exact transport data a prepared
//! z-transport stage holds, the contamination bound and the decision threshold. It is a program of
//! the `ZTransportMechanismSensitivity` family on the supplied-terminal lowering, with a route,
//! the support unit `structural.z_transport_mechanism_sensitivity` read from `assurance/support/compiled_units.toml`, a program
//! identity over every declared input and the support gate at execution. Execution calls
//! `z_transport_mechanism_sensitivity`, the kernel the direct path calls, on the same inputs, so
//! every number is the direct path's; a kernel refusal is returned unchanged as
//! [`TerminalError::Kernel`].
//!
//! The identity reads the diagram through io-core's transport identity wire (canonical graph,
//! sorted selection targets), the functional through its derivation record, its query wire, its
//! provider-bound expression arena wire and root, its canonical catalog wire and its cited regimes
//! in order, and the data through the content identity of each law in order and the support
//! bound. Nothing is rendered through `Debug`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::ClaimKind;
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_expr::ExactTransportData;
use antecedent_graph::SelectionDiagram;
use antecedent_identify::BoundZTransportFunctional;
use antecedent_io_core::TransportIdentityWire;
use antecedent_io_core::expr_wire::{ExprArenaWire, expr_arena_to_wire};
use antecedent_io_core::transport_catalog_wire::EvidenceCatalogWire;
use antecedent_io_core::transport_query_wire::ZTransportQueryWire;
use antecedent_validate::{
    ZTransportMechanismSensitivityResult, ZTransportSensitivityError,
    z_transport_mechanism_sensitivity,
};

use crate::analysis::supplied_identity::{Canonical, Declaration, Wire, variant};
pub use crate::analysis::supplied_terminal::TerminalError;
use crate::analysis::supplied_terminal::{
    Reading, TerminalSpec, admit_compile, compiled_terminal, lower,
};
use crate::error::CausalError;
use crate::planner::lowered::{Composition, EvidenceRole, FunctionalKind, ProgramCell};

compiled_terminal! {
    /// A compiled outcome-kernel contamination range of a checked z-transport formula.
    #[derive(Clone, Debug)]
    CompiledZTransportMechanismSensitivity {
        diagram: SelectionDiagram,
        functional: BoundZTransportFunctional,
        data: ExactTransportData,
        max_fraction: f64,
        decision_threshold: Option<f64>,
    }
}

/// Compile the contamination range of the checked z-transport `functional` on `data`, the
/// outcome kernel contaminated up to `max_fraction`, with the tipping fraction of
/// `decision_threshold` when one is declared.
///
/// Nothing is evaluated at compile; the program's identity covers every declared input.
///
/// # Errors
/// `public_builder_reentry` inside a lowered dispatch.
pub fn compile_z_transport_mechanism_sensitivity(
    diagram: SelectionDiagram,
    functional: BoundZTransportFunctional,
    data: ExactTransportData,
    max_fraction: f64,
    decision_threshold: Option<f64>,
    ctx: &ExecutionContext,
) -> Result<CompiledZTransportMechanismSensitivity, CausalError> {
    admit_compile(ctx)?;
    let mut declaration = Declaration::new("antecedent.z_transport_mechanism_sensitivity.v2");
    bind_retained_source(&mut declaration, &diagram, &functional, &data)?;
    let question = declaration
        .field("max_fraction", &max_fraction)
        .field("decision_threshold", &decision_threshold)
        .finish();
    let lowered = lower(TerminalSpec {
        cell: ProgramCell::ZTransportMechanismSensitivity,
        plan_id: "supplied.z_transport_mechanism_sensitivity.v1",
        functional: FunctionalKind::IdentifiedSet,
        graph_class: "selection_diagram",
        question,
        evaluator: "mechanism_sensitivity::z_transport_mechanism_sensitivity",
        reading: Reading::Envelope,
        role: EvidenceRole::TransportSource,
        composition: Composition::Transported,
        decision: None,
        claim: Some(ClaimKind::Bounds),
    })?;
    Ok(CompiledZTransportMechanismSensitivity {
        lowered,
        diagram,
        functional,
        data,
        max_fraction,
        decision_threshold,
    })
}

impl CompiledZTransportMechanismSensitivity {
    /// The declared contamination bound.
    #[must_use]
    pub const fn max_fraction(&self) -> f64 {
        self.max_fraction
    }

    /// The declared decision threshold.
    #[must_use]
    pub const fn decision_threshold(&self) -> Option<f64> {
        self.decision_threshold
    }

    /// The baseline contrast, the exact contamination range, the tipping fraction and the
    /// optimization receipt.
    ///
    /// # Errors
    /// The kernel's own refusals (a formula other than the registered surrogate, an outcome
    /// domain that is not numeric, an incomplete kernel or parent marginal, an invalid fraction or
    /// threshold, cancellation), or the compiler's.
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportMechanismSensitivityResult, TerminalError<ZTransportSensitivityError>>
    {
        let (scoped, publication) = self.enter(ctx)?;
        publication.finish(self.evaluate_within_program(&scoped))
    }

    pub(super) fn evaluate_within_program(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportMechanismSensitivityResult, TerminalError<ZTransportSensitivityError>>
    {
        z_transport_mechanism_sensitivity(
            &self.diagram,
            &self.functional,
            &self.data,
            self.max_fraction,
            self.decision_threshold,
            ctx,
        )
        .map_err(TerminalError::Kernel)
    }
}

/// Bind the same retained prerequisites for one-factor and joint sensitivity.
pub(super) fn bind_retained_source(
    declaration: &mut Declaration,
    diagram: &SelectionDiagram,
    functional: &BoundZTransportFunctional,
    data: &ExactTransportData,
) -> Result<(), antecedent_io::IoError> {
    let diagram_wire = antecedent_io_core::transport_identity(Some(diagram), None)?;
    let arena_wire = expr_arena_to_wire(functional.arena())?;
    declaration
        .field("diagram", &DiagramField { diagram, wire: &diagram_wire })
        .field("functional", &FunctionalField { functional, arena: &arena_wire })
        .field("data", &DataField(data));
    Ok(())
}

// --- canonical identity of the declared inputs -----------------------------------------------

/// A selection diagram by io-core's transport identity wire (encoded before the question).
struct DiagramField<'a> {
    diagram: &'a SelectionDiagram,
    wire: &'a TransportIdentityWire,
}

impl Canonical for DiagramField<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        Wire(self.wire).encode(out);
        // The wire indexes dense nodes; each dense node's label names its variable.
        self.diagram.causal_graph().nodes().encode(out);
    }
}

/// A catalog-bound z functional: its derivation record and query wire, its provider-bound arena
/// and root, its catalog (canonical when it canonicalizes) and its cited regimes in order.
struct FunctionalField<'a> {
    functional: &'a BoundZTransportFunctional,
    arena: &'a ExprArenaWire,
}

impl Canonical for FunctionalField<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        let functional = self.functional;
        Wire(&functional.derivation().to_record()).encode(out);
        Wire(&ZTransportQueryWire::from_query(functional.derivation().query())).encode(out);
        Wire(self.arena).encode(out);
        out.word(u64::from(functional.root().raw()));
        if let Ok(canonical) = functional.catalog().canonicalized() {
            variant(out, "canonical");
            Wire(&EvidenceCatalogWire::from_catalog(&canonical)).encode(out);
        } else {
            variant(out, "declared");
            Wire(&EvidenceCatalogWire::from_catalog(functional.catalog())).encode(out);
        }
        let cited: Vec<u64> =
            functional.cited_regimes().iter().map(|regime| u64::from(regime.raw())).collect();
        out.word_set(cited);
    }
}

/// Exact transport data: the content identity of every law in order, and the support bound.
struct DataField<'a>(&'a ExactTransportData);

impl Canonical for DataField<'_> {
    fn encode(&self, out: &mut CanonicalWriter) {
        crate::analysis::supplied_identity::encode_exact_transport_data(out, self.0);
    }
}

#[cfg(test)]
mod site_tests {
    use antecedent_core::SemanticDigest;

    use super::*;
    use crate::analysis::z_transport::tests::fixture_two_laws;
    use crate::identity_laws::{bit_exact, injective};

    fn identity(
        reverse_laws: bool,
        max_fraction: f64,
        decision_threshold: Option<f64>,
    ) -> SemanticDigest {
        let ctx = ExecutionContext::for_tests(0);
        let (diagram, functional, data, _) = fixture_two_laws(false);
        let data = if reverse_laws {
            let mut laws = data.laws().to_vec();
            laws.reverse();
            ExactTransportData::try_new(laws, data.max_support_rows()).unwrap()
        } else {
            data
        };
        compile_z_transport_mechanism_sensitivity(
            diagram,
            functional,
            data,
            max_fraction,
            decision_threshold,
            &ctx,
        )
        .unwrap()
        .lowered()
        .identity()
    }

    /// `compile_z_transport_mechanism_sensitivity`: the diagram and the arena enter by wires
    /// encoded before the question (an input that does not encode refuses the compile, so no
    /// error text is hashed); the laws' content identities are ordered (the provider takes each
    /// coordinate's domain order from the first law listing it); the bound and the optional
    /// threshold (presence word) by their bits.
    #[test]
    fn site_z_transport_sensitivity_reads_every_declared_input() {
        #[derive(Clone, Copy, Debug, PartialEq)]
        struct Key {
            reverse: bool,
            fraction: u64,
            threshold: Option<u64>,
        }
        let cases = [
            Key { reverse: false, fraction: 0.1_f64.to_bits(), threshold: None },
            Key { reverse: false, fraction: 0.1_f64.to_bits(), threshold: None },
            Key { reverse: true, fraction: 0.1_f64.to_bits(), threshold: None },
            Key { reverse: false, fraction: 0.2_f64.to_bits(), threshold: None },
            Key { reverse: false, fraction: 0.1_f64.to_bits(), threshold: Some(0.0_f64.to_bits()) },
            Key { reverse: false, fraction: 0.1_f64.to_bits(), threshold: Some(0.5_f64.to_bits()) },
        ];
        injective(
            &cases,
            |key| *key,
            |key| {
                Some(identity(
                    key.reverse,
                    f64::from_bits(key.fraction),
                    key.threshold.map(f64::from_bits),
                ))
            },
        );
        bit_exact(|fraction| Some(identity(false, fraction, None)));
    }
}
