//! Mechanism selection of a graphical causal model as a compiled program family.
//!
//! A DAG, the candidate families and the selection options (per-node constraints and the
//! validation-split design) are everything the selection reads besides the rows. Compiling
//! them binds their digest into a six-layer program under the `GcmMechanismSelection` route.
//! Running passes the support gate of the route's unit and then selects and fits each node's
//! mechanism with `MechanismRegistry::assign_and_fit_with_in_kernel` under the caller's execution
//! context, the call the direct entry makes, so the fitted model and the selection record are
//! the direct path's.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_data::TabularData;
use antecedent_graph::Dag;
use antecedent_model::{MechanismRegistry, SelectionOptions};

use super::{KernelProgram, KernelProgramShape, KernelRealization};
use crate::analysis::Study;
use crate::analysis::supplied_identity::Canonical;
use crate::error::CausalError;
use crate::gcm::FittedGcm;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

const MECHANISM_SELECTION: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::GcmMechanismSelection,
    plan_id: "gcm.mechanism_selection",
    functional: FunctionalKind::PropagatedChain,
    evaluator: "gcm_mechanism_selection_held_out_score",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::Observations,
    graph_class: "dag",
    data: DataClassification::Tabular,
    design: "each node's candidate families scored on the same held-out folds of one table",
};

/// The declared selection: the graph, the registry and the options, over the rows it reads.
#[derive(Clone, Debug)]
struct SelectionInput<'a> {
    graph: Dag,
    data: &'a TabularData,
    registry: MechanismRegistry,
    options: SelectionOptions,
    /// Whether the caller declared its own registry and options.
    custom: bool,
}

/// A compiled mechanism selection: the declaration and the program that binds it.
#[derive(Clone, Debug)]
pub struct CompiledGcmMechanismSelection<'a> {
    program: KernelProgram<SelectionInput<'a>>,
}

/// The canonical bytes of the declared selection: the node labels and sorted directed edges
/// of the graph, then the candidate families of each node type in their listing order (ties
/// keep it), then the options.
fn canonical(
    graph: &Dag,
    registry: &MechanismRegistry,
    options: &SelectionOptions,
    custom: bool,
) -> Vec<u8> {
    let mut writer = CanonicalWriter::new("antecedent.gcm.mechanism_selection.v1");
    writer.word(u64::from(custom));
    writer.word(graph.node_count() as u64);
    let edges = graph.directed_edge_pairs_sorted();
    writer.word(edges.len() as u64);
    for (from, to) in edges {
        writer.word(u64::from(from)).word(u64::from(to));
    }
    Canonical::encode(graph.nodes(), &mut writer);
    for families in [&registry.continuous, &registry.discrete] {
        writer.word(families.len() as u64);
        for family in families.iter() {
            writer.text(&format!("{family:?}"));
        }
    }
    // The constraints and split design are plain data of ordered fields, so their derived
    // debug rendering is a faithful, ordered encoding.
    writer.text(&format!("{options:?}"));
    writer.finish().to_vec()
}

impl Study {
    /// Compile the selection and fit of one mechanism per node of `graph` on `data` under the
    /// `GcmMechanismSelection` route. `selection` names the registry and options when the
    /// caller declared its own, and otherwise the standard registry and the default options
    /// are declared. Compiling executes nothing.
    ///
    /// # Errors
    ///
    /// Compiling from inside a lowered dispatch, or cancellation.
    pub fn compile_gcm_mechanism_selection<'a>(
        graph: Dag,
        data: &'a TabularData,
        selection: Option<(&MechanismRegistry, &SelectionOptions)>,
        ctx: &ExecutionContext,
    ) -> Result<CompiledGcmMechanismSelection<'a>, CausalError> {
        let custom = selection.is_some();
        let (registry, options) = match selection {
            Some((registry, options)) => (registry.clone(), options.clone()),
            None => (MechanismRegistry::standard(), SelectionOptions::default()),
        };
        let bytes = canonical(&graph, &registry, &options, custom);
        let program = KernelProgram::compile(
            &MECHANISM_SELECTION,
            SelectionInput { graph, data, registry, options, custom },
            &bytes,
            ctx,
        )?;
        Ok(CompiledGcmMechanismSelection { program })
    }
}

impl CompiledGcmMechanismSelection<'_> {
    /// The compiled program's plan view, including the support decision of its unit.
    #[must_use]
    pub fn plan_view(&self) -> PlanView {
        self.program.view()
    }

    /// Every layer of the compiled program.
    #[must_use]
    pub fn lowered(&self) -> &LoweredProgram {
        self.program.program_layers()
    }

    /// Pass the support gate, select and fit each node's mechanism on the declared graph and
    /// rows, polling the caller's cancellation, as `fit_gcm_polled` does.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the unit is not
    /// supported, the fitting failures of the selection, and cancellation before a node,
    /// candidate or validation fold.
    pub fn fit(&self, ctx: &ExecutionContext) -> Result<FittedGcm, CausalError> {
        let publication = self.program.gate(ctx).map_err(CausalError::from)?;
        let input = self.program.input();
        publication.finish(crate::gcm::fit_declared_selection(
            input.graph.clone(),
            input.data,
            &input.registry,
            &input.options,
            input.custom,
            ctx,
        ))
    }
}
