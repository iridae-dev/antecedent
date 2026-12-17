//! Exact and empirical single-source z-transport as a compiled program family.
//!
//! A checked z-transport formula (a functional bound to the evidence catalog by
//! `antecedent_identify::bind_z_transport_catalog`), the source laws it cites, the treatment
//! request and the evaluation limits are everything `StudyBuilder::z_transport` and
//! `StudyBuilder::z_transport_empirical` take. Compiling prepares them exactly as those entries
//! do and binds the digest of the checked derivation, the catalog, every law's content identity,
//! the request and the limits into a six-layer program under the `ZTransportEstimate` route.
//! Every estimate then calls the very `PreparedZTransport` method the direct path calls (the
//! exact point, the percentile or posterior interval of an empirical table, and the two
//! combinations of separately prepared components), so the distribution, the interval and its
//! reason are the direct path's bit for bit.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::DataClassification;
use antecedent_core::{CanonicalEncode, CanonicalWriter, ExecutionContext, canonical_order};
use antecedent_estimate::BayesianTransportLawProvider;
use antecedent_expr::{Assignment, ExactEvaluationLimits, ExactTransportData};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::BoundZTransportFunctional;
use antecedent_io::IoError;
use antecedent_io::expr_arena_to_wire;
use antecedent_io::transport_query_wire::ZTransportQueryWire;

use super::{KernelProgram, KernelProgramShape, KernelRealization, io_refusal};
use crate::analysis::supplied_identity::{Canonical, SetOf, Wire, encoded};
use crate::analysis::{PreparedZTransport, Study, StudyBuilder, ZTransportResult};
use crate::error::CausalError;
use crate::planner::PlanView;
use crate::planner::lowered::{
    EvidenceRole, FunctionalKind, LoweredProgram, ProgramCell, UncertaintyReading,
};

/// Exact laws: the identified target law, point only.
const EXACT: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ZTransportEstimate,
    plan_id: "transport.z_transport.exact",
    functional: FunctionalKind::InterventionalDistribution,
    evaluator: "checked_z_transport_formula_exact_evaluation",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::None,
    role: EvidenceRole::TransportSource,
    graph_class: "selection_admg",
    data: DataClassification::MultiEnvironment,
    design: "checked single-source z-transport formula evaluated over the source laws it cites",
};

/// Empirical tables: the plug-in point with a nominal resampling or posterior interval whose
/// coverage is not measured.
const EMPIRICAL: KernelProgramShape = KernelProgramShape {
    cell: ProgramCell::ZTransportEstimate,
    plan_id: "transport.z_transport.empirical_plugin",
    functional: FunctionalKind::InterventionalDistribution,
    evaluator: "checked_z_transport_formula_empirical_plugin",
    realization: KernelRealization::Exact,
    uncertainty: UncertaintyReading::Sampling,
    role: EvidenceRole::TransportSource,
    graph_class: "selection_admg",
    data: DataClassification::MultiEnvironment,
    design: "checked single-source z-transport formula evaluated over counted source tables",
};

/// A compiled single-source z-transport: the prepared checked formula and the program that
/// binds it.
#[derive(Clone, Debug)]
pub struct CompiledZTransport {
    program: KernelProgram<PreparedZTransport>,
}

/// The digest of the checked selection diagram, the checked derivation (its record, its query
/// and its expression arena), the provider-bound formula (its arena and root), the catalog the
/// formula is bound to, the cited regimes, every law's content identity, the request and the
/// limits. The graph enters by its canonical identity (sorted edge lists) and the selection
/// targets as a set; the catalog by its own canonical encoding, whose environments, regimes and
/// bindings are sets; the derivation's record, query and arenas by their wire forms, whose
/// arenas list nodes in their interned order; the request in the order the assignment keeps it
/// (sorted by variable), each value by its canonical encoding. An arena that does not encode
/// refuses the compile.
fn canonical(
    prepared: &PreparedZTransport,
    request: &Assignment,
    limits: ExactEvaluationLimits,
    empirical: bool,
) -> Result<[u8; 32], IoError> {
    let functional = prepared.functional();
    let derivation = functional.derivation();
    let mut writer = CanonicalWriter::new("antecedent.z_transport.compiled_input.v2");
    writer.text(if empirical { "empirical" } else { "exact" });
    let diagram = prepared.diagram();
    Canonical::encode(diagram.causal_graph(), &mut writer);
    // A set: identification reads the selection targets as a node set.
    SetOf(diagram.selection_targets()).encode(&mut writer);
    Canonical::encode(&Wire(&derivation.to_record()), &mut writer);
    Canonical::encode(&Wire(&ZTransportQueryWire::from_query(derivation.query())), &mut writer);
    write_arena(&mut writer, derivation.arena())?;
    write_arena(&mut writer, functional.arena())?;
    writer.word(u64::from(functional.root().raw()));
    CanonicalEncode::encode(functional.catalog(), &mut writer);
    writer.word_set(functional.cited_regimes().iter().map(|r| u64::from(r.raw())).collect());
    let data = prepared.data();
    crate::analysis::supplied_identity::encode_exact_transport_data(&mut writer, data);
    // The assignment keeps one value per variable, so no two entries tie on their variable.
    let entries = canonical_order::by_unique_key(
        request.entries().iter().collect::<Vec<_>>(),
        |(variable, _)| *variable,
    )
    .map_err(|_| {
        IoError::Convert("z_transport.compile: the request assigns one variable twice".to_owned())
    })?;
    writer.ordered_items(&entries, |writer, (variable, value)| {
        CanonicalEncode::encode(variable, writer);
        CanonicalEncode::encode(value, writer);
    });
    writer.word(limits.operations as u64).word(limits.depth as u64);
    Ok(writer.finish())
}

/// The identity of a composition of two prepared formulas: each by the digest of its compiled
/// input (see [`canonical`]) and the atom bound.
fn composition_question(
    tag: &str,
    left: &PreparedZTransport,
    right: &PreparedZTransport,
    max_atoms: usize,
) -> Result<[u8; 32], IoError> {
    let input = |prepared: &PreparedZTransport| {
        let (request, limits, empirical) = prepared.compile_binding();
        canonical(prepared, request, limits, empirical)
    };
    let mut d = crate::analysis::supplied_identity::Declaration::new(tag);
    d.field("left", &crate::analysis::supplied_identity::Digest(input(left)?))
        .field("right", &crate::analysis::supplied_identity::Digest(input(right)?))
        .field("max_atoms", &max_atoms);
    Ok(d.finish())
}

/// An expression arena by its wire form.
fn write_arena(
    writer: &mut CanonicalWriter,
    arena: &antecedent_expr::CausalExprArena,
) -> Result<(), IoError> {
    Canonical::encode(&Wire(&expr_arena_to_wire(arena)?), writer);
    Ok(())
}

fn compile_refusal(error: &CausalError) -> IoError {
    IoError::Convert(format!("z_transport.compile: {error}"))
}

fn compile(
    prepared: PreparedZTransport,
    ctx: &ExecutionContext,
) -> Result<CompiledZTransport, IoError> {
    antecedent_estimate::refuse_cancelled(ctx, "z-transport compile").map_err(IoError::from)?;
    let (request, limits, empirical) = prepared.compile_binding();
    let shape = if empirical { &EMPIRICAL } else { &EXACT };
    // A graph or wire without a canonical encoding refuses the compile (`encoded`).
    let bytes = encoded(shape.plan_id, || canonical(&prepared, request, limits, empirical))
        .map_err(|error| compile_refusal(&error))??;
    let program = KernelProgram::compile(shape, prepared, &bytes, ctx)
        .map_err(|error| compile_refusal(&error))?;
    Ok(CompiledZTransport { program })
}

impl Study {
    /// Prepare a checked z-transport formula over exact laws or empirical tables, as
    /// `StudyBuilder::z_transport` does, and compile it under the `ZTransportEstimate` route.
    /// Compiling evaluates nothing.
    ///
    /// # Errors
    ///
    /// The refusals of `StudyBuilder::z_transport`, compiling from inside a lowered dispatch,
    /// or cancellation.
    pub fn compile_z_transport(
        diagram: SelectionDiagram,
        functional: BoundZTransportFunctional,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<CompiledZTransport, IoError> {
        let prepared = StudyBuilder::z_transport(diagram, functional, data, request, limits, ctx)?;
        compile(prepared, ctx)
    }

    /// Prepare an empirical plug-in evaluation whose every law carries counts, as
    /// `StudyBuilder::z_transport_empirical` does, and compile it under the `ZTransportEstimate`
    /// route. Compiling evaluates nothing.
    ///
    /// # Errors
    ///
    /// The refusals of `StudyBuilder::z_transport_empirical`, compiling from inside a lowered
    /// dispatch, or cancellation.
    pub fn compile_z_transport_empirical(
        diagram: SelectionDiagram,
        functional: BoundZTransportFunctional,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<CompiledZTransport, IoError> {
        let prepared =
            StudyBuilder::z_transport_empirical(diagram, functional, data, request, limits, ctx)?;
        compile(prepared, ctx)
    }
}

impl CompiledZTransport {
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

    /// The prepared checked formula the program binds, for export, sensitivity and inspection.
    #[must_use]
    pub fn prepared(&self) -> &PreparedZTransport {
        self.program.input()
    }

    fn gate(&self, ctx: &ExecutionContext) -> Result<super::ProgramPublication, IoError> {
        self.program.gate(ctx).map_err(|refusal| io_refusal(&refusal))
    }

    /// Pass the support gate and evaluate the frozen formula, as `PreparedZTransport::estimate`
    /// does: exact laws stay point-only, and counted tables attach the nominal percentile
    /// bootstrap.
    ///
    /// # Errors
    ///
    /// The support refusal (`not_supported`) in a release build when the
    /// unit is not supported, and the refusals of the evaluation.
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<ZTransportResult, IoError> {
        let publication = self.gate(ctx)?;
        publication.finish(self.prepared().estimate_with(None, 0, ctx).map(|result| {
            result.with_publication_unit(crate::support::UnitId::new(
                "design_based.z_transport_estimate",
            ))
        }))
    }

    /// Pass the support gate and attach a finite-discrete posterior interval instead of the
    /// percentile bootstrap, as `PreparedZTransport::estimate_bayesian` does.
    ///
    /// # Errors
    ///
    /// As [`Self::estimate`].
    pub fn estimate_bayesian(
        &self,
        provider: BayesianTransportLawProvider,
        draws: u32,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        let publication = self.gate(ctx)?;
        publication.finish(self.prepared().estimate_with(Some(provider), draws, ctx).map(
            |result| {
                result.with_publication_unit(crate::support::UnitId::new(
                    "design_based.z_transport_estimate",
                ))
            },
        ))
    }

    /// Pass the support gate of both programs and combine two separately compiled formulas
    /// whose outcome and treatment sets lie in disconnected components of the checked graph, as
    /// `PreparedZTransport::estimate_independent_components` does.
    ///
    /// # Errors
    ///
    /// As [`Self::estimate`], and the refusals of the combination.
    pub fn estimate_independent_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        Self::combine_independent_components(left.prepared(), right.prepared(), max_atoms, ctx)
    }

    pub(in crate::analysis) fn combine_independent_components(
        left: &PreparedZTransport,
        right: &PreparedZTransport,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        // Both checked inputs have this same route. One decision admits both.
        let _input_admission = crate::analysis::program_handle::gate_named_program(
            ctx,
            EXACT.cell.plan_route().as_str(),
        )
        .map_err(|refusal| io_refusal(&refusal))?;
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::ZTransportIndependentComponents,
            antecedent_core::reason_details::z_transport_composition::INDEPENDENT_COMPONENTS,
            composition_question(
                "antecedent.transport.z_transport_independent_components.v2",
                left,
                right,
                max_atoms,
            )?,
        )
        .map_err(|refusal| io_refusal(&refusal))?;
        let route =
            crate::planner::lowered::ProgramCell::ZTransportIndependentComponents.plan_route();
        let unit = crate::support::UnitId::new(route.unit().unwrap_or(route.as_str()));
        publication.finish(
            PreparedZTransport::combine_independent_components(left, right, max_atoms, &scoped)
                .map(|result| result.with_composition_unit(unit)),
        )
    }

    /// Pass the support gate of both programs and combine two separately compiled factors whose
    /// outcomes m-separate given the union of their treatments, as
    /// `PreparedZTransport::estimate_intervention_factorized_components` does.
    ///
    /// # Errors
    ///
    /// As [`Self::estimate`], and the refusals of the combination.
    pub fn estimate_intervention_factorized_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        Self::combine_factorized_components(left.prepared(), right.prepared(), max_atoms, ctx)
    }

    pub(in crate::analysis) fn combine_factorized_components(
        left: &PreparedZTransport,
        right: &PreparedZTransport,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        // Both checked inputs have this same route. One decision admits both.
        let _input_admission = crate::analysis::program_handle::gate_named_program(
            ctx,
            EXACT.cell.plan_route().as_str(),
        )
        .map_err(|refusal| io_refusal(&refusal))?;
        let (scoped, publication) = crate::analysis::supplied_terminal::enter_family(
            ctx,
            crate::planner::lowered::ProgramCell::ZTransportFactorizedComponents,
            antecedent_core::reason_details::z_transport_composition::INTERVENTION_FACTORIZED_COMPONENTS,
            composition_question(
                "antecedent.transport.z_transport_intervention_factorized_components.v2",
                left,
                right,
                max_atoms,
            )?,
        )
        .map_err(|refusal| io_refusal(&refusal))?;
        let route =
            crate::planner::lowered::ProgramCell::ZTransportFactorizedComponents.plan_route();
        let unit = crate::support::UnitId::new(route.unit().unwrap_or(route.as_str()));
        publication.finish(
            PreparedZTransport::combine_factorized_components(left, right, max_atoms, &scoped)
                .map(|result| result.with_composition_unit(unit)),
        )
    }

    /// Rebind fresh laws under the retained checked program, as `PreparedZTransport::refresh`
    /// does, and compile the refreshed formula under the same route.
    ///
    /// # Errors
    ///
    /// The refusals of `PreparedZTransport::refresh`, or of compiling.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        let prepared = self.prepared().refresh(data, ctx)?;
        compile(prepared, ctx)
    }
}

#[cfg(test)]
mod identity_tests {
    use antecedent_core::{Value, VariableId};

    use super::*;
    use crate::analysis::z_transport::tests::{fixture, fixture_two_laws};
    use crate::identity_laws::{all_distinct, set_laws};

    fn prepared() -> (PreparedZTransport, Assignment) {
        let ctx = ExecutionContext::for_tests(0);
        let (diagram, functional, data, request) = fixture(false);
        let limits = ExactEvaluationLimits::default();
        let prepared =
            StudyBuilder::z_transport(diagram, functional, data, request.clone(), limits, &ctx)
                .unwrap();
        (prepared, request)
    }

    fn digest(
        prepared: &PreparedZTransport,
        request: &Assignment,
        limits: ExactEvaluationLimits,
        empirical: bool,
    ) -> [u8; 32] {
        canonical(prepared, request, limits, empirical).unwrap()
    }

    #[test]
    fn the_z_transport_input_identity_is_canonical() {
        let limits = ExactEvaluationLimits::default();
        let (first, request) = prepared();
        let (second, _) = prepared();
        let base = digest(&first, &request, limits, false);
        assert_eq!(base, digest(&second, &request, limits, false), "repeatable");
        assert_ne!(base, digest(&first, &request, limits, true), "a changed provider kind");
        let tighter = ExactEvaluationLimits { operations: limits.operations - 1, ..limits };
        assert_ne!(base, digest(&first, &request, tighter, false), "changed limits");
        let level = |value: f64| {
            let request = Assignment::from_pairs([(VariableId::from_raw(2), Value::f64(value))]);
            digest(&first, &request, limits, false)
        };
        assert_ne!(level(0.0), level(-0.0), "reals by bits");
        assert_ne!(base, level(0.0), "a changed request value");
    }

    #[test]
    fn the_composition_question_is_deterministic_and_binds_the_atom_bound() {
        let (first, _) = prepared();
        let (second, _) = prepared();
        let ask = |max_atoms: usize| {
            composition_question("antecedent.test.composition.v1", &first, &second, max_atoms)
                .unwrap()
        };
        assert_eq!(ask(8), ask(8));
        assert_ne!(ask(8), ask(9));
    }

    #[test]
    fn compiled_refresh_seals_the_retained_preparation() {
        let ctx = ExecutionContext::for_tests(0);
        let (diagram, functional, data, request) = fixture(true);
        let limits = ExactEvaluationLimits { operations: 10_000, ..Default::default() };
        let empirical = Study::compile_z_transport_empirical(
            diagram.clone(),
            functional.clone(),
            data.clone(),
            request.clone(),
            limits,
            &ctx,
        )
        .unwrap();
        let exact =
            Study::compile_z_transport(diagram, functional, data.clone(), request, limits, &ctx)
                .unwrap();
        assert_ne!(empirical.lowered().identity(), exact.lowered().identity());
        for compiled in [&empirical, &exact] {
            let refreshed = compiled.refresh(data.clone(), &ctx).unwrap();
            assert_eq!(compiled.lowered().identity(), refreshed.lowered().identity());
        }
        let (_, _, uncounted, _) = fixture(false);
        assert!(empirical.refresh(uncounted.clone(), &ctx).is_err());
        assert_ne!(
            exact.lowered().identity(),
            exact.refresh(uncounted, &ctx).unwrap().lowered().identity()
        );
    }

    /// `canonical`: the request is a set keyed by variable (the assignment sorts it and keeps
    /// one value per variable); the laws are ordered (the provider takes each coordinate's domain
    /// order from the first law listing it, so the order reaches the evaluation).
    #[test]
    fn site_z_transport_request_is_keyed_and_laws_ordered() {
        let limits = ExactEvaluationLimits::default();
        let ctx = ExecutionContext::for_tests(0);
        let (diagram, functional, data, request) = fixture_two_laws(false);
        let first = StudyBuilder::z_transport(
            diagram.clone(),
            functional.clone(),
            data.clone(),
            request.clone(),
            limits,
            &ctx,
        )
        .unwrap();
        set_laws(&[(2_u32, 0.0), (3, 1.0), (0, 0.5)], |pairs| {
            let request = Assignment::from_pairs(
                pairs
                    .iter()
                    .map(|&(variable, value)| (VariableId::from_raw(variable), Value::f64(value))),
            );
            Some(digest(&first, &request, limits, false))
        });
        let mut laws: Vec<_> = data.laws().to_vec();
        assert!(laws.len() >= 2, "the fixture declares several laws");
        laws.reverse();
        let reversed = ExactTransportData::try_new(laws, data.max_support_rows()).unwrap();
        let prepared_reversed =
            StudyBuilder::z_transport(diagram, functional, reversed, request.clone(), limits, &ctx)
                .unwrap();
        all_distinct(&[
            digest(&first, &request, limits, false),
            digest(&prepared_reversed, &request, limits, false),
        ]);
    }
}
