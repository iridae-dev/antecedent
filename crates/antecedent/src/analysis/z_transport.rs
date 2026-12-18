//! Prepared execution for checked z-transport formulas.
//!
//! This route intentionally has a separate state type from classical transport.
//! It evaluates whichever formula the bounded z-transport derivation checked and
//! bound to the catalog: the registered surrogate formula, a direct source joint
//! under the declared experiment, or a recursive `TRz` formula whose factors cite
//! source experiments and the target's observational joint. The search runs
//! under the z-transport contract's observed-variable and controllable bounds;
//! it is not an unbounded sIDz decision procedure. Separately prepared factors
//! from two sources combine only through the independent-component entry
//! points.
use super::StudyBuilder;
use antecedent_core::{ExecutionContext, TheoremScope};
use antecedent_expr::{
    Assignment, ExactDistribution, ExactEvaluationLimits, ExactEvaluationPlan, ExactTransportData,
    FunctionalProgram, ProgramLimits, ProgramSchema, ProgramVariable,
};
use antecedent_graph::SelectionDiagram;
use antecedent_identify::BoundZTransportFunctional;
use antecedent_io::IoError;
use antecedent_io::z_transport_artifact::{ZTransportArtifactWire, ZTransportConsumeLimits};
use std::sync::Arc;

use super::transport_common::{PERCENTILE_FLOOR, err, estimate_err, is_valid_exact_law};

/// Refuse under a registered reason code with a registered refusal detail and what failed.
fn refused(code: &'static str, detail: &str, explanation: &str) -> IoError {
    IoError::Refused { code, message: format!("{detail}: {explanation}") }
}

/// Prepared exact or empirical evaluation of a checked z-transport formula.
#[derive(Clone, Debug)]
pub struct PreparedZTransport {
    diagram: SelectionDiagram,
    functional: BoundZTransportFunctional,
    program: FunctionalProgram,
    data: ExactTransportData,
    request: Assignment,
    limits: ExactEvaluationLimits,
    plan: ExactEvaluationPlan,
    /// Prepared as an empirical plug-in: every retained law carries counts, and
    /// a refresh keeps that contract.
    empirical: bool,
}

/// Executed point distribution. An empirical cited table may also carry a
/// nominal percentile interval that is not a coverage claim.
#[derive(Clone, Debug)]
pub struct ZTransportResult {
    publication_unit: Option<crate::support::UnitId>,
    distribution: ExactDistribution,
    interval_method: Option<&'static str>,
    interval_reason: &'static str,
    coverage_target: Option<f64>,
    mean_intervals: Vec<(antecedent_core::VariableId, f64, f64)>,
}

impl ZTransportResult {
    /// The capability that published this live result.
    #[must_use]
    pub const fn publication_unit(&self) -> Option<crate::support::UnitId> {
        self.publication_unit
    }

    pub(in crate::analysis) fn with_publication_unit(
        mut self,
        unit: crate::support::UnitId,
    ) -> Self {
        self.publication_unit = Some(unit);
        self
    }

    pub(in crate::analysis) fn with_composition_unit(self, unit: crate::support::UnitId) -> Self {
        #[cfg(feature = "evidence-trace")]
        crate::support::trace_output(|| {
            use antecedent_core::{CanonicalEncode, CanonicalWriter};
            let law = self.distribution();
            let mut writer = CanonicalWriter::new("antecedent.z_transport.composition.v1");
            writer.text(unit.as_str()).word(law.outcomes.len() as u64);
            for outcome in law.outcomes.iter() {
                writer.word(u64::from(outcome.raw()));
            }
            writer.word(law.atoms.len() as u64);
            for (atom, probability) in law.atoms.iter().zip(law.probabilities.iter()) {
                writer.word(atom.len() as u64);
                for value in atom.iter() {
                    value.encode(&mut writer);
                }
                writer.real(*probability);
            }
            writer.word(law.support.len() as u64);
            for premise in law.support.iter() {
                writer
                    .word(u64::from(premise.expression.raw()))
                    .text(premise.status)
                    .opt_real(premise.denominator)
                    .word(premise.assignment.len() as u64);
                for (coordinate, value) in premise.assignment.iter() {
                    writer.word(u64::from(coordinate.raw()));
                    value.encode(&mut writer);
                }
            }
            Some(writer.finish().to_vec())
        });
        self.with_publication_unit(unit)
    }

    /// Target interventional outcome distribution.
    #[must_use]
    pub const fn distribution(&self) -> &ExactDistribution {
        &self.distribution
    }

    /// Interval constructor, or the reason none was published. Callers that
    /// need to tell the two apart read [`Self::interval_method`] and
    /// [`Self::interval_reason`].
    #[must_use]
    pub fn interval_type(&self) -> &'static str {
        self.interval_method.unwrap_or(self.interval_reason)
    }

    /// Interval constructor when an interval is published.
    #[must_use]
    pub const fn interval_method(&self) -> Option<&'static str> {
        self.interval_method
    }

    /// Why the interval is withheld, or why a published interval is uncalibrated.
    #[must_use]
    pub const fn interval_reason(&self) -> &'static str {
        self.interval_reason
    }

    /// Nominal coverage of a published percentile interval.
    #[must_use]
    pub const fn coverage_target(&self) -> Option<f64> {
        self.coverage_target
    }

    /// Pointwise outcome-mean intervals, empty when no interval is published.
    #[must_use]
    pub fn mean_intervals(&self) -> &[(antecedent_core::VariableId, f64, f64)] {
        &self.mean_intervals
    }

    /// Combine two exact component laws whose checked graph components are independent.
    ///
    /// The caller supplies results from separate prepared component proofs. The
    /// output remains point-only; empirical component intervals are refused because
    /// their joint resampling contract is not part of this bounded route.
    ///
    /// # Errors
    /// Returns an error for interval-bearing inputs, overlapping outcomes, malformed
    /// distributions, or a Cartesian product larger than `max_atoms`.
    fn combine_independent_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
    ) -> Result<Self, IoError> {
        if left.interval_method.is_some() || right.interval_method.is_some() {
            return Err(refused(
                antecedent_core::reason_code!("route_not_supported"),
                antecedent_core::reason_details::z_transport_estimate::CROSS_SOURCE_INTERVAL_NOT_SUPPORTED,
                "a component carries an empirical interval, and no joint resampling of two sources is implemented",
            ));
        }
        let first = &left.distribution;
        let second = &right.distribution;
        if max_atoms == 0
            || first.outcomes.iter().any(|outcome| second.outcomes.contains(outcome))
            || !is_valid_exact_law(first)
            || !is_valid_exact_law(second)
        {
            return Err(refused(
                antecedent_core::reason_code!("invalid_argument"),
                antecedent_core::reason_details::z_transport_estimate::INVALID_INDEPENDENT_COMPONENT_LAW,
                "the atom limit is zero, the components share an outcome, or a component law is malformed",
            ));
        }
        let atom_count = first
            .atoms
            .len()
            .checked_mul(second.atoms.len())
            .filter(|count| *count <= max_atoms)
            .ok_or_else(|| {
                refused(
                    antecedent_core::reason_code!("transport_budget_cancel"),
                    antecedent_core::reason_details::z_transport_estimate::COMBINATION_ATOM_LIMIT,
                    &format!(
                        "the product of {} and {} atoms exceeds the limit of {max_atoms}",
                        first.atoms.len(),
                        second.atoms.len()
                    ),
                )
            })?;
        let mut outcomes = first.outcomes.to_vec();
        outcomes.extend(second.outcomes.iter().copied());
        let mut atoms = Vec::with_capacity(atom_count);
        let mut probabilities = Vec::with_capacity(atom_count);
        for (left_atom, left_probability) in first.atoms.iter().zip(first.probabilities.iter()) {
            for (right_atom, right_probability) in
                second.atoms.iter().zip(second.probabilities.iter())
            {
                // Built straight into the shared allocation: the chained slice iterators have an
                // exact length, so no intermediate vector is grown and copied.
                atoms
                    .push(left_atom.iter().chain(right_atom.iter()).cloned().collect::<Arc<[_]>>());
                probabilities.push(left_probability * right_probability);
            }
        }
        let mut support = first.support.to_vec();
        support.extend(second.support.iter().cloned());
        Ok(Self {
            publication_unit: None,
            distribution: ExactDistribution {
                outcomes: outcomes.into(),
                atoms: atoms.into(),
                probabilities: probabilities.into(),
                support: support.into(),
            },
            interval_method: None,
            interval_reason: "no_interval_reported",
            coverage_target: None,
            mean_intervals: Vec::new(),
        })
    }

    /// Export this point result with its checked proof, catalog, and source laws.
    ///
    /// # Errors
    ///
    /// Returns an error if the proof, provider bindings, or artifact cannot be verified.
    pub fn export(&self, prepared: &PreparedZTransport) -> Result<Vec<u8>, IoError> {
        self.export_named(prepared, &[])
    }

    /// [`Self::export`] with the variable name of every graph coordinate bound into the
    /// premises digest, so a consumer can refuse a relabelled frame.
    ///
    /// # Errors
    ///
    /// As [`Self::export`], and a name list that is not one unique non-empty name per node.
    pub fn export_named(
        &self,
        prepared: &PreparedZTransport,
        variable_names: &[String],
    ) -> Result<Vec<u8>, IoError> {
        let wire = antecedent_io::z_transport_artifact::ZTransportArtifactWire::checked(
            &prepared.diagram,
            &prepared.functional,
            &prepared.data,
            &prepared.request,
            prepared.limits,
            &self.distribution,
            &prepared.program,
            variable_names,
        )?;
        wire.export()
    }
}

/// Independently consume a z-transport artifact and recompute its point result.
///
/// # Errors
///
/// Returns an error if the artifact is malformed or its checked result cannot be replayed.
pub fn consume_z_transport_artifact(
    bytes: &[u8],
    ctx: &ExecutionContext,
) -> Result<(SelectionDiagram, ZTransportResult), IoError> {
    consume_z_transport_artifact_with_limits(bytes, ZTransportConsumeLimits::default(), ctx)
}

/// [`consume_z_transport_artifact`] under explicit consumer limits; nothing the
/// artifact stores raises them.
///
/// # Errors
///
/// Returns an error if the artifact is malformed, exceeds the limits, or its
/// checked result cannot be replayed.
pub fn consume_z_transport_artifact_with_limits(
    bytes: &[u8],
    limits: ZTransportConsumeLimits,
    ctx: &ExecutionContext,
) -> Result<(SelectionDiagram, ZTransportResult), IoError> {
    let consumed = ZTransportArtifactWire::consume_with_limits(bytes, limits, ctx)?;
    Ok((
        consumed.diagram,
        ZTransportResult {
            publication_unit: None,
            distribution: consumed.distribution,
            interval_method: None,
            interval_reason: "no_interval_reported",
            coverage_target: None,
            mean_intervals: Vec::new(),
        },
    ))
}

impl PreparedZTransport {
    /// Evaluate two separately prepared formulas and combine them when the
    /// checked graph places their outcome/treatment sets in disconnected
    /// components. Exact laws produce a point-only product distribution.
    ///
    /// # Errors
    /// Refuses graph mismatches, connected/overlapping components, empirical
    /// interval results, cancellation, or a product larger than `max_atoms`.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_z_transport (or Study::compile_z_transport_empirical) and CompiledZTransport::estimate_independent_components, which shares the same exact composition admission"
    )]
    pub fn estimate_independent_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        super::kernel_programs::z_transport::CompiledZTransport::combine_independent_components(
            left, right, max_atoms, ctx,
        )
    }

    /// The evaluation behind [`Self::estimate_independent_components`], called after exact
    /// composition admission.
    pub(crate) fn combine_independent_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        if !same_causal_graph(&left.diagram, &right.diagram)
            || left.functional.derivation().query().target
                != right.functional.derivation().query().target
            || left.functional.derivation().query().source
                == right.functional.derivation().query().source
            || !queries_are_disconnected_components(
                &left.diagram,
                left.functional.derivation().query(),
                right.functional.derivation().query(),
            )
        {
            return Err(components_not_independent(
                "the formulas do not share one graph and target, share a source, or do not lie in disconnected graph components",
            ));
        }
        let left_result = left.estimate_with(None, 0, ctx)?;
        let right_result = right.estimate_with(None, 0, ctx)?;
        ZTransportResult::combine_independent_components(&left_result, &right_result, max_atoms)
    }

    /// Evaluate two separately prepared connected factors and combine them when
    /// their outcomes m-separate given the union of their treatments on the
    /// shared graph, so `P*_x(y)` is their product. Unlike
    /// [`Self::estimate_independent_components`], the outcomes need not lie in
    /// disconnected graph components; a single connected graph whose intervened
    /// outcomes factorize is combined here. Each factor is still one source's
    /// checked point law.
    ///
    /// # Errors
    /// Refuses graph mismatches, a shared source, outcomes that do not factorize
    /// under the intervention, empirical interval results, cancellation, or a
    /// product larger than `max_atoms`.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_z_transport (or Study::compile_z_transport_empirical) and CompiledZTransport::estimate_intervention_factorized_components, which shares the same exact composition admission"
    )]
    pub fn estimate_intervention_factorized_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        super::kernel_programs::z_transport::CompiledZTransport::combine_factorized_components(
            left, right, max_atoms, ctx,
        )
    }

    /// The evaluation behind [`Self::estimate_intervention_factorized_components`], which the
    /// compiled `ZTransportEstimate` route calls after its support gate.
    pub(crate) fn combine_factorized_components(
        left: &Self,
        right: &Self,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        if !same_causal_graph(&left.diagram, &right.diagram)
            || left.functional.derivation().query().target
                != right.functional.derivation().query().target
            || left.functional.derivation().query().source
                == right.functional.derivation().query().source
            || !queries_factorize_under_intervention(
                &left.diagram,
                (left.functional.derivation().query(), &left.request),
                (right.functional.derivation().query(), &right.request),
            )
        {
            return Err(components_not_independent(
                "the formulas do not share one graph and target, share a source, or their outcomes do not factorize under the intervention",
            ));
        }
        let left_result = left.estimate_with(None, 0, ctx)?;
        let right_result = right.estimate_with(None, 0, ctx)?;
        ZTransportResult::combine_independent_components(&left_result, &right_result, max_atoms)
    }

    /// The explicitly limited graph and theorem scope for this prepared route.
    #[must_use]
    pub fn theorem_scope(&self) -> TheoremScope {
        antecedent_core::TheoremScope::z_transportability()
    }

    /// Re-evaluate the frozen functional against retained source laws.
    ///
    /// Exact laws stay point-only. When every cited law carries empirical
    /// counts, an uncalibrated equal-tail percentile bootstrap is attached.
    ///
    /// # Errors
    ///
    /// Returns an error if the checked plan or its evidence cannot be evaluated.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_z_transport (or Study::compile_z_transport_empirical) and CompiledZTransport::estimate, which shares the same exact composition admission"
    )]
    pub fn estimate(&self, ctx: &ExecutionContext) -> Result<ZTransportResult, IoError> {
        self.estimate_with(None, 0, ctx)
    }

    /// Attach a finite-discrete posterior interval instead of the percentile bootstrap.
    ///
    /// The point is still the empirical plug-in. `draws` below the percentile floor
    /// withholds the interval as `insufficient_bootstrap_replicates`.
    ///
    /// # Errors
    ///
    /// Returns an error if the posterior provider cannot evaluate the retained evidence.
    #[deprecated(
        since = "3.1.0",
        note = "use Study::compile_z_transport (or Study::compile_z_transport_empirical) and CompiledZTransport::estimate_bayesian, which shares the same exact composition admission"
    )]
    pub fn estimate_bayesian(
        &self,
        provider: antecedent_estimate::BayesianTransportLawProvider,
        draws: u32,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        self.estimate_with(Some(provider), draws, ctx)
    }

    /// The evaluation behind [`Self::estimate`] and [`Self::estimate_bayesian`], which the
    /// compiled `ZTransportEstimate` route calls after its support gate.
    pub(crate) fn estimate_with(
        &self,
        provider: Option<antecedent_estimate::BayesianTransportLawProvider>,
        draws: u32,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "z-transport estimate").map_err(estimate_err)?;
        verify_plan_program(&self.plan, &self.program)?;
        let distribution = self
            .plan
            .evaluate(ctx)
            .map_err(|e| estimate_err(antecedent_estimate::refuse_eval(&e)))?;
        let point_only = |reason: &'static str| ZTransportResult {
            publication_unit: None,
            distribution: distribution.clone(),
            interval_method: None,
            interval_reason: reason,
            coverage_target: None,
            mean_intervals: Vec::new(),
        };
        if !self.empirical {
            return Ok(point_only("no_interval_reported"));
        }
        let options = antecedent_estimate::EmpiricalTableOptions::default();
        let (method, interval) = if let Some(provider) = provider {
            (
                antecedent_estimate::POSTERIOR_EQUAL_TAIL,
                antecedent_estimate::bayesian_z_transport_interval(
                    &self.functional,
                    &self.data,
                    &self.request,
                    self.limits,
                    antecedent_estimate::statistical_transport::BayesianZTransportIntervalOptions {
                        provider,
                        draws,
                        coverage_level: options.coverage_level,
                    },
                    ctx,
                )
                .map_err(estimate_err)?,
            )
        } else {
            (
                antecedent_estimate::PERCENTILE_BOOTSTRAP,
                antecedent_estimate::nominal_z_transport_interval(
                    &self.functional,
                    &self.data,
                    &self.request,
                    self.limits,
                    options.bootstrap_replicates,
                    options.coverage_level,
                    ctx,
                )
                .map_err(estimate_err)?,
            )
        };
        let interval = match interval {
            Ok(interval) => interval,
            Err(reason) => return Ok(point_only(reason)),
        };
        if provider.is_some()
            && let Err(reason) = PERCENTILE_FLOOR.decide(
                interval.replicates_requested,
                interval.replicates_ok,
                interval.replicates_failed,
            )
        {
            return Ok(point_only(reason));
        }
        Ok(ZTransportResult {
            publication_unit: None,
            distribution,
            interval_method: Some(method),
            interval_reason: antecedent_estimate::Z_TRANSPORT_INTERVAL_NOT_MEASURED,
            coverage_target: Some(interval.coverage_target),
            mean_intervals: interval.mean_intervals.to_vec(),
        })
    }

    /// Inputs retained by the prepared plan and sealed into its compiled identity.
    pub(in crate::analysis) const fn compile_binding(
        &self,
    ) -> (&Assignment, ExactEvaluationLimits, bool) {
        (&self.request, self.limits, self.empirical)
    }

    /// Replace providers after revalidating their catalog bindings and compile a
    /// fresh physical plan against the retained checked program.
    ///
    /// # Errors
    ///
    /// Returns an error if the refreshed evidence changes the checked program's bindings.
    pub fn refresh(
        &self,
        data: ExactTransportData,
        ctx: &ExecutionContext,
    ) -> Result<Self, IoError> {
        antecedent_estimate::refuse_cancelled(ctx, "z-transport refresh").map_err(estimate_err)?;
        if self.empirical {
            require_empirical_counts(&data)?;
        }
        let plan = antecedent_estimate::prepare_exact_z_transport(
            &self.functional,
            data.clone(),
            self.request.clone(),
            self.limits,
            ctx,
        )
        .map_err(|e| estimate_err(antecedent_estimate::refuse_eval(&e)))?;
        verify_plan_program(&plan, &self.program)?;
        Ok(Self {
            diagram: self.diagram.clone(),
            functional: self.functional.clone(),
            program: self.program.clone(),
            data,
            request: self.request.clone(),
            limits: self.limits,
            plan,
            empirical: self.empirical,
        })
    }

    /// Return the immutable query, proof and evidence authority used at prepare.
    #[must_use]
    pub fn functional(&self) -> &BoundZTransportFunctional {
        &self.functional
    }

    /// Checked owner for the provider-bound executable expression.
    #[must_use]
    pub fn program(&self) -> &FunctionalProgram {
        &self.program
    }

    /// Retained providers for explicit refresh or inspection.
    #[must_use]
    pub fn data(&self) -> &ExactTransportData {
        &self.data
    }

    /// Checked selection diagram the functional was verified against.
    pub(crate) const fn diagram(&self) -> &SelectionDiagram {
        &self.diagram
    }
}

fn dense_bound(raw: usize) -> Option<antecedent_graph::DenseNodeId> {
    u32::try_from(raw).ok().map(antecedent_graph::DenseNodeId::from_raw)
}

fn same_causal_graph(left: &SelectionDiagram, right: &SelectionDiagram) -> bool {
    let left_graph = left.causal_graph();
    let right_graph = right.causal_graph();
    left_graph.nodes() == right_graph.nodes()
        && (0..left_graph.node_count()).all(|raw| {
            let Some(id) = dense_bound(raw) else {
                return false;
            };
            left_graph.children(id) == right_graph.children(id)
                && left_graph.parents(id) == right_graph.parents(id)
                && left_graph.bidirected_neighbors(id) == right_graph.bidirected_neighbors(id)
        })
}

fn queries_are_disconnected_components(
    diagram: &SelectionDiagram,
    left: &antecedent_identify::ZTransportQuery,
    right: &antecedent_identify::ZTransportQuery,
) -> bool {
    let graph = diagram.causal_graph();
    let mut labels = vec![usize::MAX; graph.node_count()];
    let mut label = 0usize;
    for root in 0..graph.node_count() {
        if labels[root] != usize::MAX {
            continue;
        }
        let Some(root_id) = dense_bound(root) else {
            return false;
        };
        labels[root] = label;
        let mut stack = vec![root_id];
        while let Some(node) = stack.pop() {
            for neighbor in graph
                .children(node)
                .iter()
                .chain(graph.parents(node))
                .chain(graph.bidirected_neighbors(node))
            {
                if labels[neighbor.as_usize()] == usize::MAX {
                    labels[neighbor.as_usize()] = label;
                    stack.push(*neighbor);
                }
            }
        }
        label += 1;
    }
    let component = |query: &antecedent_identify::ZTransportQuery| -> Option<usize> {
        let variables = query.outcomes.iter().chain(query.treatments.iter()).copied();
        let mut found = None;
        for variable in variables {
            let index = graph.nodes().iter().position(|node| {
                matches!(node, antecedent_graph::NodeRef::Static(candidate) if *candidate == variable)
            })?;
            let current = labels[index];
            if found.is_some_and(|previous| previous != current) {
                return None;
            }
            found = Some(current);
        }
        found
    };
    component(left).zip(component(right)).is_some_and(|(a, b)| a != b)
}

/// Whether `P*_x(y_left, y_right) = P*_x(y_left)·P*_x(y_right)` on the shared
/// graph: the two components' outcomes are m-separated given the union of their
/// treatments in the `do`-mutilated ADMG, a treatment both components fix is
/// requested at the same level in each, and each component's own treatments
/// include every union treatment that remains an ancestor of its outcomes
/// after the intervention (so its factor is `P*_x(y_side)`, not a law that
/// marginalizes a treatment the other side fixes). This supports combining one
/// connected factor per source without the outcomes being in disconnected
/// graph components.
fn queries_factorize_under_intervention(
    diagram: &SelectionDiagram,
    (left, left_request): (&antecedent_identify::ZTransportQuery, &Assignment),
    (right, right_request): (&antecedent_identify::ZTransportQuery, &Assignment),
) -> bool {
    use antecedent_graph::{DSeparationWorkspace, NodeRef};
    // A treatment both components intervene on must be requested at one level;
    // the identify-side factorization applies the same level rule.
    let levels = |query: &antecedent_identify::ZTransportQuery, request: &Assignment| {
        query
            .treatments
            .iter()
            .filter_map(|variable| {
                request.get(*variable).map(|value| antecedent_core::InterventionAssignment {
                    variable: *variable,
                    value: value.clone(),
                })
            })
            .collect::<Vec<_>>()
    };
    let shared_levels_bound = left.treatments.iter().all(|treatment| {
        !right.treatments.contains(treatment)
            || (left_request.get(*treatment).is_some() && right_request.get(*treatment).is_some())
    });
    if !shared_levels_bound
        || antecedent_identify::intervention_levels_conflict(
            &[levels(left, left_request)],
            &levels(right, right_request),
        )
    {
        return false;
    }
    let graph = diagram.causal_graph();
    if graph.nodes().iter().any(|node| !matches!(node, NodeRef::Static(_))) {
        return false;
    }
    let dense = |variable: antecedent_core::VariableId| {
        graph
            .nodes()
            .iter()
            .position(|node| matches!(node, NodeRef::Static(v) if *v == variable))
            .and_then(dense_bound)
    };
    let union = left.treatments.iter().chain(right.treatments.iter()).copied().collect::<Vec<_>>();
    let mut treated_ids = Vec::new();
    for treatment in &union {
        let Some(id) = dense(*treatment) else { return false };
        if !treated_ids.contains(&id) {
            treated_ids.push(id);
        }
    }
    // do(X)-mutilated ADMG: the treatments are exogenous roots.
    let Ok(mutilated) = antecedent_identify::intervention_mutilated_admg(graph, &union) else {
        return false;
    };
    // Every union treatment that still reaches a component's outcomes must be
    // one of that component's own treatments.
    let covers_ancestral_treatments = |query: &antecedent_identify::ZTransportQuery| {
        antecedent_identify::intervention_ancestral_treatments(
            graph,
            &mutilated,
            &union,
            &query.outcomes,
        )
        .is_ok_and(|ancestral| {
            ancestral.iter().all(|treatment| query.treatments.contains(treatment))
        })
    };
    if !covers_ancestral_treatments(left) || !covers_ancestral_treatments(right) {
        return false;
    }
    let mut ws = DSeparationWorkspace::default();
    for left_outcome in left.outcomes.iter().copied() {
        let Some(left_id) = dense(left_outcome) else { return false };
        for right_outcome in right.outcomes.iter().copied() {
            let Some(right_id) = dense(right_outcome) else { return false };
            match mutilated.is_m_separated(left_id, right_id, &treated_ids, &mut ws) {
                Ok(true) => {}
                _ => return false,
            }
        }
    }
    true
}

fn verify_plan_program(
    plan: &ExactEvaluationPlan,
    program: &FunctionalProgram,
) -> Result<(), IoError> {
    if plan.root() != program.mapping().executable || plan.arena() != program.arena() {
        return Err(refused(
            antecedent_core::reason_code!("invalid_argument"),
            antecedent_core::reason_details::z_transport_estimate::PHYSICAL_PLAN_PROGRAM_MISMATCH,
            "the refreshed laws compile a plan other than the retained checked program",
        ));
    }
    Ok(())
}

/// Refuse a law set that is not an empirical plug-in table.
fn require_empirical_counts(data: &ExactTransportData) -> Result<(), IoError> {
    if data.laws().iter().any(|law| law.empirical_counts().is_none()) {
        return Err(refused(
            antecedent_core::reason_code!("transport_missing_provider"),
            antecedent_core::reason_details::z_transport_estimate::EMPIRICAL_COUNTS_REQUIRED,
            "every law of an empirical preparation carries counts",
        ));
    }
    Ok(())
}

/// Refuse two prepared formulas whose product is not certified as the target law.
fn components_not_independent(explanation: &str) -> IoError {
    refused(
        antecedent_core::reason_code!("transport_not_certified"),
        antecedent_core::reason_details::z_transport_estimate::COMPONENTS_NOT_INDEPENDENT,
        explanation,
    )
}

fn checked_program(functional: &BoundZTransportFunctional) -> Result<FunctionalProgram, IoError> {
    // Every environment declares the coordinates it shares with the graph; one
    // schema variable per coordinate, however many populations declare it.
    let variables = functional
        .catalog()
        .environments
        .iter()
        .flat_map(|environment| environment.variables.iter())
        .map(|coordinate| {
            (
                coordinate.variable,
                ProgramVariable {
                    name: Arc::from(antecedent_io::z_transport_artifact::program_variable_name(
                        coordinate.variable,
                    )),
                },
            )
        })
        .collect::<std::collections::BTreeMap<_, _>>();
    let program = FunctionalProgram::new(
        functional.arena().clone(),
        ProgramSchema::new(variables),
        functional.derivation().root(),
        functional.root(),
        ProgramLimits::default(),
    )
    .map_err(|error| err(format!("z_transport.functional_program: {error}")))?;
    program
        .compile()
        .map_err(|error| err(format!("z_transport.functional_program_compile: {error}")))?;
    Ok(program)
}

impl StudyBuilder {
    /// Prepare a point estimator for a checked z-transport formula.
    ///
    /// This entry point accepts exact laws or empirical plugin tables. It does
    /// not support a general bounded sIDz search, interval estimates, or a
    /// `PreparedStudy` artifact/replay contract.
    ///
    /// # Errors
    ///
    /// Returns an error if the theorem proof, program, or provider bindings fail validation.
    pub fn z_transport(
        diagram: SelectionDiagram,
        functional: BoundZTransportFunctional,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedZTransport, IoError> {
        // The bound functional was verified when derived; only its input
        // identity is rechecked here.
        functional.derivation().check_inputs(&diagram, functional.derivation().query())?;
        let plan = antecedent_estimate::prepare_exact_z_transport(
            &functional,
            data.clone(),
            request.clone(),
            limits,
            ctx,
        )
        .map_err(|e| estimate_err(antecedent_estimate::refuse_eval(&e)))?;
        let program = checked_program(&functional)?;
        Ok(PreparedZTransport {
            diagram,
            functional,
            program,
            data,
            request,
            limits,
            plan,
            empirical: false,
        })
    }

    /// Prepare an empirical plugin evaluation, requiring every retained law to
    /// carry empirical counts. Results remain point-only.
    ///
    /// # Errors
    ///
    /// Returns an error if a law lacks empirical counts or preparation fails.
    pub fn z_transport_empirical(
        diagram: SelectionDiagram,
        functional: BoundZTransportFunctional,
        data: ExactTransportData,
        request: Assignment,
        limits: ExactEvaluationLimits,
        ctx: &ExecutionContext,
    ) -> Result<PreparedZTransport, IoError> {
        require_empirical_counts(&data)?;
        let mut prepared = Self::z_transport(diagram, functional, data, request, limits, ctx)?;
        prepared.empirical = true;
        Ok(prepared)
    }
}

#[cfg(test)]
#[allow(deprecated, reason = "tests the deprecated direct evaluation the compiled route calls")]
pub(super) mod tests {
    use super::*;
    use antecedent_core::{
        DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceKind,
        RegimeBinding, RegimeId, RegimeKind, SamplingDesign, Value, VariableCoordinate,
        VariableDomain, VariableId,
    };
    use antecedent_expr::{DiscreteAxis, ExactDiscreteLaw, InterventionAssignment, LawTolerance};
    use antecedent_graph::{Admg, DenseNodeId};
    use antecedent_identify::{
        SidLimits, TwoSourceZTransportDecision, TwoSourceZTransportQuery, ZTransportQuery,
        ZTransportResult as Identified, ZTransportSourceSpec, bind_z_transport_catalog,
        decide_two_source_z_transport, decide_z_transport_with_catalog, identify_z_transport,
    };
    use std::sync::Arc;

    /// The checked surrogate fixture: diagram, bound functional, laws and request. Shared with
    /// the compiled family's identity tests.
    pub(in crate::analysis) fn fixture(
        empirical: bool,
    ) -> (SelectionDiagram, BoundZTransportFunctional, ExactTransportData, Assignment) {
        fixture_with_environments(empirical, false)
    }

    /// `dual_environments` declares the same coordinates for the target
    /// population too, the natural catalog shape.
    #[allow(
        clippy::too_many_lines,
        reason = "builds the catalog, selection diagram and exact laws of one fixture variant, each depending on the environment flags"
    )]
    fn fixture_with_environments(
        empirical: bool,
        dual_environments: bool,
    ) -> (SelectionDiagram, BoundZTransportFunctional, ExactTransportData, Assignment) {
        let mut graph = Admg::with_variables(4);
        for (from, to) in [(0, 1), (1, 2), (2, 3), (0, 3)] {
            graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
        }
        for (a, b) in [(0, 3), (1, 3), (1, 2)] {
            graph.insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
        }
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let (w, z, x, y) = (
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            VariableId::from_raw(2),
            VariableId::from_raw(3),
        );
        let query = ZTransportQuery {
            outcomes: Arc::from([y]),
            treatments: Arc::from([x]),
            controllable: Arc::from([z]),
            experiment_assignment: Arc::from([antecedent_core::InterventionAssignment {
                variable: z,
                value: Value::Bool(false),
            }]),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let Identified::Identified(proof) = identify_z_transport(
            &diagram,
            &query,
            SidLimits::default(),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap() else {
            panic!("fixture proof")
        };
        let coordinates = [w, z, x, y].map(|variable| VariableCoordinate {
            variable,
            domain: VariableDomain::Binary,
            unit: None,
        });
        let mut environments = vec![
            Environment::try_new("source", coordinates.clone(), Arc::<[VariableId]>::from([]))
                .unwrap(),
        ];
        if dual_environments {
            environments.push(
                Environment::try_new("target", coordinates, Arc::<[VariableId]>::from([])).unwrap(),
            );
        }
        let measured: Arc<[VariableId]> = Arc::from([w, z, x, y]);
        let regimes = [false, true].map(|level| {
            antecedent_core::EvidenceRegime::try_new(
                RegimeId::from_raw(u32::from(level)),
                RegimeKind::Experimental,
                EvidenceKind::Available,
                [z],
                [antecedent_core::InterventionAssignment {
                    variable: z,
                    value: Value::Bool(level),
                }],
                Arc::clone(&measured),
                "source",
                DistributionAvailability::Joint,
            )
            .unwrap()
        });
        let bindings = [false, true].map(|level| RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(u32::from(level)),
            snapshot_identity: Arc::from(format!("do-z-{}", u8::from(level))),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        });
        let catalog = EvidenceCatalog::try_new(environments, regimes, bindings, None).unwrap();
        let functional = bind_z_transport_catalog(&diagram, &query, &proof, &catalog).unwrap();
        let mut probabilities = Vec::with_capacity(8);
        let mut counts = Vec::with_capacity(8);
        for wv in [false, true] {
            for xv in [false, true] {
                for yv in [false, true] {
                    let p = (if wv { 0.25_f64 } else { 0.75 })
                        * (if xv { 0.35_f64 } else { 0.65 })
                        * (if yv == xv { 0.80_f64 } else { 0.20 });
                    probabilities.push(p);
                    counts.push(quantized_count(p));
                }
            }
        }
        if empirical {
            let total = counts.iter().sum::<u64>() as f64;
            probabilities = counts.iter().map(|count| *count as f64 / total).collect();
        }
        let mut law = ExactDiscreteLaw::try_new(
            "source",
            RegimeId::from_raw(0),
            [InterventionAssignment::concrete(z, Value::Bool(false))],
            [w, x, y].map(|variable| DiscreteAxis {
                variable,
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            }),
            probabilities,
            "do-z-0",
            LawTolerance::default(),
        )
        .unwrap();
        if empirical {
            law = law.with_empirical_counts(counts).unwrap();
        }
        let data = ExactTransportData::try_new([law], 128).unwrap();
        let assignment = Assignment::from_pairs([(x, Value::Bool(false))]);
        (diagram, functional, data, assignment)
    }

    /// [`fixture`] with the second experimental law (`do(z = true)`) beside the first, so the
    /// order of the declared laws is observable.
    pub(in crate::analysis) fn fixture_two_laws(
        empirical: bool,
    ) -> (SelectionDiagram, BoundZTransportFunctional, ExactTransportData, Assignment) {
        let (diagram, functional, data, assignment) = fixture(empirical);
        let first = data.laws()[0].clone();
        let (z, w, x, y) = (
            VariableId::from_raw(1),
            VariableId::from_raw(0),
            VariableId::from_raw(2),
            VariableId::from_raw(3),
        );
        let second = ExactDiscreteLaw::try_new(
            "source",
            RegimeId::from_raw(1),
            [InterventionAssignment::concrete(z, Value::Bool(true))],
            [w, x, y].map(|variable| DiscreteAxis {
                variable,
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            }),
            first.probabilities().to_vec(),
            "do-z-1",
            LawTolerance::default(),
        )
        .unwrap();
        let data = ExactTransportData::try_new([first, second], data.max_support_rows()).unwrap();
        (diagram, functional, data, assignment)
    }

    fn assertion_combine_independent_components(
        left: &PreparedZTransport,
        right: &PreparedZTransport,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        if cfg!(feature = "development") {
            PreparedZTransport::estimate_independent_components(left, right, max_atoms, ctx)
        } else {
            PreparedZTransport::combine_independent_components(left, right, max_atoms, ctx)
        }
    }

    fn assertion_combine_factorized_components(
        left: &PreparedZTransport,
        right: &PreparedZTransport,
        max_atoms: usize,
        ctx: &ExecutionContext,
    ) -> Result<ZTransportResult, IoError> {
        if cfg!(feature = "development") {
            PreparedZTransport::estimate_intervention_factorized_components(
                left, right, max_atoms, ctx,
            )
        } else {
            PreparedZTransport::combine_factorized_components(left, right, max_atoms, ctx)
        }
    }

    fn independent_component(
        graph: &SelectionDiagram,
        population: &str,
        treatment: VariableId,
        outcome: VariableId,
        treatment_level: bool,
        probability_true: f64,
        checked_proof: Option<&antecedent_identify::ZTransportDerivation>,
    ) -> PreparedZTransport {
        let coordinates = graph
            .causal_graph()
            .nodes()
            .iter()
            .filter_map(|node| match node {
                antecedent_graph::NodeRef::Static(variable) => Some(*variable),
                _ => None,
            })
            .map(|variable| VariableCoordinate {
                variable,
                domain: VariableDomain::Binary,
                unit: None,
            })
            .collect::<Vec<_>>();
        let regime = antecedent_core::EvidenceRegime::try_new(
            RegimeId::from_raw(u32::from(treatment_level)),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [treatment],
            [antecedent_core::InterventionAssignment {
                variable: treatment,
                value: Value::Bool(treatment_level),
            }],
            [outcome],
            population,
            DistributionAvailability::Joint,
        )
        .unwrap();
        let catalog = EvidenceCatalog::try_new(
            [
                Environment::try_new("alpha", coordinates.clone(), []).unwrap(),
                Environment::try_new("beta", coordinates.clone(), []).unwrap(),
                Environment::try_new("target", coordinates, []).unwrap(),
            ],
            [regime],
            [RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(u32::from(treatment_level)),
                snapshot_identity: Arc::from(format!("{population}-joint-{treatment_level}")),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            }],
            None,
        )
        .unwrap();
        let query = ZTransportQuery {
            outcomes: Arc::from([outcome]),
            treatments: Arc::from([treatment]),
            controllable: Arc::from([treatment]),
            experiment_assignment: Arc::from([antecedent_core::InterventionAssignment {
                variable: treatment,
                value: Value::Bool(treatment_level),
            }]),
            source: Arc::from(population),
            target: Arc::from("target"),
        };
        let proof = if let Some(proof) = checked_proof {
            proof.clone()
        } else {
            let antecedent_identify::ZTransportDecision::Identified(proof) =
                decide_z_transport_with_catalog(
                    graph,
                    &query,
                    &catalog,
                    SidLimits::default(),
                    &ExecutionContext::for_tests(0),
                )
                .unwrap()
            else {
                panic!("component joint intervention must identify");
            };
            *proof
        };
        let functional = bind_z_transport_catalog(graph, &query, &proof, &catalog).unwrap();
        let law = ExactDiscreteLaw::try_new(
            population,
            RegimeId::from_raw(u32::from(treatment_level)),
            [InterventionAssignment::concrete(treatment, Value::Bool(treatment_level))],
            [DiscreteAxis {
                variable: outcome,
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            }],
            [1.0 - probability_true, probability_true],
            format!("{population}-joint-{treatment_level}"),
            LawTolerance::default(),
        )
        .unwrap();
        let data = ExactTransportData::try_new([law], 8).unwrap();
        StudyBuilder::z_transport(
            graph.clone(),
            functional,
            data,
            Assignment::from_pairs([(treatment, Value::Bool(treatment_level))]),
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(0),
        )
        .unwrap()
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "enumerates the exact disconnected SCM, executes the complementary sources and compares the joint target effect with the enumeration"
    )]
    fn complementary_source_components_execute_the_exact_joint_target_effect() {
        crate::evidence_unit!("capability", "structural.z_transport_independent_components");
        // Exact disconnected SCM: U1,U2 are independent Uniform(0,1),
        // Z=1[U1 < 0.25 + 0.45 W], Y=1[U2 < 0.60 - 0.20 X].
        // Under the joint 0→1 contrast, E[Z+Y] changes by 0.45-0.20=0.25.
        let mut graph = Admg::with_variables(4);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(3)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let component_proofs = |level: bool| {
            let make_catalog = |population: &str, treatment: VariableId, outcome: VariableId| {
                let coordinates = [0, 1, 2, 3].map(|variable| VariableCoordinate {
                    variable: VariableId::from_raw(variable),
                    domain: VariableDomain::Binary,
                    unit: None,
                });
                let regime = antecedent_core::EvidenceRegime::try_new(
                    RegimeId::from_raw(u32::from(level)),
                    RegimeKind::Experimental,
                    EvidenceKind::Available,
                    [treatment],
                    [antecedent_core::InterventionAssignment {
                        variable: treatment,
                        value: Value::Bool(level),
                    }],
                    [outcome],
                    population,
                    DistributionAvailability::Joint,
                )
                .unwrap();
                EvidenceCatalog::try_new(
                    [
                        Environment::try_new("alpha", coordinates.to_vec(), []).unwrap(),
                        Environment::try_new("beta", coordinates.to_vec(), []).unwrap(),
                        Environment::try_new("target", coordinates.to_vec(), []).unwrap(),
                    ],
                    [regime],
                    [RegimeBinding {
                        dataset_identity: None,
                        regime: RegimeId::from_raw(u32::from(level)),
                        snapshot_identity: Arc::from(format!("{population}-{level}")),
                        schema_names: Arc::from([]),
                        sampling: SamplingDesign::Independent,
                        weights: None,
                        dependence: DependenceGroup::IndependentStudies,
                    }],
                    None,
                )
                .unwrap()
            };
            let (w, z, x, y) = (
                VariableId::from_raw(0),
                VariableId::from_raw(1),
                VariableId::from_raw(2),
                VariableId::from_raw(3),
            );
            let source = |population: &str, treatment| ZTransportSourceSpec {
                population: Arc::from(population),
                controllable: Arc::from([treatment]),
                experiment_assignment: Arc::from([antecedent_core::InterventionAssignment {
                    variable: treatment,
                    value: Value::Bool(level),
                }]),
                selection_targets: Arc::from([]),
            };
            let query = TwoSourceZTransportQuery {
                outcomes: Arc::from([z, y]),
                treatments: Arc::from([w, x]),
                target: Arc::from("target"),
                sources: [source("alpha", w), source("beta", x)],
            };
            let alpha = make_catalog("alpha", w, z);
            let beta = make_catalog("beta", x, y);
            let TwoSourceZTransportDecision::CombinedIdentified { components, .. } =
                decide_two_source_z_transport(
                    diagram.causal_graph(),
                    &query,
                    [&alpha, &beta],
                    SidLimits::default(),
                    &ExecutionContext::for_tests(0),
                )
                .unwrap()
            else {
                panic!("complementary joint regimes must identify at level {level}");
            };
            components
        };
        let control_proofs = component_proofs(false);
        let active_proofs = component_proofs(true);
        let alpha_control = independent_component(
            &diagram,
            "alpha",
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            false,
            0.25,
            Some(&control_proofs[0].derivation),
        );
        let beta_control = independent_component(
            &diagram,
            "beta",
            VariableId::from_raw(2),
            VariableId::from_raw(3),
            false,
            0.60,
            Some(&control_proofs[1].derivation),
        );
        let alpha_active = independent_component(
            &diagram,
            "alpha",
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            true,
            0.70,
            Some(&active_proofs[0].derivation),
        );
        let beta_active = independent_component(
            &diagram,
            "beta",
            VariableId::from_raw(2),
            VariableId::from_raw(3),
            true,
            0.40,
            Some(&active_proofs[1].derivation),
        );
        let control = assertion_combine_independent_components(
            &alpha_control,
            &beta_control,
            4,
            &ExecutionContext::for_tests(0),
        )
        .unwrap();
        let active = assertion_combine_independent_components(
            &alpha_active,
            &beta_active,
            4,
            &ExecutionContext::for_tests(0),
        )
        .unwrap();
        assert_eq!(
            control.distribution().outcomes.as_ref(),
            [VariableId::from_raw(1), VariableId::from_raw(3)]
        );
        assert_eq!(control.distribution().atoms.len(), 4);
        let expected = [0.75 * 0.40, 0.75 * 0.60, 0.25 * 0.40, 0.25 * 0.60];
        for (actual, expected) in control.distribution().probabilities.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
        let active_expected = [0.30 * 0.60, 0.30 * 0.40, 0.70 * 0.60, 0.70 * 0.40];
        for (actual, expected) in active.distribution().probabilities.iter().zip(active_expected) {
            assert!((actual - expected).abs() < 1e-12);
        }
        let sum_outcomes = |result: &ZTransportResult| {
            result
                .distribution()
                .atoms
                .iter()
                .zip(result.distribution().probabilities.iter())
                .map(|(atom, probability)| {
                    (atom[0].as_f64().unwrap() + atom[1].as_f64().unwrap()) * probability
                })
                .sum::<f64>()
        };
        let target_effect = sum_outcomes(&active) - sum_outcomes(&control);
        assert!((target_effect - 0.25).abs() < 1e-12, "target effect={target_effect}");
        assert_eq!(control.interval_reason(), "no_interval_reported");
        assert_eq!(control.coverage_target(), None);
        assert!(
            assertion_combine_independent_components(
                &alpha_control,
                &beta_control,
                3,
                &ExecutionContext::for_tests(0),
            )
            .is_err()
        );
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one enumerated structural model (W to Z, X to Y, W with X confounded) built, executed and checked against its exact joint law"
    )]
    fn connected_complementary_sources_execute_the_enumerated_joint_target_effect() {
        crate::evidence_unit!("capability", "structural.z_transport_factorized_components");
        // One connected graph W→Z, X→Y, W↔X (a single component). The arc W↔X is
        // a shared latent that confounds W and X observationally but is cut by
        // do(W, X), so P*_{w,x}(z, y) = P*_w(z)·P*_x(y). Alpha (controls W)
        // supplies the Z factor; beta (controls X) supplies the Y factor.
        //
        // Structural model, enumerated exactly below (no closed form assumed):
        //   U_wx~Bern(0.30), U_z~Bern(0.20), U_y~Bern(0.65) independent,
        //   Z = W xor U_z, Y = X xor U_y (W, X set by the intervention).
        let mut graph = Admg::with_variables(4);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap(); // W→Z
        graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(3)).unwrap(); // X→Y
        graph.insert_bidirected(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap(); // W↔X
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let (w, z, x, y) = (
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            VariableId::from_raw(2),
            VariableId::from_raw(3),
        );
        // Enumerate the SCM under do(W=w, X=x): joint P*(z, y) and each source's
        // cited margin P^alpha_{do W}(z), P^beta_{do X}(y).
        let enumerate = |wv: usize, xv: usize| -> ([[f64; 2]; 2], f64, f64) {
            let (p_wx, p_z, p_y) = (0.30_f64, 0.20_f64, 0.65_f64);
            let mut joint = [[0.0_f64; 2]; 2];
            let (mut alpha_z1, mut beta_y1) = (0.0_f64, 0.0_f64);
            for u_wx in 0..=1usize {
                for u_z in 0..=1usize {
                    for u_y in 0..=1usize {
                        let mass = (if u_wx == 1 { p_wx } else { 1.0 - p_wx })
                            * (if u_z == 1 { p_z } else { 1.0 - p_z })
                            * (if u_y == 1 { p_y } else { 1.0 - p_y });
                        let zv = wv ^ u_z;
                        let yv = xv ^ u_y;
                        joint[zv][yv] += mass;
                        alpha_z1 += mass * (zv as f64);
                        beta_y1 += mass * (yv as f64);
                    }
                }
            }
            (joint, alpha_z1, beta_y1)
        };
        // Drive the connected two-source decision for one intervention level and
        // return the checked component proofs (alpha→Z, beta→Y).
        let component_proofs = |level: bool| {
            let make_catalog = |population: &str, treatment: VariableId, outcome: VariableId| {
                let coordinates = [0, 1, 2, 3].map(|variable| VariableCoordinate {
                    variable: VariableId::from_raw(variable),
                    domain: VariableDomain::Binary,
                    unit: None,
                });
                let regime = antecedent_core::EvidenceRegime::try_new(
                    RegimeId::from_raw(u32::from(level)),
                    RegimeKind::Experimental,
                    EvidenceKind::Available,
                    [treatment],
                    [antecedent_core::InterventionAssignment {
                        variable: treatment,
                        value: Value::Bool(level),
                    }],
                    [outcome],
                    population,
                    DistributionAvailability::Joint,
                )
                .unwrap();
                EvidenceCatalog::try_new(
                    [
                        Environment::try_new("alpha", coordinates.to_vec(), []).unwrap(),
                        Environment::try_new("beta", coordinates.to_vec(), []).unwrap(),
                        Environment::try_new("target", coordinates.to_vec(), []).unwrap(),
                    ],
                    [regime],
                    [RegimeBinding {
                        dataset_identity: None,
                        regime: RegimeId::from_raw(u32::from(level)),
                        snapshot_identity: Arc::from(format!("{population}-{level}")),
                        schema_names: Arc::from([]),
                        sampling: SamplingDesign::Independent,
                        weights: None,
                        dependence: DependenceGroup::IndependentStudies,
                    }],
                    None,
                )
                .unwrap()
            };
            let source = |population: &str, treatment| ZTransportSourceSpec {
                population: Arc::from(population),
                controllable: Arc::from([treatment]),
                experiment_assignment: Arc::from([antecedent_core::InterventionAssignment {
                    variable: treatment,
                    value: Value::Bool(level),
                }]),
                selection_targets: Arc::from([]),
            };
            let query = TwoSourceZTransportQuery {
                outcomes: Arc::from([z, y]),
                treatments: Arc::from([w, x]),
                target: Arc::from("target"),
                sources: [source("alpha", w), source("beta", x)],
            };
            let alpha = make_catalog("alpha", w, z);
            let beta = make_catalog("beta", x, y);
            let decision = decide_two_source_z_transport(
                diagram.causal_graph(),
                &query,
                [&alpha, &beta],
                SidLimits::default(),
                &ExecutionContext::for_tests(0),
            )
            .unwrap();
            let TwoSourceZTransportDecision::CombinedIdentified { components, factorization } =
                decision
            else {
                panic!("the connected complementary target must combine two sources at {level}");
            };
            assert_eq!(
                factorization,
                antecedent_identify::ComponentFactorization::InterventionSeparatedGroups
            );
            components
        };
        let combine_level = |level: bool| {
            let proofs = component_proofs(level);
            let (_, alpha_z1, beta_y1) = enumerate(usize::from(level), usize::from(level));
            let alpha = independent_component(
                &diagram,
                "alpha",
                w,
                z,
                level,
                alpha_z1,
                Some(&proofs[0].derivation),
            );
            let beta = independent_component(
                &diagram,
                "beta",
                x,
                y,
                level,
                beta_y1,
                Some(&proofs[1].derivation),
            );
            assertion_combine_factorized_components(
                &alpha,
                &beta,
                4,
                &ExecutionContext::for_tests(0),
            )
            .unwrap()
        };
        // Control arm do(W=0, X=0): the combined joint reproduces the enumerated
        // SCM joint to a tight tolerance.
        let control = combine_level(false);
        assert_eq!(control.distribution().outcomes.as_ref(), [z, y]);
        let (truth, _, _) = enumerate(0, 0);
        let expected = [truth[0][0], truth[0][1], truth[1][0], truth[1][1]];
        for (actual, want) in control.distribution().probabilities.iter().zip(expected) {
            assert!((actual - want).abs() < 1e-12, "control joint mismatch: {actual} vs {want}");
        }
        // Active arm do(W=1, X=1) and the joint E[Z+Y] contrast, also from the SCM.
        let active = combine_level(true);
        let (active_truth, _, _) = enumerate(1, 1);
        let active_expected =
            [active_truth[0][0], active_truth[0][1], active_truth[1][0], active_truth[1][1]];
        for (actual, want) in active.distribution().probabilities.iter().zip(active_expected) {
            assert!((actual - want).abs() < 1e-12, "active joint mismatch: {actual} vs {want}");
        }
        let sum_outcomes = |result: &ZTransportResult| {
            result
                .distribution()
                .atoms
                .iter()
                .zip(result.distribution().probabilities.iter())
                .map(|(atom, probability)| {
                    (atom[0].as_f64().unwrap() + atom[1].as_f64().unwrap()) * probability
                })
                .sum::<f64>()
        };
        let truth_sum = |joint: [[f64; 2]; 2]| {
            let mut total = 0.0;
            for (zv, row) in joint.iter().enumerate() {
                for (yv, mass) in row.iter().enumerate() {
                    total += (zv as f64 + yv as f64) * mass;
                }
            }
            total
        };
        let effect = sum_outcomes(&active) - sum_outcomes(&control);
        let truth_effect = truth_sum(active_truth) - truth_sum(truth);
        assert!((effect - truth_effect).abs() < 1e-12, "effect {effect} vs truth {truth_effect}");
        // A connected factor that shares no independence structure cannot be
        // combined by the disconnected-component path.
        let proofs = component_proofs(false);
        let alpha = independent_component(
            &diagram,
            "alpha",
            w,
            z,
            false,
            0.20,
            Some(&proofs[0].derivation),
        );
        let beta =
            independent_component(&diagram, "beta", x, y, false, 0.65, Some(&proofs[1].derivation));
        assert!(
            assertion_combine_independent_components(
                &alpha,
                &beta,
                4,
                &ExecutionContext::for_tests(0),
            )
            .is_err(),
            "connected components are not disconnected graph components"
        );
    }

    #[test]
    fn factorized_components_refuse_a_factor_that_omits_an_ancestral_treatment() {
        // T→Y1←X→Y2. Under do(T, X), Y1 and Y2 are m-separated, but X still
        // drives Y1: the left factor P*_t(y1) marginalizes X under the source's
        // own law and is not P*_{t,x}(y1), so the product is not the target law.
        let mut graph = Admg::with_variables(4);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap(); // T→Y1
        graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(1)).unwrap(); // X→Y1
        graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(3)).unwrap(); // X→Y2
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let (t, y1, x, y2) = (
            VariableId::from_raw(0),
            VariableId::from_raw(1),
            VariableId::from_raw(2),
            VariableId::from_raw(3),
        );
        let left = independent_component(&diagram, "alpha", t, y1, false, 0.3, None);
        let right = independent_component(&diagram, "beta", x, y2, false, 0.6, None);
        let refused = assertion_combine_factorized_components(
            &left,
            &right,
            4,
            &ExecutionContext::for_tests(0),
        );
        assert!(
            matches!(&refused, Err(error) if error.to_string().contains(antecedent_core::reason_details::z_transport_estimate::COMPONENTS_NOT_INDEPENDENT)),
            "{refused:?}"
        );
    }

    #[test]
    fn factorized_components_refuse_a_shared_treatment_at_different_levels() {
        // X→Z, X→Y. Z and Y factorize given X, but a Z factor at X=0 and a Y
        // factor at X=1 describe two different interventions.
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap(); // X→Z
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap(); // X→Y
        let diagram = SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap();
        let (x, z, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
        let left = independent_component(&diagram, "alpha", x, z, false, 0.3, None);
        let mixed = independent_component(&diagram, "beta", x, y, true, 0.6, None);
        let refused = assertion_combine_factorized_components(
            &left,
            &mixed,
            4,
            &ExecutionContext::for_tests(0),
        );
        assert!(
            matches!(&refused, Err(error) if error.to_string().contains(antecedent_core::reason_details::z_transport_estimate::COMPONENTS_NOT_INDEPENDENT)),
            "{refused:?}"
        );
        let aligned = independent_component(&diagram, "beta", x, y, false, 0.6, None);
        let combined = assertion_combine_factorized_components(
            &left,
            &aligned,
            4,
            &ExecutionContext::for_tests(0),
        )
        .unwrap();
        assert_eq!(combined.distribution().outcomes.as_ref(), [z, y]);
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "one scenario walked through both routes")]
    fn prepared_exact_and_empirical_z_routes_match_known_truth_point_only() {
        for empirical in [false, true] {
            let (diagram, functional, data, assignment) = fixture(empirical);
            let prepared = if empirical {
                StudyBuilder::z_transport_empirical(
                    diagram,
                    functional,
                    data,
                    assignment,
                    ExactEvaluationLimits::default(),
                    &ExecutionContext::for_tests(7),
                )
            } else {
                StudyBuilder::z_transport(
                    diagram,
                    functional,
                    data,
                    assignment,
                    ExactEvaluationLimits::default(),
                    &ExecutionContext::for_tests(7),
                )
            }
            .unwrap();
            assert_eq!(
                prepared.program().mapping().source,
                prepared.functional().derivation().root()
            );
            assert_eq!(prepared.program().mapping().executable, prepared.functional().root());
            let result = prepared.estimate(&ExecutionContext::for_tests(7)).unwrap();
            let true_mass = result
                .distribution()
                .atoms
                .iter()
                .zip(result.distribution().probabilities.iter())
                .filter(|(atom, _)| atom[0] == Value::Bool(true))
                .map(|(_, p)| p)
                .sum::<f64>();
            assert!((true_mass - 0.20).abs() < if empirical { 0.002 } else { 1e-12 });
            if empirical {
                assert_eq!(result.interval_type(), antecedent_estimate::PERCENTILE_BOOTSTRAP);
                assert_eq!(
                    result.interval_reason(),
                    antecedent_estimate::Z_TRANSPORT_INTERVAL_NOT_MEASURED
                );
                let (_, lower, upper) = result.mean_intervals()[0];
                assert!(lower <= true_mass && true_mass <= upper);
            } else {
                assert_eq!(result.interval_type(), "no_interval_reported");
            }
            let artifact = result.export(&prepared).unwrap();
            let (_diagram, consumed) =
                consume_z_transport_artifact(&artifact, &ExecutionContext::for_tests(8)).unwrap();
            assert_eq!(consumed.distribution().probabilities, result.distribution().probabilities);
            let mut forged: antecedent_io::z_transport_artifact::ZTransportArtifactWire =
                antecedent_io::z_transport_artifact::ZTransportArtifactWire::decode(&artifact)
                    .unwrap();
            forged.result.probabilities[0] += 0.01;
            assert!(
                consume_z_transport_artifact(
                    &forged.export().unwrap(),
                    &ExecutionContext::for_tests(8),
                )
                .is_err()
            );
            // The name mapping is bound by the premises digest: relabelling it is refused,
            // and a caller's frame must equal it.
            let nodes = usize::try_from(forged.graph.node_count).unwrap();
            let names: Vec<String> = (0..nodes).map(|i| format!("n{i}")).collect();
            let named = result.export_named(&prepared, &names).unwrap();
            let wire: antecedent_io::z_transport_artifact::ZTransportArtifactWire =
                antecedent_io::z_transport_artifact::ZTransportArtifactWire::decode(&named)
                    .unwrap();
            wire.check_variable_names(&names).unwrap();
            let mut swapped = names.clone();
            swapped.swap(0, nodes - 1);
            assert!(wire.check_variable_names(&swapped).is_err());
            let mut relabelled = wire.clone();
            relabelled.variable_names = swapped;
            assert!(
                consume_z_transport_artifact(
                    &relabelled.export().unwrap(),
                    &ExecutionContext::for_tests(8),
                )
                .is_err()
            );
            let mut forged_proof: antecedent_io::z_transport_artifact::ZTransportArtifactWire =
                antecedent_io::z_transport_artifact::ZTransportArtifactWire::decode(&artifact)
                    .unwrap();
            forged_proof.proof.root = forged_proof.proof.root.wrapping_add(1);
            assert!(
                consume_z_transport_artifact(
                    &forged_proof.export().unwrap(),
                    &ExecutionContext::for_tests(8),
                )
                .is_err()
            );
            let mut forged_program: antecedent_io::z_transport_artifact::ZTransportArtifactWire =
                antecedent_io::z_transport_artifact::ZTransportArtifactWire::decode(&artifact)
                    .unwrap();
            let program = &mut forged_program.program;
            program.executable = program.executable.wrapping_add(1);
            assert!(
                consume_z_transport_artifact(
                    &forged_program.export().unwrap(),
                    &ExecutionContext::for_tests(8),
                )
                .is_err()
            );
            let mut forged_schema: antecedent_io::z_transport_artifact::ZTransportArtifactWire =
                antecedent_io::z_transport_artifact::ZTransportArtifactWire::decode(&artifact)
                    .unwrap();
            forged_schema.program.variables[0].1 = "forged-coordinate".into();
            assert!(
                consume_z_transport_artifact(
                    &forged_schema.export().unwrap(),
                    &ExecutionContext::for_tests(8),
                )
                .is_err()
            );
            assert_eq!(
                prepared.theorem_scope().outcome_guarantees,
                antecedent_core::query::OutcomeGuarantee::SoundIncomplete
            );
        }
    }

    #[test]
    fn both_populations_may_declare_the_same_coordinates() {
        let (diagram, functional, data, assignment) = fixture_with_environments(false, true);
        let ctx = ExecutionContext::for_tests(7);
        let prepared = StudyBuilder::z_transport(
            diagram,
            functional,
            data,
            assignment,
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap();
        assert_eq!(prepared.program().schema().variables().count(), 4);
        let result = prepared.estimate(&ctx).unwrap();
        let true_mass = result
            .distribution()
            .atoms
            .iter()
            .zip(result.distribution().probabilities.iter())
            .filter(|(atom, _)| atom[0] == Value::Bool(true))
            .map(|(_, p)| p)
            .sum::<f64>();
        assert!((true_mass - 0.20).abs() < 1e-12);
        let artifact = result.export(&prepared).unwrap();
        consume_z_transport_artifact(&artifact, &ExecutionContext::for_tests(8)).unwrap();
    }

    #[test]
    fn an_empirical_handle_refuses_a_refresh_with_count_free_laws() {
        let (diagram, functional, counted, assignment) = fixture(true);
        let (_, _, exact, _) = fixture(false);
        let ctx = ExecutionContext::for_tests(7);
        let prepared = StudyBuilder::z_transport_empirical(
            diagram,
            functional,
            counted.clone(),
            assignment,
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap();
        let error = prepared.refresh(exact, &ctx).unwrap_err();
        assert!(
            error.to_string().contains(
                antecedent_core::reason_details::z_transport_estimate::EMPIRICAL_COUNTS_REQUIRED
            ),
            "{error}"
        );
        assert_eq!(error.reason_code(), Some("transport_missing_provider"));
        let refreshed = prepared.refresh(counted, &ctx).unwrap();
        assert_eq!(
            refreshed.estimate(&ctx).unwrap().interval_type(),
            antecedent_estimate::PERCENTILE_BOOTSTRAP
        );
    }

    #[test]
    fn an_empirical_preparation_refuses_count_free_laws() {
        let (diagram, functional, exact, assignment) = fixture(false);
        let error = StudyBuilder::z_transport_empirical(
            diagram,
            functional,
            exact,
            assignment,
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(7),
        )
        .unwrap_err();
        assert!(
            error.to_string().contains(
                antecedent_core::reason_details::z_transport_estimate::EMPIRICAL_COUNTS_REQUIRED
            ),
            "{error}"
        );
        assert_eq!(error.reason_code(), Some("transport_missing_provider"));
    }

    #[test]
    fn combining_components_refuses_intervals_invalid_laws_and_oversized_products() {
        let ctx = ExecutionContext::for_tests(7);
        let estimate = |empirical: bool| {
            let (diagram, functional, data, assignment) = fixture(empirical);
            let limits = ExactEvaluationLimits::default();
            let prepared = if empirical {
                StudyBuilder::z_transport_empirical(
                    diagram, functional, data, assignment, limits, &ctx,
                )
            } else {
                StudyBuilder::z_transport(diagram, functional, data, assignment, limits, &ctx)
            };
            prepared.unwrap().estimate(&ctx).unwrap()
        };
        let exact = estimate(false);
        let counted = estimate(true);
        assert!(counted.interval_method().is_some());
        // The same law on a coordinate the first component does not name.
        let mut disjoint = exact.clone();
        disjoint.distribution.outcomes = Arc::from([VariableId::from_raw(9)]);
        let refusal = |result: Result<ZTransportResult, IoError>| {
            let error = result.unwrap_err();
            (error.reason_code(), error.to_string())
        };

        let (code, text) =
            refusal(ZTransportResult::combine_independent_components(&counted, &disjoint, 16));
        assert_eq!(code, Some("route_not_supported"));
        assert!(
            text.contains(
                antecedent_core::reason_details::z_transport_estimate::CROSS_SOURCE_INTERVAL_NOT_SUPPORTED
            ),
            "{text}"
        );

        for (left, right, max_atoms) in [(&exact, &exact, 16), (&exact, &disjoint, 0)] {
            let (code, text) =
                refusal(ZTransportResult::combine_independent_components(left, right, max_atoms));
            assert_eq!(code, Some("invalid_argument"));
            assert!(
                text.contains(
                    antecedent_core::reason_details::z_transport_estimate::INVALID_INDEPENDENT_COMPONENT_LAW
                ),
                "{text}"
            );
        }

        let atoms = exact.distribution().atoms.len() * disjoint.distribution().atoms.len();
        let (code, text) =
            refusal(ZTransportResult::combine_independent_components(&exact, &disjoint, atoms - 1));
        assert_eq!(code, Some("transport_budget_cancel"));
        assert!(
            text.contains(
                antecedent_core::reason_details::z_transport_estimate::COMBINATION_ATOM_LIMIT
            ),
            "{text}"
        );
        let combined =
            ZTransportResult::combine_independent_components(&exact, &disjoint, atoms).unwrap();
        assert_eq!(combined.distribution().atoms.len(), atoms);
    }

    #[test]
    fn a_plan_compiled_from_another_formula_is_refused_as_a_program_mismatch() {
        let ctx = ExecutionContext::for_tests(7);
        let (diagram, functional, data, request) = fixture(false);
        let surrogate = StudyBuilder::z_transport(
            diagram,
            functional,
            data,
            request,
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap();
        let (a, b, diagram, functional, data) = direct_joint_fixture();
        let direct = StudyBuilder::z_transport(
            diagram,
            functional,
            data,
            Assignment::from_pairs([(a, Value::Bool(true)), (b, Value::Bool(false))]),
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap();
        verify_plan_program(&surrogate.plan, &surrogate.program).unwrap();
        let error = verify_plan_program(&surrogate.plan, &direct.program).unwrap_err();
        assert_eq!(error.reason_code(), Some("invalid_argument"));
        assert!(
            error.to_string().contains(
                antecedent_core::reason_details::z_transport_estimate::PHYSICAL_PLAN_PROGRAM_MISMATCH
            ),
            "{error}"
        );
    }

    #[test]
    fn refresh_rebinds_evidence_under_the_original_checked_program() {
        let (diagram, functional, data, request) = fixture(false);
        let prepared = StudyBuilder::z_transport(
            diagram,
            functional,
            data.clone(),
            request,
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(7),
        )
        .unwrap();
        let retained_program =
            antecedent_io::functional_program_to_wire(prepared.program()).unwrap();
        let refreshed = prepared.refresh(data, &ExecutionContext::for_tests(8)).unwrap();
        assert_eq!(
            antecedent_io::functional_program_to_wire(refreshed.program()).unwrap(),
            retained_program
        );
        assert_eq!(
            refreshed
                .estimate(&ExecutionContext::for_tests(8))
                .unwrap()
                .distribution()
                .probabilities,
            prepared
                .estimate(&ExecutionContext::for_tests(7))
                .unwrap()
                .distribution()
                .probabilities
        );
        let missing = ExactTransportData::try_new(Vec::<ExactDiscreteLaw>::new(), 16).unwrap();
        assert!(prepared.refresh(missing, &ExecutionContext::for_tests(9)).is_err());
    }

    #[test]
    fn direct_joint_two_variable_route_evaluates_and_exports_exact_point() {
        let (a, b, diagram, functional, data) = direct_joint_fixture();
        let request = Assignment::from_pairs([(a, Value::Bool(true)), (b, Value::Bool(false))]);
        let prepared = StudyBuilder::z_transport(
            diagram,
            functional,
            data,
            request,
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(17),
        )
        .unwrap();
        let result = prepared.estimate(&ExecutionContext::for_tests(17)).unwrap();
        assert_eq!(result.distribution().probabilities.as_ref(), &[0.3, 0.7]);
        assert_eq!(result.interval_type(), "no_interval_reported");
        let artifact = result.export(&prepared).unwrap();
        let (_, consumed) =
            consume_z_transport_artifact(&artifact, &ExecutionContext::for_tests(18)).unwrap();
        assert_eq!(consumed.distribution().probabilities, result.distribution().probabilities);

        let (a, b, diagram, functional, data) = direct_joint_fixture();
        assert!(
            StudyBuilder::z_transport(
                diagram,
                functional,
                data,
                Assignment::from_pairs([(a, Value::Bool(false)), (b, Value::Bool(false))]),
                ExactEvaluationLimits::default(),
                &ExecutionContext::for_tests(17),
            )
            .is_err()
        );
    }

    fn direct_joint_fixture()
    -> (VariableId, VariableId, SelectionDiagram, BoundZTransportFunctional, ExactTransportData)
    {
        let (a, b, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
        let diagram =
            SelectionDiagram::try_new(Admg::with_variables(3), Arc::<[VariableId]>::from([]))
                .unwrap();
        let assignment = [
            antecedent_core::InterventionAssignment { variable: a, value: Value::Bool(true) },
            antecedent_core::InterventionAssignment { variable: b, value: Value::Bool(false) },
        ];
        let query = ZTransportQuery {
            outcomes: Arc::from([y]),
            treatments: Arc::from([a, b]),
            controllable: Arc::from([a, b]),
            experiment_assignment: Arc::from(assignment.clone()),
            source: Arc::from("source"),
            target: Arc::from("target"),
        };
        let Identified::Identified(proof) = identify_z_transport(
            &diagram,
            &query,
            SidLimits::default(),
            &antecedent_core::ExecutionContext::for_tests(0),
        )
        .unwrap() else {
            panic!("direct joint regime should be identified");
        };
        let environment = Environment::try_new(
            "source",
            [a, b, y].map(|variable| VariableCoordinate {
                variable,
                domain: VariableDomain::Binary,
                unit: None,
            }),
            Arc::<[VariableId]>::from([]),
        )
        .unwrap();
        let regime = antecedent_core::EvidenceRegime::try_new(
            RegimeId::from_raw(10),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [a, b],
            assignment.clone(),
            [y],
            "source",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let binding = RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(10),
            snapshot_identity: Arc::from("joint-do-a1-b0"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        };
        let catalog = EvidenceCatalog::try_new([environment], [regime], [binding], None).unwrap();
        let functional = bind_z_transport_catalog(&diagram, &query, &proof, &catalog).unwrap();
        let law = ExactDiscreteLaw::try_new(
            "source",
            RegimeId::from_raw(10),
            assignment
                .iter()
                .map(|a| InterventionAssignment::concrete(a.variable, a.value.clone()))
                .collect::<Vec<_>>(),
            [DiscreteAxis {
                variable: y,
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            }],
            [0.3, 0.7],
            "joint-do-a1-b0",
            LawTolerance::default(),
        )
        .unwrap();
        let data = ExactTransportData::try_new([law], 16).unwrap();
        (a, b, diagram, functional, data)
    }

    #[test]
    fn sensitivity_artifact_replays_and_rejects_tampering() {
        let (diagram, functional, data, assignment) = fixture(false);
        let prepared = StudyBuilder::z_transport(
            diagram,
            functional,
            data,
            assignment,
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(11),
        )
        .unwrap();
        let result = prepared.estimate(&ExecutionContext::for_tests(11)).unwrap();
        let baseline = result.export(&prepared).unwrap();
        let wire = super::super::ZTransportSensitivityArtifactWire::checked(
            baseline,
            0.2,
            Some(0.4),
            &ExecutionContext::for_tests(11),
        )
        .unwrap();
        let bytes = wire.export().unwrap();
        let replayed = super::super::ZTransportSensitivityArtifactWire::consume(
            &bytes,
            &ExecutionContext::for_tests(12),
        )
        .unwrap();
        assert_eq!(replayed.baseline.to_bits(), wire.baseline.to_bits());
        assert_eq!(
            replayed.assumption_range.map(f64::to_bits),
            wire.assumption_range.map(f64::to_bits)
        );
        assert_eq!(replayed.provider_snapshots, ["do-z-0"]);
        assert!(replayed.tipping_fraction.is_some());

        let mut changed_range = wire.clone();
        changed_range.assumption_range[0] -= 0.01;
        assert!(
            super::super::ZTransportSensitivityArtifactWire::consume(
                &changed_range.export().unwrap(),
                &ExecutionContext::for_tests(12),
            )
            .is_err()
        );
        let mut changed_baseline = wire;
        changed_baseline.baseline_artifact[0] ^= 1;
        assert!(
            super::super::ZTransportSensitivityArtifactWire::consume(
                &changed_baseline.export().unwrap(),
                &ExecutionContext::for_tests(12),
            )
            .is_err()
        );
    }

    fn quantized_count(probability: f64) -> u64 {
        assert!((0.0..=1.0).contains(&probability));
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "synthetic probability in [0, 1] is scaled by 10000 and rounded to a count"
        )]
        let count = (probability * 10_000.0).round() as u64;
        count
    }

    #[test]
    fn artifact_consumer_refuses_other_versions_unknown_fields_tampered_laws_and_oversize() {
        use antecedent_io::z_transport_artifact::ZTransportArtifactWire;
        let (diagram, functional, data, assignment) = fixture(true);
        let prepared = StudyBuilder::z_transport(
            diagram,
            functional,
            data,
            assignment,
            ExactEvaluationLimits::default(),
            &ExecutionContext::for_tests(11),
        )
        .unwrap();
        let bytes =
            prepared.estimate(&ExecutionContext::for_tests(11)).unwrap().export(&prepared).unwrap();
        let ctx = ExecutionContext::for_tests(12);
        let wire = ZTransportArtifactWire::decode(&bytes).unwrap();
        consume_z_transport_artifact(&bytes, &ctx).unwrap();

        // Another format version is refused before anything else is decoded.
        let mut other_version = wire.clone();
        other_version.version += 1;
        assert!(matches!(
            consume_z_transport_artifact(&other_version.export().unwrap(), &ctx),
            Err(IoError::UnsupportedVersion { .. })
        ));

        // An unknown top-level field is a schema violation, not an extension.
        let inner = crate::analysis::family_container::unseal_io(&bytes, "z_transport").unwrap();
        let mut map: std::collections::BTreeMap<String, ciborium::Value> =
            ciborium::from_reader(inner.as_slice()).unwrap();
        map.insert("extra".into(), ciborium::Value::Integer(1.into()));
        let mut extended = Vec::new();
        ciborium::into_writer(&map, &mut extended).unwrap();
        let extended = antecedent_io_core::compiled_study::export_family_artifact(
            "z_transport",
            &[&wire.premises_digest, &wire.evidence_digest],
            extended,
        )
        .unwrap();
        assert!(consume_z_transport_artifact(&extended, &ctx).is_err());

        // A stored law whose probabilities were changed no longer replays.
        let mut tampered = wire.clone();
        let cells = &mut tampered.laws[0].probabilities;
        cells[0] += 0.05;
        cells[1] -= 0.05;
        assert!(consume_z_transport_artifact(&tampered.export().unwrap(), &ctx).is_err());

        // A stored result that was edited is refused even though the laws replay.
        let mut forged = wire.clone();
        forged.result.probabilities[0] += 1e-9;
        assert!(consume_z_transport_artifact(&forged.export().unwrap(), &ctx).is_err());

        // Consumer limits bind whatever the artifact declared for itself.
        let tight = ZTransportConsumeLimits {
            max_law_cells: Some(4),
            ..ZTransportConsumeLimits::default()
        };
        assert!(consume_z_transport_artifact_with_limits(&bytes, tight, &ctx).is_err());
        let no_laws =
            ZTransportConsumeLimits { max_laws: Some(0), ..ZTransportConsumeLimits::default() };
        assert!(consume_z_transport_artifact_with_limits(&bytes, no_laws, &ctx).is_err());
        // Unset bounds derive from the context: one whose composition work limit cannot hold the
        // stored support refuses it as a limits error, an explicit bound is honoured over it, and
        // the default context admits it (above).
        let starved = ctx.with_composition_work_limit(1);
        assert!(matches!(
            consume_z_transport_artifact_with_limits(
                &bytes,
                ZTransportConsumeLimits::default(),
                &starved
            ),
            Err(IoError::ZTransport(
                antecedent_io::z_transport_artifact::ZTransportArtifactError::LimitsExceeded(_)
            ))
        ));
        let explicit = ZTransportConsumeLimits {
            max_support_rows: Some(0),
            ..ZTransportConsumeLimits::default()
        };
        assert!(matches!(
            consume_z_transport_artifact_with_limits(&bytes, explicit, &ctx),
            Err(IoError::ZTransport(
                antecedent_io::z_transport_artifact::ZTransportArtifactError::LimitsExceeded(_)
            ))
        ));
        let mut oversize = wire;
        oversize.max_support_rows = usize::MAX;
        assert!(matches!(
            consume_z_transport_artifact(&oversize.export().unwrap(), &ctx),
            Err(IoError::ZTransport(
                antecedent_io::z_transport_artifact::ZTransportArtifactError::LimitsExceeded(_)
            ))
        ));
    }

    #[test]
    fn prepared_z_route_refuses_a_request_missing_treatment_binding() {
        let (diagram, functional, data, _) = fixture(false);
        let wrong = Assignment::new();
        assert!(
            StudyBuilder::z_transport(
                diagram,
                functional,
                data,
                wrong,
                ExactEvaluationLimits::default(),
                &ExecutionContext::for_tests(7),
            )
            .is_err()
        );
    }
}
