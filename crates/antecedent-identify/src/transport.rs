//! Conservative structural transportability identification.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    ExecutionContext, ResponseFunctional, TransportOutcome, TransportQuery, VariableId,
};
use antecedent_graph::{BitSet, DenseNodeId, SelectionDiagram};

use crate::selection_separation::{
    MutilatedSelection, SubsetSearchEnd, for_each_admissible_subset,
};
use crate::{IdentificationError, PreparedAdmg};

/// Most treatment-mutilated subsets the structural standardizer search will
/// separation-test: every subset of the declared candidate bound
/// (`ComputationLimits::max_standardizer_candidates`). Exhausting it is a typed
/// inconclusive outcome, not a non-existence claim.
fn standardizer_subset_budget() -> usize {
    let candidates = antecedent_core::TheoremScope::classical_sid()
        .computation_limits
        .max_standardizer_candidates;
    // A candidate count past the word width used to be clamped with `min(BITS - 1)`,
    // which is `2^(BITS-1)`, not a wrapped shift. `checked_pow2` is that same value.
    crate::pow2::checked_pow2(usize::try_from(candidates).unwrap_or(usize::MAX))
        .unwrap_or(1usize << (usize::BITS - 1))
}

/// Population-labelled symbolic distribution required by a transport formula.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PopulationFactor {
    /// Population key.
    pub population: Arc<str>,
    /// Supplied evidence regime used by this factor, when explicitly catalogued.
    pub regime: Option<antecedent_core::RegimeId>,
    /// Variables whose conditional law is required.
    pub variables: Arc<[VariableId]>,
    /// Conditioning variables.
    pub conditioned_on: Arc<[VariableId]>,
    /// Variables experimentally intervened on in this population.
    pub interventions: Arc<[VariableId]>,
}

/// A sound, population-labelled transport formula.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransportFormula {
    /// The source experimental response is invariant and can be used directly.
    Direct(PopulationFactor),
    /// Standardize a source conditional experimental response over a target covariate law.
    Standardize {
        /// Variables marginalized after multiplying the two factors.
        over: Arc<[VariableId]>,
        /// Source conditional experimental response.
        source_response: PopulationFactor,
        /// Target standardization law.
        target_law: PopulationFactor,
    },
    /// Truncated recursive factorization for a singleton-district (causally sufficient) graph.
    RecursiveFactorization {
        /// Variables marginalized from the product.
        sum_out: Arc<[VariableId]>,
        /// Topologically ordered population-labelled factors.
        factors: Arc<[PopulationFactor]>,
    },
}

/// Positive certificate explaining why the emitted formula is valid.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TransportCertificate {
    /// Stable rule id.
    pub rule: Arc<str>,
    /// Selection variables used by the rule.
    pub selection_targets: Arc<[VariableId]>,
    /// Human-readable premises checked by the implementation.
    pub premises: Arc<[Arc<str>]>,
}

/// Inconclusive certificate: no implemented derivation was certified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NotCertifiedCertificate {
    /// Stable failure id.
    pub reason: Arc<str>,
    /// Variables witnessing the failed criterion.
    pub witness: Arc<[VariableId]>,
    /// Scope note: refusal is not a completeness claim outside implemented rules.
    pub message: Arc<str>,
}

/// Required available evidence was absent. Distinct from [`NotCertifiedCertificate`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MissingEvidenceCertificate {
    /// Stable reason id.
    pub reason: Arc<str>,
    /// Variables or regimes that were required and missing.
    pub missing: Arc<[VariableId]>,
    /// Scope note. Callers must not parse this prose.
    pub message: Arc<str>,
}

/// Result of structural transport identification.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TransportIdentification {
    /// A sound symbolic formula and its checked premises.
    Transportable {
        /// Formula.
        formula: TransportFormula,
        /// Positive certificate.
        certificate: TransportCertificate,
    },
    /// No implemented sound rule applies. Historical meaning preserved.
    NotCertified(NotCertifiedCertificate),
    /// A required available source regime is absent.
    MissingEvidence(MissingEvidenceCertificate),
}

impl TransportIdentification {
    /// Typed outcome. Callers match [`TransportOutcome::kind`]; they must not parse prose.
    #[must_use]
    pub fn outcome(&self) -> TransportOutcome {
        match self {
            Self::Transportable { certificate, .. } => {
                TransportOutcome::identified(Arc::clone(&certificate.rule))
            }
            Self::NotCertified(certificate) => TransportOutcome::not_certified(
                Arc::clone(&certificate.reason),
                Arc::clone(&certificate.witness),
            ),
            Self::MissingEvidence(certificate) => TransportOutcome::missing_evidence(
                Arc::clone(&certificate.reason),
                Arc::clone(&certificate.missing),
            ),
        }
    }
}

/// Conservative sID-style identifier covering direct transport, general pre-treatment
/// S-admissible standardization, and recursive singleton c-components.
#[derive(Clone, Debug, Default)]
pub struct TransportIdentifier;

impl TransportIdentifier {
    /// Construct an identifier.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Identify a structural transport formula.
    ///
    /// Target-only identification is attempted before any source experiment is
    /// demanded. An empty source catalog on a causally sufficient graph emits
    /// the target observational truncated factorization. A required missing source regime is
    /// [`TransportIdentification::MissingEvidence`], not [`TransportIdentification::NotCertified`].
    ///
    /// A catalog is an evidence declaration and silence is not evidence: a target factor that
    /// no declared regime supplies (including every target factor of a catalog that declares no
    /// target regime) is missing evidence, as it is on the bound-evaluation path
    /// (`identify_catalog_transport`). A query with no catalog at all asks only for the
    /// structural formula, whose target factors stay unbound.
    ///
    /// The implementation deliberately returns [`TransportIdentification::NotCertified`] rather than claiming
    /// non-transportability when general multi-node c-component recursion is required.
    pub fn identify(
        &self,
        diagram: &SelectionDiagram,
        query: &TransportQuery,
    ) -> Result<TransportIdentification, IdentificationError> {
        Self::identify_in_context(diagram, query, None)
    }

    /// Identify under the caller's cancellation and exact-search storage budget.
    ///
    /// # Errors
    /// The errors of [`Self::identify`], or a typed memory/cancellation outcome.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled TransportMixed route, which runs this kernel function with the same inputs"
    )]
    pub fn identify_with_context(
        &self,
        diagram: &SelectionDiagram,
        query: &TransportQuery,
        ctx: &ExecutionContext,
    ) -> Result<TransportIdentification, IdentificationError> {
        self.identify_with_context_kernel(diagram, query, ctx)
    }

    #[doc(hidden)]
    pub fn identify_with_context_kernel(
        &self,
        diagram: &SelectionDiagram,
        query: &TransportQuery,
        ctx: &ExecutionContext,
    ) -> Result<TransportIdentification, IdentificationError> {
        let result = Self::identify_in_context(diagram, query, Some(ctx))?;
        if ctx.cancellation.is_cancelled() {
            return Err(IdentificationError::Cancelled);
        }
        Ok(result)
    }

    fn identify_in_context(
        diagram: &SelectionDiagram,
        query: &TransportQuery,
        context: Option<&ExecutionContext>,
    ) -> Result<TransportIdentification, IdentificationError> {
        if context.is_some_and(|ctx| ctx.cancellation.is_cancelled()) {
            return Err(IdentificationError::Cancelled);
        }
        antecedent_core::execution_attempt::run_operation(
            antecedent_core::execution_attempt::Operation::Identification,
            || {
                crate::execution_counts::note_check();
                let result = Self::identify_structural_within(
                    diagram,
                    query,
                    standardizer_subset_budget(),
                    context,
                )?;
                let bound = bind_catalog(result, query);
                if matches!(bound, TransportIdentification::MissingEvidence(_))
                    && diagram.causal_graph().district_count()
                        == diagram.causal_graph().node_count()
                {
                    // The target-only fallback is the truncated factorization itself;
                    // it needs no second standardizer search.
                    let prepared = PreparedAdmg::new(diagram.causal_graph().clone())?;
                    let (outcomes, treatments) = response_variables(query)?;
                    let ancestors = outcome_ancestors(diagram, &prepared, &outcomes, &treatments)?;
                    return Ok(bind_catalog(
                        target_g_formula(
                            diagram,
                            &prepared,
                            query,
                            &outcomes,
                            &treatments,
                            &ancestors,
                        )?,
                        query,
                    ));
                }
                Ok(bound)
            },
        )
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one linear identification pipeline whose stages share the prepared graph and workspace"
    )]
    fn identify_structural_within(
        diagram: &SelectionDiagram,
        query: &TransportQuery,
        subset_budget: usize,
        context: Option<&ExecutionContext>,
    ) -> Result<TransportIdentification, IdentificationError> {
        query.validate().map_err(|error| IdentificationError::invalid_input(error.to_string()))?;
        let graph = diagram.causal_graph();
        // Every coordinate goes through the graph's own node table, so a graph
        // whose nodes are not numbered like their variable ids is read correctly.
        let prepared = PreparedAdmg::new(graph.clone())?;
        let (outcomes, treatments) = response_variables(query)?;
        let mut coordinates = outcomes
            .iter()
            .chain(treatments.iter())
            .chain(query.source_experiments.iter())
            .copied()
            .collect::<Vec<_>>();
        if let Some(catalog) = &query.catalog {
            for environment in catalog.environments.iter() {
                coordinates.extend(environment.variables.iter().map(|v| v.variable));
                coordinates.extend(environment.selection_targets.iter().copied());
            }
            for regime in catalog.regimes.iter() {
                coordinates
                    .extend(regime.measured.iter().chain(regime.interventions.iter()).copied());
            }
        }
        for variable in &coordinates {
            prepared.var_to_dense(*variable)?;
        }

        let outcome_ancestors = outcome_ancestors(diagram, &prepared, &outcomes, &treatments)?;
        let relevant_selection = diagram
            .selection_targets()
            .iter()
            .copied()
            .filter(|v| outcome_ancestors.contains(v))
            .collect::<Vec<_>>();
        if relevant_selection.is_empty() && source_experiments_cover(query, &treatments) {
            let population = Arc::clone(&query.source_population);
            let factor = response_factor(population, &outcomes, &[], &treatments);
            return Ok(TransportIdentification::Transportable {
                formula: TransportFormula::Direct(factor),
                certificate: TransportCertificate {
                    rule: Arc::from("transport.sid.direct"),
                    selection_targets: Arc::from([]),
                    premises: Arc::from([Arc::from(
                        "no population-varying mechanism is an ancestor of a requested outcome",
                    )]),
                },
            });
        }
        // In a causally sufficient graph, target observational factors identify
        // the intervention by the truncated factorization, regardless of selection.
        if !source_experiments_cover(query, &treatments)
            && graph.district_count() == graph.node_count()
        {
            return target_g_formula(
                diagram,
                &prepared,
                query,
                &outcomes,
                &treatments,
                &outcome_ancestors,
            );
        }
        // Reflexive descendants of the treatments, computed once.
        let treatment_nodes =
            treatments.iter().map(|x| prepared.var_to_dense(*x)).collect::<Result<Vec<_>, _>>()?;
        let mut treated_downstream = BitSet::with_len(graph.node_count());
        graph.descendants_of(
            &treatment_nodes,
            &mut treated_downstream,
            &mut antecedent_graph::GraphWorkspace::default(),
        );
        if !source_experiments_cover(query, &treatments) {
            return Ok(TransportIdentification::MissingEvidence(MissingEvidenceCertificate {
                reason: Arc::from("transport.source_experiment_missing"),
                missing: treatments,
                message: Arc::from(
                    "the source experiment required by this transport query is unavailable",
                ),
            }));
        }

        // This is intentionally stronger than general S-admissibility. Requiring selected
        // standardizers to be causally prior, exogenous, and district-singleton prevents
        // conditioning from opening S -> Z <- U -> Y paths.
        //
        // A requested outcome can never be a standardizer: `reaches` is reflexive, so an
        // outcome that is itself a selection target lands in `relevant_selection`, and
        // standardizing over it would emit P(y | do(x), y) and marginalize away the very
        // quantity the query asks for. Such a diagram falls through to the S-admissible
        // search and then to `NotCertified`.
        let mut safe_standardizers = !relevant_selection.iter().any(|z| outcomes.contains(z));
        for z in &relevant_selection {
            let dz = prepared.var_to_dense(*z)?;
            let downstream = treated_downstream.contains(dz);
            safe_standardizers &= !downstream
                && graph.parents(dz).is_empty()
                && graph.bidirected_neighbors(dz).is_empty();
        }
        if safe_standardizers {
            let over: Arc<[VariableId]> = relevant_selection.clone().into();
            return Ok(TransportIdentification::Transportable {
                formula: standardization_formula(query, &outcomes, &treatments, &over),
                certificate: TransportCertificate {
                    rule: Arc::from("transport.sid.standardize"),
                    selection_targets: over,
                    premises: Arc::from([
                        Arc::from("standardizers are pre-treatment"),
                        Arc::from("standardizers are exogenous singleton districts"),
                    ]),
                },
            });
        }

        // Pearl & Bareinboim (2014), Theorem 2: if Z is S-admissible, then
        // P*(y | do(x)) = sum_z P(y | do(x), z) P*(z). We search all pre-treatment
        // observed subsets so that the target factor is observational P*(z), rather
        // than silently treating a post-treatment law as observational.
        let search = s_admissible_standardizers(
            diagram,
            &prepared,
            &outcomes,
            &treatments,
            subset_budget,
            context,
        )?;
        if let StandardizerSearch::Found(over) = &search {
            let over = Arc::clone(over);
            return Ok(TransportIdentification::Transportable {
                formula: standardization_formula(query, &outcomes, &treatments, &over),
                certificate: TransportCertificate {
                    rule: Arc::from("transport.sid.s_admissible"),
                    selection_targets: diagram.selection_targets().to_vec().into(),
                    premises: Arc::from([
                        Arc::from(
                            "outcomes are m-separated from every selection node given the standardizers in the treatment-mutilated selection diagram",
                        ),
                        Arc::from("standardizers are observed non-descendants of every treatment"),
                    ]),
                },
            });
        }

        if graph.district_count() == graph.node_count() {
            let order = topological_variables(&prepared)?;
            let mut factors = Vec::new();
            for (position, variable) in order.iter().copied().enumerate() {
                if treatments.contains(&variable) {
                    continue;
                }
                let population = if diagram.mechanism_may_differ(variable) {
                    Arc::clone(&query.target_population)
                } else {
                    Arc::clone(&query.source_population)
                };
                factors.push(response_factor(population, &[variable], &order[..position], &[]));
            }
            let sum_out = order
                .iter()
                .copied()
                .filter(|v| !outcomes.contains(v) && !treatments.contains(v))
                .collect::<Vec<_>>();
            return Ok(TransportIdentification::Transportable {
                formula: TransportFormula::RecursiveFactorization {
                    sum_out: sum_out.into(),
                    factors: factors.into(),
                },
                certificate: TransportCertificate {
                    rule: Arc::from("transport.sid.singleton_c_components"),
                    selection_targets: diagram.selection_targets().to_vec().into(),
                    premises: Arc::from([
                        Arc::from("all c-components are singleton"),
                        Arc::from(
                            "population labels follow mechanism invariance in topological order",
                        ),
                    ]),
                },
            });
        }

        // No tier above applies. An intervention on non-ancestors of the outcomes still leaves
        // the outcomes' law as the target's observational law, whatever the selection structure
        // around them.
        if !outcomes.iter().any(|y| {
            prepared.var_to_dense(*y).is_ok_and(|dense| treated_downstream.contains(dense))
        }) {
            return Ok(TransportIdentification::Transportable {
                formula: TransportFormula::Direct(response_factor(
                    Arc::clone(&query.target_population),
                    &outcomes,
                    &[],
                    &[],
                )),
                certificate: TransportCertificate {
                    rule: Arc::from("transport.sid.treatment_irrelevant"),
                    selection_targets: diagram.selection_targets().to_vec().into(),
                    premises: Arc::from([Arc::from(
                        "no treatment is an ancestor of a requested outcome, so the outcome law under the intervention is the target observational law",
                    )]),
                },
            });
        }
        if matches!(search, StandardizerSearch::Capped) {
            return Ok(TransportIdentification::NotCertified(NotCertifiedCertificate {
                reason: Arc::from("transport.sid.standardizer_search_capped"),
                witness: relevant_selection.into(),
                message: Arc::from(
                    "the S-admissible standardizer search reached its subset budget before examining every pretreatment subset; no non-transportability claim is made",
                ),
            }));
        }
        Ok(TransportIdentification::NotCertified(NotCertifiedCertificate {
            reason: Arc::from("transport.sid.multinode_c_component_not_implemented"),
            witness: relevant_selection.into(),
            message: Arc::from(
                "a population-varying outcome ancestor lies in a graph requiring general c-component recursion; no non-transportability claim is made",
            ),
        }))
    }
}

fn standardization_formula(
    query: &TransportQuery,
    outcomes: &[VariableId],
    treatments: &[VariableId],
    over: &Arc<[VariableId]>,
) -> TransportFormula {
    TransportFormula::Standardize {
        over: Arc::clone(over),
        source_response: response_factor(
            Arc::clone(&query.source_population),
            outcomes,
            over,
            treatments,
        ),
        target_law: response_factor(Arc::clone(&query.target_population), over, &[], &[]),
    }
}

/// The outcomes' ancestors, stopping at treatments.
fn outcome_ancestors(
    diagram: &SelectionDiagram,
    prepared: &PreparedAdmg,
    outcomes: &[VariableId],
    treatments: &[VariableId],
) -> Result<std::collections::BTreeSet<VariableId>, IdentificationError> {
    let graph = diagram.causal_graph();
    let n = graph.node_count();
    // Treatments are neither members nor expanded: the closure stays on the other nodes.
    let mut active = BitSet::full(n);
    for treatment in treatments {
        if let Ok(dense) = prepared.var_to_dense(*treatment) {
            active.remove(dense);
        }
    }
    let mut seeds = BitSet::with_len(n);
    for outcome in outcomes.iter().filter(|outcome| !treatments.contains(outcome)) {
        seeds.insert(prepared.var_to_dense(*outcome)?);
    }
    let closure = graph.ancestors_within(
        &seeds,
        &active,
        None,
        &mut antecedent_graph::GraphWorkspace::default(),
    );
    closure.iter().map(|dense| prepared.dense_to_var(dense)).collect()
}

/// The target observational truncated factorization of a causally sufficient
/// graph: every outcome ancestor's factor is taken in the target population.
fn target_g_formula(
    diagram: &SelectionDiagram,
    prepared: &PreparedAdmg,
    query: &TransportQuery,
    outcomes: &[VariableId],
    treatments: &[VariableId],
    outcome_ancestors: &std::collections::BTreeSet<VariableId>,
) -> Result<TransportIdentification, IdentificationError> {
    let graph = diagram.causal_graph();
    let order = topological_variables(prepared)?
        .into_iter()
        .filter(|v| outcome_ancestors.contains(v))
        .collect::<Vec<_>>();
    let mut factors = Vec::new();
    for v in order.iter().copied().filter(|v| !treatments.contains(v)) {
        let parents = graph
            .parents(prepared.var_to_dense(v)?)
            .iter()
            .map(|p| prepared.dense_to_var(*p))
            .collect::<Result<Vec<_>, _>>()?;
        factors.push(response_factor(Arc::clone(&query.target_population), &[v], &parents, &[]));
    }
    let sum_out = order
        .iter()
        .copied()
        .filter(|v| !outcomes.contains(v) && !treatments.contains(v))
        .collect::<Vec<_>>();
    Ok(TransportIdentification::Transportable {
        formula: TransportFormula::RecursiveFactorization {
            sum_out: sum_out.into(),
            factors: factors.into(),
        },
        certificate: TransportCertificate {
            rule: Arc::from("transport.sid.target_g_formula"),
            selection_targets: diagram.selection_targets().to_vec().into(),
            premises: Arc::from([Arc::from(
                "causal sufficiency supports the target observational truncated factorization",
            )]),
        },
    })
}

fn bind_catalog(
    mut result: TransportIdentification,
    query: &TransportQuery,
) -> TransportIdentification {
    let Some(catalog) = &query.catalog else {
        return result;
    };
    let TransportIdentification::Transportable { formula, .. } = &mut result else {
        return result;
    };
    let factors: Vec<&mut PopulationFactor> = match formula {
        TransportFormula::Direct(factor) => vec![factor],
        TransportFormula::Standardize { source_response, target_law, .. } => {
            vec![source_response, target_law]
        }
        TransportFormula::RecursiveFactorization { factors, .. } => {
            Arc::make_mut(factors).iter_mut().collect()
        }
    };
    let mut missing = std::collections::BTreeSet::new();
    for factor in factors {
        let target = factor.population == query.target_population;
        let sampling_valid = !target
            || catalog
                .target_sampling
                .is_none_or(antecedent_core::TargetSampling::represents_target_law);
        let need = antecedent_core::FactorNeed {
            population: &factor.population,
            variables: &factor.variables,
            conditioned_on: &factor.conditioned_on,
            interventions: &factor.interventions,
        };
        let needed = need.needed_variables();
        let regime = catalog.satisfying_regime(&need).map(|regime| regime.id);
        if sampling_valid && let Some(regime) = regime {
            factor.regime = Some(regime);
            continue;
        }
        // A catalog is an evidence declaration, and silence is not evidence: a target factor no
        // declared regime supplies is missing, whether or not the catalog lists any regime for
        // the target. A caller with the target's observational data declares that regime; a
        // query with no catalog at all asks only for the structural formula.
        missing.extend(needed);
    }
    if missing.is_empty() {
        result
    } else {
        TransportIdentification::MissingEvidence(MissingEvidenceCertificate {
            reason: Arc::from("transport.missing_evidence"),
            missing: missing.into_iter().collect::<Vec<_>>().into(),
            message: Arc::from(
                "required joint measured law, intervention regime, or representative target law is unavailable",
            ),
        })
    }
}

/// Outcome of the pretreatment standardizer search.
enum StandardizerSearch {
    Found(Arc<[VariableId]>),
    /// Every pretreatment subset was examined; none is S-admissible.
    NotFound,
    /// The subset budget ran out first. Inconclusive.
    Capped,
}

fn s_admissible_standardizers(
    diagram: &SelectionDiagram,
    prepared: &PreparedAdmg,
    outcomes: &[VariableId],
    treatments: &[VariableId],
    subset_budget: usize,
    context: Option<&ExecutionContext>,
) -> Result<StandardizerSearch, IdentificationError> {
    let graph = diagram.causal_graph();
    let n = graph.node_count();
    let outcome_nodes = dense_all(prepared, outcomes)?;
    let treatment_nodes = dense_all(prepared, treatments)?;
    // Pretreatment candidates: neither an outcome nor a (descendant of a) treatment.
    let mut downstream = BitSet::with_len(n);
    graph.descendants_of(
        &treatment_nodes,
        &mut downstream,
        &mut antecedent_graph::GraphWorkspace::default(),
    );
    let candidates: Vec<DenseNodeId> = graph
        .node_ids()
        .filter(|node| !outcome_nodes.contains(node) && !downstream.contains(*node))
        .collect();
    let mut all = BitSet::with_len(n);
    for node in prepared.topo() {
        all.insert(*node);
    }
    let mut treated = BitSet::with_len(n);
    for node in &treatment_nodes {
        treated.insert(*node);
    }
    let targets = dense_all(prepared, diagram.selection_targets())?;
    let mut search = context.map(crate::exact_search::ExactSearch::open).transpose()?;
    if let Some(search) = &mut search {
        let nodes = n.saturating_add(targets.len());
        if !search.hold(crate::exact_search::graph_bytes(nodes))?
            || !search.fund_enumeration(candidates.len(), usize::MAX, 1)?
        {
            return Err(IdentificationError::budget(crate::IdentificationBudget::Memory));
        }
    }
    let selection = MutilatedSelection::build(graph, &all, &treated, &targets)?;
    let mut found = None;
    let end = for_each_admissible_subset(
        &selection,
        &outcome_nodes,
        &treatment_nodes,
        &candidates,
        subset_budget,
        || search.as_mut().map_or(Ok(()), crate::exact_search::ExactSearch::observe),
        |subset| {
            found = Some(
                subset
                    .iter()
                    .map(|node| prepared.dense_to_var(*node))
                    .collect::<Result<Vec<_>, _>>()?,
            );
            Ok(true)
        },
    )?;
    Ok(match (found, end) {
        (Some(over), _) => StandardizerSearch::Found(over.into()),
        (None, SubsetSearchEnd::Capped) => StandardizerSearch::Capped,
        (None, _) => StandardizerSearch::NotFound,
    })
}

fn dense_all(
    prepared: &PreparedAdmg,
    variables: &[VariableId],
) -> Result<Vec<DenseNodeId>, IdentificationError> {
    variables.iter().map(|v| prepared.var_to_dense(*v)).collect()
}

fn source_experiments_cover(query: &TransportQuery, treatments: &[VariableId]) -> bool {
    if let Some(catalog) = &query.catalog {
        catalog.has_available_experiment(&query.source_population, treatments)
    } else {
        treatments.len() == 1 && query.source_experiments.contains(&treatments[0])
    }
}

fn response_factor(
    population: Arc<str>,
    variables: &[VariableId],
    conditioned_on: &[VariableId],
    interventions: &[VariableId],
) -> PopulationFactor {
    PopulationFactor {
        population,
        regime: None,
        variables: variables.to_vec().into(),
        conditioned_on: conditioned_on.to_vec().into(),
        interventions: interventions.to_vec().into(),
    }
}

type ResponseVariables = (Arc<[VariableId]>, Arc<[VariableId]>);

fn response_variables(query: &TransportQuery) -> Result<ResponseVariables, IdentificationError> {
    let (outcomes, treatments): (Vec<_>, Vec<_>) = match &query.response.functional {
        ResponseFunctional::MeanCurve { outcome, treatment } => {
            (vec![*outcome], vec![treatment.variable])
        }
        ResponseFunctional::AverageDerivative { outcome, treatment, .. }
        | ResponseFunctional::PointDerivative { outcome, treatment, .. } => {
            (vec![*outcome], vec![*treatment])
        }
        ResponseFunctional::DirectionalDerivative { outcomes, treatments, .. }
        | ResponseFunctional::Jacobian { outcomes, treatments, .. } => {
            (outcomes.to_vec(), treatments.to_vec())
        }
        ResponseFunctional::InterventionResponse { outcome, interventions } => {
            let treatments = interventions
                .iter()
                .filter_map(antecedent_core::Intervention::primary_variable)
                .collect::<Vec<_>>();
            (vec![*outcome], treatments)
        }
    };
    if treatments.is_empty() {
        return Err(IdentificationError::unsupported(
            "transport response has no statically resolvable intervention variables",
        ));
    }
    Ok((outcomes.into(), treatments.into()))
}

fn topological_variables(prepared: &PreparedAdmg) -> Result<Vec<VariableId>, IdentificationError> {
    prepared.topo().iter().map(|node| prepared.dense_to_var(*node)).collect()
}

#[cfg(test)]
mod tests {
    use antecedent_core::{ContinuousDomain, GridSpec, ResponseQuery, TransportOutcomeKind};
    use antecedent_graph::Admg;

    use super::*;

    // Dense node of `variable` in this fixture graph. `with_variables` labels
    // node `i` with raw id `i`; `graph_with_ids` does not, so the raw id is not an index.
    fn dense(graph: &Admg, variable: VariableId) -> DenseNodeId {
        graph
            .dense_of_static(variable)
            .unwrap_or_else(|| panic!("transport fixture has no static node {}", variable.raw()))
    }

    #[test]
    fn dense_reads_the_node_table() {
        let mut graph = Admg::empty();
        graph.add_node(antecedent_graph::NodeRef::Static(VariableId::from_raw(17))).unwrap();
        graph.add_node(antecedent_graph::NodeRef::Static(VariableId::from_raw(3))).unwrap();
        assert_eq!(dense(&graph, VariableId::from_raw(17)), DenseNodeId::from_raw(0));
        assert_eq!(dense(&graph, VariableId::from_raw(3)), DenseNodeId::from_raw(1));
    }

    fn query() -> TransportQuery {
        TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(2),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(0),
                    GridSpec::Values(Arc::from([0.0, 1.0])),
                ),
            }),
            "trial",
            "target",
            [VariableId::from_raw(0)],
        )
    }

    #[test]
    fn direct_transport_when_selection_is_irrelevant() {
        let mut graph = Admg::with_variables(3);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        assert!(matches!(
            result,
            TransportIdentification::Transportable { formula: TransportFormula::Direct(_), .. }
        ));
    }

    #[test]
    fn intervening_on_selected_treatment_removes_population_difference() {
        let mut graph = Admg::with_variables(3);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_bidirected(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(0)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        assert!(matches!(
            result,
            TransportIdentification::Transportable { formula: TransportFormula::Direct(_), .. }
        ));
    }

    #[test]
    fn exogenous_pre_treatment_selection_standardizes() {
        let mut graph = Admg::with_variables(3);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        assert!(matches!(
            result,
            TransportIdentification::Transportable {
                formula: TransportFormula::Standardize { .. },
                ..
            }
        ));
    }

    #[test]
    fn singleton_c_components_use_recursive_population_factors() {
        let mut graph = Admg::with_variables(3);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(1)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        assert!(matches!(
            result,
            TransportIdentification::Transportable {
                formula: TransportFormula::RecursiveFactorization { .. },
                ..
            }
        ));
    }

    #[test]
    fn selection_diagram_shape_picks_the_transport_formula() {
        // (case, directed edges, bidirected edges, selection variable, expected formula kind),
        // over variables 0 (treatment), 1 and 2 (outcome).
        type Edges<'a> = &'a [(u32, u32)];
        let cases: [(&str, Edges, Edges, u32, &str); 5] = [
            ("direct transport when selection is irrelevant", &[(0, 2)], &[], 1, "direct"),
            (
                "intervening on a selected treatment removes the population difference",
                &[(0, 2)],
                &[(0, 2)],
                0,
                "direct",
            ),
            (
                "exogenous pre-treatment selection standardizes",
                &[(1, 2), (0, 2)],
                &[],
                1,
                "standardize",
            ),
            (
                "singleton c-components use recursive population factors",
                &[(0, 1), (1, 2)],
                &[],
                1,
                "recursive",
            ),
            (
                "selection upstream of the intervened treatment needs no target covariate law",
                &[(1, 0), (0, 2)],
                &[(0, 2)],
                1,
                "direct",
            ),
        ];
        for (case, directed, bidirected, selection, expected) in cases {
            let mut graph = Admg::with_variables(3);
            for &(from, to) in directed {
                graph
                    .insert_directed(
                        dense(&graph, VariableId::from_raw(from)),
                        dense(&graph, VariableId::from_raw(to)),
                    )
                    .unwrap();
            }
            for &(a, b) in bidirected {
                graph
                    .insert_bidirected(
                        dense(&graph, VariableId::from_raw(a)),
                        dense(&graph, VariableId::from_raw(b)),
                    )
                    .unwrap();
            }
            let diagram =
                SelectionDiagram::try_new(graph, [VariableId::from_raw(selection)]).unwrap();
            let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
            let kind = match &result {
                TransportIdentification::Transportable {
                    formula: TransportFormula::Direct(_),
                    ..
                } => "direct",
                TransportIdentification::Transportable {
                    formula: TransportFormula::Standardize { .. },
                    ..
                } => "standardize",
                TransportIdentification::Transportable {
                    formula: TransportFormula::RecursiveFactorization { .. },
                    ..
                } => "recursive",
                _ => "other",
            };
            assert_eq!(kind, expected, "{case}: {result:?}");
        }
    }

    #[test]
    fn general_s_admissibility_accepts_nonexogenous_pre_treatment_standardizer() {
        let mut graph = Admg::with_variables(4);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(3)),
                dense(&graph, VariableId::from_raw(1)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        let TransportIdentification::Transportable { formula, certificate } = result else {
            panic!("S-admissible standardization should be certified");
        };
        assert_eq!(&*certificate.rule, "transport.sid.s_admissible");
        assert!(matches!(
            formula,
            TransportFormula::Standardize { over, .. }
                if *over == [VariableId::from_raw(1)]
        ));
    }

    #[test]
    fn outcome_as_selection_target_is_never_standardized_over() {
        // Y itself is the population-varying mechanism. Reachability is reflexive, so Y
        // lands in the relevant-selection set; the standardize tier used to accept it and
        // emit P_trial(y | do(x), y) summed over y — a degenerate factor that marginalizes
        // away the requested outcome. The correct reading of this diagram is the
        // c-component factorization, which takes Y's factor from the target population.
        let outcome = VariableId::from_raw(2);
        let graph = Admg::with_variables(3);
        let diagram = SelectionDiagram::try_new(graph, [outcome]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        // The c-component factorization identifies this diagram, so a refusal would be a
        // regression too: a refuse-everything identifier must not pass.
        let TransportIdentification::Transportable { formula, certificate } = &result else {
            panic!("the c-component factorization identifies this diagram: {result:?}");
        };
        assert_eq!(&*certificate.rule, "transport.sid.singleton_c_components");
        match formula {
            TransportFormula::Standardize { .. } => {
                panic!("a varying outcome mechanism must not use the standardize formula")
            }
            TransportFormula::RecursiveFactorization { sum_out, .. } => {
                assert!(!sum_out.contains(&outcome), "the requested outcome was marginalized away");
            }
            TransportFormula::Direct(_) => panic!("a varying outcome mechanism is not direct"),
        }
    }

    #[test]
    fn post_treatment_selected_mediator_is_never_a_standardizer() {
        // X -> M -> Y with M's mechanism varying. Σ_m P_trial(y | do(x), m) P_target(m) is
        // wrong: the target's observational law of M is not its law under do(x).
        let (x, m, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
        let mut graph = Admg::with_variables(3);
        graph.insert_directed(dense(&graph, x), dense(&graph, m)).unwrap();
        graph.insert_directed(dense(&graph, m), dense(&graph, y)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [m]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        let TransportIdentification::Transportable { formula, certificate } = &result else {
            panic!("singleton districts identify this diagram: {result:?}");
        };
        assert_eq!(&*certificate.rule, "transport.sid.singleton_c_components");
        let TransportFormula::RecursiveFactorization { factors, .. } = formula else {
            panic!("a post-treatment selection target must not be standardized over: {formula:?}");
        };
        let mediator = factors.iter().find(|f| f.variables.contains(&m)).unwrap();
        assert_eq!(&*mediator.population, "target");
    }

    #[test]
    fn multi_node_district_returns_scoped_negative_certificate() {
        let mut graph = Admg::with_variables(3);
        // The treatment acts on the outcome, so the intervention is relevant to it.
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_bidirected(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        assert!(matches!(result, TransportIdentification::NotCertified(_)));
        assert_eq!(result.outcome().kind, TransportOutcomeKind::NotCertified);
    }

    #[test]
    fn selection_upstream_of_intervened_treatment_needs_no_target_covariate_law() {
        let mut graph = Admg::with_variables(3);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(0)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_bidirected(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query()).unwrap();
        assert!(matches!(
            result,
            TransportIdentification::Transportable { formula: TransportFormula::Direct(_), .. }
        ));
    }

    fn empty_catalog_query() -> TransportQuery {
        TransportQuery::new(query().response, "trial", "target", Vec::<VariableId>::new())
            .with_catalog(antecedent_core::EvidenceCatalog::empty())
            .unwrap()
    }

    /// The structural formula without any evidence declaration: target-only identification.
    #[test]
    fn no_catalog_and_invariant_mechanisms_identify_on_the_target() {
        let graph = Admg::with_variables(3);
        let diagram = SelectionDiagram::try_new(graph, []).unwrap();
        let query =
            TransportQuery::new(query().response, "trial", "target", Vec::<VariableId>::new());
        let result = TransportIdentifier::new().identify(&diagram, &query).unwrap();
        let TransportIdentification::Transportable { formula, .. } = &result else {
            panic!("target-only structural identification must succeed");
        };
        match formula {
            TransportFormula::RecursiveFactorization { factors, .. } => {
                assert!(
                    factors
                        .iter()
                        .all(|f| f.population.as_ref() == "target" && f.interventions.is_empty())
                );
            }
            other => panic!("expected observational target factorization, got {other:?}"),
        }
        assert_eq!(result.outcome().kind, TransportOutcomeKind::Identified);
    }

    /// An explicit catalog that declares no target regime supplies no target law: silence is
    /// not availability, so the same formula that a structural query gets is missing evidence,
    /// naming the target coordinates it needs.
    #[test]
    fn empty_catalog_declares_no_target_law_so_target_only_identification_is_missing_evidence() {
        let graph = Admg::with_variables(3);
        let diagram = SelectionDiagram::try_new(graph, []).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &empty_catalog_query()).unwrap();
        let TransportIdentification::MissingEvidence(certificate) = &result else {
            panic!("an empty catalog must not read as available target evidence, got {result:?}");
        };
        let missing: Vec<u32> = certificate.missing.iter().map(|v| v.raw()).collect();
        assert!(!missing.is_empty() && missing.iter().all(|v| *v <= 2), "{missing:?}");
        assert_eq!(result.outcome().kind, TransportOutcomeKind::MissingEvidence);
    }

    /// Declaring the target's observational regime is what binds the target-only formula.
    #[test]
    fn a_declared_target_observational_regime_binds_target_only_identification() {
        use antecedent_core::{
            DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, RegimeId,
            RegimeKind,
        };
        let graph = Admg::with_variables(3);
        let diagram = SelectionDiagram::try_new(graph, []).unwrap();
        let regime = EvidenceRegime::try_new(
            RegimeId::from_raw(1),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let catalog = EvidenceCatalog::try_new([], [regime], [], None).unwrap();
        let query =
            TransportQuery::new(query().response, "trial", "target", Vec::<VariableId>::new())
                .with_catalog(catalog)
                .unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query).unwrap();
        let TransportIdentification::Transportable { formula, certificate } = &result else {
            panic!("a declared target regime supplies the target law, got {result:?}");
        };
        let TransportFormula::RecursiveFactorization { factors, .. } = formula else {
            panic!("expected observational target factorization");
        };
        assert!(factors.iter().all(|f| f.regime == Some(RegimeId::from_raw(1))));
        assert!(!certificate.premises.iter().any(|p| p.contains("assumed")));
    }

    /// A source experiment on the treatment that never measured the outcome cannot supply
    /// `P(y | do(x))`; it must not divert a causally sufficient diagram away from the target
    /// g-formula into a missing-evidence refusal.
    #[test]
    fn source_experiment_without_the_outcome_leaves_the_target_g_formula_route_open() {
        use antecedent_core::{
            DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, RegimeId,
            RegimeKind,
        };
        let mut graph = Admg::with_variables(3);
        let node = |v: u32| {
            graph
                .dense_of_static(VariableId::from_raw(v))
                .unwrap_or_else(|| panic!("transport fixture has no static node {v}"))
        };
        let (n0, n1, n2) = (node(0), node(1), node(2));
        graph.insert_directed(n1, n0).unwrap();
        graph.insert_directed(n1, n2).unwrap();
        graph.insert_directed(n0, n2).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let source_do_x = EvidenceRegime::try_new(
            RegimeId::from_raw(1),
            RegimeKind::Experimental,
            EvidenceKind::Available,
            [VariableId::from_raw(0)],
            [],
            [VariableId::from_raw(0), VariableId::from_raw(1)],
            "trial",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let target_observational = EvidenceRegime::try_new(
            RegimeId::from_raw(2),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap();
        let catalog =
            EvidenceCatalog::try_new([], [source_do_x, target_observational], [], None).unwrap();
        let query = query().with_catalog(catalog).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query).unwrap();
        let TransportIdentification::Transportable { formula, .. } = &result else {
            panic!("the target g-formula identifies this query, got {result:?}");
        };
        let TransportFormula::RecursiveFactorization { factors, .. } = formula else {
            panic!("expected the target g-formula, got {formula:?}");
        };
        assert!(factors.iter().all(|f| f.population.as_ref() == "target"));
        assert!(factors.iter().all(|f| f.regime == Some(RegimeId::from_raw(2))));
    }

    fn query_over(outcome: u32, treatment: u32) -> TransportQuery {
        TransportQuery::new(
            ResponseQuery::new(ResponseFunctional::MeanCurve {
                outcome: VariableId::from_raw(outcome),
                treatment: ContinuousDomain::new(
                    VariableId::from_raw(treatment),
                    GridSpec::Values(Arc::from([0.0, 1.0])),
                ),
            }),
            "trial",
            "target",
            [VariableId::from_raw(treatment)],
        )
    }

    fn graph_with_ids(ids: &[u32]) -> Admg {
        let mut graph = Admg::empty();
        for id in ids {
            graph.add_node(antecedent_graph::NodeRef::Static(VariableId::from_raw(*id))).unwrap();
        }
        graph
    }

    #[test]
    fn graph_nodes_numbered_unlike_their_variable_ids_are_read_through_the_node_table() {
        // Variables 17 -> 41 -> 99 occupy dense nodes 0 -> 1 -> 2. Selection on 17 is
        // blocked from 99 by the treatment 41, so the source experiment transports directly.
        let mut graph = graph_with_ids(&[17, 41, 99]);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(17)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query_over(99, 41)).unwrap();
        let TransportIdentification::Transportable { formula, certificate } = result else {
            panic!("direct transport expected: {result:?}");
        };
        assert_eq!(&*certificate.rule, "transport.sid.direct");
        let TransportFormula::Direct(factor) = formula else { panic!("direct formula") };
        assert_eq!(*factor.variables, [VariableId::from_raw(99)]);
        assert_eq!(*factor.interventions, [VariableId::from_raw(41)]);
    }

    #[test]
    fn standardizer_is_reported_in_variable_ids_not_dense_positions() {
        // Z=10 -> Y=30 <- X=20 with Z selected: standardize over Z, whose dense node is 0.
        let mut graph = graph_with_ids(&[10, 20, 30]);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(10)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query_over(30, 20)).unwrap();
        let TransportIdentification::Transportable {
            formula: TransportFormula::Standardize { over, .. },
            ..
        } = result
        else {
            panic!("standardization expected: {result:?}");
        };
        assert_eq!(*over, [VariableId::from_raw(10)]);
    }

    #[test]
    fn graph_nodes_numbered_unlike_their_variable_ids_are_reported_in_variable_ids() {
        // Variables 17 -> 41 -> 99 occupy dense nodes 0 -> 1 -> 2. Selection on 17 is
        // blocked from 99 by the treatment 41, so the source experiment transports directly.
        let mut graph = graph_with_ids(&[17, 41, 99]);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(17)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query_over(99, 41)).unwrap();
        let TransportIdentification::Transportable { formula, certificate } = result else {
            panic!("direct transport expected: {result:?}");
        };
        assert_eq!(&*certificate.rule, "transport.sid.direct");
        let TransportFormula::Direct(factor) = formula else { panic!("direct formula") };
        assert_eq!(*factor.variables, [VariableId::from_raw(99)]);
        assert_eq!(*factor.interventions, [VariableId::from_raw(41)]);

        // Z=10 -> Y=30 <- X=20 with Z selected: standardize over Z, whose dense node is 0, and
        // report it as the variable id 10 rather than the dense position.
        let mut graph = graph_with_ids(&[10, 20, 30]);
        graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(2)).unwrap();
        graph.insert_directed(DenseNodeId::from_raw(1), DenseNodeId::from_raw(2)).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(10)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query_over(30, 20)).unwrap();
        let TransportIdentification::Transportable {
            formula: TransportFormula::Standardize { over, .. },
            ..
        } = result
        else {
            panic!("standardization expected: {result:?}");
        };
        assert_eq!(*over, [VariableId::from_raw(10)]);
    }

    fn selected_collider_graph(nodes: u32) -> SelectionDiagram {
        // Z <-> Y with Z -> Y and Z selected has no S-admissible standardizer:
        // conditioning on the collider Z opens S -> Z <-> Y. Z, Y and X are nodes 0, 1, 2;
        // any further nodes are isolated pretreatment variables.
        let mut graph = Admg::with_variables(nodes);
        let (z, y) = (DenseNodeId::from_raw(0), DenseNodeId::from_raw(1));
        graph.insert_directed(z, y).unwrap();
        graph.insert_bidirected(z, y).unwrap();
        // The treatment X acts on the outcome, so the intervention is not irrelevant to it.
        graph.insert_directed(DenseNodeId::from_raw(2), y).unwrap();
        SelectionDiagram::try_new(graph, [VariableId::from_raw(0)]).unwrap()
    }

    #[test]
    fn treatment_that_is_not_an_outcome_ancestor_transports_the_target_outcome_law() {
        // Z -> Y, Z <-> Y, X isolated, selection on Z: X cannot affect Y, so the response to
        // do(X) is the target's observational P*(y), whatever the collider at Z does to
        // standardization.
        let mut graph = Admg::with_variables(3);
        let (z, y) = (DenseNodeId::from_raw(0), DenseNodeId::from_raw(1));
        graph.insert_directed(z, y).unwrap();
        graph.insert_bidirected(z, y).unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(0)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &query_over(1, 2)).unwrap();
        let TransportIdentification::Transportable { formula, certificate } = result else {
            panic!("the target outcome law transports: {result:?}");
        };
        assert_eq!(&*certificate.rule, "transport.sid.treatment_irrelevant");
        let TransportFormula::Direct(factor) = formula else { panic!("direct formula") };
        assert_eq!(&*factor.population, "target");
        assert_eq!(*factor.variables, [VariableId::from_raw(1)]);
        assert!(factor.conditioned_on.is_empty());
        assert!(factor.interventions.is_empty());
    }

    #[test]
    fn exhausted_standardizer_search_is_named_and_not_blamed_on_c_component_recursion() {
        // 22 isolated pretreatment variables make the subset space larger than the budget.
        let query = query_over(1, 2);
        let capped = TransportIdentifier::identify_structural_within(
            &selected_collider_graph(25),
            &query,
            64,
            None,
        )
        .unwrap();
        let TransportIdentification::NotCertified(refusal) = capped else {
            panic!("expected an inconclusive refusal: {capped:?}");
        };
        assert_eq!(&*refusal.reason, "transport.sid.standardizer_search_capped");
        // A search that finishes without a standardizer is refused for the genuine reason.
        let exhaustive = TransportIdentifier::identify_structural_within(
            &selected_collider_graph(3),
            &query,
            usize::MAX,
            None,
        )
        .unwrap();
        let TransportIdentification::NotCertified(refusal) = exhaustive else {
            panic!("expected a refusal: {exhaustive:?}");
        };
        assert_eq!(&*refusal.reason, "transport.sid.multinode_c_component_not_implemented");
    }

    #[test]
    fn contextual_standardizer_search_keeps_its_result_and_returns_budget_leases() {
        let diagram = selected_collider_graph(3);
        let query = query_over(1, 2);
        let identifier = TransportIdentifier::new();
        let baseline = identifier.identify(&diagram, &query).unwrap();
        let ample =
            antecedent_core::ExecutionContext::for_tests(17).with_memory_limit(Some(1 << 20));
        let before = ample.admission().available();
        assert_eq!(
            identifier.identify_with_context_kernel(&diagram, &query, &ample).unwrap(),
            baseline
        );
        assert_eq!(ample.admission().available(), before);
        let tiny = antecedent_core::ExecutionContext::for_tests(17).with_memory_limit(Some(1));
        let before = tiny.admission().available();
        assert!(matches!(
            identifier.identify_with_context_kernel(&diagram, &query, &tiny),
            Err(IdentificationError::Budget { budget: crate::IdentificationBudget::Memory })
        ));
        assert_eq!(tiny.admission().available(), before);
        ample.cancellation.cancel();
        assert_eq!(
            identifier.identify_with_context_kernel(&diagram, &query, &ample),
            Err(IdentificationError::Cancelled)
        );
    }

    #[test]
    fn missing_source_experiment_is_missing_evidence_not_not_certified() {
        let mut graph = Admg::with_variables(3);
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(1)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_directed(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        graph
            .insert_bidirected(
                dense(&graph, VariableId::from_raw(0)),
                dense(&graph, VariableId::from_raw(2)),
            )
            .unwrap();
        let diagram = SelectionDiagram::try_new(graph, [VariableId::from_raw(1)]).unwrap();
        let result = TransportIdentifier::new().identify(&diagram, &empty_catalog_query()).unwrap();
        assert!(matches!(result, TransportIdentification::MissingEvidence(_)));
        assert_eq!(result.outcome().kind, TransportOutcomeKind::MissingEvidence);
        assert_ne!(result.outcome().kind, TransportOutcomeKind::NotCertified);
        assert_ne!(result.outcome().kind, TransportOutcomeKind::ProvenNonTransportable);
    }
}
