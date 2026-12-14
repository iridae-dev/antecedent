// SPDX-License-Identifier: MIT OR Apache-2.0
//! Serializable cyclic graph reasoning requests, with theorem-scoped answers.
//! Graphical identification/discovery never inherits a numerical model-fit claim.

use crate::cyclic_system_artifact::{CyclicArtifactError, invalid};
use antecedent_core::search::{SearchBudget, SearchLimits};
use antecedent_core::{ExecutionContext, VariableId};
use antecedent_graph::{CyclicMixedGraph, DenseNodeId, Endpoint};
use antecedent_identify::cyclic_id::{CyclicIdPremises, cyclic_backdoor_valid, identify_cyclic};
use serde::{Deserialize, Serialize};

/// Dense cyclic graph serialization; reciprocal and bidirected edges are distinct.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CyclicGraphSpec {
    /// Number of dense observed variables.
    pub nodes: u32,
    /// Directed mechanism edges, including reciprocal pairs.
    pub directed: Vec<(u32, u32)>,
    /// Latent-confounding edges, each unordered pair listed once.
    pub bidirected: Vec<(u32, u32)>,
}
impl CyclicGraphSpec {
    /// Build a graph within the released limits of 32 nodes, 1,024 directed edges and
    /// 512 bidirected edges.
    ///
    /// # Errors
    /// An invalid edge or a specification outside those limits.
    #[deprecated(since = "3.1.0", note = "use graph_in with an execution context")]
    pub fn graph(&self) -> Result<CyclicMixedGraph, CyclicArtifactError> {
        if self.nodes == 0 || !self.within_historical_bounds() {
            return Err(invalid("cyclic graph bounds"));
        }
        self.build_graph()
    }

    /// Build a validated graph, refusing unknown, self, and duplicate edges.
    ///
    /// A specification within 32 nodes, 1,024 directed edges and 512 bidirected edges is built
    /// directly. Past those integers the execution pool admits the byte quote or returns its
    /// receipt. Zero nodes stay `cyclic graph bounds`.
    pub fn graph_in(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<CyclicMixedGraph, CyclicArtifactError> {
        if self.nodes == 0 {
            return Err(invalid("cyclic graph bounds"));
        }
        if !self.within_historical_bounds() {
            let bytes = cyclic_spec_bytes(self);
            let budget = SearchBudget::with_memory(
                SearchLimits { operations: usize::MAX, depth: 1 },
                bytes,
                ctx,
            )
            .map_err(|receipt| invalid(receipt.summary()))?;
            if let Err(stop) = budget.admits(1, bytes, 0) {
                return Err(invalid(
                    budget.receipt(stop, Vec::new(), vec!["cyclic graph".into()]).summary(),
                ));
            }
        }
        self.build_graph()
    }

    fn within_historical_bounds(&self) -> bool {
        self.nodes <= 32 && self.directed.len() <= 1024 && self.bidirected.len() <= 512
    }

    fn build_graph(&self) -> Result<CyclicMixedGraph, CyclicArtifactError> {
        let mut graph = CyclicMixedGraph::with_variables(self.nodes);
        for &(a, b) in &self.directed {
            graph
                .insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
                .map_err(invalid)?;
        }
        for &(a, b) in &self.bidirected {
            graph
                .insert_bidirected(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b))
                .map_err(invalid)?;
        }
        Ok(graph)
    }
}

/// Bytes of a cyclic specification past the historical shape: one node record, plus each
/// directed and bidirected endpoint pair.
fn cyclic_spec_bytes(spec: &CyclicGraphSpec) -> u64 {
    let nodes = u64::from(spec.nodes).saturating_mul(64);
    let directed = u64::try_from(spec.directed.len()).unwrap_or(u64::MAX).saturating_mul(16);
    let bidirected = u64::try_from(spec.bidirected.len()).unwrap_or(u64::MAX).saturating_mul(16);
    nodes.saturating_add(directed).saturating_add(bidirected).max(1)
}

/// Retained graph reasoning/discovery program.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum CyclicGraphRequest {
    /// One theorem-scoped observation/action rewrite with intervention indicators.
    Calculus {
        /// Original cyclic mixed graph.
        graph: CyclicGraphSpec,
        /// Theorem 7.2 rule: observation, exchange or action.
        rule: antecedent_identify::cyclic_calculus::CyclicCalculusRule,
        /// Variables whose observation or action is rewritten.
        x: Vec<usize>,
        /// Outcome variables.
        y: Vec<usize>,
        /// Observed conditioning variables.
        z: Vec<usize>,
        /// Baseline hard interventions, represented as fixed input nodes.
        w: Vec<usize>,
        /// Explicit compatible ioSCM premise.
        io_scm: bool,
        /// Standard measurable spaces admit the regular conditionals used by the theorem.
        standard_measurable_spaces: bool,
        /// Maximum pairwise sigma checks, distinct from mathematical failure.
        max_checks: usize,
    },
    /// Executable cyclic backdoor adjustment, Corollary 8.4(4).
    Adjust {
        /// Original cyclic mixed graph.
        graph: CyclicGraphSpec,
        /// Outcome variables.
        outcomes: Vec<usize>,
        /// Hard intervention coordinates.
        treatments: Vec<usize>,
        /// Declared adjustment set.
        adjustment: Vec<usize>,
        /// Integral or finite sum marginalization.
        continuous: bool,
        /// Explicit compatible ioSCM premise.
        io_scm: bool,
        /// Standard measurable spaces for conditional probabilities.
        standard_measurable_spaces: bool,
    },
    /// Equation-variable causal ordering and determinism-aware B-separation.
    Bipartite {
        /// Number of dense variables (including exogenous inputs).
        variables: usize,
        /// Independent exogenous input coordinates for the Markov interpretation.
        exogenous: Vec<usize>,
        /// Variable incidence of each named-equation position.
        equations: Vec<Vec<usize>>,
        /// Optional `(equation,variable)` hard replacement before graphical reasoning.
        replacement: Option<(usize, usize)>,
        /// First query endpoint.
        x: usize,
        /// Second query endpoint.
        y: usize,
        /// Conditioning variables; deterministic closure is computed internally.
        conditioning: Vec<usize>,
    },
    /// Domain invariance from a selector input attached to changed mechanisms.
    DomainInvariance {
        /// Variables before adding the domain-selector input.
        variables: usize,
        /// Independent exogenous inputs of the original model.
        exogenous: Vec<usize>,
        /// Equation incidence before attaching the selector.
        equations: Vec<Vec<usize>>,
        /// Equations allowed to vary across domains.
        changed_equations: Vec<usize>,
        /// Outcome variable coordinates.
        outcomes: Vec<usize>,
        /// Variables conditioned upon in the requested invariance.
        conditioning: Vec<usize>,
    },
    /// Generalized observation-only ioSCM ID.
    Identify {
        /// Original cyclic mixed graph.
        graph: CyclicGraphSpec,
        /// Outcome coordinates.
        outcomes: Vec<usize>,
        /// Intervention coordinates.
        treatments: Vec<usize>,
        /// Integral rather than sum marginalization.
        continuous: bool,
        /// Recursive step budget.
        max_steps: usize,
        /// Explicit ioSCM premise.
        io_scm: bool,
        /// Explicit product-SCC-density premise.
        scc_product_density: bool,
    },
    /// Sufficient sigma-backdoor criterion (not a completeness test).
    Backdoor {
        /// Original mixed graph.
        graph: CyclicGraphSpec,
        /// Outcomes.
        outcomes: Vec<usize>,
        /// Hard intervention targets.
        treatments: Vec<usize>,
        /// Proposed adjustment set.
        adjustment: Vec<usize>,
        /// Explicit ioSCM premise.
        io_scm: bool,
        /// Explicit product-SCC-density premise.
        scc_product_density: bool,
    },
    /// FCI under cyclic interpretation, either sampled CI or an explicit reference oracle.
    Discover {
        /// Semantic CI/discovery seed, independent of consumer context.
        #[serde(default)]
        seed: u64,
        /// Observed columns in dense variable order.
        columns: Vec<Vec<f64>>,
        /// Optional exact sigma-CI reference graph; not statistical discovery evidence.
        oracle: Option<CyclicGraphSpec>,
        /// Existing CI factory id, ignored only for an explicit exact oracle.
        ci: String,
        /// CI alpha in (0,1).
        alpha: f64,
        /// Conditioning-set search bound.
        max_cond_size: usize,
        /// Possible-D-Sep expansion bound; `None` derives it from the graph.
        #[serde(default)]
        pds_max_nodes: Option<usize>,
        /// Explicit simple-SCM premise.
        simple_scm: bool,
        /// Explicit sigma-faithfulness premise.
        sigma_faithful: bool,
        /// Independent equilibrium replicates; no dependent-series substitution.
        independent_equilibrium_replicates: bool,
    },
}

/// Typed graph answer, preserving identification/search and inducing-path meanings.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
pub enum CyclicGraphReport {
    /// Checked calculus rewrite; remaining intervention factors are not called identified.
    Calculus {
        /// `verified_rule`, `not_supported_by_criterion` or `budget_exhausted`.
        status: String,
        /// Whether the executable rewrite has no remaining intervention factors.
        fully_observational: bool,
        /// Checked source/executable functional mapping only after full verification.
        program: Option<crate::FunctionalProgramWire>,
        /// Human-readable executable expression.
        expression: Option<String>,
        /// Actual bounded sigma checks performed.
        sigma_checks: usize,
        /// Original theorem conditions and graph transformation.
        derivation: Vec<String>,
    },
    /// Graphical B-separation and its explicit unique-solution/independence premises.
    Bipartite {
        /// Graphical separation result.
        separated: bool,
        /// Variables determined by conditioning.
        determined: Vec<usize>,
        /// Variable causal-ordering clusters.
        variable_clusters: Vec<usize>,
        /// Equation causal-ordering clusters.
        equation_clusters: Vec<usize>,
        /// Scientific scope of the Markov interpretation.
        assumptions: String,
    },
    /// Domain-selector separation, conditional on stated BGCM semantics.
    DomainInvariance {
        /// Every outcome B-separated from the domain selector given conditioning.
        invariant: bool,
        /// Required scientific premises, not inferred from equation incidence.
        assumptions: String,
    },
    /// A retained functional or explicit unsuccessful identification attempt.
    Identify {
        /// `identified`, `not_identified_by_procedure`, or `budget_exhausted`.
        status: String,
        /// Readable rendering of the checked functional IR, when identified.
        expression: Option<String>,
        /// Checked functional IR for typed independent consumers.
        program: Option<crate::FunctionalProgramWire>,
        /// Theorem scope and recursive derivation.
        derivation: Vec<String>,
    },
    /// Sufficient-criterion result; false is not a non-identifiability proof.
    Backdoor {
        /// The proposed set passed both sigma-separation checks.
        valid: bool,
    },
    /// PAG equivalence-class evidence, not a recovered original graph/effect magnitude.
    Discover {
        /// Theorem-scoped ancestral and direct-edge conclusions; unproved relations omitted.
        conclusions: Vec<(u32, u32, String, String)>,
        /// `(node_a,node_b,mark_a,mark_b)` in dense order.
        edges: Vec<(u32, u32, String, String)>,
        /// Existing engine diagnostics, including search truncation where reported.
        diagnostics: Vec<String>,
        /// Cyclic PAG semantic boundary.
        interpretation: String,
        /// `sigma_oracle` or the sampled CI name.
        ci_source: String,
    },
}
fn mark(e: Endpoint) -> String {
    match e {
        Endpoint::Tail => "tail",
        Endpoint::Arrow => "arrow",
        Endpoint::Circle => "circle",
        Endpoint::Conflict => "conflict",
    }
    .into()
}
fn report_program(
    program: Option<&antecedent_expr::FunctionalProgram>,
) -> Result<(Option<crate::FunctionalProgramWire>, Option<String>), CyclicArtifactError> {
    let expression = program.map(|p| p.arena().pretty(p.mapping().executable));
    let program = program.map(crate::functional_program_to_wire).transpose().map_err(invalid)?;
    Ok((program, expression))
}

fn execute_domain_invariance(
    variables: usize,
    exogenous: &[usize],
    equations: &[Vec<usize>],
    changed_equations: &[usize],
    outcomes: &[usize],
    conditioning: &[usize],
    ctx: &ExecutionContext,
) -> Result<CyclicGraphReport, CyclicArtifactError> {
    // The selector input is one more variable than the request names.
    let _lease =
        admit_bipartite_size(ctx, variables.saturating_add(1), equations, "domain invariance")?;
    if outcomes.is_empty()
        || outcomes.iter().chain(conditioning).any(|&v| v >= variables)
        || changed_equations.iter().any(|&e| e >= equations.len())
    {
        return Err(invalid("domain invariance coordinates"));
    }
    let selector = variables;
    let mut incidence = equations.to_vec();
    for &equation in changed_equations {
        if !incidence[equation].contains(&selector) {
            incidence[equation].push(selector);
        }
    }
    let mut external = exogenous.to_vec();
    external.push(selector);
    let graph =
        antecedent_graph::bipartite::BipartiteCausalGraph::new(variables + 1, &external, incidence)
            .map_err(invalid)?;
    let mut invariant = true;
    for &outcome in outcomes {
        invariant &= graph.b_separates(outcome, selector, conditioning).map_err(invalid)?.separated;
    }
    Ok(CyclicGraphReport::DomainInvariance {invariant,assumptions:"BGCM domain-invariance recipe with a nonrandom selector input; every domain must have compatible measurable unique cluster solutions; original exogenous inputs independent; only named equations change".into()})
}

impl CyclicGraphRequest {
    fn execute_discovery(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<CyclicGraphReport, CyclicArtifactError> {
        use antecedent_discovery::{
            cyclic_fci::{CyclicFciPremises, SigmaCiOracle, discover_cyclic_fci},
            engine::DiscoveryWorkspace,
            fci::Fci,
        };
        let Self::Discover {
            seed,
            columns,
            oracle,
            ci,
            alpha,
            max_cond_size,
            pds_max_nodes,
            simple_scm,
            sigma_faithful,
            independent_equilibrium_replicates,
        } = self
        else {
            unreachable!("discovery helper is called only for a discovery request");
        };
        let n = columns.len();
        // Malformed arguments only: neither the number of columns nor the number of rows has a
        // ceiling of its own. The size of the search is admitted against the execution context
        // below, and a conditional-independence test name that is not registered is refused by
        // `ci_from_name`.
        if n == 0
            || !alpha.is_finite()
            || *alpha <= 0.0
            || *alpha >= 1.0
            || *max_cond_size > n
            || columns.iter().any(|c| c.len() < 4 || c.iter().any(|v| !v.is_finite()))
        {
            return Err(invalid("cyclic discovery inputs"));
        }
        let rows = columns.iter().map(Vec::len).max().unwrap_or(0);
        let _lease = admit_discovery_size(ctx, n, rows, *max_cond_size)?;
        let data = antecedent_data::TabularData::from_f64_columns(
            columns.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())),
        )
        .map_err(invalid)?;
        let mut engine = Fci::new();
        engine.constraints.alpha = *alpha;
        engine.constraints.max_cond_size = *max_cond_size;
        engine.pds_max_nodes = *pds_max_nodes;
        let ci_source = if let Some(graph) = oracle {
            if graph.nodes as usize != n {
                return Err(invalid("sigma oracle/column binding size"));
            }
            engine = engine.with_ci(std::sync::Arc::new(
                SigmaCiOracle::new(
                    graph.graph_in(ctx)?,
                    (0..graph.nodes).map(DenseNodeId::from_raw).collect(),
                )
                .map_err(invalid)?,
            ));
            "sigma_oracle".into()
        } else {
            engine = engine.with_ci(antecedent_stats::ci_from_name(ci).map_err(invalid)?);
            ci.clone()
        };
        let variables: Vec<_> =
            (0..u32::try_from(n).map_err(invalid)?).map(VariableId::from_raw).collect();
        let mut context = ctx.clone();
        context.rng = antecedent_core::RngFactory::from_seed(*seed);
        let answer = discover_cyclic_fci(
            &engine,
            CyclicFciPremises {
                simple_scm: *simple_scm,
                sigma_faithful: *sigma_faithful,
                independent_equilibrium_replicates: *independent_equilibrium_replicates,
            },
            &data,
            &variables,
            &mut DiscoveryWorkspace::default(),
            &context,
        )
        .map_err(invalid)?;
        let pag = &answer.discovery.evidence.graph;
        let mut edges = Vec::new();
        for i in 0..n {
            let a = DenseNodeId::from_raw(u32::try_from(i).map_err(invalid)?);
            for (b, at_a, at_b) in pag.neighbors(a) {
                if b.raw() > a.raw() {
                    edges.push((a.raw(), b.raw(), mark(at_a), mark(at_b)));
                }
            }
        }
        Ok(CyclicGraphReport::Discover {
            conclusions: antecedent_discovery::cyclic_fci::cyclic_pag_conclusions(pag, ctx)
                .map_err(invalid)?
                .into_iter()
                .map(|c| (c.source, c.target, c.relation, c.criterion))
                .collect(),
            edges,
            diagnostics: answer.discovery.diagnostics.iter().map(|d| format!("{d:?}")).collect(),
            interpretation: answer.interpretation.into(),
            ci_source,
        })
    }

    /// Execute through existing identification/discovery engines.
    #[allow(
        clippy::too_many_lines,
        reason = "typed scientific family dispatch retains distinct operator inputs and answer representations"
    )]
    pub fn execute(
        &self,
        ctx: &ExecutionContext,
    ) -> Result<CyclicGraphReport, CyclicArtifactError> {
        match self {
            Self::Calculus {
                graph,
                rule,
                x,
                y,
                z,
                w,
                io_scm,
                standard_measurable_spaces,
                max_checks,
            } => {
                use antecedent_identify::cyclic_calculus::{
                    CyclicCalculusStatus, apply_cyclic_calculus,
                };
                let answer = apply_cyclic_calculus(
                    &graph.graph_in(ctx)?,
                    *rule,
                    x,
                    y,
                    z,
                    w,
                    *io_scm,
                    *standard_measurable_spaces,
                    *max_checks,
                    ctx,
                )
                .map_err(invalid)?;
                let status = match answer.status {
                    CyclicCalculusStatus::Verified => "verified_rule",
                    CyclicCalculusStatus::NotSupportedByCriterion => "not_supported_by_criterion",
                    CyclicCalculusStatus::BudgetExhausted => "budget_exhausted",
                }
                .into();
                let (program, expression) = report_program(answer.program.as_ref())?;
                Ok(CyclicGraphReport::Calculus {
                    status,
                    fully_observational: w.is_empty(),
                    program,
                    expression,
                    sigma_checks: answer.sigma_checks,
                    derivation: answer.derivation,
                })
            }
            Self::Adjust {
                graph,
                outcomes,
                treatments,
                adjustment,
                continuous,
                io_scm,
                standard_measurable_spaces,
            } => {
                if !standard_measurable_spaces {
                    return Err(invalid(
                        "adjustment requires the standard-measurable-space premise",
                    ));
                }
                let program = antecedent_identify::cyclic_calculus::identify_cyclic_adjustment(
                    &graph.graph_in(ctx)?,
                    outcomes,
                    treatments,
                    adjustment,
                    *continuous,
                    CyclicIdPremises { io_scm: *io_scm, scc_product_density: false },
                )
                .map_err(invalid)?;
                let status =
                    if program.is_some() { "identified" } else { "not_supported_by_adjustment" }
                        .into();
                let (program, expression) = report_program(program.as_ref())?;
                Ok(CyclicGraphReport::Identify{status,program,expression,derivation:vec!["Forre-Mooij 2020 Corollary 8.4(4); ioSCM, standard measurable spaces, common support. Product-SCC density is not required for adjustment.".into()]})
            }

            Self::Bipartite {
                variables,
                exogenous,
                equations,
                replacement,
                x,
                y,
                conditioning,
            } => {
                let _lease = admit_bipartite_size(ctx, *variables, equations, "bipartite")?;
                let mut graph = antecedent_graph::bipartite::BipartiteCausalGraph::new(
                    *variables,
                    exogenous,
                    equations.clone(),
                )
                .map_err(invalid)?;
                if let Some((equation, variable)) = replacement {
                    graph = graph.replace_equation(*equation, *variable).map_err(invalid)?;
                }
                let result = graph.b_separates(*x, *y, conditioning).map_err(invalid)?;
                Ok(CyclicGraphReport::Bipartite {
                    separated: result.separated,
                    determined: result.determined,
                    variable_clusters: graph.variable_clusters().to_vec(),
                    equation_clusters: graph.equation_clusters().to_vec(),
                    assumptions: result.assumptions.into(),
                })
            }
            Self::DomainInvariance {
                variables,
                exogenous,
                equations,
                changed_equations,
                outcomes,
                conditioning,
            } => execute_domain_invariance(
                *variables,
                exogenous,
                equations,
                changed_equations,
                outcomes,
                conditioning,
                ctx,
            ),
            Self::Identify {
                graph,
                outcomes,
                treatments,
                continuous,
                max_steps,
                io_scm,
                scc_product_density,
            } => {
                let graph = graph.graph_in(ctx)?;
                let answer = identify_cyclic(
                    &graph,
                    outcomes,
                    treatments,
                    CyclicIdPremises { io_scm: *io_scm, scc_product_density: *scc_product_density },
                    *continuous,
                    *max_steps,
                    ctx,
                )
                .map_err(invalid)?;
                let status = match answer.status {
                    antecedent_identify::cyclic_id::CyclicIdStatus::Identified => "identified",
                    antecedent_identify::cyclic_id::CyclicIdStatus::NotIdentifiedByProcedure => {
                        "not_identified_by_procedure"
                    }
                    antecedent_identify::cyclic_id::CyclicIdStatus::BudgetExhausted => {
                        "budget_exhausted"
                    }
                }
                .into();
                let (program, expression) = report_program(answer.program.as_ref())?;
                Ok(CyclicGraphReport::Identify {
                    program,
                    status,
                    expression,
                    derivation: answer.derivation,
                })
            }
            Self::Backdoor {
                graph,
                outcomes,
                treatments,
                adjustment,
                io_scm,
                scc_product_density,
            } => {
                let graph = graph.graph_in(ctx)?;
                let valid = cyclic_backdoor_valid(
                    &graph,
                    outcomes,
                    treatments,
                    adjustment,
                    CyclicIdPremises { io_scm: *io_scm, scc_product_density: *scc_product_density },
                )
                .map_err(invalid)?;
                Ok(CyclicGraphReport::Backdoor { valid })
            }
            Self::Discover { .. } => self.execute_discovery(ctx),
        }
    }
}

/// Bytes charged to the memory limit per variable and equation of a bipartite graph: the
/// matching tables, the cluster labels and the node itself.
const BIPARTITE_BYTES_PER_NODE: u128 = 128;
/// Bytes charged to the memory limit per equation-variable incidence.
const BIPARTITE_BYTES_PER_INCIDENCE: u128 = 32;

/// Admission by size against the execution context, not a fixed variable count: the
/// causal-ordering matching allocates per variable and the acyclification is polynomial in the
/// incidence, quadratic only inside one cluster. `variables` counts every node of the graph
/// that will be built. The tables and incidences are leased from the memory limit and the
/// admission pool, and the incidence work is compared with the fit work limit.
fn admit_bipartite_size(
    ctx: &ExecutionContext,
    variables: usize,
    equations: &[Vec<usize>],
    what: &str,
) -> Result<antecedent_core::execution::AdmissionLease, CyclicArtifactError> {
    let incidences = equations.iter().fold(0_u128, |sum, e| sum.saturating_add(e.len() as u128));
    let nodes = (variables as u128).saturating_add(equations.len() as u128);
    let work = nodes.saturating_add(incidences);
    let bytes = nodes
        .saturating_mul(BIPARTITE_BYTES_PER_NODE)
        .saturating_add(incidences.saturating_mul(BIPARTITE_BYTES_PER_INCIDENCE));
    let limit = ctx.fit_work_limit();
    let refusal = |message: String| {
        invalid(format!(
            "{}{}: {}: {what} size exceeds the admitted variables or incidences: {message}. \
             Next attempt: request fewer variables, equations or incidences, or raise the \
             memory limit",
            antecedent_core::reason_code::PREFIX,
            antecedent_core::reason_code!("execution_resource_limit"),
            antecedent_core::reason_details::cyclic_family::RESPONSE_RESOURCE_LIMIT,
        ))
    };
    if work > u128::from(limit) {
        return Err(refusal(format!("{work} operations exceed the fit work limit {limit}")));
    }
    ctx.acquire_admission(0, u64::try_from(bytes).unwrap_or(u64::MAX)).map_err(
        |error| match error {
            antecedent_core::execution::AdmissionError::Cancelled => CyclicArtifactError::Cancelled,
            other => refusal(other.to_string()),
        },
    )
}

/// Detail of a cyclic discovery whose search the execution context does not fund.
const DISCOVERY_RESOURCE_DETAIL: &str =
    antecedent_core::reason_details::cyclic_family::DISCOVERY_RESOURCE_LIMIT;

/// Admission of a cyclic discovery by the size of its search, not by a column or row count.
///
/// The skeleton tests every pair against every conditioning set of at most `max_cond_size` of
/// the other columns, and each test reads the rows through a small regression; that quote is
/// compared with the fit work limit, and the retained columns and tables are leased from the
/// memory limit and the admission pool before the data are copied.
fn admit_discovery_size(
    ctx: &ExecutionContext,
    n: usize,
    rows: usize,
    max_cond_size: usize,
) -> Result<antecedent_core::execution::AdmissionLease, CyclicArtifactError> {
    let others = n.saturating_sub(2);
    let deepest = max_cond_size.min(others);
    // Number of conditioning sets of size at most `deepest` among the other columns.
    let mut sets = 0_u128;
    let mut choose = 1_u128;
    for k in 0..=deepest {
        sets = sets.saturating_add(choose);
        choose = choose.saturating_mul((others - k) as u128) / (k as u128 + 1);
    }
    let pairs = (n as u128).saturating_mul((n as u128).saturating_sub(1)) / 2;
    let width = deepest as u128 + 2;
    let work = pairs
        .saturating_mul(sets)
        .saturating_mul(rows as u128)
        .saturating_mul(width.saturating_mul(width));
    let bytes = (n as u128)
        .saturating_mul(rows as u128)
        .saturating_mul(8)
        .saturating_add((n as u128).saturating_mul(n as u128).saturating_mul(256))
        .saturating_add(65_536);
    let limit = ctx.fit_work_limit();
    let refusal = |message: String| {
        invalid(format!(
            "{}{}: {DISCOVERY_RESOURCE_DETAIL}: the discovery of {n} columns of {rows} rows \
             exceeds the execution context: {message}. Next attempt: use fewer columns, rows or \
             conditioning variables, or raise the fit work limit or the memory limit",
            antecedent_core::reason_code::PREFIX,
            antecedent_core::reason_code!("execution_resource_limit"),
        ))
    };
    if work > u128::from(limit) {
        return Err(refusal(format!("{work} operations exceed the fit work limit {limit}")));
    }
    ctx.acquire_admission(0, u64::try_from(bytes).unwrap_or(u64::MAX)).map_err(
        |error| match error {
            antecedent_core::execution::AdmissionError::Cancelled => CyclicArtifactError::Cancelled,
            other => refusal(other.to_string()),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bipartite(variables: usize, equations: Vec<Vec<usize>>) -> CyclicGraphRequest {
        CyclicGraphRequest::Bipartite {
            variables,
            exogenous: Vec::new(),
            equations,
            replacement: None,
            x: 0,
            y: 1,
            conditioning: Vec::new(),
        }
    }

    #[test]
    fn bipartite_request_is_admitted_by_the_context_before_any_allocation() {
        // `variables` sizes the matching tables; a few bytes of request must not ask for them.
        let ctx = ExecutionContext::for_tests(1).with_fit_work_limit(10_000);
        for variables in [10_001_usize, u32::MAX as usize] {
            let error = bipartite(variables, Vec::new()).execute(&ctx).unwrap_err();
            let text = error.to_string();
            assert!(text.contains("bipartite size exceeds"), "{text}");
            assert!(text.contains("execution_resource_limit"), "{text}");
            assert!(
                text.contains(
                    antecedent_core::reason_details::cyclic_family::RESPONSE_RESOURCE_LIMIT
                ),
                "{text}"
            );
        }
        let wide = vec![(0..100).collect::<Vec<_>>(); 100];
        let error = bipartite(100, wide).execute(&ctx).unwrap_err();
        assert!(error.to_string().contains("bipartite size exceeds"), "{error}");
        // The former variable ceiling no longer applies under the default context.
        let above = ExecutionContext::for_tests(1);
        let outcome = bipartite(16_385, Vec::new()).execute(&above);
        assert!(outcome.is_ok() || !outcome.unwrap_err().to_string().contains("size exceeds"));
    }

    #[test]
    fn small_bipartite_request_still_executes() {
        let ctx = ExecutionContext::for_tests(1);
        let report = bipartite(2, vec![vec![0], vec![0, 1]]).execute(&ctx).unwrap();
        assert!(matches!(report, CyclicGraphReport::Bipartite { .. }));
    }

    #[test]
    fn domain_invariance_checks_coordinates_before_constructing_the_selector() {
        let ctx = ExecutionContext::for_tests(1);
        let request = CyclicGraphRequest::DomainInvariance {
            variables: 2,
            exogenous: vec![0],
            equations: vec![vec![0, 1]],
            changed_equations: vec![0],
            outcomes: vec![2],
            conditioning: vec![],
        };
        let error = request.execute(&ctx).unwrap_err();
        assert!(error.to_string().contains("domain invariance coordinates"));
    }

    #[test]
    fn cyclic_discovery_refuses_empty_columns_before_fitting() {
        let request = CyclicGraphRequest::Discover {
            seed: 0,
            columns: vec![],
            oracle: None,
            ci: "fisher_z".into(),
            alpha: 0.05,
            max_cond_size: 0,
            pds_max_nodes: Some(10),
            simple_scm: true,
            sigma_faithful: true,
            independent_equilibrium_replicates: true,
        };
        let error = request.execute(&ExecutionContext::for_tests(1)).unwrap_err();
        assert!(error.to_string().contains("cyclic discovery inputs"));
    }

    #[test]
    fn cyclic_discovery_is_admitted_by_the_context_not_by_a_column_count() {
        let wide = |nodes: usize| CyclicGraphRequest::Discover {
            seed: 0,
            columns: vec![vec![0.0, 1.0, 2.0, 3.5, 5.0]; nodes],
            oracle: None,
            ci: "fisher_z".into(),
            alpha: 0.05,
            max_cond_size: 2,
            pds_max_nodes: Some(10),
            simple_scm: true,
            sigma_faithful: true,
            independent_equilibrium_replicates: true,
        };
        // A tight fit work limit refuses a wide discovery as a resource limit.
        let tight = ExecutionContext::for_tests(1).with_fit_work_limit(1_000);
        let text = wide(40).execute(&tight).unwrap_err().to_string();
        assert!(text.contains("execution_resource_limit"), "{text}");
        assert!(
            text.contains(antecedent_core::reason_details::cyclic_family::DISCOVERY_RESOURCE_LIMIT),
            "{text}"
        );
        // Past the former 32 columns, the default context does not refuse for size.
        let roomy = ExecutionContext::for_tests(1);
        let outcome = wide(33).execute(&roomy);
        assert!(
            outcome.is_ok()
                || !outcome.unwrap_err().to_string().contains("discovery_resource_limit")
        );
    }

    #[test]
    fn requests_with_invalid_inputs_are_refused_before_any_work() {
        let ctx = ExecutionContext::for_tests(1);
        let cases = [
            (
                "domain invariance coordinates",
                "domain invariance coordinates",
                CyclicGraphRequest::DomainInvariance {
                    variables: 2,
                    exogenous: vec![0],
                    equations: vec![vec![0, 1]],
                    changed_equations: vec![0],
                    outcomes: vec![2],
                    conditioning: vec![],
                },
            ),
            (
                "discovery with empty columns",
                "cyclic discovery inputs",
                CyclicGraphRequest::Discover {
                    seed: 0,
                    columns: vec![],
                    oracle: None,
                    ci: "fisher_z".into(),
                    alpha: 0.05,
                    max_cond_size: 0,
                    pds_max_nodes: Some(10),
                    simple_scm: true,
                    sigma_faithful: true,
                    independent_equilibrium_replicates: true,
                },
            ),
        ];
        for (case, fragment, request) in cases {
            let error = request.execute(&ctx).unwrap_err();
            assert!(
                matches!(error, CyclicArtifactError::Invalid(_))
                    && error.to_string().contains(fragment),
                "{case}: expected a refusal naming {fragment}, got {error}"
            );
        }
    }

    #[test]
    #[allow(deprecated, reason = "verify the released graph constructor alongside graph_in")]
    fn a_cyclic_spec_is_admitted_by_the_pool_not_by_the_historical_integers() {
        let mut ctx = ExecutionContext::for_tests(1);
        ctx.set_memory_limit(Some(1));
        let inside = CyclicGraphSpec { nodes: 32, directed: Vec::new(), bidirected: Vec::new() };
        assert_eq!(inside.graph().unwrap().node_count(), 32, "inside the historical shape");
        assert_eq!(
            inside.graph_in(&ctx).unwrap().node_count(),
            32,
            "inside the historical shape ignores a small pool"
        );
        let empty = CyclicGraphSpec { nodes: 0, directed: Vec::new(), bidirected: Vec::new() };
        let error = empty.graph_in(&ctx).unwrap_err().to_string();
        assert!(error.contains("cyclic graph bounds"), "zero nodes are refused: {error}");

        let wide = CyclicGraphSpec { nodes: 33, directed: Vec::new(), bidirected: Vec::new() };
        let error = wide.graph().unwrap_err().to_string();
        assert!(error.contains("cyclic graph bounds"), "the released graph keeps its cap: {error}");
        ctx.set_memory_limit(Some(33u64 * 64));
        assert_eq!(wide.graph_in(&ctx).unwrap().node_count(), 33, "pool admits the wide spec");

        ctx.set_memory_limit(Some(8));
        let text = wide.graph_in(&ctx).unwrap_err().to_string();
        assert!(text.contains("search.memory"), "{text}");
        assert!(text.contains("cyclic graph"), "{text}");
        assert!(!text.contains("at most"), "{text}");
        let many_edges =
            CyclicGraphSpec { nodes: 2, directed: vec![(0, 1); 1025], bidirected: Vec::new() };
        let refused = many_edges.graph_in(&ctx).unwrap_err().to_string();
        assert!(refused.contains("search.memory"), "{refused}");
        let error = many_edges.graph().unwrap_err().to_string();
        assert!(
            error.contains("cyclic graph bounds"),
            "the released graph keeps its edge cap: {error}"
        );
    }
}
