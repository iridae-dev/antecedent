//! Temporal graph discovery routes.
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::*;

/// Run lagged PCMCI discovery.
///
/// NumPy columns in, structured link list out once. Batch CI only (no per-query Python loop
/// unless `ci` is an explicit slow-path callable — ).
/// `ci` selects a named test (default `parcorr`) or a Python batch callable.
#[pyfunction]
#[pyo3(signature = (names, columns, *, max_lag=1, alpha=0.05, fdr=true, seed=1, ci=None, weights=None, threads=None, cancel=None, max_cond_size=2, unit_lengths=None, background_knowledge=None, prepare_only=false))]
fn discover_pcmci(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    ci: Option<Bound<'_, PyAny>>,
    weights: Option<Vec<f64>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    max_cond_size: usize,
    unit_lengths: Option<Vec<usize>>,
    background_knowledge: Option<String>,
    prepare_only: bool,
) -> PyResult<SearchOutput> {
    crate::bridge::check_work("max_cond_size", max_cond_size as u64, 0)?;
    let knowledge = knowledge_arg(background_knowledge.as_deref())?;
    let identity = knowledge_identity(&knowledge);
    run_series_discovery(
        py,
        names,
        columns,
        seed,
        ci,
        weights,
        unit_lengths,
        threads,
        cancel,
        |units, panel, variables, ci_impl, ci_name, ctx, names| {
            let params = DiscoverParams {
                max_lag,
                alpha,
                fdr: fdr.then(FdrAdjustment::bh),
                ci: ci_impl,
                multi_dataset: MultiDatasetConstraints::default(),
                max_cond_size,
                knowledge,
            };
            let names = names.to_vec();
            dispatch_search(
                prepare_only.then_some(SearchChecks {
                    conditioning: Some(max_cond_size),
                    ..Default::default()
                }),
                DiscoverySpec::pcmci(params, ci_name.clone()),
                series_input(units, panel),
                variables,
                ctx,
                |structure| match structure {
                    DiscoveredStructure::TemporalDag(result) => Some(result),
                    _ => None,
                },
                move |result, route| {
                    let names = names.as_slice();
                    let slot = ReviewSlot::TemporalGraph(result.review.clone());
                    Ok(SearchOutput::Standard(
                        discovery_result_fields(
                            names,
                            &result.evidence.links,
                            &result.sepsets,
                            result.algorithm.id.as_ref(),
                            result.algorithm.config.as_ref(),
                            &result.performance,
                            result.review.pending_edges.len() as u64,
                            ci_name.clone(),
                            0,
                            0,
                            0,
                            Vec::new(),
                        )
                        .with_knowledge(identity.clone())
                        .with_review(slot, names)
                        .with_route(route),
                    ))
                },
            )
        },
    )
}

/// Run PCMCI+ discovery returning links plus oriented temporal CPDAG summary.
#[pyfunction]
#[pyo3(signature = (names, columns, *, max_lag=1, alpha=0.05, fdr=true, seed=1, ci=None, weights=None, threads=None, cancel=None, max_cond_size=2, unit_lengths=None, background_knowledge=None, prepare_only=false))]
fn discover_pcmci_plus(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    ci: Option<Bound<'_, PyAny>>,
    weights: Option<Vec<f64>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    max_cond_size: usize,
    unit_lengths: Option<Vec<usize>>,
    background_knowledge: Option<String>,
    prepare_only: bool,
) -> PyResult<SearchOutput> {
    crate::bridge::check_work("max_cond_size", max_cond_size as u64, 0)?;
    let knowledge = knowledge_arg(background_knowledge.as_deref())?;
    let identity = knowledge_identity(&knowledge);
    run_series_discovery(
        py,
        names,
        columns,
        seed,
        ci,
        weights,
        unit_lengths,
        threads,
        cancel,
        |units, panel, variables, ci_impl, ci_name, ctx, names| {
            let params = DiscoverParams {
                max_lag,
                alpha,
                fdr: fdr.then(FdrAdjustment::bh),
                ci: ci_impl,
                multi_dataset: MultiDatasetConstraints::default(),
                max_cond_size,
                knowledge,
            };
            let names = names.to_vec();
            dispatch_search(
                prepare_only.then_some(SearchChecks {
                    conditioning: Some(max_cond_size),
                    ..Default::default()
                }),
                DiscoverySpec::pcmci_plus(params, ci_name.clone()),
                series_input(units, panel),
                variables,
                ctx,
                |structure| match structure {
                    DiscoveredStructure::TemporalCpdag(result) => Some(result),
                    _ => None,
                },
                move |result, route| {
                    let names = names.as_slice();
                    let cpdag = &result.evidence.graph;
                    let directed = cpdag.directed_edge_count() as u64;
                    let undirected = cpdag.undirected_edge_count() as u64;
                    let pending = result.review.pending_edges.len() as u64
                        + result.review.pending_undirected.len() as u64;
                    let graph_edges = cpdag_graph_edges(names, cpdag);
                    Ok(SearchOutput::Standard(
                        discovery_result_fields(
                            names,
                            &result.evidence.links,
                            &result.sepsets,
                            result.algorithm.id.as_ref(),
                            result.algorithm.config.as_ref(),
                            &result.performance,
                            pending,
                            ci_name.clone(),
                            cpdag.node_count() as u64,
                            directed,
                            undirected,
                            graph_edges,
                        )
                        .with_knowledge(identity.clone())
                        .with_review(ReviewSlot::TemporalCpdag(result.review.clone()), names)
                        .with_route(route),
                    ))
                },
            )
        },
    )
}

/// Run LPCMCI discovery returning links plus temporal PAG summary (no per-edge GIL).
#[pyfunction]
#[pyo3(signature = (names, columns, *, max_lag=1, alpha=0.05, fdr=true, seed=1, ci=None, weights=None, threads=None, cancel=None, max_cond_size=2, unit_lengths=None, prepare_only=false))]
fn discover_lpcmci(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    ci: Option<Bound<'_, PyAny>>,
    weights: Option<Vec<f64>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    max_cond_size: usize,
    unit_lengths: Option<Vec<usize>>,
    prepare_only: bool,
) -> PyResult<SearchOutput> {
    crate::bridge::check_work("max_cond_size", max_cond_size as u64, 0)?;
    run_series_discovery(
        py,
        names,
        columns,
        seed,
        ci,
        weights,
        unit_lengths,
        threads,
        cancel,
        |units, panel, variables, ci_impl, ci_name, ctx, names| {
            let params = DiscoverParams {
                max_lag,
                alpha,
                fdr: fdr.then(FdrAdjustment::bh),
                ci: ci_impl,
                multi_dataset: MultiDatasetConstraints::default(),
                max_cond_size,
                knowledge: BackgroundKnowledge::default(),
            };
            let names = names.to_vec();
            dispatch_search(
                prepare_only.then_some(SearchChecks {
                    conditioning: Some(max_cond_size),
                    ..Default::default()
                }),
                DiscoverySpec::lpcmci(params, ci_name.clone()),
                series_input(units, panel),
                variables,
                ctx,
                |structure| match structure {
                    DiscoveredStructure::TemporalPag(result) => Some(result),
                    _ => None,
                },
                move |result, route| {
                    let names = names.as_slice();
                    let pag = &result.evidence.graph;
                    let pending = result.review.pending_circles.len() as u64;
                    let directed = pag_definite_directed_edge_count(pag);
                    let graph_edges = pag_graph_edges(names, pag)?;
                    let circle_edges = circle_edge_count(&graph_edges);
                    let slot = ReviewSlot::TemporalPag(
                        result.evidence.graph.clone(),
                        result.review.clone(),
                    );
                    Ok(SearchOutput::Standard(
                        discovery_result_fields(
                            names,
                            &result.evidence.links,
                            &result.sepsets,
                            result.algorithm.id.as_ref(),
                            result.algorithm.config.as_ref(),
                            &result.performance,
                            pending,
                            ci_name.clone(),
                            pag.node_count() as u64,
                            directed,
                            0,
                            graph_edges,
                        )
                        .with_pag_circle_edges(circle_edges)
                        .with_review(slot, names)
                        .with_route(route),
                    ))
                },
            )
        },
    )
}

/// J-PCMCI+ over multiple environments (one GIL crossing).
///
/// `env_columns` is a list of column batches (each env: same `names` order).
/// Optional `context_names` lists observed context columns (must appear in `names`);
/// remaining names are treated as system variables.
#[pyfunction]
#[pyo3(signature = (
    names,
    env_columns,
    *,
    max_lag=1,
    alpha=0.05,
    fdr=true,
    seed=1,
    ci=None,
    weights=None,
    threads=None,
    cancel=None,
    context_names=None,
    include_space_dummy=true,
    include_time_dummy=false,
    space_dummy_ci="scalar",
    time_dummy_encoding="integer",
    time_dummy_ci="scalar",
    max_cond_size=2, prepare_only=false))]
fn discover_jpcmci_plus(
    py: Python<'_>,
    names: Vec<String>,
    env_columns: Vec<Vec<NumericColumn<'_>>>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    ci: Option<Bound<'_, PyAny>>,
    weights: Option<Vec<f64>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    context_names: Option<Vec<String>>,
    include_space_dummy: bool,
    include_time_dummy: bool,
    space_dummy_ci: &str,
    time_dummy_encoding: &str,
    time_dummy_ci: &str,
    max_cond_size: usize,
    prepare_only: bool,
) -> PyResult<SearchOutput> {
    crate::bridge::check_work("max_cond_size", max_cond_size as u64, 0)?;
    if env_columns.is_empty() {
        return Err(crate::value_err("discover_jpcmci_plus needs ≥1 environment"));
    }
    let mut batches = Vec::with_capacity(env_columns.len());
    for cols in &env_columns {
        batches.push(numeric_columns_to_batch(&names, cols)?);
    }
    let (ci_impl, ci_name, is_callback) = callbacks::resolve_ci_arg(ci.as_ref(), weights)?;
    let context_names = context_names.unwrap_or_default();
    let threads = if is_callback { Some(1) } else { threads };
    drop(env_columns);

    detach_catch(py, move || {
        let mut series_list = Vec::with_capacity(batches.len());
        let mut all_variables = Vec::new();
        for (i, batch) in batches.iter().enumerate() {
            let (series, vars) = series_from_batch(batch)?;
            if i == 0 {
                all_variables = vars;
            }
            series_list.push(series);
        }
        let multi = MultiEnvironmentData::try_new(Arc::from(series_list)).map_err(py_err)?;

        let mut context_ids = Vec::new();
        for cname in &context_names {
            let Some(idx) = names.iter().position(|n| n == cname) else {
                return Err(crate::value_err(format!(
                    "context_names entry '{cname}' not found in names"
                )));
            };
            context_ids.push(all_variables[idx]);
        }
        let system: Vec<VariableId> =
            all_variables.iter().copied().filter(|v| !context_ids.contains(v)).collect();
        if system.is_empty() {
            return Err(crate::value_err(
                "discover_jpcmci_plus needs ≥1 system variable after excluding context_names",
            ));
        }

        let (space_dummy_ci, time_dummy_encoding, time_dummy_ci) =
            parse_dummy_ci_modes(space_dummy_ci, time_dummy_encoding, time_dummy_ci)?;
        let params = DiscoverParams {
            max_lag,
            alpha,
            fdr: fdr.then(FdrAdjustment::bh),
            ci: ci_impl,
            multi_dataset: MultiDatasetConstraints {
                context_variables: Arc::from(context_ids),
                include_space_dummy,
                include_time_dummy,
                space_dummy_ci,
                time_dummy_encoding,
                time_dummy_ci,
                ..MultiDatasetConstraints::default()
            },
            max_cond_size,
            knowledge: BackgroundKnowledge::default(),
        };
        let ctx =
            crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
        dispatch_search(
            prepare_only.then_some(SearchChecks {
                conditioning: Some(max_cond_size),
                ..Default::default()
            }),
            DiscoverySpec::jpcmci_plus(params, ci_name.clone()),
            DiscoverInput::MultiEnv(multi),
            &system,
            &ctx,
            |structure| match structure {
                DiscoveredStructure::TemporalCpdag(result) => Some(result),
                _ => None,
            },
            move |result, route| {
                let cpdag = &result.evidence.graph;
                let graph_edges = cpdag_graph_edges(&names, cpdag);
                let slot = ReviewSlot::TemporalCpdag(result.review.clone());
                Ok(SearchOutput::Standard(
                    discovery_result_fields(
                        &names,
                        &result.evidence.links,
                        &result.sepsets,
                        result.algorithm.id.as_ref(),
                        result.algorithm.config.as_ref(),
                        &result.performance,
                        result.review.pending_undirected.len() as u64,
                        ci_name.clone(),
                        cpdag.node_count() as u64,
                        cpdag.directed_edge_count() as u64,
                        cpdag.undirected_edge_count() as u64,
                        graph_edges,
                    )
                    .with_review(slot, &names)
                    .with_route(route),
                ))
            },
        )
    })
}

/// Two-regime half-split assignment (opt-in helper for RPCMCI; not applied by default).
#[pyfunction(name = "two_regime_half_split")]
fn two_regime_half_split_py(series_len: usize) -> Vec<u32> {
    two_regime_half_split(series_len).regimes.iter().map(|r| r.raw()).collect()
}

type LearningWire = (u32, bool, u32, u32, f64, Option<usize>);

fn rpcmci_spec(
    params: DiscoverParams,
    ci_name: impl Into<Arc<str>>,
    regimes: Option<Vec<u32>>,
    learning: Option<LearningWire>,
    rows: usize,
) -> PyResult<DiscoverySpec> {
    use antecedent::discovery::{RegimeCountPolicy, RpcmciLearning};
    match (regimes, learning) {
        (None, Some((count, bic, starts, max_iterations, switch_penalty, min_len))) => {
            let count = if bic {
                RegimeCountPolicy::Bic { max_regimes: count }
            } else {
                RegimeCountPolicy::Fixed(count)
            };
            DiscoverySpec::rpcmci_learn(
                params,
                min_len,
                RpcmciLearning { count, starts, max_iterations, switch_penalty },
                ci_name,
            )
            .map_err(py_err)
        }
        (Some(regimes), None) => {
            if regimes.len() != rows {
                return Err(crate::value_err(format!(
                    "regimes length {} != series length {rows}",
                    regimes.len(),
                )));
            }
            let assignment = RegimeAssignment::try_new(
                regimes.into_iter().map(RegimeId::from_raw).collect::<Vec<_>>(),
            )
            .map_err(|e| crate::value_err(e.to_string()))?;
            Ok(DiscoverySpec::rpcmci(params, assignment, None, ci_name))
        }
        _ => Err(crate::value_err(
            "RPCMCI requires exactly one of a supplied assignment or a regime count policy",
        )),
    }
}

/// RPCMCI using supplied labels or a seeded regime-learning policy.
#[pyfunction]
#[pyo3(signature = (names, columns, *, regimes=None, learning=None, max_lag=1, alpha=0.05, fdr=true, seed=1, ci=None, weights=None, threads=None, cancel=None, max_cond_size=2, prepare_only=false))]
fn discover_rpcmci(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    regimes: Option<Vec<u32>>,
    learning: Option<LearningWire>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    ci: Option<Bound<'_, PyAny>>,
    weights: Option<Vec<f64>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    max_cond_size: usize,
    prepare_only: bool,
) -> PyResult<SearchOutput> {
    crate::bridge::check_work("max_cond_size", max_cond_size as u64, 0)?;
    let batch = numeric_columns_to_batch(&names, &columns)?;
    let (ci_impl, ci_name, is_callback) = callbacks::resolve_ci_arg(ci.as_ref(), weights)?;
    drop(columns);
    let threads = if is_callback { Some(1) } else { threads };
    detach_catch(py, move || {
        let (series, variables) = series_from_batch(&batch)?;
        let params = DiscoverParams {
            max_lag,
            alpha,
            fdr: fdr.then(FdrAdjustment::bh),
            ci: ci_impl,
            multi_dataset: MultiDatasetConstraints::default(),
            max_cond_size,
            knowledge: BackgroundKnowledge::default(),
        };
        let ctx =
            crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
        dispatch_search(
            prepare_only.then_some(SearchChecks {
                conditioning: Some(max_cond_size),
                ..Default::default()
            }),
            rpcmci_spec(params, ci_name, regimes, learning, series.row_count())?,
            DiscoverInput::Series(series),
            &variables,
            &ctx,
            |structure| match structure {
                DiscoveredStructure::Regimes(result) => Some(result),
                _ => None,
            },
            move |result, route| {
                let mut regime_ids = Vec::new();
                let mut directed = Vec::new();
                let mut undirected = Vec::new();
                let mut marked_edges = Vec::new();
                for (rid, g) in result.graphs.graphs.iter() {
                    regime_ids.push(rid.raw());
                    directed.push(g.directed_edge_count() as u64);
                    undirected.push(g.undirected_edge_count() as u64);
                    marked_edges.push(
                        g.edges()
                            .into_iter()
                            .map(|e| {
                                let (a, al) = node_ref_parts(&names, g.nodes()[e.a.as_usize()]);
                                let (b, bl) = node_ref_parts(&names, g.nodes()[e.b.as_usize()]);
                                (
                                    a,
                                    al,
                                    endpoint_name(e.at_a).to_owned(),
                                    b,
                                    bl,
                                    endpoint_name(e.at_b).to_owned(),
                                )
                            })
                            .collect(),
                    );
                }
                let result_stamp = route.execution.result().executed_contract();
                let learning = result.learning.as_ref();
                Ok(SearchOutput::Regimes(RpcmciDiscoverySummary {
                    algorithm: result.algorithm.id.to_string(),
                    n_regimes: regime_ids.len() as u64,
                    regime_ids,
                    directed_edges: directed,
                    undirected_edges: undirected,
                    assignments: result.assignments.regimes.iter().map(|id| id.raw()).collect(),
                    marked_edges,
                    seed: learning.map(|diag| diag.seed),
                    converged: learning.map(|diag| diag.converged),
                    iterations: learning.map(|diag| diag.iterations),
                    candidate_scores: learning
                        .map(|diag| diag.candidate_scores.clone())
                        .unwrap_or_default(),
                    infeasible_counts: learning
                        .map(|diag| diag.infeasible_counts.clone())
                        .unwrap_or_default(),
                    assignment_agreement: learning.and_then(|diag| diag.assignment_agreement),
                    graph_agreement: learning
                        .map(|diag| diag.graph_agreement.clone())
                        .unwrap_or_default(),
                    successful_starts: learning.map(|diag| diag.successful_starts),
                    diagnostics: result
                        .diagnostics
                        .iter()
                        .map(|d| (d.code.to_string(), d.message.to_string()))
                        .collect(),
                    program_identity: route.execution.lowered_identity().map(|id| id.to_hex()),
                    data_identity: result_stamp
                        .map(|stamp| stamp.inspection_data_snapshot.to_hex()),
                }))
            },
        )
    })
}

/// RPCMCI discovery accepted through the Rust review gate.
///
/// Returns the accepted structure as a `TemporalDag` or `TemporalCpdag`. A
/// single accepted graph exists only when discovery found one regime; more
/// regimes raise `ReviewRequired` (each regime's CPDAG is reviewed separately).
/// `accept_discovered=False` leaves pending undirected edges under review.
#[pyfunction]
#[pyo3(signature = (names, columns, *, regimes=None, learning=None, max_lag=1, alpha=0.05, fdr=true, seed=1, ci=None, weights=None, threads=None, cancel=None, max_cond_size=2, accept_discovered=true))]
fn accept_rpcmci(
    py: Python<'_>,
    names: Vec<String>,
    columns: Vec<NumericColumn<'_>>,
    regimes: Option<Vec<u32>>,
    learning: Option<LearningWire>,
    max_lag: u32,
    alpha: f64,
    fdr: bool,
    seed: u64,
    ci: Option<Bound<'_, PyAny>>,
    weights: Option<Vec<f64>>,
    threads: Option<u32>,
    cancel: Option<crate::PyCancellationToken>,
    max_cond_size: usize,
    accept_discovered: bool,
) -> PyResult<Py<PyAny>> {
    crate::bridge::check_work("max_cond_size", max_cond_size as u64, 0)?;
    let batch = numeric_columns_to_batch(&names, &columns)?;
    let (ci_impl, ci_name, is_callback) = callbacks::resolve_ci_arg(ci.as_ref(), weights)?;
    drop(columns);
    let threads = if is_callback { Some(1) } else { threads };
    let out_names = names.clone();
    let accepted = detach_catch(py, move || {
        let (series, variables) = series_from_batch(&batch)?;
        let params = DiscoverParams {
            max_lag,
            alpha,
            fdr: fdr.then(FdrAdjustment::bh),
            ci: ci_impl,
            multi_dataset: MultiDatasetConstraints::default(),
            max_cond_size,
            knowledge: BackgroundKnowledge::default(),
        };
        let ctx =
            crate::py_execution_context_cancel(seed, crate::resolve_user_threads(threads), cancel);
        let (result, _route) = compiled_search(
            rpcmci_spec(params, ci_name, regimes, learning, series.row_count())?,
            DiscoverInput::Series(series),
            &variables,
            &ctx,
            |structure| match structure {
                DiscoveredStructure::Regimes(result) => Some(result),
                _ => None,
            },
        )?;
        crate::accept_rpcmci_review(&result, accept_discovered).map_err(py_err)
    })?;
    match accepted.graph_ref() {
        GraphRef::TemporalDag(dag) => {
            Ok(Py::new(py, graphs::TemporalDag { dag: dag.clone(), names: out_names })?.into_any())
        }
        GraphRef::TemporalCpdag(cpdag) => {
            Ok(Py::new(py, graphs::TemporalCpdag { cpdag: cpdag.clone(), names: out_names })?
                .into_any())
        }
        _ => Err(crate::value_err("RPCMCI acceptance produced no temporal graph")),
    }
}

pub(super) fn register_first(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(accept_rpcmci, m)?)?;
    m.add_function(wrap_pyfunction!(discover_pcmci, m)?)?;
    m.add_function(wrap_pyfunction!(discover_pcmci_plus, m)?)?;
    Ok(())
}

pub(super) fn register_remaining(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(discover_lpcmci, m)?)?;
    m.add_function(wrap_pyfunction!(discover_jpcmci_plus, m)?)?;
    m.add_function(wrap_pyfunction!(discover_rpcmci, m)?)?;
    m.add_function(wrap_pyfunction!(two_regime_half_split_py, m)?)?;
    Ok(())
}
