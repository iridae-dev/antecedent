//! Numerical oracle independent of symbolic ID: enumerate latent binary SCMs.
#![allow(
    clippy::cast_possible_truncation,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)] // All casts are binary levels or three-node coordinates.
use antecedent_core::{
    DistributionAvailability, EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext,
    RegimeId, RegimeKind, Value, VariableId,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactEvaluationPlan,
    ExactEvaluationSpec, ExactTransportData, LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{
    ClassicalTransportQuery, ClassicalTransportResult, SidLimits,
    identify_classical_transport,
};
use std::sync::Arc;
fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}
fn d(i: u32) -> DenseNodeId {
    DenseNodeId::from_raw(i)
}
fn bernoulli(value: usize, probability: f64) -> f64 {
    if value == 1 { probability } else { 1.0 - probability }
}

#[test]
fn recursive_frontdoor_matches_independent_latent_scm_enumeration() {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(d(0), d(1)).unwrap();
    graph.insert_directed(d(1), d(2)).unwrap();
    graph.insert_bidirected(d(0), d(2)).unwrap();
    let diagram = SelectionDiagram::try_new(graph, [v(2)]).unwrap();
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(2)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let ctx = ExecutionContext::for_tests(12);
    let ClassicalTransportResult::Identified(derivation) =
        identify_classical_transport(&diagram, &query, SidLimits::default(), &ctx).unwrap()
    else {
        panic!("identifiable frontdoor");
    };
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(7),
        RegimeKind::Observational,
        EvidenceKind::Available,
        [],
        [],
        [v(0), v(1), v(2)],
        "target",
        DistributionAvailability::Joint,
    )
    .unwrap();
    let catalog = EvidenceCatalog::try_new([], [regime], [], None).unwrap();
    let functional = derivation.bind_catalog(&catalog).unwrap();
    for latent_mass in [0.2, 0.5, 0.8] {
        for mediator_shift in [0.25, 0.55] {
            let mut observational = vec![0.0; 8];
            for u in 0..2 {
                for x in 0..2 {
                    for m in 0..2 {
                        for y in 0..2 {
                            let mass = bernoulli(u, latent_mass)
                                * bernoulli(x, if u == 1 { 0.8 } else { 0.2 })
                                * bernoulli(m, 0.15 + mediator_shift * x as f64)
                                * bernoulli(y, 0.1 + 0.45 * m as f64 + 0.2 * u as f64);
                            observational[x * 4 + m * 2 + y] += mass;
                        }
                    }
                }
            }
            let axes: Vec<_> = (0..3)
                .map(|i| DiscreteAxis {
                    variable: v(i),
                    values: Arc::from([Value::Int64(0), Value::Int64(1)]),
                })
                .collect();
            let law = ExactDiscreteLaw::try_new(
                "target",
                RegimeId::from_raw(7),
                [],
                axes,
                observational,
                "oracle",
                LawTolerance::default(),
            )
            .unwrap();
            let data = ExactTransportData::try_new([law], 1000).unwrap();
            for x in 0..2 {
                let mut truth = [0.0; 2];
                for u in 0..2 {
                    for m in 0..2 {
                        for (y, mass) in truth.iter_mut().enumerate() {
                            *mass += bernoulli(u, latent_mass)
                                * bernoulli(m, 0.15 + mediator_shift * x as f64)
                                * bernoulli(y, 0.1 + 0.45 * m as f64 + 0.2 * u as f64);
                        }
                    }
                }
                let plan = ExactEvaluationPlan::compile(
                    ExactEvaluationSpec {
                        arena: functional.arena(),
                        root: functional.root(),
                        outcomes: [v(2)].into(),
                        request: Assignment::from_pairs([(v(0), Value::Int64(x))]),
                        limits: ExactEvaluationLimits::default(),
                        tolerance: LawTolerance::default(),
                    },
                    data.clone(),
                    &ctx,
                )
                .unwrap();
                let result = plan.evaluate(&ctx).unwrap();
                for (actual, expected) in result.probabilities.iter().zip(truth.iter()) {
                    assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
                }
                assert!((result.mean(v(2)).unwrap() - truth[1]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn three_node_selection_graphs_agree_with_full_experimental_oracle() {
    three_node_selection_sweep(0);
}

fn three_node_selection_sweep(x: u32) {
    // Domain: all 64 ordered three-node ADMGs × 8 selection patterns × 3
    // independent Bernoulli latent-SCM parameterizations. Truth is the target
    // interventional P(Y=1 | do(X=x)), not a second wrapper of the same formula.
    sweep(&[x], 2, &[(0.12, 0.16, 0.12, 0.09), (0.08, 0.14, 0.11, 0.07), (0.18, 0.10, 0.08, 0.05)]);
}

#[allow(clippy::too_many_lines, reason = "Independent exhaustive oracle and provider construction")]
#[allow(clippy::cast_possible_wrap, reason = "fixture dimensions are small literals")]
fn sweep(treatments: &[u32], outcome: u32, parameterizations: &[(f64, f64, f64, f64)]) {
    let ctx = ExecutionContext::for_tests(42);
    let edges = [(0usize, 1usize), (0, 2), (1, 2)];
    let query = ClassicalTransportQuery {
        outcomes: Arc::from([v(outcome)]),
        treatments: treatments.iter().map(|t| v(*t)).collect::<Vec<_>>().into(),
        source: Arc::from("source"),
        target: Arc::from("target"),
    };
    let treatment_mask: usize = treatments.iter().map(|t| 1usize << t).sum();
    let visited = std::sync::atomic::AtomicU64::new(0);
    let checked = std::sync::atomic::AtomicU64::new(0);
    // Each directed mask is its own graph family. Nextest reserves the machine
    // for this sweep, and the masks share that budget.
    let workers = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(8);
    let catalog = three_node_power_set_catalog();
    let catalog = &catalog;
    let query = &query;
    let ctx = &ctx;
    let edges = &edges;
    std::thread::scope(|scope| {
        for worker in 0..workers {
            let visited = &visited;
            let checked = &checked;
            scope.spawn(move || {
                for directed_mask in (worker..8).step_by(workers) {
        for bidirected_mask in 0..8usize {
                let mut graph = Admg::with_variables(3);
                for (bit, &(a, b)) in edges.iter().enumerate() {
                    if directed_mask & (1 << bit) != 0 {
                        graph.insert_directed(d(a as u32), d(b as u32)).unwrap();
                    }
                    if bidirected_mask & (1 << bit) != 0 {
                        graph.insert_bidirected(d(a as u32), d(b as u32)).unwrap();
                    }
                }
                // Every target selection uses the same source mechanisms.
                let mut sources: Vec<Option<Vec<ExactDiscreteLaw>>> =
                    (0..parameterizations.len()).map(|_| None).collect();
            for selected in 0..8usize {
                visited.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let diagram = SelectionDiagram::try_new(
                    graph.clone(),
                    (0..3).filter(|i| selected & (1 << i) != 0).map(v).collect::<Vec<_>>(),
                )
                .unwrap();
                let result =
                    identify_classical_transport(&diagram, query, SidLimits::default(), ctx)
                        .unwrap();
                let proof = match result {
                    ClassicalTransportResult::Identified(proof) => proof,
                    ClassicalTransportResult::ProvenNonTransportable(witness) => {
                        antecedent_identify::sid::verify_s_hedge(&diagram, query, &witness, ctx)
                            .unwrap();
                        continue;
                    }
                    ClassicalTransportResult::NotCertified => panic!(
                        "inconclusive uncapped three-node case: directed={directed_mask} bidirected={bidirected_mask} selected={selected}"
                    ),
                };
                let bound = proof.bind_catalog(catalog).unwrap();
                for (parameter, &(base, parent_w, shared_w, sel_w)) in
                    parameterizations.iter().enumerate()
                {
                    let enumerate =
                        |target: bool, intervention_mask: usize, intervention_values: usize| {
                            let axes: Vec<usize> =
                                (0..3).filter(|i| intervention_mask & (1 << i) == 0).collect();
                            let mut law = vec![0.0; 1 << axes.len()];
                            for latent in 0..8usize {
                                for values in 0..8usize {
                                    if (values & intervention_mask)
                                        != (intervention_values & intervention_mask)
                                    {
                                        continue;
                                    }
                                    let bit = |node: usize| (values >> node) & 1;
                                    let mut mass = 0.125;
                                    for node in 0..3 {
                                        if intervention_mask & (1 << node) != 0 {
                                            continue;
                                        }
                                        let parents: usize = edges
                                            .iter()
                                            .enumerate()
                                            .filter(|(e, (_, b))| {
                                                *b == node && directed_mask & (1 << e) != 0
                                            })
                                            .map(|(_, (a, _))| bit(*a))
                                            .sum();
                                        let shared: usize = edges
                                            .iter()
                                            .enumerate()
                                            .filter(|(e, (a, b))| {
                                                (*a == node || *b == node)
                                                    && bidirected_mask & (1 << e) != 0
                                            })
                                            .map(|(e, _)| (latent >> e) & 1)
                                            .sum();
                                        let p = base
                                            + parent_w * parents as f64
                                            + shared_w * shared as f64
                                            + if target && selected & (1 << node) != 0 {
                                                sel_w
                                            } else {
                                                0.0
                                            };
                                        mass *= bernoulli(bit(node), p);
                                    }
                                    let row = axes.iter().fold(0, |row, i| row * 2 + bit(*i));
                                    law[row] += mass;
                                }
                            }
                            (axes, law)
                        };
                    if sources[parameter].is_none() {
                    let mut laws = Vec::with_capacity(27);
                    for mask in 0..8usize {
                        let interventions: Vec<_> =
                            (0..3).filter(|i| mask & (1 << i) != 0).map(v).collect();
                        for values in 0..8usize {
                            if values & !mask != 0 {
                                continue;
                            }
                            let (axes, mass) = enumerate(false, mask, values);
                            let assignments = interventions
                                .iter()
                                .map(|v| antecedent_expr::InterventionAssignment {
                                    variable: *v,
                                    value: Value::Int64(((values >> v.raw()) & 1) as i64),
                                })
                                .collect::<Vec<_>>();
                            let axes = axes
                                .into_iter()
                                .map(|i| DiscreteAxis {
                                    variable: v(i as u32),
                                    values: Arc::from([Value::Int64(0), Value::Int64(1)]),
                                })
                                .collect::<Vec<_>>();
                            laws.push(
                                ExactDiscreteLaw::try_new(
                                    "source",
                                    RegimeId::from_raw(mask as u32),
                                    assignments,
                                    axes,
                                    mass,
                                    "oracle",
                                    LawTolerance::default(),
                                )
                                .unwrap(),
                            );
                        }
                    }
                    sources[parameter] = Some(laws);
                    }
                    let mut laws = sources[parameter].as_ref().unwrap().clone();
                    let (axes, mass) = enumerate(true, 0, 0);
                    let axes = axes
                        .into_iter()
                        .map(|i| DiscreteAxis {
                            variable: v(i as u32),
                            values: Arc::from([Value::Int64(0), Value::Int64(1)]),
                        })
                        .collect::<Vec<_>>();
                    laws.push(
                        ExactDiscreteLaw::try_new(
                            "target",
                            RegimeId::from_raw(8),
                            [],
                            axes,
                            mass,
                            "oracle",
                            LawTolerance::default(),
                        )
                        .unwrap(),
                    );
                    let data = ExactTransportData::try_new(laws, 1000).unwrap();
                    for level in 0..(1usize << treatments.len()) {
                        let assigned: usize = treatments
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| (level >> j) & 1 == 1)
                            .map(|(_, t)| 1usize << t)
                            .sum();
                        let (truth_axes, truth) = enumerate(true, treatment_mask, assigned);
                        let outcome_axis =
                            truth_axes.iter().position(|axis| *axis == outcome as usize).unwrap();
                        let expected: f64 = truth
                            .iter()
                            .enumerate()
                            .filter(|(row, _)| {
                                (row >> (truth_axes.len() - 1 - outcome_axis)) & 1 == 1
                            })
                            .map(|(_, mass)| *mass)
                            .sum();
                        let plan =
                            ExactEvaluationPlan::compile(ExactEvaluationSpec { arena: bound.arena(), root: bound.root(), outcomes: [v(outcome)].into(), request: Assignment::from_pairs(treatments.iter().enumerate().map(
                                    |(j, t)| (v(*t), Value::Int64(((level >> j) & 1) as i64)),
                                )), limits: ExactEvaluationLimits::default(), tolerance: LawTolerance::default() }, data.clone(), ctx)
                            .unwrap();
                        let result = plan.evaluate(ctx).unwrap();
                        assert!(
                            (result.mean(v(outcome)).unwrap() - expected).abs() < 1e-10,
                            "graph directed={directed_mask} bidirected={bidirected_mask} selection={selected} treatments={treatments:?} outcome={outcome} level={level} base={base}"
                        );
                        checked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
                }
            });
        }
    });
    assert_eq!(visited.load(std::sync::atomic::Ordering::Relaxed), 64 * 8);
    let checked = checked.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "three-node SCM treatments={treatments:?} outcome={outcome}: 512 diagrams; {checked} intervention comparisons"
    );
    assert!(checked > 0);
}

// Catalog shape depends only on node count, never graph or SCM parameters.
fn three_node_power_set_catalog() -> EvidenceCatalog {
    let mut regimes = Vec::with_capacity(9);
    for mask in 0..8u32 {
        let interventions: Vec<_> = (0..3).filter(|i| mask & (1 << i) != 0).map(v).collect();
        let measured: Vec<_> = (0..3).filter(|i| mask & (1 << i) == 0).map(v).collect();
        regimes.push(
            EvidenceRegime::try_new(
                RegimeId::from_raw(mask),
                if mask == 0 { RegimeKind::Observational } else { RegimeKind::Experimental },
                EvidenceKind::Available,
                interventions,
                [],
                measured,
                "source",
                DistributionAvailability::Joint,
            )
            .unwrap(),
        );
    }
    regimes.push(
        EvidenceRegime::try_new(
            RegimeId::from_raw(8),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1), v(2)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap(),
    );
    EvidenceCatalog::try_new([], regimes, [], None).unwrap()
}

/// Same ordered four-node family as [`four_node_branch_conformance_has_no_unchecked_obstructions`],
/// with every identified formula compared to an independent latent-SCM oracle.
/// A parameterization is skipped when a node's Bernoulli weight would leave `(0, 1)`.
#[test]
fn four_node_branch_positives_match_latent_scm_truth() {
    let failed = std::sync::atomic::AtomicBool::new(false);
    let message = std::sync::Mutex::new(String::new());
    let checked = std::sync::atomic::AtomicU64::new(0);
    let visited = std::sync::atomic::AtomicU64::new(0);
    let workers = std::thread::available_parallelism().map_or(1, std::num::NonZero::get).min(64);
    std::thread::scope(|scope| {
        for worker in 0..workers {
            let failed = &failed;
            let message = &message;
            let checked = &checked;
            let visited = &visited;
            scope.spawn(move || {
                let ctx = ExecutionContext::for_tests(worker as u64);
                let catalog = four_node_power_set_catalog();
                let query = four_node_query();
                for directed in (worker..64).step_by(workers) {
                    let directed = directed as u32;
                    for bidirected in 0..64u32 {
                        if failed.load(std::sync::atomic::Ordering::Relaxed) {
                            return;
                        }
                        let graph = four_node_graph(directed, bidirected);
                        // Source mechanisms do not depend on target selections. Keep
                        // one validated set per parameterization for this graph;
                        // target laws and independent do-truths still vary per case.
                        let mut sources: [Option<Vec<ExactDiscreteLaw>>; FOUR_NODE_PARAMS.len()] =
                            std::array::from_fn(|_| None);
                        for selections in 0..16u32 {
                            visited.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let diagram = four_node_diagram(&graph, selections);
                            let proof = match identify_classical_transport(
                                &diagram,
                                &query,
                                SidLimits::default(),
                                &ctx,
                            )
                            .unwrap()
                            {
                                ClassicalTransportResult::Identified(proof) => proof,
                                ClassicalTransportResult::ProvenNonTransportable(_) => continue,
                                ClassicalTransportResult::NotCertified => {
                                    *message.lock().unwrap() = format!(
                                        "unchecked obstruction directed={directed} bidirected={bidirected} selections={selections}"
                                    );
                                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                    return;
                                }
                            };
                            for (parameter, (base, parent_w, shared_w, sel_w)) in
                                FOUR_NODE_PARAMS.into_iter().enumerate()
                            {
                                if !four_node_param_in_unit_interval(
                                    directed, bidirected, selections, base, parent_w, shared_w, sel_w,
                                ) {
                                    continue;
                                }
                                let model = FourNodeModel {
                                    directed,
                                    bidirected,
                                    selections,
                                    base,
                                    parent_w,
                                    shared_w,
                                    sel_w,
                                };
                                if sources[parameter].is_none() {
                                    match four_node_source_laws(&model) {
                                        Ok(laws) => sources[parameter] = Some(laws),
                                        Err(err) => {
                                            *message.lock().unwrap() = err;
                                            failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                            return;
                                        }
                                    }
                                }
                                if let Err(err) = four_node_formula_matches_scm(
                                    &proof,
                                    &catalog,
                                    &model,
                                    sources[parameter].as_ref().unwrap(),
                                    &ctx,
                                ) {
                                    *message.lock().unwrap() = err;
                                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                                    return;
                                }
                                checked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            }
                        }
                    }
                }
            });
        }
    });
    assert!(!failed.load(std::sync::atomic::Ordering::Relaxed), "{}", message.lock().unwrap());
    assert_eq!(visited.load(std::sync::atomic::Ordering::Relaxed), 64 * 64 * 16);
    let checked = checked.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "four-node SCM: 65536 diagrams; {checked} graph-selection-parameter cases; {} intervention comparisons",
        checked * 2
    );
    assert!(checked > 0);
}

const FOUR_EDGES: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

const FOUR_NODE_PARAMS: [(f64, f64, f64, f64); 3] =
    [(0.12, 0.16, 0.12, 0.09), (0.08, 0.14, 0.11, 0.07), (0.18, 0.10, 0.08, 0.05)];

fn four_node_query() -> ClassicalTransportQuery {
    ClassicalTransportQuery {
        outcomes: Arc::from([v(3)]),
        treatments: Arc::from([v(0)]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    }
}

fn four_node_diagram(graph: &Admg, selections: u32) -> SelectionDiagram {
    SelectionDiagram::try_new(
        graph.clone(),
        (0..4).filter(|i| selections & (1 << i) != 0).map(v).collect::<Vec<_>>(),
    )
    .unwrap()
}

fn four_node_graph(directed: u32, bidirected: u32) -> Admg {
    let mut graph = Admg::with_variables(4);
    for (index, (a, b)) in FOUR_EDGES.iter().enumerate() {
        if directed & (1 << index) != 0 {
            graph.insert_directed(d(*a as u32), d(*b as u32)).unwrap();
        }
        if bidirected & (1 << index) != 0 {
            graph.insert_bidirected(d(*a as u32), d(*b as u32)).unwrap();
        }
    }
    graph
}

fn four_node_param_in_unit_interval(
    directed: u32,
    bidirected: u32,
    selections: u32,
    base: f64,
    parent_w: f64,
    shared_w: f64,
    sel_w: f64,
) -> bool {
    (0..4).all(|node| {
        let parents = FOUR_EDGES
            .iter()
            .enumerate()
            .filter(|(e, (_, b))| *b == node && directed & (1 << e) != 0)
            .count() as f64;
        let shared = FOUR_EDGES
            .iter()
            .enumerate()
            .filter(|(e, (a, b))| (*a == node || *b == node) && bidirected & (1 << e) != 0)
            .count() as f64;
        let sel = if selections & (1 << node) != 0 { sel_w } else { 0.0 };
        let max = base + parent_w * parents + shared_w * shared + sel;
        (0.0..=1.0).contains(&base) && (0.0..=1.0).contains(&max)
    })
}

fn four_node_power_set_catalog() -> EvidenceCatalog {
    let mut regimes = Vec::with_capacity(17);
    for mask in 0..16u32 {
        let interventions: Vec<_> = (0..4).filter(|i| mask & (1 << i) != 0).map(v).collect();
        let measured: Vec<_> = (0..4).filter(|i| mask & (1 << i) == 0).map(v).collect();
        regimes.push(
            EvidenceRegime::try_new(
                RegimeId::from_raw(mask),
                if mask == 0 { RegimeKind::Observational } else { RegimeKind::Experimental },
                EvidenceKind::Available,
                interventions,
                [],
                measured,
                "source",
                DistributionAvailability::Joint,
            )
            .unwrap(),
        );
    }
    regimes.push(
        EvidenceRegime::try_new(
            RegimeId::from_raw(16),
            RegimeKind::Observational,
            EvidenceKind::Available,
            [],
            [],
            [v(0), v(1), v(2), v(3)],
            "target",
            DistributionAvailability::Joint,
        )
        .unwrap(),
    );
    EvidenceCatalog::try_new([], regimes, [], None).unwrap()
}

#[derive(Clone, Copy)]
struct FourNodeModel {
    directed: u32,
    bidirected: u32,
    selections: u32,
    base: f64,
    parent_w: f64,
    shared_w: f64,
    sel_w: f64,
}

fn four_node_weight(
    node: usize,
    values: usize,
    latent: usize,
    model: &FourNodeModel,
    target: bool,
) -> f64 {
    let mut parents = 0.0;
    let mut shared = 0.0;
    for (edge, &(from, to)) in FOUR_EDGES.iter().enumerate() {
        if to == node && model.directed & (1 << edge) != 0 {
            parents += ((values >> from) & 1) as f64;
        }
        if (from == node || to == node) && model.bidirected & (1 << edge) != 0 {
            shared += ((latent >> edge) & 1) as f64;
        }
    }
    let selection_shift =
        if target && model.selections & (1 << node) != 0 { model.sel_w } else { 0.0 };
    model.base + model.parent_w * parents + model.shared_w * shared + selection_shift
}

// The source power-set laws are independent of the selected target mechanisms.
// Enumeration and summation order match the original per-case oracle exactly.
#[allow(clippy::cast_possible_wrap, reason = "fixture dimensions are small literals")]
fn four_node_source_laws(model: &FourNodeModel) -> Result<Vec<ExactDiscreteLaw>, String> {
    let FourNodeModel { directed, bidirected, selections, .. } = *model;
    let mut source = vec![Vec::new(); 81];
    for mask in 0..16usize {
        let free = 4 - mask.count_ones() as usize;
        for values in 0..16usize {
            if values & !mask != 0 {
                continue;
            }
            source[four_node_slot(mask, values)] = vec![0.0; 1 << free];
        }
    }
    let prior = 1.0 / 64.0;
    for latent in 0..64usize {
        for values in 0..16usize {
            let source_p: [f64; 4] =
                std::array::from_fn(|node| four_node_weight(node, values, latent, model, false));
            for mask in 0..16usize {
                let mut mass = prior;
                for (node, probability) in source_p.iter().enumerate() {
                    if mask & (1 << node) != 0 {
                        continue;
                    }
                    mass *= bernoulli((values >> node) & 1, *probability);
                }
                let row = four_node_free_row(values, mask);
                source[four_node_slot(mask, values & mask)][row] += mass;
            }
        }
    }
    let mut laws = Vec::with_capacity(81);
    for mask in 0..16usize {
        for values in 0..16usize {
            if values & !mask != 0 {
                continue;
            }
            let interventions = (0..4)
                .filter(|node| mask & (1 << node) != 0)
                .map(|node| antecedent_expr::InterventionAssignment {
                    variable: v(u32::try_from(node).expect("node index is within 0..4")),
                    value: Value::Int64(((values >> node) & 1) as i64),
                })
                .collect::<Vec<_>>();
            let axes = (0..4)
                .filter(|node| mask & (1 << node) == 0)
                .map(|node| DiscreteAxis {
                    variable: v(u32::try_from(node).expect("node index is within 0..4")),
                    values: Arc::from([Value::Int64(0), Value::Int64(1)]),
                })
                .collect::<Vec<_>>();
            laws.push(
                ExactDiscreteLaw::try_new(
                    "source",
                    RegimeId::from_raw(mask as u32),
                    interventions,
                    axes,
                    source[four_node_slot(mask, values)].clone(),
                    "oracle",
                    LawTolerance::default(),
                )
                .map_err(|err| {
                    format!("source law directed={directed} bidirected={bidirected} selections={selections} mask={mask} values={values}: {err}")
                })?,
            );
        }
    }
    Ok(laws)
}

#[allow(clippy::cast_possible_wrap, reason = "fixture dimensions are small literals")]
fn four_node_formula_matches_scm(
    proof: &antecedent_identify::ClassicalTransportDerivation,
    catalog: &EvidenceCatalog,
    model: &FourNodeModel,
    source: &[ExactDiscreteLaw],
    ctx: &ExecutionContext,
) -> Result<(), String> {
    let FourNodeModel { directed, bidirected, selections, base, .. } = *model;
    let mut target = vec![0.0; 16];
    let mut truth = [0.0; 2];
    let prior = 1.0 / 64.0;
    for latent in 0..64usize {
        for values in 0..16usize {
            let target_p: [f64; 4] =
                std::array::from_fn(|node| four_node_weight(node, values, latent, model, true));
            let mut observational = prior;
            for (node, probability) in target_p.iter().enumerate() {
                observational *= bernoulli((values >> node) & 1, *probability);
            }
            target[four_node_free_row(values, 0)] += observational;
            let x = values & 1;
            if (values >> 3) & 1 == 1 {
                let mut mass = prior;
                for (node, probability) in target_p.iter().enumerate().skip(1) {
                    mass *= bernoulli((values >> node) & 1, *probability);
                }
                truth[x] += mass;
            }
        }
    }
    let mut laws = source.to_vec();
    laws.push(
        ExactDiscreteLaw::try_new(
            "target",
            RegimeId::from_raw(16),
            [],
            (0..4)
                .map(|node| DiscreteAxis {
                    variable: v(u32::try_from(node).expect("node index is within 0..4")),
                    values: Arc::from([Value::Int64(0), Value::Int64(1)]),
                })
                .collect::<Vec<_>>(),
            target,
            "oracle",
            LawTolerance::default(),
        )
        .map_err(|err| format!("target law directed={directed} bidirected={bidirected}: {err}"))?,
    );
    let bound = proof.bind_catalog(catalog).map_err(|err| format!("bind: {err}"))?;
    let data = ExactTransportData::try_new(laws, 10_000).map_err(|err| format!("data: {err}"))?;
    for (x, expected_truth) in truth.iter().enumerate() {
        let result = ExactEvaluationPlan::compile(ExactEvaluationSpec { arena: bound.arena(), root: bound.root(), outcomes: [v(3)].into(), request: Assignment::from_pairs([(v(0), Value::Int64(i64::try_from(x).expect("x is binary")))]), limits: ExactEvaluationLimits::default(), tolerance: LawTolerance::default() }, data.clone(), ctx)
        .and_then(|plan| plan.evaluate(ctx))
        .map_err(|err| format!("evaluate x={x} directed={directed} bidirected={bidirected} selections={selections}: {err}"))?;
        let got = result.mean(v(3)).map_err(|err| format!("mean: {err}"))?;
        if (got - expected_truth).abs() > 1e-8 {
            return Err(format!(
                "directed={directed} bidirected={bidirected} selections={selections} x={x} base={base} got={got} truth={expected_truth}"
            ));
        }
    }
    Ok(())
}

fn four_node_slot(mask: usize, values: usize) -> usize {
    let mut slot = 0;
    let mut place = 1;
    for node in 0..4 {
        let digit = if mask & (1 << node) == 0 { 0 } else { 1 + ((values >> node) & 1) };
        slot += digit * place;
        place *= 3;
    }
    slot
}

fn four_node_free_row(values: usize, mask: usize) -> usize {
    let mut row = 0;
    for node in 0..4 {
        if mask & (1 << node) != 0 {
            continue;
        }
        row = row * 2 + ((values >> node) & 1);
    }
    row
}

