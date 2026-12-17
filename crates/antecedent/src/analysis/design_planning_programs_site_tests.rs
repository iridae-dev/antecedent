//! Category laws on the identity sites of the planning and ranking families
//! (`assurance/identity/identity_sites.toml`): each test calls the production compile entry or digest and
//! checks the class of the collections it writes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EnvironmentId, EvidenceCatalog,
    EvidenceCatalogDelta, EvidenceKind, EvidenceRegime, ExecutionContext, InterventionAssignment,
    QueryId, RegimeBinding, RegimeId, RegimeKind, SamplingDesign, Value, VariableCoordinate,
    VariableDomain, VariableId,
};
use antecedent_design::choice_evsi::StudyCandidate as ChoiceStudyCandidate;
use antecedent_design::structure_identification::{GraphIdentFlag, GraphPosteriorSample};
use antecedent_design::{
    AffineUtility, BackdoorRepairFamily, BinomialSignal, CandidateDesign, DecisionPrior,
    DecisionProblem, DecisionRegistry, DesignCost, DesignEvaluationContext, DesignObjective,
    DesignRanker, DurableStudyCandidate, ExpectedEvidence, ExperimentPlan, MeasurementPlan,
    RepairLimits, RepairObjective, StudyCostDeclaration, StudyKind, TransportEvidenceCandidate,
    UnitRules, ZTransportPlanSpec, snapshot_z_transport_failure,
};
use antecedent_graph::{Admg, Dag, DenseNodeId, SelectionDiagram};
use antecedent_identify::{SidLimits, ZTransportQuery};
use antecedent_prob::WeightedGraphSamples;
use antecedent_stats::adaptive_inference::HierarchicalChoicePrior;

use super::*;
use crate::identity_laws::{all_distinct, bit_exact, multiset_laws, ordered_laws, set_laws};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn vars(raw: &[u32]) -> Arc<[VariableId]> {
    raw.iter().copied().map(v).collect::<Vec<_>>().into()
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

// --- identification repair -------------------------------------------------------------------

const T: u32 = 0;
const Y: u32 = 1;
const Z1: u32 = 2;
const Z2: u32 = 3;

fn backdoor_family() -> BackdoorRepairFamily {
    let mut graph = Dag::with_variables(7);
    for (from, to) in [(Z1, T), (Z1, Y), (Z2, T), (Z2, Y), (T, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    BackdoorRepairFamily::try_new(graph, v(T), v(Y), "pop", [v(T), v(Y)], &[]).unwrap()
}

fn observation(label: &str, measured: &[u32], units: u64) -> DurableStudyCandidate {
    DurableStudyCandidate {
        label: Arc::from(label),
        kind: StudyKind::Observation,
        population: Arc::from("pop"),
        interventions: vars(&[]),
        measured: vars(measured),
        joint_measurement: true,
        sample_size: 200,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration { units, unit_label: Arc::from("USD"), sample_budget: 200 },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from("pop"),
            interventions: vars(&[]),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: vars(measured),
            distribution: DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

fn repair_identity(
    candidates: &[DurableStudyCandidate],
    objective: RepairObjective,
) -> Option<antecedent_core::SemanticDigest> {
    compile_identification_repair(
        backdoor_family(),
        candidates.to_vec(),
        objective,
        RepairLimits::default(),
        &ctx(),
    )
    .ok()
    .map(|program| program.identity())
}

#[test]
fn site_design_planning_programs_repair_candidates_are_a_multiset_by_semantic_id() {
    let candidates = [
        observation("a", &[T, Y, Z1], 5),
        observation("b", &[T, Y, Z2], 5),
        observation("c", &[T, Y, Z1, Z2], 20),
    ];
    // The search reads the candidates sorted by semantic id and refuses a repeat: reordering
    // keeps the identity, a repeat changes it.
    multiset_laws(&candidates, |items| repair_identity(items, RepairObjective::MinimizeCost));
    all_distinct(&[
        repair_identity(&candidates, RepairObjective::MinimizeCost),
        repair_identity(&candidates, RepairObjective::MinimizeSampleBudget),
        repair_identity(&candidates[..2], RepairObjective::MinimizeCost),
    ]);
}

// --- z-transport evidence planning -----------------------------------------------------------

fn z_query(target: &str) -> ZTransportQuery {
    ZTransportQuery {
        outcomes: vars(&[3]),
        treatments: vars(&[2]),
        controllable: vars(&[1]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: v(1),
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from(target),
    }
}

fn z_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(5);
    for (a, b) in [(1, 2), (2, 3), (0, 2), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

/// The source experiment on Z, over environments named `names` (each must be distinct).
fn z_catalog(names: &[&str]) -> Option<EvidenceCatalog> {
    let coordinates = (0..5)
        .map(|raw| VariableCoordinate {
            variable: v(raw),
            domain: VariableDomain::Binary,
            unit: None,
        })
        .collect::<Vec<_>>();
    let environments = names
        .iter()
        .map(|name| {
            Environment::try_new(*name, coordinates.clone(), Arc::<[VariableId]>::from([])).ok()
        })
        .collect::<Option<Vec<_>>>()?;
    let experiment = EvidenceRegime::try_new(
        RegimeId::from_raw(1),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [v(1)],
        [InterventionAssignment { variable: v(1), value: Value::Bool(false) }],
        [v(0), v(2), v(3)],
        "source",
        DistributionAvailability::Joint,
    )
    .ok()?;
    EvidenceCatalog::try_new(
        environments,
        [experiment],
        [RegimeBinding {
            dataset_identity: None,
            regime: RegimeId::from_raw(1),
            snapshot_identity: Arc::from("source-do-z0"),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        }],
        None,
    )
    .ok()
}

fn snapshot_identity(
    catalog: EvidenceCatalog,
    target: &str,
    limits: SidLimits,
) -> Option<antecedent_core::SemanticDigest> {
    compile_z_transport_failure_snapshot(z_diagram(), z_query(target), catalog, limits, &ctx())
        .ok()
        .map(|program| program.identity())
}

#[test]
fn site_design_planning_programs_snapshot_catalog_is_its_canonical_form() {
    // The catalog is written in its canonical form (environments sorted by identity), so the
    // declared order of the environments never reaches the identity.
    set_laws(&["source", "target", "other"], |names| {
        snapshot_identity(z_catalog(names)?, "target", SidLimits::default())
    });
    let base = || z_catalog(&["source", "target"]).unwrap();
    all_distinct(&[
        snapshot_identity(base(), "target", SidLimits::default()),
        snapshot_identity(base(), "source", SidLimits::default()),
        snapshot_identity(base(), "target", SidLimits { steps: 7, depth: 3 }),
        snapshot_identity(base(), "target", SidLimits { steps: 3, depth: 7 }),
    ]);
}

fn measure(base: &EvidenceCatalog, id: &str, population: &str) -> TransportEvidenceCandidate {
    let regime = EvidenceRegime::try_new(
        RegimeId::from_raw(2),
        RegimeKind::Observational,
        EvidenceKind::Proposed,
        [],
        [],
        (0..5).map(v).collect::<Vec<_>>(),
        population,
        DistributionAvailability::Joint,
    )
    .unwrap();
    TransportEvidenceCandidate {
        id: Arc::from(id),
        delta: EvidenceCatalogDelta::try_new(base, [regime]).unwrap(),
        design: CandidateDesign::Measure(MeasurementPlan {
            variables: (0..5).map(v).collect::<Vec<_>>().into(),
            cost: DesignCost { amount: 2.0, sample_budget: 50 },
            tag: 1,
        }),
        recruitment_sampling: Arc::from(format!("{population} population")),
        feasibility_constraints: Arc::from([]),
        cost: DesignCost { amount: 2.0, sample_budget: 50 },
    }
}

#[test]
fn site_design_planning_programs_evidence_plan_candidates_are_ordered() {
    let base = z_catalog(&["source", "target"]).unwrap();
    let snapshot = Arc::new(
        snapshot_z_transport_failure(
            &z_diagram(),
            &z_query("target"),
            &base,
            SidLimits::default(),
            &ctx(),
        )
        .unwrap(),
    );
    let identity = |ids: &[&str], max_evaluated: usize| {
        let spec = ZTransportPlanSpec {
            candidates: ids.iter().map(|id| measure(&base, id, "target")).collect(),
            max_evaluated,
            identification_limits: SidLimits::default(),
        };
        compile_z_transport_evidence_plan(Arc::clone(&snapshot), spec, &ctx())
            .ok()
            .map(|program| program.identity())
    };
    // The planner evaluates the first `max_evaluated` candidates in declared order.
    ordered_laws(&["first", "second", "third"], |ids| identity(ids, 2));
    all_distinct(&[identity(&["first", "second"], 1), identity(&["first", "second"], 2)]);
}

// --- design ranking --------------------------------------------------------------------------

fn graphs(keys: &[u64]) -> Option<WeightedGraphSamples> {
    WeightedGraphSamples::new(
        vec![1.0; keys.len()],
        vec![GraphIdentFlag::Unidentified; keys.len()],
        keys.to_vec(),
    )
    .ok()
}

fn evaluation(
    graphs: &WeightedGraphSamples,
    unlock: Option<&[QueryUnlock]>,
    environments: Option<&[EnvironmentUnlock]>,
) -> [u8; 32] {
    let eval = DesignEvaluationContext::<(), ()> {
        graphs,
        effect_width: None,
        model_loglik: None,
        decisions: None,
        query_id_unlock: unlock,
        env_id_unlock: environments,
        identified_under_intervention: None,
        graph_features: None,
    };
    evaluation_digest(&eval)
}

#[test]
fn site_design_planning_programs_evaluation_unlocks_are_sets_and_entries_ordered() {
    let posterior = graphs(&[1, 2]).unwrap();
    // An unlock list is read by membership only: a set.
    set_laws(&[v(4), v(2), v(7)], |unlocked| {
        let table = [(QueryId::from_raw(0), Arc::<[VariableId]>::from(unlocked))];
        Some(evaluation(&posterior, Some(table.as_slice()), None))
    });
    let environment = EnvironmentId::from_raw;
    set_laws(&[environment(3), environment(1), environment(5)], |listed| {
        let table = [(QueryId::from_raw(0), Arc::<[EnvironmentId]>::from(listed))];
        Some(evaluation(&posterior, None, Some(table.as_slice())))
    });
    // The ranker reads the first entry for a query: the entries are ordered.
    ordered_laws(&[0_u32, 1, 2], |queries| {
        let table: Vec<QueryUnlock> = queries
            .iter()
            .map(|&q| (QueryId::from_raw(q), Arc::<[VariableId]>::from([v(9)])))
            .collect();
        Some(evaluation(&posterior, Some(table.as_slice()), None))
    });
    // Each entry is framed by its query: the same list under another query differs.
    let under = |q: u32| {
        let table = [(QueryId::from_raw(q), Arc::<[VariableId]>::from([v(9)]))];
        evaluation(&posterior, Some(table.as_slice()), None)
    };
    let environments_under = |q: u32| {
        let table = [(QueryId::from_raw(q), Arc::<[EnvironmentId]>::from([environment(9)]))];
        evaluation(&posterior, None, Some(table.as_slice()))
    };
    all_distinct(&[under(0), under(1), environments_under(0), environments_under(1)]);
    // The per-structure arrays are parallel, in sample order.
    ordered_laws(&[1_u64, 2, 3], |keys| Some(evaluation(&graphs(keys)?, None, None)));
}

#[test]
fn compiled_ranking_binds_graph_weight_flag_associations() {
    fn eval<'a>(
        graphs: &'a WeightedGraphSamples,
        flags: &'a [GraphIdentFlag],
    ) -> DesignEvaluationContext<'a, (), ()> {
        DesignEvaluationContext {
            graphs,
            effect_width: None,
            model_loglik: None,
            decisions: None,
            query_id_unlock: None,
            env_id_unlock: None,
            identified_under_intervention: Some(flags),
            graph_features: None,
        }
    }
    let build = |weights, flags, keys| WeightedGraphSamples::new(weights, flags, keys).unwrap();
    let id = GraphIdentFlag::Identified;
    let un = GraphIdentFlag::Unidentified;
    let base = build(vec![1.0, 3.0], vec![id, un], vec![1, 2]);
    let paired = build(vec![3.0, 1.0], vec![un, id], vec![2, 1]);
    let reassigned = build(vec![3.0, 1.0], vec![id, un], vec![1, 2]);
    let flags = [id, id];
    let candidate = CandidateDesign::Intervene(ExperimentPlan {
        targets: Arc::from([v(T)]),
        cost: DesignCost::zero(),
        tag: 1,
    });
    let compile = |graphs| {
        compile_design_ranking(
            &DesignRanker::new(),
            DesignObjective::IncreaseIdentificationProbability { query: QueryId::from_raw(0) },
            vec![candidate.clone()],
            &eval(graphs, &flags),
            &ctx(),
        )
        .unwrap()
    };
    let a = compile(&base);
    let b = compile(&paired);
    let c = compile(&reassigned);
    let score = |plan: &CompiledDesignRanking, graphs| {
        plan.execute(&eval(graphs, &flags), &ctx()).unwrap().ranked[0].score
    };
    assert!((score(&a, &base) - 0.75).abs() < 1e-12);
    assert!((score(&b, &paired) - 0.75).abs() < 1e-12);
    assert!((score(&c, &reassigned) - 0.25).abs() < 1e-12);
    assert_ne!(a.identity(), b.identity());
    assert_ne!(a.identity(), c.identity());
    assert!(a.execute(&eval(&reassigned, &flags), &ctx()).is_err());
    assert!(WeightedGraphSamples::new(vec![1.0], vec![id, un], vec![1, 2]).is_err());
}

fn utility(actions: usize) -> Arc<dyn antecedent_design::Utility<usize, f64>> {
    Arc::new(AffineUtility::new(vec![0.0; actions], vec![1.0; actions]).unwrap())
}

fn registry(problems: &[Option<usize>]) -> DecisionRegistry<usize, f64> {
    DecisionRegistry {
        problems: problems
            .iter()
            .map(|&actions| {
                actions.map(|n| DecisionProblem::new((0..n).collect(), utility(n), vec![]))
            })
            .collect(),
        prior: DecisionPrior::Draws(vec![0.2, 0.8]),
        signal: Arc::new(BinomialSignal),
    }
}

#[test]
fn site_design_planning_programs_registry_problems_are_keyed_by_id() {
    // Problems are looked up by raw id: the slot of each problem is its key.
    ordered_laws(&[1_usize, 2, 3], |counts| {
        let slots: Vec<Option<usize>> = counts.iter().copied().map(Some).collect();
        Some(registry_identity(&registry(&slots)))
    });
    all_distinct(&[
        registry_identity(&registry(&[Some(2)])),
        registry_identity(&registry(&[None, Some(2)])),
    ]);
    // An empty slot registers nothing, so a trailing one leaves the registry as it was.
    assert_eq!(
        registry_identity(&registry(&[Some(2), None])),
        registry_identity(&registry(&[Some(2)]))
    );
}

#[test]
fn site_design_planning_programs_ranking_candidates_are_ordered() {
    let posterior = graphs(&[1, 2]).unwrap();
    let eval = DesignEvaluationContext::<(), ()> {
        graphs: &posterior,
        effect_width: None,
        model_loglik: None,
        decisions: None,
        query_id_unlock: None,
        env_id_unlock: None,
        identified_under_intervention: None,
        graph_features: None,
    };
    let experiment = |tag: u64| {
        CandidateDesign::Intervene(ExperimentPlan {
            targets: Arc::from([v(T)]),
            cost: DesignCost::zero(),
            tag,
        })
    };
    let objective =
        || DesignObjective::IncreaseIdentificationProbability { query: QueryId::from_raw(0) };
    // The ranking reports candidates by declared index.
    ordered_laws(&[experiment(1), experiment(2), experiment(3)], |candidates| {
        compile_design_ranking(
            &DesignRanker::new(),
            objective(),
            candidates.to_vec(),
            &eval,
            &ctx(),
        )
        .ok()
        .map(|program| program.identity())
    });
}

// --- choice study ranking --------------------------------------------------------------------

fn choice_identity(
    posterior: ChoicePosterior,
    values: &[f64],
    candidates: &[ChoiceStudyCandidate],
) -> Option<antecedent_core::SemanticDigest> {
    compile_choice_study_ranking(posterior, values.to_vec(), candidates.to_vec(), &ctx())
        .ok()
        .map(|program| program.identity())
}

fn pooled() -> ChoicePosterior {
    ChoicePosterior::Pooled { alpha: vec![1.0, 2.0], seed: 17 }
}

#[test]
fn site_design_planning_programs_choice_ranking_lists_are_ordered_and_reals_bits() {
    let candidate = |label: &str, observations: u32, cost: f64| ChoiceStudyCandidate {
        label: label.into(),
        observations,
        cost,
    };
    let candidates =
        [candidate("one", 1, 0.0), candidate("two", 2, 0.1), candidate("three", 3, 0.2)];
    ordered_laws(&candidates, |items| choice_identity(pooled(), &[1.0, 2.0], items));
    // Values and shapes are per option.
    ordered_laws(&[1.0, 2.0, 3.0], |values| choice_identity(pooled(), values, &candidates));
    ordered_laws(&[1.0, 2.0, 3.0], |alpha| {
        choice_identity(
            ChoicePosterior::Pooled { alpha: alpha.to_vec(), seed: 17 },
            &[1.0],
            &candidates,
        )
    });
    // Respondents are read in declared order (the quadrature sums them in that order).
    let prior = HierarchicalChoicePrior {
        shapes: vec![1.0; 3],
        log_concentration_mean: 1.0,
        log_concentration_sd: 1.0,
    };
    ordered_laws(&[vec![2_u32, 1, 0], vec![0, 2, 1], vec![1, 1, 1]], |respondents| {
        choice_identity(
            ChoicePosterior::Hierarchical {
                prior: prior.clone(),
                respondents: respondents.to_vec(),
            },
            &[1.0, 1.0, 1.0],
            &candidates,
        )
    });
    bit_exact(|cost| choice_identity(pooled(), &[1.0, 2.0], &[candidate("one", 1, cost)]));
    // A label is framed: moving a character between the label and the count is a different
    // candidate.
    all_distinct(&[
        choice_identity(pooled(), &[1.0], &[candidate("a1", 1, 0.0)]),
        choice_identity(pooled(), &[1.0], &[candidate("a", 11, 0.0)]),
        choice_identity(pooled(), &[1.0], &[candidate("a", 1, 0.0)]),
    ]);
}

// --- structure identification ----------------------------------------------------------------

fn sample(key: u64) -> GraphPosteriorSample {
    let mut graph = Admg::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(T), DenseNodeId::from_raw(Y)).unwrap();
    if key.is_multiple_of(2) {
        graph.insert_bidirected(DenseNodeId::from_raw(T), DenseNodeId::from_raw(Y)).unwrap();
    }
    GraphPosteriorSample { weight: 1.0, key, graph }
}

fn structure_identity(
    keys: &[u64],
    interventions: Option<Vec<VariableId>>,
) -> Option<antecedent_core::SemanticDigest> {
    let samples = keys.iter().copied().map(sample).collect();
    compile_structure_identification(samples, v(T), v(Y), interventions, &ctx())
        .ok()
        .map(|program| program.identity())
}

#[test]
fn site_design_planning_programs_structure_samples_and_targets_are_ordered() {
    // Flags are reported per sample in declared order.
    ordered_laws(&[1_u64, 2, 3], |keys| structure_identity(keys, None));
    // An unknown target is reported by the first one met.
    ordered_laws(&[v(T), v(Y)], |targets| structure_identity(&[1, 2], Some(targets.to_vec())));
    all_distinct(&[
        structure_identity(&[1, 2], None),
        structure_identity(&[1, 2], Some(vec![])),
        structure_identity(&[1, 2], Some(vec![v(T)])),
    ]);
    bit_exact(|weight| {
        let mut one = sample(1);
        one.weight = weight;
        compile_structure_identification(vec![one], v(T), v(Y), None, &ctx())
            .ok()
            .map(|program| program.identity())
    });
}

#[test]
fn site_design_planning_programs_graph_identification_frames_its_parts() {
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum GraphKey {
        Sample(u64),
        Empty,
    }

    let identity = |graph: Admg, treatment: u32, outcome: u32| {
        compile_graph_identification(graph, v(treatment), v(outcome), &ctx())
            .ok()
            .map(|program| program.identity())
    };
    let cases = [
        (GraphKey::Sample(1), T, Y),
        (GraphKey::Sample(1), T, Y),
        (GraphKey::Sample(2), T, Y),
        (GraphKey::Sample(1), Y, T),
        (GraphKey::Empty, T, Y),
    ];
    crate::identity_laws::injective(
        &cases,
        |parts| *parts,
        |parts| {
            let graph = match parts.0 {
                GraphKey::Sample(key) => sample(key).graph,
                GraphKey::Empty => Admg::with_variables(2),
            };
            identity(graph, parts.1, parts.2)
        },
    );
}

// FA-7: compare the production encoders with separately built scientific keys.
fn fa7_digest(value: &impl Canonical) -> [u8; 32] {
    let mut writer = CanonicalWriter::new("fa7.design-planning.field.v1");
    value.encode(&mut writer);
    writer.finish()
}

#[test]
fn fa7_flags_follow_ordered_graph_positions() {
    let mut cases = Vec::new();
    for len in 0..=4_u32 {
        for bits in 0..2_usize.pow(len) {
            let key = (0..len).map(|i| (bits >> i) & 1 != 0).collect::<Vec<_>>();
            let flags = key
                .iter()
                .map(|&identified| {
                    if identified {
                        GraphIdentFlag::Identified
                    } else {
                        GraphIdentFlag::Unidentified
                    }
                })
                .collect::<Vec<_>>();
            cases.push((key, fa7_digest(&FlagsField(&flags))));
        }
    }
    for (a, x) in &cases {
        for (b, y) in &cases {
            assert_eq!(a == b, x == y);
        }
    }
}

#[test]
fn fa7_query_unlocks_keep_outer_roles_and_inner_sets() {
    use std::collections::BTreeSet;
    let q = |id| QueryId::from_raw(id);
    let cases: Vec<Vec<QueryUnlock>> = vec![
        vec![(q(1), vars(&[1, 2])), (q(2), vars(&[3]))],
        vec![(q(1), vars(&[2, 1, 1])), (q(2), vars(&[3]))],
        vec![(q(2), vars(&[3])), (q(1), vars(&[1, 2]))],
        vec![(q(1), vars(&[3])), (q(2), vars(&[1, 2]))],
        vec![(q(1), vars(&[1])), (q(2), vars(&[3]))],
    ];
    let key = |entries: &[QueryUnlock]| {
        entries
            .iter()
            .map(|(query, values)| {
                (query.raw(), values.iter().map(|value| value.raw()).collect::<BTreeSet<_>>())
            })
            .collect::<Vec<_>>()
    };
    for a in &cases {
        for b in &cases {
            assert_eq!(
                key(a) == key(b),
                fa7_digest(&QueryUnlockField(a)) == fa7_digest(&QueryUnlockField(b))
            );
        }
    }
}

#[test]
fn fa7_environment_unlocks_keep_outer_roles_and_inner_sets() {
    use std::collections::BTreeSet;
    let q = |id| QueryId::from_raw(id);
    let env =
        |xs: &[u32]| xs.iter().map(|&id| EnvironmentId::from_raw(id)).collect::<Vec<_>>().into();
    let cases: Vec<Vec<EnvironmentUnlock>> = vec![
        vec![(q(1), env(&[1, 2])), (q(2), env(&[3]))],
        vec![(q(1), env(&[2, 1, 1])), (q(2), env(&[3]))],
        vec![(q(2), env(&[3])), (q(1), env(&[1, 2]))],
        vec![(q(1), env(&[3])), (q(2), env(&[1, 2]))],
        vec![(q(1), env(&[1])), (q(2), env(&[3]))],
    ];
    let key = |entries: &[EnvironmentUnlock]| {
        entries
            .iter()
            .map(|(query, values)| {
                (query.raw(), values.iter().map(|value| value.raw()).collect::<BTreeSet<_>>())
            })
            .collect::<Vec<_>>()
    };
    for a in &cases {
        for b in &cases {
            assert_eq!(
                key(a) == key(b),
                fa7_digest(&EnvironmentUnlockField(a)) == fa7_digest(&EnvironmentUnlockField(b))
            );
        }
    }
}

#[test]
fn fa7_model_objective_preserves_model_positions_and_variant() {
    use antecedent_core::ModelId;
    let cases = [vec![], vec![0], vec![0, 1], vec![1, 0], vec![0, 0]];
    for a in &cases {
        for b in &cases {
            let objective = |ids: &[u32]| DesignObjective::DistinguishModels {
                models: ids.iter().map(|&id| ModelId::from_raw(id)).collect::<Vec<_>>().into(),
            };
            assert_eq!(
                a == b,
                fa7_digest(&ObjectiveField(&objective(a)))
                    == fa7_digest(&ObjectiveField(&objective(b)))
            );
        }
    }
    assert_ne!(
        fa7_digest(&ObjectiveField(&DesignObjective::ReduceGraphEntropy)),
        fa7_digest(&ObjectiveField(&DesignObjective::DistinguishModels { models: Arc::from([]) }))
    );
}

#[test]
fn fa7_model_loglik_keeps_model_and_draw_coordinates() {
    use antecedent_core::ModelId;
    let cases = [
        (vec![0, 1], vec![1.0, 2.0, 3.0, 4.0]),
        (vec![1, 0], vec![3.0, 4.0, 1.0, 2.0]),
        (vec![1, 0], vec![1.0, 2.0, 3.0, 4.0]),
        (vec![0, 1], vec![2.0, 1.0, 3.0, 4.0]),
        (vec![0, 0], vec![1.0, 2.0, 3.0, 4.0]),
    ];
    let digest = |(models, matrix): &(Vec<u32>, Vec<f64>)| {
        let data = antecedent_design::ModelLoglikDraws {
            models: models.iter().map(|&id| ModelId::from_raw(id)).collect::<Vec<_>>().into(),
            n_draws: 2,
            loglik: matrix.clone().into(),
        };
        fa7_digest(&ModelLoglikField(&data))
    };
    for a in &cases {
        for b in &cases {
            let key = |(ids, rows): &(Vec<u32>, Vec<f64>)| {
                (ids.clone(), rows.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
            };
            assert_eq!(key(a) == key(b), digest(a) == digest(b));
        }
    }
}

#[test]
fn fa7_choice_posterior_keeps_variant_respondent_and_option_positions() {
    let prior = HierarchicalChoicePrior {
        shapes: vec![1.0, 2.0],
        log_concentration_mean: 0.0,
        log_concentration_sd: 1.0,
    };
    let rows = [
        vec![],
        vec![vec![1, 2]],
        vec![vec![1, 2], vec![3, 4]],
        vec![vec![3, 4], vec![1, 2]],
        vec![vec![2, 1], vec![3, 4]],
        vec![vec![1, 2], vec![1, 2]],
    ];
    let mut cases = rows
        .into_iter()
        .map(|respondents| {
            let key = (1_u8, respondents.clone());
            (key, ChoicePosterior::Hierarchical { prior: prior.clone(), respondents })
        })
        .collect::<Vec<_>>();
    cases.push(((2, vec![]), ChoicePosterior::Pooled { alpha: vec![1.0, 2.0], seed: 0 }));
    for (a, x) in &cases {
        for (b, y) in &cases {
            assert_eq!(a == b, fa7_digest(x) == fa7_digest(y));
        }
    }
}

#[test]
fn fa7_effect_width_keeps_environment_and_measurement_coordinates() {
    type Env = (u32, u64, Vec<f64>);
    type Col = (u32, f64, Vec<f64>);
    let cases: Vec<(Vec<Env>, Vec<Col>)> = vec![
        (
            vec![(0, 10, vec![1.0, 0.0, 0.0, 1.0]), (1, 20, vec![2.0, 0.0, 0.0, 2.0])],
            vec![(2, 5.0, vec![6.0, 7.0]), (3, 8.0, vec![9.0, 10.0])],
        ),
        (
            vec![(1, 20, vec![2.0, 0.0, 0.0, 2.0]), (0, 10, vec![1.0, 0.0, 0.0, 1.0])],
            vec![(2, 5.0, vec![6.0, 7.0]), (3, 8.0, vec![9.0, 10.0])],
        ),
        (
            vec![(0, 10, vec![2.0, 0.0, 0.0, 2.0]), (1, 20, vec![1.0, 0.0, 0.0, 1.0])],
            vec![(2, 5.0, vec![6.0, 7.0]), (3, 8.0, vec![9.0, 10.0])],
        ),
        (
            vec![(0, 10, vec![1.0, 0.0, 0.0, 1.0]), (1, 20, vec![2.0, 0.0, 0.0, 2.0])],
            vec![(3, 8.0, vec![9.0, 10.0]), (2, 5.0, vec![6.0, 7.0])],
        ),
        (
            vec![(0, 10, vec![1.0, 0.0, 0.0, 1.0]), (1, 20, vec![2.0, 0.0, 0.0, 2.0])],
            vec![(2, 5.0, vec![9.0, 10.0]), (3, 8.0, vec![6.0, 7.0])],
        ),
    ];
    let key = |(envs, cols): &(Vec<Env>, Vec<Col>)| {
        (
            envs.iter()
                .map(|(id, n, m)| (*id, *n, m.iter().map(|v| v.to_bits()).collect::<Vec<_>>()))
                .collect::<Vec<_>>(),
            cols.iter()
                .map(|(id, s, c)| {
                    (*id, s.to_bits(), c.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                })
                .collect::<Vec<_>>(),
        )
    };
    let digest = |(envs, cols): &(Vec<Env>, Vec<Col>)| {
        let context = antecedent_design::EffectWidthContext {
            xtx: Arc::from([1.0, 0.0, 0.0, 1.0]),
            sigma2: 1.0,
            treatment_col: 1,
            n: 10,
            intervention_design: None,
            environment_grams: Some(
                envs.iter()
                    .map(|(id, n, m)| antecedent_design::EnvironmentGramSpec {
                        environment: EnvironmentId::from_raw(*id),
                        n: *n,
                        sigma2: None,
                        xtx: Arc::from(m.clone()),
                    })
                    .collect::<Vec<_>>()
                    .into(),
            ),
            measure_columns: Some(
                cols.iter()
                    .map(|(id, s, c)| antecedent_design::MeasureColumnSpec {
                        variable: VariableId::from_raw(*id),
                        self_dot: *s,
                        cross: Arc::from(c.clone()),
                        sigma2_after: None,
                    })
                    .collect::<Vec<_>>()
                    .into(),
            ),
        };
        fa7_digest(&EffectWidthField(&context))
    };
    for a in &cases {
        for b in &cases {
            assert_eq!(key(a) == key(b), digest(a) == digest(b));
        }
    }
}

#[test]
fn fa7_transport_plan_keeps_candidate_delta_and_limit_associations() {
    let base = z_catalog(&["source", "target"]).unwrap();
    let cases = [
        (vec![("a", "source"), ("b", "target")], 1_usize),
        (vec![("b", "target"), ("a", "source")], 1),
        (vec![("a", "target"), ("b", "source")], 1),
        (vec![("a", "source"), ("b", "target")], 2),
        (vec![("a", "source"), ("a", "source")], 1),
    ];
    let key = |(candidates, max): &(Vec<(&str, &str)>, usize)| {
        (
            candidates
                .iter()
                .map(|(id, population)| ((*id).to_owned(), (*population).to_owned()))
                .collect::<Vec<_>>(),
            *max,
        )
    };
    let digest = |(candidates, max): &(Vec<(&str, &str)>, usize)| {
        let spec = ZTransportPlanSpec {
            candidates: candidates
                .iter()
                .map(|(id, population)| measure(&base, id, population))
                .collect(),
            max_evaluated: *max,
            identification_limits: SidLimits::default(),
        };
        let mut writer = antecedent_core::CanonicalWriter::new("fa7.design.plan");
        PlanSpecField(&spec).encode(&mut writer);
        writer.finish()
    };
    for a in &cases {
        for b in &cases {
            assert_eq!(key(a) == key(b), digest(a) == digest(b));
        }
    }
}

#[test]
fn fa7_study_candidate_keeps_nested_level_assignments_and_dependency_roles() {
    use antecedent_design::study_planner::StudyCost;
    let cases = [
        (vec![vec![(0_u32, 0_i64), (1, 1)], vec![(0, 1), (1, 0)]], "need", "avoid"),
        (vec![vec![(0, 1), (1, 0)], vec![(0, 0), (1, 1)]], "need", "avoid"),
        (vec![vec![(0, 1), (1, 1)], vec![(0, 0), (1, 0)]], "need", "avoid"),
        (vec![vec![(1, 1), (0, 0)], vec![(0, 1), (1, 0)]], "need", "avoid"),
        (vec![vec![(0, 0), (1, 1)], vec![(0, 1), (1, 0)]], "avoid", "need"),
    ];
    let digest = |(levels, required, conflict): &(Vec<Vec<(u32, i64)>>, &str, &str)| {
        let levels: Vec<Arc<[InterventionAssignment]>> = levels
            .iter()
            .map(|row| {
                row.iter()
                    .map(|(variable, value)| InterventionAssignment {
                        variable: v(*variable),
                        value: Value::Int64(*value),
                    })
                    .collect::<Vec<_>>()
                    .into()
            })
            .collect();
        let candidate = StudyCandidate {
            id: Arc::from("study"),
            population: Arc::from("pop"),
            interventions: vars(&[0, 1]),
            measured: vars(&[2]),
            levels: Some(levels.into()),
            recruitment: Arc::from("sample"),
            cost: StudyCost { units: 2, sample_budget: 10 },
            requires: Arc::from([Arc::from(*required)]),
            conflicts: Arc::from([Arc::from(*conflict)]),
            feasibility_constraints: Arc::from([]),
        };
        let mut writer = antecedent_core::CanonicalWriter::new("fa7.design.study");
        study_candidate(&candidate, &mut writer);
        writer.finish()
    };
    for a in &cases {
        for b in &cases {
            assert_eq!(a == b, digest(a) == digest(b));
        }
    }
}

#[test]
fn repair_contract_preserves_ordered_assumptions_and_failure_family() {
    use antecedent_contract::{
        EvidenceObligationKind, ObligationKind, ObligationRecord, ObligationScope,
    };
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    use antecedent_design::{FrontDoorRepairFamily, RepairFamily};

    // Existing two-route fixture: U confounds T and Y, while M mediates T -> Y.
    let mut graph = Dag::with_variables(4);
    for (from, to) in [(0, 1), (1, 2), (3, 0), (3, 2)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let assumption = |id| {
        ObligationRecord::new(
            id,
            ObligationScope::Program,
            AssumptionSource::UserDeclared,
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            "an unresolved assumption",
        )
    };
    let declarations: &[&[&str]] = &[
        &[],
        &["assume:a"],
        &["assume:b"],
        &["assume:a", "assume:b"],
        &["assume:b", "assume:a"],
        &["assume:a", "assume:a"],
        &[],
    ];
    let mut identities = Vec::new();
    for names in declarations {
        let records = names.iter().map(|name| assumption(*name)).collect::<Vec<_>>();
        let family =
            BackdoorRepairFamily::try_new(graph.clone(), v(0), v(2), "pop", [v(0), v(2)], &records)
                .unwrap();
        let obligations = family.unresolved_obligations();
        assert_eq!(
            obligations[0].kind,
            EvidenceObligationKind::ProvideJointLaw,
            "repair_base_obligation"
        );
        let retained: Vec<&str> = obligations[1..]
            .iter()
            .map(|obligation| {
                assert_eq!(
                    obligation.kind,
                    EvidenceObligationKind::EstablishAssumption,
                    "repair_assumption_kind"
                );
                assert_eq!(obligation.required_slots.len(), 1, "repair_assumption_slot_count");
                obligation.required_slots[0].as_ref()
            })
            .collect();
        assert_eq!(retained.as_slice(), *names, "repair_assumption_order_and_multiplicity");
        let program = compile_identification_repair(
            family,
            vec![],
            RepairObjective::MinimizeCost,
            RepairLimits::default(),
            &ctx(),
        )
        .unwrap();
        assert_eq!(
            program.contract().family().unresolved_obligations(),
            obligations,
            "repair_compiled_obligations_retained"
        );
        identities.push(program.identity());
    }
    for i in 0..declarations.len() {
        for j in i + 1..declarations.len() {
            assert_eq!(
                declarations[i] == declarations[j],
                identities[i] == identities[j],
                "repair_ordered_obligation_identity: {i} vs {j}"
            );
        }
    }
    let front = FrontDoorRepairFamily::try_new(graph, v(0), v(2), "pop", [v(0), v(2)]).unwrap();
    assert_eq!(front.family_id(), "frontdoor", "repair_frontdoor_family");
    let front_obligations = front.unresolved_obligations();
    assert!(!front_obligations.is_empty(), "repair_frontdoor_obligations");
    let front_program = compile_identification_repair(
        front,
        vec![],
        RepairObjective::MinimizeCost,
        RepairLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(
        front_program.contract().family().unresolved_obligations(),
        front_obligations,
        "repair_frontdoor_obligations_retained"
    );
    assert_ne!(front_program.identity(), identities[0], "repair_family_identity");
}

#[test]
fn compiled_repair_does_not_promote_an_unresolved_assumption() {
    use antecedent_contract::{ObligationKind, ObligationRecord, ObligationScope};
    use antecedent_core::assumption::{AssumptionSource, AssumptionStatus};
    use antecedent_design::RepairClassification;

    let mut graph = Dag::with_variables(4);
    for (from, to) in [(Z1, T), (Z1, Y), (Z2, T), (Z2, Y), (T, Y)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let full = observation("full", &[T, Y, Z1, Z2], 2);
    let partial = observation("partial", &[T, Y, Z1], 1);
    for names in [&[][..], &["assume:a"][..], &["assume:a", "assume:b"][..]] {
        let records = names
            .iter()
            .map(|name| {
                ObligationRecord::new(
                    *name,
                    ObligationScope::Program,
                    AssumptionSource::UserDeclared,
                    ObligationKind::CheckNotRun,
                    AssumptionStatus::Declared,
                    "an unresolved assumption",
                )
            })
            .collect::<Vec<_>>();
        let family =
            BackdoorRepairFamily::try_new(graph.clone(), v(T), v(Y), "pop", [v(T), v(Y)], &records)
                .unwrap();
        let report = compile_identification_repair(
            family,
            vec![full.clone(), partial.clone()],
            RepairObjective::MinimizeCost,
            RepairLimits::default(),
            &ctx(),
        )
        .unwrap()
        .execute(&ctx())
        .unwrap();
        let slots: Vec<_> = report
            .obligations
            .iter()
            .skip(1)
            .map(|obligation| obligation.required_slots[0].as_ref())
            .collect();
        assert_eq!(slots, names, "repair_search_retains_assumptions");
        for (candidate, sufficient) in [(&full, true), (&partial, false)] {
            let id = candidate.semantic_id();
            let outcome =
                report.outcomes.iter().find(|outcome| outcome.candidates == [id.clone()]).unwrap();
            let expected = if !sufficient {
                RepairClassification::Insufficient
            } else if names.is_empty() {
                RepairClassification::VerifiedSufficient
            } else {
                RepairClassification::NotCertified
            };
            assert_eq!(outcome.classification, expected, "repair_search_assumption_gate");
        }
        assert_eq!(report.best().is_some(), names.is_empty(), "repair_search_best_gate");
        if !names.is_empty() {
            assert_eq!(
                report.status().map(|(_, detail)| detail),
                Some(antecedent_core::reason_details::evidence_obligations::WRONG_CONTRACT),
                "repair_search_missing_assumption_status"
            );
        } else {
            assert_eq!(report.status(), None, "repair_search_verified_status");
        }
    }
}

#[test]
fn kernel_ordered_candidates_sharing_an_id_do_not_take_the_listed_order() {
    use antecedent_design::study_planner::StudyCost;
    let candidate = |population: &str, units: u64| StudyCandidate {
        id: Arc::from("study"),
        population: Arc::from(population),
        interventions: vars(&[]),
        measured: vars(&[2]),
        levels: None,
        recruitment: Arc::from("sample"),
        cost: StudyCost { units, sample_budget: 10 },
        requires: Arc::from([]),
        conflicts: Arc::from([]),
        feasibility_constraints: Arc::from([]),
    };
    let digest = |items: &[StudyCandidate]| {
        fa7_digest(&KernelOrdered::by(
            items,
            |c: &StudyCandidate| Arc::clone(&c.id),
            study_candidate,
        ))
    };
    let (a, b) = (candidate("north", 1), candidate("south", 2));
    assert_eq!(digest(&[a.clone(), b.clone()]), digest(&[b.clone(), a.clone()]));
    // A repeat is kept, and a different pair is a different identity.
    assert_ne!(digest(&[a.clone(), b.clone()]), digest(&[a.clone(), a.clone(), b.clone()]));
    assert_ne!(digest(&[a.clone(), b]), digest(&[a.clone(), candidate("south", 3)]));
}
