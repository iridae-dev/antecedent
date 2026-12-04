//! Known-truth checks of the compiled experiment planner: sample sizes and powers
//! of declared randomized designs against published tables and closed forms
//! (Cohen's two-sample t table, the unpooled two-proportion formula, the
//! cluster design effect of Eldridge, Ashby and Kerry), through the compiled
//! program and its retained execution rather than the analytic solver alone.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::ZTransportResult;
use antecedent::analysis::design_planning_programs::{
    ChoicePosterior, compile_choice_study_ranking, compile_z_transport_evidence_plan,
    compile_z_transport_failure_snapshot,
};
use antecedent::analysis::planning::compile_planning;
use antecedent::design::{
    PlannedDesign, PlanningAssumptions, PlanningCriterion, PlanningGoal, PlanningRequest,
    PlanningResult,
};
use antecedent_core::{
    DependenceGroup, DistributionAvailability, Environment, EvidenceCatalog, EvidenceCatalogDelta,
    EvidenceKind, EvidenceRegime, ExecutionContext, InterventionAssignment, RegimeBinding,
    RegimeId, RegimeKind, SamplingDesign, Value, VariableCoordinate, VariableDomain, VariableId,
};
use antecedent_design::choice_evsi::{EvsiMethod, StudyCandidate as ChoiceStudyCandidate};
use antecedent_design::{
    CandidateDesign, DesignCost, MeasurementPlan, TransportEvidenceCandidate,
    ZTransportCandidateOutcome, ZTransportPlanSpec,
};
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    LawTolerance,
};
use antecedent_graph::{Admg, DenseNodeId, SelectionDiagram};
use antecedent_identify::{SidLimits, ZTransportQuery};

fn run(request: &PlanningRequest) -> PlanningResult {
    antecedent::evidence_unit!("capability", "planning.experiment_planning");
    let ctx = ExecutionContext::for_tests(7);
    let plan = compile_planning(request, &ctx).expect("compiles");
    let executed = plan.execute(&ctx).expect("executes");
    assert_eq!(executed.program_identity, plan.identity());
    assert_eq!(executed.result.calibration, "not_measured");
    executed.result
}

fn power(target: f64) -> PlanningCriterion {
    PlanningCriterion::Power { target }
}

/// Through the compiled program the smallest total sizes for power 0.80 at effects 0.5, 0.8 and 0.2
/// are within a unit or four of Cohen's table (128, 52 and 788). This source assertion is unearned.
#[test]
fn sample_sizes_match_cohens_two_sample_t_table() {
    // Two-sided 0.05, power 0.80, unit variance (Cohen 1988): d = 0.5 needs 64 per group
    // and d = 0.8 needs 26 per group; d = 0.2 needs 394 per group (788 in total).
    for (d, per_group) in [(0.5, 64_i64), (0.8, 26), (0.2, 394)] {
        let result = run(&PlanningRequest::new(
            PlannedDesign::Complete,
            PlanningAssumptions::continuous(1.0).with_effect(d),
            power(0.8),
            PlanningGoal::SampleSize { max_units: 100_000 },
        ));
        let total = i64::try_from(result.units).unwrap();
        assert!((total - 2 * per_group).abs() <= 4, "d = {d}: {:?}", result.arm_units);
        assert!(result.target_met && result.analytic.value >= 0.8);
    }
}

/// The power at 64 per arm and effect 0.5 lies between 0.795 and 0.81 around the exact noncentral t
/// value 0.8015. This source assertion is unearned.
#[test]
fn power_at_a_given_size_matches_the_noncentral_t_value() {
    // 64 per group at d = 0.5 has power 0.8015 (exact noncentral t; the z approximation
    // is 0.807).
    let result = run(&PlanningRequest::new(
        PlannedDesign::Complete,
        PlanningAssumptions::continuous(1.0).with_effect(0.5),
        power(0.8),
        PlanningGoal::Evaluate { units: 128 },
    ));
    assert!((0.795..0.81).contains(&result.analytic.value), "{}", result.analytic.value);
}

/// Proportions 0.5 against 0.6 at power 0.80 need 384 to 386 per arm around the closed-form 384.6.
/// This source assertion is unearned.
#[test]
fn proportions_follow_the_unpooled_formula() {
    // 0.5 against 0.6, two-sided 0.05, power 0.80: n = (1.96 + 0.8416)^2 (0.25 + 0.24) / 0.01
    // = 384.6, so 385 per group.
    let result = run(&PlanningRequest::new(
        PlannedDesign::Complete,
        PlanningAssumptions::binary(0.5).with_effect(0.1),
        power(0.8),
        PlanningGoal::SampleSize { max_units: 100_000 },
    ));
    assert!((384..=386).contains(&result.arm_units[0]), "{}", result.arm_units[0]);
}

/// The design effect of clusters of 20 at intraclass correlation 0.05 is 1.95 for equal and 2.2 for
/// coefficient of variation 0.5 to 1e-12. This source assertion is unearned.
#[test]
fn cluster_design_effect_is_the_closed_form() {
    // 1 + (m - 1) rho for equal clusters of 20 at rho = 0.05 is 1.95; with a cluster-size
    // coefficient of variation 0.5 it is 1 + ((1 + CV^2) m - 1) rho = 2.2.
    let equal = run(&PlanningRequest::new(
        PlannedDesign::Cluster { mean_cluster_size: 20.0, icc: 0.05, cluster_size_cv: 0.0 },
        PlanningAssumptions::continuous(1.0).with_effect(0.5),
        power(0.8),
        PlanningGoal::SampleSize { max_units: 10_000 },
    ));
    assert!((equal.analytic.design_effect.unwrap() - 1.95).abs() < 1e-12);
    let unequal = run(&PlanningRequest::new(
        PlannedDesign::Cluster { mean_cluster_size: 20.0, icc: 0.05, cluster_size_cv: 0.5 },
        PlanningAssumptions::continuous(1.0).with_effect(0.5).with_control_mean(0.0),
        power(0.8),
        PlanningGoal::Evaluate { units: 20 },
    ));
    assert!((unequal.analytic.design_effect.unwrap() - 2.2).abs() < 1e-12);
}

/// The smallest size reaching power 0.85 reaches it, one fewer unit does not, and the minimum
/// detectable effect at that size is at most the planned effect with power 0.85 to 1e-6. This
/// source assertion is unearned.
#[test]
fn the_three_goals_invert_one_another() {
    // The smallest size reaching power 0.85 reaches it, one fewer unit does not, and the
    // minimum detectable effect at the planned size recovers the planned effect.
    let assumptions = PlanningAssumptions::continuous(1.0).with_effect(0.4).with_attrition(0.1);
    let planned = run(&PlanningRequest::new(
        PlannedDesign::Complete,
        assumptions,
        power(0.85),
        PlanningGoal::SampleSize { max_units: 1_000_000 },
    ));
    let at = |units: u64| {
        run(&PlanningRequest::new(
            PlannedDesign::Complete,
            assumptions,
            power(0.85),
            PlanningGoal::Evaluate { units },
        ))
    };
    assert!(at(planned.units).analytic.value >= 0.85);
    assert!(at(planned.units - 1).analytic.value < 0.85);
    let mde = run(&PlanningRequest::new(
        PlannedDesign::Complete,
        PlanningAssumptions { effect: None, ..assumptions },
        power(0.85),
        PlanningGoal::MinimumDetectableEffect { units: planned.units },
    ));
    assert!(mde.effect.unwrap() <= 0.4 + 1e-9);
    assert!((mde.analytic.value - 0.85).abs() < 1e-6);
}

// --- choice study ranking --------------------------------------------------------------------

/// The compiled choice study ranking under the pooled Dirichlet(2, 1) share posterior with option
/// values (1, 1.5) returns EVSI 1/12 for one more choice and 7/60 for three, and ranks the free
/// single choice (net 1/12) above the three-choice study costing 0.05 (net 7/60 - 0.05 = 1/15),
/// against the beta-binomial preposterior written out by hand, to 1e-12 (the ranker sums every
/// outcome exactly; only log-gamma rounding remains).
#[test]
fn compiled_choice_study_ranking_matches_the_hand_beta_binomial_preposterior() {
    // Today: E[share] = (2/3, 1/3), so the values are (2/3, 1/2) and the best is 2/3.
    // One choice: A with probability 2/3 gives Beta(3, 1), max(3/4, 1.5/4) = 3/4; B with
    // probability 1/3 gives Beta(2, 2), max(1/2, 3/4) = 3/4. Preposterior value 3/4, EVSI 1/12.
    // Three choices, k of them A, beta-binomial(3; 2, 1): P(k) = C(3, k) B(k + 2, 4 - k) / B(2, 1)
    // = (1/10, 1/5, 3/10, 2/5) for k = 0..3; the posterior Beta(2 + k, 4 - k) over 6 has best
    // value (1, 3/4, 2/3, 5/6). Preposterior 1/10 + 3/20 + 1/5 + 1/3 = 47/60, EVSI 7/60.
    let p3 = [1.0 / 10.0, 1.0 / 5.0, 3.0 / 10.0, 2.0 / 5.0];
    let best3 = [1.0, 3.0 / 4.0, 2.0 / 3.0, 5.0 / 6.0];
    let preposterior3: f64 = p3.iter().zip(best3).map(|(p, b)| p * b).sum();
    assert!((p3.iter().sum::<f64>() - 1.0).abs() < 1e-14);
    assert!((preposterior3 - 47.0 / 60.0).abs() < 1e-14);
    let (evsi1, evsi3) = (1.0 / 12.0, 7.0 / 60.0);

    let ctx = ExecutionContext::for_tests(5);
    let candidates = vec![
        ChoiceStudyCandidate { label: "three".into(), observations: 3, cost: 0.05 },
        ChoiceStudyCandidate { label: "one".into(), observations: 1, cost: 0.0 },
    ];
    let plan = compile_choice_study_ranking(
        ChoicePosterior::Pooled { alpha: vec![2.0, 1.0], seed: 17 },
        vec![1.0, 1.5],
        candidates,
        &ctx,
    )
    .unwrap();
    let ranked = plan.execute(&ctx).unwrap();
    antecedent::evidence_unit!("capability", "planning.choice_study_ranking");
    assert_eq!(ranked.len(), 2);
    assert_eq!(ranked[0].candidate.label, "one", "{ranked:?}");
    assert_eq!(ranked[1].candidate.label, "three", "{ranked:?}");
    assert!((ranked[0].evsi - evsi1).abs() < 1e-12, "{ranked:?}");
    assert!((ranked[0].net_value - evsi1).abs() < 1e-12, "{ranked:?}");
    assert!((ranked[1].evsi - evsi3).abs() < 1e-12, "{ranked:?}");
    assert!((ranked[1].net_value - (evsi3 - 0.05)).abs() < 1e-12, "{ranked:?}");
    for row in &ranked {
        assert!(matches!(row.method, EvsiMethod::Exact { .. }), "{row:?}");
    }
    // Exact enumeration orders the pair with certainty: the net gap 1/12 - 1/15 = 1/60 is real.
    assert!(!ranked[0].rank_uncertain);
}

// --- z-transport evidence planning -----------------------------------------------------------

const ZW: VariableId = VariableId::from_raw(0);
const ZZ: VariableId = VariableId::from_raw(1);
const ZX: VariableId = VariableId::from_raw(2);
const ZY: VariableId = VariableId::from_raw(3);
const ZV: VariableId = VariableId::from_raw(4);

/// The planted model on Z -> X -> Y, W -> X, W -> Y, with an isolated V: W ~ Bern(0.3),
/// Z ~ Bern(0.6), P(X = 1 | z, w) = 0.2 + 0.3 z + 0.4 w, P(Y = 1 | x, w) = 0.1 + 0.3 x + 0.5 w,
/// V ~ Bern(0.5). No selection node, so the source and target share it.
fn bern(p: f64, value: bool) -> f64 {
    if value { p } else { 1.0 - p }
}

fn p_x(z: bool, w: bool) -> f64 {
    0.2 + 0.3 * f64::from(u8::from(z)) + 0.4 * f64::from(u8::from(w))
}

fn p_y(x: bool, w: bool) -> f64 {
    0.1 + 0.3 * f64::from(u8::from(x)) + 0.5 * f64::from(u8::from(w))
}

const BITS: [bool; 2] = [false, true];

/// The target observational joint of (W, Z, X, Y, V), W slowest and V fastest.
fn target_joint() -> Vec<f64> {
    let mut joint = vec![0.0; 32];
    for w in BITS {
        for z in BITS {
            for x in BITS {
                for y in BITS {
                    for vv in BITS {
                        let index = usize::from(w) * 16
                            + usize::from(z) * 8
                            + usize::from(x) * 4
                            + usize::from(y) * 2
                            + usize::from(vv);
                        joint[index] = bern(0.3, w)
                            * bern(0.6, z)
                            * bern(p_x(z, w), x)
                            * bern(p_y(x, w), y)
                            * bern(0.5, vv);
                    }
                }
            }
        }
    }
    joint
}

/// The source joint of (W, X, Y) under do(Z = 0), W slowest and Y fastest.
fn source_experiment_joint() -> Vec<f64> {
    let mut joint = vec![0.0; 8];
    for w in BITS {
        for x in BITS {
            for y in BITS {
                joint[usize::from(w) * 4 + usize::from(x) * 2 + usize::from(y)] =
                    bern(0.3, w) * bern(p_x(false, w), x) * bern(p_y(x, w), y);
            }
        }
    }
    joint
}

/// `P(Y = 1 | X = x)` of the unintervened model, confounded by W.
fn observational_y(x: bool) -> f64 {
    let joint = target_joint();
    let (mut both, mut margin) = (0.0, 0.0);
    for (index, p) in joint.iter().enumerate() {
        if (index >> 2) & 1 == usize::from(x) {
            margin += p;
            if (index >> 1) & 1 == 1 {
                both += p;
            }
        }
    }
    both / margin
}

fn z_diagram() -> SelectionDiagram {
    let mut graph = Admg::with_variables(5);
    for (a, b) in [(1, 2), (2, 3), (0, 2), (0, 3)] {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    SelectionDiagram::try_new(graph, Arc::<[VariableId]>::from([])).unwrap()
}

fn z_query() -> ZTransportQuery {
    ZTransportQuery {
        outcomes: Arc::from([ZY]),
        treatments: Arc::from([ZX]),
        controllable: Arc::from([ZZ]),
        experiment_assignment: Arc::from([InterventionAssignment {
            variable: ZZ,
            value: Value::Bool(false),
        }]),
        source: Arc::from("source"),
        target: Arc::from("target"),
    }
}

/// The base catalog: only the source experiment do(Z = 0) over (W, X, Y) is available.
fn z_catalog() -> EvidenceCatalog {
    let coordinates = [ZW, ZZ, ZX, ZY, ZV]
        .map(|variable| VariableCoordinate { variable, domain: VariableDomain::Binary, unit: None })
        .to_vec();
    let environment = |name: &str| {
        Environment::try_new(name, coordinates.clone(), Arc::<[VariableId]>::from([])).unwrap()
    };
    let experiment = EvidenceRegime::try_new(
        RegimeId::from_raw(1),
        RegimeKind::Experimental,
        EvidenceKind::Available,
        [ZZ],
        [InterventionAssignment { variable: ZZ, value: Value::Bool(false) }],
        [ZW, ZX, ZY],
        "source",
        DistributionAvailability::Joint,
    )
    .unwrap();
    EvidenceCatalog::try_new(
        [environment("source"), environment("target")],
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
    .unwrap()
}

/// The proposed observational joint of every variable in `population`.
fn joint_measurement(population: &str) -> EvidenceRegime {
    EvidenceRegime::try_new(
        RegimeId::from_raw(2),
        RegimeKind::Observational,
        EvidenceKind::Proposed,
        [],
        [],
        [ZW, ZZ, ZX, ZY, ZV],
        population,
        DistributionAvailability::Joint,
    )
    .unwrap()
}

fn measure_candidate(
    base: &EvidenceCatalog,
    id: &str,
    population: &str,
    amount: f64,
) -> TransportEvidenceCandidate {
    let cost = DesignCost { amount, sample_budget: 50 };
    TransportEvidenceCandidate {
        id: Arc::from(id),
        delta: EvidenceCatalogDelta::try_new(base, [joint_measurement(population)]).unwrap(),
        design: CandidateDesign::Measure(MeasurementPlan {
            variables: Arc::from([ZW, ZZ, ZX, ZY, ZV]),
            cost,
            tag: 1,
        }),
        recruitment_sampling: Arc::from(format!("{population} population")),
        feasibility_constraints: Arc::from([]),
        cost,
    }
}

fn binary_axis(variable: VariableId) -> DiscreteAxis {
    DiscreteAxis { variable, values: Arc::from([Value::Bool(false), Value::Bool(true)]) }
}

fn y_risk(result: &ZTransportResult) -> f64 {
    let distribution = result.distribution();
    assert_eq!(distribution.outcomes.as_ref(), [ZY]);
    let total: f64 = distribution.probabilities.iter().sum();
    assert!((total - 1.0).abs() < 1e-12, "the target law sums to {total}");
    distribution
        .atoms
        .iter()
        .zip(distribution.probabilities.iter())
        .filter(|(atom, _)| atom[0] == Value::Bool(true))
        .map(|(_, probability)| probability)
        .sum()
}

/// On the planted unconfounded-by-latents model Z -> X -> Y, W -> X, W -> Y (W observed), the
/// compiled z-transport evidence plan ranks exactly the two target joint measurements, cheaper
/// first, and rejects the same measurement in the source: the hand enumeration of which declared
/// study supplies the target observational law P*(W, Z, X, Y, V) the recursive formula cites,
/// ordered by declared cost. The top proposal's formula, bound to the arrived target joint of the
/// planted model, evaluates to P*(Y = 1 | do(X = x)) = 0.1 + 0.3 x + 0.5 * 0.3 (0.25 and 0.55),
/// the back-door truth read off the structural equations, to 1e-12 (exact discrete sums).
#[test]
#[allow(clippy::too_many_lines, reason = "one plan followed from snapshot to arrival")]
fn compiled_z_transport_plan_ranks_the_target_measurements_and_its_formula_recovers_the_truth() {
    // The truth from the equations, and the confounded observational contrast it must beat.
    let truth = |x: bool| 0.3 * p_y(x, true) + 0.7 * p_y(x, false);
    assert!((truth(false) - 0.25).abs() < 1e-12 && (truth(true) - 0.55).abs() < 1e-12);
    assert!((observational_y(true) - 0.634).abs() < 1e-12, "{}", observational_y(true));
    assert!((observational_y(false) - 0.166).abs() < 1e-12, "{}", observational_y(false));
    assert!((target_joint().iter().sum::<f64>() - 1.0).abs() < 1e-12);

    let ctx = ExecutionContext::for_tests(0);
    let base = z_catalog();
    let snapshot = compile_z_transport_failure_snapshot(
        z_diagram(),
        z_query(),
        base.clone(),
        SidLimits::default(),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let spec = ZTransportPlanSpec {
        candidates: vec![
            measure_candidate(&base, "measure-source", "source", 1.0),
            measure_candidate(&base, "measure-target", "target", 3.0),
            measure_candidate(&base, "measure-target-cheap", "target", 2.0),
        ],
        max_evaluated: 3,
        identification_limits: SidLimits::default(),
    };
    let plan = compile_z_transport_evidence_plan(Arc::new(snapshot), spec, &ctx)
        .unwrap()
        .execute(&ctx)
        .unwrap();
    antecedent::evidence_unit!("capability", "planning.z_transport_evidence_planning");
    // Hand enumeration: only a target joint supplies the cited target law; cheaper first.
    assert_eq!(
        plan.ranked_sufficient,
        [Arc::<str>::from("measure-target-cheap"), Arc::from("measure-target")]
    );
    assert!(matches!(plan.assessments[0].outcome, ZTransportCandidateOutcome::Rejected { .. }));
    assert!(!plan.truncated());

    // The top proposal's formula, bound when the target joint arrives, recovers the truth.
    let ZTransportCandidateOutcome::VerifiedSufficient(proposal) = &plan.assessments[2].outcome
    else {
        panic!("the cheaper target measurement is sufficient");
    };
    let mut arrived = joint_measurement("target");
    arrived.evidence_kind = EvidenceKind::Available;
    let actual = EvidenceCatalog::try_new(
        Arc::clone(&base.environments),
        [base.regimes[0].clone(), arrived],
        [
            base.bindings[0].clone(),
            RegimeBinding {
                dataset_identity: None,
                regime: RegimeId::from_raw(2),
                snapshot_identity: Arc::from("target-arrival"),
                schema_names: Arc::from([]),
                sampling: SamplingDesign::Independent,
                weights: None,
                dependence: DependenceGroup::IndependentStudies,
            },
        ],
        None,
    )
    .unwrap();
    let arrival = proposal.receive(&actual, "target-arrival").unwrap();
    let target_law = ExactDiscreteLaw::try_new(
        "target",
        RegimeId::from_raw(2),
        Vec::<antecedent_expr::InterventionAssignment>::new(),
        [ZW, ZZ, ZX, ZY, ZV].map(binary_axis),
        target_joint(),
        "target-arrival",
        LawTolerance::default(),
    )
    .unwrap();
    let source_law = ExactDiscreteLaw::try_new(
        "source",
        RegimeId::from_raw(1),
        [antecedent_expr::InterventionAssignment::concrete(ZZ, Value::Bool(false))],
        [ZW, ZX, ZY].map(binary_axis),
        source_experiment_joint(),
        "source-do-z0",
        LawTolerance::default(),
    )
    .unwrap();
    let data = ExactTransportData::try_new([target_law, source_law], 64).unwrap();
    for x in BITS {
        let compiled = antecedent::Study::compile_z_transport(
            z_diagram(),
            arrival.functional.clone(),
            data.clone(),
            Assignment::from_pairs([(ZX, Value::Bool(x))]),
            ExactEvaluationLimits::default(),
            &ctx,
        )
        .unwrap();
        let risk = y_risk(&compiled.estimate(&ctx).unwrap());
        assert!(
            (risk - truth(x)).abs() < 1e-12,
            "P*(Y=1 | do(X={x})) = {risk}, truth {}",
            truth(x)
        );
    }
}
