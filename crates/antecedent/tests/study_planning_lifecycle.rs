//! Study planning end to end: declared studies compiled to hypothetical
//! deltas, the bounded plan, arrival of the real data re-identified through the
//! public mz-transport and mixed-source route and executed against enumerated structural truth, and the
//! independently replayed `study_plan_v1` artifact.
//!
//! Fixtures: R-443 Figure 1(c,d) (shared with the estimate-crate tests) and
//! the front-door surrogate-trial model.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(deprecated, reason = "exercises the deprecated direct facade path")]

#[path = "../../antecedent-estimate/tests/common/mod.rs"]
mod common;
#[path = "../../antecedent-estimate/tests/common/mixed_fixture.rs"]
mod mixed_fixture;

use std::sync::Arc;

use antecedent::analysis::design_planning_programs::compile_study_addition_plan;
use antecedent::design::{
    StudyArrivalDecision, StudyCandidate, StudyCost, StudyPlanLimits, StudyPlanResult,
    StudyPlanRoute,
};
use antecedent_core::{
    DependenceGroup, EvidenceCatalog, EvidenceKind, EvidenceRegime, ExecutionContext,
    InterventionAssignment, RegimeBinding, RegimeId, SamplingDesign, Value,
};
use antecedent_estimate::evaluate_exact_mz_transport;
use antecedent_expr::{
    Assignment, DiscreteAxis, ExactDiscreteLaw, ExactEvaluationLimits, ExactTransportData,
    InterventionAssignment as ExprInterventionAssignment, LawTolerance,
};
use antecedent_identify::{MzTransportDecision, bind_mz_transport_catalog};
use common::mz_fixture::{
    X, Y, Z1, Z2, evidence, graph, query, source_a_scm, source_b_scm, sources, target_scm,
};
use common::z_scm::{Scm, risk_of, vid};

// ------------------------------------------------------------------ mz-transport

fn assign(variable: usize, level: bool) -> InterventionAssignment {
    InterventionAssignment { variable: vid(variable), value: Value::Bool(level) }
}

fn study(
    id: &str,
    population: &str,
    on: &[usize],
    levels: Option<Vec<Vec<(usize, bool)>>>,
    measured: &[usize],
    cost: u64,
) -> StudyCandidate {
    StudyCandidate {
        id: Arc::from(id),
        population: Arc::from(population),
        interventions: on.iter().map(|v| vid(*v)).collect(),
        levels: levels.map(|levels| {
            levels
                .into_iter()
                .map(|level| level.into_iter().map(|(v, l)| assign(v, l)).collect())
                .collect()
        }),
        measured: measured.iter().map(|v| vid(*v)).collect(),
        recruitment: Arc::from("independent recruitment, one arm per level"),
        cost: StudyCost { units: cost, sample_budget: 500 },
        requires: Arc::from([]),
        conflicts: Arc::from([]),
        feasibility_constraints: Arc::from([Arc::from("ethics approval in hand")]),
    }
}

/// The target's observational law of Figure 1(c,d) alone (regime 0), with the
/// fixture's environments.
fn mz_base() -> EvidenceCatalog {
    let (catalog, _) = evidence();
    EvidenceCatalog::try_new(
        Arc::clone(&catalog.environments),
        catalog.regimes.iter().filter(|r| r.id.raw() == 0).cloned().collect::<Vec<_>>(),
        catalog.bindings.iter().filter(|b| b.regime.raw() == 0).cloned().collect::<Vec<_>>(),
        None,
    )
    .unwrap()
}

fn mz_candidates() -> Vec<StudyCandidate> {
    vec![
        study(
            "a_do_z2",
            "a",
            &[Z2],
            Some(vec![vec![(Z2, false)], vec![(Z2, true)]]),
            &[Z1, X, Y],
            3,
        ),
        study("b_do_z1", "b", &[Z1], Some(vec![vec![(Z1, false)]]), &[X, Z2, Y], 2),
        study("b_observe", "b", &[], None, &[Z1, X, Z2, Y], 1),
    ]
}

fn mz_route() -> StudyPlanRoute {
    StudyPlanRoute::Mz(query(sources()))
}

fn mz_plan() -> StudyPlanResult {
    let ctx = ExecutionContext::for_tests(3);
    compile_study_addition_plan(
        graph(),
        mz_route(),
        mz_base(),
        mz_candidates(),
        StudyPlanLimits::default(),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap()
}

fn scm_for(population: &str) -> Scm {
    match population {
        "a" => source_a_scm(),
        "b" => source_b_scm(),
        _ => target_scm(),
    }
}

/// The arriving catalog: the base plus every proposed regime as available
/// evidence bound to `snapshot`, with each law enumerated from its population's
/// structural model. `tamper` may rewrite a law's probabilities.
fn arrive(
    base: &EvidenceCatalog,
    base_data: Option<&ExactTransportData>,
    regimes: &[EvidenceRegime],
    snapshot: &str,
    scm: &dyn Fn(&str) -> Scm,
    tamper: &dyn Fn(RegimeId, Vec<f64>) -> Vec<f64>,
) -> (EvidenceCatalog, ExactTransportData) {
    let mut all = base.regimes.to_vec();
    let mut bindings = base.bindings.to_vec();
    let mut laws = base_data.map(|d| d.laws().to_vec()).unwrap_or_default();
    for proposed in regimes {
        let mut regime = proposed.clone();
        regime.evidence_kind = EvidenceKind::Available;
        bindings.push(RegimeBinding {
            dataset_identity: None,
            regime: regime.id,
            snapshot_identity: Arc::from(snapshot),
            schema_names: Arc::from([]),
            sampling: SamplingDesign::Independent,
            weights: None,
            dependence: DependenceGroup::IndependentStudies,
        });
        let measured = regime.measured.iter().map(|v| v.as_usize()).collect::<Vec<_>>();
        let axes = measured
            .iter()
            .map(|i| DiscreteAxis {
                variable: vid(*i),
                values: Arc::from([Value::Bool(false), Value::Bool(true)]),
            })
            .collect::<Vec<_>>();
        let levels: Vec<Vec<(usize, u8)>> = if regime.intervention_values.is_empty() {
            let on = regime.interventions.iter().map(|v| v.as_usize()).collect::<Vec<_>>();
            (0..(1usize << on.len()))
                .map(|mask| {
                    on.iter()
                        .enumerate()
                        .map(|(b, v)| (*v, u8::from((mask >> b) & 1 == 1)))
                        .collect()
                })
                .collect()
        } else {
            vec![
                regime
                    .intervention_values
                    .iter()
                    .map(|a| (a.variable.as_usize(), u8::from(a.value == Value::Bool(true))))
                    .collect(),
            ]
        };
        let model = scm(&regime.population);
        for level in levels {
            let probabilities = tamper(regime.id, model.law(&level, &measured));
            laws.push(
                ExactDiscreteLaw::try_new(
                    regime.population.as_ref(),
                    regime.id,
                    level
                        .iter()
                        .map(|(v, l)| {
                            ExprInterventionAssignment::concrete(vid(*v), Value::Bool(*l == 1))
                        })
                        .collect::<Vec<_>>(),
                    axes.clone(),
                    probabilities,
                    snapshot,
                    LawTolerance::default(),
                )
                .unwrap(),
            );
        }
        all.push(regime);
    }
    (
        EvidenceCatalog::try_new(Arc::clone(&base.environments), all, bindings, None).unwrap(),
        ExactTransportData::try_new(laws, 4096).unwrap(),
    )
}

fn mz_base_data() -> ExactTransportData {
    let (_, data) = evidence();
    ExactTransportData::try_new(
        data.laws().iter().filter(|l| l.regime().raw() == 0).cloned().collect::<Vec<_>>(),
        4096,
    )
    .unwrap()
}

fn request(x: bool) -> Assignment {
    Assignment::from_pairs([(vid(X), Value::Bool(x))])
}

/// R-443 mz fixture: the complementary study pair is the minimal sufficient plan, and arriving data
/// identify to the enumerated structural risks for both do(X) values at 1e-12
#[test]
fn the_sufficient_pair_s_arriving_data_identify_and_match_the_enumerated_truth() {
    antecedent::evidence_unit!("capability", "planning.study_addition_planning");
    let plan = mz_plan();
    let top = plan.proposal(0).expect("the complementary pair is sufficient");
    assert_eq!(top.proposal().candidates, [Arc::from("a_do_z2"), Arc::from("b_do_z1")]);
    assert!(plan.plan().minimal);
    // The regimes the arrival must deliver: a's do(Z2 = 0/1) and b's do(Z1 = 0).
    let regimes = top.delta().proposed_regimes.to_vec();
    assert_eq!(regimes.iter().map(|r| r.id.raw()).collect::<Vec<_>>(), [1, 2, 3]);
    let (actual, data) =
        arrive(&mz_base(), Some(&mz_base_data()), &regimes, "arrival-1", &scm_for, &|_, p| p);
    let ctx = ExecutionContext::for_tests(3);
    let arrival = top.receive(&actual, "arrival-1", &ctx).unwrap();
    let StudyArrivalDecision::Mz(decision) = arrival.decision else {
        panic!("an mz plan re-identifies through the mz route");
    };
    let MzTransportDecision::Identified { derivation, cited } = *decision else {
        panic!("the arriving data identify");
    };
    assert_eq!(cited.iter().map(|r| r.raw()).collect::<Vec<_>>(), [1, 2, 3]);
    let bound = bind_mz_transport_catalog(&graph(), &derivation, &actual).unwrap();
    let truth = target_scm();
    for x in [false, true] {
        let point = risk_of(
            &evaluate_exact_mz_transport(
                &bound,
                data.clone(),
                request(x),
                ExactEvaluationLimits::default(),
                &ctx,
            )
            .unwrap(),
        );
        let expected = truth.risk(&[(X, u8::from(x))], Y);
        assert!((point - expected).abs() < 1e-12, "do(X={x}): {point} vs truth {expected}");
    }
    // The fixture is not trivial: the target's observational conditional differs.
    let joint = truth.law(&[], &[X, Y]);
    let naive = joint[3] / (joint[2] + joint[3]);
    assert!((naive - truth.risk(&[(X, 1)], Y)).abs() > 1e-3);
}

// --------------------------------------------------------------- mixed-source (mixed)

// ------------------------------------------------------- stops and bounds
