//! The opt-in descriptive fallback: an identification-class refusal is returned unchanged beside
//! a compiled, labelled-noncausal association and the evidence that would resolve it.
//!
//! The fixtures are the two structural failures an observational study meets: a bow (an
//! unmeasured common cause of the treatment and the outcome, which no adjustment closes) and a
//! hedge (the effect passes through a mediator that shares an unmeasured cause with the
//! outcome). Both are refused by the complete identification algorithm. A successful causal
//! query never produces a fallback, a budget or cancellation is never converted, the
//! association never ranks actions, and a query kind with no association form says so.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    reason = "fixture indices convert exactly into the f64 columns"
)]

use std::sync::Arc;

use antecedent::analysis::evidence_plan::{EvidencePlanRequest, STUDY_POPULATION};
use antecedent::analysis::fallback::{
    FallbackOutcome, FallbackPart, FallbackRequest, FallbackUnavailable, RankedPlan,
};
use antecedent::report::{ReportFormat, render_fallback_report};
use antecedent::{RefuteSuite, Study};
use antecedent_contract::{ClaimKind, DomainStatus};
use antecedent_core::{
    AverageEffectQuery, DistributionAvailability, ExecutionContext, SearchLimits, VariableId,
};
use antecedent_data::TabularData;
use antecedent_design::{
    DurableStudyCandidate, ExpectedEvidence, RepairClassification, RepairLimits, RepairObjective,
    StudyCostDeclaration, StudyKind, UnitRules,
};
use antecedent_graph::{Admg, DenseNodeId};

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn node(raw: u32) -> DenseNodeId {
    DenseNodeId::from_raw(raw)
}

fn ctx(seed: u64) -> ExecutionContext {
    ExecutionContext::for_tests(seed)
}

/// Deterministic pseudo-noise in `[-0.5, 0.5)`.
fn noise(i: usize) -> f64 {
    ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 0.5
}

/// The columns `z`, `x`, `y`: `x` is a 0/1 treatment that depends on `z`, `y` follows both.
fn zxy_vectors() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = 160;
    let z: Vec<f64> = (0..n).map(|i| f64::from(u8::from(noise(i) > 0.0))).collect();
    let x: Vec<f64> = (0..n).map(|i| f64::from(u8::from(z[i] + noise(i + 500) > 0.3))).collect();
    let y: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * x[i] + z[i] + noise(i + 900)).collect();
    (z, x, y)
}

fn zxy() -> TabularData {
    let (z, x, y) = zxy_vectors();
    TabularData::from_f64_columns([("z", &z[..]), ("x", &x[..]), ("y", &y[..])]).unwrap()
}

/// Least squares by the normal equations and Gauss-Jordan elimination with partial pivoting,
/// independent of the product's solver: the coefficients of `y` on an intercept and `columns`.
#[allow(
    clippy::needless_range_loop,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn ols(columns: &[&[f64]], y: &[f64]) -> Vec<f64> {
    let p = columns.len() + 1;
    let column = |j: usize, i: usize| if j == 0 { 1.0 } else { columns[j - 1][i] };
    let mut a = vec![vec![0.0; p + 1]; p];
    for r in 0..p {
        for c in 0..p {
            a[r][c] = (0..y.len()).map(|i| column(r, i) * column(c, i)).sum();
        }
        a[r][p] = (0..y.len()).map(|i| column(r, i) * y[i]).sum();
    }
    for c in 0..p {
        let pivot = (c..p).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, pivot);
        let d = a[c][c];
        for j in 0..=p {
            a[c][j] /= d;
        }
        for r in 0..p {
            if r != c {
                let f = a[r][c];
                for j in 0..=p {
                    let v = a[c][j];
                    a[r][j] -= f * v;
                }
            }
        }
    }
    (0..p).map(|r| a[r][p]).collect()
}

/// `z -> x`, `z -> y`, `x -> y` and `x <-> y`: the back door through `z` is closed by
/// adjustment, but the unmeasured common cause of `x` and `y` is not, so nothing identifies the
/// effect.
fn confounded() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(0), node(2)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(1), node(2)).unwrap();
    graph
}

fn confounded_study(data: TabularData) -> Study {
    Study::tabular(data)
        .graph(confounded())
        .query(AverageEffectQuery::binary_ate(v(1), v(2)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

/// Columns `t`, `w`, `y`: `t -> w -> y` with `t <-> y` and `w <-> y`, all observed: a hedge.
fn twy_vectors() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let n = 160;
    let t: Vec<f64> = (0..n).map(|i| f64::from(u8::from(noise(i) > 0.0))).collect();
    let w: Vec<f64> = (0..n).map(|i| f64::from(u8::from(t[i] + noise(i + 300) > 0.4))).collect();
    let y: Vec<f64> = (0..n).map(|i| 0.5 + 1.5 * w[i] + noise(i + 700)).collect();
    (t, w, y)
}

fn twy() -> TabularData {
    let (t, w, y) = twy_vectors();
    TabularData::from_f64_columns([("t", &t[..]), ("w", &w[..]), ("y", &y[..])]).unwrap()
}

fn hedge() -> Admg {
    let mut graph = Admg::with_variables(3);
    graph.insert_directed(node(0), node(1)).unwrap();
    graph.insert_directed(node(1), node(2)).unwrap();
    graph.insert_bidirected(node(0), node(2)).unwrap();
    graph.insert_bidirected(node(1), node(2)).unwrap();
    graph
}

fn hedge_study(data: TabularData) -> Study {
    Study::tabular(data)
        .graph(hedge())
        .query(AverageEffectQuery::binary_ate(v(0), v(2)))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
}

fn described(outcome: FallbackOutcome) -> antecedent::AnalysisWithFallback {
    match outcome {
        FallbackOutcome::Described(fallback) => *fallback,
        other => panic!("expected a described refusal, got {other:?}"),
    }
}

fn assert_evidence_needs_owed(reason: &FallbackUnavailable) {
    assert_eq!(reason.part, FallbackPart::Evidence);
    assert_eq!(reason.code, "not_supported");
    assert_eq!(reason.detail, antecedent_core::reason_details::fallback::EVIDENCE_NEEDS_OWED);
    assert!(reason.message.contains("missing:"), "{}", reason.message);
}

fn candidate(
    label: &str,
    kind: StudyKind,
    interventions: &[u32],
    measured: &[u32],
    cost: u64,
) -> DurableStudyCandidate {
    let ids = |raw: &[u32]| raw.iter().copied().map(v).collect::<Arc<[VariableId]>>();
    DurableStudyCandidate {
        label: Arc::from(label),
        kind,
        population: Arc::from(STUDY_POPULATION),
        interventions: ids(interventions),
        measured: ids(measured),
        joint_measurement: true,
        sample_size: 100,
        recruitment: Arc::from("consecutive recruitment"),
        timing: Arc::from("baseline"),
        unit_rules: UnitRules {
            unit: Arc::from("patient"),
            cluster: None,
            whole_cluster_sampling: false,
        },
        cost: StudyCostDeclaration {
            units: cost,
            unit_label: Arc::from("usd"),
            sample_budget: 100,
        },
        feasible: true,
        feasibility_notes: Arc::from([]),
        expected_evidence: Arc::from([ExpectedEvidence {
            population: Arc::from(STUDY_POPULATION),
            interventions: ids(interventions),
            intervention_values: Arc::from([]),
            conditioned_on: Arc::from([]),
            measured: ids(measured),
            distribution: DistributionAvailability::Joint,
        }]),
        external_provider: None,
    }
}

fn plan_request(candidates: Vec<DurableStudyCandidate>) -> EvidencePlanRequest {
    EvidencePlanRequest {
        candidates,
        objective: RepairObjective::MinimizeCost,
        limits: RepairLimits {
            search: SearchLimits { operations: 1000, depth: 2 },
            memory_limit_bytes: 16 * 1024 * 1024,
        },
        sensitivity: None,
        value: None,
    }
}

#[test]
fn an_unmeasured_confounder_returns_the_refusal_a_noncausal_description_and_the_evidence_needs() {
    let study = confounded_study(zxy());
    let direct = study.run(&ctx(1)).unwrap_err();
    let fallback =
        described(study.analyze_with_fallback(&FallbackRequest::default(), &ctx(1)).unwrap());

    // The refusal is the one the causal query raises, unchanged.
    assert_eq!(fallback.refusal.reason_code(), Some("effect_not_identified"));
    assert_eq!(fallback.refusal.to_string(), direct.to_string());
    assert!(fallback.refusal.is_identification_refusal());

    // The description is the compiled associational route: the outcome on the treatment,
    // holding the measured parent of the treatment fixed, with the refusal retained.
    let part = fallback.associational.as_ref().expect("an association form exists");
    assert_eq!(part.roles.treatment, v(1));
    assert_eq!(part.roles.outcome, v(2));
    assert_eq!(part.roles.adjustment, vec![v(0)]);
    assert_eq!(part.claim.kind, ClaimKind::Associational);
    assert!(!part.claim.kind.is_causal());
    assert_eq!(part.claim.domains.identification, DomainStatus::NotClaimed);
    let payload = part.result.association().expect("an association payload");
    assert_eq!(payload.refused_after.as_deref(), Some("effect_not_identified"));
    assert!(part.result.estimate().as_effect().is_none(), "an association is no effect estimate");
    assert_eq!(
        payload.estimate.terms.len(),
        2,
        "intercept and treatment; the held-fixed parent is not reported"
    );
    // The reported terms are the least-squares fit of y on an intercept, x and the held-fixed
    // parent z (not the unadjusted slope, which differs because z moves x and y).
    let (z, x, y) = zxy_vectors();
    let beta = ols(&[&x, &z], &y);
    let unadjusted = ols(&[&x], &y);
    assert!((beta[1] - unadjusted[1]).abs() > 0.05, "the fixture must separate the two");
    assert_eq!(payload.estimate.terms[0].label, "intercept");
    assert_eq!(payload.estimate.terms[1].label, "x");
    assert!((payload.estimate.terms[0].estimate - beta[0]).abs() < 1e-8);
    assert!(
        (payload.estimate.terms[1].estimate - beta[1]).abs() < 1e-8,
        "{} vs {}",
        payload.estimate.terms[1].estimate,
        beta[1]
    );
    assert!(!fallback.ranks_actions());
    assert!(!fallback.answers_causal_question());

    // The evidence needs: verified obligations and evidence-gathering next actions.
    match &fallback.evidence {
        Ok(needs) => {
            assert!(!needs.obligations.is_empty());
            assert!(needs.obligations.iter().all(|o| o.provenance.proof_step.is_some()));
            let actions: Vec<&str> = needs.next_actions.iter().map(|a| a.id.as_ref()).collect();
            assert!(actions.contains(&"run_experiment:x"), "{actions:?}");
            assert!(actions.contains(&"measure_variable:common_cause_of_x_y"), "{actions:?}");
            assert!(matches!(needs.ranking, RankedPlan::NotRequested));
            assert!(!needs.candidate_templates.templates.is_empty());
        }
        Err(reason) => assert_evidence_needs_owed(reason),
    }

    // The text says plainly that the description is not an answer to the causal question.
    let report = render_fallback_report(&fallback, ReportFormat::Markdown);
    assert!(report.contains("not an answer to the causal question"), "{report}");
    // Markdown escapes the underscores of the reason code.
    assert!(report.contains(r"effect\_not\_identified"), "{report}");
    assert!(fallback.explain().contains("not an answer to the causal question"));
}

/// hedge fixture: unadjusted OLS terms by hand, the randomized trial is the only
/// verified-sufficient plan option, the cheap survey cannot answer a hedge
#[test]
fn a_hedge_returns_the_refusal_the_description_and_a_ranked_plan_over_declared_studies() {
    antecedent::evidence_unit!("capability", "planning.fallback_evidence_needs");
    let study = hedge_study(twy());
    let trial = candidate("randomized trial", StudyKind::Experiment, &[0], &[2], 9);
    let survey = candidate("bigger survey", StudyKind::Observation, &[], &[0, 1, 2], 1);
    let request = FallbackRequest { evidence: Some(plan_request(vec![trial, survey])) };
    let fallback = described(study.analyze_with_fallback(&request, &ctx(2)).unwrap());

    assert_eq!(fallback.refusal.reason_code(), Some("effect_not_identified"));
    let part = fallback.associational.as_ref().unwrap();
    assert!(part.roles.adjustment.is_empty(), "the treatment has no measured parent");
    assert_eq!(part.claim.kind, ClaimKind::Associational);
    assert_eq!(part.result.association().unwrap().estimate.terms.len(), 2);
    // With no measured parent the term is the unadjusted slope of y on t.
    let (t, _, y) = twy_vectors();
    let beta = ols(&[&t], &y);
    let terms = &part.result.association().unwrap().estimate.terms;
    assert_eq!(terms[1].label, "t");
    assert!(
        (terms[0].estimate - beta[0]).abs() < 1e-8 && (terms[1].estimate - beta[1]).abs() < 1e-8
    );

    let needs = match &fallback.evidence {
        Ok(needs) => needs,
        Err(reason) => {
            assert_evidence_needs_owed(reason);
            return;
        }
    };
    let RankedPlan::Ranked(plan) = &needs.ranking else {
        panic!("candidates were declared, so the plan is ranked: {:?}", needs.ranking)
    };
    let best = &plan.plan.options[0];
    assert_eq!(best.labels[0].as_ref(), "randomized trial");
    assert_eq!(best.gate, RepairClassification::VerifiedSufficient);
    // The cheap survey cannot answer a hedge, whatever it costs.
    assert!(plan.plan.options.iter().any(|option| {
        option.labels[0].as_ref() == "bigger survey"
            && option.gate != RepairClassification::VerifiedSufficient
    }));
    let actions: Vec<&str> = needs.next_actions.iter().map(|a| a.id.as_ref()).collect();
    assert!(actions.iter().any(|id| id.starts_with("run_experiment:")), "{actions:?}");
    // A study supplies data, never an assumption: an assumption obligation is not satisfiable.
    assert!(
        needs
            .obligations
            .iter()
            .filter(|o| o.kind == antecedent_contract::EvidenceObligationKind::EstablishAssumption)
            .all(|o| !o.satisfiable_by_study())
    );
}
