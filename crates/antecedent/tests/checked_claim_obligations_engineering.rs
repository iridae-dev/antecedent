//! Engineering tests of the obligations a checked claim composition keeps, discharges and
//! passes on. `checked_claim_synthesis_engineering.rs` covers the arithmetic refusals.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::PreparedStudy;
use antecedent::analysis::checked_claim_composition::{
    CheckedStudyClaim, PreparedClaimParent, checked_study_claim_obligation_conflicts,
    checked_study_claim_obligation_disagreements, compose_checked_study_claims,
};
use antecedent::planner::lowered::ProblemTarget;
use antecedent::{Dag, DenseNodeId, RefuteSuite, Study};
use antecedent_contract::obligation::{ObligationCoordinate, obligation_scope_from_parts};
use antecedent_contract::{
    AssumptionSlot, CheckedWorldPointError, CheckedWorldPointLimits, ClaimEnvelope, ClaimOperation,
    ObligationKind, ObligationRecord, ObligationScope, SlotAvailability,
};
use antecedent_core::{
    AssumptionSource, AssumptionStatus, AverageEffectQuery, CausalQuery, ExecutionContext,
    Intervention, InterventionContrast, InterventionWorld, ScientificTarget, ScientificWorldId,
    SemanticDigest, TargetForm, Value, VariableId, WorldCollection,
};
use antecedent_data::TabularData;
use std::sync::Arc;

fn limits() -> CheckedWorldPointLimits {
    CheckedWorldPointLimits {
        max_target_work: 200_000,
        max_target_payload_bytes: 2_000_000,
        max_target_depth: 64,
        max_memory_bytes: 64_000_000,
        max_terms: 16,
        max_comparisons: 128,
        max_world_actions: 32,
        max_assumption_records: 128,
        max_evidence_references: 32,
        max_evidence_bytes: 4096,
    }
}

fn data() -> TabularData {
    let treatment: Vec<f64> = (0..240).map(|i| (f64::from(i) - 120.0) / 40.0).collect();
    let outcome: Vec<f64> =
        treatment.iter().enumerate().map(|(i, t)| 3.0 * t + 0.1 * ((i % 5) as f64 - 2.0)).collect();
    TabularData::from_f64_columns([("t", treatment.as_slice()), ("y", outcome.as_slice())]).unwrap()
}

fn prepare(data: &TabularData, level: f64, ctx: &ExecutionContext) -> PreparedStudy {
    let mut graph = Dag::with_variables(2);
    graph.insert_directed(DenseNodeId::from_raw(0), DenseNodeId::from_raw(1)).unwrap();
    let mut query =
        AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1));
    query.active = Intervention::set(VariableId::from_raw(0), Value::f64(level));
    Study::tabular(data.clone())
        .graph(graph)
        .query(CausalQuery::AverageEffect(query))
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap()
        .prepare(ctx)
        .unwrap()
}

fn target(study: &PreparedStudy) -> &ScientificTarget {
    let ProblemTarget::Target(target) = study.plan().lowered().unwrap().scientific().target()
    else {
        panic!("scalar scientific target")
    };
    target
}

fn combined(first: &ScientificTarget, second: &ScientificTarget) -> ScientificTarget {
    let TargetForm::Contrast(a) = first.form() else { panic!("first ATE") };
    let TargetForm::Contrast(b) = second.form() else { panic!("second ATE") };
    let world = |c: &InterventionContrast, coefficient: f64| {
        let term = c
            .terms()
            .into_iter()
            .find(|t| antecedent_test_support::bits_eq(t.coefficient, coefficient))
            .unwrap();
        c.worlds().get(term.world).unwrap().clone()
    };
    let raw = [(world(a, -1.0), 0.0), (world(a, 1.0), 1.0), (world(b, 1.0), -1.0)];
    let raw: Vec<_> = raw.into_iter().filter(|(_, coefficient)| *coefficient != 0.0).collect();
    let mut terms = Vec::new();
    let worlds: Vec<_> = raw
        .into_iter()
        .enumerate()
        .map(|(i, (w, coefficient))| {
            let id = ScientificWorldId::from_raw(u32::try_from(i).unwrap());
            terms.push((id, coefficient));
            InterventionWorld::new(
                id,
                w.action().clone(),
                i == 0,
                w.binding().clone(),
                w.time().clone(),
            )
            .unwrap()
        })
        .collect();
    let contrast = InterventionContrast::linear(
        WorldCollection::new(worlds).unwrap(),
        terms,
        ScientificWorldId::from_raw(0),
    )
    .unwrap();
    ScientificTarget::new(
        TargetForm::Contrast(contrast),
        first.assumptions().clone(),
        first.inference(),
    )
}

struct Fixture {
    ctx: ExecutionContext,
    first: PreparedStudy,
    second: PreparedStudy,
    c1: ClaimEnvelope,
    c2: ClaimEnvelope,
    output: ScientificTarget,
}

fn fixture() -> Fixture {
    let ctx = ExecutionContext::for_tests(17);
    let data = data();
    let first = prepare(&data, 1.0, &ctx);
    let second = prepare(&data, 2.0, &ctx);
    let claim = |study: &PreparedStudy| {
        let result = study.estimate(&data, &ctx).unwrap();
        result.claim(&study.contract_for_result(&result).unwrap(), &ctx).unwrap()
    };
    let (c1, c2) = (claim(&first), claim(&second));
    let output = combined(target(&first), target(&second));
    Fixture { ctx, first, second, c1, c2, output }
}

/// Compose `a` (coefficient 1, first study) and `b` (coefficient -1, second study), in the
/// order given when `swapped` is false and in the opposite supplied order when it is true.
fn compose(
    f: &Fixture,
    a: &ClaimEnvelope,
    b: &ClaimEnvelope,
    swapped: bool,
) -> Result<CheckedStudyClaim, CheckedWorldPointError> {
    let pa = PreparedClaimParent { prepared: &f.first, claim: a, coefficient: 1.0 };
    let pb = PreparedClaimParent { prepared: &f.second, claim: b, coefficient: -1.0 };
    let parents = if swapped { [pb, pa] } else { [pa, pb] };
    compose_checked_study_claims(&f.output, &parents, ClaimOperation::Contrast, &limits(), &f.ctx)
}

/// The ids `compose` refuses on for the same parents, as the composition names them.
fn conflicts(f: &Fixture, a: &ClaimEnvelope, b: &ClaimEnvelope, swapped: bool) -> Vec<Arc<str>> {
    let pa = PreparedClaimParent { prepared: &f.first, claim: a, coefficient: 1.0 };
    let pb = PreparedClaimParent { prepared: &f.second, claim: b, coefficient: -1.0 };
    let parents = if swapped { [pb, pa] } else { [pa, pb] };
    checked_study_claim_obligation_conflicts(&parents, ClaimOperation::Contrast)
}

fn record(
    id: &str,
    scope: ObligationScope,
    kind: ObligationKind,
    status: AssumptionStatus,
    evidence: Option<&str>,
) -> ObligationRecord {
    let mut record =
        ObligationRecord::new(id, scope, AssumptionSource::UserDeclared, kind, status, "premise");
    record.evidence = evidence.map(Arc::from);
    record
}

fn open(id: &str) -> ObligationRecord {
    record(
        id,
        ObligationScope::Program,
        ObligationKind::CheckNotRun,
        AssumptionStatus::Declared,
        None,
    )
}

fn settled(id: &str, evidence: Option<&str>) -> ObligationRecord {
    record(
        id,
        ObligationScope::Program,
        ObligationKind::EmpiricalDiagnostic,
        AssumptionStatus::Supported,
        evidence,
    )
}

fn obligations(claim: &ClaimEnvelope) -> Vec<ObligationRecord> {
    claim.reasoning.assumptions.as_ref().expect("available assumption slot").obligations.to_vec()
}

fn with_obligations(mut claim: ClaimEnvelope, extra: Vec<ObligationRecord>) -> ClaimEnvelope {
    let mut all = obligations(&claim);
    all.extend(extra);
    claim.reasoning.assumptions = SlotAvailability::Available(AssumptionSlot::new(all));
    claim
}

fn composed_obligations(derived: &CheckedStudyClaim) -> Vec<ObligationRecord> {
    obligations(derived.claim())
}

fn named<'a>(records: &'a [ObligationRecord], id: &str) -> Vec<&'a ObligationRecord> {
    records.iter().filter(|record| &*record.id == id).collect()
}

#[test]
fn parents_with_one_assumption_slot_give_that_slot_unchanged() {
    let f = fixture();
    let derived = compose(&f, &f.c1, &f.c2, false).unwrap();
    assert_eq!(derived.claim().reasoning.assumptions, f.c1.reasoning.assumptions);
}

#[test]
fn a_premise_one_parent_leaves_open_stays_open_on_the_composed_claim_and_is_bound() {
    let f = fixture();
    let base = obligations(&f.c1);
    let with_premise = with_obligations(f.c1.clone(), vec![open("overlap_in_subgroup")]);
    let derived = compose(&f, &with_premise, &f.c2, false).unwrap();
    let kept = composed_obligations(&derived);
    // Every obligation both parents already held is kept as it was.
    for record in &base {
        assert!(kept.contains(record), "{} was dropped", record.id);
    }
    let premise = named(&kept, "overlap_in_subgroup");
    assert_eq!(premise.len(), 1);
    assert!(premise[0].is_unresolved(), "the premise was resolved by composing");
    let ObligationScope::Bound { .. } = premise[0].scope else {
        panic!("a premise only one parent states is bound to its own coordinate")
    };

    // The same premise stated by the other parent is bound to that parent's coordinate.
    let other = with_obligations(f.c2.clone(), vec![open("overlap_in_subgroup")]);
    let from_other = compose(&f, &f.c1, &other, false).unwrap();
    let from_other = composed_obligations(&from_other);
    let elsewhere = named(&from_other, "overlap_in_subgroup");
    assert_eq!(elsewhere.len(), 1);
    assert_ne!(elsewhere[0].scope, premise[0].scope);
}

#[test]
fn a_premise_both_parents_state_keeps_its_binding() {
    let f = fixture();
    let a = with_obligations(f.c1.clone(), vec![open("shared")]);
    let b = with_obligations(f.c2.clone(), vec![open("shared")]);
    let derived = compose(&f, &a, &b, false).unwrap();
    let kept = composed_obligations(&derived);
    let shared = named(&kept, "shared");
    assert_eq!(shared.len(), 1);
    assert_eq!(shared[0].scope, ObligationScope::Program);
}

#[test]
fn a_resolved_record_with_evidence_discharges_the_open_premise_and_both_are_kept() {
    let f = fixture();
    let a = with_obligations(f.c1.clone(), vec![open("positivity")]);
    let b = with_obligations(f.c2.clone(), vec![settled("positivity", Some("artifact:overlap"))]);
    let derived = compose(&f, &a, &b, false).unwrap();
    let kept = composed_obligations(&derived);
    let positivity = named(&kept, "positivity");
    assert_eq!(positivity.len(), 2);
    let resolved: Vec<_> = positivity.iter().filter(|r| !r.is_unresolved()).collect();
    assert_eq!(resolved.len(), 1);
    assert_eq!(resolved[0].evidence.as_deref(), Some("artifact:overlap"));
    // The open record stays as lineage under the same binding as the record that discharges it.
    let open_record = positivity.iter().find(|r| r.is_unresolved()).unwrap();
    assert_eq!(open_record.scope, resolved[0].scope);
}

#[test]
fn a_resolved_record_is_never_dropped_or_hidden_by_an_open_one() {
    let f = fixture();
    let a = with_obligations(f.c1.clone(), vec![settled("balance", None)]);
    let b = with_obligations(f.c2.clone(), vec![open("balance")]);
    let derived = compose(&f, &a, &b, false).unwrap();
    let kept = composed_obligations(&derived);
    let balance = named(&kept, "balance");
    assert!(balance.iter().any(|r| !r.is_unresolved()), "the resolved record was dropped");
    assert!(balance.iter().any(|r| r.is_unresolved()), "the open record was hidden");
}

#[test]
fn an_id_held_under_different_bindings_is_refused() {
    let f = fixture();
    let on_factor = record(
        "premise",
        ObligationScope::Factor,
        ObligationKind::CheckNotRun,
        AssumptionStatus::Declared,
        None,
    );
    let a = with_obligations(f.c1.clone(), vec![open("premise")]);
    let b = with_obligations(f.c2.clone(), vec![on_factor]);
    for swapped in [false, true] {
        let error = compose(&f, &a, &b, swapped).unwrap_err();
        assert_eq!(error, CheckedWorldPointError::ObligationConflict);
        assert!(
            error.to_string().starts_with(
                antecedent_core::reason_details::checked_claim_composition::OBLIGATION_CONFLICT
            ),
            "{error}"
        );
        assert_eq!(conflicts(&f, &a, &b, swapped), vec![Arc::<str>::from("premise")]);
    }
    let bound_at = |byte: u8| {
        record(
            "premise",
            ObligationScope::Bound {
                coordinate: ObligationCoordinate::derived(SemanticDigest::from_bytes([byte; 32])),
            },
            ObligationKind::CheckNotRun,
            AssumptionStatus::Declared,
            None,
        )
    };
    let a = with_obligations(f.c1.clone(), vec![bound_at(1)]);
    let b = with_obligations(f.c2.clone(), vec![bound_at(2)]);
    assert_eq!(compose(&f, &a, &b, false).unwrap_err(), CheckedWorldPointError::ObligationConflict);
    {
        // Bindings known only by digest disagree in the binding alone.
        let pa = PreparedClaimParent { prepared: &f.first, claim: &a, coefficient: 1.0 };
        let pb = PreparedClaimParent { prepared: &f.second, claim: &b, coefficient: -1.0 };
        let named =
            checked_study_claim_obligation_disagreements(&[pa, pb], ClaimOperation::Contrast);
        assert_eq!(named.len(), 1);
        assert_eq!(&*named[0].0, "premise");
        assert_eq!(named[0].1, vec![antecedent_contract::obligation::ObligationComponent::Binding]);
    }
    assert_eq!(conflicts(&f, &a, &b, false), vec![Arc::<str>::from("premise")]);
    // The same binding on both is the same obligation.
    let b = with_obligations(f.c2.clone(), vec![bound_at(1)]);
    assert!(conflicts(&f, &a, &b, false).is_empty());
    let derived = compose(&f, &a, &b, false).unwrap();
    assert_eq!(named(&composed_obligations(&derived), "premise").len(), 1);
}

#[test]
fn composing_in_either_order_gives_the_same_claim_and_obligations() {
    let f = fixture();
    let a = with_obligations(f.c1.clone(), vec![open("only_first"), open("both")]);
    let b = with_obligations(f.c2.clone(), vec![settled("both", Some("artifact:1"))]);
    let forward = compose(&f, &a, &b, false).unwrap();
    let backward = compose(&f, &a, &b, true).unwrap();
    assert_eq!(forward.claim().reasoning.assumptions, backward.claim().reasoning.assumptions);
    assert_eq!(forward.claim().claim_id, backward.claim().claim_id);
}

#[test]
fn a_parent_whose_assumptions_cannot_be_read_contributes_an_open_obligation() {
    let f = fixture();
    let mut unreadable = f.c1.clone();
    unreadable.reasoning.assumptions = SlotAvailability::unavailable("fixture");
    let derived = compose(&f, &unreadable, &f.c2, false).unwrap();
    let kept = composed_obligations(&derived);
    let standing_in: Vec<_> = kept
        .iter()
        .filter(|r| r.id.starts_with("composition_parent_assumptions_unavailable:"))
        .collect();
    assert_eq!(standing_in.len(), 1);
    assert!(standing_in[0].is_unresolved());
    assert!(standing_in[0].id.ends_with(&unreadable.claim_id.to_hex()));
    // The readable parent's obligations are not lost with it.
    for record in obligations(&f.c2) {
        assert!(kept.iter().any(|k| k.id == record.id), "{} was dropped", record.id);
    }
}

#[test]
fn a_bound_obligation_reads_back_from_its_host_record_with_its_coordinate() {
    let f = fixture();
    let with_premise = with_obligations(f.c1.clone(), vec![open("overlap_in_subgroup")]);
    let derived = compose(&f, &with_premise, &f.c2, false).unwrap();
    let kept = composed_obligations(&derived);
    let premise = named(&kept, "overlap_in_subgroup")[0].clone();
    let hosted = antecedent::host::unmet_obligation_records(std::slice::from_ref(&premise));
    let text = hosted[0]["scope"].as_str().unwrap();
    assert_eq!(text, "bound");
    let stored = &hosted[0]["coordinate"];
    let wire: antecedent_io_core::contract_wire::CoordinateWire =
        serde_json::from_value(stored.clone()).unwrap();
    assert_eq!(obligation_scope_from_parts(text, wire.to_coordinate()), Some(premise.scope));
    // A scope that never carried a payload keeps the name and bytes it always had.
    let program = antecedent::host::unmet_obligation_records(&[open("plain")]);
    assert_eq!(program[0]["scope"], "program");
    assert!(program[0].get("coordinate").is_none());
}
