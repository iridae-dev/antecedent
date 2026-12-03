//! Checked claim synthesis uses actual prepared-study envelopes and identity domains.
#![allow(clippy::float_cmp, reason = "fixture values and categorical codes are compared exactly")]

use antecedent::analysis::PreparedStudy;
use antecedent::analysis::checked_claim_composition::{
    PreparedClaimParent, compose_checked_study_claims,
};
use antecedent::planner::lowered::ProblemTarget;
use antecedent::{Dag, DenseNodeId, RefuteSuite, Study};
use antecedent_contract::{CheckedWorldPointLimits, ClaimEnvelope, ClaimOperation, DomainStatus};
use antecedent_core::{
    AverageEffectQuery, CausalQuery, ExecutionContext, Intervention, InterventionContrast,
    InterventionWorld, ScientificTarget, ScientificWorldId, TargetForm, Value, VariableId,
    WorldCollection,
};
use antecedent_data::TabularData;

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
    // A continuous dose with observed 0, 1 and 2 supports both declared linear
    // contrasts over the same complete-case population.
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

fn combined(
    first: &ScientificTarget,
    second: &ScientificTarget,
    weights: [f64; 2],
) -> ScientificTarget {
    let TargetForm::Contrast(a) = first.form() else { panic!("first ATE") };
    let TargetForm::Contrast(b) = second.form() else { panic!("second ATE") };
    let world = |c: &InterventionContrast, coefficient: f64| {
        let term = c.terms().into_iter().find(|t| t.coefficient == coefficient).unwrap();
        c.worlds().get(term.world).unwrap().clone()
    };
    let raw = [
        (world(a, -1.0), -(weights[0] + weights[1])),
        (world(a, 1.0), weights[0]),
        (world(b, 1.0), weights[1]),
    ];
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

fn claim(study: &PreparedStudy, data: &TabularData, ctx: &ExecutionContext) -> ClaimEnvelope {
    let result = study.estimate(data, ctx).unwrap();
    result.claim(&study.contract_for_result(&result).unwrap(), ctx).unwrap()
}

#[test]
fn prepared_claims_synthesize_checked_contrast_and_weighted_aggregate() {
    antecedent::evidence_unit!("capability", "propagation_chain.checked_study_claim_composition");
    let execution = ExecutionContext::for_tests(17);
    let data = data();
    let first = prepare(&data, 1.0, &execution);
    let second = prepare(&data, 2.0, &execution);
    let c1 = claim(&first, &data, &execution);
    let c2 = claim(&second, &data, &execution);
    // The facade must prove this link; these are genuinely different identity domains.
    assert_ne!(c1.identities.target, target(&first).identity());
    assert_ne!(c2.identities.target, target(&second).identity());
    assert!(c1.outcome_units.is_none() && c2.outcome_units.is_none());
    assert_eq!(c1.domains.identification, DomainStatus::Identified);
    assert_eq!(c2.domains.identification, DomainStatus::Identified);
    let original_ids = [c1.claim_id, c2.claim_id];
    let composition = ExecutionContext::for_tests(99);
    for (weights, operation) in
        [([1.0, -1.0], ClaimOperation::Contrast), ([0.25, 0.75], ClaimOperation::Aggregate)]
    {
        let output = combined(target(&first), target(&second), weights);
        let parents = [
            PreparedClaimParent { prepared: &first, claim: &c1, coefficient: weights[0] },
            PreparedClaimParent { prepared: &second, claim: &c2, coefficient: weights[1] },
        ];
        let derived =
            compose_checked_study_claims(&output, &parents, operation, &limits(), &composition)
                .unwrap();
        let expected = weights[0] * c1.value.unwrap() + weights[1] * c2.value.unwrap();
        assert!((derived.claim().value.unwrap() - expected).abs() < 1e-12);
        assert!(
            derived.parents().contains(&original_ids[0])
                && derived.parents().contains(&original_ids[1])
        );
        assert!(derived.claim().identities.program.is_none());
        assert!(derived.claim().identities.identification_product.is_none());
        assert!(derived.claim().execution.is_none());
        assert_eq!(derived.claim().domains.identification, DomainStatus::Unknown);
        assert_eq!(derived.claim().calibration, antecedent_contract::CalibrationView::default());
        assert!(derived.provenance().validate().unwrap().is_empty());
        assert_eq!(derived.receipt().output, Some(derived.claim().claim_id));
        assert!(derived.receipt().unavailable_operations.iter().any(|s| &**s == "portable_export"));
        let same = compose_checked_study_claims(
            &output,
            &[parents[1], parents[0]],
            operation,
            &limits(),
            &ExecutionContext::for_tests(100),
        )
        .unwrap();
        assert_eq!(derived.proof_identity(), same.proof_identity());
        assert_eq!(derived.claim().claim_id, same.claim().claim_id);
    }
    assert_eq!([c1.claim_id, c2.claim_id], original_ids);
}
