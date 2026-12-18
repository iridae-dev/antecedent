//! Known-truth assays for the joint-law products that rearrange aligned draws.
//!
//! Two world branches of one retained cyclic family share their recovered posterior draws.
//! Each assay builds that fixture through the public facade, publishes a joint law, and
//! scores every published cell against the branches' own draws, which are the hand value:
//! the columns of an aligned joint law are the inputs' columns, row for row.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::Study;
use antecedent::analysis::cyclic::ExecutedCyclicFamily;
use antecedent::analysis::cyclic_evidence::{
    CyclicEvidence, CyclicEvidenceSchema, CyclicEvidenceSelector,
};
use antecedent::analysis::preference_decision::joint_law_of_in;
use antecedent_core::ExecutionContext;
use antecedent_io::cyclic_family_artifact::{
    CoefficientPriorWire, CyclicFamilyRequest, CyclicInterventionWire, CyclicWorldWire,
    DisturbancePriorWire, RecoveryInferenceWire, RecoveryPriorWire,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const DRAWS: usize = 8;

fn score(unit: &str, test: &'static str, product: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: values.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn request(seed: u64) -> CyclicFamilyRequest {
    let path = std::path::Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("../../assurance/verification/cyclic/recovered-asymptotic-normal/request.json");
    let mut request: CyclicFamilyRequest =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture request"))
            .expect("fixture request parses");
    let CyclicFamilyRequest::ExperimentalRecovery { inference, .. } = &mut request else {
        panic!("experimental recovery fixture")
    };
    *inference = RecoveryInferenceWire::Posterior {
        prior: RecoveryPriorWire {
            coefficients: CoefficientPriorWire::Flat,
            disturbance: DisturbancePriorWire::Known { variances: vec![1.0, 1.0] },
        },
        draws: DRAWS,
        burn_in: 0,
        seed,
    };
    request
}

fn schema(id: &str) -> CyclicEvidenceSchema {
    CyclicEvidenceSchema {
        id: id.into(),
        population: "original population".into(),
        variables: vec![("A".into(), "meter".into()), ("B".into(), "meter".into())],
    }
}

fn selector() -> Vec<CyclicEvidenceSelector> {
    vec![CyclicEvidenceSelector::Response { world: 0, noise_row: 0, variable: 1 }]
}

fn branch(
    source: &ExecutedCyclicFamily,
    level: f64,
    ctx: &ExecutionContext,
) -> ExecutedCyclicFamily {
    source
        .prepare_recovered_worlds(
            vec![CyclicWorldWire {
                world: 47,
                interventions: vec![CyclicInterventionWire::Set { variable: 0, value: level }],
                initial_states: vec![],
            }],
            1,
            ctx,
        )
        .unwrap()
        .execute_retained(ctx)
        .unwrap()
}

/// Two world branches (`do(A = 3)` and `do(A = 4)`) of one retained cyclic family.
fn branches(ctx: &ExecutionContext) -> (CyclicEvidence, CyclicEvidence) {
    let source =
        Study::prepare_cyclic_family(&request(19), ctx).unwrap().execute_retained(ctx).unwrap();
    let left = branch(&source, 3.0, ctx).evidence(schema("A3"), selector(), ctx).unwrap();
    let right = branch(&source, 4.0, ctx).evidence(schema("A4"), selector(), ctx).unwrap();
    (left, right)
}

fn own_draws(evidence: &CyclicEvidence) -> Vec<f64> {
    evidence.columns()[0].samples.iter().map(|draw| draw.expect("every draw is defined")).collect()
}

#[doc = "antecedent-measurement-group 2458 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.cyclic_evidence_joint_law cyclic.cyclic_family.values.1 cov.cyclic_family.not_applicable.frequentist.none.l95.aligned_cyclic_branches_publish_their_own_draws_row_for_row.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn aligned_cyclic_branches_publish_their_own_draws_row_for_row() {
    let ctx = ExecutionContext::for_tests(19);
    let (left, right) = branches(&ctx);
    let (want_left, want_right) = (own_draws(&left), own_draws(&right));
    let joint = left.joint_law_with_in(&[&right], Some("aligned"), &ctx).unwrap();
    assert_eq!(joint.shape(), [DRAWS, 2]);
    // The recovery weights ride along exactly as the branch's own exact masses.
    let weights = joint.metadata().weights.as_ref().expect("recovery weights are carried");
    let masses = left.columns()[0].mass_bounds.as_ref().expect("recovery masses");
    assert_eq!(weights.len(), masses.len());
    for (weight, mass) in weights.iter().zip(masses) {
        assert_eq!(weight.to_bits(), mass.lower.to_bits());
    }
    let mut expected = Vec::new();
    for row in 0..DRAWS {
        expected.push(want_left[row]);
        expected.push(want_right[row]);
    }
    antecedent_test_support::assert_all_bits_eq(joint.draws(), expected.as_slice());
    let mut values = joint.draws().to_vec();
    values.extend(expected);
    score(
        "propagation_chain.cyclic_evidence_joint_law",
        "aligned_cyclic_branches_publish_their_own_draws_row_for_row",
        "cyclic.cyclic_family.values.1",
        "cyclic_family",
        &values,
    );
}

#[doc = "antecedent-measurement-group 2459 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.joint_law_row_pairing joint_law.ledger_overlap_and_row_pairing.values.1 cov.row_pairing.not_applicable.frequentist.none.l95.aligned_laws_pair_as_columns_side_by_side.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn aligned_laws_pair_as_columns_side_by_side() {
    let ctx = ExecutionContext::for_tests(19);
    let (left, right) = branches(&ctx);
    let (want_left, want_right) = (own_draws(&left), own_draws(&right));
    // Each branch's own law carries the shared recovery alignment, so the rule pairs them.
    let first = left.joint_law().unwrap();
    let second = right.joint_law().unwrap();
    let joint =
        joint_law_of_in(&[&first, &second], &antecedent_core::ExecutionContext::for_tests(0))
            .unwrap();
    assert_eq!(joint.shape(), [DRAWS, 2]);
    let mut expected = Vec::new();
    for row in 0..DRAWS {
        expected.push(want_left[row]);
        expected.push(want_right[row]);
    }
    antecedent_test_support::assert_all_bits_eq(joint.draws(), expected.as_slice());
    let mut values = joint.draws().to_vec();
    values.extend(expected);
    score(
        "propagation_chain.joint_law_row_pairing",
        "aligned_laws_pair_as_columns_side_by_side",
        "joint_law.ledger_overlap_and_row_pairing.values.1",
        "row_pairing",
        &values,
    );
}
