//! Engineering tests of the surface `patient_surrogate.rs` covers. `patient_surrogate.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::float_cmp, reason = "fixtures intentionally pin exact replay and declared values")]

use antecedent::Study;
use antecedent::analysis::composition::{self, BundleBuilder, SuppliedSources};
use antecedent::analysis::kernel_programs::patient_surrogate::{
    ObservedSurrogatePatient, PatientSurrogateDesign, PatientSurrogateError as E,
    PatientSurrogateEvidence as Input, PatientSurrogateProgramError as P, PatientSurrogateReading,
    PatientSurrogateRequest, PrincipalSurrogateError, SurrogateThresholdReading,
    consume_patient_surrogate,
};
use antecedent_core::ExecutionContext;

fn design() -> PatientSurrogateDesign {
    PatientSurrogateDesign {
        trial_id: "trial-001".into(),
        population: "adults".into(),
        surrogate: "early".into(),
        outcome: "terminal_benefit".into(),
        surrogate_visit: 1,
        outcome_visit: 4,
        control: "usual-care".into(),
        treatment: "active".into(),
        consistency_and_no_interference: true,
        randomized_exchangeability: true,
        complete_joint_follow_up: true,
        monotone_surrogate: true,
    }
}

fn law(control_cells: [u32; 4], treatment_cells: [u32; 4]) -> PatientSurrogateRequest {
    PatientSurrogateRequest {
        design: design(),
        evidence: Input::PopulationJointLaw {
            evidence_id: "joint-population-law".into(),
            control_cells,
            treatment_cells,
        },
    }
}

#[test]
fn retained_patient_artifact_binds_bytes_before_program_and_result() {
    use antecedent::analysis::kernel_programs::patient_surrogate::StoredPatientSurrogate;
    use antecedent_io::{IoError, RetainedArtifactIdentity};

    let ctx = ExecutionContext::for_tests(16);
    let plan = Study::compile_patient_surrogate(law([3, 0, 1, 0], [0, 0, 1, 3]), &ctx).unwrap();
    let program = plan.lowered().identity();
    let (bytes, result) = plan.export_with_identity("baseline", &ctx).unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let decoded = StoredPatientSurrogate::decode_expecting(&bytes, &retained).unwrap();
    assert_eq!(decoded.program, program);
    let stored =
        StoredPatientSurrogate::open_expecting(&bytes, program, result, &retained).unwrap();
    stored.verify(program, &plan.execute(&ctx).unwrap()).unwrap();

    let (relabeled, same_result) = plan.export_with_identity("follow-up", &ctx).unwrap();
    assert_eq!(same_result, result);
    assert_ne!(bytes, relabeled);
    StoredPatientSurrogate::open(&relabeled, program, result).unwrap();
    for candidate in [relabeled.as_slice(), b"invalid container".as_slice()] {
        for read in [
            StoredPatientSurrogate::decode_expecting(candidate, &retained),
            StoredPatientSurrogate::open_expecting(candidate, program, result, &retained),
        ] {
            assert!(matches!(
                read,
                Err(E::Artifact(IoError::Refused { code: "external_binding_mismatch", .. }))
            ));
        }
    }
    assert!(matches!(
        StoredPatientSurrogate::open_expecting(&bytes, program, program, &retained),
        Err(E::ReplayMismatch)
    ));
}

#[test]
fn threshold_decision_consumes_exact_bounds_and_replays_under_both_identities() {
    let ctx = ExecutionContext::for_tests(16);
    let input = law([3, 0, 1, 0], [0, 0, 1, 3]);
    let plan = Study::compile_patient_surrogate(input, &ctx).unwrap();
    let expected_program = plan.lowered().identity();
    let original = plan.execute(&ctx).unwrap();
    let bytes = plan.export("patient-surrogate", &ctx).unwrap();
    let replayed =
        consume_patient_surrogate(&bytes, expected_program, original.identity(), &ctx).unwrap();
    let bounds = replayed.bounds();
    assert_eq!(
        (bounds.lower_numerator, bounds.upper_numerator, bounds.improver_numerator),
        (8, 12, 12)
    );
    let tied = replayed.decide(2, 3).unwrap();
    assert_eq!(tied.reading, SurrogateThresholdReading::AllAtOrAbove);
    assert_eq!(tied.source, original.identity());
    assert_eq!(replayed.decide(4, 5).unwrap().reading, SurrogateThresholdReading::Ambiguous);
    assert_eq!(replayed.identified_set_source().unwrap().claim_identity, original.identity());

    let mut builder = BundleBuilder::new();
    builder.add_detected_artifact(Some("surrogate"), &bytes).unwrap();
    let graph = builder.build().unwrap();
    let graph_bytes = composition::export_bundle(&graph, "surrogate-graph").unwrap();
    let consumed =
        composition::consume(&graph_bytes, graph.identity(), &SuppliedSources::default()).unwrap();
    consumed.require_verified().unwrap();
    assert_eq!(consumed.value("surrogate", "lower"), Some(2.0 / 3.0));
    assert_eq!(consumed.value("surrogate", "upper"), Some(1.0));

    let alternate =
        Study::compile_patient_surrogate(law([1, 2, 1, 0], [1, 0, 1, 2]), &ctx).unwrap();
    let other = alternate.export("replacement", &ctx).unwrap();
    assert!(matches!(
        consume_patient_surrogate(&other, expected_program, original.identity(), &ctx),
        Err(P::Scientific(E::ReplayMismatch))
    ));
    assert_eq!(
        alternate.execute(&ctx).unwrap().decide(3, 4).unwrap().reading,
        SurrogateThresholdReading::AllBelow
    );
}

#[test]
fn empirical_joint_counts_cannot_license_a_population_point_or_decision() {
    let ctx = ExecutionContext::for_tests(16);
    let mut sample = law([0, 4, 0, 0], [0, 0, 0, 4]);
    let point =
        Study::compile_patient_surrogate(sample.clone(), &ctx).unwrap().execute(&ctx).unwrap();
    assert_eq!(point.point().unwrap(), 0.0);
    sample.evidence = Input::CompletePatientSample {
        patients: vec![
            ObservedSurrogatePatient {
                id: "reference".into(),
                treated: false,
                surrogate: false,
                outcome: true,
            },
            ObservedSurrogatePatient {
                id: "active".into(),
                treated: true,
                surrogate: true,
                outcome: true,
            },
        ],
    };
    let sample = Study::compile_patient_surrogate(sample, &ctx).unwrap().execute(&ctx).unwrap();
    assert_eq!(sample.bounds().endpoints(), [0.0, 0.0]);
    assert_eq!(sample.reading(), PatientSurrogateReading::EmpiricalPlugin);
    assert!(matches!(sample.point(), Err(E::DecisionReading)));
    assert!(matches!(sample.decide(0, 1), Err(E::DecisionReading)));

    let empty = Study::compile_patient_surrogate(law([2, 0, 2, 0], [0, 2, 0, 2]), &ctx).unwrap();
    assert!(matches!(
        empty.execute(&ctx),
        Err(P::Scientific(E::Identification(PrincipalSurrogateError::EmptyImproverStratum)))
    ));
    let mut incomplete = law([0, 4, 0, 0], [0, 0, 0, 4]);
    incomplete.design.complete_joint_follow_up = false;
    assert!(matches!(
        Study::compile_patient_surrogate(incomplete, &ctx),
        Err(P::Scientific(E::Declaration(_)))
    ));
}

