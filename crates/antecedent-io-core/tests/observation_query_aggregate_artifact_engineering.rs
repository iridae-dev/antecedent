//! Artifact round trip, replay and compatibility of the aggregate and interval observation query.
//!
//! Model: independent `x1..x4` with means (0, 1, 2, 3) and variances (1, 1, 4, 4); evidence
//! `S = x1 + x2 + x3 + x4 = 10` (`E S = 6`, `Var S = 10`) gives the conditional mean of `x1`
//! `0 + 1 / 10 * 4 = 0.4` and of `x4` `3 + 4 / 10 * 4 = 4.6`, and the conditional variance of
//! `x1` `1 - 1 / 10 = 0.9`.

use antecedent_contract::InferenceBasis;
use antecedent_core::ExecutionContext;
use antecedent_io_core::observation_query_artifact::{
    AggregateEvidenceWire, AggregateRowWire, ConditionalLawWire, ConditioningDrawsWire,
    OBSERVATION_QUERY_AGGREGATE_FEATURE, OBSERVATION_QUERY_AGGREGATE_VERSION,
};
use antecedent_io_core::{
    OBSERVATION_QUERY_GENERAL_ARTIFACT_VERSION, ObservationQueryArtifactError,
    ObservationQueryArtifactWire, ObservationQueryWire, ObservationResultWire,
    observation_query_identity,
};
use antecedent_model::compose::{
    ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor, MechanismForm,
    MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn lg(var: &str, intercept: f64, sigma: f64) -> MechanismDescriptor {
    MechanismDescriptor {
        variable: var.into(),
        form: MechanismForm::LinearGaussian { intercept, sigma, coefficients: Vec::new() },
        parents: Vec::<ParentBinding>::new(),
        conditioning_set: Vec::new(),
        output_units: "u".into(),
        output_transform: "identity".into(),
        output_support: Domain::Real,
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Fitted,
            artifact_id: format!("fit:{var}"),
            evidence_id: format!("data:{var}"),
        },
        latents: Vec::new(),
        uncertainty: None,
    }
}

fn spec() -> ComposedModelSpec {
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms: vec![
            lg("x1", 0.0, 1.0),
            lg("x2", 1.0, 1.0),
            lg("x3", 2.0, 2.0),
            lg("x4", 3.0, 2.0),
        ],
        edges: Vec::new(),
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: true,
    }
}

fn sum_row() -> AggregateRowWire {
    AggregateRowWire {
        name: "S".into(),
        terms: ["x1", "x2", "x3", "x4"]
            .iter()
            .map(|v| ((*v).to_owned(), 1.0_f64.to_bits()))
            .collect(),
    }
}

fn aggregate_query(
    evidence: AggregateEvidenceWire,
    sampling: Option<ConditioningDrawsWire>,
) -> ObservationQueryWire {
    ObservationQueryWire::GaussianAggregateOutcome {
        outcome: "x1".into(),
        interventions: Vec::new(),
        observed: Vec::new(),
        aggregates: vec![evidence],
        sampling,
    }
}

fn exact_sum(value: f64) -> AggregateEvidenceWire {
    AggregateEvidenceWire::Value {
        row: sum_row(),
        value_bits: value.to_bits(),
        noise_variance_bits: None,
    }
}

fn interval_sum(lower: f64) -> AggregateEvidenceWire {
    AggregateEvidenceWire::Interval {
        row: sum_row(),
        lower_bits: lower.to_bits(),
        upper_bits: 100.0_f64.to_bits(),
    }
}

fn seal(query: ObservationQueryWire) -> ObservationQueryArtifactWire {
    ObservationQueryArtifactWire::seal(Some(&spec()), query, InferenceBasis::DeclaredModel, &ctx())
        .expect("seals")
}

fn reseal(wire: &mut ObservationQueryArtifactWire) {
    wire.identity =
        observation_query_identity(wire.premises.as_ref(), &wire.query, &wire.inference_basis)
            .unwrap();
}

#[test]
fn an_exact_aggregate_value_round_trips_and_replays_to_the_closed_form_law() {
    let wire = seal(aggregate_query(exact_sum(10.0), None));
    assert_eq!(wire.version, OBSERVATION_QUERY_AGGREGATE_VERSION);
    assert_eq!(wire.required_features, [OBSERVATION_QUERY_AGGREGATE_FEATURE]);
    let ObservationResultWire::ConditionalLaw { variables, law, exact, .. } = &wire.result else {
        panic!("a conditional law")
    };
    assert_eq!(variables, &["x1", "x2", "x3", "x4"]);
    assert_eq!(exact.expect("exact step").rank, 1);
    let ConditionalLawWire::Gaussian { mean_bits, covariance_bits } = law else {
        panic!("a Gaussian law")
    };
    let value = |bits: u64| f64::from_bits(bits);
    assert!((value(mean_bits[0]) - 0.4).abs() < 1e-12);
    assert!((value(mean_bits[3]) - 4.6).abs() < 1e-12);
    assert!((value(covariance_bits[0]) - 0.9).abs() < 1e-12);

    let bytes = wire.export().unwrap();
    let decoded = ObservationQueryArtifactWire::decode_in(&bytes, &ctx()).unwrap();
    assert_eq!(decoded, wire);
    let consumed = decoded.consume(Some(&wire.identity), &ctx()).unwrap();
    assert_eq!(consumed.result, wire.result);
    // Re-encoding the decoded artifact reproduces the bytes.
    assert_eq!(decoded.export().unwrap(), bytes);
}

#[test]
fn interval_evidence_is_replayable_and_resealed_edits_change_the_result() {
    let query =
        aggregate_query(interval_sum(6.0), Some(ConditioningDrawsWire { draws: 400, seed: 5 }));
    let wire = seal(query);
    let ObservationResultWire::ConditionalLaw { law, .. } = &wire.result else { panic!("law") };
    assert!(matches!(law, ConditionalLawWire::Draws { draws: 400, .. }));
    let bytes = wire.export().unwrap();
    let decoded = ObservationQueryArtifactWire::decode_in(&bytes, &ctx()).unwrap();
    assert_eq!(decoded.consume(None, &ctx()).unwrap().result, wire.result);

    let mut edited = wire.clone();
    edited.query =
        aggregate_query(interval_sum(7.0), Some(ConditioningDrawsWire { draws: 400, seed: 5 }));
    reseal(&mut edited);
    assert_eq!(
        edited.consume(None, &ctx()).unwrap_err(),
        ObservationQueryArtifactError::ResultMismatch
    );
}

#[test]
fn a_stored_law_with_the_wrong_shape_is_refused_before_it_is_used() {
    let mut wire = seal(aggregate_query(exact_sum(10.0), None));
    if let ObservationResultWire::ConditionalLaw {
        law: ConditionalLawWire::Gaussian { mean_bits, .. },
        ..
    } = &mut wire.result
    {
        mean_bits.push(0);
    }
    let bytes = wire.export().unwrap();
    assert!(matches!(
        ObservationQueryArtifactWire::decode_in(&bytes, &ctx()),
        Err(ObservationQueryArtifactError::Malformed(_))
    ));
}

#[test]
fn bytes_over_the_context_ceiling_are_refused_before_they_are_read() {
    let wire = seal(aggregate_query(exact_sum(10.0), None));
    let bytes = wire.export().unwrap();
    let small = ExecutionContext::for_tests(5).with_memory_limit(Some(16));
    assert!(matches!(
        ObservationQueryArtifactWire::decode_in(&bytes, &small),
        Err(ObservationQueryArtifactError::LimitsExceeded(_))
    ));
}

#[test]
fn a_foreign_version_or_feature_for_the_new_query_is_refused() {
    let wire = seal(aggregate_query(exact_sum(10.0), None));
    let mut downgraded = wire.clone();
    downgraded.version = OBSERVATION_QUERY_GENERAL_ARTIFACT_VERSION;
    assert!(matches!(
        downgraded.consume(None, &ctx()).unwrap_err(),
        ObservationQueryArtifactError::UnsupportedVersion { .. }
    ));
    let mut relabelled = wire;
    relabelled.required_features = vec!["observation_query_general_v1".to_owned()];
    assert!(matches!(
        relabelled.consume(None, &ctx()).unwrap_err(),
        ObservationQueryArtifactError::UnsupportedSemantics(_)
    ));
}

#[test]
fn an_old_format_gaussian_artifact_decodes_and_re_encodes_identically() {
    // A version-2 `GaussianOutcome` claim: conditioning x1 on x2 = 1 changes nothing for an
    // independent x1, so its mean is 0 and variance 1.
    let query = ObservationQueryWire::GaussianOutcome {
        outcome: "x1".into(),
        interventions: Vec::new(),
        observed: vec![("x2".into(), 1.0_f64.to_bits())],
    };
    let wire = seal(query);
    assert_eq!(wire.version, OBSERVATION_QUERY_GENERAL_ARTIFACT_VERSION);
    let bytes = wire.export().unwrap();
    // Both decoders accept it, and neither changes a byte.
    let plain = ObservationQueryArtifactWire::decode(&bytes).unwrap();
    let admitted = ObservationQueryArtifactWire::decode_in(&bytes, &ctx()).unwrap();
    assert_eq!(plain, admitted);
    assert_eq!(plain.export().unwrap(), bytes);
    assert_eq!(plain.consume(None, &ctx()).unwrap().result, wire.result);
}

#[test]
fn listing_order_of_terms_and_evidence_does_not_change_the_identity() {
    let forward = seal(aggregate_query(exact_sum(10.0), None));
    let mut reversed_row = sum_row();
    reversed_row.terms.reverse();
    let backward = seal(aggregate_query(
        AggregateEvidenceWire::Value {
            row: reversed_row,
            value_bits: 10.0_f64.to_bits(),
            noise_variance_bits: None,
        },
        None,
    ));
    assert_eq!(forward.identity, backward.identity);
    // The value is part of it.
    assert_ne!(forward.identity, seal(aggregate_query(exact_sum(11.0), None)).identity);
}

#[test]
fn the_sampling_declaration_is_part_of_the_query_identity() {
    let a = seal(aggregate_query(
        interval_sum(6.0),
        Some(ConditioningDrawsWire { draws: 100, seed: 1 }),
    ));
    let b = seal(aggregate_query(
        interval_sum(6.0),
        Some(ConditioningDrawsWire { draws: 200, seed: 1 }),
    ));
    // The claim identity covers the draws it was computed from; the law identity inside does not.
    assert_ne!(a.identity, b.identity);
    let law_identity = |wire: &ObservationQueryArtifactWire| match &wire.result {
        ObservationResultWire::ConditionalLaw { law_identity, .. } => law_identity.clone(),
        _ => panic!("law"),
    };
    assert_eq!(law_identity(&a), law_identity(&b));
}

#[test]
fn refusals_carry_registered_details() {
    // Interval evidence without draws.
    let missing = ObservationQueryArtifactWire::seal(
        Some(&spec()),
        aggregate_query(interval_sum(6.0), None),
        InferenceBasis::DeclaredModel,
        &ctx(),
    );
    assert!(matches!(missing, Err(ObservationQueryArtifactError::Refused { .. })));
    // An unknown variable inside an aggregate.
    let mut row = sum_row();
    row.terms.push(("nope".into(), 1.0_f64.to_bits()));
    let unknown = ObservationQueryArtifactWire::seal(
        Some(&spec()),
        aggregate_query(
            AggregateEvidenceWire::Value {
                row,
                value_bits: 1.0_f64.to_bits(),
                noise_variance_bits: None,
            },
            None,
        ),
        InferenceBasis::DeclaredModel,
        &ctx(),
    );
    assert!(matches!(unknown, Err(ObservationQueryArtifactError::Refused { .. })));
    // Replay observes cancellation.
    let wire = seal(aggregate_query(exact_sum(10.0), None));
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    assert_eq!(
        wire.consume(None, &cancelled).unwrap_err(),
        ObservationQueryArtifactError::Cancelled
    );
}
