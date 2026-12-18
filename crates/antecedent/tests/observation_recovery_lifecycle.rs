//! Prepared lifecycle, export and independent consumption of exact
//! binary observation recovery, with the artifact mutation set.

#[path = "../../antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use std::sync::Arc;

use antecedent::{
    ObservationRecoveryResult, PreparedObservationRecovery, StudyBuilder,
    consume_observation_recovery_artifact,
};
use antecedent_core::{ExecutionContext, Value};
use antecedent_expr::{Assignment, ExactDiscreteLaw, ExactEvaluationLimits, LawTolerance};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{
    RecoveredEffectQuery, RecoveryDecision, RecoveryDetail, RecoveryLimits,
    decide_observation_recovery,
};
use antecedent_io::recovery_artifact::{
    RecoveryArtifactError, RecoveryArtifactWire, RecoveryConsumeLimits,
};
use recovery_scm::{MModel, POPULATION, SNAPSHOT, v};

const EDGES: [(u32, u32); 3] = [(2, 0), (2, 1), (0, 1)];

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn model() -> MModel {
    // Treatment X0, outcome X1, confounder O; R0 <- O, R1 <- X0.
    MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 17).unwrap()
}

fn effect(model: &MModel) -> RecoveredEffectQuery {
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(v(n))).unwrap();
    }
    for (a, b) in EDGES {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    RecoveredEffectQuery { graph, outcomes: Arc::from([v(1)]), treatments: Arc::from([v(0)]) }
}

fn requests() -> Vec<Assignment> {
    [0.0, 1.0].iter().map(|x| Assignment::from_pairs([(v(0), Value::f64(*x))])).collect()
}

fn prepare(model: &MModel) -> PreparedObservationRecovery {
    StudyBuilder::observation_recovery(
        model.graph.clone(),
        &model.query(),
        model.catalog(),
        Some(effect(model)),
        RecoveryLimits::default(),
        antecedent::RecoveryEvaluation {
            observed: model.observed_law(),
            requests: requests(),
            limits: ExactEvaluationLimits::default(),
        },
        &ctx(),
    )
    .unwrap()
}

fn names(model: &MModel) -> Vec<String> {
    (0..model.nodes()).map(|n| format!("n{n}")).collect()
}

fn exported(model: &MModel) -> (Vec<u8>, ObservationRecoveryResult) {
    let prepared = prepare(model);
    let result = prepared.estimate(&ctx()).unwrap();
    (result.export_named(&prepared, &names(model)).unwrap(), result)
}

fn p_one(point: &antecedent_expr::ExactDistribution) -> f64 {
    point.probabilities[point.atoms.iter().position(|a| a[0].as_f64() == Some(1.0)).unwrap()]
}

#[test]
fn estimate_runs_the_retained_derivation_after_builder_disposal() {
    let model = model();
    let builder = prepare(&model);
    let prepared = builder.clone();
    drop(builder);
    let result = prepared.estimate(&ctx()).unwrap();
    assert!(
        result
            .recovered()
            .law()
            .probabilities()
            .iter()
            .zip(model.truth())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    for (point, level) in result.effects().iter().zip([0usize, 1]) {
        assert!((p_one(point) - model.interventional(1, 0, level)).abs() < 1e-12);
    }
    // The retained derivation is the plan: recovery formula plus downstream effect.
    let plan = prepared.derivation();
    assert_eq!(plan.record().factors.len(), 2);
    assert!(plan.effect().is_some());
    assert_eq!(prepared.requests().len(), 2);
}

/// A surface that already holds a decision prepares from it without deciding
/// again, and only with the inputs the derivation was decided on.
#[test]
fn preparing_from_a_decided_derivation_never_decides_again_and_checks_its_inputs() {
    let model = model();
    let effect_query = effect(&model);
    let RecoveryDecision::Recovered(derivation) = decide_observation_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        Some(&effect_query),
        RecoveryLimits::default(),
        &ctx(),
    )
    .unwrap() else {
        panic!("recoverable");
    };
    let prepare = |graph: Admg, catalog, effect, requests: Vec<Assignment>| {
        PreparedObservationRecovery::from_derivation(
            graph,
            catalog,
            effect,
            (*derivation).clone(),
            antecedent::RecoveryEvaluation {
                observed: model.observed_law(),
                requests,
                limits: ExactEvaluationLimits::default(),
            },
            &ctx(),
        )
    };
    let prepared =
        prepare(model.graph.clone(), model.catalog(), Some(effect_query.clone()), requests())
            .unwrap();
    // The retained derivation is the decided one, and the result equals the
    // deciding constructor's bit for bit.
    assert_eq!(prepared.derivation().identity(), derivation.identity());
    let direct = self::prepare(&model).estimate(&ctx()).unwrap();
    let result = prepared.estimate(&ctx()).unwrap();
    let bits = |p: &[f64]| p.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(result.recovered().law().probabilities()),
        bits(direct.recovered().law().probabilities())
    );
    for (a, b) in result.effects().iter().zip(direct.effects()) {
        assert_eq!(bits(&a.probabilities), bits(&b.probabilities));
    }
    // Another m-graph (an extra edge), another catalog snapshot, a dropped or
    // different effect query, or requests without an effect: refused, each with
    // the derivation's own reason, never prepared.
    let mut other_graph = model.graph.clone();
    other_graph.insert_directed(DenseNodeId::from_raw(2), DenseNodeId::from_raw(4)).unwrap();
    let mut other_catalog = model.catalog();
    Arc::make_mut(&mut other_catalog.bindings)[0].snapshot_identity = Arc::from("snap-other");
    let other_effect = RecoveredEffectQuery {
        outcomes: Arc::from([v(0)]),
        treatments: Arc::from([v(1)]),
        ..effect_query.clone()
    };
    for (graph, catalog, effect) in [
        (other_graph, model.catalog(), Some(effect_query.clone())),
        (model.graph.clone(), other_catalog, Some(effect_query.clone())),
        (model.graph.clone(), model.catalog(), None),
        (model.graph.clone(), model.catalog(), Some(other_effect)),
    ] {
        let error = prepare(graph, catalog, effect, Vec::new()).unwrap_err();
        assert_eq!(error.reason_code(), Some("transport_not_certified"), "{error}");
        assert!(
            error
                .to_string()
                .contains(antecedent_core::reason_details::recovery::INVALID_DERIVATION),
            "{error}"
        );
    }
    let error = prepare(model.graph.clone(), model.catalog(), None, requests()).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
    assert!(
        error.to_string().contains(antecedent_core::reason_details::recovery::INVALID_QUERY),
        "{error}"
    );
}

#[test]
fn refresh_keeps_the_derivation_and_refuses_another_snapshot() {
    let model = model();
    let prepared = prepare(&model);
    let identity = prepared.derivation().identity();
    // A law of the same snapshot (another SCM of the same graph): the derivation is
    // kept, the point follows the new law.
    let other = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 18).unwrap();
    let refreshed = prepared.refresh(other.observed_law(), &ctx()).unwrap();
    assert_eq!(refreshed.derivation().identity(), identity);
    let result = refreshed.estimate(&ctx()).unwrap();
    assert!(
        result
            .recovered()
            .law()
            .probabilities()
            .iter()
            .zip(other.truth())
            .all(|(a, b)| (a - b).abs() < 1e-12)
    );
    // Another snapshot needs a new preparation.
    let law = other.observed_law();
    let moved = ExactDiscreteLaw::try_new(
        POPULATION,
        law.regime(),
        Vec::new(),
        law.axes().to_vec(),
        law.probabilities().to_vec(),
        "snap-moved",
        LawTolerance::default(),
    )
    .unwrap();
    let error = prepared.refresh(moved, &ctx()).unwrap_err();
    assert_eq!(error.reason_code(), Some("invalid_argument"));
    assert!(
        error.to_string().contains(antecedent_core::reason_details::recovery::INVALID_OBSERVED_LAW),
        "{error}"
    );
    let _ = SNAPSHOT;
}

#[test]
fn a_nonrecoverable_decision_refuses_preparation_with_its_witness_code() {
    let censored = MModel::new(2, 1, &EDGES, &[vec![2], vec![1]], 17).unwrap();
    let error = StudyBuilder::observation_recovery(
        censored.graph.clone(),
        &censored.query(),
        censored.catalog(),
        None,
        RecoveryLimits::default(),
        antecedent::RecoveryEvaluation {
            observed: censored.observed_law(),
            requests: Vec::new(),
            limits: ExactEvaluationLimits::default(),
        },
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(error.reason_code(), Some("transport_proven_non_transportable"));
    assert!(
        error
            .to_string()
            .contains(antecedent_core::reason_details::recovery::NONRECOVERABLE_WITNESS)
    );
}

#[test]
fn exported_point_is_recomputed_by_an_independent_consumer() {
    let model = model();
    let (bytes, live) = exported(&model);
    let consumed =
        consume_observation_recovery_artifact(&bytes, RecoveryConsumeLimits::default(), &ctx())
            .unwrap();
    let bits = |p: &[f64]| p.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(consumed.recovered().law().probabilities()),
        bits(live.recovered().law().probabilities())
    );
    for (a, b) in consumed.effects().iter().zip(live.effects()) {
        assert_eq!(bits(&a.probabilities), bits(&b.probabilities));
    }
    assert_eq!(consumed.recovered().descriptor(), live.recovered().descriptor());
}

#[test]
fn the_io_consumer_replays_under_the_stored_limits() {
    let model = model();
    let (bytes, _) = exported(&model);
    let consumed =
        RecoveryArtifactWire::consume_with_limits(&bytes, RecoveryConsumeLimits::default(), &ctx())
            .unwrap();
    assert_eq!(consumed.wire.derivation, *consumed.derivation.record());
    consumed.wire.check_variable_names(&names(&model)).unwrap();
    assert_eq!(
        consumed.wire.check_variable_names(&[]).unwrap_err(),
        RecoveryArtifactError::NamesMismatch
    );
    // The producer refuses to export what a default consumer would refuse.
    let too_many = StudyBuilder::observation_recovery(
        model.graph.clone(),
        &model.query(),
        model.catalog(),
        Some(effect(&model)),
        RecoveryLimits::default(),
        antecedent::RecoveryEvaluation {
            observed: model.observed_law(),
            requests: (0..65).map(|_| requests()[0].clone()).collect(),
            limits: ExactEvaluationLimits::default(),
        },
        &ctx(),
    )
    .unwrap();
    let result = too_many.estimate(&ctx()).unwrap();
    let error = result.export(&too_many).unwrap_err();
    assert_eq!(error.reason_code(), Some("route_not_supported"));
    // A consumer whose maxima are below the producer's stored limits refuses first.
    let mut tight = RecoveryConsumeLimits::default();
    tight.decision.search.operations = 10;
    let Err(error) = RecoveryArtifactWire::consume_with_limits(&bytes, tight, &ctx()) else {
        panic!("limits above the consumer's maxima must refuse");
    };
    assert_eq!(error.reason_code(), Some("route_not_supported"));
    assert!(
        error.to_string().contains(antecedent_core::reason_details::recovery::BOUNDS_EXCEEDED),
        "{error}"
    );
}

fn reseal(wire: &mut RecoveryArtifactWire) {
    wire.premises_digest = wire.expected_premises_digest().unwrap();
    wire.data_digest = wire.expected_data_digest().unwrap();
}

fn consume(wire: &RecoveryArtifactWire) -> Result<(), RecoveryArtifactError> {
    RecoveryArtifactWire::consume_typed(
        &wire.export().unwrap(),
        RecoveryConsumeLimits::default(),
        &ctx(),
    )
    .map(|_| ())
}

#[test]
fn legacy_catalog_identity_remains_inspectable_but_cannot_replay() {
    let (bytes, _) = exported(&model());
    let original = RecoveryArtifactWire::decode(&bytes).unwrap();
    assert!(consume(&original).is_ok());
    let mut proof = original.clone();
    let identity = &mut proof.derivation.margins[0].identity;
    assert!(identity.starts_with("catalog_distribution.v2|"));
    *identity = identity.replacen("catalog_distribution.v2|", "catalog_distribution.v1|", 1);
    reseal(&mut proof);
    assert!(matches!(consume(&proof), Err(RecoveryArtifactError::ProofMismatch(_))));
    let mut result = original;
    assert!(result.recovered_identity.starts_with("catalog_distribution.v2|"));
    result.recovered_identity = result.recovered_identity.replacen(
        "catalog_distribution.v2|",
        "catalog_distribution.v1|",
        1,
    );
    reseal(&mut result);
    assert!(matches!(consume(&result), Err(RecoveryArtifactError::RecoveredMismatch)));
}

#[test]
fn a_sealed_artifact_is_consumed_and_a_tampered_one_refused() {
    use antecedent_identify::RECOVERY_RULE_VERSION;
    let (bytes, _) = exported(&model());
    let sealed = RecoveryArtifactWire::decode(&bytes).unwrap();
    assert_eq!(sealed.derivation.rule_version, RECOVERY_RULE_VERSION);
    let consumed =
        RecoveryArtifactWire::consume_with_limits(&bytes, RecoveryConsumeLimits::default(), &ctx())
            .expect("the sealed artifact is consumed");
    // The derivation and recovered-law identity are the ones the artifact was sealed with.
    assert!(consumed.derivation.identity().starts_with(RECOVERY_RULE_VERSION));
    assert!(sealed.recovered_identity.contains(RECOVERY_RULE_VERSION));
    assert_eq!(sealed.recovered, consumed.wire.recovered);
    assert_eq!(sealed.effects, consumed.wire.effects);
    // Tampering is refused: an unresealed version edit hits the carried digest, a
    // resealed edit fails the re-decision, and no other version is accepted.
    let other = RECOVERY_RULE_VERSION.replace(".v1", ".v0");
    let mut swapped = sealed.clone();
    swapped.derivation.rule_version = other.clone();
    assert_eq!(consume(&swapped).unwrap_err(), RecoveryArtifactError::PremisesMismatch);
    let mut version = sealed.clone();
    version.derivation.rule_version = other;
    reseal(&mut version);
    assert!(matches!(consume(&version).unwrap_err(), RecoveryArtifactError::ProofMismatch(_)));
    let mut premise = sealed;
    premise.derivation.premises.push("mar".into());
    reseal(&mut premise);
    assert!(matches!(consume(&premise).unwrap_err(), RecoveryArtifactError::ProofMismatch(_)));
}

#[test]
fn a_mutated_artifact_fails_independent_consumption() {
    let model = model();
    let (bytes, _) = exported(&model);
    let original = RecoveryArtifactWire::decode(&bytes).unwrap();
    consume(&original).unwrap();
    let proof = |error: RecoveryArtifactError| matches!(error, RecoveryArtifactError::ProofMismatch(e) if e.detail == RecoveryDetail::InvalidDerivation);

    // Premises edited without resealing.
    let mut premises = original.clone();
    premises.query.population = "elsewhere".into();
    assert_eq!(consume(&premises).unwrap_err(), RecoveryArtifactError::PremisesMismatch);
    // Data digest edited.
    let mut data = original.clone();
    data.data_digest = "00".into();
    assert_eq!(consume(&data).unwrap_err(), RecoveryArtifactError::DataIdentityMismatch);
    // A regime the derivation never cites, added or edited without resealing: the
    // whole catalog is bound into the data digest, not only the observed regime.
    let mut unrelated = original.clone();
    let mut extra = unrelated.catalog.regimes[0].clone();
    extra.id = 8;
    extra.label = None;
    unrelated.catalog.regimes.push(extra);
    assert_eq!(consume(&unrelated).unwrap_err(), RecoveryArtifactError::DataIdentityMismatch);
    let mut relabelled = original.clone();
    relabelled.catalog.regimes[0].label = Some("renamed".into());
    assert_eq!(consume(&relabelled).unwrap_err(), RecoveryArtifactError::DataIdentityMismatch);
    // The observed table swapped without resealing: data identity, not replay.
    let mut swapped = original.clone();
    let cells = &swapped.observed_law.probabilities;
    let (i, j) = (0..cells.len())
        .flat_map(|i| (0..cells.len()).map(move |j| (i, j)))
        .find(|(i, j)| {
            cells[*i] > 0.0 && cells[*j] > 0.0 && cells[*i].to_bits() != cells[*j].to_bits()
        })
        .unwrap();
    swapped.observed_law.probabilities.swap(i, j);
    assert_eq!(consume(&swapped).unwrap_err(), RecoveryArtifactError::DataIdentityMismatch);
    // Result: a recovered cell and an effect cell one ulp off.
    let mut recovered = original.clone();
    recovered.recovered.probabilities[0] =
        f64::from_bits(recovered.recovered.probabilities[0].to_bits() + 1);
    assert_eq!(consume(&recovered).unwrap_err(), RecoveryArtifactError::RecoveredMismatch);
    let mut effect = original.clone();
    effect.effects[1].probabilities[0] =
        f64::from_bits(effect.effects[1].probabilities[0].to_bits() + 1);
    assert_eq!(consume(&effect).unwrap_err(), RecoveryArtifactError::EffectMismatch);
    // Re-sealed semantic edits keep both digests valid and fail replay for the right reason.
    let mut margin = original.clone();
    margin.derivation.margins[0].identity.push('x');
    reseal(&mut margin);
    assert!(proof(consume(&margin).unwrap_err()), "margin identity");
    let mut premise = original.clone();
    premise.derivation.premises.pop();
    reseal(&mut premise);
    assert!(proof(consume(&premise).unwrap_err()), "proof premise");
    let mut edge = original.clone();
    edge.graph.directed.push((2, 4)); // O -> R1: a different m-graph.
    reseal(&mut edge);
    assert!(proof(consume(&edge).unwrap_err()), "graph");
    let mut factor = original.clone();
    factor.derivation.factors[1].conditioning = vec![2];
    reseal(&mut factor);
    assert!(proof(consume(&factor).unwrap_err()), "factor");
    let mut law = original.clone();
    let other = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 99).unwrap().observed_law();
    law.observed_law.probabilities = other.probabilities().to_vec();
    reseal(&mut law);
    assert_eq!(consume(&law).unwrap_err(), RecoveryArtifactError::RecoveredMismatch);
    let mut request = original.clone();
    request.requests.swap(0, 1);
    reseal(&mut request);
    assert_eq!(consume(&request).unwrap_err(), RecoveryArtifactError::EffectMismatch);
    let mut snapshot = original.clone();
    let mut catalog = snapshot.catalog.to_catalog().unwrap();
    Arc::make_mut(&mut catalog.bindings)[0].snapshot_identity = Arc::from("snap-renamed");
    snapshot.catalog =
        antecedent_io::transport_catalog_wire::EvidenceCatalogWire::from_catalog(&catalog);
    snapshot.observed_law.snapshot = "snap-renamed".into();
    reseal(&mut snapshot);
    assert!(
        proof(consume(&snapshot).unwrap_err()),
        "catalog snapshot changes every margin identity"
    );
    // Limits above the consumer's maxima, a claim other than point_only.
    let mut limits = original.clone();
    limits.derivation.receipt.operations_limit = 60_000;
    reseal(&mut limits);
    assert!(matches!(consume(&limits).unwrap_err(), RecoveryArtifactError::LimitsExceeded(_)));
    let mut claim = original.clone();
    claim.uncertainty = "calibrated".into();
    assert!(matches!(consume(&claim).unwrap_err(), RecoveryArtifactError::UnsupportedSemantics(_)));
    // Every kind maps to a registered code and an observation-recovery detail.
    assert_eq!(
        RecoveryArtifactError::PremisesMismatch.refusal(),
        ("transport_not_certified", antecedent_core::reason_details::recovery::INVALID_DERIVATION)
    );
    assert_eq!(
        RecoveryArtifactError::LimitsExceeded("x").refusal(),
        ("route_not_supported", antecedent_core::reason_details::recovery::BOUNDS_EXCEEDED)
    );
}

#[test]
fn wire_structs_deny_unknown_fields() {
    let model = model();
    let (bytes, _) = exported(&model);
    let family = antecedent_io::compiled_study::open_family_artifact(&bytes, "recovery").unwrap();
    let mut value: ciborium::Value = ciborium::from_reader(family.bytes.as_slice()).unwrap();
    if let ciborium::Value::Map(entries) = &mut value {
        entries.push((ciborium::Value::Text("smuggled".into()), ciborium::Value::Bool(true)));
    }
    let mut edited = Vec::new();
    ciborium::into_writer(&value, &mut edited).unwrap();
    let tampered = antecedent_io::compiled_study::wrap_family_artifact(
        &family.kind,
        &family.identity,
        &edited,
    )
    .unwrap()
    .bytes;
    match RecoveryArtifactWire::decode(&tampered) {
        Err(antecedent_io::IoError::Cbor(failure)) => {
            assert_eq!(format!("{:?}", failure.fault()), "Decode");
            assert!(
                failure.message().starts_with("Custom(\"unknown field `smuggled`, expected one of"),
                "{}",
                failure.message()
            );
        }
        other => panic!("an unknown wire field is a CBOR decode refusal, got {:?}", other.err()),
    }
    let json = serde_json::json!({"population": "p", "observed_regime": 0, "partially_observed": [], "fully_observed": [], "extra": 1});
    let error = serde_json::from_value::<antecedent_io::recovery_artifact::RecoveryQueryWire>(json)
        .unwrap_err();
    assert!(
        error.to_string().starts_with("unknown field `extra`, expected one of `population`"),
        "{error}"
    );
    let record =
        serde_json::to_value(RecoveryArtifactWire::decode(&bytes).unwrap().derivation).unwrap();
    let mut extra = record;
    extra["smuggled"] = serde_json::json!(1);
    let error =
        serde_json::from_value::<antecedent_identify::RecoveryDerivationRecord>(extra).unwrap_err();
    assert!(
        error.to_string().starts_with("unknown field `smuggled`, expected one of `rule_version`"),
        "{error}"
    );
}

/// Compatibility: any other format version is refused before the payload is
/// read, and an unknown required feature (or none) is refused.
#[test]
fn another_format_version_or_an_unknown_required_feature_is_refused() {
    let model = model();
    let (bytes, _) = exported(&model);
    let original = RecoveryArtifactWire::decode(&bytes).unwrap();
    for version in [0, antecedent_io::recovery_artifact::RECOVERY_ARTIFACT_VERSION + 1] {
        let mut wire = original.clone();
        wire.version = version;
        assert!(matches!(
            RecoveryArtifactWire::decode(&wire.export().unwrap()),
            Err(antecedent_io::IoError::UnsupportedVersion { version: v }) if v == version
        ));
        match consume_observation_recovery_artifact(
            &wire.export().unwrap(),
            RecoveryConsumeLimits::default(),
            &ctx(),
        ) {
            Err(antecedent_io::IoError::Refused { code, message }) => {
                assert_eq!(code, "transport_not_certified");
                assert_eq!(
                    message,
                    "recovery.invalid_derivation: recovery artifact: unsupported semantics: decode"
                );
            }
            other => panic!("an unsupported version is refused, got {:?}", other.err()),
        }
    }
    for features in [vec!["future_semantics_v9".to_owned()], Vec::new()] {
        let mut wire = original.clone();
        wire.required_features.clone_from(&features);
        assert!(matches!(
            consume(&wire).unwrap_err(),
            RecoveryArtifactError::UnsupportedSemantics(_)
        ));
        let Err(error) = consume_observation_recovery_artifact(
            &wire.export().unwrap(),
            RecoveryConsumeLimits::default(),
            &ctx(),
        ) else {
            panic!("an unknown feature set must be refused");
        };
        // The refusal is typed; the decoder reports it as an unsupported shape.
        assert_eq!(error.reason_code(), Some("transport_not_certified"));
    }
}
