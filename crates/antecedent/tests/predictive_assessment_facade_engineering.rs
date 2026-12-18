//! Engineering tests of the surface `predictive_assessment_facade.rs` covers. `predictive_assessment_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!

#[path = "common/rolling_overlap.rs"]
mod rolling_overlap;

use antecedent::analysis::evidence_ledger::{
    Lineage, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent::analysis::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, Outcome, OverlapPolicy,
    OverlapStatus, PredictiveAssessmentConsumeLimits, PredictiveAssessmentRefusal,
    PreparedPredictiveAssessment, RealizedObservations, ScoreIntervalRequest, ScoreKind,
    ValidationDesign, consume_predictive_assessment_artifact, fit_declaration_from_ledger,
    observation_keys_from_ledger,
};
use antecedent_contract::evidence_ledger::{EvidenceLedger, SourceId};
use antecedent_core::ExecutionContext;
use antecedent_validate::predictive_assessment::{
    PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws,
};

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn rows(from: u32, to: u32) -> Vec<ObservationId> {
    (from..to).map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())).collect()
}

#[allow(
    clippy::struct_field_names,
    reason = "the fields name the ledger and the two sources it holds"
)]
struct Ledger {
    ledger: EvidenceLedger,
    train: SourceId,
    test: SourceId,
}

fn ledger() -> Ledger {
    let mut ledger = EvidenceLedger::new();
    let train = ledger
        .add_source(
            SourceDeclaration::new("train", SourceKind::ObservationSet)
                .with_observations(rows(0, 50)),
        )
        .unwrap();
    let test = ledger
        .add_source(
            SourceDeclaration::new("test", SourceKind::ObservationSet)
                .with_observations(rows(100, 104)),
        )
        .unwrap();
    Ledger { ledger, train, test }
}

fn target() -> PredictiveTarget {
    PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "units")
}

/// Two assessed observations with outcomes `0` and `1` under `N(0, 1)` laws, the cases
/// listed in the ledger's key order.
fn spec_over(
    keys: Vec<antecedent_validate::predictive_assessment::ObservationKey>,
    fit: FitDeclaration,
) -> PredictiveAssessmentSpec {
    let n = keys.len();
    let outcomes: Vec<Outcome> = (0..n).map(|i| Outcome::Real((i % 2) as f64)).collect();
    let mut spec = PredictiveAssessmentSpec::new(
        RealizedObservations { target: target(), ids: keys, outcomes },
        vec![PredictorLaws {
            name: "standard_normal".to_owned(),
            source: LawSource::Native { model: "standard_normal".to_owned() },
            target: target(),
            laws: vec![ForecastLaw::gaussian(0.0, 1.0); n],
            fit,
        }],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps, ScoreKind::Log],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec
}

#[test]
fn training_rows_among_the_assessed_ones_are_in_sample_and_can_be_refused() {
    let mut l = ledger();
    let model = l
        .ledger
        .add_source(
            SourceDeclaration::new("model", SourceKind::FittedModel)
                .with_lineage(Lineage::DerivedFromUsedData { inputs: vec![l.train, l.test] }),
        )
        .unwrap();
    let fit = fit_declaration_from_ledger(&l.ledger, &[model]).unwrap();
    let keys = observation_keys_from_ledger(&l.ledger, l.test).unwrap();

    let labelled =
        PreparedPredictiveAssessment::assess(&spec_over(keys.clone(), fit.clone()), &ctx())
            .unwrap();
    assert_eq!(
        labelled.report().predictors[0].overlap,
        OverlapStatus::InSample { shared: 4, assessed: 4 }
    );

    let mut strict = spec_over(keys, fit);
    strict.overlap_policy = OverlapPolicy::RequireHeldOut;
    let refusal = PreparedPredictiveAssessment::assess(&strict, &ctx()).unwrap_err();
    assert_eq!(refusal.code, "evidence_double_counted");
    assert_eq!(refusal.detail, antecedent_core::reason_details::predictive_assessment::IN_SAMPLE);
}

#[test]
fn an_undeclared_fit_set_is_unverified_never_held_out() {
    let mut l = ledger();
    // A model with no declared observations: the ledger cannot say what it rests on.
    let model = l
        .ledger
        .add_source(SourceDeclaration::new("provider_model", SourceKind::ExternalClaim))
        .unwrap();
    let fit = fit_declaration_from_ledger(&l.ledger, &[model]).unwrap();
    assert!(matches!(fit, FitDeclaration::Undeclared { .. }));
    let keys = observation_keys_from_ledger(&l.ledger, l.test).unwrap();
    let prepared =
        PreparedPredictiveAssessment::assess(&spec_over(keys.clone(), fit.clone()), &ctx())
            .unwrap();
    assert_eq!(prepared.report().predictors[0].overlap.label(), "unverified");

    let mut strict = spec_over(keys, fit);
    strict.overlap_policy = OverlapPolicy::RequireHeldOut;
    let refusal = PreparedPredictiveAssessment::assess(&strict, &ctx()).unwrap_err();
    assert_eq!(refusal.code, "evidence_overlap_unknown");

    // No fit source declared at all is the same.
    assert!(matches!(
        fit_declaration_from_ledger(&l.ledger, &[]).unwrap(),
        FitDeclaration::Undeclared { .. }
    ));
    // An unknown source id and an undeclared observation source are refusals.
    let stranger = SourceId::from_digest(antecedent_core::SemanticDigest::from_bytes([7; 32]));
    let error = fit_declaration_from_ledger(&l.ledger, &[stranger]).unwrap_err();
    assert_eq!(
        error.detail,
        antecedent_core::reason_details::predictive_assessment::UNKNOWN_SOURCE
    );
    let error = observation_keys_from_ledger(&l.ledger, model).unwrap_err();
    assert_eq!(error.code, "evidence_overlap_unknown");
}

#[test]
fn the_interval_causal_and_probability_routes_are_not_supported() {
    let l = ledger();
    let keys = observation_keys_from_ledger(&l.ledger, l.test).unwrap();
    let prepared = PreparedPredictiveAssessment::assess(
        &spec_over(keys.clone(), FitDeclaration::NotFitted),
        &ctx(),
    )
    .unwrap();
    let interval = prepared.request_score_interval().unwrap_err();
    assert_eq!(interval.code, "quantity_semantics_mismatch");
    assert_eq!(
        interval.detail,
        antecedent_core::reason_details::predictive_assessment::INTERVAL_NOT_SUPPORTED
    );
    let causal = prepared.request_causal_validity().unwrap_err();
    assert_eq!(causal.code, "route_not_supported");
    assert_eq!(
        causal.detail,
        antecedent_core::reason_details::predictive_assessment::NOT_A_CAUSAL_CLAIM
    );
    let probability = prepared.request_score_as_probability().unwrap_err();
    assert_eq!(
        probability.detail,
        antecedent_core::reason_details::predictive_assessment::SCORE_NOT_PROBABILITY
    );

    // Asking for an interval in the specification is refused before anything is scored.
    let mut requested = spec_over(keys, FitDeclaration::NotFitted);
    requested.score_interval =
        Some(ScoreIntervalRequest { level: 0.95, method: "stationary bootstrap".into() });
    let refusal = PreparedPredictiveAssessment::assess(&requested, &ctx()).unwrap_err();
    assert_eq!(refusal.code, "quantity_semantics_mismatch");
}

#[test]
fn a_fresh_consumer_rescores_the_exported_assessment() {
    let l = ledger();
    let keys = observation_keys_from_ledger(&l.ledger, l.test).unwrap();
    let prepared =
        PreparedPredictiveAssessment::assess(&spec_over(keys, FitDeclaration::NotFitted), &ctx())
            .unwrap();
    let bytes = prepared.export("predictive-assessment-facade").unwrap();
    let consumed = consume_predictive_assessment_artifact(
        &bytes,
        Some(prepared.identity()),
        PredictiveAssessmentConsumeLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert_eq!(consumed.report(), prepared.report());

    // An assessment of the same laws on other observations is another identity.
    let other_keys: Vec<_> = (200..204_u32)
        .map(|i| {
            antecedent_validate::predictive_assessment::ObservationKey::from_key(
                "other",
                &i.to_le_bytes(),
            )
        })
        .collect();
    let other = PreparedPredictiveAssessment::assess(
        &spec_over(other_keys, FitDeclaration::NotFitted),
        &ctx(),
    )
    .unwrap();
    let other_bytes = other.export("other").unwrap();
    let refusal: PredictiveAssessmentRefusal = consume_predictive_assessment_artifact(
        &other_bytes,
        Some(prepared.identity()),
        PredictiveAssessmentConsumeLimits::default(),
        &ctx(),
    )
    .unwrap_err();
    assert_eq!(refusal.code, "route_not_supported");
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::predictive_assessment::WRONG_CONTRACT
    );
}

#[test]
fn rolling_assessment_rejects_an_early_origin_fit_leak() {
    let mut ledger = EvidenceLedger::new();
    let (clean, leaked, tests, _) =
        rolling_overlap::sources(|source| ledger.add_source(source).unwrap());
    let keys = tests
        .into_iter()
        .flat_map(|source| observation_keys_from_ledger(&ledger, source).unwrap())
        .collect();
    let mut spec = spec_over(keys, FitDeclaration::NotFitted);
    spec.design = ValidationDesign::RollingOrigin { origins: vec![0, 1], horizon_steps: 1 };
    spec.dependence = None;
    spec.observations.target.horizon = Horizon::Steps(1);
    spec.predictors[0].target.horizon = Horizon::Steps(1);
    spec.overlap_policy = OverlapPolicy::RequireHeldOut;
    let report =
        PreparedPredictiveAssessment::assess_rolling(spec.clone(), &ledger, &[clean], &ctx())
            .unwrap();
    assert!(matches!(report.report().predictors[0].overlap, OverlapStatus::HeldOutVerified { .. }));
    let refusal =
        PreparedPredictiveAssessment::assess_rolling(spec.clone(), &ledger, &[leaked], &ctx())
            .unwrap_err();
    assert_eq!(refusal.code, "evidence_double_counted");
    assert!(refusal.message.contains("row 0"));
    spec.observations.ids.swap(0, 1);
    assert_eq!(
        PreparedPredictiveAssessment::assess_rolling(spec, &ledger, &[clean], &ctx())
            .unwrap_err()
            .code,
        "invalid_argument"
    );
}

#[test]
fn an_older_artifact_stays_unbound_until_its_scope_record_binds_it() {
    use antecedent::analysis::predictive_assessment::{AssessmentUse, predictor_law_identity};
    use antecedent_io::predictive_assessment_artifact::{
        decode_parts_for_test, encode_parts_for_test,
    };

    let l = ledger();
    let keys = observation_keys_from_ledger(&l.ledger, l.test).unwrap();
    let prepared =
        PreparedPredictiveAssessment::assess(&spec_over(keys, FitDeclaration::NotFitted), &ctx())
            .unwrap();
    let bytes = prepared.export("predictive-assessment-facade").unwrap();
    let family =
        antecedent_io::compiled_study::open_family_artifact(&bytes, "predictive_assessment")
            .unwrap();
    let (mut meta, numbers, key_bytes) = decode_parts_for_test(&bytes).unwrap();
    meta.scope = None;
    // The older encoding, held in a container bound to the identity the export recorded.
    let old = antecedent_io::predictive_assessment_artifact::encode_parts_for_test_with_identity(
        &meta,
        &numbers,
        &key_bytes,
        "old",
        &family.identity,
    )
    .unwrap();
    let consumed = consume_predictive_assessment_artifact(
        &old,
        Some(prepared.identity()),
        PredictiveAssessmentConsumeLimits::default(),
        &ctx(),
    )
    .unwrap();
    assert!(!consumed.scope().is_bound());
    let law = predictor_law_identity(&consumed.spec().predictors[0]).unwrap();
    let claim =
        AssessmentUse { law_identity: &law, target: &target(), score: Some(ScoreKind::Crps) };
    let unbound = consumed.attest("standard_normal", &claim).unwrap_err();
    assert_eq!(
        unbound.detail,
        antecedent_core::reason_details::predictive_assessment::SCOPE_UNBOUND
    );

    let record = consumed.export_scope_record("scope").unwrap();
    assert!(!consumed.scope().is_bound(), "writing the record does not scope the assessment");
    let foreign = other_assessment().export_scope_record("foreign").unwrap();
    let refused = consumed.clone().bind_scope_record(&foreign, &ctx()).unwrap_err();
    assert_eq!(
        refused.detail,
        antecedent_core::reason_details::predictive_assessment::WRONG_CONTRACT
    );
    assert!(!consumed.scope().is_bound());

    let retained = antecedent_io::RetainedArtifactIdentity::of_bytes(&record);
    let other = antecedent_io::RetainedArtifactIdentity::of_bytes(&foreign);
    assert!(consumed.clone().bind_scope_record_expecting(&record, &ctx(), &other).is_err());
    // Correct retained bytes alone cannot authorize a different parent.
    let wrong_parent =
        consumed.clone().bind_scope_record_expecting(&foreign, &ctx(), &other).unwrap_err();
    assert_eq!(wrong_parent.detail, refused.detail);
    let bound = consumed.bind_scope_record_expecting(&record, &ctx(), &retained).unwrap();
    assert!(bound.scope().is_bound());
    assert_eq!(bound.scope().digest(), prepared.scope().digest());
    bound.attest("standard_normal", &claim).unwrap();
}

fn other_assessment() -> PreparedPredictiveAssessment {
    let keys = (200..204_u32)
        .map(|i| {
            antecedent_validate::predictive_assessment::ObservationKey::from_key(
                "other",
                &i.to_le_bytes(),
            )
        })
        .collect();
    PreparedPredictiveAssessment::assess(&spec_over(keys, FitDeclaration::NotFitted), &ctx())
        .unwrap()
}
