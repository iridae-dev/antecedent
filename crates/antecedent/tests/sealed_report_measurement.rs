//! A standard-normal forecast at outcome 0 matches the Gaussian scores.
//!
//! CRPS is `(sqrt(2) - 1) / sqrt(pi)` and the log score is `0.5 * ln(2 pi)`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::f64::consts::PI;

use antecedent::analysis::evidence_ledger::{
    Lineage, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent::analysis::predictive_assessment::{
    DependenceDeclaration, ForecastLaw, Horizon, LawSource, Outcome, OverlapPolicy,
    PreparedPredictiveAssessment, ScoreKind, ValidationDesign, fit_declaration_from_ledger,
    observation_keys_from_ledger,
};
use antecedent_contract::evidence_ledger::EvidenceLedger;
use antecedent_core::ExecutionContext;
use antecedent_validate::predictive_assessment::{
    PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

#[doc = "antecedent-measurement-group 2133 once"]
#[doc = "antecedent-measurement-assay capability:design_based.predictive_assessment_sealed_report predictive_assessment.sealed_report.point.1 cov.sealed_report.not_applicable.frequentist.none.l95.sealed_report_matches_the_gaussian_scores.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn sealed_report_matches_the_gaussian_scores() {
    let mut ledger = EvidenceLedger::new();
    let train = ledger
        .add_source(SourceDeclaration::new("train", SourceKind::ObservationSet).with_observations(
            (0..50u32).map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())),
        ))
        .unwrap();
    let test = ledger
        .add_source(SourceDeclaration::new("test", SourceKind::ObservationSet).with_observations(
            (100..102u32).map(|i| ObservationId::from_key("cohort", &i.to_le_bytes())),
        ))
        .unwrap();
    let model = ledger
        .add_source(
            SourceDeclaration::new("model", SourceKind::FittedModel)
                .with_lineage(Lineage::DerivedFromUsedData { inputs: vec![train] }),
        )
        .unwrap();
    let fit = fit_declaration_from_ledger(&ledger, &[model]).unwrap();
    let keys = observation_keys_from_ledger(&ledger, test).unwrap();
    let n = keys.len();
    let mut spec = PredictiveAssessmentSpec::new(
        antecedent::analysis::predictive_assessment::RealizedObservations {
            target: PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "units"),
            ids: keys,
            outcomes: vec![Outcome::Real(0.0); n],
        },
        vec![PredictorLaws {
            name: "standard_normal".to_owned(),
            source: LawSource::Native { model: "standard_normal".to_owned() },
            target: PredictiveTarget::new("outcome", Horizon::Contemporaneous, "cohort", "units"),
            laws: vec![ForecastLaw::gaussian(0.0, 1.0); n],
            fit,
        }],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps, ScoreKind::Log],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    spec.overlap_policy = OverlapPolicy::RequireHeldOut;
    let ctx = ExecutionContext::for_tests(5);
    let prepared = PreparedPredictiveAssessment::assess(&spec, &ctx).unwrap();
    let report = prepared.report();
    let score =
        |kind: ScoreKind| report.predictors[0].scores.iter().find(|s| s.kind == kind).unwrap().mean;
    let crps = (2.0_f64.sqrt() - 1.0) / PI.sqrt();
    let log_score = 0.5 * (2.0 * PI).ln();
    let got = vec![score(ScoreKind::Crps), score(ScoreKind::Log)];
    assert!(
        (got[0] - crps).abs() <= 1e-12 && (got[1] - log_score).abs() <= 1e-12,
        "{got:?} vs {crps} {log_score}"
    );
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "sealed_report_matches_the_gaussian_scores",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", "design_based.predictive_assessment_sealed_report")
    .for_product("predictive_assessment.sealed_report.point.1");
    tally.bind_validation(
        &Construction {
            query: "SealedReport".into(),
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
            unit: Some("capability\tdesign_based.predictive_assessment_sealed_report".into()),
        },
        ScopeFacts {
            row_count: got.len() as u64,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
