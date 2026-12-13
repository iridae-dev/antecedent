//! A Poisson likelihood, a Rogan-Gladen correction, and a transported cohort mean.
//!
//! Two events in two hours at rate 2 have log likelihood `2 ln 2 - 4`. A recorded
//! prevalence 0.52 with sensitivity 0.9 and specificity 0.8 corrects to `0.32 / 0.7`.
//! The noiseless contrasts `1.5`, `2.25` and `2.5` weigh to `2.225`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::cohort_decision::{CohortBinding, CohortColumn};
use antecedent::analysis::compiled_measurement_transport::MeasurementTransportRequest;
use antecedent::analysis::compiled_transported_cohort::TransportedCohortRequest;
use antecedent::analysis::events::{Arrival, EventHistory, EventWindow, HawkesParameters};
use antecedent::analysis::transported_cohort::{
    SelectionShiftDeclaration, transport_cohort_effect_from_result,
};
use antecedent::analysis::transported_measurement::{
    ErrorParameter, InvarianceDeclaration, PopulationErrorStructure, transport_measurement_estimate,
};
use antecedent::{MeasurementAnalysisBinding, MeasurementInput, RefuteSuite, Study};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_core::{AverageEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_estimate::DrLearner;
use antecedent_graph::{Dag, DenseNodeId};
use antecedent_learn::{LearnerSpec, LinearSpec};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn score(unit: &str, test: &'static str, product_name: &'static str, query: &str, values: &[f64]) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product_name);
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

fn history(events: Vec<Arrival>) -> EventHistory {
    EventHistory {
        catalog: vec!["mention".into()],
        time_unit: "hour".into(),
        origin: "origin".into(),
        source: "news".into(),
        empty_origin: 0.0,
        window: EventWindow { start: 0.0, end: 2.0 },
        left: vec![],
        events,
        gaps: vec![],
    }
}

/// The compiled event likelihood of two arrivals in a two-hour window: at baseline rate 2 with no
/// excitation it is the Poisson `2 ln 2 - 4`; with two types and cross-excitation it is the sum
/// of the log intensities at the arrivals, `ln 2 + ln(3 + 0.4 * 4 e^-4)`, less the integrated
/// intensities `10 + 0.4 (1 - e^-6) + 0.1 (1 - e^-1)`, each written out here.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_event_likelihood_is_the_hand_poisson_and_hawkes_log_likelihood() {
    antecedent::evidence_unit!("capability", "structural.event_process");
    let ctx = ExecutionContext::for_tests(0);
    let observed = history(vec![Arrival { time: 0.5, kind: 0 }, Arrival { time: 1.5, kind: 0 }]);
    let poisson = Study::prepare_event_likelihood(
        observed.clone(),
        HawkesParameters { baseline: vec![2.0], branching: vec![0.0], decay: vec![1.0] },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let mut marked = observed;
    marked.catalog.push("reshare".into());
    marked.events[1].kind = 1;
    let asymmetric = Study::prepare_event_likelihood(
        marked,
        HawkesParameters {
            baseline: vec![2.0, 3.0],
            branching: vec![0.0, 0.1, 0.4, 0.0],
            decay: vec![1.0, 2.0, 4.0, 1.0],
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let poisson_want = 2.0 * 2.0_f64.ln() - 4.0;
    let asymmetric_want = 2.0_f64.ln() + (3.0 + 0.4 * 4.0 * (-4.0_f64).exp()).ln()
        - 10.0
        - 0.4 * (1.0 - (-6.0_f64).exp())
        - 0.1 * (1.0 - (-1.0_f64).exp());
    assert!((poisson - poisson_want).abs() < 1e-12, "{poisson} vs {poisson_want}");
    assert!((asymmetric - asymmetric_want).abs() < 1e-12, "{asymmetric} vs {asymmetric_want}");
}

#[doc = "antecedent-measurement-group 2120 once"]
#[doc = "antecedent-measurement-assay capability:structural.event_process forecast.event_process.values.1 cov.event_likelihood.not_applicable.frequentist.none.l95.event_likelihood_matches_the_poisson_and_the_intensity.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn event_likelihood_matches_the_poisson_and_the_intensity() {
    let ctx = ExecutionContext::for_tests(0);
    let observed = history(vec![Arrival { time: 0.5, kind: 0 }, Arrival { time: 1.5, kind: 0 }]);
    let poisson = Study::prepare_event_likelihood(
        observed.clone(),
        HawkesParameters { baseline: vec![2.0], branching: vec![0.0], decay: vec![1.0] },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let mut marked = observed;
    marked.catalog.push("reshare".into());
    marked.events[1].kind = 1;
    let asymmetric = Study::prepare_event_likelihood(
        marked,
        HawkesParameters {
            baseline: vec![2.0, 3.0],
            branching: vec![0.0, 0.1, 0.4, 0.0],
            decay: vec![1.0, 2.0, 4.0, 1.0],
        },
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let poisson_want = 2.0 * 2.0_f64.ln() - 4.0;
    let asymmetric_want = 2.0_f64.ln() + (3.0 + 0.4 * 4.0 * (-4.0_f64).exp()).ln()
        - 10.0
        - 0.4 * (1.0 - (-6.0_f64).exp())
        - 0.1 * (1.0 - (-1.0_f64).exp());
    let got = [poisson, asymmetric];
    let want = [poisson_want, asymmetric_want];
    assert!(got.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12), "{got:?} vs {want:?}");
    score(
        "structural.event_process",
        "event_likelihood_matches_the_poisson_and_the_intensity",
        "forecast.event_process.values.1",
        "EventLikelihood",
        &got,
    );
}

fn screen() -> MeasurementModel {
    MeasurementModel {
        model_id: "screen-clinic_a".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "schema:flag".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "construct:disease".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: "clinic_a".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 1e-4,
                specificity_variance: 4e-4,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: "val-clinic_a".into(),
            units: 500,
        },
    }
}

#[doc = "antecedent-measurement-group 2121 once"]
#[doc = "antecedent-measurement-assay capability:structural.measurement_model_transport transport.measurement_model.point.1 cov.measurement_transport.not_applicable.frequentist.none.l95.measurement_transport_matches_the_rogan_gladen.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_transport_matches_the_rogan_gladen() {
    let ctx = ExecutionContext::for_tests(3);
    let representation =
        RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 };
    let run = antecedent::analysis::compiled_measurement_transport::CompiledMeasurementTransport::compile(
        MeasurementTransportRequest::new(
            vec![screen()],
            Some(PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
                "clinic_a",
                "clinic_b",
                "analyst",
                &[ErrorParameter::Sensitivity, ErrorParameter::Specificity],
            ))),
            MeasurementAnalysisBinding {
                construct_id: "construct:disease".into(),
                population_id: "clinic_b".into(),
                regime_id: "observational".into(),
                arm_id: None,
                representation,
                representation_mapping: None,
                assumed_structure: ErrorStructure::NonDifferential,
            },
            MeasurementInput::BinaryPrevalence { events: 520, total: 1000 },
        ),
        &ctx,
    )
    .unwrap()
    .execute(&ctx)
    .unwrap();
    let want = (0.52 + 0.8 - 1.0) / (0.9 + 0.8 - 1.0);
    assert!((run.point() - want).abs() < 1e-12, "{}", run.point());
    score(
        "structural.measurement_model_transport",
        "measurement_transport_matches_the_rogan_gladen",
        "transport.measurement_model.point.1",
        "MeasurementTransport",
        &[run.point()],
    );
}

/// The DR-learner fit on noiseless rows (contrast `2 + 0.5 z`), encoded with its source, and the
/// three-patient target cohort with its selection-shift declaration.
fn cohort_fixture(ctx: &ExecutionContext) -> (Vec<u8>, CohortBinding, SelectionShiftDeclaration) {
    let (mut treatment, mut confounder, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..40 {
        for arm in [0.0, 1.0] {
            for z in [-1.0, 1.0] {
                treatment.push(arm);
                confounder.push(z);
                outcome.push(1.0 + z + arm * (2.0 + 0.5 * z));
            }
        }
    }
    let data = TabularData::from_f64_columns([
        ("t", treatment.as_slice()),
        ("y", outcome.as_slice()),
        ("z", confounder.as_slice()),
    ])
    .unwrap();
    let mut graph = Dag::with_variables(3);
    for (from, to) in [(2, 0), (2, 1), (0, 1)] {
        graph.insert_directed(DenseNodeId::from_raw(from), DenseNodeId::from_raw(to)).unwrap();
    }
    let study = Study::tabular(data.clone())
        .graph(graph)
        .query(AverageEffectQuery::binary_ate(VariableId::from_raw(0), VariableId::from_raw(1)))
        .estimator(
            DrLearner::new().with_outcome(LearnerSpec::Linear(LinearSpec::default())).with_folds(4),
        )
        .refute(RefuteSuite::None)
        .build()
        .unwrap();
    let prepared = study.prepare(ctx).unwrap();
    let result = prepared.estimate(&data, ctx).unwrap();
    let bytes =
        prepared.encode_contracted_result_with_source(&result, &data, "dr-fit", ctx).unwrap();
    let cohort = CohortBinding::new(
        "clinic-b-2026-q1",
        "clinic_b",
        (0..3).map(|i| format!("patient-{i}")).collect(),
        vec!["z".into()],
        vec![CohortColumn::Numeric(vec![-1.0, 0.5, 1.0])],
        vec![0.2, 0.3, 0.5],
    )
    .unwrap();
    (bytes, cohort, SelectionShiftDeclaration::new("clinic_a", "clinic_b", "S", &["z"], &["z"]))
}

#[doc = "antecedent-measurement-group 2122 once"]
#[doc = "antecedent-measurement-assay capability:structural.transported_cohort_effect transport.covariate_shift_cohort_effect.point.1 cov.cohort_transport.not_applicable.frequentist.none.l95.cohort_transport_matches_the_weighted_contrasts.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cohort_transport_matches_the_weighted_contrasts() {
    let ctx = ExecutionContext::for_tests(97);
    let (bytes, cohort, shift) = cohort_fixture(&ctx);
    let run =
        antecedent::analysis::compiled_transported_cohort::CompiledTransportedCohort::compile(
            TransportedCohortRequest::new(bytes, "clinic_a", cohort, Some(shift)),
        )
        .unwrap()
        .execute(&ctx)
        .unwrap();
    let contrasts = [1.5, 2.25, 2.5];
    let weights = [0.2, 0.3, 0.5];
    let want =
        contrasts.iter().zip(weights).map(|(contrast, weight)| contrast * weight).sum::<f64>();
    assert!((run.mean_contrast() - want).abs() < 1e-8, "{}", run.mean_contrast());
    score(
        "structural.transported_cohort_effect",
        "cohort_transport_matches_the_weighted_contrasts",
        "transport.covariate_shift_cohort_effect.point.1",
        "CohortTransport",
        &[run.mean_contrast()],
    );
}

/// The source-to-target measurement binding and invariance declaration the Rogan-Gladen
/// fixtures transport under.
fn measurement_transport_inputs() -> (PopulationErrorStructure, MeasurementAnalysisBinding) {
    (
        PopulationErrorStructure::Invariant(InvarianceDeclaration::new(
            "clinic_a",
            "clinic_b",
            "analyst",
            &[ErrorParameter::Sensitivity, ErrorParameter::Specificity],
        )),
        MeasurementAnalysisBinding {
            construct_id: "construct:disease".into(),
            population_id: "clinic_b".into(),
            regime_id: "observational".into(),
            arm_id: None,
            representation: RepresentationVersion {
                coordinate_system_id: "scalar".into(),
                version: 1,
            },
            representation_mapping: None,
            assumed_structure: ErrorStructure::NonDifferential,
        },
    )
}

#[doc = "antecedent-measurement-group 2492 once"]
#[doc = "antecedent-measurement-assay capability:structural.measurement_model_transport_estimate transport.measurement_model.point.1 cov.measurement_transport.not_applicable.frequentist.none.l95.measurement_transport_estimate_matches_the_rogan_gladen.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn measurement_transport_estimate_matches_the_rogan_gladen() {
    let ctx = ExecutionContext::for_tests(5);
    let (structure, binding) = measurement_transport_inputs();
    let estimate = transport_measurement_estimate(
        &[screen()],
        Some(&structure),
        binding,
        MeasurementInput::BinaryPrevalence { events: 520, total: 1000 },
        None,
        &ctx,
    )
    .unwrap();
    let want = (0.52 + 0.8 - 1.0) / (0.9 + 0.8 - 1.0);
    assert!((estimate.point() - want).abs() < 1e-12, "{}", estimate.point());
    score(
        "structural.measurement_model_transport_estimate",
        "measurement_transport_estimate_matches_the_rogan_gladen",
        "transport.measurement_model.point.1",
        "MeasurementTransport",
        &[estimate.point()],
    );
}

#[doc = "antecedent-measurement-group 2493 once"]
#[doc = "antecedent-measurement-assay capability:design_based.cohort_transport_from_result transport.covariate_shift_cohort_effect.point.1 cov.cohort_transport.not_applicable.frequentist.none.l95.cohort_transport_from_result_matches_the_weighted_contrasts.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cohort_transport_from_result_matches_the_weighted_contrasts() {
    let ctx = ExecutionContext::for_tests(98);
    let (bytes, cohort, shift) = cohort_fixture(&ctx);
    let run =
        transport_cohort_effect_from_result(&bytes, None, "clinic_a", &cohort, Some(&shift), &ctx)
            .unwrap();
    let want = [1.5, 2.25, 2.5].iter().zip([0.2, 0.3, 0.5]).map(|(c, w)| c * w).sum::<f64>();
    assert!((run.mean_contrast() - want).abs() < 1e-8, "{}", run.mean_contrast());
    score(
        "design_based.cohort_transport_from_result",
        "cohort_transport_from_result_matches_the_weighted_contrasts",
        "transport.covariate_shift_cohort_effect.point.1",
        "CohortTransport",
        &[run.mean_contrast()],
    );
}
