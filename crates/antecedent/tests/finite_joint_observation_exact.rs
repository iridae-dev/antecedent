//! Finite joint observation posterior derived by hand.
//!
//! Hypothesis 1 has joint law (reference, behaviour) = (0.4, 0.1, 0.1, 0.4) and hypothesis 2 has
//! (0.1, 0.2, 0.2, 0.5), each with prior 1/2. Participant a is fully observed as (1, 1) and b has
//! behaviour 1 only. The term of a is 0.4 under hypothesis 1 and 0.5 under hypothesis 2, and the
//! term of b is 0.1 + 0.4 = 0.5 and 0.2 + 0.5 = 0.7. The products 0.2 and 0.35 give weights
//! 4/11 and 7/11, and the projected behaviour probabilities are 0.5 and 0.7.
//!
//! The remaining routes use two populations, a clinic that holds the paired calibration
//! participants and the target that holds the survey. Hypothesis 1 has clinic law
//! (0.4, 0.1, 0.1, 0.4) and target law (0.56, 0.14, 0.06, 0.24); hypothesis 2 has clinic law
//! (0.45, 0.05, 0.15, 0.35) and target law (0.36, 0.04, 0.18, 0.42), cells ordered (reference,
//! behaviour) = (0, 0), (0, 1), (1, 0), (1, 1). The behaviour rate given each reference level is
//! the same in both populations of a hypothesis (0.2 and 0.8, then 0.1 and 0.7), so the
//! calibration carries to the target. A participant contributes the sum of the cells that agree
//! with its observed fields, and the weight of a hypothesis is its prior times the product of
//! those terms, normalised.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::finite_joint_observation::{
    DecisionReceipt, MeasurementBinding as JointMeasurementBinding, Projection, Request, Row,
    Variable, evaluate,
};
use antecedent::{MeasurementAnalysisBinding, MeasurementInput, StudyBuilder};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::measurement_model_wire::{BinaryObservationRows, BinaryValidationRows};
use antecedent_io::quantity_wire::ScientificQuantityWire;

fn variable(id: &str) -> Variable {
    Variable { id: id.into(), role: "outcome".into(), levels: vec!["0".into(), "1".into()] }
}

fn row(key: &str, values: Vec<Option<u16>>) -> Row {
    Row { population: "target".into(), namespace: "people".into(), key: key.into(), values }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn partially_observed_participants_match_the_hand_enumeration() {
    antecedent::evidence_unit!("capability", "structural.finite_joint_observation_decision");
    let quantity = ScientificQuantity {
        variable_id: "behavior".into(),
        variable_name: "Behavior".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "probability=1".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let request = Request {
        populations: vec!["target".into()],
        target_population: "target".into(),
        iid_assumption: "iid participants".into(),
        missingness_assumption: "the observed masks are ignorable".into(),
        transport_assumption: None,
        variables: vec![variable("reference"), variable("behavior")],
        rows: vec![row("a", vec![Some(1), Some(1)]), row("b", vec![None, Some(1)])],
        hypotheses: vec![vec![vec![0.4, 0.1, 0.1, 0.4]], vec![vec![0.1, 0.2, 0.2, 0.5]]],
        prior: vec![0.5, 0.5],
        projections: vec![Projection {
            variable: 1,
            level: 1,
            quantity: ScientificQuantityWire::from(&quantity),
        }],
        measurement: None,
    };
    let got = evaluate(&request, &ExecutionContext::for_tests(0)).unwrap();
    let weights = got.law.metadata().weights.as_ref().unwrap();
    assert!((weights[0] - 4.0 / 11.0).abs() < 1e-12 && (weights[1] - 7.0 / 11.0).abs() < 1e-12);
    assert!((got.law.draws()[0] - 0.5).abs() < 1e-12 && (got.law.draws()[1] - 0.7).abs() < 1e-12);
}

// -- two populations, a measurement binding and a decision receipt -------------------------

const CLINIC: [[f64; 4]; 2] = [[0.4, 0.1, 0.1, 0.4], [0.45, 0.05, 0.15, 0.35]];
const TARGET: [[f64; 4]; 2] = [[0.56, 0.14, 0.06, 0.24], [0.36, 0.04, 0.18, 0.42]];
/// Paired calibration participants `(key, reference, recorded)`: three of four true references
/// are recorded as one and three of four false references are recorded as zero.
const CALIBRATION: [(&str, bool, bool); 8] = [
    ("v1", true, true),
    ("v2", true, true),
    ("v3", true, true),
    ("v4", true, false),
    ("v5", false, false),
    ("v6", false, false),
    ("v7", false, false),
    ("v8", false, true),
];
/// Survey participants `(key, recorded)` of the target.
const SURVEY: [(&str, bool); 4] = [("s1", true), ("s2", true), ("s3", false), ("s4", false)];

fn behavior_quantity() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "behavior".into(),
        variable_name: "Behavior".into(),
        role: QuantityRole::Outcome,
        units: "probability".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "probability=1".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn calibration_row(key: &str, reference: bool, recorded: bool) -> Row {
    Row {
        population: "clinic".into(),
        namespace: "calibration".into(),
        key: key.into(),
        values: vec![Some(u16::from(reference)), Some(u16::from(recorded))],
    }
}

fn survey_row(key: &str, recorded: bool) -> Row {
    Row {
        population: "target".into(),
        namespace: "survey".into(),
        key: key.into(),
        values: vec![None, Some(u16::from(recorded))],
    }
}

fn two_population_request(rows: Vec<Row>, measurement: Option<JointMeasurementBinding>) -> Request {
    Request {
        populations: vec!["clinic".into(), "target".into()],
        target_population: "target".into(),
        iid_assumption: "iid participants".into(),
        missingness_assumption: "the observed masks are ignorable".into(),
        transport_assumption: Some("the recorded response law given the reference carries".into()),
        variables: vec![variable("reference"), variable("behavior")],
        rows,
        hypotheses: (0..2).map(|h| vec![CLINIC[h].to_vec(), TARGET[h].to_vec()]).collect(),
        prior: vec![0.5, 0.5],
        projections: vec![Projection {
            variable: 1,
            level: 1,
            quantity: ScientificQuantityWire::from(&behavior_quantity()),
        }],
        measurement,
    }
}

/// Posterior weights of the two hypotheses from the participants' marginal cell sums, written out.
fn hand_weights(terms: impl Fn(usize) -> f64) -> [f64; 2] {
    let (first, second) = (0.5 * terms(0), 0.5 * terms(1));
    [first / (first + second), second / (first + second)]
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn participants_of_two_populations_use_their_own_joint_table() {
    antecedent::evidence_unit!("capability", "structural.finite_joint_observation_decision");
    // Participant a is fully observed in the clinic as (1, 1); participant b is a target
    // participant with behaviour 1 only, so its term is the target mass of behaviour 1.
    let request =
        two_population_request(vec![calibration_row("a", true, true), survey_row("b", true)], None);
    let got = evaluate(&request, &ExecutionContext::for_tests(0)).ok().unwrap();
    let weights = got.law.metadata().weights.as_ref().unwrap();
    let expected = hand_weights(|h| CLINIC[h][3] * (TARGET[h][1] + TARGET[h][3]));
    // 0.4 * 0.38 = 0.152 and 0.35 * 0.46 = 0.161.
    assert!((expected[0] - 0.152 / 0.313).abs() < 1e-12);
    assert!((weights[0] - expected[0]).abs() < 1e-12, "{weights:?}");
    assert!((weights[1] - expected[1]).abs() < 1e-12, "{weights:?}");
    // Only the target population is projected: 0.14 + 0.24 and 0.04 + 0.42.
    assert!((got.law.draws()[0] - 0.38).abs() < 1e-12);
    assert!((got.law.draws()[1] - 0.46).abs() < 1e-12);

    // Two populations need a declared relationship between them.
    let mut undeclared =
        two_population_request(vec![calibration_row("a", true, true), survey_row("b", true)], None);
    undeclared.transport_assumption = None;
    assert!(evaluate(&undeclared, &ExecutionContext::for_tests(0)).is_err());
    // A participant of an undeclared population is refused.
    let mut stray = calibration_row("c", true, true);
    stray.population = "elsewhere".into();
    let strayed = two_population_request(vec![stray, survey_row("b", true)], None);
    assert!(evaluate(&strayed, &ExecutionContext::for_tests(0)).is_err());
}

/// The binary measurement model that the calibration rows reproduce: sensitivity 3/4 and
/// specificity 3/4, each with variance `3/4 * 1/4 / 4`, for the target population.
fn calibration_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "screen".into(),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: "behavior".into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "binary".into(),
        },
        construct: MeasurementVariable {
            id: "reference".into(),
            kind: MeasurementKind::LatentScientific,
            units: "binary".into(),
        },
        binding: MeasurementBinding {
            population_id: "target".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.75,
                specificity: 0.75,
                sensitivity_variance: 0.046_875,
                specificity_variance: 0.046_875,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::ValidationSample {
            sample_id: "clinic-sample".into(),
            units: 8,
        },
    }
}

/// The retained measurement artifact for the survey and calibration rows, bound to the joint model.
fn measurement_binding() -> JointMeasurementBinding {
    let source = BinaryObservationRows {
        namespace: "survey".into(),
        rows: SURVEY.iter().map(|&(key, recorded)| (key.to_owned(), recorded)).collect(),
        validation: Some(BinaryValidationRows {
            namespace: "calibration".into(),
            rows: CALIBRATION
                .iter()
                .map(|&(key, reference, recorded)| (key.to_owned(), reference, recorded))
                .collect(),
        }),
    };
    let context = ExecutionContext::for_tests(0);
    let prepared = StudyBuilder::measurement_model(
        calibration_model(),
        MeasurementAnalysisBinding {
            construct_id: "reference".into(),
            population_id: "target".into(),
            regime_id: "observational".into(),
            arm_id: None,
            representation: RepresentationVersion {
                coordinate_system_id: "scalar".into(),
                version: 1,
            },
            representation_mapping: None,
            assumed_structure: ErrorStructure::NonDifferential,
        },
        MeasurementInput::BinaryPrevalenceRows { source },
        None,
        &context,
    )
    .unwrap();
    let artifact = prepared.estimate(&context).unwrap().export("calibration-survey").unwrap();
    JointMeasurementBinding {
        retained_identity: RetainedArtifactIdentity::of_bytes(&artifact).to_hex(),
        artifact,
        model_identity: prepared.model_identity_hex(),
        reference_variable: 0,
        recorded_variable: 1,
        reference_levels: [0, 1],
        recorded_levels: [0, 1],
        validation_population: "clinic".into(),
    }
}

fn measured_rows() -> Vec<Row> {
    let mut rows: Vec<Row> = CALIBRATION
        .iter()
        .map(|&(key, reference, recorded)| calibration_row(key, reference, recorded))
        .collect();
    rows.extend(SURVEY.iter().map(|&(key, recorded)| survey_row(key, recorded)));
    rows
}

/// Weights from the participants' terms: each calibration participant contributes the clinic
/// cell of its (reference, recorded) pair, each survey participant the target mass of its
/// recorded value.
fn measured_weights() -> [f64; 2] {
    hand_weights(|h| {
        let calibration: f64 = CALIBRATION
            .iter()
            .map(|&(_, reference, recorded)| {
                CLINIC[h][usize::from(reference) * 2 + usize::from(recorded)]
            })
            .product();
        let behaviour_one = TARGET[h][1] + TARGET[h][3];
        let behaviour_zero = TARGET[h][0] + TARGET[h][2];
        calibration * behaviour_one.powi(2) * behaviour_zero.powi(2)
    })
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_measurement_binding_requires_its_rows_and_the_transport_invariance() {
    antecedent::evidence_unit!("capability", "structural.finite_joint_observation_decision");
    use antecedent_core::reason_details::finite_joint_observation as details;
    let binding = measurement_binding();
    let request = two_population_request(measured_rows(), Some(binding.clone()));
    let got = evaluate(&request, &ExecutionContext::for_tests(0)).ok().unwrap();
    let weights = got.law.metadata().weights.as_ref().unwrap();
    let expected = measured_weights();
    // The calibration terms are 0.4^6 * 0.1^2 and 0.35^3 * 0.15 * 0.45^3 * 0.05 and the survey
    // terms 0.38^2 * 0.62^2 and 0.46^2 * 0.54^2, so the weights are about 0.557 and 0.443.
    assert!((expected[0] - 0.557_03).abs() < 1e-5, "{expected:?}");
    assert!((weights[0] - expected[0]).abs() < 1e-12, "{weights:?}");
    assert!((weights[1] - expected[1]).abs() < 1e-12, "{weights:?}");
    assert!((got.law.draws()[0] - 0.38).abs() < 1e-12);
    assert!((got.law.draws()[1] - 0.46).abs() < 1e-12);

    // A hypothesis whose target law gives behaviour 1 the rate 0.6 rather than 0.8 given a true
    // reference does not carry the calibrated recorded-response law.
    let mut broken = request.clone();
    broken.hypotheses[0][1] = vec![0.56, 0.14, 0.12, 0.18];
    let refusal = evaluate(&broken, &ExecutionContext::for_tests(0)).err().expect("refused");
    assert_eq!(refusal.detail, details::TRANSPORT_INVARIANCE, "{refusal}");

    // A survey participant whose recorded value differs from the retained measurement rows.
    let mut flipped = request.clone();
    let survey = flipped.rows.iter_mut().find(|row| row.key == "s1").unwrap();
    survey.values[1] = Some(0);
    let refusal = evaluate(&flipped, &ExecutionContext::for_tests(0)).err().expect("refused");
    assert_eq!(refusal.detail, details::MEASUREMENT_MISMATCH, "{refusal}");

    // A calibration participant whose reference value differs from the retained rows.
    let mut relabelled = request.clone();
    let calibration = relabelled.rows.iter_mut().find(|row| row.key == "v1").unwrap();
    calibration.values[0] = Some(0);
    let refusal = evaluate(&relabelled, &ExecutionContext::for_tests(0)).err().expect("refused");
    assert_eq!(refusal.detail, details::MEASUREMENT_MISMATCH, "{refusal}");

    // A participant the retained measurement names but the joint source does not hold.
    let mut missing = request.clone();
    missing.rows.retain(|row| row.key != "s4");
    assert!(evaluate(&missing, &ExecutionContext::for_tests(0)).is_err());

    // A retained identity that is not the artifact's bytes is refused.
    let mut forged = request;
    forged.measurement.as_mut().unwrap().retained_identity = "0".repeat(64);
    assert!(evaluate(&forged, &ExecutionContext::for_tests(0)).is_err());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_decision_receipt_replays_the_decision_and_refuses_a_changed_binding() {
    antecedent::evidence_unit!("capability", "structural.finite_joint_observation_decision");
    use antecedent_core::reason_details::finite_joint_observation as details;
    let quantity = behavior_quantity();
    // `act` is worth its input and `hold` half of it; with threshold 0.4 only the second
    // hypothesis (0.46) reaches it, so the threshold probability of `act` is its weight.
    let contract = DecisionContract {
        actions: vec![
            DecisionAction {
                id: "hold".into(),
                kind: ActionKind::External,
                inputs: vec![quantity.clone()],
                utility: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.5)),
            },
            DecisionAction {
                id: "act".into(),
                kind: ActionKind::External,
                inputs: vec![quantity],
                utility: UtilityExpr::Input(0),
            },
        ],
        utility_units: "probability".into(),
        criterion: DecisionCriterion::ThresholdProbability { threshold: 0.4 },
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::Maximin,
    };
    let binding = measurement_binding();
    let request = two_population_request(measured_rows(), Some(binding.clone()));
    let ctx = ExecutionContext::for_tests(0);
    let (receipt, result, law) =
        DecisionReceipt::produce(request.clone(), contract, &ctx).ok().unwrap();
    let weights = measured_weights();
    let mean = weights[0] * 0.38 + weights[1] * 0.46;
    assert!((law.metadata().weights.as_ref().unwrap()[1] - weights[1]).abs() < 1e-12);
    assert!((result.actions[1].value - weights[1]).abs() < 1e-12, "{:?}", result.actions[1]);
    assert!((result.actions[1].expected_utility - mean).abs() < 1e-12);
    assert!(result.actions[0].value.abs() < 1e-12);
    assert!((result.actions[0].expected_utility - 0.5 * mean).abs() < 1e-12);
    assert_eq!(receipt.request().measurement.as_ref(), Some(&binding));

    // The retained bytes replay to the same decision when the expected binding is the one sealed.
    let bytes = receipt.to_bytes().ok().unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let (_, replay, replayed_law) =
        DecisionReceipt::consume_expecting(&bytes, &retained, Some(&binding), &ctx).ok().unwrap();
    assert_eq!(replay.verdict, result.verdict);
    assert_eq!(replay.actions.len(), result.actions.len());
    for (again, once) in replay.actions.iter().zip(&result.actions) {
        assert_eq!(again.value.to_bits(), once.value.to_bits());
        assert_eq!(again.expected_utility.to_bits(), once.expected_utility.to_bits());
    }
    assert_eq!(replayed_law.metadata().weights, law.metadata().weights);

    // Changed bytes do not match the retained identity.
    let mut changed = bytes.clone();
    changed.push(0);
    let refusal = DecisionReceipt::consume_expecting(&changed, &retained, Some(&binding), &ctx)
        .err()
        .expect("refused");
    assert_eq!(refusal.detail, details::RECEIPT_MISMATCH);
    // A consumer that expects another measurement binding, or none, refuses the receipt.
    let refusal =
        DecisionReceipt::consume_expecting(&bytes, &retained, None, &ctx).err().expect("refused");
    assert_eq!(refusal.detail, details::RECEIPT_MISMATCH);
    let mut other = binding;
    other.validation_population = "target".into();
    let refusal = DecisionReceipt::consume_expecting(&bytes, &retained, Some(&other), &ctx)
        .err()
        .expect("refused");
    assert_eq!(refusal.detail, details::RECEIPT_MISMATCH);
}
