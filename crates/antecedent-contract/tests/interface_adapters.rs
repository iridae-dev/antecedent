//! Mechanisms, bridges and measurement models as instances of the one
//! interface-contract schema, decided by the one connection check; and the
//! evidence-ledger overlap that replaces identity-string equality wherever a
//! dependence is judged.
//!
//! Every expectation is a hand-enumerated outcome of the rule it names. A
//! connection is decided from declarations alone: no number is computed.

use std::collections::BTreeSet;

use antecedent_contract::interface_contract::{
    CalibrationStatus, ComponentConnection, ConsumedPort, ContractOperation,
    EvidenceBasis, InterfaceContract, PortFacts, SupportDomain, check_composition,
};
use antecedent_contract::measurement::{
    MEASUREMENT_CONSTRUCT_PORT, MEASUREMENT_INDICATOR_PORT, MeasurementInterfaceBasis,
    measurement_interface_contract,
};
use antecedent_contract::{
    ExternalRefusal, QuantityRole, ScientificQuantity,
};
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};

const MODEL_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn q(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: "mmHg".into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn details(refusals: &[ExternalRefusal]) -> Vec<&str> {
    refusals.iter().map(|r| r.detail.as_str()).collect()
}

// -- the chain: mechanism -> bridge -> callback ---------------------------------------------------

// -- measurement model --------------------------------------------------------------------------

fn clinic_model() -> MeasurementModel {
    MeasurementModel {
        model_id: "screening-flag".into(),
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
            population_id: "clinic-a".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity: 0.9,
                specificity: 0.8,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: RepresentationVersion { coordinate_system_id: "scalar".into(), version: 1 },
        evidence: ParameterEvidence::Declared { declarer: "lab".into() },
    }
}

fn disease(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        units: "binary".into(),
        functional_id: "prevalence".into(),
        regime_id: "observational".into(),
        ..q(variable, population)
    }
}

fn measurement_basis() -> MeasurementInterfaceBasis {
    MeasurementInterfaceBasis {
        indicator: PortFacts::new(SupportDomain::Binary),
        construct: PortFacts::new(SupportDomain::Real),
        operations: BTreeSet::from([ContractOperation::Mean]),
        calibration: None,
        evidence: EvidenceBasis::Undeclared,
    }
}

#[test]
fn a_measurement_model_is_produced_under_its_identity_and_consumers_state_the_model_they_rely_on() {
    let model = clinic_model();
    let identity = model.identities().model.to_hex();
    let contract = measurement_interface_contract(
        "screening_correction",
        &model,
        &disease("schema:flag", "clinic-a"),
        &disease("construct:disease", "clinic-a"),
        &measurement_basis(),
    )
    .expect("the quantities are the model's");
    assert_eq!(contract.consumes[0].name, MEASUREMENT_INDICATOR_PORT);
    let produced = contract.produced(MEASUREMENT_CONSTRUCT_PORT).expect("construct port");
    assert_eq!(produced.measurement_models, BTreeSet::from([identity.clone()]));
    assert_eq!(produced.calibration, CalibrationStatus::PointOnly);

    let consumer = |models: &str| InterfaceContract {
        component: "decision".into(),
        produces: Vec::new(),
        consumes: vec![
            ConsumedPort::new(
                "disease",
                disease("construct:disease", "clinic-a"),
                "construct:disease",
                SupportDomain::Real,
                [ContractOperation::Mean],
            )
            .with_measurement_models([models.to_owned()]),
        ],
    };
    let connect = |decision: InterfaceContract| {
        check_composition(
            &[contract.clone(), decision],
            &[ComponentConnection::new(
                "screening_correction",
                MEASUREMENT_CONSTRUCT_PORT,
                "decision",
                "disease",
            )],
        )
    };
    connect(consumer(&identity)).expect("relies on exactly this model");
    let refusals = connect(consumer(MODEL_B)).expect_err("relies on another model");
    assert_eq!(
        details(&refusals),
        vec![antecedent_core::reason_details::interface_contract::MEASUREMENT_ASSUMPTION_MISMATCH]
    );
}

// -- evidence ledger overlap ----------------------------------------------------------------------

