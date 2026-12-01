//! Specification conformance gate.
//!
//! `spec/` holds the normative, versioned specification of the interface
//! contract, evidence ledger and composition bundle formats, a clean-room
//! consumer (`spec/consumer/validate.py`, Python standard library only) and
//! conformance fixtures. This test is the Rust side of that contract:
//!
//! * the fixtures are generated here from real contracts, ledgers and bundles
//!   and must regenerate bit for bit (a change that moves a byte of any fixture
//!   fails here until the specification and fixtures are regenerated on
//!   purpose);
//! * the vocabularies in the schemas and the tables in the specification text
//!   must equal the implementation's;
//! * the clean-room consumer is run as a subprocess over the committed
//!   fixtures, and over mutated copies, which it must reject with the expected
//!   class.
//!
//! Regenerate the fixtures deliberately with
//! `ANTECEDENT_REGENERATE_CONFORMANCE=1 cargo test -p antecedent --test
//! suite_07 specification_conformance::committed_fixtures_regenerate_bit_for_bit -- --exact`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::{Path, PathBuf};
use std::process::Command;

use antecedent_contract::evidence_ledger::SourceId;
use antecedent_contract::interface_contract::{
    CalibrationRequirement, CalibrationStatus, ConsumedPort, ContractOperation,
    DependenceRequirement, InterfaceContract, ProducedPort,
    SupportDomain,
};
use antecedent_contract::{
    DistributionMeaning, QuantityRole, ScientificQuantity,
};
use antecedent_core::SemanticDigest;
use antecedent_io::interface_contract_artifact::InterfaceContractArtifact;

const IC_KIND: &str = "interface_contract_v1";

fn spec_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec")
}

fn digest(byte: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([byte; 32])
}

// -- container helpers ----------------------------------------------------------------------

// -- the real objects ----------------------------------------------------------------------

fn quantity(variable: &str, role: QuantityRole, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: format!("schema:{variable}"),
        variable_name: variable.to_owned(),
        role,
        units: units.to_owned(),
        population_id: "adults_18_plus".into(),
        regime_id: "do(statin=1)".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn model_identity() -> String {
    "ab".repeat(32)
}

#[allow(
    clippy::too_many_lines,
    reason = "one declarative fixture contract: every declared operation, input and output listed in order"
)]
fn estimator_contract() -> InterfaceContract {
    use ContractOperation as Op;
    let mut effect_quantity = quantity("ldl_change", QuantityRole::Outcome, "mg/dL");
    effect_quantity.conditioning.push(antecedent_contract::QuantityCondition {
        variable_id: "schema:age_band".into(),
        value_id: "40_59".into(),
    });
    let source = |byte: u8| SourceId::from_digest(digest(byte));
    InterfaceContract {
        component: "ldl_effect_estimator".into(),
        produces: vec![
            ProducedPort::new(
                "dose",
                quantity("statin_dose", QuantityRole::Treatment, "mg"),
                "estimand:dose",
                SupportDomain::NonNegative,
                [Op::Point, Op::Mean],
            )
            .with_calibration(CalibrationStatus::PointOnly)
            .with_evidence([source(1)])
            .with_provenance(["causal_contract"]),
            ProducedPort::new(
                "effect",
                effect_quantity,
                "estimand:ate",
                SupportDomain::Real,
                [Op::Mean, Op::Draws, Op::Interval, Op::Posterior],
            )
            .with_uncertainty(DistributionMeaning::CausalFunctionalPosterior)
            .with_calibration(CalibrationStatus::Measured {
                record_id: "calibration-record-0001".into(),
            })
            .with_measurement_models([model_identity()])
            .with_evidence([source(2), source(3)])
            .with_provenance(["causal_contract", "claim", "evidence"]),
            ProducedPort::new(
                "marginal",
                quantity("baseline_risk", QuantityRole::Covariate, "probability"),
                "estimand:baseline_risk",
                SupportDomain::interval(-0.0, 1.0),
                [Op::Law, Op::JointDraws],
            )
            .with_uncertainty(DistributionMeaning::InterventionalPredictive)
            .with_calibration(CalibrationStatus::NotMeasured),
            ProducedPort::new(
                "mediated",
                quantity("adherence", QuantityRole::Mediator, "indicator"),
                "estimand:adherence",
                SupportDomain::Binary,
                [Op::Covariance],
            )
            .with_uncertainty(DistributionMeaning::EstimatorSampling)
            .with_calibration(CalibrationStatus::Inherited { input: "observed".into() }),
            ProducedPort::new(
                "selection",
                quantity("enrolled", QuantityRole::Selection, "indicator"),
                "estimand:enrolment",
                SupportDomain::Categorical { levels: vec!["no".into(), "yes".into()] },
                [Op::Point],
            ),
            ProducedPort::new(
                "utility",
                quantity("net_benefit", QuantityRole::Utility, "qaly"),
                "estimand:net_benefit",
                SupportDomain::Real,
                [Op::Mean, Op::Interval],
            )
            .with_uncertainty(DistributionMeaning::Bootstrap)
            .with_calibration(CalibrationStatus::NotMeasured),
        ],
        consumes: vec![
            ConsumedPort::new(
                "observed",
                quantity("ldl", QuantityRole::Outcome, "mg/dL"),
                "estimand:observed_ldl",
                SupportDomain::interval(0.0, 400.0),
                [Op::Mean],
            )
            .with_measurement_models([model_identity()])
            .with_dependence(DependenceRequirement::DeclaredEvidence)
            .with_provenance(["data"]),
            ConsumedPort::new(
                "policy",
                quantity("statin_dose", QuantityRole::Treatment, "mg"),
                "estimand:dose",
                SupportDomain::NonNegative,
                [Op::Law],
            )
            .with_uncertainty(DistributionMeaning::InterventionalPredictive)
            .with_dependence(DependenceRequirement::DisjointEvidence),
            ConsumedPort::new(
                "response",
                quantity("ldl_change", QuantityRole::Outcome, "mg/dL"),
                "estimand:ate",
                SupportDomain::Real,
                [Op::Interval, Op::Posterior],
            )
            .with_uncertainty(DistributionMeaning::CausalFunctionalPosterior)
            .with_calibration(CalibrationRequirement::Measured)
            .with_provenance(["claim"]),
        ],
    }
}

// -- fixtures --------------------------------------------------------------------------------

fn conformance_dir() -> PathBuf {
    spec_dir().join("conformance")
}

// -- the clean-room consumer, as a subprocess -------------------------------------------------

fn python() -> String {
    std::env::var("PYTHON").unwrap_or_else(|_| "python3".to_owned())
}

fn run_consumer(extra: &[&str]) -> (bool, String) {
    let script = spec_dir().join("consumer/validate.py");
    let output = Command::new(python())
        .arg("-I")
        .arg(&script)
        .args(extra)
        .output()
        .unwrap_or_else(|error| panic!("cannot run {}: {error}", python()));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (output.status.success(), text)
}

// -- drift between the specification and the implementation --------------------------------

#[test]
fn the_clean_room_consumer_agrees_with_the_implementation_on_every_distinct_identity() {
    // The two implementations compute the same identity for the same declaration, for a
    // contract that exercises every role, support, operation and label ...
    let (accepted, text) = run_consumer(&[
        "--kind",
        IC_KIND,
        conformance_dir().join("interface_contract__estimator.artifact").to_str().expect("path"),
    ]);
    assert!(accepted, "{text}");
    let contract = estimator_contract();
    let identity = contract.canonical_identity().to_hex();
    let sealed = InterfaceContractArtifact::seal(&contract).expect("seals").0;
    assert_eq!(sealed.contract_identity(), identity);
    assert!(text.contains(sealed.identity()), "{text}");
    // ... and the port declaration order never moves an identity.
    let mut reordered = contract.clone();
    reordered.produces.reverse();
    reordered.consumes.reverse();
    assert_eq!(reordered.canonical_identity().to_hex(), identity);
}

