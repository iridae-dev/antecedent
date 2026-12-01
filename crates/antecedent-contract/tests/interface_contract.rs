//! Interface contracts: what is decided from declarations alone, before any
//! number is computed.
//!
//! Every expectation is a hand-enumerated outcome of the rule it names: which
//! dimensions of two quantities differ, which operations a producer lacks,
//! which path closes a cycle.

use std::collections::BTreeSet;

use antecedent_contract::interface_contract::{
    CalibrationRequirement, CalibrationStatus, ComponentConnection, ConsumedPort,
    ContractOperation, InterfaceContract, ProducedPort, SupportDomain, check_composition,
    operations_of_capabilities,
};
use antecedent_contract::{
    DistributionMeaning, ExternalCapability, QuantityRole, ScientificQuantity,
};

fn quantity(units: &str, population: &str, regime: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "schema:systolic".into(),
        variable_name: "systolic".into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: population.into(),
        regime_id: regime.into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

#[test]
fn support_containment_is_decided_by_declared_domains() {
    let unit = SupportDomain::interval(0.0, 1.0);
    // Producer domain inside the consumer's domain connects.
    assert!(SupportDomain::Real.accepts(&unit));
    assert!(SupportDomain::NonNegative.accepts(&unit));
    assert!(SupportDomain::NonNegative.accepts(&SupportDomain::Binary));
    assert!(unit.accepts(&SupportDomain::Binary));
    assert!(SupportDomain::interval(-1.0, 2.0).accepts(&unit));
    // A wider producer domain does not.
    assert!(!unit.accepts(&SupportDomain::Real));
    assert!(!unit.accepts(&SupportDomain::NonNegative));
    assert!(!SupportDomain::Binary.accepts(&unit));
    assert!(!SupportDomain::interval(-1.0, 0.5).accepts(&unit));
    assert!(!SupportDomain::NonNegative.accepts(&SupportDomain::interval(-0.5, 1.0)));
    let a_b = SupportDomain::Categorical { levels: vec!["a".into(), "b".into()] };
    let a = SupportDomain::Categorical { levels: vec!["a".into()] };
    assert!(a_b.accepts(&a));
    assert!(!a.accepts(&a_b));
    assert!(!SupportDomain::Real.accepts(&a));
    assert!(!SupportDomain::interval(1.0, 0.0).is_well_formed());
    assert!(!SupportDomain::interval(f64::NAN, 1.0).is_well_formed());
}

fn passthrough(name: &str, calibration: Option<CalibrationStatus>) -> InterfaceContract {
    let mut output = ProducedPort::new(
        "out",
        quantity("mmHg", "adults", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Real,
        [ContractOperation::Mean],
    );
    if let Some(status) = calibration {
        output = output.with_calibration(status);
    }
    InterfaceContract {
        component: name.into(),
        produces: vec![output],
        consumes: vec![ConsumedPort::new(
            "in",
            quantity("mmHg", "adults", "do(a=1)"),
            "estimand:ate",
            SupportDomain::Real,
            [ContractOperation::Mean],
        )],
    }
}

fn link(from: &str, to: &str) -> ComponentConnection {
    ComponentConnection::new(from, "out", to, "in")
}

#[test]
fn inherited_calibration_resolves_against_the_upstream_that_holds_it() {
    let measured = |record: &str| {
        let mut contract = passthrough("a", None);
        contract.consumes.clear();
        contract.produces = vec![
            ProducedPort::new(
                "out",
                quantity("mmHg", "adults", "do(a=1)"),
                "estimand:ate",
                SupportDomain::Real,
                [ContractOperation::Interval],
            )
            .with_uncertainty(DistributionMeaning::EstimatorSampling)
            .with_calibration(CalibrationStatus::Measured { record_id: record.into() }),
        ];
        contract
    };
    let interval_in = |name: &str, require: bool| {
        let mut port = ConsumedPort::new(
            "in",
            quantity("mmHg", "adults", "do(a=1)"),
            "estimand:ate",
            SupportDomain::Real,
            [ContractOperation::Interval],
        )
        .with_uncertainty(DistributionMeaning::EstimatorSampling);
        if require {
            port = port.with_calibration(CalibrationRequirement::Measured);
        }
        let mut contract = passthrough(name, None);
        contract.consumes = vec![port];
        contract.produces = vec![
            ProducedPort::new(
                "out",
                quantity("mmHg", "adults", "do(a=1)"),
                "estimand:ate",
                SupportDomain::Real,
                [ContractOperation::Interval],
            )
            .with_uncertainty(DistributionMeaning::EstimatorSampling)
            .with_calibration(CalibrationStatus::Inherited { input: "in".into() }),
        ];
        contract
    };
    let sink = {
        let mut contract = interval_in("sink", true);
        contract.produces.clear();
        contract
    };
    let wires = [link("a", "mid"), link("mid", "sink")];
    // Measured upstream: the inherited output resolves to the same record.
    let composed =
        check_composition(&[measured("rec-7"), interval_in("mid", true), sink.clone()], &wires)
            .expect("holds");
    let mid_to_sink = composed.connections.iter().find(|c| c.consumer == "sink").expect("edge");
    assert_eq!(mid_to_sink.calibration, CalibrationStatus::Measured { record_id: "rec-7".into() });

    // An upstream that no longer holds a measured record: the composition holds and the
    // downstream connection carries the calibration status the upstream holds.
    let mut not_measured = measured("rec-7");
    not_measured.produces[0].calibration = CalibrationStatus::NotMeasured;
    let composed = check_composition(&[not_measured, interval_in("mid", false), sink], &wires)
        .expect("calibration annotates and never refuses");
    let mid_to_sink = composed.connections.iter().find(|c| c.consumer == "sink").expect("edge");
    assert_eq!(mid_to_sink.calibration, CalibrationStatus::NotMeasured);
}

#[test]
fn provider_capabilities_disclose_operations_one_to_one() {
    let operations = operations_of_capabilities(&[
        ExternalCapability::Mean,
        ExternalCapability::Cdf,
        ExternalCapability::Quantile,
        ExternalCapability::Sample,
        ExternalCapability::Conditional,
    ]);
    assert_eq!(
        operations,
        BTreeSet::from([ContractOperation::Mean, ContractOperation::Law, ContractOperation::Draws])
    );
    // A mean does not disclose a law, and a law does not disclose draws.
    assert!(
        !operations_of_capabilities(&[ExternalCapability::Mean]).contains(&ContractOperation::Law)
    );
    assert!(
        !operations_of_capabilities(&[ExternalCapability::Cdf]).contains(&ContractOperation::Draws)
    );
}
