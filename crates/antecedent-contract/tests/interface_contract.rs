//! Interface contracts: what is decided from declarations alone, before any
//! number is computed.
//!
//! Every expectation is a hand-enumerated outcome of the rule it names: which
//! dimensions of two quantities differ, which operations a producer lacks,
//! which path closes a cycle.

use std::collections::{BTreeMap, BTreeSet};

use antecedent_contract::ExternalRefusal;
use antecedent_contract::evidence_ledger::SourceId;
use antecedent_contract::interface_contract::{
    CalibrationRequirement, CalibrationStatus, ComponentConnection, ConsumedPort,
    ContractOperation, InterfaceContract, ProducedPort, SupportDomain, check_composition,
    operations_of_capabilities, resolve_inherited_calibration,
};
use antecedent_contract::interface_contract::{
    DependenceRequirement, UncertaintyParadigm, check_connection,
};
use antecedent_contract::{
    DistributionMeaning, ExternalCapability, QuantityRole, ScientificQuantity,
};
use antecedent_core::SemanticDigest;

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
    let held = [measured("rec-7"), interval_in("mid", true), sink.clone()];
    let by_name: BTreeMap<&str, &InterfaceContract> =
        held.iter().map(|contract| (contract.component.as_str(), contract)).collect();
    let mut refusals = Vec::new();
    let effective =
        resolve_inherited_calibration(&["a", "mid", "sink"], &by_name, &wires, &mut refusals);
    assert!(refusals.is_empty());
    assert_eq!(
        effective.get(&("a", "out")),
        Some(&CalibrationStatus::Measured { record_id: "rec-7".into() })
    );
    assert_eq!(
        effective.get(&("mid", "out")),
        Some(&CalibrationStatus::Measured { record_id: "rec-7".into() })
    );
    let mut mean_only = interval_in("mid", false);
    mean_only.produces[0].operations.clear();
    mean_only.produces[0].operations.insert(ContractOperation::Mean);
    let refused_ports = [measured("rec-7"), mean_only];
    let by_name: BTreeMap<&str, &InterfaceContract> =
        refused_ports.iter().map(|contract| (contract.component.as_str(), contract)).collect();
    let mut refusals = Vec::new();
    let mean_wire = [link("a", "mid")];
    let effective =
        resolve_inherited_calibration(&["a", "mid"], &by_name, &mean_wire, &mut refusals);
    assert_eq!(refusals.len(), 1);
    assert_eq!(effective.get(&("mid", "out")), Some(&CalibrationStatus::NotMeasured));
    assert_eq!(
        effective.get(&("a", "out")),
        Some(&CalibrationStatus::Measured { record_id: "rec-7".into() })
    );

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

const MODEL_A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

const MODEL_B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";

fn source(byte: u8) -> SourceId {
    SourceId::from_digest(SemanticDigest::from_bytes([byte; 32]))
}

fn produced(operations: &[ContractOperation]) -> ProducedPort {
    ProducedPort::new(
        "effect",
        quantity("mmHg", "adults", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Real,
        operations.iter().copied(),
    )
}

fn consumed(operations: &[ContractOperation]) -> ConsumedPort {
    ConsumedPort::new(
        "effect",
        quantity("mmHg", "adults", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Real,
        operations.iter().copied(),
    )
}

fn producer_of(port: ProducedPort) -> InterfaceContract {
    InterfaceContract { component: "estimator".into(), produces: vec![port], consumes: vec![] }
}

fn consumer_of(port: ConsumedPort) -> InterfaceContract {
    InterfaceContract { component: "decision".into(), produces: vec![], consumes: vec![port] }
}

fn details(refusals: &[ExternalRefusal]) -> Vec<&str> {
    refusals.iter().map(|r| r.detail.as_str()).collect()
}

fn check(
    producer: &InterfaceContract,
    consumer: &InterfaceContract,
) -> Result<(), Vec<ExternalRefusal>> {
    let produced = producer.produces[0].name.as_str();
    let consumed = consumer.consumes[0].name.as_str();
    check_connection(producer, produced, consumer, consumed).map(|_| ())
}

#[test]
fn categorical_support_admission_and_connections_follow_level_sets() {
    let support = |mask: u8| SupportDomain::Categorical {
        levels: ["a", "b", "c"]
            .into_iter()
            .enumerate()
            .filter(|(index, _)| mask & (1_u8 << *index) != 0)
            .map(|(_, label)| label.to_owned())
            .collect(),
    };
    let mut identities = Vec::new();
    for mask in 1_u8..8 {
        let mut output = produced(&[ContractOperation::Point]);
        output.support = support(mask);
        let contract = producer_of(output);
        contract.validate().unwrap();
        identities.push((mask, contract.canonical_identity()));
        for accepts in 1_u8..8 {
            let mut input = consumed(&[ContractOperation::Point]);
            input.support = support(accepts);
            let consumer = consumer_of(input);
            assert_eq!(
                check(&contract, &consumer).is_ok(),
                mask & !accepts == 0,
                "produced={mask} accepted={accepts}"
            );
        }
    }
    for (mask, identity) in &identities {
        for (other_mask, other_identity) in &identities {
            assert_eq!(mask == other_mask, identity == other_identity);
        }
    }
    for labels in [vec!["b", "a"], vec!["a", "a"], vec![""], vec![]] {
        let mut port = produced(&[ContractOperation::Point]);
        port.support =
            SupportDomain::Categorical { levels: labels.into_iter().map(str::to_owned).collect() };
        let refusal = producer_of(port).validate().unwrap_err();
        assert_eq!(
            refusal.detail,
            antecedent_core::reason_details::interface_contract::INVALID_SUPPORT
        );
    }
}

#[test]
fn compatible_pair_connects_and_carries_what_the_producer_holds() {
    let producer = producer_of(
        produced(&[
            ContractOperation::Point,
            ContractOperation::Mean,
            ContractOperation::Interval,
            ContractOperation::Posterior,
        ])
        .with_uncertainty(DistributionMeaning::CausalFunctionalPosterior)
        .with_calibration(CalibrationStatus::Measured { record_id: "cal-0001".into() })
        .with_measurement_models([MODEL_A])
        .with_evidence([source(1), source(2)])
        .with_provenance(["causal_contract", "claim"]),
    );
    let consumer = consumer_of(
        consumed(&[ContractOperation::Mean, ContractOperation::Posterior])
            .with_uncertainty(DistributionMeaning::CausalFunctionalPosterior)
            .with_calibration(CalibrationRequirement::Measured)
            .with_measurement_models([MODEL_A])
            .with_dependence(DependenceRequirement::DeclaredEvidence)
            .with_provenance(["causal_contract"]),
    );
    let connection = check_connection(&producer, "effect", &consumer, "effect").expect("connects");
    assert_eq!(
        connection.operations,
        BTreeSet::from([ContractOperation::Mean, ContractOperation::Posterior])
    );
    assert_eq!(connection.calibration.label(), "measured");
    assert_eq!(
        connection.calibration,
        CalibrationStatus::Measured { record_id: "cal-0001".into() }
    );
    assert_eq!(
        connection
            .uncertainty
            .map(antecedent_contract::interface_contract::UncertaintyMeaning::paradigm),
        Some(UncertaintyParadigm::Posterior)
    );
    // The same declarations decide the same connection, with the same identity.
    let again = check_connection(&producer, "effect", &consumer, "effect").expect("connects");
    assert_eq!(connection.identity, again.identity);
}

#[test]
fn matching_names_units_and_shape_but_another_population_and_a_mean_for_a_law_refuse() {
    // Same variable name, same units, same dtype and shape: only the population
    // differs, and the producer offers a mean where the consumer needs a law.
    let producer = producer_of(ProducedPort::new(
        "effect",
        quantity("mmHg", "trial_cohort", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Real,
        [ContractOperation::Point, ContractOperation::Mean],
    ));
    let consumer = consumer_of(
        consumed(&[ContractOperation::Law])
            .with_uncertainty(DistributionMeaning::InterventionalPredictive),
    );
    let refusals = check(&producer, &consumer).expect_err("scientifically incompatible");
    let codes: Vec<&str> = refusals.iter().map(|r| r.code).collect();
    assert_eq!(
        details(&refusals),
        [
            antecedent_core::reason_details::interface_contract::POPULATION_MISMATCH,
            antecedent_core::reason_details::interface_contract::OPERATION_UNAVAILABLE,
            antecedent_core::reason_details::interface_contract::UNCERTAINTY_MEANING_MISSING,
        ]
    );
    assert_eq!(
        codes,
        [
            "interface_contract_quantity_mismatch",
            "interface_contract_operation_unavailable",
            "interface_contract_uncertainty_mismatch",
        ]
    );
    let population = &refusals[0];
    assert_eq!(population.expected.as_deref(), Some("adults"));
    assert_eq!(population.supplied.as_deref(), Some("trial_cohort"));
    let operation = &refusals[1];
    assert_eq!(operation.offending.as_deref(), Some("law"));
    assert_eq!(operation.supplied.as_deref(), Some("point,mean"));
    for refusal in &refusals {
        assert_eq!(refusal.validate(), Ok(()), "{refusal:?}");
        assert!(refusal.remedy.is_some_and(|text| !text.is_empty()));
    }
}

#[test]
fn every_quantity_dimension_is_reported_separately() {
    let mut other = quantity("lb", "children", "observational");
    other.horizon = 2;
    other.functional_id = "risk".into();
    other.transform_id = "log".into();
    other.variable_id = "schema:diastolic".into();
    let producer = producer_of(ProducedPort::new(
        "effect",
        other,
        "estimand:att",
        SupportDomain::NonNegative,
        [ContractOperation::Mean],
    ));
    let consumer = consumer_of(ConsumedPort::new(
        "effect",
        quantity("mmHg", "adults", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Binary,
        [ContractOperation::Mean],
    ));
    let refusals = check(&producer, &consumer).expect_err("refused");
    assert_eq!(
        details(&refusals),
        [
            antecedent_core::reason_details::interface_contract::VARIABLE_MISMATCH,
            antecedent_core::reason_details::interface_contract::UNITS_MISMATCH,
            antecedent_core::reason_details::interface_contract::POPULATION_MISMATCH,
            antecedent_core::reason_details::interface_contract::REGIME_MISMATCH,
            antecedent_core::reason_details::interface_contract::HORIZON_MISMATCH,
            antecedent_core::reason_details::interface_contract::FUNCTIONAL_MISMATCH,
            antecedent_core::reason_details::interface_contract::TRANSFORM_MISMATCH,
            antecedent_core::reason_details::interface_contract::SEMANTIC_IDENTITY_MISMATCH,
            antecedent_core::reason_details::interface_contract::SUPPORT_MISMATCH,
        ]
    );
}

#[test]
fn measurement_assumptions_must_agree_as_sets_of_model_identities() {
    let base = produced(&[ContractOperation::Mean]);
    let want_a = consumed(&[ContractOperation::Mean]).with_measurement_models([MODEL_A]);
    let producer_b = producer_of(base.clone().with_measurement_models([MODEL_B]));
    let refusals = check(&producer_b, &consumer_of(want_a.clone())).expect_err("model differs");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::MEASUREMENT_ASSUMPTION_MISMATCH]
    );
    assert_eq!(refusals[0].expected.as_deref(), Some(MODEL_A));
    assert_eq!(refusals[0].supplied.as_deref(), Some(MODEL_B));
    // An uncorrected producer does not satisfy a consumer that needs the model.
    assert!(check(&producer_of(base.clone()), &consumer_of(want_a.clone())).is_err());
    // And an equal set connects.
    assert!(
        check(&producer_of(base.with_measurement_models([MODEL_A])), &consumer_of(want_a)).is_ok()
    );
}

#[test]
fn undeclared_dependence_is_refused_where_the_consumer_needs_it_declared() {
    let producer = producer_of(produced(&[ContractOperation::Mean]));
    let consumer = consumer_of(
        consumed(&[ContractOperation::Mean])
            .with_dependence(DependenceRequirement::DeclaredEvidence),
    );
    let refusals = check(&producer, &consumer).expect_err("dependence unknown");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::DEPENDENCE_UNKNOWN]
    );
    assert_eq!(refusals[0].code, "interface_contract_assumption_mismatch");
    let declared = producer_of(produced(&[ContractOperation::Mean]).with_evidence([source(7)]));
    assert!(check(&declared, &consumer).is_ok());
}

#[test]
fn posterior_and_sampling_uncertainty_are_not_interchangeable() {
    // The consumer needs a posterior; the producer offers a sampling interval.
    let producer = producer_of(
        produced(&[ContractOperation::Interval])
            .with_uncertainty(DistributionMeaning::EstimatorSampling),
    );
    let consumer = consumer_of(
        consumed(&[ContractOperation::Posterior])
            .with_uncertainty(DistributionMeaning::CausalFunctionalPosterior),
    );
    let refusals = check(&producer, &consumer).expect_err("refused");
    assert_eq!(
        details(&refusals),
        [
            antecedent_core::reason_details::interface_contract::OPERATION_UNAVAILABLE,
            antecedent_core::reason_details::interface_contract::UNCERTAINTY_PARADIGM_MISMATCH,
        ]
    );
    assert_eq!(refusals[1].expected.as_deref(), Some("posterior"));
    assert_eq!(refusals[1].supplied.as_deref(), Some("sampling"));

    // Within one paradigm, a posterior over parameters is not one over the functional.
    let parameters = producer_of(
        produced(&[ContractOperation::Posterior])
            .with_uncertainty(DistributionMeaning::ParameterPosterior),
    );
    let refusals = check(&parameters, &consumer).expect_err("meaning differs");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::UNCERTAINTY_MEANING_MISMATCH]
    );
    assert_eq!(refusals[0].expected.as_deref(), Some("causal_functional_posterior"));
    assert_eq!(refusals[0].supplied.as_deref(), Some("parameter_posterior"));
}

#[test]
fn measured_calibration_is_carried_never_raised() {
    let consumer = consumer_of(
        consumed(&[ContractOperation::Interval])
            .with_uncertainty(DistributionMeaning::EstimatorSampling)
            .with_calibration(CalibrationRequirement::Measured),
    );
    for status in [CalibrationStatus::None, CalibrationStatus::NotMeasured] {
        let label = status.label();
        let producer = producer_of(
            produced(&[ContractOperation::Interval])
                .with_uncertainty(DistributionMeaning::EstimatorSampling)
                .with_calibration(status),
        );
        // The consumer is served, and the connection says what the producer holds.
        let connection = check_connection(&producer, "effect", &consumer, "effect")
            .expect("calibration annotates and never refuses");
        assert_eq!(connection.calibration.label(), label);
    }
    // An inherited label cannot be resolved from a pair.
    let inheriting = InterfaceContract {
        component: "estimator".into(),
        consumes: vec![consumed(&[ContractOperation::Mean])],
        produces: vec![
            produced(&[ContractOperation::Interval])
                .with_uncertainty(DistributionMeaning::EstimatorSampling)
                .with_calibration(CalibrationStatus::Inherited { input: "effect".into() }),
        ],
    };
    let connection = check_connection(&inheriting, "effect", &consumer, "effect")
        .expect("an inherited label a pair cannot resolve is carried as not measured");
    assert_eq!(connection.calibration, CalibrationStatus::NotMeasured);
    // A producer that holds a measured record connects, and the connection keeps its label.
    let measured = producer_of(
        produced(&[ContractOperation::Interval])
            .with_uncertainty(DistributionMeaning::EstimatorSampling)
            .with_calibration(CalibrationStatus::Measured { record_id: "rec".into() }),
    );
    assert!(check(&measured, &consumer).is_ok());
}

#[test]
fn point_only_stays_point_only_across_a_connection() {
    let producer = producer_of(
        produced(&[ContractOperation::Point, ContractOperation::Mean])
            .with_calibration(CalibrationStatus::PointOnly),
    );
    let consumer = consumer_of(consumed(&[ContractOperation::Mean]));
    let connection = check_connection(&producer, "effect", &consumer, "effect").expect("connects");
    assert_eq!(connection.calibration, CalibrationStatus::PointOnly);
    assert!(connection.uncertainty.is_none());
}

#[test]
fn malformed_declarations_are_refused_with_their_own_detail() {
    let valid = produced(&[ContractOperation::Mean]);
    let mut contract = producer_of(valid.clone());
    assert_eq!(contract.validate(), Ok(()));

    let mut cases: Vec<(InterfaceContract, &str)> = Vec::new();
    // An interval with no stated meaning.
    contract.produces[0].operations.insert(ContractOperation::Interval);
    cases.push((
        contract.clone(),
        antecedent_core::reason_details::interface_contract::UNCERTAINTY_MEANING_REQUIRED,
    ));
    // A meaning stated where nothing carries uncertainty.
    cases.push((
        producer_of(valid.clone().with_uncertainty(DistributionMeaning::Bootstrap)),
        antecedent_core::reason_details::interface_contract::UNCERTAINTY_MEANING_UNUSED,
    ));
    // A posterior operation with a sampling meaning.
    cases.push((
        producer_of(
            produced(&[ContractOperation::Posterior])
                .with_uncertainty(DistributionMeaning::EstimatorSampling),
        ),
        antecedent_core::reason_details::interface_contract::POSTERIOR_WITHOUT_POSTERIOR_MEANING,
    ));
    // Point-only beside an interval.
    cases.push((
        producer_of(
            produced(&[ContractOperation::Interval])
                .with_uncertainty(DistributionMeaning::Bootstrap)
                .with_calibration(CalibrationStatus::PointOnly),
        ),
        antecedent_core::reason_details::interface_contract::POINT_ONLY_WITH_UNCERTAINTY,
    ));
    // Measured calibration with no record id, and with no interval operation.
    cases.push((
        producer_of(
            produced(&[ContractOperation::Interval])
                .with_uncertainty(DistributionMeaning::Bootstrap)
                .with_calibration(CalibrationStatus::Measured { record_id: " ".into() }),
        ),
        antecedent_core::reason_details::interface_contract::CALIBRATION_RECORD_BLANK,
    ));
    cases.push((
        producer_of(
            valid.clone().with_calibration(CalibrationStatus::Measured { record_id: "r".into() }),
        ),
        antecedent_core::reason_details::interface_contract::CALIBRATION_WITHOUT_INTERVAL,
    ));
    // Inheritance from a port the component does not consume.
    cases.push((
        producer_of(
            valid
                .clone()
                .with_calibration(CalibrationStatus::Inherited { input: "missing".into() }),
        ),
        antecedent_core::reason_details::interface_contract::INHERITED_INPUT_UNKNOWN,
    ));
    // An identity that is not a lowercase hex digest.
    cases.push((
        producer_of(valid.clone().with_measurement_models(["not-a-digest"])),
        antecedent_core::reason_details::interface_contract::INVALID_DIGEST,
    ));
    cases.push((
        producer_of(valid.clone().with_provenance(["not_a_stage"])),
        antecedent_core::reason_details::interface_contract::UNKNOWN_PROVENANCE_STAGE,
    ));
    // A quantity with no units, an unordered interval, no operations.
    let mut no_units = valid.clone();
    no_units.quantity.units.clear();
    cases.push((
        producer_of(no_units),
        antecedent_core::reason_details::interface_contract::INVALID_QUANTITY,
    ));
    let mut backwards = valid.clone();
    backwards.support = SupportDomain::interval(2.0, 1.0);
    cases.push((
        producer_of(backwards),
        antecedent_core::reason_details::interface_contract::INVALID_SUPPORT,
    ));
    cases.push((
        producer_of(ProducedPort::new(
            "effect",
            quantity("mmHg", "adults", "do(a=1)"),
            "estimand:ate",
            SupportDomain::Real,
            [],
        )),
        antecedent_core::reason_details::interface_contract::MISSING_OPERATIONS,
    ));
    cases.push((
        InterfaceContract {
            component: "c".into(),
            produces: vec![valid.clone(), valid],
            consumes: vec![],
        },
        antecedent_core::reason_details::interface_contract::DUPLICATE_PORT,
    ));
    for (contract, detail) in cases {
        let refusal = contract.validate().expect_err(detail);
        assert_eq!(refusal.detail, detail);
        assert_eq!(refusal.code, "interface_contract_invalid");
        assert_eq!(refusal.validate(), Ok(()));
        // A malformed declaration is refused alone, before any comparison.
        let consumer = consumer_of(consumed(&[ContractOperation::Mean]));
        let refusals = check_connection(&contract, "effect", &consumer, "effect")
            .expect_err("malformed producer");
        assert_eq!(refusals.len(), 1);
        assert_eq!(refusals[0].code, "interface_contract_invalid");
    }
}

#[test]
fn identity_ignores_port_order_and_binds_every_declared_field() {
    let a = produced(&[ContractOperation::Mean]);
    let mut b = a.clone();
    b.name = "other".into();
    let forward = InterfaceContract {
        component: "c".into(),
        produces: vec![a.clone(), b.clone()],
        consumes: vec![],
    };
    let reversed =
        InterfaceContract { component: "c".into(), produces: vec![b, a.clone()], consumes: vec![] };
    assert_eq!(forward.canonical_identity(), reversed.canonical_identity());

    let base = producer_of(a.clone()).canonical_identity();
    let mut changes: Vec<ProducedPort> = Vec::new();
    let mut units = a.clone();
    units.quantity.units = "lb".into();
    changes.push(units);
    let mut population = a.clone();
    population.quantity.population_id = "children".into();
    changes.push(population);
    let mut label = a.clone();
    label.quantity.variable_name = "renamed".into();
    changes.push(label);
    changes.push(a.clone().with_evidence([source(3)]));
    changes.push(a.clone().with_measurement_models([MODEL_A]));
    changes.push(a.clone().with_calibration(CalibrationStatus::NotMeasured));
    let mut support = a.clone();
    support.support = SupportDomain::NonNegative;
    changes.push(support);
    let mut ops = a;
    ops.operations.insert(ContractOperation::Point);
    changes.push(ops);
    let mut seen = BTreeSet::from([base]);
    for change in changes {
        assert!(
            seen.insert(producer_of(change).canonical_identity()),
            "every change moves the identity to a new value"
        );
    }
    assert_eq!(producer_of(produced(&[ContractOperation::Mean])).canonical_identity(), base);
}

#[test]
fn a_feed_forward_composition_is_ordered_producers_first() {
    let components = [passthrough("c", None), passthrough("a", None), passthrough("b", None)];
    let composed = check_composition(&components, &[link("a", "b"), link("b", "c")]).expect("ok");
    assert_eq!(composed.order, ["a", "b", "c"]);
    assert_eq!(composed.connections.len(), 2);
    // Declaration order of components and connections does not move the identity.
    let shuffled = [passthrough("b", None), passthrough("c", None), passthrough("a", None)];
    let again = check_composition(&shuffled, &[link("b", "c"), link("a", "b")]).expect("ok");
    assert_eq!(composed.identity, again.identity);
    assert_eq!(composed.order, again.order);
}

#[test]
fn a_cycle_is_refused_before_execution_with_its_path_named() {
    let components = [passthrough("a", None), passthrough("b", None), passthrough("c", None)];
    let refusals =
        check_composition(&components, &[link("a", "b"), link("b", "c"), link("c", "a")])
            .expect_err("cyclic");
    assert_eq!(refusals.len(), 1);
    assert_eq!(refusals[0].code, "interface_contract_cyclic_composition");
    assert_eq!(
        refusals[0].detail,
        antecedent_core::reason_details::interface_contract::CYCLIC_COMPOSITION
    );
    assert_eq!(refusals[0].offending.as_deref(), Some("a -> b -> c -> a"));
    assert!(refusals[0].remedy.is_some());
    assert_eq!(refusals[0].validate(), Ok(()));

    // A self-connection is the smallest cycle.
    let refusals =
        check_composition(&[passthrough("a", None)], &[link("a", "a")]).expect_err("self feedback");
    assert_eq!(refusals[0].offending.as_deref(), Some("a -> a"));

    // A component downstream of a cycle is not named in the path.
    let components = [passthrough("a", None), passthrough("b", None), passthrough("tail", None)];
    let refusals =
        check_composition(&components, &[link("a", "b"), link("b", "a"), link("b", "tail")])
            .expect_err("cyclic");
    assert_eq!(refusals[0].offending.as_deref(), Some("a -> b -> a"));
}

#[test]
fn a_composition_with_a_pairwise_defect_is_refused_with_the_defect() {
    let mut downstream = passthrough("b", None);
    downstream.consumes[0].quantity.units = "lb".into();
    let refusals = check_composition(&[passthrough("a", None), downstream], &[link("a", "b")])
        .expect_err("units");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::UNITS_MISMATCH]
    );
}

#[test]
fn unknown_names_and_a_doubly_fed_port_are_refused() {
    let components = [passthrough("a", None), passthrough("b", None), passthrough("c", None)];
    let refusals = check_composition(&components, &[link("a", "zzz")]).expect_err("unknown");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::UNKNOWN_COMPONENT]
    );
    let refusals =
        check_composition(&components, &[ComponentConnection::new("a", "nope", "b", "in")])
            .expect_err("unknown port");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::UNKNOWN_PORT]
    );
    let refusals =
        check_composition(&components, &[link("a", "c"), link("b", "c")]).expect_err("fed twice");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::PORT_MULTIPLY_FED]
    );
    assert_eq!(refusals[0].offending.as_deref(), Some("c.in"));
    let refusals = check_composition(&[passthrough("a", None), passthrough("a", None)], &[])
        .expect_err("duplicate");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::DUPLICATE_COMPONENT]
    );
}

fn fan_in(left: u8, right: u8) -> Vec<InterfaceContract> {
    let source_of = |name: &str, byte: u8| {
        let mut contract = passthrough(name, None);
        contract.produces[0] = contract.produces[0].clone().with_evidence([source(byte)]);
        contract.consumes.clear();
        contract
    };
    let joint = InterfaceContract {
        component: "pool".into(),
        produces: vec![],
        consumes: ["left", "right"]
            .iter()
            .map(|name| {
                ConsumedPort::new(
                    *name,
                    quantity("mmHg", "adults", "do(a=1)"),
                    "estimand:ate",
                    SupportDomain::Real,
                    [ContractOperation::Mean],
                )
                .with_dependence(DependenceRequirement::DisjointEvidence)
            })
            .collect(),
    };
    vec![source_of("s1", left), source_of("s2", right), joint]
}

#[test]
fn inputs_that_must_be_disjoint_cannot_share_an_evidence_source() {
    let wires = [
        ComponentConnection::new("s1", "out", "pool", "left"),
        ComponentConnection::new("s2", "out", "pool", "right"),
    ];
    // Distinct source identities do not prove that observations are disjoint.
    let unknown = check_composition(&fan_in(1, 2), &wires).unwrap_err();
    assert_eq!(
        details(&unknown),
        [antecedent_core::reason_details::interface_contract::DEPENDENCE_UNKNOWN]
    );
    // One source reaching the pool twice: refused, with the count of shared sources.
    let refusals = check_composition(&fan_in(5, 5), &wires).expect_err("double counted");
    assert_eq!(
        details(&refusals),
        [antecedent_core::reason_details::interface_contract::SHARED_EVIDENCE]
    );
    assert_eq!(refusals[0].code, "interface_contract_assumption_mismatch");
    assert_eq!(refusals[0].supplied.as_deref(), Some("1 shared source(s)"));
    assert_eq!(refusals[0].offending.as_deref(), Some("s1.out, s2.out"));
}

#[test]
fn empty_evidence_never_satisfies_a_dependence_requirement() {
    use antecedent_contract::interface_contract::EvidenceBasis;
    for requirement in
        [DependenceRequirement::DeclaredEvidence, DependenceRequirement::DisjointEvidence]
    {
        let consumer =
            consumer_of(consumed(&[ContractOperation::Mean]).with_dependence(requirement));
        let constructor = produced(&[ContractOperation::Mean]).with_evidence([]);
        let mut literal = produced(&[ContractOperation::Mean]);
        literal.evidence = EvidenceBasis::Declared(BTreeSet::new());
        for port in [constructor, literal] {
            let producer = producer_of(port);
            let refused = check(&producer, &consumer).unwrap_err();
            assert!(details(&refused).contains(
                &antecedent_core::reason_details::interface_contract::DEPENDENCE_UNKNOWN
            ));
            let edge = ComponentConnection::new(
                &producer.component,
                &producer.produces[0].name,
                &consumer.component,
                &consumer.consumes[0].name,
            );
            let refused = check_composition(&[producer, consumer.clone()], &[edge]).unwrap_err();
            assert!(details(&refused).contains(
                &antecedent_core::reason_details::interface_contract::DEPENDENCE_UNKNOWN
            ));
        }
    }
}

#[test]
fn inherited_calibration_does_not_cross_changed_quantity() {
    let mut upstream = passthrough("a", None);
    upstream.consumes.clear();
    upstream.produces[0] = ProducedPort::new(
        "out",
        quantity("mmHg", "adults", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Real,
        [ContractOperation::Interval],
    )
    .with_uncertainty(DistributionMeaning::EstimatorSampling)
    .with_calibration(CalibrationStatus::Measured { record_id: "rec".into() });
    let mut mid = passthrough("mid", None);
    mid.consumes[0] = ConsumedPort::new(
        "in",
        quantity("mmHg", "adults", "do(a=1)"),
        "estimand:ate",
        SupportDomain::Real,
        [ContractOperation::Interval],
    )
    .with_uncertainty(DistributionMeaning::EstimatorSampling);
    mid.produces[0] = ProducedPort::new(
        "out",
        quantity("mmHg", "adults", "do(a=1)"),
        "different:quantity",
        SupportDomain::Real,
        [ContractOperation::Interval],
    )
    .with_uncertainty(DistributionMeaning::EstimatorSampling)
    .with_calibration(CalibrationStatus::Inherited { input: "in".into() });
    // The changed quantity does not inherit the record; the composition still holds.
    let ports = [upstream, mid];
    let by_name: BTreeMap<&str, &InterfaceContract> =
        ports.iter().map(|contract| (contract.component.as_str(), contract)).collect();
    let mut refusals = Vec::new();
    let wire = [link("a", "mid")];
    let effective = resolve_inherited_calibration(&["a", "mid"], &by_name, &wire, &mut refusals);
    assert!(refusals.is_empty());
    assert_eq!(
        effective.get(&("a", "out")),
        Some(&CalibrationStatus::Measured { record_id: "rec".into() })
    );
    assert_eq!(effective.get(&("mid", "out")), Some(&CalibrationStatus::NotMeasured));
    let composed = check_composition(&ports, &[link("a", "mid")])
        .expect("calibration annotates and never refuses");
    assert_eq!(composed.order.len(), 2);
}

#[test]
fn inherited_calibration_uses_the_actual_source_and_preserves_forwarding() {
    let mut upstream = passthrough("a", None);
    upstream.consumes.clear();
    upstream.produces[0].operations.insert(ContractOperation::Interval);
    upstream.produces[0].operations.insert(ContractOperation::Draws);
    upstream.produces[0] =
        upstream.produces[0].clone().with_uncertainty(DistributionMeaning::EstimatorSampling);
    upstream.produces[0].calibration = CalibrationStatus::Measured { record_id: "rec".into() };
    upstream.produces[0] = upstream.produces[0].clone().with_evidence([source(1)]);
    let mut mid = passthrough("mid", None);
    // The input accepts either uncertainty meaning; forwarding the actual sampling
    // quantity still retains its calibration, even when fewer operations are offered.
    mid.produces[0] = upstream.produces[0].clone();
    mid.produces[0].operations.remove(&ContractOperation::Mean);
    mid.produces[0].calibration = CalibrationStatus::Inherited { input: "in".into() };
    let wires = [link("a", "mid")];
    let accepted = check_composition(&[upstream.clone(), mid.clone()], &wires).unwrap();
    assert_eq!(accepted.order.len(), 2);

    let baseline = mid.produces[0].clone();
    let mut changes = Vec::new();
    let mut changed = baseline.clone();
    changed.quantity = quantity("mmHg", "children", "do(a=1)");
    changes.push(changed);
    let mut changed = baseline.clone();
    changed.measurement_models.insert(MODEL_A.into());
    changes.push(changed);
    let mut changed = baseline.clone();
    changed = changed.with_uncertainty(DistributionMeaning::CausalFunctionalPosterior);
    changes.push(changed);
    let mut changed = baseline.clone();
    changed.evidence = antecedent_contract::interface_contract::EvidenceBasis::Undeclared;
    changes.push(changed);
    let mut changed = baseline.clone();
    changed.support = SupportDomain::NonNegative;
    changes.push(changed);
    let mut changed = baseline.clone();
    changed.operations.insert(ContractOperation::JointDraws);
    changes.push(changed);
    let mut draws_only = baseline.clone();
    draws_only.operations = [ContractOperation::Draws].into_iter().collect();
    mid.produces[0] = draws_only;
    let refused = check_composition(&[upstream.clone(), mid.clone()], &wires).unwrap_err();
    assert!(details(&refused).contains(
        &antecedent_core::reason_details::interface_contract::CALIBRATION_WITHOUT_INTERVAL
    ));
    for changed in changes {
        mid.produces[0] = changed;
        let composed = check_composition(&[upstream.clone(), mid.clone()], &wires)
            .expect("calibration annotates and never refuses");
        assert_eq!(composed.order.len(), 2);
    }
}

#[test]
fn repeated_port_names_do_not_make_identity_order_dependent() {
    let first = produced(&[ContractOperation::Mean]);
    let mut second = first.clone();
    second.quantity.units = "lb".into();
    let make = |ports: Vec<ProducedPort>| InterfaceContract {
        component: "c".into(),
        produces: ports,
        consumes: vec![],
    };
    let forward = make(vec![first.clone(), second.clone()]);
    let reversed = make(vec![second, first]);
    assert_eq!(forward.canonical_identity(), reversed.canonical_identity());

    let (a, mut b) = (consumed(&[ContractOperation::Mean]), consumed(&[ContractOperation::Mean]));
    b.quantity.units = "lb".into();
    let consume = |ports: Vec<ConsumedPort>| InterfaceContract {
        component: "c".into(),
        produces: vec![],
        consumes: ports,
    };
    assert_eq!(
        consume(vec![a.clone(), b.clone()]).canonical_identity(),
        consume(vec![b, a]).canonical_identity()
    );
}

#[test]
fn distinct_port_names_keep_the_order_by_name_identity() {
    let a = produced(&[ContractOperation::Mean]);
    let mut b = a.clone();
    b.name = "zeta".into();
    let make = |ports: Vec<ProducedPort>| InterfaceContract {
        component: "c".into(),
        produces: ports,
        consumes: vec![],
    };
    // Name order ("effect" < "zeta") is the order the identity encodes.
    assert_eq!(
        make(vec![b.clone(), a.clone()]).canonical_identity(),
        make(vec![a, b]).canonical_identity()
    );
}
