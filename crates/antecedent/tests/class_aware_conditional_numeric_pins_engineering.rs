//! Engineering tests of the surface `class_aware_conditional_numeric_pins.rs` covers. `class_aware_conditional_numeric_pins.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::float_cmp,
    reason = "test scaffolding compares exact constants and indexes with small literals"
)]

use antecedent::{RefuteSuite, Study};
use antecedent_core::{AverageEffectQuery, ConditionalEffectQuery, ExecutionContext, VariableId};
use antecedent_data::TabularData;
use antecedent_graph::{DenseNodeId, Endpoint, MarkedEdge, MiddleMark, Pag};

fn ate_pin() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/estimate/cpdag_ate_envelope/expected.json"
    ))
    .unwrap()
}

fn node(columns: &[&str], name: &str) -> DenseNodeId {
    DenseNodeId::from_raw(u32::try_from(columns.iter().position(|c| *c == name).unwrap()).unwrap())
}

fn conditional_query(pin: &serde_json::Value) -> ConditionalEffectQuery {
    let columns: Vec<&str> =
        pin["columns"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
    let treatment = node(&columns, pin["query"]["treatment"].as_str().unwrap());
    let outcome = node(&columns, pin["query"]["outcome"].as_str().unwrap());
    let modifier = node(&columns, pin["conditional"]["modifier"].as_str().unwrap());
    let inner = AverageEffectQuery::with_levels(
        VariableId::from_raw(treatment.raw()),
        VariableId::from_raw(outcome.raw()),
        pin["query"]["control_level"].as_f64().unwrap(),
        pin["query"]["active_level"].as_f64().unwrap(),
    )
    .with_effect_modifiers([VariableId::from_raw(modifier.raw())]);
    ConditionalEffectQuery::try_new(inner).unwrap()
}

#[test]
fn checked_pag_conditional_certificate_retains_completion_masses() {
    let n = 80;
    let t: Vec<f64> = (0..n).map(|i| f64::from(i) / f64::from(n)).collect();
    let y: Vec<f64> = t.iter().map(|value| 1.0 + 2.0 * value).collect();
    let r: Vec<f64> = (0..n).map(|i| f64::from(i % 2)).collect();
    let s: Vec<f64> = (0..n).map(|i| f64::from(i).sin()).collect();
    let v: Vec<f64> = (0..n).map(|i| f64::from(i).cos()).collect();
    let data = TabularData::from_f64_columns([
        ("t", t.as_slice()),
        ("y", y.as_slice()),
        ("r", r.as_slice()),
        ("s", s.as_slice()),
        ("v", v.as_slice()),
    ])
    .unwrap();
    let mut pag = Pag::with_variables(5);
    pag.insert_marked(MarkedEdge {
        a: DenseNodeId::from_raw(2),
        b: DenseNodeId::from_raw(0),
        at_a: Endpoint::Tail,
        at_b: Endpoint::Arrow,
        middle: MiddleMark::Empty,
    })
    .unwrap();
    pag.insert_marked(MarkedEdge {
        a: DenseNodeId::from_raw(0),
        b: DenseNodeId::from_raw(1),
        at_a: Endpoint::Tail,
        at_b: Endpoint::Arrow,
        middle: MiddleMark::Empty,
    })
    .unwrap();
    pag.insert_marked(MarkedEdge {
        a: DenseNodeId::from_raw(3),
        b: DenseNodeId::from_raw(4),
        at_a: Endpoint::Circle,
        at_b: Endpoint::Circle,
        middle: MiddleMark::Empty,
    })
    .unwrap();
    let inner =
        AverageEffectQuery::with_levels(VariableId::from_raw(0), VariableId::from_raw(1), 0.0, 1.0)
            .with_effect_modifiers([VariableId::from_raw(2)]);
    let query = ConditionalEffectQuery::try_new(inner).unwrap();
    let study = Study::tabular(data.clone())
        .graph(pag.clone())
        .query(query)
        .refute(RefuteSuite::None)
        .bootstrap_replicates(0)
        .build()
        .unwrap();
    let expected = antecedent_identify::GeneralizedAdjustmentIdentifier::new()
        .identify_pag_envelope(&pag, &conditional_query(&ate_pin()).inner)
        .unwrap();
    let ctx = ExecutionContext::for_tests(19);
    let fresh = study.clone().run(&ctx).unwrap();
    let prepared = study.prepare(&ctx).unwrap();
    let click = prepared.estimate(&data, &ctx).unwrap();
    for result in [&fresh, &click] {
        let Some(certificate) = &result.certificate else {
            panic!("checked conditional result omitted its identification certificate");
        };
        let crate_identification = &certificate.identification;
        let antecedent::Identification::Envelope { envelope, .. } = crate_identification else {
            panic!("PAG conditional result did not retain its completion envelope");
        };
        // The circle-circle pair s o-o v has three completions (s -> v, v -> s, s <-> v) and the
        // chain r -> t -> y with the modifier r is amenable in each, so all three mass units
        // are identified and none is not.
        assert_eq!(envelope.cases.len(), 3);
        assert_eq!(format!("{:?}", envelope.identified_weight), "ProbabilityMass(3.0)");
        assert_eq!(format!("{:?}", envelope.unidentified_weight), "ProbabilityMass(0.0)");
        assert_eq!(envelope.cases.len(), expected.cases.len());
        assert_eq!(envelope.identified_weight, expected.identified_weight);
        assert_eq!(envelope.unidentified_weight, expected.unidentified_weight);
    }
}
