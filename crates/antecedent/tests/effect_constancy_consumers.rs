//! Real downstream effect-constancy consumers retain original evidence and point-only limitations.
use antecedent::analysis::effect_constancy::{
    DependenceWire, EffectConstancy, EffectConstancyRequestWire, EffectEstimandWire, FamilyWire,
    PartitionWire,
};
use antecedent::analysis::effect_constancy_consumers::ConstancyConsumers;

fn oracle() -> serde_json::Value {
    serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/population_time/effect_constancy_consumers/expected.json"
    ))
    .unwrap()
}

fn estimand() -> EffectEstimandWire {
    EffectEstimandWire {
        estimand: "ate_difference".into(),
        units: "outcome_units".into(),
        regime: "treat_vs_control".into(),
        population: "all_observed_h2".into(),
    }
}
fn consumer(original: &EffectConstancy) -> ConstancyConsumers {
    ConstancyConsumers::consume(
        &original.export("constancy-downstream").unwrap(),
        original.identity(),
    )
    .unwrap()
}
#[test]
fn original_covariance_aware_contrast_replays_and_does_not_support_transport() {
    let mut req = EffectConstancyRequestWire {
        partitions: vec![
            PartitionWire {
                label: "a".into(),
                coordinate: "region:a".into(),
                support: "supported".into(),
                estimand: estimand(),
                effect: 1.0,
                standard_error: 0.5,
            },
            PartitionWire {
                label: "b".into(),
                coordinate: "region:b".into(),
                support: "supported".into(),
                estimand: estimand(),
                effect: 2.0,
                standard_error: 0.5,
            },
        ],
        dependence: DependenceWire {
            kind: "covariance".into(),
            covariance: vec![0.25, 0.125, 0.125, 0.25],
        },
        family: FamilyWire { kind: "all_pairs".into(), reference: None },
        alpha: 0.05,
    };
    let original = EffectConstancy::evaluate(&req).unwrap();
    let diagnostic = consumer(&original).transport_diagnostic("a", "b").unwrap();
    // Var(a-b)=.25+.25-2*.125=.25, not the independent .5.
    assert!((diagnostic.contrast.difference + 1.0).abs() < 1e-12);
    assert!((diagnostic.contrast.standard_error - 0.5).abs() < 1e-12);
    assert!(
        (diagnostic.contrast.p_holm
            - oracle()["transport"]["holm_p_single_contrast"].as_f64().unwrap())
        .abs()
            < 1e-9
    );
    assert!(diagnostic.separate_transport_identification_required);
    assert_eq!(diagnostic.evidence.calibration, "not_measured");
    let reversed = consumer(&original).transport_diagnostic("b", "a").unwrap_err();
    assert_eq!(
        (reversed.code, reversed.detail.as_ref()),
        (
            "invalid_argument",
            antecedent_core::reason_details::effect_constancy_consumer::CONTRAST_MISSING
        )
    );
    req.partitions[0].effect = 1.1;
    let changed = EffectConstancy::evaluate(&req).unwrap();
    let refused =
        ConstancyConsumers::consume(&changed.export("changed").unwrap(), original.identity())
            .unwrap_err();
    assert_eq!(
        (refused.code, refused.detail.as_ref()),
        (
            "invalid_argument",
            antecedent_core::reason_details::effect_constancy_consumer::ARTIFACT_INVALID
        )
    );
}
