//! Compatible preference set against the inequalities the choices write.
//!
//! The value is `x0 + t x1` and `t` is declared on `[-4, 4]`. Choosing `(0, 1)`
//! over `(1, 0)` requires `t >= 1`. Choosing `(3, 0)` over `(0, 1)` requires
//! `t <= 3`. The learned range is that intersection.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::preference_learning_programs::compile_compatible_set;
use antecedent_core::ExecutionContext;
use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_design::preference_set_learning::{SetLearningOptions, SetOutcome};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn model() -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "x0".into(), units: "unit_0".into() },
            Attribute { id: "x1".into(), units: "unit_1".into() },
        ],
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "t0".into(),
                units: "utility/unit".into(),
                lower: -4.0,
                upper: 4.0,
                assumption_id: "declared_t0".into(),
            }],
            vec![],
        ),
        value: PreferenceExpr::sum(
            PreferenceExpr::Attribute(0),
            PreferenceExpr::product(PreferenceExpr::Parameter(0), PreferenceExpr::Attribute(1)),
        ),
        utility_units: "utility".into(),
    }
}

fn record(id: &str, options: &[(&str, &[f64])], chosen: &str) -> ChoiceRecord {
    ChoiceRecord {
        id: id.into(),
        decider: "d".into(),
        options: options
            .iter()
            .map(|(option, means)| ChoiceOption {
                id: (*option).into(),
                belief: OptionBelief::Means(means.to_vec()),
            })
            .collect(),
        chosen: chosen.into(),
        belief_source: BeliefSource::RecordedForecast { source_id: "forecast".into() },
        observation_rows: vec![format!("{id}#row")],
    }
}

#[doc = "antecedent-measurement-group 2104 once"]
#[doc = "antecedent-measurement-assay capability:associational.preference_compatible_set preference_learning.compatible_set.values.1 cov.preference_set.not_applicable.frequentist.none.l95.compatible_set_matches_the_choice_inequalities.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compatible_set_matches_the_choice_inequalities() {
    let unit = "associational.preference_compatible_set";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "compatible_set_matches_the_choice_inequalities",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", unit)
    .for_product("preference_learning.compatible_set.values.1");
    let ctx = ExecutionContext::for_tests(23);
    let model = model();
    let records = ChoiceRecordSet {
        attributes: model.attributes.clone(),
        population: "decision makers".into(),
        records: vec![
            record("r1", &[("a", &[0.0, 1.0]), ("b", &[1.0, 0.0])], "a"),
            record("r2", &[("a", &[0.0, 1.0]), ("b", &[3.0, 0.0])], "b"),
        ],
        pooling: Pooling::PerDecider,
    };
    let learned = compile_compatible_set(model, records, SetLearningOptions::default(), &ctx)
        .expect("program")
        .execute(&ctx)
        .expect("set");
    let SetOutcome::Learned(set) = &learned.per_decider[0].outcome else {
        panic!("the records are consistent");
    };
    let (lower, upper) = set.ranges[0].learned;
    let matched = (lower - 1.0).abs() < 1e-9 && (upper - 3.0).abs() < 1e-9;
    assert!(matched, "{lower} {upper}");
    tally.bind_validation(
        &Construction {
            query: "PreferenceSet".into(),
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
            row_count: 2,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&vec![lower, upper], true);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
