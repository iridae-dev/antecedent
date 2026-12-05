//! Preference-learning publishers through the facade's compiled programs, against the
//! independent truths their lower-crate kernel checks use.
//!
//! The choice model is fitted on the one-cost-column records of
//! `antecedent-design/tests/preference_choice_model.rs`: three of four deciders take the cheaper
//! of two options with equal benefit, so the logit consistency is `ln 3` with Fisher standard
//! error `sqrt(4 / 3)` by hand, and the rate on the benefit, which never differs, is not
//! learnable. The compatible set is learned from the cases of the frozen exact-rational
//! reference `antecedent-design/tests/oracle_data/choice_record_reference.json` (Python
//! `fractions.Fraction`): every choice relation the learned set carries must have, as its
//! coefficients and bound, the reference's option terms and fixed parts of the chosen option
//! minus the rejected one.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::preference_learning_programs::{
    compile_choice_model, compile_compatible_set,
};
use antecedent_core::ExecutionContext;
use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
};
use antecedent_design::preference_choice_model::ChoiceModelOptions;
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as E, PreferenceParameter, PreferenceSet, RelationOrigin,
    RelationSense, ValueModel,
};
use antecedent_design::preference_set_learning::{SetLearningOptions, SetOutcome};
use serde_json::Value;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn parameter(id: &str, lower: f64, upper: f64) -> PreferenceParameter {
    PreferenceParameter {
        id: id.to_owned(),
        units: "utility/unit".to_owned(),
        lower,
        upper,
        assumption_id: format!("declared_{id}"),
    }
}

#[allow(clippy::unnecessary_box_returns, reason = "expression variants hold boxed operands")]
fn b(e: E) -> Box<E> {
    Box::new(e)
}

fn mul(a: E, c: E) -> E {
    E::Mul(b(a), b(c))
}

fn add(a: E, c: E) -> E {
    E::Add(b(a), b(c))
}

// -- associational.preference_choice_model -----------------------------------------------------------

#[test]
fn the_compiled_choice_model_reproduces_the_hand_derived_one_column_fit() {
    antecedent::evidence_unit!("capability", "associational.preference_choice_model");
    // `per_benefit * benefit - cost`; every record offers (benefit, 0) and (benefit, 1).
    let model = ValueModel {
        attributes: vec![
            Attribute { id: "benefit".to_owned(), units: "events".to_owned() },
            Attribute { id: "cost".to_owned(), units: "usd".to_owned() },
        ],
        preferences: PreferenceSet::new(vec![parameter("per_benefit", 0.0, 50.0)], Vec::new()),
        value: E::Sub(b(mul(E::Parameter(0), E::Attribute(0))), b(E::Attribute(1))),
        utility_units: "usd".to_owned(),
    };
    let records = (0..4_u8)
        .map(|r| {
            let benefit = f64::from(r);
            let id = format!("r{r}");
            ChoiceRecord {
                observation_rows: vec![format!("row-{id}")],
                options: [vec![benefit, 0.0], vec![benefit, 1.0]]
                    .into_iter()
                    .enumerate()
                    .map(|(i, means)| ChoiceOption {
                        id: format!("o{i}"),
                        belief: OptionBelief::Means(means),
                    })
                    .collect(),
                // The first three records choose the cheaper option.
                chosen: format!("o{}", u8::from(r >= 3)),
                belief_source: BeliefSource::RecordedForecast {
                    source_id: format!("forecast-{id}"),
                },
                id,
                decider: "clinician".to_owned(),
            }
        })
        .collect();
    let records = ChoiceRecordSet {
        attributes: model.attributes.clone(),
        population: "clinic patients".to_owned(),
        records,
        pooling: Pooling::Pooled { assumption_id: "assumption.shared_preferences".to_owned() },
    };
    let options = ChoiceModelOptions { n_draws: 4000, ..ChoiceModelOptions::default() };
    let compiled = compile_choice_model(model, records, options, &ctx()).expect("compiles");
    let support = compiled.plan_view().unit_support().expect("bound to its capability record");
    assert_eq!(support.unit(), "associational.preference_choice_model");
    let result = compiled.execute(&ctx()).expect("the estimate is published");
    assert!(result.per_decider.is_empty());
    let estimate = result.pooled.expect("a pooled estimate");
    // P(cheaper) = e^lambda / (1 + e^lambda) = 3/4 gives lambda = ln 3; the information of
    // four records is 4 (3/4)(1/4) = 3/4, so the standard error is sqrt(4/3).
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0);
    assert!(close(estimate.consistency, 3.0_f64.ln()), "{}", estimate.consistency);
    assert!(
        close(estimate.consistency_standard_error, (4.0_f64 / 3.0).sqrt()),
        "{}",
        estimate.consistency_standard_error
    );
    assert!(estimate.parameters.is_empty());
    assert_eq!(estimate.not_learnable, vec!["per_benefit".to_owned()]);
    assert_eq!(estimate.measure.unresolved, vec![0]);
    // The unlearnable rate stays at the midpoint of its declared range in every draw.
    assert!(estimate.measure.points.iter().all(|p| p.len() == 1 && (p[0] - 25.0).abs() == 0.0));
    // A draw is dropped only for a non-positive consistency: P(N(ln 3, 4/3) <= 0) ~ 0.171.
    assert!((0.14..0.20).contains(&estimate.share_outside_declared));
}

// -- associational.preference_compatible_set ---------------------------------------------------------

fn reference_model(name: &str) -> ValueModel {
    // `clamp(x, from, to) - from`.
    let segment = |attribute: usize, from: f64, to: f64| {
        E::Sub(
            b(E::Min(b(E::Max(b(E::Attribute(attribute)), b(E::Const(from)))), b(E::Const(to)))),
            b(E::Const(from)),
        )
    };
    let (parameters, value) = match name {
        "two_rates" => (
            vec![parameter("t0", -4.0, 4.0), parameter("t1", -4.0, 4.0)],
            add(mul(E::Parameter(0), E::Attribute(0)), mul(E::Parameter(1), E::Attribute(1))),
        ),
        "rate_and_kink" => (
            vec![parameter("t0", -4.0, 4.0), parameter("t1", -4.0, 4.0), parameter("t2", 1.5, 1.5)],
            add(
                add(
                    mul(E::Parameter(0), E::Attribute(0)),
                    mul(
                        E::Parameter(1),
                        E::Max(b(E::Sub(b(E::Attribute(1)), b(E::Parameter(2)))), b(E::Const(0.0))),
                    ),
                ),
                mul(E::Const(0.5), E::Attribute(0)),
            ),
        ),
        "three_segment" => (
            vec![
                parameter("s0", 0.0, 4.0),
                parameter("s1", 0.0, 4.0),
                parameter("s2", 0.0, 4.0),
                parameter("t3", -2.0, -2.0),
            ],
            add(
                add(
                    add(
                        mul(E::Parameter(0), segment(0, 0.0, 1.0)),
                        mul(E::Parameter(1), segment(0, 1.0, 2.0)),
                    ),
                    mul(E::Parameter(2), segment(0, 2.0, 4.0)),
                ),
                mul(E::Parameter(3), E::Attribute(1)),
            ),
        ),
        other => panic!("unknown reference model {other}"),
    };
    ValueModel {
        attributes: vec![
            Attribute { id: "x0".to_owned(), units: "unit_a".to_owned() },
            Attribute { id: "x1".to_owned(), units: "unit_b".to_owned() },
        ],
        preferences: PreferenceSet::new(parameters, Vec::new()),
        value,
        utility_units: "utility".to_owned(),
    }
}

fn floats(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(|v| v.as_f64().expect("number")).collect()
}

fn belief(value: &Value) -> OptionBelief {
    if value["means"].is_array() {
        OptionBelief::Means(floats(&value["means"]))
    } else {
        OptionBelief::Draws {
            rows: floats(&value["rows"]),
            weights: if value["weights"].is_null() {
                None
            } else {
                Some(floats(&value["weights"]))
            },
        }
    }
}

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-12 * (1.0 + want.abs()),
        "{what}: got {got}, reference {want}"
    );
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[test]
fn the_compiled_compatible_set_relations_are_the_exact_rational_option_terms() {
    antecedent::evidence_unit!("capability", "associational.preference_compatible_set");
    let root: Value = serde_json::from_str(include_str!(
        "../../antecedent-design/tests/oracle_data/choice_record_reference.json"
    ))
    .expect("frozen reference");
    let cases = root["cases"].as_array().expect("cases");
    assert!(cases.len() >= 9);
    // A tolerance far above every value gap keeps every record compatible on its own, so each
    // decider's outcome is a learned set holding all of its choice relations.
    let tolerance = 100.0;
    let mut relations_checked = 0;
    for case in cases {
        let name = case["model"].as_str().expect("model name");
        let model = reference_model(name);
        let n = usize::try_from(case["n_parameters"].as_u64().expect("count")).expect("fits");
        let wanted = case["records"].as_array().expect("records");
        // One decider per record: each learned set carries exactly one record's relations.
        let records: Vec<ChoiceRecord> = wanted
            .iter()
            .map(|record| {
                let id = record["id"].as_str().expect("record id").to_owned();
                let options: Vec<ChoiceOption> = record["options"]
                    .as_array()
                    .expect("options")
                    .iter()
                    .map(|o| ChoiceOption {
                        id: o["id"].as_str().expect("option id").to_owned(),
                        belief: belief(&o["belief"]),
                    })
                    .collect();
                ChoiceRecord {
                    chosen: options[0].id.clone(),
                    decider: id.clone(),
                    options,
                    belief_source: BeliefSource::RecordedForecast {
                        source_id: "forecast".to_owned(),
                    },
                    observation_rows: vec![format!("{id}#row")],
                    id,
                }
            })
            .collect();
        let set = ChoiceRecordSet {
            attributes: model.attributes.clone(),
            population: "reference population".to_owned(),
            records,
            pooling: Pooling::PerDecider,
        };
        let options = SetLearningOptions { tolerance, ..SetLearningOptions::default() };
        let compiled = compile_compatible_set(model, set, options, &ctx()).expect("compiles");
        let support = compiled.plan_view().unit_support().expect("bound to its capability record");
        assert_eq!(support.unit(), "associational.preference_compatible_set");
        let result = compiled.execute(&ctx()).expect("the compatible set is published");
        assert_eq!(result.per_decider.len(), wanted.len(), "{name}");
        for want in wanted {
            let record_id = want["id"].as_str().expect("id");
            let decider = result
                .per_decider
                .iter()
                .find(|d| d.decider == record_id)
                .unwrap_or_else(|| panic!("{record_id}: no outcome"));
            let SetOutcome::Learned(learned) = &decider.outcome else {
                panic!("{record_id}: not a learned set at tolerance {tolerance}")
            };
            close(learned.tolerance, tolerance, "tolerance");
            let fixed = floats(&want["fixed"]);
            let terms = floats(&want["terms"]);
            let option_ids: Vec<&str> = want["options"]
                .as_array()
                .expect("options")
                .iter()
                .map(|o| o["id"].as_str().expect("option id"))
                .collect();
            // Option 0 is chosen: sum_k theta_k (T_0k - T_jk) >= -tolerance - (F_0 - F_j).
            for (j, rejected) in option_ids.iter().enumerate().skip(1) {
                let what = format!("{record_id} against {rejected}");
                let coefficients: Vec<f64> = (0..n).map(|k| terms[k] - terms[j * n + k]).collect();
                let relation = learned
                    .set
                    .relations
                    .iter()
                    .find(|r| r.id == format!("choice.{record_id}.{rejected}"));
                let Some(relation) = relation else {
                    // A relation with no remaining coefficient is not added.
                    assert!(coefficients.iter().all(|c| c.abs() <= 1e-12), "{what}: missing");
                    continue;
                };
                assert_eq!(relation.sense, RelationSense::AtLeast, "{what}");
                assert_eq!(
                    relation.origin,
                    RelationOrigin::Choice {
                        record_id: record_id.to_owned(),
                        rejected_option: (*rejected).to_owned(),
                    },
                    "{what}"
                );
                for (k, want) in coefficients.iter().enumerate() {
                    let got = relation.terms.iter().find(|(i, _)| *i == k).map_or(0.0, |t| t.1);
                    close(got, *want, &format!("{what}: coefficient {k}"));
                }
                close(
                    relation.bound,
                    -tolerance - (fixed[0] - fixed[j]),
                    &format!("{what}: bound"),
                );
                relations_checked += 1;
            }
        }
    }
    assert!(relations_checked >= 9, "{relations_checked} relations checked");
}
