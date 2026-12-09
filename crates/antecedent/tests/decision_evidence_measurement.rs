//! Closed-form decision-evidence points.
//!
//! Each compiler returns the means and covariance of one design. The record
//! scores that publisher against an independent reference: a rational oracle,
//! a hand cluster average, a Horvitz–Thompson score, or the g-formula.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::decision_evidence::{
    DerivedQuantity, Exposure, InputBinding, JointExcursionDesign, JointStaticRegimeDesign,
    JointSwitchbackDesign, MatchedPairDesign, OutcomeComponent, Request, Target, UtilityExpr,
    compile_and_evidence_from_adaptive_regime, compile_and_evidence_from_cluster,
    compile_and_evidence_from_joint_excursion, compile_and_evidence_from_joint_static_regime,
    compile_and_evidence_from_joint_switchback, compile_and_evidence_from_matched_pairs,
    compile_joint_excursion, compile_joint_static_regime, compile_joint_switchback,
    compile_matched_pair_design, derive_in,
};
use antecedent_estimate::joint_design::cluster_decision::JointClusterRecipe;
use antecedent_estimate::joint_design::excursion::ExcursionOutcome;
use antecedent_estimate::joint_design::experiment::ExperimentExposure;

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const ROWS_PER_CLUSTER: usize = 12;

fn score(
    unit: &'static str,
    product: &'static str,
    test: &'static str,
    query: &'static str,
    rows: u64,
    check: impl Fn() -> (Vec<f64>, bool) + Sync,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "hand_value", interval: "none" }, LEVEL)
            .labelled("hand_value")
            .measures("capability", unit)
            .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: rows,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let (values, passed) = check();
    assert!(passed, "{test}: {values:?}");
    tally.bind_validation(&construction, scope, "not_applicable");
    tally.record_exact_fixture(&values, passed);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}

fn near(actual: &[f64], expected: &[f64], tol: f64) -> bool {
    actual.len() == expected.len()
        && actual.iter().zip(expected).all(|(got, want)| (got - want).abs() <= tol)
}

fn oracle(text: &str) -> (Vec<f64>, Vec<f64>) {
    let value: serde_json::Value = serde_json::from_str(text).expect("oracle json");
    let column = |key: &str| {
        value[key].as_array().expect(key).iter().map(|v| v.as_f64().expect("number")).collect()
    };
    (column("means"), column("covariance"))
}

fn component(name: &str) -> OutcomeComponent {
    OutcomeComponent { name: name.into(), variable_id: name.into(), units: "u".into() }
}

fn isolation() -> Exposure {
    Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() }
}

#[doc = "antecedent-measurement-group 2082 once"]
#[doc = "antecedent-measurement-assay capability:design_based.matched_pair_evidence decision_evidence.matched_pairs.values.1 cov.matched_pairs.not_applicable.frequentist.none.l95.matched_pairs_match_the_rational_oracle.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn matched_pairs_match_the_rational_oracle() {
    score(
        "design_based.matched_pair_evidence",
        "decision_evidence.matched_pairs.values.1",
        "matched_pairs_match_the_rational_oracle",
        "MatchedPairs",
        60,
        || {
            let n = 60;
            let assignment: Vec<_> = (0..n).map(|i| i % 2 == (i / 2) % 2).collect();
            let y: Vec<f64> =
                (0..n).map(|i| 2.0 + (i % 7) as f64 / 5.0 + (i / 2) as f64 / 10.0).collect();
            let z: Vec<f64> =
                (0..n).map(|i| 4.0 + (i % 5) as f64 / 3.0 - (i / 2) as f64 / 20.0).collect();
            let Ok(design) = compile_matched_pair_design(MatchedPairDesign {
                cluster_ids: (0..n).map(|i| format!("c{i}")).collect(),
                pairs: (0..30).map(|i| (2 * i, 2 * i + 1)).collect(),
                matching_variables: vec!["pre".into()],
                treatment_probabilities: vec![0.5; n],
                cluster_sizes: vec![1; n],
                preassignment_assumption_id: "fixed".into(),
                independent_pairs_assumption_id: "independent".into(),
                consistency_assumption_id: "consistency".into(),
            }) else {
                return (Vec::new(), false);
            };
            let ctx = antecedent_core::ExecutionContext::for_tests(0);
            let Ok(bound) = compile_and_evidence_from_matched_pairs(
                &design,
                &[&y, &z],
                &assignment,
                "e",
                "pop",
                ("on", "off"),
                1,
                vec![component("y"), component("z")],
                isolation(),
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let evidence = bound.numerical_evidence();
            let antecedent::decision_evidence::Dependence::JointArms { covariance } =
                &evidence.dependence
            else {
                return (Vec::new(), false);
            };
            let mut values = evidence.treated_means.clone();
            values.extend_from_slice(&evidence.control_means);
            values.extend_from_slice(covariance);
            let (means, covariance) =
                oracle(include_str!("oracle_data/joint_matched_pair_reference.json"));
            let mut expected = means;
            expected.extend(covariance);
            (values.clone(), near(&values, &expected, 1e-11))
        },
    );
}

#[allow(
    clippy::cast_possible_wrap,
    reason = "The reference counts and exponents are bounded by the generated fixture."
)]
#[doc = "antecedent-measurement-group 2083 once"]
#[doc = "antecedent-measurement-assay capability:design_based.joint_excursion_evidence decision_evidence.excursion.values.1 cov.excursion.not_applicable.frequentist.none.l95.excursion_matches_the_rational_oracle.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn excursion_matches_the_rational_oracle() {
    score(
        "design_based.joint_excursion_evidence",
        "decision_evidence.excursion.values.1",
        "excursion_matches_the_rational_oracle",
        "Excursion",
        128,
        || {
            let units = 32;
            let periods = 4;
            let n = units * periods;
            let assignments: Vec<bool> =
                (0..n).map(|i| ((i / periods * 7 + i % periods * 5) % 11) < 5).collect();
            let mut y = vec![0.0; n];
            let mut z = vec![0.0; n];
            for u in 0..units {
                for p in 0..periods - 1 {
                    let treated = assignments[u * periods + p];
                    y[u * periods + p + 1] = 2.0
                        + (u % 7) as f64 / 5.0
                        + p as f64 / 4.0
                        + if treated { 1.5 } else { 0.0 };
                    z[u * periods + p + 1] = 4.0 + (u % 5) as f64 / 3.0 - p as f64 / 5.0
                        + if treated { 2.0 / 3.0 } else { 0.0 };
                }
            }
            let Ok(design) = compile_joint_excursion(JointExcursionDesign {
                unit_ids: (0..units)
                    .flat_map(|u| (0..periods).map(move |_| format!("u{u}")))
                    .collect(),
                periods: (0..units).flat_map(|_| (0..periods).map(|p| p as i64)).collect(),
                treatment_probabilities: vec![0.5; n],
                lag: 1,
                min_probability: 0.1,
                assignment_law_id: "half".into(),
                independent_units_assumption_id: "independent".into(),
                administrative_followup_assumption_id: "administrative".into(),
                consistency_assumption_id: "consistency".into(),
            }) else {
                return (Vec::new(), false);
            };
            let ctx = antecedent_core::ExecutionContext::for_tests(42);
            let Ok(bound) = compile_and_evidence_from_joint_excursion(
                &design,
                &[&y, &z],
                &assignments,
                "study",
                "pop",
                ("on", "off"),
                3,
                vec![component("y"), component("z")],
                isolation(),
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let evidence = bound.numerical_evidence();
            let antecedent::decision_evidence::Dependence::JointArms { covariance } =
                &evidence.dependence
            else {
                return (Vec::new(), false);
            };
            let mut values = evidence.treated_means.clone();
            values.extend_from_slice(&evidence.control_means);
            values.extend_from_slice(covariance);
            let (means, covariance) =
                oracle(include_str!("oracle_data/joint_excursion_reference.json"));
            let mut expected = means;
            expected.extend(covariance);
            (values.clone(), near(&values, &expected, 1e-11))
        },
    );
}

#[doc = "antecedent-measurement-group 2084 once"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_regime_evidence decision_evidence.adaptive_regime.values.1 cov.adaptive_regime.not_applicable.frequentist.none.l95.adaptive_regime_matches_the_rational_oracle.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn adaptive_regime_matches_the_rational_oracle() {
    score(
        "design_based.adaptive_regime_evidence",
        "decision_evidence.adaptive_regime.values.1",
        "adaptive_regime_matches_the_rational_oracle",
        "AdaptiveRegime",
        48,
        || {
            use antecedent_estimate::joint_design::adaptive_regime::{
                AdaptiveAction, AdaptiveEpisode, AdaptivePolicy, JointAdaptiveRegimeRecipe,
            };
            let mut episodes = Vec::new();
            for a in 0..2 {
                for state in 0..2 {
                    for b in 0..2 {
                        for repeat in 0..if a == state { 6 } else { 2 } {
                            let y = (2 * a + 3 * b + 4 * state + a * b) as f64;
                            episodes.push(AdaptiveEpisode {
                                id: format!("{a}/{state}/{b}/{repeat}"),
                                states: vec![0, state],
                                actions: vec![a, b],
                                outcomes: vec![y, 2.0 * y],
                            });
                        }
                    }
                }
            }
            let policy = |id: &str, first: usize, adaptive: bool| AdaptivePolicy {
                id: id.into(),
                rules: vec![
                    AdaptiveAction { states: vec![0], past_actions: vec![], action: first },
                    AdaptiveAction { states: vec![0, 0], past_actions: vec![first], action: 0 },
                    AdaptiveAction {
                        states: vec![0, 1],
                        past_actions: vec![first],
                        action: usize::from(adaptive),
                    },
                ],
            };
            let recipe = JointAdaptiveRegimeRecipe {
                population: "pop".into(),
                state_variable_id: "state".into(),
                action_variable_id: "action".into(),
                outcomes: vec![
                    ("y".into(), "y".into(), "u".into()),
                    ("z".into(), "z".into(), "u".into()),
                ],
                policies: [policy("adaptive", 1, true), policy("reference", 0, false)],
                episodes,
                policy_prespecification: "fixed before evaluation".into(),
                positivity: "positivity".into(),
                exchangeability: "sequential-exchangeability".into(),
                consistency: "consistency".into(),
                followup: "complete".into(),
                isolation: "independent".into(),
            };
            let ctx = antecedent_core::ExecutionContext::for_tests(1);
            let Ok(bound) =
                compile_and_evidence_from_adaptive_regime(recipe, "adaptive-study", &ctx)
            else {
                return (Vec::new(), false);
            };
            let evidence = bound.numerical_evidence();
            let antecedent::decision_evidence::Dependence::JointArms { covariance } =
                &evidence.dependence
            else {
                return (Vec::new(), false);
            };
            let mut values = evidence.treated_means.clone();
            values.extend_from_slice(&evidence.control_means);
            values.extend_from_slice(covariance);
            let (means, covariance) =
                oracle(include_str!("oracle_data/adaptive_regime_reference.json"));
            let mut expected = means;
            expected.extend(covariance);
            (values.clone(), near(&values, &expected, 1e-11))
        },
    );
}

#[doc = "antecedent-measurement-group 2085 once"]
#[doc = "antecedent-measurement-assay capability:design_based.switchback_evidence decision_evidence.switchback.values.1 cov.switchback.not_applicable.frequentist.none.l95.switchback_matches_the_horvitz_thompson_scores.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn switchback_matches_the_horvitz_thompson_scores() {
    score(
        "design_based.switchback_evidence",
        "decision_evidence.switchback.values.1",
        "switchback_matches_the_horvitz_thompson_scores",
        "Switchback",
        160,
        || {
            let nseq = 40;
            let periods = 4;
            let Ok(design) = compile_joint_switchback(JointSwitchbackDesign {
                sequence_ids: (0..nseq)
                    .flat_map(|s| (0..periods).map(move |_| format!("seq-{s}")))
                    .collect(),
                period_ids: (0..nseq)
                    .flat_map(|_| (0..periods).map(|p| format!("period-{p}")))
                    .collect(),
                treatment_probabilities: vec![0.5; nseq * periods],
                no_carryover_assumption_id: "carryover-zero".into(),
                washout_rule_id: "washout-zero".into(),
                washout_periods: 0,
                independent_sequences_assumption_id: "sequences-independent".into(),
                consistency_assumption_id: "consistency".into(),
            }) else {
                return (Vec::new(), false);
            };
            let assigned: Vec<bool> =
                (0..nseq * periods).map(|i| (i + (i / periods) % 3) % 2 == 0).collect();
            let y0: Vec<f64> = (0..nseq * periods)
                .map(|i| {
                    2.0 + (i / periods) as f64 * 0.02
                        + if assigned[i] { 0.3 + 0.02 * ((i / periods) as f64).sin() } else { 0.0 }
                })
                .collect();
            let y1: Vec<f64> = (0..nseq * periods)
                .map(|i| 4.0 + (i / periods) as f64 * 0.01 + if assigned[i] { 0.5 } else { 0.0 })
                .collect();
            let ctx = antecedent_core::ExecutionContext::for_tests(42);
            let Ok(bound) = compile_and_evidence_from_joint_switchback(
                &design,
                &[&y0, &y1],
                &assigned,
                "switchback",
                "pop",
                ("t", "c"),
                1,
                vec![component("frequency"), component("value")],
                Exposure::NoBetweenUnitInterference { assumption_id: "no-interference".into() },
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let evidence = bound.numerical_evidence();
            let antecedent::decision_evidence::Dependence::JointArms { covariance } =
                &evidence.dependence
            else {
                return (Vec::new(), false);
            };
            let score = |y: &[f64], s: usize| {
                (0..periods)
                    .map(|p| {
                        let i = s * periods + p;
                        if assigned[i] { 2.0 * y[i] } else { -2.0 * y[i] }
                    })
                    .sum::<f64>()
                    / periods as f64
            };
            let scores0: Vec<_> = (0..nseq).map(|s| score(&y0, s)).collect();
            let scores1: Vec<_> = (0..nseq).map(|s| score(&y1, s)).collect();
            let mean0 = scores0.iter().sum::<f64>() / nseq as f64;
            let mean1 = scores1.iter().sum::<f64>() / nseq as f64;
            let reference =
                scores0.iter().zip(&scores1).map(|(a, b)| (a - mean0) * (b - mean1)).sum::<f64>()
                    / (nseq * (nseq - 1)) as f64;
            let actual = covariance[1] - covariance[3] - covariance[9] + covariance[11];
            (vec![actual], (reference - actual).abs() < 1e-10)
        },
    );
}

fn shock(cluster: usize, salt: f64) -> f64 {
    ((cluster as f64 + 1.0) * 12.9898 + salt).sin() * 0.5
}

#[doc = "antecedent-measurement-group 2086 once"]
#[doc = "antecedent-measurement-assay capability:design_based.cluster_evidence decision_evidence.cluster.values.1 cov.cluster.not_applicable.frequentist.none.l95.cluster_means_match_the_hand_average.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn cluster_means_match_the_hand_average() {
    score(
        "design_based.cluster_evidence",
        "decision_evidence.cluster.values.1",
        "cluster_means_match_the_hand_average",
        "Cluster",
        80,
        || {
            let clusters = 80;
            let assigned: Vec<bool> = (0..clusters).map(|c| c % 2 == 0).collect();
            let mut totals = [vec![], vec![], vec![]];
            for (c, treated) in assigned.iter().enumerate() {
                let u = shock(c, 0.0);
                let (mut f, mut v, mut k) = (0.0, 0.0, 0.0);
                for r in 0..ROWS_PER_CLUSTER {
                    let row_noise = ((c * 31 + r * 17) as f64 * 0.7).sin() * 0.2;
                    f += 2.0 + if *treated { 0.3 } else { 0.0 } + 0.6 * u + row_noise;
                    v += 10.0 + if *treated { 1.0 } else { 0.0 } + 2.0 * u + 0.5 * row_noise;
                    k += 6.0 + 0.1 * shock(c, 3.0);
                }
                totals[0].push(f);
                totals[1].push(v);
                totals[2].push(k);
            }
            let expected = {
                let hand = |assignment: bool| {
                    totals
                        .iter()
                        .map(|outcome| {
                            outcome
                                .iter()
                                .zip(&assigned)
                                .filter_map(|(total, treated)| {
                                    (*treated == assignment).then_some(*total)
                                })
                                .sum::<f64>()
                                / (40 * ROWS_PER_CLUSTER) as f64
                        })
                        .collect::<Vec<_>>()
                };
                let mut expected = hand(true);
                expected.extend(hand(false));
                expected
            };
            let names = ["frequency", "value", "basket"];
            let recipe = JointClusterRecipe {
                population: "active_customers".into(),
                treated_regime_id: "free_shipping".into(),
                control_regime_id: "standard_shipping".into(),
                horizon: 4,
                cluster_ids: (0..clusters).map(|i| format!("cluster-{i}")).collect(),
                cluster_sizes: vec![ROWS_PER_CLUSTER; 80],
                assignment_law: "complete-randomization".into(),
                treated_clusters: 40,
                consistency: "consistency".into(),
                assignments: assigned,
                outcomes: names
                    .into_iter()
                    .zip(totals)
                    .map(|(name, values)| ExcursionOutcome {
                        component_name: name.into(),
                        variable_id: name.into(),
                        units: "u".into(),
                        values,
                    })
                    .collect(),
                adjustments: vec![],
                exposure: ExperimentExposure::NoInterference {
                    assumption: "assumption.no_cross_customer_spillover".into(),
                },
            };
            let ctx = antecedent_core::ExecutionContext::for_tests(0);
            let Ok(bound) = compile_and_evidence_from_cluster(recipe, "exp-shipping-2026q3", &ctx)
            else {
                return (Vec::new(), false);
            };
            let evidence = bound.numerical_evidence();
            let mut values = evidence.treated_means.clone();
            values.extend_from_slice(&evidence.control_means);
            (values.clone(), near(&values, &expected, 1e-12))
        },
    );
}

#[doc = "antecedent-measurement-group 2087 once"]
#[doc = "antecedent-measurement-assay capability:design_based.joint_static_regime_evidence decision_evidence.static_regime.values.1 cov.static_regime.not_applicable.frequentist.none.l95.static_regime_matches_the_gformula.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn static_regime_matches_the_gformula() {
    score(
        "design_based.joint_static_regime_evidence",
        "decision_evidence.static_regime.values.1",
        "static_regime_matches_the_gformula",
        "StaticRegime",
        240,
        || {
            let units = 120;
            let periods = 2;
            let n = units * periods;
            let unit_ids: Vec<String> =
                (0..units).flat_map(|u| (0..periods).map(move |_| format!("u-{u}"))).collect();
            let period: Vec<i64> = (0..units).flat_map(|_| [0, 1]).collect();
            // Structural law, one confounder column `L`: `A0 = [u even]`, `A1 = [u/2 even]`,
            // `L0 = sin(0.13 u) + 0.4 A0` (a pre-treatment confounder the period-0 assignment
            // tracks), `L1 = sin(0.17 u)`, and the end-of-follow-up outcome
            // `Y = 1 + 0.5 L0 + A0 + 2 A1`. Under the regimes `(1, 1)` and `(0, 0)`,
            // `E[Y^{a0,a1}] = 1 + 0.5 E[L0] + a0 + 2 a1`, so the contrast is `1 + 2 = 3`.
            // `Y` is exactly linear in the period-1 outcome regression's columns
            // `[1, L0, L1, A0, A1, A1 L1]`, and the period-1 prediction `1 + 0.5 L0 + A0 + 2 a1`
            // is exactly linear in the period-0 columns `[1, L0, A0, A0 L0]`, so every
            // iterated regression has zero residual and the sample g-formula equals 3 to
            // rounding. The naive arm contrast is off by `0.5 * 0.4` through `L0`.
            let assignment: Vec<bool> =
                (0..units).flat_map(|u| [u % 2 == 0, (u / 2) % 2 == 0]).collect();
            let confounder: Vec<f64> = (0..n)
                .map(|i| {
                    let u = i / periods;
                    if i % periods == 0 {
                        (u as f64 * 0.13).sin() + if assignment[u * 2] { 0.4 } else { 0.0 }
                    } else {
                        (u as f64 * 0.17).sin()
                    }
                })
                .collect();
            let y: Vec<f64> = (0..n)
                .map(|i| {
                    let u = i / periods;
                    1.0 + 0.5 * confounder[u * 2]
                        + if assignment[u * 2] { 1.0 } else { 0.0 }
                        + if i % periods == 1 && assignment[u * 2 + 1] { 2.0 } else { 0.0 }
                })
                .collect();
            let Ok(compiled) = compile_joint_static_regime(JointStaticRegimeDesign {
                unit_ids: unit_ids.clone(),
                periods: period.clone(),
                realized_assignment: assignment.clone(),
                confounder_ids: vec!["history".into()],
                active_path: vec![true, true],
                reference_path: vec![false, false],
                method: "g_formula".into(),
                min_probability: 0.05,
                positivity_assumption_id: "positivity".into(),
                exchangeability_assumption_id: "exchangeability".into(),
                consistency_assumption_id: "consistency".into(),
                followup_assumption_id: "complete".into(),
                model_assumption_id: "specified-model".into(),
            }) else {
                return (Vec::new(), false);
            };
            let ctx = antecedent_core::ExecutionContext::for_tests(1);
            let Ok(retained) = compile_and_evidence_from_joint_static_regime(
                &compiled,
                &[&y],
                std::slice::from_ref(&confounder),
                "history-study",
                "pop",
                ("active", "reference"),
                vec![component("value")],
                Exposure::NoBetweenUnitInterference { assumption_id: "no-spill".into() },
                &ctx,
            ) else {
                return (Vec::new(), false);
            };
            let request = Request {
                population_id: "pop".into(),
                treated_regime_id: "active".into(),
                control_regime_id: "reference".into(),
                horizon: 2,
                target: Target::Regime {
                    periods: 2,
                    exchangeability_assumption_id: "exchangeability".into(),
                },
            };
            let quantity = DerivedQuantity {
                name: "regime-value".into(),
                units: "u".into(),
                expr: UtilityExpr::Input(0),
                inputs: vec![InputBinding::Measured("value".into())],
            };
            let Ok(derived) = derive_in(
                retained.numerical_evidence(),
                &request,
                &quantity,
                &antecedent_core::ExecutionContext::for_tests(0),
            ) else {
                return (Vec::new(), false);
            };
            let Some(contrast) = derived.contrast else { return (Vec::new(), false) };
            (vec![contrast], (contrast - 3.0).abs() < 1e-10)
        },
    );
}
