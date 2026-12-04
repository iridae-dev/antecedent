//! Facade truth for the observation-query evidence-requirement and posterior-update units: the
//! public `antecedent::analysis` routes reproduce the exact-rational and 60-digit evaluation of
//! the definitions frozen in the model crate's `oracle_data/evidence_requirement_reference.json`.
//!
//! The facade posterior takes a stream of observations, so the finite-Bayes cases whose tally is
//! short enough to stream (at most 200 observations) are replayed here; the 6e8-count cases
//! cannot be expressed as an observation list and stay with the kernel check.
//!
//! The declared, joint measured and dependent measured observation queries are checked against
//! finite binary SCMs written out as tables here and enumerated over every joint configuration.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::observation_evidence::{
    required_bayes_factor, required_observations_binary_signal, required_observations_conjugate,
};
use antecedent::analysis::observation_posterior::{
    FiniteBayesInput, conjugate_posterior, finite_posterior,
};
use antecedent::analysis::observation_query::{
    DependentMeasuredObservationRequest, DependentMeasurementWire, Direction,
    JointMeasuredObservationRequest, ObservationResultWire,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    InferenceBasis, MeasuredIndicator, MechanismDeclaration, MechanismOriginKind, ObservedSlot,
    QuantityRole, ScientificQuantity, SlotProvenance, SlotValue,
};
use antecedent_core::ExecutionContext;
use antecedent_core::measurement_model::{
    ArmBinding, BinaryArmRates, ErrorStructure, MeasurementBinding, MeasurementKind,
    MeasurementModel, MeasurementParameters, MeasurementRoute, MeasurementVariable,
    ParameterEvidence, RepresentationVersion,
};
use antecedent_model::compose::{Domain, TabularRow};
use serde_json::Value;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn reference() -> Value {
    serde_json::from_str(include_str!(
        "../../antecedent-model/tests/oracle_data/evidence_requirement_reference.json"
    ))
    .expect("frozen reference")
}

fn number(value: &Value) -> f64 {
    match value {
        Value::String(text) => text.parse().expect("number"),
        other => other.as_f64().expect("number"),
    }
}

fn numbers(value: &Value) -> Vec<f64> {
    value.as_array().expect("array").iter().map(number).collect()
}

fn direction(value: &Value) -> Direction {
    if value == "raise" { Direction::Raise } else { Direction::Lower }
}

fn close(got: f64, want: f64, relative: f64, absolute: f64, what: &str) {
    assert!((got - want).abs() <= absolute + relative * want.abs(), "{what}: {got} vs {want}");
}

fn satisfied_flag(claim: &antecedent::analysis::observation_query::ObservationClaim) -> bool {
    match claim.result() {
        ObservationResultWire::RequiredObservations { already_satisfied, .. }
        | ObservationResultWire::RequiredBayesFactor { already_satisfied, .. } => {
            *already_satisfied
        }
        other => panic!("not an evidence-requirement result: {other:?}"),
    }
}

#[test]
fn facade_required_bayes_factors_equal_the_exact_odds_ratio() {
    antecedent::evidence_unit!("capability", "structural.observation_evidence_requirement");
    let reference = reference();
    for case in reference["bayes_factor"].as_array().expect("cases") {
        let claim = required_bayes_factor(
            number(&case["prior"]),
            number(&case["level"]),
            direction(&case["direction"]),
            &ctx(),
        )
        .expect("factor");
        assert_eq!(claim.operation(), "evidence_requirement");
        assert_eq!(satisfied_flag(&claim), case["already_satisfied"].as_bool().expect("flag"));
        close(
            claim.required_factor().expect("factor"),
            number(&case["factor"]),
            1e-12,
            0.0,
            &format!("{case}"),
        );
    }
}

#[test]
fn facade_binary_signal_counts_match_exact_arithmetic() {
    antecedent::evidence_unit!("capability", "structural.observation_evidence_requirement");
    let reference = reference();
    for case in reference["signal"].as_array().expect("cases") {
        let result = required_observations_binary_signal(
            number(&case["prior"]),
            number(&case["level"]),
            direction(&case["direction"]),
            number(&case["rate_h"]),
            number(&case["rate_c"]),
            case["max"].as_u64().expect("max"),
            InferenceBasis::DeclaredModel,
            &ctx(),
        );
        let what = format!("{case}");
        match case["status"].as_str().expect("status") {
            "satisfied" => {
                let claim = result.expect("satisfied");
                assert!(satisfied_flag(&claim) && claim.required_observations().unwrap().0 == 0);
            }
            "ok" => {
                let claim = result.unwrap_or_else(|e| panic!("{what}: {e:?}"));
                let (n, value) = claim.required_observations().expect("count");
                assert_eq!(n, case["n"].as_u64().expect("n"), "{what}");
                close(value, number(&case["value"]), 1e-9, 1e-12, &what);
                if let (
                    Some(bf),
                    ObservationResultWire::RequiredObservations { bayes_factor_bits, .. },
                ) = (case["bf"].as_str(), claim.result())
                {
                    close(
                        f64::from_bits(bayes_factor_bits.expect("factor")),
                        bf.parse().expect("bf"),
                        1e-12,
                        0.0,
                        &what,
                    );
                }
            }
            // The signal cannot move the probability, or the budget is exhausted.
            _ => {
                let refusal = result.expect_err(&what);
                assert_eq!(refusal.code(), "evidence_cannot_reach_level", "{what}");
            }
        }
    }
}

#[test]
fn facade_conjugate_counts_are_the_exact_rational_ceiling() {
    antecedent::evidence_unit!("capability", "structural.observation_evidence_requirement");
    let reference = reference();
    for case in reference["conjugate"].as_array().expect("cases") {
        let claim = required_observations_conjugate(
            number(&case["a"]),
            number(&case["b"]),
            number(&case["level"]),
            direction(&case["direction"]),
            1 << 24,
            InferenceBasis::DeclaredModel,
            &ctx(),
        )
        .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let (n, value) = claim.required_observations().expect("count");
        let what = format!("{case}");
        if case["status"] == "satisfied" {
            assert!(satisfied_flag(&claim) && n == 0, "{what}");
            close(value, number(&case["mean"]), 1e-14, 0.0, &what);
        } else {
            assert_eq!(n, case["n"].as_u64().expect("n"), "{what}");
            close(value, number(&case["value"]), 1e-12, 0.0, &what);
        }
    }
}

#[test]
#[allow(
    clippy::cast_possible_truncation,
    reason = "the fixture uses bounded dimensions and indices"
)]
fn facade_finite_bayes_posteriors_match_the_exact_reference() {
    antecedent::evidence_unit!("capability", "structural.observation_posterior_update");
    let reference = reference();
    let mut replayed = 0;
    for case in reference["bayes_models"].as_array().expect("models") {
        let counts: Vec<u64> = case["counts"]
            .as_array()
            .expect("counts")
            .iter()
            .map(|c| c.as_u64().expect("count"))
            .collect();
        if counts.iter().sum::<u64>() > 200 {
            continue;
        }
        replayed += 1;
        let prior = numbers(&case["prior"]);
        let levels = case["levels"].as_u64().expect("levels") as usize;
        let model = FiniteBayesInput {
            hypotheses: (0..prior.len()).map(|h| format!("h{h}")).collect(),
            prior,
            observation_levels: (0..levels).map(|o| format!("o{o}")).collect(),
            likelihood: numbers(&case["likelihood"]),
        };
        let mut stream: Vec<String> = counts
            .iter()
            .enumerate()
            .flat_map(|(o, c)| vec![format!("o{o}"); *c as usize])
            .collect();
        // Order does not matter: read the stream reversed.
        stream.reverse();
        let claim =
            finite_posterior(&model, &stream, InferenceBasis::DeclaredModel, &ctx()).expect("post");
        let what = format!("{case}");
        assert_eq!(claim.operation(), "posterior_update");
        assert_eq!(claim.inference_basis(), "exact_given_declared_model");
        let posterior = claim.posterior().expect("posterior");
        for ((_, p), w) in posterior.iter().zip(numbers(&case["posterior"])) {
            close(*p, w, 1e-9, 1e-12, &format!("posterior {what}"));
        }
        let ObservationResultWire::FinitePosterior { log_evidence_bits, predictive, .. } =
            claim.result()
        else {
            panic!("not a finite posterior");
        };
        close(
            f64::from_bits(*log_evidence_bits),
            number(&case["log_evidence"]),
            1e-11,
            1e-11,
            &format!("log evidence {what}"),
        );
        for ((_, p), w) in predictive.iter().zip(numbers(&case["predictive"])) {
            close(f64::from_bits(*p), w, 1e-9, 1e-12, &format!("predictive {what}"));
        }
    }
    assert!(replayed >= 4, "the streamable reference cases ran");
}

#[test]
fn facade_conjugate_updates_are_exact() {
    antecedent::evidence_unit!("capability", "structural.observation_posterior_update");
    let reference = reference();
    for case in reference["beta"].as_array().expect("cases") {
        let (a, b) = (number(&case["a"]), number(&case["b"]));
        let (s, f) = (case["s"].as_u64().expect("s"), case["f"].as_u64().expect("f"));
        let claim = conjugate_posterior(a, b, s, f, InferenceBasis::DeclaredModel, &ctx())
            .unwrap_or_else(|e| panic!("{case}: {e:?}"));
        let (alpha, beta, predictive) = claim.conjugate_posterior().expect("conjugate");
        close(alpha, number(&case["alpha"]), 1e-15, 0.0, &format!("{case}"));
        close(beta, number(&case["beta"]), 1e-15, 0.0, &format!("{case}"));
        close(predictive, number(&case["mean_post"]), 1e-14, 0.0, &format!("{case}"));
    }
}

// -- structural.declared_observation, structural.joint_measured_observation,
// -- structural.dependent_measured_observation ------------------------------------------------
//
// Finite binary SCMs declared as tables and the laws they imply, enumerated here over every
// joint configuration without calling the library: the conditional law is a ratio of joint
// sums, the interventional law the truncated factorization, and a measured indicator enters
// through its declared likelihood `P(recorded | construct)`.

const EXACT: f64 = 1e-12;

fn level_of(levels: &[(String, f64)], name: &str) -> f64 {
    levels.iter().find(|(l, _)| l == name).map(|(_, p)| *p).expect("a published level")
}

fn binary_quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: match variable {
            "S" => QuantityRole::Treatment,
            "Y" => QuantityRole::Outcome,
            _ => QuantityRole::Covariate,
        },
        units: "category".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

/// A declared binary table: each row is a parent configuration and `[P(0), P(1)]`.
fn binary_table(variable: &str, parents: &[&str], rows: &[(&[&str], [f64; 2])]) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    MechanismInput {
        declaration: MechanismDeclaration {
            output: binary_quantity(variable),
            parents: parents.iter().map(|p| binary_quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Declared,
            artifact_id: format!("declared:{variable}"),
            evidence_id: format!("assumed:{variable}"),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: rows
                .iter()
                .map(|(config, p)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|(parent, l)| ((*parent).to_owned(), (*l).to_owned()))
                        .collect(),
                    probabilities: vec![("0".to_owned(), p[0]), ("1".to_owned(), p[1])],
                })
                .collect(),
        },
        output_support: Domain::Levels(levels.clone()),
        parent_domains: parents
            .iter()
            .map(|p| ((*p).to_owned(), Domain::Levels(levels.clone())))
            .collect(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn composition(mechanisms: Vec<MechanismInput>) -> PreparedMechanismComposition {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.declaration.parents {
            edges.push((p.variable_id.clone(), m.declaration.output.variable_id.clone()));
        }
    }
    StudyBuilder::mechanism_composition(
        MechanismCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            edges,
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        &ctx(),
    )
    .expect("a coherent declared composition")
}

// Confounded SCM: Z -> S, Z -> Y, S -> Y.
const P_Z1: f64 = 0.5;
const P_S1_GIVEN_Z: [f64; 2] = [0.2, 0.8];
const P_Y1_GIVEN_SZ: [[f64; 2]; 2] = [[0.1, 0.5], [0.3, 0.9]]; // [s][z]

// Construct SCM: C -> Y, with the construct observed only through indicators.
const P_C1: f64 = 0.1;
const P_Y1_GIVEN_C: [f64; 2] = [0.1, 0.7];

fn bernoulli(p1: f64, level: usize) -> f64 {
    if level == 1 { p1 } else { 1.0 - p1 }
}

fn confounded_scm() -> PreparedMechanismComposition {
    let (s0, s1) = (P_S1_GIVEN_Z, P_Y1_GIVEN_SZ);
    composition(vec![
        binary_table("Z", &[], &[(&[], [1.0 - P_Z1, P_Z1])]),
        binary_table(
            "S",
            &["Z"],
            &[(&["0"], [1.0 - s0[0], s0[0]]), (&["1"], [1.0 - s0[1], s0[1]])],
        ),
        binary_table(
            "Y",
            &["S", "Z"],
            &[
                (&["0", "0"], [1.0 - s1[0][0], s1[0][0]]),
                (&["0", "1"], [1.0 - s1[0][1], s1[0][1]]),
                (&["1", "0"], [1.0 - s1[1][0], s1[1][0]]),
                (&["1", "1"], [1.0 - s1[1][1], s1[1][1]]),
            ],
        ),
    ])
}

fn construct_scm() -> PreparedMechanismComposition {
    let y = P_Y1_GIVEN_C;
    composition(vec![
        binary_table("C", &[], &[(&[], [1.0 - P_C1, P_C1])]),
        binary_table("Y", &["C"], &[(&["0"], [1.0 - y[0], y[0]]), (&["1"], [1.0 - y[1], y[1]])]),
    ])
}

/// `P(Y = 1 | construct evidence)` by enumeration over `C`, with `likelihood[c]` the declared
/// probability of the recorded evidence given `C = c`.
fn construct_posterior_outcome(likelihood: [f64; 2]) -> f64 {
    let mut joint = 0.0;
    let mut evidence = 0.0;
    for c in 0..2 {
        let weight = bernoulli(P_C1, c) * likelihood[c];
        evidence += weight;
        joint += weight * P_Y1_GIVEN_C[c];
    }
    joint / evidence
}

/// The declared observation queries on a confounded binary SCM: `P(Y = 1 | S = s)`, the
/// evidence probability `P(S = s)` and `P(Y = 1 | do(S = s))` for both levels of `S` equal, to
/// 1e-12, the ratio of joint sums and the truncated factorization enumerated here over every
/// `(Z, S, Y)` configuration of the declared tables.
#[test]
fn declared_observation_laws_equal_the_enumerated_scm() {
    let prepared = confounded_scm();
    for s in 0..2usize {
        let level = s.to_string();
        let conditioning = prepared
            .condition_on(
                "Y",
                &[ObservedSlot {
                    variable_id: "S".into(),
                    level: level.clone(),
                    provenance: SlotProvenance::Recorded,
                    value: SlotValue::Direct,
                }],
                &ctx(),
            )
            .expect("the conditioning claim");
        let intervention = prepared
            .intervene_on("Y", &[("S".to_owned(), level.clone())], &ctx())
            .expect("the interventional claim");
        antecedent::evidence_unit!("capability", "structural.declared_observation");

        // Enumerate the joint P(z, s', y) = P(z) P(s' | z) P(y | s', z).
        let mut evidence = 0.0;
        let mut joint_y1 = 0.0;
        let mut do_y1 = 0.0;
        for z in 0..2usize {
            for s_prime in 0..2usize {
                for y in 0..2usize {
                    let p = bernoulli(P_Z1, z)
                        * bernoulli(P_S1_GIVEN_Z[z], s_prime)
                        * bernoulli(P_Y1_GIVEN_SZ[s_prime][z], y);
                    if s_prime == s {
                        evidence += p;
                        if y == 1 {
                            joint_y1 += p;
                        }
                    }
                }
            }
            // Truncated factorization: S's mechanism is removed and S is fixed at s.
            do_y1 += bernoulli(P_Z1, z) * P_Y1_GIVEN_SZ[s][z];
        }
        let conditional = level_of(&conditioning.conditional_levels().expect("levels"), "1");
        assert!((conditional - joint_y1 / evidence).abs() <= EXACT, "s={s}: {conditional}");
        let reported_evidence = conditioning.evidence_probability().expect("evidence");
        assert!((reported_evidence - evidence).abs() <= EXACT, "s={s}: {reported_evidence}");
        let interventional = level_of(&intervention.interventional_levels().expect("levels"), "1");
        assert!((interventional - do_y1).abs() <= EXACT, "s={s}: {interventional}");
        // Both laws sum to one.
        let total: f64 =
            conditioning.conditional_levels().expect("levels").iter().map(|(_, p)| p).sum();
        assert!((total - 1.0).abs() <= EXACT);
    }
}

fn assay_representation() -> RepresentationVersion {
    RepresentationVersion { coordinate_system_id: "assay".into(), version: 1 }
}

fn binary_assay(indicator: &str, sensitivity: f64, specificity: f64) -> MeasurementModel {
    MeasurementModel {
        model_id: format!("validation:{indicator}"),
        route: MeasurementRoute::BinaryMisclassification,
        indicator: MeasurementVariable {
            id: indicator.into(),
            kind: MeasurementKind::NoisyMisclassified,
            units: "category".into(),
        },
        construct: MeasurementVariable {
            id: "C".into(),
            kind: MeasurementKind::LatentScientific,
            units: "category".into(),
        },
        binding: MeasurementBinding {
            population_id: "pop".into(),
            regime_id: "observational".into(),
            arm: ArmBinding::AllArms,
        },
        structure: ErrorStructure::NonDifferential,
        parameters: MeasurementParameters::Binary {
            rates: vec![BinaryArmRates {
                arm_id: None,
                sensitivity,
                specificity,
                sensitivity_variance: 0.0,
                specificity_variance: 0.0,
            }],
            min_youden: 0.1,
        },
        representation: assay_representation(),
        evidence: ParameterEvidence::Declared { declarer: "lab".into() },
    }
}

fn measured_slot(
    indicator: &str,
    sensitivity: f64,
    specificity: f64,
    recorded: usize,
) -> ObservedSlot {
    ObservedSlot {
        variable_id: "C".into(),
        level: recorded.to_string(),
        provenance: SlotProvenance::Recorded,
        value: SlotValue::Measured(MeasuredIndicator {
            indicator_id: indicator.into(),
            kind: MeasurementKind::NoisyMisclassified,
            model: Some(binary_assay(indicator, sensitivity, specificity)),
            positive_level: Some("1".into()),
            representation: assay_representation(),
        }),
    }
}

/// `P(recorded | C = c)` of a binary indicator with the declared sensitivity and specificity.
fn indicator_likelihood(sensitivity: f64, specificity: f64, recorded: usize, c: usize) -> f64 {
    let positive = if c == 1 { sensitivity } else { 1.0 - specificity };
    bernoulli(positive, recorded)
}

/// The compiled joint measured observation over two indicators conditionally independent given
/// the construct (sensitivities 0.9 and 0.7, specificity 0.8 each) publishes, for every one of
/// the four recorded pairs, `P(Y = 1 | both records)` equal to 1e-12 to the enumeration over
/// `C` of `P(c) P(a | c) P(b | c) P(Y = 1 | c)` normalized by the evidence.
#[test]
fn joint_measured_observation_equals_the_enumerated_two_indicator_posterior() {
    let prepared = construct_scm();
    let (first, second) = ((0.9, 0.8), (0.7, 0.8));
    for a in 0..2usize {
        for b in 0..2usize {
            let request = JointMeasuredObservationRequest {
                outcome: "Y".into(),
                conditioning: vec![
                    measured_slot("test_a", first.0, first.1, a),
                    measured_slot("test_b", second.0, second.1, b),
                ],
                interventions: Vec::new(),
                dependence: "conditionally_independent_given_construct".into(),
            };
            let claim = prepared
                .compile_joint_measured_observation(&request)
                .expect("the joint compiler")
                .execute(&ctx())
                .expect("the joint conditional law");
            antecedent::evidence_unit!("capability", "structural.joint_measured_observation");
            let likelihood = [0, 1].map(|c| {
                indicator_likelihood(first.0, first.1, a, c)
                    * indicator_likelihood(second.0, second.1, b, c)
            });
            let truth = construct_posterior_outcome(likelihood);
            let got = level_of(&claim.conditional_levels().expect("levels"), "1");
            assert!((got - truth).abs() <= EXACT, "records ({a}, {b}): {got} vs {truth}");
        }
    }
}

/// The compiled dependent measured observation with the declared joint misclassification table
/// `P(a, b | C)` (construct 0: 0.7, 0.1, 0.1, 0.1; construct 1: 0.05, 0.05, 0.05, 0.85 over
/// `(a, b)` = 00, 01, 10, 11) publishes, for every one of the four recorded pairs,
/// `P(Y = 1 | a, b)` equal to 1e-12 to the enumeration over `C` of
/// `P(c) P(a, b | c) P(Y = 1 | c)` normalized by the evidence, read from the same table written
/// here as a nested array.
#[test]
fn dependent_measured_observation_equals_the_enumerated_joint_error_table() {
    let prepared = construct_scm();
    // table[c][a][b] = P(a, b | C = c); the indicators are dependent given the construct.
    let table = [[[0.7_f64, 0.1], [0.1, 0.1]], [[0.05, 0.05], [0.05, 0.85]]];
    let probability_bits: Vec<u64> =
        table.iter().flatten().flatten().copied().map(f64::to_bits).collect();
    for a in 0..2usize {
        for b in 0..2usize {
            let request = DependentMeasuredObservationRequest {
                outcome: "Y".into(),
                observed: Vec::new(),
                measured: vec![
                    ("assay_a".to_owned(), a.to_string()),
                    ("assay_b".to_owned(), b.to_string()),
                ],
                interventions: Vec::new(),
                error_law: DependentMeasurementWire {
                    construct: "C".into(),
                    population_id: "pop".into(),
                    regime_id: "observational".into(),
                    evidence_id: "joint-assay-validation".into(),
                    indicator_ids: vec!["assay_a".into(), "assay_b".into()],
                    indicator_levels: vec![
                        vec!["0".into(), "1".into()],
                        vec!["0".into(), "1".into()],
                    ],
                    construct_levels: vec!["0".into(), "1".into()],
                    probability_bits: probability_bits.clone(),
                },
            };
            let claim = prepared
                .compile_dependent_measured_observation(&request)
                .expect("the dependent-error compiler")
                .execute(&ctx())
                .expect("the joint-error conditional law");
            antecedent::evidence_unit!("capability", "structural.dependent_measured_observation");
            let truth = construct_posterior_outcome([table[0][a][b], table[1][a][b]]);
            let got = level_of(&claim.conditional_levels().expect("levels"), "1");
            assert!((got - truth).abs() <= EXACT, "records ({a}, {b}): {got} vs {truth}");
        }
    }
}
