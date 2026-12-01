//! Observation-conditioned queries against hand-computed and enumerated truth.
//!
//! Confounded finite model (all variables binary, levels "0" / "1"):
//!   Z ~ Bernoulli(0.5)
//!   P(S = 1 | Z = 0) = 0.2, P(S = 1 | Z = 1) = 0.8
//!   P(Y = 1 | S, Z): (0,0) 0.1, (0,1) 0.5, (1,0) 0.3, (1,1) 0.9   (keyed (S, Z))
//! so that
//!   P(S = 1) = 0.5
//!   P(Y = 1, S = 1) = 0.5*0.2*0.3 + 0.5*0.8*0.9 = 0.39  ->  P(Y=1 | S=1) = 0.78
//!   P(Y = 1, S = 0) = 0.5*0.8*0.1 + 0.5*0.2*0.5 = 0.09  ->  P(Y=1 | S=0) = 0.18
//!   P(Y = 1 | do(S=1)) = 0.5*0.3 + 0.5*0.9 = 0.6
//!   P(Y = 1 | do(S=0)) = 0.5*0.1 + 0.5*0.5 = 0.3
//!
//! Measured construct (C is the construct, M a binary indicator with
//! sensitivity 0.9 and specificity 0.8, prevalence 0.1, P(Y=1|C=0)=0.1,
//! P(Y=1|C=1)=0.7):
//!   P(C=1 | M=1) = 0.09 / (0.09 + 0.18) = 1/3,  P(Y=1 | M=1) = 0.3
//!   P(C=1 | M=0) = 0.01 / (0.01 + 0.72) = 1/73, P(Y=1 | M=0) = 7.9/73
//!   whereas P(Y=1 | C=1) = 0.7 is the value a "measured as construct" read gives.

#![allow(
    clippy::needless_range_loop,
    reason = "the enumerated oracle indexes its tables by the level of each variable"
)]

use antecedent_core::ExecutionContext;
use antecedent_model::compose::{
    ComposedFinite, ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor,
    MechanismForm, MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
    TabularRow,
};
use antecedent_model::observation_query::{
    Direction, FiniteBayesModel, conditioning_and_intervention,
    observations_required_binary_signal,
};

const TOL: f64 = 1e-12;

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn level(levels: &[(String, f64)], name: &str) -> f64 {
    levels.iter().find(|(l, _)| l == name).map(|(_, p)| *p).unwrap()
}

fn table(
    var: &str,
    parents: &[(&str, &[&str])],
    levels: &[&str],
    rows: &[(&[&str], &[f64])],
) -> MechanismDescriptor {
    let level_names: Vec<String> = levels.iter().map(|s| (*s).to_owned()).collect();
    MechanismDescriptor {
        variable: var.into(),
        form: MechanismForm::Tabular {
            levels: level_names.clone(),
            rows: rows
                .iter()
                .map(|(config, probs)| TabularRow {
                    parent_levels: parents
                        .iter()
                        .zip(config.iter())
                        .map(|((p, _), l)| ((*p).to_owned(), (*l).to_owned()))
                        .collect(),
                    probabilities: level_names.iter().cloned().zip(probs.iter().copied()).collect(),
                })
                .collect(),
        },
        parents: parents
            .iter()
            .map(|(p, lv)| ParentBinding {
                variable: (*p).to_owned(),
                units: "category".into(),
                transform: "identity".into(),
                domain: Domain::Levels(lv.iter().map(|s| (*s).to_owned()).collect()),
            })
            .collect(),
        conditioning_set: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
        output_units: "category".into(),
        output_transform: "identity".into(),
        output_support: Domain::Levels(level_names),
        context: MechanismContext { population: "pop".into(), regime: "observational".into() },
        provenance: MechanismProvenance {
            origin: MechanismOrigin::Declared,
            artifact_id: format!("declared:{var}"),
            evidence_id: format!("assumed:{var}"),
        },
        latents: Vec::new(),
        uncertainty: None,
    }
}

fn spec_of(mechanisms: Vec<MechanismDescriptor>) -> ComposedModelSpec {
    let mut edges = Vec::new();
    for m in &mechanisms {
        for p in &m.parents {
            edges.push((p.variable.clone(), m.variable.clone()));
        }
    }
    ComposedModelSpec {
        target: MechanismContext { population: "pop".into(), regime: "observational".into() },
        mechanisms,
        edges,
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: true,
    }
}

const B: &[&str] = &["0", "1"];

fn confounded(signal_given_confounder: [f64; 2]) -> ComposedFinite {
    let [s0, s1] = signal_given_confounder;
    ComposedFinite::compile(&spec_of(vec![
        table("Z", &[], B, &[(&[], &[0.5, 0.5])]),
        table("S", &[("Z", B)], B, &[(&["0"], &[1.0 - s0, s0]), (&["1"], &[1.0 - s1, s1])]),
        table(
            "Y",
            &[("S", B), ("Z", B)],
            B,
            &[
                (&["0", "0"], &[0.9, 0.1]),
                (&["0", "1"], &[0.5, 0.5]),
                (&["1", "0"], &[0.7, 0.3]),
                (&["1", "1"], &[0.1, 0.9]),
            ],
        ),
    ]))
    .unwrap()
}

/// Independent enumeration of the confounded model from its structural
/// equations: a nested loop over (z, s, y), not the factorization under test.
fn enumerated(s_given_z: [f64; 2], do_s: Option<usize>) -> f64 {
    let py1 = |s: usize, z: usize| match (s, z) {
        (0, 0) => 0.1,
        (0, 1) => 0.5,
        (1, 0) => 0.3,
        _ => 0.9,
    };
    let mut p_y1 = 0.0;
    let mut p_s = 0.0;
    for z in 0..2 {
        for s in 0..2 {
            let ps = match do_s {
                Some(v) => f64::from(u8::from(v == s)),
                None => {
                    if s == 1 {
                        s_given_z[z]
                    } else {
                        1.0 - s_given_z[z]
                    }
                }
            };
            let joint = 0.5 * ps;
            // Only the S = 1 slice is reported.
            if s == 1 {
                p_s += joint;
                p_y1 += joint * py1(s, z);
            }
        }
    }
    match do_s {
        Some(_) => p_y1,
        None => p_y1 / p_s,
    }
}

#[test]
fn conditioning_and_intervention_disagree_on_a_confounded_model_and_both_are_exact() {
    let ctx = ExecutionContext::for_tests(1);
    let model = confounded([0.2, 0.8]);
    let pair = conditioning_and_intervention(&model, "Y", &[("S", "1")], &ctx).unwrap();

    near(pair.conditioning.evidence_probability, 0.5);
    near(level(&pair.conditioning.levels, "1"), 0.78);
    near(level(&pair.conditioning.levels, "0"), 0.22);
    near(level(&pair.intervention, "1"), 0.6);
    near(level(&pair.intervention, "0"), 0.4);
    near(pair.max_abs_difference, 0.18);

    // The independent enumeration agrees with both values.
    near(enumerated([0.2, 0.8], None), 0.78);
    near(enumerated([0.2, 0.8], Some(1)), 0.6);

    // S = 0: 0.18 against 0.3.
    let zero = conditioning_and_intervention(&model, "Y", &[("S", "0")], &ctx).unwrap();
    near(level(&zero.conditioning.levels, "1"), 0.18);
    near(level(&zero.intervention, "1"), 0.3);
    near(zero.max_abs_difference, 0.12);
}

#[test]
fn finite_bayes_update_matches_the_hand_computed_posterior() {
    let model = FiniteBayesModel::new(
        vec!["ill".into(), "well".into()],
        vec![0.01, 0.99],
        vec!["neg".into(), "pos".into()],
        vec![0.1, 0.9, 0.95, 0.05],
    )
    .unwrap();
    // One positive: 0.009 / (0.009 + 0.0495) = 2/13, evidence 0.0585.
    let one = model.posterior(&["pos"]).unwrap();
    near(one.hypotheses[0].1, 2.0 / 13.0);
    near(one.hypotheses[1].1, 11.0 / 13.0);
    near(one.evidence_probability, 0.0585);
    // Predictive: (2/13)*0.9 + (11/13)*0.05 = 2.35/13.
    near(one.predictive.iter().find(|(l, _)| l == "pos").unwrap().1, 2.35 / 13.0);
    near(one.predictive.iter().map(|(_, p)| p).sum::<f64>(), 1.0);

    // Two positives: 0.0081 / (0.0081 + 0.002475).
    let two = model.posterior(&["pos", "pos"]).unwrap();
    near(two.hypotheses[0].1, 0.0081 / 0.010_575);
    near(two.evidence_probability, 0.010_575);

    // Exchangeable observations: order is irrelevant.
    let a = model.posterior(&["pos", "neg", "pos"]).unwrap();
    let b = model.posterior(&["neg", "pos", "pos"]).unwrap();
    assert_eq!(a, b);
    // Posterior ill = 0.01*0.9*0.9*0.1 / (that + 0.99*0.05*0.05*0.95)
    let ill = 0.01 * 0.9 * 0.9 * 0.1;
    let well = 0.99 * 0.05 * 0.05 * 0.95;
    near(a.hypotheses[0].1, ill / (ill + well));

    // No observations returns the prior.
    let none = model.posterior(&[]).unwrap();
    near(none.hypotheses[0].1, 0.01);
    near(none.evidence_probability, 1.0);

    // The count form is the same update, without materialising the stream.
    let counts = model.posterior_from_counts(&[1, 2]).unwrap();
    assert_eq!(counts, a);
    assert_eq!(
        model.posterior_from_counts(&[1]).unwrap_err().to_string(),
        "invalid declaration: one count per observation level is required"
    );
    let long = model.posterior_from_counts(&[0, 5_000_000]).unwrap();
    assert!(long.hypotheses[0].1 > 1.0 - 1e-6);
}

#[test]
fn observations_required_for_a_binary_signal_are_the_exact_minimum() {
    // Bayes factor 0.9/0.1 = 9; prior odds 1; level 0.9 is odds 9: one reading.
    let one =
        observations_required_binary_signal(0.5, 0.9, Direction::Raise, 0.9, 0.1, 100).unwrap();
    assert_eq!(one.observations, 1);
    near(one.value_at_requirement, 0.9);
    near(one.bayes_factor_per_observation.unwrap(), 9.0);

    // Prior 0.01, Bayes factor 0.9/0.05 = 18, level 0.5: odds 1/99 -> need 99.
    // 18^1 = 18 < 99 <= 324 = 18^2: two readings, posterior 324/423.
    let two =
        observations_required_binary_signal(0.01, 0.5, Direction::Raise, 0.9, 0.05, 100).unwrap();
    assert_eq!(two.observations, 2);
    near(two.value_at_requirement, (324.0 / 99.0) / (1.0 + 324.0 / 99.0));
    // The count is a minimum: one fewer does not reach the level.
    let one_fewer = (18.0 / 99.0) / (1.0 + 18.0 / 99.0);
    assert!(one_fewer < 0.5);

    // Lowering with negative readings: factor 0.1/0.9 = 1/9 takes 0.5 to 0.1.
    let lower =
        observations_required_binary_signal(0.5, 0.1, Direction::Lower, 0.9, 0.1, 100).unwrap();
    assert_eq!(lower.observations, 1);
    near(lower.value_at_requirement, 0.1);

    // Already past the level: zero observations.
    let done =
        observations_required_binary_signal(0.7, 0.5, Direction::Raise, 0.9, 0.1, 100).unwrap();
    assert!(done.already_satisfied);
    assert_eq!(done.observations, 0);

    // A signal that rules the complement out settles it in one reading.
    let sure =
        observations_required_binary_signal(0.1, 0.99, Direction::Raise, 0.5, 0.0, 10).unwrap();
    assert_eq!(sure.observations, 1);
    near(sure.value_at_requirement, 1.0);
}

// ------------------------------------------------ continuous (Gaussian) evidence

// ------------------------------------------ observation after intervention (finite)

// ------------------------------------------------ parameter uncertainty by redraw

