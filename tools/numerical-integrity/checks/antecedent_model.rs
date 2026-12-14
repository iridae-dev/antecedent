#![allow(
    non_snake_case,
    reason = "The double underscore separates the regime from the case name."
)]

use antecedent_model::nonlinear_equilibrium::{Activation, Equation};
use antecedent_model::observation_uncertainty::{GaussianSufficient, ParameterDraws};

fn one_quantity(values: Vec<f64>) -> ParameterDraws {
    ParameterDraws {
        quantities: vec!["quantity".into()],
        draws: values.len(),
        values,
        point: vec![0.0],
    }
}

#[test]
fn overflow__posterior_draw_summaries_keep_representable_moments() {
    let magnitude = 2.0_f64.powi(1023);
    let scale = 2.0_f64.powi(600);
    let constant = one_quantity(vec![magnitude, magnitude]);
    let spread = one_quantity(vec![-scale, 0.0, scale]);
    assert_eq!(
        (constant.mean(0), spread.standard_deviation(0)),
        (magnitude, scale)
    );
}

#[test]
fn cancellation__gaussian_sufficient_statistics_keep_small_cross_terms() {
    let scale = 2.0_f64.powi(53);
    let stats = GaussianSufficient::from_columns("y", &[], &[scale, 1.0, -scale, 1.0]).unwrap();
    // With no declared parents the single design column contains only ones.
    assert_eq!(stats.xty, [2.0]);
}

#[test]
fn cancellation__tanh_mechanism_retains_its_representable_derivative() {
    let equation = Equation {
        id: "activation".into(),
        intercept: 0.0,
        weights: vec![1.0],
        activation: Activation::Tanh,
        expression: None,
        parameters: Vec::new(),
    };
    for state in [-20.0_f64, 20.0, -350.0, 350.0] {
        let exponential = (-2.0 * state.abs()).exp();
        let expected = 4.0 * exponential / (1.0 + exponential).powi(2);
        let got = equation.input_derivatives(&[state]).unwrap()[0];
        assert!(
            (got / expected - 1.0).abs() <= 2e-15,
            "{state}: {got:e} vs {expected:e}"
        );
    }
}
