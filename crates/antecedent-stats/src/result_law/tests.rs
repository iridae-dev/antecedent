//! Engineering tests of the result-law forms. Expected values are derived by hand beside each
//! assertion.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CausalRng, ExecutionContext, SemanticDigest};

use super::empirical::{RankOutcome, bracket_ranks};
use super::*;

const ALL_OPERATIONS: [Operation; 15] = [
    Operation::Sample,
    Operation::Cdf,
    Operation::Quantile,
    Operation::Density,
    Operation::Pmf,
    Operation::Mean,
    Operation::Variance,
    Operation::Covariance,
    Operation::LinearMap,
    Operation::Marginalise,
    Operation::IndependentSum,
    Operation::ProbabilityGreater,
    Operation::ExpectedShortfall,
    Operation::ConditionalLaw,
    Operation::InterventionLaw,
];

/// The standard normal density at 1: `exp(-1/2) / sqrt(2 pi)`.
const DENSITY_AT_ONE: f64 = 0.241_970_724_519_143_37;
/// The standard normal CDF at 1.
const CDF_AT_ONE: f64 = 0.841_344_746_068_542_9;
/// The standard normal CDF at -1, `1 - Phi(1)`.
const CDF_AT_MINUS_ONE: f64 = 0.158_655_253_931_457_05;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0)
}

fn digest(tag: u8) -> SemanticDigest {
    SemanticDigest::from_bytes([tag; 32])
}

fn token() -> Independence {
    Independence::from_evidence(digest(200))
}

fn gaussian(mean: Vec<f64>, covariance: &[f64]) -> GaussianLaw {
    GaussianLaw::new(mean, covariance, NormalityBasis::DeclaredModelLaw).expect("valid gaussian")
}

fn coord(k: usize, i: usize) -> LinearFunctional {
    LinearFunctional::coordinate(k, i).expect("coordinate")
}

fn table(support: &[f64], probabilities: &[f64]) -> TableLaw {
    TableLaw::new(support.to_vec(), probabilities.to_vec()).expect("valid table")
}

/// The draws `1, 2, ..., n` of one coordinate.
fn lattice(n: usize) -> DrawsLaw {
    let values = (1..=n).map(|v| v as f64).collect();
    DrawsLaw::new(values, 1, None, AlignmentKey::Unaligned).expect("lattice")
}

fn settings() -> EmpiricalSettings {
    EmpiricalSettings::new(0.95).expect("confidence")
}

fn close(actual: f64, expected: f64, tolerance: f64) {
    assert!((actual - expected).abs() <= tolerance, "{actual} differs from {expected}");
}

fn symmetric_mixture() -> MixtureLaw {
    // 0.5 N(-1, 1) + 0.5 N(1, 1)
    MixtureLaw::new(
        vec![0.5, 0.5],
        vec![gaussian(vec![-1.0], &[1.0]), gaussian(vec![1.0], &[1.0])],
        MixtureBasis::PosteriorOverStructures,
    )
    .expect("mixture")
}

fn one_of_each_form() -> Vec<ResultLaw> {
    vec![
        ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).expect("moments")),
        ResultLaw::Gaussian(gaussian(vec![0.0], &[1.0])),
        ResultLaw::Mixture(symmetric_mixture()),
        ResultLaw::Table(table(&[0.0, 1.0], &[0.5, 0.5])),
        ResultLaw::LocationScale(LocationScaleLaw::new(0.0, 1.0, 5.0).expect("student")),
        ResultLaw::Product(
            ProductLaw::new(
                vec![ProductFactor::Beta(BetaFactor::new(2.0, 2.0).expect("beta"))],
                &token(),
            )
            .expect("product"),
        ),
        ResultLaw::Draws(lattice(5)),
    ]
}

/// Call the method for `operation` on a one-coordinate law; `None` for an operation no method
/// exists for.
fn invoke(law: &ResultLaw, operation: Operation) -> Option<Result<(), ResultLawError>> {
    let context = ctx();
    let mut rng = CausalRng::from_seed(1);
    let f = coord(1, 0);
    let s = settings();
    Some(match operation {
        Operation::Sample => law.sample(2, &mut rng, &context).map(|_| ()),
        Operation::Cdf => law.cdf(&f, 0.0).map(|_| ()),
        Operation::Quantile => law.quantile(&f, 0.5, 1e-6, &context).map(|_| ()),
        Operation::Density => law.density(&f, 0.0).map(|_| ()),
        Operation::Pmf => law.pmf(0.0).map(|_| ()),
        Operation::Mean => law.mean().map(|_| ()),
        Operation::Variance => law.variance(&f).map(|_| ()),
        Operation::Covariance => law.covariance().map(|_| ()),
        Operation::LinearMap => law.linear_map(&[1.0], 1, None, &context).map(|_| ()),
        Operation::Marginalise => law.marginalise(&[0], &context).map(|_| ()),
        Operation::IndependentSum => law.independent_sum(law, &token(), &context).map(|_| ()),
        Operation::ProbabilityGreater => probability_greater(law, 0, 0, &s, &context).map(|_| ()),
        Operation::ExpectedShortfall => {
            expected_shortfall_of_difference(law, 0, 0, &s, &context).map(|_| ())
        }
        _ => return None,
    })
}

#[test]
fn every_form_refuses_each_undeclared_operation_naming_form_and_operation() {
    for law in one_of_each_form() {
        for operation in ALL_OPERATIONS {
            let declared = law.declares(operation);
            // A draw set answers the two comparisons with an empirical statement, and says so.
            let empirical_comparison = matches!(law, ResultLaw::Draws(_))
                && matches!(
                    operation,
                    Operation::ProbabilityGreater | Operation::ExpectedShortfall
                );
            match invoke(&law, operation) {
                None => assert!(!declared, "{operation} has no method but is declared"),
                Some(outcome) if !declared && !empirical_comparison => assert_eq!(
                    outcome.err(),
                    Some(ResultLawError::UndeclaredOperation { form: law.form(), operation }),
                    "{} {operation}",
                    law.form()
                ),
                Some(outcome) => assert!(
                    !matches!(outcome, Err(ResultLawError::UndeclaredOperation { .. })),
                    "{} declares {operation} but refused it",
                    law.form()
                ),
            }
        }
    }
}

#[test]
fn the_refusal_message_names_the_form_and_the_operation() {
    let law = ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).expect("moments"));
    let message = law.cdf(&coord(1, 0), 0.0).expect_err("moments declare no cdf").to_string();
    assert!(message.contains("moments") && message.contains("cdf"), "{message}");
}

#[test]
fn moments_alone_declare_no_distribution() {
    let law =
        ResultLaw::Moments(MomentsLaw::new(vec![1.0, 2.0], &[4.0, 1.0, 1.0, 9.0]).expect("m"));
    for operation in [Operation::Sample, Operation::Cdf, Operation::Quantile, Operation::Density] {
        assert!(!law.declares(operation));
    }
    assert!(law.declares(Operation::Mean) && law.declares(Operation::Covariance));
    // Var(X0 + X1) = 4 + 9 + 2 * 1 = 15.
    let f = LinearFunctional::new(vec![1.0, 1.0], 0.0).expect("functional");
    close(law.variance(&f).expect("variance"), 15.0, 1e-12);
    // The exact linear map of moments stays moments: A = [[1, 1], [1, -1]], shift (0, 1).
    // mean' = (1 + 2, 1 - 2 + 1) = (3, 0); cov' = [[15, -5], [-5, 11]] (4 - 9 = -5, 4 + 9 - 2 = 11).
    let a = [1.0, 1.0, 1.0, -1.0];
    let mapped = law.linear_map(&a, 2, Some(&[0.0, 1.0]), &ctx()).expect("map");
    assert!(matches!(mapped, ResultLaw::Moments(_)));
    assert_eq!(mapped.mean().expect("mean"), vec![3.0, 0.0]);
    let cov = mapped.covariance().expect("covariance");
    for (got, want) in cov.iter().zip([15.0, -5.0, -5.0, 11.0]) {
        close(*got, want, 1e-12);
    }
}

#[test]
fn covariance_validation_refuses_asymmetric_and_indefinite_matrices() {
    assert!(MomentsLaw::new(vec![0.0, 0.0], &[1.0, 0.5, 0.0, 1.0]).is_err());
    // [[1, 2], [2, 1]] has eigenvalues 3 and -1.
    assert!(matches!(
        GaussianLaw::new(vec![0.0, 0.0], &[1.0, 2.0, 2.0, 1.0], NormalityBasis::DeclaredModelLaw),
        Err(ResultLawError::Invalid { form: LawForm::Gaussian, .. })
    ));
    // A singular but positive semidefinite matrix is accepted.
    assert!(MomentsLaw::new(vec![0.0, 0.0], &[1.0, 1.0, 1.0, 1.0]).is_ok());
    assert!(MomentsLaw::new(vec![f64::NAN], &[1.0]).is_err());
    assert!(MomentsLaw::new(vec![0.0], &[1.0, 2.0]).is_err());
}

#[test]
fn standard_normal_quantile_and_cdf() {
    let law = ResultLaw::Gaussian(gaussian(vec![0.0], &[1.0]));
    let f = coord(1, 0);
    let q = law.quantile(&f, 0.975, 1e-6, &ctx()).expect("quantile");
    // z_{0.975} = 1.959964 to six places, and a closed form carries a zero tolerance.
    close(q.lower(), 1.959_964, 1e-6);
    assert!(q.width() <= f64::EPSILON);
    close(law.cdf(&f, 1.959_964).expect("cdf"), 0.975, 1e-8);
    close(law.cdf(&f, 0.0).expect("cdf"), 0.5, 1e-15);
    // phi(0) = 1 / sqrt(2 pi)
    close(law.density(&f, 0.0).expect("density"), 0.398_942_280_401_432_7, 1e-12);
}

#[test]
fn gaussian_linear_map_of_a_hand_case() {
    // X ~ N((1, 2), [[4, 1], [1, 9]]); Y = A X + (0, 1) with A = [[1, 1], [1, -1]].
    // Var(X0 + X1) = 4 + 9 + 2 = 15, Var(X0 - X1) = 4 + 9 - 2 = 11, Cov = 4 - 9 = -5.
    let law = ResultLaw::Gaussian(
        GaussianLaw::new(
            vec![1.0, 2.0],
            &[4.0, 1.0, 1.0, 9.0],
            NormalityBasis::ExactConjugatePosterior,
        )
        .expect("gaussian"),
    );
    let mapped = law.linear_map(&[1.0, 1.0, 1.0, -1.0], 2, Some(&[0.0, 1.0]), &ctx()).expect("map");
    let ResultLaw::Gaussian(g) = &mapped else { panic!("a Gaussian maps to a Gaussian") };
    assert_eq!(g.basis(), NormalityBasis::ExactConjugatePosterior);
    assert_eq!(g.mean(), &[3.0, 0.0]);
    for (got, want) in g.covariance().iter().zip([15.0, -5.0, -5.0, 11.0]) {
        close(*got, want, 1e-12);
    }
    // Marginalising to coordinate 1 then 0 reorders the coordinates.
    let swapped = law.marginalise(&[1, 0], &ctx()).expect("marginal");
    assert_eq!(swapped.mean().expect("mean"), vec![2.0, 1.0]);
    for (got, want) in swapped.covariance().expect("cov").iter().zip([9.0, 1.0, 1.0, 4.0]) {
        close(*got, want, 1e-12);
    }
    // A map of the wrong shape is refused.
    assert!(law.linear_map(&[1.0, 1.0, 1.0], 2, None, &ctx()).is_err());
    assert!(law.marginalise(&[2], &ctx()).is_err());
}

#[test]
fn gaussian_joint_density_and_singular_functionals() {
    // N(0, I_2) at the origin: 1 / (2 pi).
    let identity = gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]);
    close(identity.joint_density(&[0.0, 0.0]).expect("density"), 0.159_154_943_091_895_35, 1e-12);
    // A perfectly correlated pair has no joint density and a point-mass difference.
    let singular = gaussian(vec![0.0, 1.0], &[1.0, 1.0, 1.0, 1.0]);
    assert!(!singular.is_nonsingular());
    assert!(matches!(singular.joint_density(&[0.0, 0.0]), Err(ResultLawError::Undefined { .. })));
    let difference = LinearFunctional::difference(2, 1, 0).expect("difference");
    assert!(matches!(singular.density(&difference, 1.0), Err(ResultLawError::Undefined { .. })));
    // The difference is the point mass at 1: its CDF is a step at 1.
    close(singular.cdf(&difference, 0.5).expect("cdf"), 0.0, 0.0);
    close(singular.cdf(&difference, 1.0).expect("cdf"), 1.0, 0.0);
}

#[test]
fn symmetric_mixture_cdf_mean_variance_and_certified_median() {
    let law = ResultLaw::Mixture(symmetric_mixture());
    let f = coord(1, 0);
    // CDF(0) = 0.5 Phi(1) + 0.5 Phi(-1) = 0.5 because Phi(1) + Phi(-1) = 1.
    close(law.cdf(&f, 0.0).expect("cdf"), 0.5, 1e-15);
    // Mean 0.5 (-1) + 0.5 (1) = 0; variance sum w (v + m^2) = 1 + 1 = 2.
    close(law.mean().expect("mean")[0], 0.0, 1e-15);
    close(law.covariance().expect("covariance")[0], 2.0, 1e-14);
    close(law.variance(&f).expect("variance"), 2.0, 1e-14);
    // Density at 0: 0.5 phi(1) + 0.5 phi(-1) = phi(1) = 0.2419707245.
    close(law.density(&f, 0.0).expect("density"), 0.241_970_724_519_143_37, 1e-12);
    // The certified median brackets 0 within the declared tolerance.
    let median = law.quantile(&f, 0.5, 1e-6, &ctx()).expect("median");
    assert!(median.lower() <= 0.0 && 0.0 <= median.upper(), "{median:?}");
    assert!(median.width() <= 1e-6);
    close(median.tolerance(), 1e-6, 0.0);
    // And a tail quantile satisfies its defining inequality on the exact CDF.
    let tail = law.quantile(&f, 0.975, 1e-9, &ctx()).expect("tail");
    assert!(law.cdf(&f, tail.lower()).expect("cdf") < 0.975);
    assert!(law.cdf(&f, tail.upper()).expect("cdf") >= 0.975);
    assert!(tail.width() <= 1e-9);
    // A tolerance below the spacing of doubles is refused, not claimed.
    assert!(matches!(
        law.quantile(&f, 0.975, 1e-30, &ctx()),
        Err(ResultLawError::ToleranceUnreachable { .. })
    ));
    assert!(law.quantile(&f, 0.975, 0.0, &ctx()).is_err());
}

#[test]
fn mixture_moments_ignore_inactive_extremes_and_scale_before_squaring() {
    let law = |weight| {
        MixtureLaw::new(
            vec![1.0, weight],
            vec![gaussian(vec![0.0], &[2.0]), gaussian(vec![1e200], &[1.0])],
            MixtureBasis::PredictiveStacking,
        )
        .unwrap()
    };
    let f = coord(1, 0);
    let inactive = law(0.0);
    close(inactive.variance(&f).unwrap(), 2.0, 1e-14);
    close(inactive.covariance()[0], 2.0, 1e-14);
    assert_eq!(inactive.weights().len(), 2);
    let rare = law(1e-200);
    close(rare.variance(&f).unwrap() / 1e200, 1.0, 1e-14);
    close(rare.covariance()[0] / 1e200, 1.0, 1e-14);
    let extreme = ResultLaw::Gaussian(gaussian(vec![1e308], &[1.0]));
    let median = extreme.quantile(&f, 0.5, 1e-9, &ctx()).unwrap();
    assert!(median.midpoint().is_finite());
}

#[test]
fn mixture_total_variance_with_unequal_weights() {
    // 0.25 N(0, 1) + 0.75 N(4, 2): mean 0.75 * 4 = 3.
    // variance = 0.25 (1 + (0 - 3)^2) + 0.75 (2 + (4 - 3)^2) = 2.5 + 2.25 = 4.75.
    let law = MixtureLaw::new(
        vec![0.25, 0.75],
        vec![gaussian(vec![0.0], &[1.0]), gaussian(vec![4.0], &[2.0])],
        MixtureBasis::PredictiveStacking,
    )
    .expect("mixture");
    close(law.mean()[0], 3.0, 1e-15);
    close(law.covariance()[0], 4.75, 1e-14);
    close(law.variance(&coord(1, 0)).expect("variance"), 4.75, 1e-14);
    assert_eq!(law.basis().label(), "predictive_stacking");
    assert!(!law.basis().weights_are_posterior_probabilities());
    assert!(MixtureBasis::PosteriorOverHyperparameterGrid.weights_are_posterior_probabilities());
}

#[test]
fn mixture_validation_and_componentwise_maps() {
    let g = || gaussian(vec![0.0], &[1.0]);
    let basis = MixtureBasis::PosteriorOverStructures;
    assert!(MixtureLaw::new(vec![0.5, 0.4], vec![g(), g()], basis).is_err());
    assert!(MixtureLaw::new(vec![1.5, -0.5], vec![g(), g()], basis).is_err());
    assert!(MixtureLaw::new(vec![1.0], vec![g(), g()], basis).is_err());
    assert!(
        MixtureLaw::new(
            vec![0.5, 0.5],
            vec![g(), gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0])],
            basis
        )
        .is_err()
    );
    // Components (0, 0) and (2, 4) with equal weights; map to the sum X0 + X1 and shift by 1.
    let two = |m: [f64; 2]| gaussian(m.to_vec(), &[1.0, 0.0, 0.0, 1.0]);
    let law = ResultLaw::Mixture(
        MixtureLaw::new(vec![0.5, 0.5], vec![two([0.0, 0.0]), two([2.0, 4.0])], basis)
            .expect("mixture"),
    );
    let mapped = law.linear_map(&[1.0, 1.0], 1, Some(&[1.0]), &ctx()).expect("map");
    // Component means 0 + 1 = 1 and 6 + 1 = 7, each of variance 2; mean 4; variance
    // 0.5 (2 + 9) + 0.5 (2 + 9) = 11.
    close(mapped.mean().expect("mean")[0], 4.0, 1e-14);
    close(mapped.covariance().expect("cov")[0], 11.0, 1e-13);
    let ResultLaw::Mixture(m) = mapped else { panic!("a mixture maps to a mixture") };
    assert_eq!(m.basis(), basis);
}

#[test]
#[allow(clippy::float_cmp, reason = "the atoms, masses and their cdf values are the exact table")]
fn table_generalised_inverse_at_the_jump_points() {
    // Atoms 0, 1, 3 with mass 0.25, 0.25, 0.5: F = 0.25, 0.5, 1 at the atoms.
    let t = table(&[0.0, 1.0, 3.0], &[0.25, 0.25, 0.5]);
    assert_eq!(t.quantile(0.25).expect("q"), 0.0);
    assert_eq!(t.quantile(0.250_000_1).expect("q"), 1.0);
    assert_eq!(t.quantile(0.5).expect("q"), 1.0);
    assert_eq!(t.quantile(0.500_000_1).expect("q"), 3.0);
    assert_eq!(t.quantile(1.0).expect("q"), 3.0);
    assert!(t.quantile(0.0).is_err());
    assert_eq!(t.cdf(-1.0).expect("cdf"), 0.0);
    assert_eq!(t.cdf(0.0).expect("cdf"), 0.25);
    assert_eq!(t.cdf(0.5).expect("cdf"), 0.25);
    assert_eq!(t.cdf(2.9).expect("cdf"), 0.5);
    assert_eq!(t.cdf(3.0).expect("cdf"), 1.0);
    assert_eq!(t.pmf(1.0).expect("pmf"), 0.25);
    assert_eq!(t.pmf(2.0).expect("pmf"), 0.0);
    // mean = 0.25 + 1.5 = 1.75; E[X^2] = 0.25 + 4.5 = 4.75; variance = 4.75 - 3.0625 = 1.6875.
    close(t.mean(), 1.75, 1e-15);
    close(t.variance(), 1.6875, 1e-14);
    // x -> 1 - x sends the atoms to 1, 0, -2: sorted -2, 0, 1 with mass 0.5, 0.25, 0.25.
    let flipped = t.linear_map(&[-1.0], 1, Some(&[1.0])).expect("map");
    assert_eq!(flipped.support(), &[-2.0, 0.0, 1.0]);
    assert_eq!(flipped.probabilities(), &[0.5, 0.25, 0.25]);
    // A zero slope collapses the table to one atom carrying all the mass.
    let collapsed = t.linear_map(&[0.0], 1, Some(&[7.0])).expect("map");
    assert_eq!(collapsed.support(), &[7.0]);
    close(collapsed.probabilities()[0], 1.0, 1e-15);
    assert!(TableLaw::new(vec![1.0, 1.0], vec![0.5, 0.5]).is_err());
    assert!(TableLaw::new(vec![0.0, 1.0], vec![0.5, 0.6]).is_err());
    assert!(TableLaw::new(vec![1.0, 0.0], vec![0.5, 0.5]).is_err());
}

#[test]
fn independent_tables_convolve_exactly() {
    // Two fair coins on {0, 1}: sum 0, 1, 2 with mass 0.25, 0.5, 0.25.
    let coin = ResultLaw::Table(table(&[0.0, 1.0], &[0.5, 0.5]));
    let two = coin.independent_sum(&coin, &token(), &ctx()).expect("sum");
    let ResultLaw::Table(t) = &two else { panic!("a sum of tables is a table") };
    assert_eq!(t.support(), &[0.0, 1.0, 2.0]);
    assert_eq!(t.probabilities(), &[0.25, 0.5, 0.25]);
    // {0, 1} (1/2, 1/2) plus {0, 2} (1/4, 3/4): sums 0, 1, 2, 3 with mass
    // 1/8, 1/8, 3/8, 3/8; mean 0.5 + 1.5 = 2 = 0.125 + 0.75 + 1.125.
    let other = ResultLaw::Table(table(&[0.0, 2.0], &[0.25, 0.75]));
    let sum = coin.independent_sum(&other, &token(), &ctx()).expect("sum");
    let ResultLaw::Table(t) = &sum else { panic!("a sum of tables is a table") };
    assert_eq!(t.support(), &[0.0, 1.0, 2.0, 3.0]);
    assert_eq!(t.probabilities(), &[0.125, 0.125, 0.375, 0.375]);
    close(t.mean(), 2.0, 1e-15);
    // Other forms do not declare a sum, and a table needs a table.
    let gaussian_law = ResultLaw::Gaussian(gaussian(vec![0.0], &[1.0]));
    assert!(matches!(
        gaussian_law.independent_sum(&gaussian_law, &token(), &ctx()),
        Err(ResultLawError::UndeclaredOperation { operation: Operation::IndependentSum, .. })
    ));
    assert!(coin.independent_sum(&gaussian_law, &token(), &ctx()).is_err());
}

#[test]
fn student_t_declares_moments_only_where_they_exist() {
    let t = |df: f64| LocationScaleLaw::new(0.0, 1.0, df).expect("student");
    for df in [0.5, 1.0] {
        assert!(matches!(
            t(df).mean(),
            Err(ResultLawError::Undefined { operation: Operation::Mean, .. })
        ));
    }
    for df in [0.5, 1.0, 2.0] {
        assert!(matches!(
            t(df).variance(),
            Err(ResultLawError::Undefined { operation: Operation::Variance, .. })
        ));
    }
    close(t(1.5).mean().expect("mean"), 0.0, 0.0);
    // df = 3: variance 3 / (3 - 2) = 3, times scale^2 = 4 for scale 2.
    close(LocationScaleLaw::new(1.0, 2.0, 3.0).expect("t").variance().expect("var"), 12.0, 1e-12);
    // Cauchy (df = 1): F(1) = 1/2 + atan(1)/pi = 3/4, density at 0 is 1/pi.
    let cauchy = t(1.0);
    close(cauchy.cdf(1.0).expect("cdf"), 0.75, 1e-9);
    close(cauchy.quantile(0.75).expect("q"), 1.0, 1e-8);
    close(cauchy.density(0.0).expect("density"), 1.0 / std::f64::consts::PI, 1e-9);
    // The affine image 2 T + 3 has location 3 and scale 2, so its 0.75 quantile is 3 + 2 = 5.
    let law = ResultLaw::LocationScale(cauchy);
    let f = LinearFunctional::new(vec![2.0], 3.0).expect("functional");
    close(law.quantile(&f, 0.75, 1e-6, &ctx()).expect("q").lower(), 5.0, 1e-7);
    // A zero slope is a point mass, not a Student-t law.
    assert!(cauchy.linear_map(&[0.0], 1, None).is_err());
}

#[test]
fn beta_product_mean_and_variance() {
    // Beta(2, 2): mean 1/2, E[X^2] = 2 * 3 / (4 * 5) = 0.3.
    // Beta(1, 3): mean 1/4, E[X^2] = 1 * 2 / (4 * 5) = 0.1.
    // Product: mean 0.125, E[P^2] = 0.03, variance 0.03 - 0.015625 = 0.014375.
    let product = ProductLaw::new(
        vec![
            ProductFactor::Beta(BetaFactor::new(2.0, 2.0).expect("beta")),
            ProductFactor::Beta(BetaFactor::new(1.0, 3.0).expect("beta")),
        ],
        &token(),
    )
    .expect("product");
    close(product.mean(), 0.125, 1e-15);
    close(product.variance(), 0.014_375, 1e-15);
    // A table {1, 2} (1/2 each) has mean 1.5 and E[X^2] = 2.5; with Beta(2, 2):
    // mean 0.75, E[P^2] = 0.75, variance 0.75 - 0.5625 = 0.1875.
    let mixed = ProductLaw::new(
        vec![
            ProductFactor::Beta(BetaFactor::new(2.0, 2.0).expect("beta")),
            ProductFactor::Table(table(&[1.0, 2.0], &[0.5, 0.5])),
        ],
        &token(),
    )
    .expect("product");
    close(mixed.mean(), 0.75, 1e-15);
    close(mixed.variance(), 0.1875, 1e-15);
    // The variance of a scaled functional is a^2 Var.
    let law = ResultLaw::Product(product.clone());
    close(
        law.variance(&LinearFunctional::new(vec![2.0], 5.0).expect("f")).expect("v"),
        0.0575,
        1e-14,
    );
    // The mean of exact draws agrees with the exact mean (standard error about 0.001).
    let mut rng = CausalRng::from_seed(11);
    let draws = law.sample(20_000, &mut rng, &ctx()).expect("draws");
    let estimate = draws.mean_statement(&coord(1, 0), &settings(), &ctx()).expect("mean");
    close(estimate.estimate(), 0.125, 0.01);
    assert!(BetaFactor::new(0.0, 1.0).is_err());
    assert!(ProductLaw::new(Vec::new(), &token()).is_err());
}

/// The binomial probability mass function of `n` trials at `p`, by the term ratio.
fn binomial_masses(n: u64, p: f64) -> Vec<f64> {
    let exponent = i32::try_from(n).expect("small n");
    let mut mass = (1.0 - p).powi(exponent);
    let mut masses = vec![mass];
    for j in 0..n {
        mass *= (n - j) as f64 / (j + 1) as f64 * p / (1.0 - p);
        masses.push(mass);
    }
    masses
}

/// Check by direct summation that `(lower, upper)` are the widest ranks with each binomial tail
/// at most `(1 - confidence) / 2`.
fn assert_ranks_by_summation(n: u64, p: f64, confidence: f64, lower: u64, upper: u64) {
    let tail = 0.5 * (1.0 - confidence);
    let masses = binomial_masses(n, p);
    let below = |j: u64| masses[..=usize::try_from(j).expect("index")].iter().sum::<f64>();
    let at_least = |j: u64| masses[usize::try_from(j).expect("index")..].iter().sum::<f64>();
    assert!(below(lower - 1) <= tail, "P(B <= {}) = {}", lower - 1, below(lower - 1));
    assert!(below(lower) > tail, "P(B <= {lower}) = {}", below(lower));
    assert!(at_least(upper) <= tail, "P(B >= {upper}) = {}", at_least(upper));
    assert!(at_least(upper - 1) > tail, "P(B >= {}) = {}", upper - 1, at_least(upper - 1));
}

#[test]
fn order_statistic_ranks_match_the_binomial_sums() {
    // N = 100, p = 1/2, 95%: P(B <= 39) = 0.0176 <= 0.025 < P(B <= 40) = 0.0284, and by
    // symmetry P(B >= 61) = 0.0176 <= 0.025 < P(B >= 60) = 0.0284, so the ranks are 40 and 61
    // with coverage P(40 <= B <= 60) = 0.9648.
    assert_eq!(bracket_ranks(100, 0.5, 0.95), RankOutcome::Ranks { lower: 40, upper: 61 });
    assert_ranks_by_summation(100, 0.5, 0.95, 40, 61);
    // N = 100, p = 0.05: P(B <= 0) = 0.0059 <= 0.025 < P(B <= 1) = 0.0371, so l = 1;
    // P(B >= 11) = 0.0115 <= 0.025 < P(B >= 10) = 0.0282, so u = 11.
    assert_eq!(bracket_ranks(100, 0.05, 0.95), RankOutcome::Ranks { lower: 1, upper: 11 });
    assert_ranks_by_summation(100, 0.05, 0.95, 1, 11);
    // N = 100, p = 0.95 mirrors it: l = 90, u = 100.
    assert_eq!(bracket_ranks(100, 0.95, 0.95), RankOutcome::Ranks { lower: 90, upper: 100 });
    assert_ranks_by_summation(100, 0.95, 0.95, 90, 100);
}

#[test]
#[allow(clippy::float_cmp, reason = "the lattice quantiles are the exact draw values")]
fn quantile_statement_on_a_lattice_of_draws() {
    let draws = lattice(100);
    let f = coord(1, 0);
    let QuantileStatement::Bracketed(bracket) =
        draws.quantile_statement(&f, 0.5, &settings(), &ctx()).expect("statement")
    else {
        panic!("one hundred draws bracket the median")
    };
    // The order statistic of rank r of 1..=100 is r.
    assert_eq!((bracket.lower_rank(), bracket.upper_rank()), (40, 61));
    assert_eq!((bracket.lower(), bracket.upper()), (40.0, 61.0));
    assert_eq!(bracket.point(), 50.0);
    assert_eq!(bracket.rank_sample_size(), 100);
    assert_eq!(bracket.basis(), BoundBasis::FiniteSample);
    // The central interval of mass 1/2 is the pair of quantiles at 1/4 and 3/4, each bracketed;
    // on the lattice the order statistic of rank r is r, and the ranks are those the
    // binomial sums give.
    let interval = draws.central_interval(&f, 0.5, &settings(), &ctx()).expect("interval");
    let (QuantileStatement::Bracketed(low), QuantileStatement::Bracketed(high)) =
        (interval.lower(), interval.upper())
    else {
        panic!("both tails bracket")
    };
    assert_eq!((low.point(), high.point()), (25.0, 75.0));
    for (bracket, p) in [(low, 0.25), (high, 0.75)] {
        assert_ranks_by_summation(100, p, 0.95, bracket.lower_rank(), bracket.upper_rank());
        assert_eq!(bracket.lower(), bracket.lower_rank() as f64);
        assert_eq!(bracket.upper(), bracket.upper_rank() as f64);
        assert!(bracket.lower() <= bracket.point() && bracket.point() <= bracket.upper());
    }
    close(interval.mass(), 0.5, 0.0);
}

#[test]
fn a_sample_too_small_to_bracket_says_so_and_names_the_size_that_would() {
    // P(B >= 10) = 0.999^10 = 0.99 for ten draws: the upper rank does not exist.
    let QuantileStatement::Unbracketed(statement) = lattice(10)
        .quantile_statement(&coord(1, 0), 0.999, &settings(), &ctx())
        .expect("statement")
    else {
        panic!("ten draws cannot bracket the 0.999 quantile")
    };
    assert_eq!(statement.sample_size(), 10);
    // The smallest N with 0.999^N <= 0.025 is ln(0.025) / ln(0.999) = 3687.04, so 3688.
    let minimum = statement.minimum_sample_size();
    assert!((3_600..=3_800).contains(&minimum), "{minimum}");
    assert!(matches!(bracket_ranks(minimum, 0.999, 0.95), RankOutcome::Ranks { .. }));
    assert!(matches!(bracket_ranks(minimum - 1, 0.999, 0.95), RankOutcome::Unbracketed { .. }));
}

#[test]
fn tail_probability_uses_the_exact_binomial_interval() {
    let ten = lattice(10);
    let f = coord(1, 0);
    // 3 of 10 draws are at most 3: the exact 95% interval is (0.0667, 0.6525).
    let tail = ten.tail_probability(&f, 3.0, &settings(), &ctx()).expect("tail");
    close(tail.estimate(), 0.3, 1e-15);
    close(tail.lower(), 0.0667, 5e-4);
    close(tail.upper(), 0.6525, 5e-4);
    assert_eq!(tail.basis(), BoundBasis::FiniteSample);
    assert_eq!(tail.kind(), TailKind::AtMost);
    close(tail.effective_sample_size(), 10.0, 0.0);
    // 0 of 10: the upper bound is 1 - (alpha / 2)^(1/N) with alpha / 2 = 0.025.
    let none = ten.tail_probability(&f, 0.0, &settings(), &ctx()).expect("tail");
    close(none.estimate(), 0.0, 0.0);
    close(none.lower(), 0.0, 0.0);
    close(none.upper(), 1.0 - 0.025_f64.powf(0.1), 1e-9);
    // 10 of 10: the lower bound is (alpha / 2)^(1/N).
    let all = ten.tail_probability(&f, 10.0, &settings(), &ctx()).expect("tail");
    close(all.lower(), 0.025_f64.powf(0.1), 1e-9);
    close(all.upper(), 1.0, 0.0);
    // The complement reflects the interval.
    let above = tail.complement();
    assert_eq!(above.kind(), TailKind::Exceeds);
    close(above.estimate(), 0.7, 1e-15);
    close(above.lower(), 1.0 - tail.upper(), 1e-15);
    close(above.upper(), 1.0 - tail.lower(), 1e-15);
}

#[test]
fn weights_and_supplied_sizes_relabel_the_bounds_asymptotic() {
    let f = coord(1, 0);
    // Kish: (1 + 1 + 2)^2 / (1 + 1 + 4) = 16 / 6.
    let weighted =
        DrawsLaw::new(vec![1.0, 2.0, 3.0], 1, Some(vec![1.0, 1.0, 2.0]), AlignmentKey::Unaligned)
            .expect("weighted");
    close(weighted.kish_effective_sample_size(), 16.0 / 6.0, 1e-15);
    let tail = weighted.tail_probability(&f, 2.0, &settings(), &ctx()).expect("tail");
    // Weight at most 2 is 2 of 4.
    close(tail.estimate(), 0.5, 1e-15);
    close(tail.effective_sample_size(), 16.0 / 6.0, 1e-15);
    assert_eq!(tail.basis(), BoundBasis::Asymptotic);
    // A declared effective size replaces the count and relabels an unweighted set.
    let chain = settings().with_effective_sample_size(40.0).expect("size");
    let thin = lattice(100).tail_probability(&f, 50.0, &chain, &ctx()).expect("tail");
    assert_eq!(thin.basis(), BoundBasis::Asymptotic);
    close(thin.effective_sample_size(), 40.0, 0.0);
    // Fewer effective draws widen the interval.
    let full = lattice(100).tail_probability(&f, 50.0, &settings(), &ctx()).expect("tail");
    assert!(thin.upper() - thin.lower() > full.upper() - full.lower());
    let QuantileStatement::Bracketed(bracket) =
        lattice(100).quantile_statement(&f, 0.5, &chain, &ctx()).expect("statement")
    else {
        panic!("forty effective draws bracket the median")
    };
    assert_eq!(bracket.basis(), BoundBasis::Asymptotic);
    assert_eq!(bracket.rank_sample_size(), 40);
    assert!(settings().with_effective_sample_size(0.0).is_err());
    assert!(EmpiricalSettings::new(1.0).is_err());
}

#[test]
fn empirical_mean_has_a_monte_carlo_standard_error() {
    // Draws 1, 2, 3, 4: mean 2.5, sum of squares 2.25 + 0.25 + 0.25 + 2.25 = 5,
    // variance 5 / 3, standard error sqrt(5 / 3 / 4) = sqrt(5 / 12) = 0.645497.
    let estimate = lattice(4).mean_statement(&coord(1, 0), &settings(), &ctx()).expect("mean");
    close(estimate.estimate(), 2.5, 1e-15);
    close(estimate.standard_error(), (5.0_f64 / 12.0).sqrt(), 1e-12);
    assert_eq!(estimate.basis(), BoundBasis::FiniteSample);
    assert!(lattice(1).mean_statement(&coord(1, 0), &settings(), &ctx()).is_err());
    assert_eq!(EmpiricalStatement::from(estimate).label(), "empirical");
}

#[test]
fn comparisons_of_a_bivariate_gaussian_are_exact() {
    // Means (0, 1), unit variances, correlation 1/2: D = X1 - X0 has mean 1 and variance
    // 1 + 1 - 2 * 0.5 = 1, so P(X1 > X0) = Phi(1) = 0.8413447461.
    let law = ResultLaw::Gaussian(gaussian(vec![0.0, 1.0], &[1.0, 0.5, 0.5, 1.0]));
    let s = settings();
    let p = probability_greater(&law, 1, 0, &s, &ctx()).expect("probability");
    close(p.exact().expect("exact"), CDF_AT_ONE, 1e-12);
    let q = probability_greater(&law, 0, 1, &s, &ctx()).expect("probability");
    close(q.exact().expect("exact"), CDF_AT_MINUS_ONE, 1e-12);
    // Perfect correlation: a point-mass difference.
    let tied = ResultLaw::Gaussian(gaussian(vec![0.0, 1.0], &[1.0, 1.0, 1.0, 1.0]));
    assert_eq!(probability_greater(&tied, 1, 0, &s, &ctx()).expect("p").exact(), Some(1.0));
    assert_eq!(probability_greater(&tied, 0, 1, &s, &ctx()).expect("p").exact(), Some(0.0));
    let equal = ResultLaw::Gaussian(gaussian(vec![2.0, 2.0], &[1.0, 1.0, 1.0, 1.0]));
    assert_eq!(probability_greater(&equal, 1, 0, &s, &ctx()).expect("p").exact(), Some(0.0));
    assert!(probability_greater(&law, 2, 0, &s, &ctx()).is_err());
    // Moments make no comparison.
    let moments =
        ResultLaw::Moments(MomentsLaw::new(vec![0.0, 1.0], &[1.0, 0.5, 0.5, 1.0]).expect("m"));
    assert!(matches!(
        probability_greater(&moments, 1, 0, &s, &ctx()),
        Err(ResultLawError::UndeclaredOperation { operation: Operation::ProbabilityGreater, .. })
    ));
}

#[test]
fn expected_shortfall_of_a_gaussian_difference() {
    // Independent X0, X1 with variance 1/2 each: D = X1 - X0 has variance 1.
    // m = 0: E[D+] = phi(0) = 1 / sqrt(2 pi) = 0.3989422804.
    let centred = ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[0.5, 0.0, 0.0, 0.5]));
    let s = settings();
    let es = expected_shortfall_of_difference(&centred, 0, 1, &s, &ctx()).expect("es");
    close(es.exact().expect("exact"), 1.0 / (2.0 * std::f64::consts::PI).sqrt(), 1e-14);
    // m = 1, s = 1: E[D+] = phi(1) + Phi(1) = 0.2419707245 + 0.8413447461 = 1.0833154706,
    // and in the other direction m = -1: phi(1) - Phi(-1)... = 0.0833154706 (they differ by m).
    let shifted = ResultLaw::Gaussian(gaussian(vec![0.0, 1.0], &[0.5, 0.0, 0.0, 0.5]));
    let up = expected_shortfall_of_difference(&shifted, 0, 1, &s, &ctx()).expect("es");
    close(up.exact().expect("exact"), DENSITY_AT_ONE + CDF_AT_ONE, 1e-12);
    let down = expected_shortfall_of_difference(&shifted, 1, 0, &s, &ctx()).expect("es");
    close(down.exact().expect("exact"), DENSITY_AT_ONE - CDF_AT_MINUS_ONE, 1e-12);
    // A point-mass difference of mean 1 has E[D+] = 1.
    let tied = ResultLaw::Gaussian(gaussian(vec![0.0, 1.0], &[1.0, 1.0, 1.0, 1.0]));
    close(
        expected_shortfall_of_difference(&tied, 0, 1, &s, &ctx()).expect("es").exact().expect("e"),
        1.0,
        0.0,
    );
}

#[test]
fn comparisons_of_a_mixture_are_the_weighted_sum() {
    // Half the mass is a difference N(1, 1) (as above), half is a difference N(-1, 1) with
    // the same variance: P = 0.5 Phi(1) + 0.5 Phi(-1) = 0.5 and E[D+] = 0.5 (1.0833154706 +
    // 0.0833154706) = 0.5833154706.
    let component = |mean: f64| gaussian(vec![0.0, mean], &[0.5, 0.0, 0.0, 0.5]);
    let law = ResultLaw::Mixture(
        MixtureLaw::new(
            vec![0.5, 0.5],
            vec![component(1.0), component(-1.0)],
            MixtureBasis::PosteriorOverHyperparameterGrid,
        )
        .expect("mixture"),
    );
    let s = settings();
    close(
        probability_greater(&law, 1, 0, &s, &ctx()).expect("p").exact().expect("exact"),
        0.5,
        1e-14,
    );
    close(
        expected_shortfall_of_difference(&law, 0, 1, &s, &ctx())
            .expect("es")
            .exact()
            .expect("exact"),
        0.5 * (DENSITY_AT_ONE + CDF_AT_ONE + DENSITY_AT_ONE - CDF_AT_MINUS_ONE),
        1e-12,
    );
}

#[test]
fn comparisons_of_draws_are_empirical_statements() {
    // Rows (x0, x1): (0, 1), (0, 2), (0, 3), (1, 0).
    let draws = DrawsLaw::new(
        vec![0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 1.0, 0.0],
        2,
        None,
        AlignmentKey::Unaligned,
    )
    .expect("draws");
    let law = ResultLaw::Draws(draws);
    let s = settings();
    // X1 > X0 on three of four rows.
    let p = probability_greater(&law, 1, 0, &s, &ctx()).expect("p");
    assert!(p.exact().is_none());
    let Some(EmpiricalStatement::TailProbability(tail)) = p.empirical() else {
        panic!("a tail probability")
    };
    assert_eq!(tail.kind(), TailKind::Exceeds);
    close(tail.estimate(), 0.75, 1e-15);
    let (low, high) = crate::binomial_interval::clopper_pearson(1, 4, 0.95).expect("interval");
    close(tail.lower(), 1.0 - high, 1e-12);
    close(tail.upper(), 1.0 - low, 1e-12);
    // E[(X1 - X0)+] over the rows: 1, 2, 3, 0 has mean 1.5 and standard error
    // sqrt((5 / 4) * (4 / 3) / 4) = sqrt(5 / 12).
    let es = expected_shortfall_of_difference(&law, 0, 1, &s, &ctx()).expect("es");
    let Some(EmpiricalStatement::Mean(mean)) = es.empirical() else { panic!("a mean") };
    close(mean.estimate(), 1.5, 1e-15);
    close(mean.standard_error(), (5.0_f64 / 12.0).sqrt(), 1e-12);
}

#[test]
fn draws_declare_the_sample_and_per_draw_maps() {
    let key = AlignmentKey::RowKeys(digest(1));
    let draws = DrawsLaw::new(vec![1.0, 2.0, 3.0, 4.0], 2, Some(vec![1.0, 3.0]), key).expect("d");
    let law = ResultLaw::Draws(draws.clone());
    let mut rng = CausalRng::from_seed(1);
    // The stored draws come back whole and in order; another count is refused.
    assert_eq!(law.sample(2, &mut rng, &ctx()).expect("sample"), draws);
    assert!(law.sample(3, &mut rng, &ctx()).is_err());
    // Y = x0 + x1 + 0.5: rows (1, 2) -> 3.5 and (3, 4) -> 7.5; weights and key are kept.
    let mapped = law.linear_map(&[1.0, 1.0], 1, Some(&[0.5]), &ctx()).expect("map");
    let ResultLaw::Draws(d) = &mapped else { panic!("draws map to draws") };
    assert_eq!(d.values(), &[3.5, 7.5]);
    assert_eq!(d.weights(), Some(&[1.0, 3.0][..]));
    assert_eq!(*d.alignment(), key);
    // Marginalising to coordinate 1 keeps that column.
    let column = law.marginalise(&[1], &ctx()).expect("marginal");
    assert_eq!(column.as_draws().expect("draws").values(), &[2.0, 4.0]);
    // Invalid sets are refused.
    assert!(DrawsLaw::new(Vec::new(), 1, None, key).is_err());
    assert!(DrawsLaw::new(vec![1.0, 2.0, 3.0], 2, None, key).is_err());
    assert!(DrawsLaw::new(vec![1.0, f64::NAN], 1, None, key).is_err());
    assert!(DrawsLaw::new(vec![1.0, 2.0], 1, Some(vec![1.0]), key).is_err());
    assert!(DrawsLaw::new(vec![1.0, 2.0], 1, Some(vec![1.0, -1.0]), key).is_err());
    assert!(DrawsLaw::new(vec![1.0, 2.0], 1, Some(vec![0.0, 0.0]), key).is_err());
}

#[test]
fn exact_samples_have_the_declared_moments() {
    let f = |k: usize, i: usize| coord(k, i);
    let s = settings();
    let mut rng = CausalRng::from_seed(7);
    // N((2, 0), [[4, 1.6], [1.6, 1]]): mean 2, variance 4, correlation 0.8.
    let law = ResultLaw::Gaussian(gaussian(vec![2.0, 0.0], &[4.0, 1.6, 1.6, 1.0]));
    let draws = law.sample(20_000, &mut rng, &ctx()).expect("draws");
    assert_eq!(*draws.alignment(), AlignmentKey::Unaligned);
    let mean = draws.mean_statement(&f(2, 0), &s, &ctx()).expect("mean");
    close(mean.estimate(), 2.0, 0.1);
    let n = draws.len() as f64;
    let (mut sxy, mut sx, mut sy, mut sxx, mut syy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for row in 0..draws.len() {
        let (x, y) = (draws.values()[2 * row], draws.values()[2 * row + 1]);
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
    }
    let correlation = (sxy / n - sx / n * sy / n)
        / ((sxx / n - (sx / n).powi(2)).sqrt() * (syy / n - (sy / n).powi(2)).sqrt());
    close(correlation, 0.8, 0.03);
    // The symmetric mixture has variance 2.
    let mixture = ResultLaw::Mixture(symmetric_mixture());
    let draws = mixture.sample(20_000, &mut rng, &ctx()).expect("draws");
    let values = draws.values();
    let m = values.iter().sum::<f64>() / values.len() as f64;
    let v = values.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / values.len() as f64;
    close(m, 0.0, 0.1);
    close(v, 2.0, 0.15);
    // A fair table: about half the draws are the second atom.
    let coin = ResultLaw::Table(table(&[0.0, 1.0], &[0.5, 0.5]));
    let draws = coin.sample(20_000, &mut rng, &ctx()).expect("draws");
    let ones = draws.values().iter().filter(|x| **x > 0.5).count() as f64;
    close(ones / 20_000.0, 0.5, 0.03);
}

#[test]
fn jointly_usable_truth_table() {
    let keys = [
        AlignmentKey::RowKeys(digest(1)),
        AlignmentKey::RowKeys(digest(2)),
        AlignmentKey::ResampleIndex { scheme: digest(1), seed: 1, replicates: 10 },
        AlignmentKey::ResampleIndex { scheme: digest(1), seed: 2, replicates: 10 },
        AlignmentKey::ResampleIndex { scheme: digest(1), seed: 1, replicates: 11 },
        AlignmentKey::DrawIndex { run: digest(1), chain_layout: digest(2) },
        AlignmentKey::DrawIndex { run: digest(1), chain_layout: digest(1) },
        AlignmentKey::DeclaredBlock(digest(1)),
        AlignmentKey::Unaligned,
    ];
    for (i, a) in keys.iter().enumerate() {
        for (j, b) in keys.iter().enumerate() {
            // Equal keys other than Unaligned are the only usable pairs; the same digest under
            // another variant is a different key.
            let expected = i == j && !matches!(a, AlignmentKey::Unaligned);
            assert_eq!(jointly_usable(a, b), expected, "{a:?} {b:?}");
        }
    }
}

#[test]
fn content_digest_changes_with_every_parameter_basis_and_key_and_with_nothing_else() {
    let moments = |mean: f64, var: f64| {
        ResultLaw::Moments(MomentsLaw::new(vec![mean], &[var]).expect("moments"))
    };
    let normal = |mean: f64, var: f64, basis: NormalityBasis| {
        ResultLaw::Gaussian(GaussianLaw::new(vec![mean], &[var], basis).expect("gaussian"))
    };
    let mix = |w: f64, shift: f64, basis: MixtureBasis| {
        ResultLaw::Mixture(
            MixtureLaw::new(
                vec![w, 1.0 - w],
                vec![gaussian(vec![0.0], &[1.0]), gaussian(vec![shift], &[1.0])],
                basis,
            )
            .expect("mixture"),
        )
    };
    let tab = |x: f64, p: f64| ResultLaw::Table(table(&[0.0, x], &[p, 1.0 - p]));
    let student = |l: f64, s: f64, d: f64| {
        ResultLaw::LocationScale(LocationScaleLaw::new(l, s, d).expect("student"))
    };
    let beta = |a: f64, b: f64| ProductFactor::Beta(BetaFactor::new(a, b).expect("beta"));
    let prod = |factors: Vec<ProductFactor>, evidence: u8| {
        ResultLaw::Product(
            ProductLaw::new(factors, &Independence::from_evidence(digest(evidence)))
                .expect("product"),
        )
    };
    let drawn = |values: Vec<f64>, k: usize, weights: Option<Vec<f64>>, key: AlignmentKey| {
        ResultLaw::Draws(DrawsLaw::new(values, k, weights, key).expect("draws"))
    };
    let key = AlignmentKey::RowKeys(digest(1));
    let b = NormalityBasis::DeclaredModelLaw;
    let m = MixtureBasis::PosteriorOverStructures;
    let groups: Vec<Vec<ResultLaw>> = vec![
        vec![
            moments(0.0, 1.0),
            moments(0.5, 1.0),
            moments(0.0, 2.0),
            normal(0.0, 1.0, b),
            normal(0.5, 1.0, b),
            normal(0.0, 2.0, b),
            normal(0.0, 1.0, NormalityBasis::ExactConjugatePosterior),
            normal(0.0, 1.0, NormalityBasis::AsymptoticSamplingDistribution),
        ],
        vec![
            mix(0.5, 1.0, m),
            mix(0.4, 1.0, m),
            mix(0.5, 2.0, m),
            mix(0.5, 1.0, MixtureBasis::PredictiveStacking),
            mix(0.5, 1.0, MixtureBasis::PosteriorOverHyperparameterGrid),
        ],
        vec![tab(1.0, 0.5), tab(2.0, 0.5), tab(1.0, 0.25)],
        vec![
            student(0.0, 1.0, 5.0),
            student(1.0, 1.0, 5.0),
            student(0.0, 2.0, 5.0),
            student(0.0, 1.0, 6.0),
        ],
        vec![
            prod(vec![beta(2.0, 2.0)], 1),
            prod(vec![beta(2.0, 3.0)], 1),
            prod(vec![beta(2.0, 2.0), beta(1.0, 3.0)], 1),
        ],
        vec![
            drawn(vec![1.0, 2.0], 1, None, key),
            drawn(vec![1.0, 3.0], 1, None, key),
            drawn(vec![1.0, 2.0], 2, None, key),
            drawn(vec![1.0, 2.0], 1, Some(vec![1.0, 1.0]), key),
            drawn(vec![1.0, 2.0], 1, Some(vec![1.0, 2.0]), key),
            drawn(vec![1.0, 2.0], 1, None, AlignmentKey::RowKeys(digest(2))),
            drawn(vec![1.0, 2.0], 1, None, AlignmentKey::DeclaredBlock(digest(1))),
            drawn(vec![1.0, 2.0], 1, None, AlignmentKey::Unaligned),
        ],
    ];
    let mut seen = Vec::new();
    for group in &groups {
        for law in group {
            // A rebuilt or cloned law has the same identity.
            assert_eq!(law.content_digest(), law.clone().content_digest());
            seen.push(law.content_digest());
        }
    }
    let total = seen.len();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), total, "two different laws share an identity");
    // Nothing but the law enters: the order of a mixture's components and a product's factors,
    // and the evidence the independence token carries, do not.
    let a = gaussian(vec![0.0], &[1.0]);
    let c = gaussian(vec![3.0], &[2.0]);
    let forward = MixtureLaw::new(vec![0.25, 0.75], vec![a.clone(), c.clone()], m).expect("m");
    let backward = MixtureLaw::new(vec![0.75, 0.25], vec![c, a], m).expect("m");
    assert_eq!(
        ResultLaw::Mixture(forward).content_digest(),
        ResultLaw::Mixture(backward).content_digest()
    );
    assert_eq!(
        prod(vec![beta(2.0, 2.0), beta(1.0, 3.0)], 1).content_digest(),
        prod(vec![beta(1.0, 3.0), beta(2.0, 2.0)], 2).content_digest()
    );
}

/// The five quantity coordinates of the observed regime named by `seed + 2`.
fn quantity_with(seed: u8) -> QuantityCoordinates {
    QuantityCoordinates {
        population: digest(seed.wrapping_add(1)),
        regime: Regime::observed().labelled(digest(seed.wrapping_add(2))),
        horizon: digest(seed.wrapping_add(3)),
        functional: digest(seed.wrapping_add(4)),
        units: digest(seed.wrapping_add(5)),
    }
}

/// An observational, predictive declaration of an outcome, every digest derived from `seed`;
/// the evidence is `seed + 9` and `seed + 10`.
fn parts_with(seed: u8) -> LawParts {
    LawParts {
        declaration: digest(seed),
        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity_with(seed))),
        provider: digest(seed.wrapping_add(6)),
        source: ProviderSource::Native { mechanism_version: digest(seed.wrapping_add(7)) },
        reading: Reading::Observational,
        subject: Subject::Outcome,
        basis: Basis::Predictive,
        evidence: LawEvidence::declared(vec![
            digest(seed.wrapping_add(9)),
            digest(seed.wrapping_add(10)),
        ]),
    }
}

fn declaration_with(seed: u8) -> LawDeclaration {
    LawDeclaration::new(parts_with(seed)).expect("an observational declaration")
}

/// An interventional declaration: the regime carries the schedule named by `schedule`.
fn interventional_with(seed: u8, schedule: u8) -> LawDeclaration {
    let mut quantity = quantity_with(seed);
    quantity.regime = Regime::with_schedule(digest(schedule));
    LawDeclaration::new(LawParts {
        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
        reading: Reading::Interventional,
        ..parts_with(seed)
    })
    .expect("an interventional declaration")
}

fn declared(law: ResultLaw, seed: u8) -> DeclaredLaw {
    DeclaredLaw::new(law, declaration_with(seed), OperationOrigin::Form).expect("declared law")
}

// A law identity reads the declaration, the form, the basis and the coordinate count, and no
// parameter or draw: redrawing from one law, or re-estimating it under one declaration, leaves
// it unchanged, while the content digest follows every value.
#[test]
fn law_identity_is_draw_independent_and_content_digest_is_not() {
    let declaration = declaration_with(10);
    let normal = ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]));
    let shifted = ResultLaw::Gaussian(gaussian(vec![5.0, 0.0], &[2.0, 0.0, 0.0, 1.0]));
    assert_eq!(normal.law_identity(&declaration), shifted.law_identity(&declaration));
    assert_ne!(normal.content_digest(), shifted.content_digest());

    // Two draw sets of one law, different values and weights and keys, agree in identity.
    let first = ResultLaw::Draws(
        DrawsLaw::new(vec![1.0, 2.0], 1, None, AlignmentKey::RowKeys(digest(1))).expect("draws"),
    );
    let second = ResultLaw::Draws(
        DrawsLaw::new(vec![7.0, 9.0], 1, Some(vec![1.0, 3.0]), AlignmentKey::Unaligned)
            .expect("draws"),
    );
    assert_eq!(first.law_identity(&declaration), second.law_identity(&declaration));
    assert_ne!(first.content_digest(), second.content_digest());
}

#[test]
fn a_draw_set_names_its_law_the_same_way_as_the_wrapped_result_law() {
    let declaration = declaration_with(10);
    let draws = DrawsLaw::new(vec![1.0, 2.0], 1, None, AlignmentKey::Unaligned).expect("draws");
    assert_eq!(
        draws.law_identity(&declaration),
        ResultLaw::Draws(draws.clone()).law_identity(&declaration)
    );
}

#[test]
fn law_identity_changes_with_declaration_form_basis_and_coordinates() {
    let declaration = declaration_with(10);
    let base = ResultLaw::Gaussian(gaussian(vec![0.0], &[1.0]));
    let identity = base.law_identity(&declaration);
    assert_eq!(identity, base.clone().law_identity(&declaration.clone()));
    // Every field of the declaration enters.
    let mut seen = vec![identity];
    for other in [
        declaration.clone().with_declaration(digest(99)),
        declaration.clone().with_evidence(digest(98)),
        declaration_with(40),
        LawDeclaration::new(LawParts {
            coordinates: Coordinates::uniform(ColumnCoordinate::new(QuantityCoordinates {
                horizon: digest(77),
                ..quantity_with(10)
            })),
            ..parts_with(10)
        })
        .expect("declaration"),
        LawDeclaration::new(LawParts {
            source: ProviderSource::Executed { declaration: digest(5), receipt: digest(6) },
            ..parts_with(10)
        })
        .expect("declaration"),
    ] {
        seen.push(base.law_identity(&other));
    }
    // The form, the basis and the coordinate count enter.
    seen.push(
        ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).expect("moments"))
            .law_identity(&declaration),
    );
    seen.push(
        ResultLaw::Gaussian(
            GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::ExactConjugatePosterior)
                .expect("gaussian"),
        )
        .law_identity(&declaration),
    );
    seen.push(
        ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]))
            .law_identity(&declaration),
    );
    let total = seen.len();
    seen.sort();
    seen.dedup();
    assert_eq!(seen.len(), total, "two different declarations share a law identity");
}

#[test]
fn the_evidence_set_ignores_order_and_repeats() {
    let a = declaration_with(10);
    let reordered = LawDeclaration::new(LawParts {
        evidence: LawEvidence::declared(vec![digest(20), digest(19), digest(20)]),
        ..parts_with(10)
    })
    .expect("declaration");
    // declaration_with(10) holds the evidence digests 19 and 20.
    let law = ResultLaw::Gaussian(gaussian(vec![0.0], &[1.0]));
    assert_eq!(law.law_identity(&a), law.law_identity(&reordered));
}

#[test]
fn a_derived_declaration_has_its_own_identity_that_names_the_base() {
    let declaration = declaration_with(10);
    let law = ResultLaw::Gaussian(gaussian(vec![0.0], &[1.0]));
    let base = law.law_identity(&declaration);
    let derive = |base: &SemanticDigest, lineage: u8| {
        LawDeclaration::derived((&declaration, base), &[], &digest(lineage), &[])
    };
    let derived = derive(&base, 1);
    assert_ne!(law.law_identity(&derived), base);
    assert_ne!(law.law_identity(&derived), law.law_identity(&derive(&base, 2)));
    let other_base = law.law_identity(&declaration_with(30));
    assert_ne!(law.law_identity(&derived), law.law_identity(&derive(&other_base, 1)));
    assert_eq!(derived.coordinates(), declaration.coordinates());
    assert_eq!(derived.evidence(), declaration.evidence());
}

#[test]
fn a_draw_set_identity_follows_the_law_stream_and_count() {
    let (law, stream) = (digest(1), digest(2));
    let identity = draws_identity(&law, &stream, 100);
    assert_eq!(identity, draws_identity(&law, &stream, 100));
    assert_ne!(identity, draws_identity(&law, &digest(3), 100));
    assert_ne!(identity, draws_identity(&law, &stream, 101));
    assert_ne!(identity, draws_identity(&digest(4), &stream, 100));
}

#[test]
fn a_derived_alignment_key_never_equals_the_original() {
    let key = AlignmentKey::RowKeys(digest(1));
    let reweighted = key.derived(&digest(2));
    assert_ne!(reweighted, key);
    assert!(!jointly_usable(&reweighted, &key));
    assert_eq!(reweighted, key.derived(&digest(2)));
    assert_ne!(reweighted, key.derived(&digest(3)));
    assert_ne!(reweighted, AlignmentKey::RowKeys(digest(5)).derived(&digest(2)));
    assert!(jointly_usable(&reweighted, &key.derived(&digest(2))));
    assert_eq!(AlignmentKey::Unaligned.derived(&digest(2)), AlignmentKey::Unaligned);
}

#[test]
fn resources_are_admitted_and_cancellation_is_observed() {
    let tight = ExecutionContext::for_tests(0).with_memory_limit(Some(1024));
    let cancelled = ExecutionContext::for_tests(0);
    cancelled.cancellation.cancel();
    let mut rng = CausalRng::from_seed(3);

    // Draw tables: 1000 x 2 doubles is 16 000 bytes, far above the 1 KiB limit.
    let law = ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]));
    assert!(matches!(law.sample(1000, &mut rng, &tight), Err(ResultLawError::Admission { .. })));
    assert_eq!(law.sample(10, &mut rng, &cancelled).err(), Some(ResultLawError::Cancelled));
    assert!(law.sample(10, &mut rng, &ctx()).is_ok());

    // Convolution pair table: 100 x 100 pairs of 16 bytes.
    let support: Vec<f64> = (0..100).map(f64::from).collect();
    let uniform = vec![0.01; 100];
    let big = ResultLaw::Table(table(&support, &uniform));
    assert!(matches!(
        big.independent_sum(&big, &token(), &tight),
        Err(ResultLawError::Admission { .. })
    ));
    assert_eq!(
        big.independent_sum(&big, &token(), &cancelled).err(),
        Some(ResultLawError::Cancelled)
    );
    let summed = big.independent_sum(&big, &token(), &ctx()).expect("sum");
    // Sums 0..=198 are distinct values: 199 atoms.
    let ResultLaw::Table(t) = summed else { panic!("a table") };
    assert_eq!(t.support().len(), 199);

    // Empirical statements and per-draw maps.
    let draws = lattice(1000);
    let f = coord(1, 0);
    assert!(matches!(
        draws.quantile_statement(&f, 0.5, &settings(), &tight),
        Err(ResultLawError::Admission { .. })
    ));
    assert_eq!(
        draws.quantile_statement(&f, 0.5, &settings(), &cancelled).err(),
        Some(ResultLawError::Cancelled)
    );
    assert_eq!(
        draws.tail_probability(&f, 5.0, &settings(), &cancelled).err(),
        Some(ResultLawError::Cancelled)
    );
    assert!(matches!(
        draws.linear_map(&[1.0], 1, None, &tight),
        Err(ResultLawError::Admission { .. })
    ));

    // Certified quantiles poll cancellation while they search.
    let mixture = ResultLaw::Mixture(symmetric_mixture());
    assert_eq!(mixture.quantile(&f, 0.5, 1e-6, &cancelled).err(), Some(ResultLawError::Cancelled));
}

fn gauss_law(mean: f64, variance: f64) -> ResultLaw {
    ResultLaw::Gaussian(gaussian(vec![mean], &[variance]))
}

fn set_member(key: u8, law: ResultLaw) -> (SemanticDigest, DeclaredLaw) {
    (digest(key), declared(law, 10))
}

// Two laws that differ in reading, subject, basis, regime (schedule included), one obligation,
// transport, evidence or one column's coordinate are two laws; draws and content are not part
// of the identity.
#[test]
fn generated_column_coordinates_preserve_order_and_normalize_uniform_values() {
    let law = ResultLaw::Gaussian(gaussian(
        vec![0.0, 0.0, 0.0],
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    ));
    let mut cases = Vec::new();
    for a in 0..3_u8 {
        for b in 0..3_u8 {
            for c in 0..3_u8 {
                let key = [a, b, c];
                let columns =
                    key.iter().map(|seed| ColumnCoordinate::new(quantity_with(*seed))).collect();
                let coordinates = Coordinates::per_column(columns).unwrap();
                let declaration =
                    LawDeclaration::new(LawParts { coordinates, ..parts_with(10) }).unwrap();
                cases.push((key, law.law_identity(&declaration)));
                if a == b && b == c {
                    let uniform = LawDeclaration::new(LawParts {
                        coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity_with(a))),
                        ..parts_with(10)
                    })
                    .unwrap();
                    assert_eq!(law.law_identity(&uniform), law.law_identity(&declaration));
                }
            }
        }
    }
    for (key, identity) in &cases {
        for (other_key, other_identity) in &cases {
            assert_eq!(key == other_key, identity == other_identity, "{key:?} vs {other_key:?}");
        }
    }
}

#[test]
fn identity_follows_every_declared_coordinate_and_no_draw() {
    let law = ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0]));
    let base = declaration_with(10);
    let scheduled = interventional_with(10, 50);
    let two_columns = |second: QuantityCoordinates| {
        let coordinates = Coordinates::per_column(vec![
            ColumnCoordinate::new(quantity_with(10)),
            ColumnCoordinate::new(second),
        ])
        .expect("columns");
        LawDeclaration::new(LawParts { coordinates, ..parts_with(10) }).expect("declaration")
    };
    let other_units = QuantityCoordinates { units: digest(77), ..quantity_with(10) };
    let other_horizon = QuantityCoordinates { horizon: digest(78), ..quantity_with(10) };
    let variants = vec![
        base.clone(),
        // The same coordinates under another reading, then another regime schedule.
        scheduled.clone(),
        scheduled.clone().with_reading(Reading::Counterfactual { coupling: digest(60) }).unwrap(),
        scheduled.clone().with_reading(Reading::Counterfactual { coupling: digest(61) }).unwrap(),
        interventional_with(10, 51),
        LawDeclaration::new(LawParts { subject: Subject::Parameter, ..parts_with(10) }).unwrap(),
        LawDeclaration::new(LawParts { basis: Basis::Posterior, ..parts_with(10) }).unwrap(),
        base.clone().with_obligation(ObligationRef::new(digest(70), "positivity")),
        base.clone().with_obligation(ObligationRef::new(digest(70), "overlap")),
        base.clone().with_obligation(ObligationRef::new(digest(71), "positivity")),
        base.clone().with_transport(TransportRecord {
            source_population: digest(1),
            target_population: digest(2),
            diagram: digest(3),
        }),
        // Undeclared evidence is not the empty evidence.
        LawDeclaration::new(LawParts { evidence: LawEvidence::undeclared(), ..parts_with(10) })
            .unwrap(),
        LawDeclaration::new(LawParts { evidence: LawEvidence::none(), ..parts_with(10) }).unwrap(),
        // One column's coordinate, in either column and in either component.
        two_columns(other_units),
        two_columns(other_horizon),
    ];
    let mut identities: Vec<SemanticDigest> =
        variants.iter().map(|declaration| law.law_identity(declaration)).collect();
    let total = identities.len();
    identities.sort();
    identities.dedup();
    assert_eq!(identities.len(), total, "two different declarations share a law identity");

    // Two columns with equal coordinates are the one-coordinate declaration.
    assert_eq!(
        law.law_identity(&two_columns(quantity_with(10))),
        law.law_identity(&base),
        "equal per-column coordinates are one spelling"
    );
    // Obligations are a set: order and repeats do not matter.
    let a = ObligationRef::new(digest(70), "positivity");
    let b = ObligationRef::new(digest(71), "overlap");
    let one = base.clone().with_obligation(a.clone()).with_obligation(b.clone());
    let other = base.clone().with_obligation(b).with_obligation(a.clone()).with_obligation(a);
    assert_eq!(law.law_identity(&one), law.law_identity(&other));

    // Draw count and content are not part of the identity; the content digest follows them.
    let few = DrawsLaw::new(vec![1.0, 2.0], 1, None, AlignmentKey::Unaligned).expect("draws");
    let many = DrawsLaw::new(vec![5.0, 6.0, 7.0, 8.0, 9.0], 1, None, AlignmentKey::Unaligned)
        .expect("draws");
    let few = DeclaredLaw::new(ResultLaw::Draws(few), base.clone(), OperationOrigin::Form).unwrap();
    let many = DeclaredLaw::new(ResultLaw::Draws(many), base, OperationOrigin::Form).unwrap();
    assert_eq!(few.identity(), many.identity());
    assert_ne!(few.content_digest(), many.content_digest());
}

#[test]
fn a_reading_that_disagrees_with_the_regime_is_a_typed_construction_error() {
    let schedule = Regime::with_schedule(digest(50));
    let on = |regime: Regime| {
        Coordinates::uniform(ColumnCoordinate::new(QuantityCoordinates {
            regime,
            ..quantity_with(10)
        }))
    };
    let build = |coordinates: Coordinates, reading: Reading| {
        LawDeclaration::new(LawParts { coordinates, reading, ..parts_with(10) }).err()
    };
    // An observational reading takes only the observed regime.
    assert_eq!(
        build(on(schedule), Reading::Observational),
        Some(DeclarationError::ReadingRegime {
            reading: ReadingKind::Observational,
            column: 0,
            regime_observed: false
        })
    );
    // An interventional or counterfactual reading with the observed regime is refused.
    assert_eq!(
        build(on(Regime::observed()), Reading::Interventional),
        Some(DeclarationError::ReadingRegime {
            reading: ReadingKind::Interventional,
            column: 0,
            regime_observed: true
        })
    );
    assert_eq!(
        build(on(Regime::observed()), Reading::Counterfactual { coupling: digest(60) }),
        Some(DeclarationError::ReadingRegime {
            reading: ReadingKind::Counterfactual,
            column: 0,
            regime_observed: true
        })
    );
    assert_eq!(build(on(schedule), Reading::Interventional), None);
    // A cross-world joint has an observed (factual) column and a scheduled (alternate) one; an
    // interventional joint must have a schedule in every column.
    let cross = |first: Regime, second: Regime| {
        Coordinates::per_column(vec![
            ColumnCoordinate::new(QuantityCoordinates { regime: first, ..quantity_with(10) }),
            ColumnCoordinate::new(QuantityCoordinates { regime: second, ..quantity_with(10) }),
        ])
        .expect("columns")
    };
    assert_eq!(
        build(
            cross(Regime::observed(), schedule),
            Reading::Counterfactual { coupling: digest(60) }
        ),
        None
    );
    assert_eq!(
        build(cross(schedule, Regime::observed()), Reading::Interventional),
        Some(DeclarationError::ReadingRegime {
            reading: ReadingKind::Interventional,
            column: 1,
            regime_observed: true
        })
    );
    // The regime's identity includes the schedule, with or without a label.
    assert_ne!(schedule.identity(), Regime::observed().identity());
    assert_ne!(
        schedule.identity(),
        Regime::with_schedule(digest(51)).identity(),
        "two schedules are two regimes"
    );
    assert_ne!(schedule.labelled(digest(1)).identity(), schedule.identity());
}

#[test]
fn distinct_column_coordinates_must_match_the_law_dimension() {
    let first = ColumnCoordinate::new(quantity_with(10));
    let second = ColumnCoordinate::new(quantity_with(20));
    let coordinates = Coordinates::per_column(vec![first, second]).expect("columns");
    let declaration =
        LawDeclaration::new(LawParts { coordinates, ..parts_with(10) }).expect("declaration");
    let three =
        ResultLaw::Gaussian(gaussian(vec![0.0; 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]));
    assert_eq!(
        DeclaredLaw::new(three, declaration.clone(), OperationOrigin::Form).err(),
        Some(DeclarationError::ColumnCount { declared: 2, dimension: 3 })
    );
    let two = ResultLaw::Gaussian(gaussian(vec![0.0; 2], &[1.0, 0.0, 0.0, 1.0]));
    assert!(DeclaredLaw::new(two, declaration, OperationOrigin::Form).is_ok());
    // One shared coordinate stands for any number of columns; an empty list is refused.
    let shared = LawDeclaration::new(parts_with(10)).expect("declaration");
    let three =
        ResultLaw::Gaussian(gaussian(vec![0.0; 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]));
    assert!(DeclaredLaw::new(three, shared, OperationOrigin::Form).is_ok());
    assert_eq!(Coordinates::per_column(Vec::new()).err(), Some(DeclarationError::NoColumns));
}

// A scalar Student-t law declares Sample by the quantile transform of one uniform stream. For
// the Cauchy law (one degree of freedom) with location 1 and scale 2 the quantile function is
// Q(u) = 1 + 2 tan(pi (u - 1/2)), so Q(3/4) = 1 + 2 tan(pi/4) = 3.
#[test]
#[allow(clippy::float_cmp, reason = "the transform of this stream is the exact declared value")]
fn location_scale_samples_by_the_quantile_transform_of_one_uniform_stream() {
    let student = LocationScaleLaw::new(1.0, 2.0, 1.0).expect("cauchy");
    close(student.quantile(0.75).expect("quantile"), 3.0, 1e-7);
    let law = ResultLaw::LocationScale(student);
    assert!(law.declares(Operation::Sample));
    let drawn = law.sample(4, &mut CausalRng::from_seed(7), &ctx()).expect("sample");
    assert_eq!(drawn.len(), 4);
    assert!(drawn.weights().is_none());
    let mut stream = CausalRng::from_seed(7);
    for &x in drawn.values() {
        let u = stream.next_f64();
        // The draw is the quantile of the stream's own uniform, bit for bit, and agrees with the
        // closed form.
        assert_eq!(x, student.quantile(u).expect("quantile"));
        let closed = 1.0 + 2.0 * (std::f64::consts::PI * (u - 0.5)).tan();
        close(x, closed, 1e-6 * (1.0 + closed.abs()));
    }
    // The same stream gives the same draws.
    let again = law.sample(4, &mut CausalRng::from_seed(7), &ctx()).expect("sample");
    assert_eq!(drawn, again);
    // A declared law of the form declares the sample.
    assert!(declared(law, 10).declares(Operation::Sample));
}

#[test]
fn a_set_collapses_when_its_members_agree_and_declares_no_law_operation() {
    let class = digest(90);
    let set = LawSet::new(
        class,
        vec![set_member(2, gauss_law(0.0, 1.0)), set_member(1, gauss_law(0.0, 1.0))],
    )
    .expect("set");
    // Members are kept in key order.
    assert_eq!(set.members()[0].0, digest(1));
    assert!(set.members_agree());
    let single = set.collapse().expect("collapse").expect("members agree");
    assert_eq!(single.law(), &gauss_law(0.0, 1.0));
    let kinds: Vec<&str> =
        single.declaration().obligations().iter().map(ObligationRef::kind).collect();
    assert_eq!(kinds, vec![CLASS_AGREEMENT_KIND]);
    // The collapsed law has an identity of its own, not any member's.
    assert_ne!(single.identity(), set.members()[0].1.identity());

    // A set has no sample, CDF or quantile.
    for operation in [Operation::Sample, Operation::Cdf, Operation::Quantile] {
        assert!(!set.declares(operation));
        assert_eq!(
            set.require(operation).err(),
            Some(ResultLawError::UndeclaredOperation { form: LawForm::Set, operation })
        );
    }
    assert!(set.declares_set_operation(SetOperation::RangeOfMean));

    // Members that disagree in content do not collapse.
    let apart = LawSet::new(
        class,
        vec![set_member(1, gauss_law(0.0, 1.0)), set_member(2, gauss_law(3.0, 1.0))],
    )
    .expect("set");
    assert!(!apart.members_agree());
    assert_eq!(apart.collapse().expect("collapse"), None);
    // The range of the mean is over the members: means 0 and 3.
    assert_eq!(apart.range_of_mean(0).expect("range"), (0.0, 3.0));
    // P(X <= 0) is 1/2 for N(0, 1) and Phi(-3) = 0.001349898031630095 for N(3, 1).
    let (low, high) = apart.probability_bound(&coord(1, 0), 0.0).expect("bound");
    close(low, 0.001_349_898_031_630_095, 1e-9);
    close(high, 0.5, 1e-12);

    // A repeated key and an empty set are refused.
    assert_eq!(
        LawSet::new(
            class,
            vec![set_member(1, gauss_law(0.0, 1.0)), set_member(1, gauss_law(1.0, 1.0))]
        )
        .err(),
        Some(DeclarationError::DuplicateMember)
    );
    assert_eq!(LawSet::new(class, Vec::new()).err(), Some(DeclarationError::EmptySet));
}

#[test]
fn a_mixture_under_a_prior_carries_the_prior_as_an_obligation() {
    let set = LawSet::new(
        digest(90),
        vec![set_member(1, gauss_law(0.0, 1.0)), set_member(2, gauss_law(3.0, 1.0))],
    )
    .expect("set");
    // 0.25 N(0, 1) + 0.75 N(3, 1) has mean 0.25 * 0 + 0.75 * 3 = 2.25.
    let mixed = set.mixture(&[0.25, 0.75]).expect("mixture");
    assert!(matches!(mixed.law(), ResultLaw::Mixture(_)));
    close(mixed.law().mean().expect("mean")[0], 2.25, 1e-12);
    assert_eq!(mixed.declaration().basis(), Basis::WeightedBelief);
    let kinds: Vec<&str> =
        mixed.declaration().obligations().iter().map(ObligationRef::kind).collect();
    assert_eq!(kinds, vec![DECLARED_PRIOR_KIND]);
    // Another prior is another obligation and another law.
    let other = set.mixture(&[0.5, 0.5]).expect("mixture");
    assert_ne!(mixed.declaration().obligations(), other.declaration().obligations());
    assert_ne!(mixed.identity(), other.identity());
    // The prior must be one weight per member summing to one.
    assert_eq!(set.mixture(&[0.5, 0.6]).err(), Some(DeclarationError::Prior));
    assert_eq!(set.mixture(&[1.0]).err(), Some(DeclarationError::Prior));

    // Draw sets mix as one weighted draw set: {1, 2} with prior 1/2 and {10} with prior 1/2 give
    // the rows 1, 2, 10 with weights 1/4, 1/4, 1/2.
    let draws = |values: Vec<f64>| {
        ResultLaw::Draws(DrawsLaw::new(values, 1, None, AlignmentKey::Unaligned).expect("draws"))
    };
    let of_draws = LawSet::new(
        digest(91),
        vec![set_member(1, draws(vec![1.0, 2.0])), set_member(2, draws(vec![10.0]))],
    )
    .expect("set");
    let mixed = of_draws.mixture(&[0.5, 0.5]).expect("mixture");
    let ResultLaw::Draws(rows) = mixed.law() else { panic!("a draw set") };
    assert_eq!(rows.values(), &[1.0, 2.0, 10.0]);
    assert_eq!(rows.weights(), Some(&[0.25, 0.25, 0.5][..]));
    // A form with no exact mixture is refused.
    let tables = LawSet::new(
        digest(92),
        vec![
            set_member(1, ResultLaw::Table(table(&[0.0, 1.0], &[0.5, 0.5]))),
            set_member(2, ResultLaw::Table(table(&[0.0, 1.0], &[0.5, 0.5]))),
        ],
    )
    .expect("set");
    assert_eq!(
        tables.mixture(&[0.5, 0.5]).err(),
        Some(DeclarationError::MixtureForm { form: LawForm::Table })
    );
}

#[test]
fn a_disagreement_in_coordinates_names_the_column_and_the_component() {
    let law = gauss_law(0.0, 1.0);
    let a = declared(law.clone(), 10);
    assert_eq!(a.same_coordinates(&a), Ok(()));
    // Another horizon: a declared operator bridges it.
    let horizon = QuantityCoordinates { horizon: digest(77), ..quantity_with(10) };
    let b = DeclaredLaw::new(
        law.clone(),
        LawDeclaration::new(LawParts {
            coordinates: Coordinates::uniform(ColumnCoordinate::new(horizon)),
            ..parts_with(10)
        })
        .unwrap(),
        OperationOrigin::Form,
    )
    .unwrap();
    assert_eq!(
        a.same_coordinates(&b),
        Err(vec![Unmet {
            premise: Premise::Coordinate { column: 0, component: Component::Horizon },
            supply: Supply::Derive
        }])
    );
    // Another population and other units: both named, in component order; units never convert
    // implicitly, so the analyst must declare the conversion.
    let moved =
        QuantityCoordinates { population: digest(78), units: digest(79), ..quantity_with(10) };
    let c = DeclaredLaw::new(
        law.clone(),
        LawDeclaration::new(LawParts {
            coordinates: Coordinates::uniform(ColumnCoordinate::new(moved)),
            ..parts_with(10)
        })
        .unwrap(),
        OperationOrigin::Form,
    )
    .unwrap();
    let components: Vec<(Component, Supply)> = a
        .same_coordinates(&c)
        .expect_err("coordinates differ")
        .iter()
        .map(|unmet| match unmet.premise {
            Premise::Coordinate { column: 0, component } => (component, unmet.supply),
            other => panic!("unexpected premise {other:?}"),
        })
        .collect();
    assert_eq!(
        components,
        vec![(Component::Population, Supply::Assume), (Component::Units, Supply::Assume)]
    );
    // Another regime and another variable name.
    let regime =
        QuantityCoordinates { regime: Regime::with_schedule(digest(50)), ..quantity_with(10) };
    let d = DeclaredLaw::new(
        law.clone(),
        LawDeclaration::new(LawParts {
            coordinates: Coordinates::uniform(
                ColumnCoordinate::new(regime).with_variable("outcome"),
            ),
            reading: Reading::Interventional,
            ..parts_with(10)
        })
        .unwrap(),
        OperationOrigin::Form,
    )
    .unwrap();
    let names: Vec<Component> = a
        .same_coordinates(&d)
        .expect_err("coordinates differ")
        .iter()
        .filter_map(|unmet| match unmet.premise {
            Premise::Coordinate { component, .. } => Some(component),
            _ => None,
        })
        .collect();
    assert_eq!(names, vec![Component::Variable, Component::Regime]);
    // The second of two columns differs: the column is named.
    let pair = |second: QuantityCoordinates| {
        let coordinates = Coordinates::per_column(vec![
            ColumnCoordinate::new(quantity_with(10)),
            ColumnCoordinate::new(second),
        ])
        .unwrap();
        DeclaredLaw::new(
            ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0])),
            LawDeclaration::new(LawParts { coordinates, ..parts_with(10) }).unwrap(),
            OperationOrigin::Form,
        )
        .unwrap()
    };
    assert_eq!(
        pair(QuantityCoordinates { functional: digest(80), ..quantity_with(10) })
            .same_coordinates(&pair(quantity_with(10))),
        Err(vec![Unmet {
            premise: Premise::Coordinate { column: 1, component: Component::Functional },
            supply: Supply::Derive
        }])
    );
    // Laws of different numbers of columns are not compared column by column.
    assert_eq!(
        a.same_coordinates(&pair(quantity_with(10))),
        Err(vec![Unmet {
            premise: Premise::Columns { required: 1, found: 2 },
            supply: Supply::None
        }])
    );
}

#[test]
fn operations_are_data_on_the_declared_law() {
    let normal = gauss_law(0.0, 1.0);
    let declaration = declaration_with(10);
    let marginal =
        DeclaredLaw::new(normal.clone(), declaration.clone(), OperationOrigin::Form).unwrap();
    let backed =
        DeclaredLaw::new(normal.clone(), declaration.clone(), OperationOrigin::ModelBacked)
            .unwrap();
    // A marginal form never declares the conditional or the intervention law; a model-backed
    // law adds exactly those two.
    for operation in [Operation::ConditionalLaw, Operation::InterventionLaw] {
        assert!(!marginal.declares(operation) && backed.declares(operation));
    }
    assert_eq!(backed.operations().iter().count(), marginal.operations().iter().count() + 2);
    assert_ne!(marginal.identity(), backed.identity());
    assert_eq!(marginal.requires(Operation::Cdf), Ok(()));
    // A conditional law needs a model: the analyst can declare one.
    assert_eq!(
        marginal.requires(Operation::InterventionLaw),
        Err(Unmet {
            premise: Premise::OperationDeclared(Operation::InterventionLaw),
            supply: Supply::Assume
        })
    );
    // Moments declare no distribution; a distributional basis can be assumed. Moments declare
    // no density the analyst could supply either way, and a draw set's mean is not declared.
    let moments = declared(ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).unwrap()), 10);
    assert_eq!(moments.requires(Operation::Cdf).err().map(|u| u.supply), Some(Supply::Assume));
    let draws = declared(ResultLaw::Draws(lattice(5)), 10);
    assert_eq!(draws.requires(Operation::Mean).err().map(|u| u.supply), Some(Supply::None));
    // A provider law is exactly its capabilities, and a capability the form cannot compute is
    // refused.
    let provider = DeclaredLaw::new(
        normal,
        declaration.clone(),
        OperationOrigin::Provider { capabilities: vec![Operation::Mean, Operation::Sample] },
    )
    .unwrap();
    assert!(provider.declares(Operation::Mean) && provider.declares(Operation::Sample));
    assert!(!provider.declares(Operation::Cdf));
    assert_eq!(
        DeclaredLaw::new(
            ResultLaw::Draws(lattice(5)),
            declaration,
            OperationOrigin::Provider { capabilities: vec![Operation::Cdf] },
        )
        .err(),
        Some(DeclarationError::CapabilityNotComputable {
            operation: Operation::Cdf,
            form: LawForm::Draws
        })
    );
}

#[test]
fn the_reading_check_names_the_premise_and_its_supply() {
    let schedule = Regime::with_schedule(digest(50));
    let outcome_input = ReadingRequirement::outcome_input(schedule);
    let law = gauss_law(0.0, 1.0);
    let with = |declaration: LawDeclaration| {
        DeclaredLaw::new(law.clone(), declaration, OperationOrigin::Form).unwrap()
    };
    // An observational law is not an interventional input; a declared model could supply one.
    assert_eq!(
        with(declaration_with(10)).reading_admits(&outcome_input),
        Err(Unmet {
            premise: Premise::Reading {
                required: ReadingKind::Interventional,
                found: ReadingKind::Observational
            },
            supply: Supply::Assume
        })
    );
    // An interventional predictive law of an outcome in the named regime is admitted.
    assert_eq!(with(interventional_with(10, 50)).reading_admits(&outcome_input), Ok(()));
    // Another schedule is another regime.
    assert_eq!(
        with(interventional_with(10, 51)).reading_admits(&outcome_input).err().map(|u| u.premise),
        Some(Premise::Regime)
    );
    // A parameter posterior is not an outcome law; an observation model can be assumed. A
    // subject never substitutes.
    let scheduled = interventional_with(10, 50);
    let posterior = LawDeclaration::new(LawParts {
        basis: Basis::Posterior,
        coordinates: scheduled.coordinates().clone(),
        reading: Reading::Interventional,
        ..parts_with(10)
    })
    .unwrap();
    assert_eq!(
        with(posterior).reading_admits(&outcome_input),
        Err(Unmet { premise: Premise::Basis { found: Basis::Posterior }, supply: Supply::Assume })
    );
    let parameter = LawDeclaration::new(LawParts {
        subject: Subject::Parameter,
        coordinates: scheduled.coordinates().clone(),
        reading: Reading::Interventional,
        ..parts_with(10)
    })
    .unwrap();
    assert_eq!(
        with(parameter).reading_admits(&outcome_input).err().map(|u| u.supply),
        Some(Supply::None)
    );
    // A transported law is admitted only where the requirement says so.
    let transported = scheduled.with_transport(TransportRecord {
        source_population: digest(1),
        target_population: digest(2),
        diagram: digest(3),
    });
    let transported = with(transported);
    assert_eq!(
        transported.reading_admits(&outcome_input).err().map(|u| (u.premise, u.supply)),
        Some((Premise::Transported, Supply::Evidence))
    );
    assert_eq!(transported.reading_admits(&outcome_input.allowing_transport()), Ok(()));
}

#[test]
fn a_derived_declaration_carries_the_union_of_the_parents_obligations() {
    let law = gauss_law(0.0, 1.0);
    let (x, y, z) = (
        ObligationRef::new(digest(70), "positivity"),
        ObligationRef::new(digest(71), "overlap"),
        ObligationRef::new(digest(72), "invariance"),
    );
    let a = declared(law.clone(), 10);
    let a = DeclaredLaw::new(
        law.clone(),
        a.declaration().clone().with_obligation(x.clone()),
        OperationOrigin::Form,
    )
    .unwrap();
    let b = DeclaredLaw::new(
        law.clone(),
        declaration_with(10).with_obligation(y.clone()).with_obligation(x.clone()),
        OperationOrigin::Form,
    )
    .unwrap();
    let derived = DeclaredLaw::derived(
        law.clone(),
        &[&a, &b],
        &digest(5),
        std::slice::from_ref(&z),
        OperationOrigin::Form,
    )
    .unwrap();
    let mut expected = vec![x, y, z];
    expected.sort();
    assert_eq!(derived.declaration().obligations(), expected.as_slice());
    assert_eq!(
        DeclaredLaw::derived(law, &[], &digest(5), &[], OperationOrigin::Form).err(),
        Some(DeclarationError::NoParents)
    );

    // Evidence: declared parents union; one undeclared parent leaves the union undeclared, and
    // that is not the same as no evidence.
    assert!(derived.declaration().evidence().is_declared());
    assert_eq!(derived.declaration().evidence().identities(), &[digest(19), digest(20)]);
    let unknown =
        LawDeclaration::new(LawParts { evidence: LawEvidence::undeclared(), ..parts_with(10) })
            .unwrap();
    let joined = LawDeclaration::derived(
        (&declaration_with(10), &digest(1)),
        &[(&unknown, &digest(2))],
        &digest(5),
        &[],
    );
    assert!(!joined.evidence().is_declared());
    assert_ne!(LawEvidence::undeclared(), LawEvidence::none());
    assert_eq!(LawEvidence::undeclared().with(digest(3)), LawEvidence::undeclared());
}

#[test]
fn a_premise_on_an_input_declaration_is_present_on_the_derived_output() {
    let premise = ObligationRef::new(digest(70), "positivity");
    let input = declaration_with(10).with_obligation(premise.clone());
    let derived = LawDeclaration::derived((&input, &digest(1)), &[], &digest(5), &[]);
    assert!(derived.obligations().contains(&premise));
}

#[test]
fn state_family_checks_the_order_of_the_origin_columns() {
    let coordinate = |name: &str| ColumnCoordinate::new(quantity_with(30)).with_variable(name);
    let state = |names: [&str; 2]| {
        let coordinates = Coordinates::per_column(names.map(coordinate).to_vec()).unwrap();
        let declaration = declaration_with(30).with_coordinates(coordinates).unwrap();
        DeclaredLaw::new(
            ResultLaw::Gaussian(gaussian(vec![2.0, 7.0], &[1.0, 0.0, 0.0, 1.0])),
            declaration,
            OperationOrigin::Form,
        )
        .unwrap()
    };
    let xy = state(["x", "y"]);
    let family =
        StateIndexedLaw::new(declaration_with(30), gaussian(vec![1.0], &[1.0]), vec![1.0, 2.0], 2)
            .unwrap()
            .with_initial_template(xy.declaration())
            .unwrap();
    close(family.at(&xy).unwrap().law().mean().unwrap()[0], 17.0, 1e-12);
    assert!(matches!(family.at(&state(["y", "x"])), Err(DeclarationError::StateLaw { .. })));
}

#[test]
fn a_family_indexed_by_state_becomes_a_law_when_a_state_law_is_supplied() {
    // Y = 3 + 2 S + e with e ~ N(0, 1): the family of laws N(3 + 2 s, 1). With S ~ N(1, 4) the
    // marginal is N(3 + 2 * 1, 1 + 2 * 4 * 2) = N(5, 17).
    let family =
        StateIndexedLaw::new(declaration_with(30), gaussian(vec![3.0], &[1.0]), vec![2.0], 1)
            .expect("family");
    let state = declared(gauss_law(1.0, 4.0), 30);
    let marginal = family.at(&state).expect("marginal");
    close(marginal.law().mean().expect("mean")[0], 5.0, 1e-12);
    close(marginal.law().covariance().expect("covariance")[0], 17.0, 1e-12);
    let kinds: Vec<&str> =
        marginal.declaration().obligations().iter().map(ObligationRef::kind).collect();
    assert_eq!(kinds, vec![INITIAL_STATE_KIND]);
    assert!(!marginal.declares(Operation::ConditionalLaw));
    assert!(!marginal.declares(Operation::InterventionLaw));
    let bound = family.clone().with_initial_template(state.declaration()).unwrap();
    assert_ne!(bound.identity(), family.identity());
    assert!(bound.at(&state).is_ok());
    let mut shifted = quantity_with(30);
    shifted.horizon = digest(99);
    let shifted_declaration = state
        .declaration()
        .clone()
        .with_coordinates(Coordinates::uniform(ColumnCoordinate::new(shifted)))
        .unwrap();
    let wrong_clock =
        DeclaredLaw::new(gauss_law(1.0, 4.0), shifted_declaration, OperationOrigin::Form).unwrap();
    assert!(matches!(bound.at(&wrong_clock), Err(DeclarationError::StateLaw { .. })));
    // Another state law under the same declaration is another marginal: the identity reads the
    // declaration and form, so the parameters show in the content digest.
    let other = family.at(&declared(gauss_law(0.0, 4.0), 30)).expect("marginal");
    assert_eq!(marginal.identity(), other.identity());
    assert_ne!(marginal.content_digest(), other.content_digest());
    // A different declaration in the same population changes the identity.
    let declaration =
        LawDeclaration::new(LawParts { declaration: digest(31), ..parts_with(30) }).unwrap();
    let revised =
        DeclaredLaw::new(gauss_law(1.0, 4.0), declaration, OperationOrigin::Form).unwrap();
    assert_ne!(marginal.identity(), family.at(&revised).unwrap().identity());
    let elsewhere = declared(gauss_law(1.0, 4.0), 31);
    assert!(matches!(family.at(&elsewhere), Err(DeclarationError::StateLaw { .. })));
    // A state law of another dimension, or of a form with no exact marginal, is refused.
    let two = declared(ResultLaw::Gaussian(gaussian(vec![0.0, 0.0], &[1.0, 0.0, 0.0, 1.0])), 30);
    assert!(matches!(family.at(&two), Err(DeclarationError::StateLaw { .. })));
    let table_state = declared(ResultLaw::Table(table(&[0.0, 1.0], &[0.5, 0.5])), 30);
    assert!(matches!(family.at(&table_state), Err(DeclarationError::StateLaw { .. })));
}

#[test]
fn unit_trail_retains_every_occurrence_and_uses_declared_effects() {
    // This is a semantic expectation for the algebra. It never consults
    // effect.standing to decide the expected answer or enumerates routes.
    let mut trail = UnitTrail::default();
    let mut expected = Vec::new();
    for op in TableOperation::ALL {
        let declaration = op.specification();
        assert_eq!(declaration.operation, op);
        assert!(!declaration.groups.is_empty());
        for (group, spec) in declaration.groups.iter().enumerate() {
            let unary = match op {
                // A population change, reconciliation or pooling defines
                // a new coordinate even when there is just one input.
                TableOperation::Transport | TableOperation::Reconcile | TableOperation::Stack => {
                    StandingEffect::Breaks
                }
                TableOperation::Interval => match spec.name {
                    "conformal" => StandingEffect::Breaks,
                    "model_based" => StandingEffect::Unmeasurable,
                    other => panic!("unspecified interval semantics for {other}"),
                },
                TableOperation::Assess | TableOperation::Attribute => StandingEffect::Unmeasurable,
                TableOperation::Condition
                | TableOperation::RollForward
                | TableOperation::Nowcast
                | TableOperation::Aggregate
                | TableOperation::Intervene
                | TableOperation::Counterfactual
                | TableOperation::Decide => StandingEffect::Preserves,
            };
            assert_eq!(
                spec.effect.standing, unary,
                "declared_standing_effect: {op:?} group {group}"
            );
            for inputs in [0, 1, 2, 3, usize::MAX] {
                for measurement in [
                    UnitMeasurement::Missing,
                    UnitMeasurement::Pending(digest(2)),
                    UnitMeasurement::Outside(digest(3), digest(4)),
                    UnitMeasurement::Inside(digest(5)),
                ] {
                    let effect = match (inputs, unary) {
                        (1, _) | (_, StandingEffect::Unmeasurable) => unary,
                        _ => StandingEffect::Breaks,
                    };
                    let unit = digest(u8::try_from(group).expect("group fits in u8"));
                    expected.push(TrailEntry { unit, operation: op, group, measurement, effect });
                    assert_eq!(
                        trail.record(unit, op, group, inputs, measurement),
                        expected.last(),
                        "unit_trail_record_effect: {op:?} group {group} inputs {inputs}"
                    );
                    assert_eq!(trail.entries(), expected);
                }
            }
        }
        assert!(trail.record(digest(1), op, usize::MAX, 1, UnitMeasurement::Missing).is_none());
        assert_eq!(trail.entries(), expected);
    }
}

#[test]
fn same_shape_admission_ignores_unit_evidence_and_values() {
    for origin in [OperationOrigin::Form, OperationOrigin::ModelBacked] {
        for scheduled in [false, true] {
            let make = |seed| {
                let declaration = if scheduled {
                    interventional_with(seed, seed)
                } else {
                    declaration_with(seed)
                };
                DeclaredLaw::new(gauss_law(f64::from(seed), 1.0), declaration, origin.clone())
                    .unwrap()
            };
            let (left, right) = (make(1), make(80));
            assert_ne!(left.identity(), right.identity());
            for op in TableOperation::ALL {
                for group in op.specification().groups {
                    assert_eq!(
                        admit_group(op, group.name, &left),
                        admit_group(op, group.name, &right),
                        "{op:?} {}",
                        group.name
                    );
                }
            }
        }
    }
}

#[test]
fn site_law_set_key_and_law_identity_associations() {
    let mut ids = std::collections::BTreeMap::new();
    for first in 0..2 {
        for second in 0..2 {
            for class in 0..2 {
                for reverse in [false, true] {
                    let mut members = vec![
                        (digest(1), declared(gauss_law(0.0, 1.0), 10 + first)),
                        (digest(2), declared(gauss_law(0.0, 1.0), 10 + second)),
                    ];
                    if reverse {
                        members.reverse();
                    }
                    let set = LawSet::new(digest(90 + class), members).unwrap();
                    let key = (first, second, class);
                    if let Some(old) = ids.insert(set.identity(), key) {
                        assert_eq!(old, key);
                    }
                }
            }
        }
    }
    assert_eq!(ids.len(), 8);
    assert!(
        LawSet::new(
            digest(90),
            vec![set_member(1, gauss_law(0.0, 1.0)), set_member(1, gauss_law(0.0, 1.0))]
        )
        .is_err()
    );
}

#[test]
fn site_law_declaration_obligation_set_and_evidence_roles() {
    use antecedent_core::{CanonicalEncode, CanonicalWriter};
    let mut ids = std::collections::BTreeMap::new();
    for base in 0..2 {
        for mask in 0..4 {
            for reverse in [false, true] {
                let mut declaration = declaration_with(10 + base);
                let mut obligations: Vec<_> = (0..2).filter(|i| mask & (1 << i) != 0).collect();
                if reverse {
                    obligations.reverse();
                    if let Some(first) = obligations.first().copied() {
                        obligations.push(first);
                    }
                }
                for i in obligations {
                    declaration = declaration.with_obligation(ObligationRef::new(
                        digest(70 + u8::try_from(i).expect("index is below two")),
                        "support",
                    ));
                }
                let mut writer = CanonicalWriter::new("law-declaration-test");
                declaration.encode(&mut writer);
                let key = (base, mask);
                if let Some(old) = ids.insert(writer.finish(), key) {
                    assert_eq!(old, key);
                }
            }
        }
    }
    assert_eq!(ids.len(), 8);
}

#[test]
fn admitted_law_sets_keep_member_declaration_roles_bound_to_keys() {
    let mut cases = Vec::new();
    for first in [false, true] {
        for second in [false, true] {
            for reverse in [false, true] {
                for duplicate in [false, true] {
                    let make = |interventional| {
                        let declaration = if interventional {
                            interventional_with(10, 55)
                        } else {
                            declaration_with(10)
                        };
                        DeclaredLaw::new(gauss_law(0.0, 1.0), declaration, OperationOrigin::Form)
                            .unwrap()
                    };
                    let mut members = vec![
                        (digest(1), make(first)),
                        (digest(if duplicate { 1 } else { 2 }), make(second)),
                    ];
                    if reverse {
                        members.reverse();
                    }
                    let expected =
                        if duplicate { Err("duplicate member") } else { Ok((first, second)) };
                    cases.push((members, expected));
                }
            }
        }
    }
    antecedent_core::identity_collection_laws::compare_admission_cases(&cases, |members| {
        match LawSet::new(digest(90), members.clone()) {
            Ok(set) => Ok(set.identity()),
            Err(DeclarationError::DuplicateMember) => Err("duplicate member"),
            Err(_) => Err("other"),
        }
    });
}

#[test]
fn mixture_retains_combined_premises_evidence_and_key_ordered_priors() {
    let premises = [
        ObligationRef::new(digest(70), "first_premise"),
        ObligationRef::new(digest(71), "second_premise"),
    ];
    for mask in 0u8..4 {
        for evidence_mask in 0u8..4 {
            for reverse in [false, true] {
                for prior in [[0.25, 0.75], [0.75, 0.25]] {
                    let member = |index: usize| {
                        let mut parts = parts_with(10);
                        parts.evidence = if evidence_mask & (1 << index) != 0 {
                            LawEvidence::declared(vec![digest([40, 41][index])])
                        } else {
                            LawEvidence::undeclared()
                        };
                        let mut declaration = LawDeclaration::new(parts).unwrap();
                        if mask & (1 << index) != 0 {
                            declaration = declaration.with_obligation(premises[index].clone());
                        }
                        DeclaredLaw::new(
                            gauss_law(if index == 0 { 0.0 } else { 4.0 }, 1.0),
                            declaration,
                            OperationOrigin::Form,
                        )
                        .unwrap()
                    };
                    let mut members = vec![(digest(1), member(0)), (digest(2), member(1))];
                    if reverse {
                        members.reverse();
                    }
                    let set = LawSet::new(digest(90), members).unwrap();
                    let result = set.mixture(&prior).unwrap();
                    assert_eq!(
                        result.declaration().basis(),
                        Basis::WeightedBelief,
                        "mixture_weighted_belief"
                    );
                    close(result.law().mean().unwrap()[0], prior[1] * 4.0, 1e-12);
                    let obligations = result.declaration().obligations();
                    for (i, premise) in premises.iter().enumerate() {
                        assert_eq!(
                            obligations.contains(premise),
                            mask & (1 << i) != 0,
                            "mixture_parent_obligation"
                        );
                    }
                    assert_eq!(
                        obligations.iter().filter(|o| o.kind() == DECLARED_PRIOR_KIND).count(),
                        1,
                        "mixture_prior_obligation"
                    );
                    assert_eq!(
                        obligations.len(),
                        mask.count_ones() as usize + 1,
                        "mixture_obligation_count"
                    );
                    let expected = if evidence_mask == 3 {
                        LawEvidence::declared(vec![digest(40), digest(41)])
                    } else {
                        LawEvidence::undeclared()
                    };
                    assert_eq!(
                        result.declaration().evidence(),
                        &expected,
                        "mixture_evidence_completeness"
                    );
                    let ResultLaw::Mixture(law) = result.law() else {
                        panic!("a Gaussian mixture")
                    };
                    assert_eq!(law.weights(), &prior, "mixture_weights_match_sorted_members");
                }
            }
        }
    }
}

#[test]
fn state_marginal_retains_both_premises_and_initial_state_authority() {
    let premises = [
        ObligationRef::new(digest(70), "family_premise"),
        ObligationRef::new(digest(71), "state_premise"),
    ];
    for mask in 0u8..4 {
        for evidence_mask in 0u8..4 {
            for bind_template in [false, true] {
                let make = |index: usize| {
                    let mut parts = parts_with(30);
                    parts.evidence = if evidence_mask & (1 << index) != 0 {
                        LawEvidence::declared(vec![digest([40, 41][index])])
                    } else {
                        LawEvidence::undeclared()
                    };
                    let mut declaration = LawDeclaration::new(parts).unwrap();
                    if mask & (1 << index) != 0 {
                        declaration = declaration.with_obligation(premises[index].clone());
                    }
                    declaration
                };
                let state =
                    DeclaredLaw::new(gauss_law(1.0, 4.0), make(1), OperationOrigin::Form).unwrap();
                let mut family =
                    StateIndexedLaw::new(make(0), gaussian(vec![3.0], &[1.0]), vec![2.0], 1)
                        .unwrap();
                if bind_template {
                    family = family.with_initial_template(state.declaration()).unwrap();
                }
                let marginal = family.at(&state).unwrap();
                close(marginal.law().mean().unwrap()[0], 5.0, 1e-12);
                close(marginal.law().covariance().unwrap()[0], 17.0, 1e-12);
                let obligations = marginal.declaration().obligations();
                for (i, premise) in premises.iter().enumerate() {
                    assert_eq!(
                        obligations.contains(premise),
                        mask & (1 << i) != 0,
                        "state_parent_obligation"
                    );
                }
                assert!(
                    obligations.contains(&ObligationRef::new(state.identity(), INITIAL_STATE_KIND)),
                    "state_initial_authority"
                );
                assert_eq!(
                    obligations.len(),
                    mask.count_ones() as usize + 1,
                    "state_obligation_count"
                );
                let expected = if evidence_mask == 3 {
                    LawEvidence::declared(vec![digest(40), digest(41)])
                } else {
                    LawEvidence::undeclared()
                };
                assert_eq!(
                    marginal.declaration().evidence(),
                    &expected,
                    "state_evidence_completeness"
                );
            }
        }
    }
}

#[test]
fn law_set_obligations_follow_the_keyed_family_even_when_members_agree() {
    let mut cases = Vec::new();
    for second in [2, 3] {
        for reverse in [false, true] {
            for prior in [[0.25, 0.75], [0.75, 0.25]] {
                let mut members = vec![
                    set_member(1, gauss_law(2.0, 1.0)),
                    set_member(second, gauss_law(2.0, 1.0)),
                ];
                if reverse {
                    members.reverse();
                }
                let set = LawSet::new(digest(90), members).unwrap();
                let collapsed = set.collapse().unwrap().unwrap();
                let mixed = set.mixture(&prior).unwrap();
                close(mixed.law().mean().unwrap()[0], 2.0, 1e-12);
                cases.push((second, prior[0].to_bits(), collapsed, mixed));
            }
        }
    }
    for (key, weight, collapsed, mixed) in &cases {
        for (other_key, other_weight, other_collapsed, other_mixed) in &cases {
            let same_family = key == other_key;
            let same_prior = same_family && weight == other_weight;
            assert_eq!(
                same_family,
                collapsed.declaration().obligations()
                    == other_collapsed.declaration().obligations(),
                "collapse_member_binding"
            );
            assert_eq!(
                same_family,
                collapsed.identity() == other_collapsed.identity(),
                "collapse_family_lineage"
            );
            assert_eq!(
                same_prior,
                mixed.declaration().obligations() == other_mixed.declaration().obligations(),
                "prior_member_binding"
            );
            assert_eq!(
                same_prior,
                mixed.identity() == other_mixed.identity(),
                "mixture_family_lineage"
            );
        }
    }
}

#[test]
fn state_family_preserves_multidimensional_loading_and_origin_coordinates() {
    let coordinates = |names: [&str; 2]| {
        Coordinates::per_column(
            names
                .into_iter()
                .map(|name| ColumnCoordinate::new(quantity_with(30)).with_variable(name))
                .collect(),
        )
        .unwrap()
    };
    let output = declaration_with(30).with_coordinates(coordinates(["out_a", "out_b"])).unwrap();
    let initial =
        declaration_with(30).with_coordinates(coordinates(["state_x", "state_y"])).unwrap();
    let state = DeclaredLaw::new(
        ResultLaw::Gaussian(gaussian(vec![2.0, 3.0], &[4.0, 1.0, 1.0, 3.0])),
        initial.clone(),
        OperationOrigin::Form,
    )
    .unwrap();
    let residual = gaussian(vec![1.0, -1.0], &[1.0, 0.2, 0.2, 2.0]);
    // Hand multiplication of c + A m and V + A P A' for each row-wise loading swap.
    let cases = [
        (vec![1.0, 2.0, -1.0, 1.0], [9.0, 0.0], [21.0, 1.2, 1.2, 7.0]),
        (vec![2.0, 1.0, -1.0, 1.0], [8.0, 0.0], [24.0, -3.8, -3.8, 7.0]),
        (vec![1.0, 2.0, 1.0, -1.0], [9.0, -2.0], [21.0, -0.8, -0.8, 7.0]),
        (vec![2.0, 1.0, 1.0, -1.0], [8.0, -2.0], [24.0, 4.2, 4.2, 7.0]),
    ];
    let mut identities = Vec::new();
    for (loading, expected_mean, expected_covariance) in cases {
        let unbound = StateIndexedLaw::new(output.clone(), residual.clone(), loading, 2).unwrap();
        let family = unbound.clone().with_initial_template(&initial).unwrap();
        assert_ne!(unbound.identity(), family.identity(), "state_template_identity");
        let marginal = family.at(&state).unwrap();
        assert_eq!(marginal.law().mean().unwrap().len(), expected_mean.len());
        assert_eq!(marginal.law().covariance().unwrap().len(), expected_covariance.len());
        for (observed, expected) in marginal.law().mean().unwrap().iter().zip(expected_mean) {
            close(*observed, expected, 1e-12);
        }
        for (observed, expected) in
            marginal.law().covariance().unwrap().iter().zip(expected_covariance)
        {
            close(*observed, expected, 1e-12);
        }
        assert!(
            marginal
                .declaration()
                .obligations()
                .contains(&ObligationRef::new(state.identity(), INITIAL_STATE_KIND)),
            "state_coordinate_authority"
        );
        identities.push(family.identity());
    }
    for i in 0..identities.len() {
        for j in i + 1..identities.len() {
            assert_ne!(identities[i], identities[j], "state_loading_axis_identity");
        }
    }
    let family =
        StateIndexedLaw::new(output.clone(), residual.clone(), vec![1.0, 2.0, -1.0, 1.0], 2)
            .unwrap()
            .with_initial_template(&initial)
            .unwrap();
    let reversed = initial.clone().with_coordinates(coordinates(["state_y", "state_x"])).unwrap();
    let other = DeclaredLaw::new(
        ResultLaw::Gaussian(gaussian(vec![2.0, 3.0], &[4.0, 1.0, 1.0, 3.0])),
        reversed,
        OperationOrigin::Form,
    )
    .unwrap();
    assert_eq!(
        family.at(&other).unwrap_err(),
        DeclarationError::StateLaw {
            reason: "the state law differs from the forecast origin or ordered state coordinates"
        },
        "state_coordinate_order_refusal"
    );
    let wrong_basis = DeclaredLaw::new(
        ResultLaw::Gaussian(gaussian(vec![2.0, 3.0], &[4.0, 1.0, 1.0, 3.0])),
        initial.with_basis(Basis::Posterior),
        OperationOrigin::Form,
    )
    .unwrap();
    assert_eq!(
        family.at(&wrong_basis).unwrap_err(),
        DeclarationError::StateLaw {
            reason: "the state law differs from the forecast origin or ordered state coordinates"
        },
        "state_basis_refusal"
    );
    assert_eq!(
        StateIndexedLaw::new(output.clone(), residual.clone(), vec![1.0, 2.0, 3.0], 2).unwrap_err(),
        DeclarationError::StateLaw {
            reason: "the loading must be one row per column and one entry per state coordinate"
        },
        "state_loading_shape_refusal"
    );
    assert_eq!(
        StateIndexedLaw::new(output, residual, vec![1.0, 2.0, f64::NAN, 1.0], 2).unwrap_err(),
        DeclarationError::StateLaw { reason: "the loading must be finite" },
        "state_loading_nonfinite_refusal"
    );
}

#[test]
fn draw_mixture_preserves_keyed_priors_and_within_member_weights() {
    // Values identify their member and row. Priors follow sorted member keys, regardless of
    // declaration order. Both explicit member weights and implicit uniform weights are used.
    for reverse in [false, true] {
        for prior in [[0.25, 0.75], [0.75, 0.25]] {
            for first_weights in [None, Some(vec![1.0, 3.0]), Some(vec![3.0, 1.0])] {
                for second_weights in [None, Some(vec![1.0, 3.0]), Some(vec![3.0, 1.0])] {
                    let make = |values, weights| {
                        ResultLaw::Draws(
                            DrawsLaw::new(values, 1, weights, AlignmentKey::Unaligned).unwrap(),
                        )
                    };
                    let mut members = vec![
                        set_member(1, make(vec![1.0, 2.0], first_weights.clone())),
                        set_member(2, make(vec![10.0, 20.0], second_weights.clone())),
                    ];
                    if reverse {
                        members.reverse();
                    }
                    let set = LawSet::new(digest(90), members).unwrap();
                    let result = set.mixture(&prior).unwrap();
                    let ResultLaw::Draws(draws) = result.law() else {
                        panic!("draw_mixture_form");
                    };
                    assert_eq!(draws.values(), &[1.0, 2.0, 10.0, 20.0], "draw_mixture_rows");
                    let fractions = |weights: &Option<Vec<f64>>| match weights.as_deref() {
                        None => [0.5, 0.5],
                        Some([1.0, 3.0]) => [0.25, 0.75],
                        Some([3.0, 1.0]) => [0.75, 0.25],
                        _ => unreachable!(),
                    };
                    let a = fractions(&first_weights);
                    let b = fractions(&second_weights);
                    let expected =
                        [prior[0] * a[0], prior[0] * a[1], prior[1] * b[0], prior[1] * b[1]];
                    assert_eq!(
                        draws.weights(),
                        Some(expected.as_slice()),
                        "draw_mixture_weight_roles"
                    );
                    let expected_mean =
                        expected[0] + 2.0 * expected[1] + 10.0 * expected[2] + 20.0 * expected[3];
                    assert!(
                        matches!(
                            result.law().mean(),
                            Err(ResultLawError::UndeclaredOperation {
                                form: LawForm::Draws,
                                operation: Operation::Mean
                            })
                        ),
                        "draw_mixture_no_exact_mean"
                    );
                    let estimate = draws.mean_statement(&coord(1, 0), &settings(), &ctx()).unwrap();
                    close(estimate.estimate(), expected_mean, 1e-12);
                    assert_eq!(EmpiricalStatement::from(estimate).label(), "empirical");
                    for invalid in [
                        &[][..],
                        &[1.0][..],
                        &[0.2, 0.2][..],
                        &[-0.25, 1.25][..],
                        &[f64::NAN, 1.0][..],
                    ] {
                        assert_eq!(
                            set.mixture(invalid).err(),
                            Some(DeclarationError::Prior),
                            "draw_mixture_prior_refusal"
                        );
                    }
                }
            }
        }
    }
}

/// The canonical weight sum adds in ascending order: every listing order gives the same bits,
/// and an empty sum is positive zero. Ascending, 1 + 1 + 1 is exactly 3 and 3 + 1e16 is the
/// one rounded result of that addition.
#[test]
fn canonical_weight_sum_ignores_listing_order() {
    let expected = 3.0_f64 + 1e16;
    for weights in [[1e16, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1e16], [1.0, 1e16, 1.0, 1.0]] {
        assert_eq!(canonical_weight_sum(weights).to_bits(), expected.to_bits());
    }
    assert_eq!(canonical_weight_sum([]).to_bits(), 0.0_f64.to_bits());
}

/// An obligation added where a law is declared reaches the declaration of every result
/// computed from it through a plain function of declarations, however long the chain and
/// whichever parent carries it, and a derived result adds its own without dropping it.
#[test]
fn an_obligation_declared_at_a_source_reaches_every_derived_result() {
    let source_obligation = ObligationRef::new(digest(200), "positivity");
    let source = DeclaredLaw::new(
        gauss_law(0.0, 1.0),
        declaration_with(10).with_obligation(source_obligation.clone()),
        OperationOrigin::Form,
    )
    .expect("source");
    let plain = declared(gauss_law(1.0, 1.0), 10);
    assert!(plain.declaration().obligations().is_empty());

    // One parent, no addition: the obligation is carried as it was.
    let one = DeclaredLaw::derived(
        gauss_law(0.0, 2.0),
        &[&source],
        &digest(1),
        &[],
        OperationOrigin::Form,
    )
    .expect("derived from one parent");
    assert_eq!(one.declaration().obligations(), &[source_obligation.clone()][..]);

    // Two parents: it does not matter which one carries the obligation.
    for parents in [[&source, &plain], [&plain, &source]] {
        let joined = DeclaredLaw::derived(
            gauss_law(0.0, 3.0),
            &parents,
            &digest(2),
            &[],
            OperationOrigin::Form,
        )
        .expect("derived from two parents");
        assert_eq!(joined.declaration().obligations(), &[source_obligation.clone()][..]);
    }

    // A result's own obligation joins the inherited one; a further step keeps both.
    let own = ObligationRef::new(digest(201), "overlap");
    let second = DeclaredLaw::derived(
        gauss_law(0.0, 4.0),
        &[&one],
        &digest(3),
        std::slice::from_ref(&own),
        OperationOrigin::Form,
    )
    .expect("second step");
    let third = DeclaredLaw::derived(
        gauss_law(0.0, 5.0),
        &[&second, &plain],
        &digest(4),
        &[],
        OperationOrigin::Form,
    )
    .expect("third step");
    let expected = antecedent_core::canonical_order::set(vec![source_obligation.clone(), own]);
    assert_eq!(second.declaration().obligations(), expected.as_slice());
    assert_eq!(third.declaration().obligations(), expected.as_slice());

    // The declaration-level function the operations call carries the same union.
    let base = source.identity();
    let direct = LawDeclaration::derived((source.declaration(), &base), &[], &digest(5), &[]);
    assert_eq!(direct.obligations(), &[source_obligation.clone()][..]);

    // A set of laws mixed under a prior keeps a member's obligation beside the prior's.
    let set = LawSet::new(
        digest(90),
        vec![(digest(1), source.clone()), (digest(2), declared(gauss_law(3.0, 1.0), 10))],
    )
    .expect("set");
    let mixed = set.mixture(&[0.5, 0.5]).expect("mixture");
    assert!(mixed.declaration().obligations().contains(&source_obligation));
    assert!(mixed.declaration().obligations().iter().any(|o| o.kind() == DECLARED_PRIOR_KIND));
}
