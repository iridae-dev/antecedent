//! Verification of the composition of supplied conditional laws along a declared structure.
//!
//! The premise of the unit is that each supplied law is the law of its quantity; the premise is
//! assumed here, not tested. What the unit guarantees, given the premise, is that the composed law
//! of the structure under hard interventions is the truncated factorisation
//! `P(v | do(x)) = prod_{i not in X} P(v_i | pa_i)` (Pearl, Causality, 2nd ed., 2009; Robins 1986,
//! the g-computation formula): variables are drawn in topological order, an intervened variable
//! takes its set value and loses its own law, and every other law is evaluated at the values of
//! its parents.
//!
//! Linear-Gaussian chain: `X = 1 + 2 e_X`, `Y | x ~ Normal(0.5 + 2 x, 0.5^2)`,
//! `Z | y ~ Normal(-1 + 0.5 y, 0.3^2)`. Means compose linearly and variances add through squared
//! coefficients (`Var Z = 0.5^2 Var Y + 0.3^2`), so the joint law is normal with the moments
//! derived by hand in the reference script's docstring:
//!
//! * observational: mean `(1, 2.5, 0.25)`, `Var = (4, 16.25, 4.1525)`;
//! * `do(X = 2)`: `E Y = 4.5`, `E Z = -1 + 0.5 * 4.5 = 1.25`, `Var Z = 0.25 * 0.25 + 0.09 = 0.1525`;
//! * `do(Y = 1)`: `E Z = -0.5`, `Var Z = 0.09`, and `X` is independent of `Z` (the intervention
//!   cuts the arrow into `Y`).
//!
//! Binary structure: `C` confounds `X` and `Y`, with `P(C = 1) = 0.3`, `P(X = 1 | C) = (0.2, 0.6)`,
//! `P(Y = 1 | x, c) = 0.1, 0.4, 0.3, 0.8` for `(x, c) = (0,0), (0,1), (1,0), (1,1)`. By the
//! truncated factorisation `P(Y = 1 | do(X = 1)) = 0.7 * 0.3 + 0.3 * 0.8 = 0.45` and
//! `P(Y = 1 | do(X = 0)) = 0.7 * 0.1 + 0.3 * 0.4 = 0.19`, while the observational
//! `P(Y = 1 | X = 1) = 0.186 / 0.32 = 0.58125` differs (conditioning is not intervening).
//!
//! The reference values are computed by `numpy` 2.1.3 and `scipy` 1.14.1
//! (`assurance/verification/conformance/composition/provider_composition/reference.py`, locked
//! beside it); the binary values are exact rational sums.
//!
//! Tolerances. A statistic of 20 000 independent rows is compared within six standard errors:
//! `sqrt(v / n)` for a mean, `sqrt((v_ii v_jj + v_ij^2) / (n - 1))` for a sample covariance,
//! `sqrt(p (1 - p) / n)` for a probability, each stored by the oracle. Under normality a
//! statistic leaves its band with probability `2 (1 - Phi(6)) = 2.0e-9`; fewer than sixty are
//! asserted, so the test fails by chance with probability below `1.2e-7`. Verifying a law is also a
//! sampled test (five standard errors per probe, `5.7e-7` per probe); the seeds are fixed.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::analysis::mechanism_composition::{
    PreparedProviderComposition, ProviderCompositionRequest, ProviderLawInput, ProviderLawOperation,
};
use antecedent::{
    DependenceInput, DisturbanceCoupling, LawExecutor, MechanismInput, MechanismSource, ProbePlan,
    ProviderFailure, ProviderLawDeclaration, StudyBuilder, VerifiedProviderLaw,
    verify_provider_law,
};
use antecedent_contract::interface_contract::SupportDomain;
use antecedent_contract::{
    DistributionMeaning, ExternalCapability as C, LawProviderContract, MechanismDeclaration,
    MechanismOriginKind, ProviderObjectIdentity, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_kernels::special::norm_inv;
use antecedent_model::compose::Domain;
use serde_json::Value;

/// The reference values.
const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assurance/verification/conformance/composition/provider_composition/expected.json"
));

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the provider composition oracle parses")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("the oracle value is a number")
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn unit(seed: u64) -> f64 {
    ((seed >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
}

/// `child | parent ~ Normal(intercept + slope * parent, sigma^2)`, with a mean and draws.
struct LinearNormal {
    intercept: f64,
    slope: f64,
    sigma: f64,
}

impl LawExecutor for LinearNormal {
    fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
        for (slot, &x) in output.iter_mut().zip(parents[0]) {
            *slot = self.intercept + self.slope * x;
        }
        Ok(())
    }

    fn sample(
        &self,
        parents: &[&[f64]],
        seeds: &[u64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for ((slot, &x), &seed) in output.iter_mut().zip(parents[0]).zip(seeds) {
            *slot = self.intercept + self.slope * x + self.sigma * norm_inv(unit(seed));
        }
        Ok(())
    }
}

/// A binary child whose probability of one is a function of its binary parents' values.
struct Table {
    probability: fn(&[f64]) -> f64,
}

impl Table {
    fn at(&self, parents: &[&[f64]], row: usize) -> f64 {
        let values: Vec<f64> = parents.iter().map(|column| column[row]).collect();
        (self.probability)(&values)
    }
}

impl LawExecutor for Table {
    fn mean(&self, parents: &[&[f64]], output: &mut [f64]) -> Result<(), ProviderFailure> {
        for (row, slot) in output.iter_mut().enumerate() {
            *slot = self.at(parents, row);
        }
        Ok(())
    }

    fn sample(
        &self,
        parents: &[&[f64]],
        seeds: &[u64],
        output: &mut [f64],
    ) -> Result<(), ProviderFailure> {
        for (row, slot) in output.iter_mut().enumerate() {
            *slot = f64::from(unit(seeds[row]) > 1.0 - self.at(parents, row));
        }
        Ok(())
    }
}

fn quantity(variable: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: if variable == "Y" || variable == "Z" {
            QuantityRole::Outcome
        } else {
            QuantityRole::Treatment
        },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn declaration(output: &str, parents: &[&str], domain: SupportDomain) -> ProviderLawDeclaration {
    ProviderLawDeclaration {
        contract: LawProviderContract {
            identity: ProviderObjectIdentity {
                provider_id: "provider".into(),
                object_id: format!("law of {output}"),
                version_id: "v1".into(),
                snapshot_id: "snapshot".into(),
                request_id: "request".into(),
            },
            quantities: vec![quantity(output)],
            meaning: DistributionMeaning::InterventionalPredictive,
            capabilities: vec![C::Sample, C::Mean],
        },
        parents: parents.iter().map(|p| (*p).to_owned()).collect(),
        parent_domains: parents.iter().map(|_| domain.clone()).collect(),
        output_support: domain,
        integer_valued: false,
        atoms: Vec::new(),
        coupling: DisturbanceCoupling::None,
        residual_reference: None,
        closed_form_digest: None,
        invariance: Vec::new(),
    }
}

fn verified(
    output: &str,
    parents: &[&str],
    domain: SupportDomain,
    executor: impl LawExecutor + 'static,
    seed: u64,
) -> ProviderLawInput {
    let declared = declaration(output, parents, domain);
    let law: VerifiedProviderLaw = verify_provider_law(
        &declared,
        Arc::new(executor),
        &ProbePlan::new(5, 2048, seed).with_probe_range(-2.0, 2.0),
        &ExecutionContext::for_tests(3),
    )
    .expect("the supplied law is coherent with its declaration");
    ProviderLawInput::for_law(
        MechanismDeclaration {
            output: quantity(output),
            parents: parents.iter().map(|p| quantity(p)).collect(),
            conditioning_variable_ids: parents.iter().map(|p| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::ExternalBinding,
            artifact_id: "overwritten".into(),
            evidence_id: "overwritten".into(),
            latent_causes: Vec::new(),
        },
        law,
    )
}

fn prepare(
    mechanisms: Vec<MechanismInput>,
    provider_laws: Vec<ProviderLawInput>,
    edges: &[(&str, &str)],
) -> PreparedProviderComposition {
    StudyBuilder::provider_composition(
        &ProviderCompositionRequest {
            target_population_id: "pop".into(),
            target_regime_id: "observational".into(),
            mechanisms,
            provider_laws,
            edges: edges.iter().map(|(a, b)| ((*a).to_owned(), (*b).to_owned())).collect(),
            admissions: Vec::new(),
            dependence: DependenceInput::Unknown,
            admit_declared_mechanisms: true,
        },
        &ctx(),
    )
    .expect("the composition prepares")
}

fn declared_root(intercept: f64, sigma: f64) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity("X"),
            parents: Vec::new(),
            conditioning_variable_ids: Vec::new(),
            origin: MechanismOriginKind::Declared,
            artifact_id: "fit:X".into(),
            evidence_id: "data:X".into(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::DeclaredLinear { intercept, sigma, coefficients: Vec::new() },
        output_support: Domain::Real,
        parent_domains: Vec::new(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

fn column<'a>(
    sample: &'a antecedent::analysis::mechanism_composition::ProviderComposedSample,
    name: &str,
) -> &'a [f64] {
    let index = sample.table.variables.iter().position(|v| v == name).expect("variable");
    &sample.table.columns[index]
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn covariance(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a), mean(b));
    a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum::<f64>() / (a.len() - 1) as f64
}

/// A chain of three supplied normal laws composes to the joint normal law of the closed form:
/// the sample means and covariances of the composed draws, observationally and under
/// `do(X = 2)` and `do(Y = 1)`, lie within six standard errors of the hand-derived moments, the
/// Monte Carlo interventional mean and its reported standard error agree with them, and the
/// declared conditional means chain exactly.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_chain_of_supplied_normal_laws_composes_to_the_closed_form_joint_normal() {
    antecedent::evidence_unit!("capability", "structural.provider_composition");
    let oracle = oracle();
    let rows = usize::try_from(oracle["rows"].as_u64().expect("rows")).expect("a row count");
    let y = verified(
        "Y",
        &["X"],
        SupportDomain::Real,
        LinearNormal { intercept: 0.5, slope: 2.0, sigma: 0.5 },
        17,
    );
    let z = verified(
        "Z",
        &["Y"],
        SupportDomain::Real,
        LinearNormal { intercept: -1.0, slope: 0.5, sigma: 0.3 },
        19,
    );
    let composition = prepare(vec![declared_root(1.0, 2.0)], vec![y, z], &[("X", "Y"), ("Y", "Z")]);
    assert_eq!(composition.variables(), ["X", "Y", "Z"]);
    let names = ["X", "Y", "Z"];

    for (case_name, case) in oracle["chain"]["cases"].as_object().expect("cases") {
        let interventions: Vec<(String, f64)> = case["interventions"]
            .as_array()
            .expect("interventions")
            .iter()
            .map(|row| {
                (row["variable"].as_str().expect("variable").to_owned(), number(&row["value"]))
            })
            .collect();
        let set: Vec<(&str, f64)> = interventions.iter().map(|(v, x)| (v.as_str(), *x)).collect();
        let sample = composition.sample_in(&set, rows, &ctx()).expect("composed draws");
        for (i, a) in names.iter().enumerate() {
            let expected = number(&case["mean"][i]);
            let band = number(&case["mean_tolerance"][i]).max(1e-9);
            let observed = mean(column(&sample, a));
            assert!(
                (observed - expected).abs() <= band,
                "{case_name}: mean of {a}: {observed} vs {expected} (band {band})"
            );
            for (j, b) in names.iter().enumerate() {
                let expected = number(&case["covariance"][i][j]);
                let band = number(&case["covariance_tolerance"][i][j]).max(1e-9);
                let observed = covariance(column(&sample, a), column(&sample, b));
                assert!(
                    (observed - expected).abs() <= band,
                    "{case_name}: covariance of {a} and {b}: {observed} vs {expected} (band {band})"
                );
            }
        }

        // The Monte Carlo interventional mean of Z, with its standard error.
        let estimate = composition.interventional_mean_in("Z", &set, rows, &ctx()).expect("mean");
        assert_eq!(estimate.draws, rows);
        let expected = number(&case["mean"][2]);
        let band = number(&case["mean_tolerance"][2]).max(1e-9);
        assert!(
            (estimate.mean - expected).abs() <= band,
            "{case_name}: interventional mean of Z: {} vs {expected}",
            estimate.mean
        );
        // The standard error is sd / sqrt(n); the sample standard deviation has relative error
        // of about 1 / sqrt(2 n), and six of those bound it.
        let truth = (number(&case["covariance"][2][2]) / rows as f64).sqrt();
        let relative = 6.0 / (2.0 * (rows as f64 - 1.0)).sqrt();
        assert!(
            (estimate.standard_error - truth).abs() <= relative * truth + 1e-12,
            "{case_name}: standard error {} vs {truth}",
            estimate.standard_error
        );
    }

    // The declared conditional means evaluate exactly at stated parents and chain by hand:
    // E[Y | x = 2] = 0.5 + 2 * 2 = 4.5 and E[Z | y = 4.5] = -1 + 0.5 * 4.5 = 1.25.
    let chained = &oracle["chain"]["declared_conditional_means"];
    let y_mean = composition
        .conditional_in("Y", ProviderLawOperation::Mean, &[("X", 2.0)], &[], &ctx())
        .expect("the declared mean");
    assert!((y_mean[0] - number(&chained["y_given_x_2"])).abs() <= 1e-15);
    let z_mean = composition
        .conditional_in("Z", ProviderLawOperation::Mean, &[("Y", y_mean[0])], &[], &ctx())
        .expect("the declared mean");
    assert!((z_mean[0] - number(&chained["z_given_y_4_5"])).abs() <= 1e-15);
}

fn p_c(_parents: &[f64]) -> f64 {
    0.3
}

fn p_x(parents: &[f64]) -> f64 {
    if parents[0] > 0.5 { 0.6 } else { 0.2 }
}

fn p_y(parents: &[f64]) -> f64 {
    // The parents are (X, C) in the declared order.
    match (parents[0] > 0.5, parents[1] > 0.5) {
        (false, false) => 0.1,
        (false, true) => 0.4,
        (true, false) => 0.3,
        (true, true) => 0.8,
    }
}

/// A binary structure with a confounder composes by the truncated factorisation: the draws under
/// `do(X = x)` follow the adjustment formula `sum_c P(c) P(Y = 1 | x, c)`, the observational
/// draws follow the factorised joint, and conditioning on `X = 1` in the observational draws does
/// not reproduce the interventional probability.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_confounded_binary_structure_composes_to_the_truncated_factorisation() {
    antecedent::evidence_unit!("capability", "structural.provider_composition");
    let oracle = oracle();
    let discrete = &oracle["discrete"];
    let rows = usize::try_from(discrete["rows"].as_u64().expect("rows")).expect("a row count");
    let binary = SupportDomain::Binary;
    let laws = vec![
        verified("C", &[], binary.clone(), Table { probability: p_c }, 3),
        verified("X", &["C"], binary.clone(), Table { probability: p_x }, 5),
        verified("Y", &["X", "C"], binary, Table { probability: p_y }, 7),
    ];
    let composition = prepare(Vec::new(), laws, &[("C", "X"), ("C", "Y"), ("X", "Y")]);

    let do_one = composition.interventional_mean_in("Y", &[("X", 1.0)], rows, &ctx()).unwrap();
    let do_zero = composition.interventional_mean_in("Y", &[("X", 0.0)], rows, &ctx()).unwrap();
    let truth_one = number(&discrete["interventional_p_y_do_x1"]);
    let truth_zero = number(&discrete["interventional_p_y_do_x0"]);
    assert!(
        (do_one.mean - truth_one).abs() <= number(&discrete["tolerance_p_y_do_x1"]),
        "P(Y = 1 | do(X = 1)): {} vs {truth_one}",
        do_one.mean
    );
    assert!(
        (do_zero.mean - truth_zero).abs() <= number(&discrete["tolerance_p_y_do_x0"]),
        "P(Y = 1 | do(X = 0)): {} vs {truth_zero}",
        do_zero.mean
    );

    let observed = composition.sample_in(&[], rows, &ctx()).unwrap();
    let y = column(&observed, "Y");
    let x = column(&observed, "X");
    assert!(
        (mean(y) - number(&discrete["observational_p_y"])).abs()
            <= number(&discrete["tolerance_p_y"]),
        "P(Y = 1): {}",
        mean(y)
    );
    assert!(
        (mean(x) - number(&discrete["observational_p_x"])).abs()
            <= number(&discrete["tolerance_p_x"]),
        "P(X = 1): {}",
        mean(x)
    );
    // Conditioning on X = 1 among the observational rows: 0.58125, six standard errors of the
    // conditioning subsample, and well away from the interventional 0.45.
    let selected: Vec<f64> = y.iter().zip(x).filter(|(_, x)| **x > 0.5).map(|(y, _)| *y).collect();
    let p = number(&discrete["observational_p_y_given_x1"]);
    let band = 6.0 * (p * (1.0 - p) / selected.len() as f64).sqrt();
    assert!(
        (mean(&selected) - p).abs() <= band,
        "P(Y = 1 | X = 1): {} vs {p} (band {band})",
        mean(&selected)
    );
    assert!(mean(&selected) - do_one.mean > 0.05, "conditioning is not intervening");

    // The declared conditional probabilities evaluate exactly: P(Y = 1 | x = 1, c = 0) = 0.3.
    let exact = composition
        .conditional_in("Y", ProviderLawOperation::Mean, &[("X", 1.0), ("C", 0.0)], &[], &ctx())
        .unwrap();
    assert!((exact[0] - 0.3).abs() <= 1e-15);
}
