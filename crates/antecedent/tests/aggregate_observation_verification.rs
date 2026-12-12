//! Verification of the conditional law an observation of linear aggregates publishes.
//!
//! The scientific claim: for a declared linear-Gaussian model with joint law `N(mu, Sigma)` and
//! evidence `y = A x + noise`, `noise ~ N(0, R)`, where each row of `A` is a declared linear
//! aggregate of the variables, the published conditional law of the variables is Gaussian with
//!
//! ```text
//! mean        mu + Sigma A' (A Sigma A' + R)^-1 (y - A mu)
//! covariance  Sigma - Sigma A' (A Sigma A' + R)^-1 A Sigma
//! ```
//!
//! and the log density of the evidence it reports is that of the aggregate's own law,
//! `log N(y; A mu, A Sigma A' + R)` (Anderson, An Introduction to Multivariate Statistical
//! Analysis, 3rd ed., 2003: linear combinations and conditional distributions of a multivariate
//! normal vector). The law of the aggregate is the linear map of the declared law: mean `a'mu`
//! and variance `a'Sigma a`.
//!
//! The reference values are computed by `numpy` 2.1.3 and `scipy` 1.14.1
//! (`assurance/verification/conformance/composition/aggregate_observation/reference.py`, locked
//! beside it) on a correlated three-variable chain whose moments are derived by hand in that
//! script's docstring and asserted against numpy there. The hand-worked case below uses the same
//! derivation. Interval evidence applied to draws is an empirical statement and is not covered.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::observation_query::{
    AggregateEvidence, AggregateObservationRequest, ContinuousAggregate, ObservationClaim,
};
use antecedent::{
    DependenceInput, MechanismCompositionRequest, MechanismInput, MechanismSource,
    PreparedMechanismComposition, StudyBuilder,
};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_model::compose::Domain;
use antecedent_stats::result_law::ResultLaw;
use serde_json::Value;

/// The reference values and the declaration of the model they were computed for.
const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../assurance/verification/conformance/composition/aggregate_observation/expected.json"
));

fn oracle() -> Value {
    serde_json::from_str(ORACLE).expect("the aggregate observation oracle parses")
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("the oracle value is a number")
}

fn text(value: &Value) -> &str {
    value.as_str().expect("the oracle value is a string")
}

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn quantity(variable: &str, outcome: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: format!("label of {variable}"),
        role: if variable == outcome { QuantityRole::Outcome } else { QuantityRole::Covariate },
        units: "u".into(),
        population_id: "pop".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

/// The declared chain of the oracle.
fn model(oracle: &Value) -> PreparedMechanismComposition {
    let outcome = text(&oracle["model"]["outcome"]);
    let mut mechanisms = Vec::new();
    let mut edges = Vec::new();
    for row in oracle["model"]["mechanisms"].as_array().expect("mechanisms") {
        let variable = text(&row["variable"]);
        let parents: Vec<(String, f64)> = row["parents"]
            .as_array()
            .expect("parents")
            .iter()
            .map(|p| (text(&p["variable"]).to_owned(), number(&p["coefficient"])))
            .collect();
        for (parent, _) in &parents {
            edges.push((parent.clone(), variable.to_owned()));
        }
        mechanisms.push(MechanismInput {
            declaration: MechanismDeclaration {
                output: quantity(variable, outcome),
                parents: parents.iter().map(|(p, _)| quantity(p, outcome)).collect(),
                conditioning_variable_ids: parents.iter().map(|(p, _)| p.clone()).collect(),
                origin: MechanismOriginKind::Declared,
                artifact_id: format!("declared:{variable}"),
                evidence_id: format!("assumed:{variable}"),
                latent_causes: Vec::new(),
            },
            source: MechanismSource::DeclaredLinear {
                intercept: number(&row["intercept"]),
                sigma: number(&row["sigma"]),
                coefficients: parents.clone(),
            },
            output_support: Domain::Real,
            parent_domains: parents.iter().map(|(p, _)| (p.clone(), Domain::Real)).collect(),
            uncertainty: None,
            latent_loadings: Vec::new(),
        });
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
    .expect("the declared chain composes")
}

fn aggregate(oracle: &Value, name: &str) -> ContinuousAggregate {
    ContinuousAggregate {
        name: name.to_owned(),
        terms: oracle["aggregates"][name]
            .as_array()
            .expect("terms")
            .iter()
            .map(|t| (text(&t["variable"]).to_owned(), number(&t["weight"])))
            .collect(),
    }
}

fn claim_of(
    prepared: &PreparedMechanismComposition,
    outcome: &str,
    evidence: Vec<AggregateEvidence>,
) -> ObservationClaim {
    prepared
        .observe_aggregates(
            &AggregateObservationRequest {
                outcome: outcome.into(),
                interventions: Vec::new(),
                observed: Vec::new(),
                aggregates: evidence,
                sampling: None,
            },
            &ctx(),
        )
        .expect("the aggregate evidence conditions the declared law")
}

/// The published Gaussian law: variable names, mean and row-major covariance.
fn gaussian_of(claim: &ObservationClaim) -> (Vec<String>, Vec<f64>, Vec<f64>) {
    let law = claim.conditional_law().expect("a conditional law");
    let ResultLaw::Gaussian(gaussian) = law.law() else {
        panic!("exact aggregate values give a Gaussian law")
    };
    (law.variables().to_vec(), gaussian.mean().to_vec(), gaussian.covariance().to_vec())
}

/// Conditioning the declared law on aggregate values reproduces the Gaussian conditioning
/// formula and the density of the evidence under the aggregate's own law, for one exact
/// aggregate and for one noisy plus one exact aggregate of a correlated model.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn aggregate_values_condition_the_joint_law_to_the_gaussian_formula() {
    antecedent::evidence_unit!("capability", "structural.aggregate_observation");
    let oracle = oracle();
    let tolerance = number(&oracle["tolerance"]["absolute"]);
    let prepared = model(&oracle);
    let outcome = text(&oracle["model"]["outcome"]);
    let reference_names: Vec<&str> =
        oracle["model"]["variables"].as_array().expect("variables").iter().map(text).collect();
    let n = reference_names.len();

    for (case_name, case) in oracle["cases"].as_object().expect("cases") {
        let evidence: Vec<AggregateEvidence> = case["evidence"]
            .as_array()
            .expect("evidence")
            .iter()
            .map(|row| AggregateEvidence::Value {
                aggregate: aggregate(&oracle, text(&row["aggregate"])),
                value: number(&row["value"]),
                noise_variance: row["noise_variance"].as_f64(),
            })
            .collect();
        let claim = claim_of(&prepared, outcome, evidence);
        let (names, mean, covariance) = gaussian_of(&claim);
        assert_eq!(names.len(), n, "{case_name}");
        // The law's coordinates follow its own variable order; the oracle's follow the model's.
        for (i, name) in reference_names.iter().enumerate() {
            let at = names.iter().position(|v| v == name).expect("variable");
            let expected_mean = number(&case["conditional_mean"][i]);
            assert!(
                (mean[at] - expected_mean).abs() <= tolerance,
                "{case_name}: mean of {name}: {} vs {expected_mean}",
                mean[at]
            );
            for (j, other) in reference_names.iter().enumerate() {
                let to = names.iter().position(|v| v == other).expect("variable");
                let expected = number(&case["conditional_covariance"][i][j]);
                assert!(
                    (covariance[at * n + to] - expected).abs() <= tolerance,
                    "{case_name}: covariance of {name} and {other}: {} vs {expected}",
                    covariance[at * n + to]
                );
            }
        }

        // The claim's own accessors read the outcome's moments and the evidence density.
        let (outcome_mean, outcome_variance, log_density) =
            claim.gaussian_conditional().expect("a Gaussian conditional");
        let at = reference_names.iter().position(|v| *v == outcome).expect("outcome");
        assert!((outcome_mean - number(&case["conditional_mean"][at])).abs() <= tolerance);
        assert!(
            (outcome_variance - number(&case["conditional_covariance"][at][at])).abs() <= tolerance
        );
        let log_density = log_density.expect("exact values report the evidence density");
        assert!(
            (log_density - number(&case["log_evidence_density"])).abs() <= tolerance,
            "{case_name}: log density {log_density} vs {}",
            number(&case["log_evidence_density"])
        );
    }
}

/// The hand-worked case of the reference script: for `S1 = a + b + c` with
/// `E S1 = 1.28` and `Var S1 = 4.3`, an exact value `S1 = 3` has residual 1.72; the covariance of
/// `S1` with `(a, b, c)` is the row sums of Sigma, `(1.98, 1.8, 0.52)`, so the conditional mean is
/// `mu + (1.98, 1.8, 0.52) * 1.72 / 4.3 = (1.792, 2.02, -0.812)`, the conditional variance of `c`
/// is `0.34 - 0.52^2 / 4.3`, and the evidence density is `-0.5 (ln 2 pi + ln 4.3 + 1.72^2 / 4.3)`.
/// Evidence equal to the aggregate's own mean leaves the mean at `mu` and the covariance at the
/// same value: the variance reduction does not depend on the observed value.
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_single_exact_aggregate_is_the_schur_complement_worked_by_hand() {
    antecedent::evidence_unit!("capability", "structural.aggregate_observation");
    let oracle = oracle();
    let prepared = model(&oracle);
    let outcome = text(&oracle["model"]["outcome"]);
    let sum = |value: f64| AggregateEvidence::Value {
        aggregate: aggregate(&oracle, "S1"),
        value,
        noise_variance: None,
    };
    let tolerance = 1e-12;

    let at_three = claim_of(&prepared, outcome, vec![sum(3.0)]);
    let (names, mean, covariance) = gaussian_of(&at_three);
    let position = |name: &str| names.iter().position(|v| v == name).expect("variable");
    let (a, b, c) = (position("a"), position("b"), position("c"));
    for (index, expected) in [(a, 1.792), (b, 2.02), (c, -0.812)] {
        assert!((mean[index] - expected).abs() <= tolerance, "{} vs {expected}", mean[index]);
    }
    let variance_of_c = 0.34 - 0.52_f64 * 0.52 / 4.3;
    assert!((covariance[c * 3 + c] - variance_of_c).abs() <= tolerance);
    let (_, _, log_density) = at_three.gaussian_conditional().expect("moments");
    let hand = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 4.3_f64.ln() + 1.72 * 1.72 / 4.3);
    assert!((log_density.expect("density") - hand).abs() <= tolerance);

    let at_mean = claim_of(&prepared, outcome, vec![sum(1.28)]);
    let (names, mean, covariance) = gaussian_of(&at_mean);
    let position = |name: &str| names.iter().position(|v| v == name).expect("variable");
    for (variable, expected) in [("a", 1.0), ("b", 1.3), ("c", -1.02)] {
        assert!((mean[position(variable)] - expected).abs() <= tolerance);
    }
    let c = position("c");
    assert!((covariance[c * 3 + c] - variance_of_c).abs() <= tolerance);
    let (_, _, log_density) = at_mean.gaussian_conditional().expect("moments");
    let hand = -0.5 * ((2.0 * std::f64::consts::PI).ln() + 4.3_f64.ln());
    assert!((log_density.expect("density") - hand).abs() <= tolerance);
}
