//! Hand-computed oracles for the partial pooling of a mechanism and its contextual
//! specializations: each pooled scalar against the normal-normal posterior written out from its
//! formula, the between-context variance against its closed forms, the log-ratio pooling of a
//! finite table against its delta-method arithmetic, the replay of the sealed artifact, and the
//! refusals of the admission gate.
//!
//! The model of one scalar `theta` across contexts `u`: the context's estimate `y_u` has variance
//! `v_u`, and `theta_u ~ N(mu, tau^2)`. At a fixed `tau^2` the posterior of `theta_u` is exact:
//! `B_u = tau^2 / (tau^2 + v_u)`, `mu = sum w y / sum w` with `w = 1 / (v + tau^2)`, the posterior
//! mean `B y + (1 - B) mu` and the posterior variance `B v + (1 - B)^2 / sum w`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::mechanism_revision::{
    ConsumedRevisionPayload, consume_mechanism_revision_artifact,
};
use antecedent::{
    DependenceInput, EvidenceLedgerSession, MechanismCompositionRequest, MechanismInput,
    MechanismPoolingRequest, MechanismRevisionSession, MechanismSource, PoolingMemberSpec,
    RevisionOptions, SourceRevision, StudyBuilder,
};
use antecedent_contract::evidence_ledger::{
    ObservationId, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_contract::mechanism_revision::{MechanismVersionId, RevisionContext};
use antecedent_contract::{
    MechanismDeclaration, MechanismOriginKind, QuantityRole, ScientificQuantity,
};
use antecedent_core::ExecutionContext;
use antecedent_core::reason_details::mechanism_revision as reason;
use antecedent_io_core::mechanism_revision_artifact::{
    MechanismRevisionArtifactWire, PooledFormWire, RevisionPayloadWire,
};
use antecedent_model::compose::pooling::{
    ContinuityHandling, Exchangeability, PooledMechanism, PoolingTarget, TauTreatment,
};
use antecedent_model::compose::{
    Domain, MechanismForm, MechanismUncertainty, ParameterTerm, TabularRow, UncertaintyMeaning,
};

const TOL: f64 = 1e-9;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

fn near(a: f64, b: f64) {
    assert!((a - b).abs() <= TOL, "{a} vs {b}");
}

fn quantity(variable: &str, population: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: if variable == "X" { QuantityRole::Treatment } else { QuantityRole::Outcome },
        units: "u".into(),
        population_id: population.into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "realization".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    }
}

fn diagonal(parameters: &[(ParameterTerm, f64)]) -> MechanismUncertainty {
    let k = parameters.len();
    let mut covariance = vec![0.0; k * k];
    for (i, (_, variance)) in parameters.iter().enumerate() {
        covariance[i * k + i] = *variance;
    }
    MechanismUncertainty {
        meaning: UncertaintyMeaning::SamplingDistribution,
        parameters: parameters.iter().map(|(term, _)| term.clone()).collect(),
        covariance,
    }
}

/// A fitted linear-Gaussian mechanism.
fn linear(
    variable: &str,
    population: &str,
    intercept: f64,
    sigma: f64,
    parents: &[(&str, f64)],
    artifact: &str,
    evidence: SourceId,
    uncertainty: Option<MechanismUncertainty>,
) -> MechanismInput {
    MechanismInput {
        declaration: MechanismDeclaration {
            output: quantity(variable, population),
            parents: parents.iter().map(|(p, _)| quantity(p, population)).collect(),
            conditioning_variable_ids: parents.iter().map(|(p, _)| (*p).to_owned()).collect(),
            origin: MechanismOriginKind::Fitted,
            artifact_id: artifact.into(),
            evidence_id: evidence.to_hex(),
            latent_causes: Vec::new(),
        },
        source: MechanismSource::FittedLinear {
            intercept,
            sigma,
            coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
        },
        output_support: Domain::Real,
        parent_domains: parents.iter().map(|(p, _)| ((*p).to_owned(), Domain::Real)).collect(),
        uncertainty,
        latent_loadings: Vec::new(),
    }
}

fn request(mechanisms: Vec<MechanismInput>, population: &str) -> MechanismCompositionRequest {
    let mut edges = Vec::new();
    for mechanism in &mechanisms {
        for parent in &mechanism.declaration.parents {
            edges.push((
                parent.variable_id.clone(),
                mechanism.declaration.output.variable_id.clone(),
            ));
        }
    }
    MechanismCompositionRequest {
        target_population_id: population.into(),
        target_regime_id: "observational".into(),
        mechanisms,
        edges,
        admissions: Vec::new(),
        dependence: DependenceInput::IndependentByDesign {
            justification: "estimated from disjoint evidence".into(),
        },
        admit_declared_mechanisms: false,
    }
}

fn details(refusal: &antecedent::MechanismCompositionRefusal) -> Vec<&str> {
    refusal.details()
}

// ------------------------------------------------------------------------------- the ledger

struct Fixture {
    ledger: EvidenceLedgerSession,
    /// Four sources of disjoint rows: one per context, and one for the root mechanism.
    disjoint: Vec<SourceId>,
    /// Rows shared with the first two sources.
    overlap: SourceId,
    /// A source whose rows were never listed.
    undeclared: SourceId,
}

fn add(ledger: &mut EvidenceLedgerSession, label: &str, rows: std::ops::Range<u64>) -> SourceId {
    ledger
        .add_source(
            SourceDeclaration::new(label, SourceKind::ObservationSet)
                .with_observations(rows.map(|i| ObservationId::from_key("unit", &i.to_le_bytes()))),
        )
        .unwrap()
}

fn fixture() -> Fixture {
    let mut ledger = StudyBuilder::evidence_ledger();
    let disjoint: Vec<SourceId> = (0..4_u64)
        .map(|i| add(&mut ledger, &format!("context {i} rows"), i * 100..(i + 1) * 100))
        .collect();
    let overlap = add(&mut ledger, "rows shared with contexts 0 and 1", 50..150);
    let undeclared = ledger
        .add_source(SourceDeclaration::new("rows never listed", SourceKind::ObservationSet))
        .unwrap();
    Fixture { ledger, disjoint, overlap, undeclared }
}

// -------------------------------------------------------------------- linear-Gaussian contexts

/// The estimate and the variance of every parameter of one context's `Y = a + b X + N(0, s^2)`.
#[derive(Clone, Copy)]
struct Fit {
    intercept: f64,
    coefficient: f64,
    sigma: f64,
    intercept_variance: f64,
    coefficient_variance: f64,
}

fn fit(
    intercept: f64,
    coefficient: f64,
    intercept_variance: f64,
    coefficient_variance: f64,
) -> Fit {
    Fit { intercept, coefficient, sigma: 1.0, intercept_variance, coefficient_variance }
}

fn mechanism_of(population: &str, fit: &Fit, evidence: SourceId, artifact: &str) -> MechanismInput {
    linear(
        "Y",
        population,
        fit.intercept,
        fit.sigma,
        &[("X", fit.coefficient)],
        artifact,
        evidence,
        Some(diagonal(&[
            (ParameterTerm::Intercept, fit.intercept_variance),
            (ParameterTerm::Coefficient("X".into()), fit.coefficient_variance),
        ])),
    )
}

fn derive(
    session: &mut MechanismRevisionSession,
    children: Vec<(&str, MechanismInput)>,
) -> Vec<MechanismVersionId> {
    children
        .into_iter()
        .map(|(population, input)| {
            let context = RevisionContext {
                population_id: population.into(),
                regime_id: "observational".into(),
            };
            session.specialize("Y", context, input, &RevisionOptions::default()).unwrap().versions()
                [0]
        })
        .collect()
}

fn member(version: MechanismVersionId, evidence: SourceId) -> PoolingMemberSpec {
    PoolingMemberSpec {
        version,
        evidence: vec![evidence],
        row_counts: Vec::new(),
        log_sigma_standard_error: None,
    }
}

/// A session whose live `Y` is the first fit, with one specialization per further fit.
struct Contexts {
    session: MechanismRevisionSession,
    parent: MechanismVersionId,
    children: Vec<MechanismVersionId>,
}

fn contexts(fx: &Fixture, fits: &[Fit]) -> Contexts {
    let root = linear("X", "pop", 0.0, 1.0, &[], "fit:X", fx.disjoint[3], None);
    let composition = StudyBuilder::mechanism_composition(
        request(vec![root, mechanism_of("pop", &fits[0], fx.disjoint[0], "fit:Y")], "pop"),
        &ctx(),
    )
    .unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let built: Vec<(String, MechanismInput)> = fits
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, f)| {
            let population = format!("pop_{i}");
            let input = mechanism_of(&population, f, fx.disjoint[i], &format!("fit:Y:{i}"));
            (population, input)
        })
        .collect();
    let children = derive(
        &mut session,
        built.iter().map(|(population, input)| (population.as_str(), input.clone())).collect(),
    );
    Contexts { session, parent, children }
}

impl Contexts {
    fn request(
        &self,
        fx: &Fixture,
        exchangeability: Exchangeability,
        tau: TauTreatment,
    ) -> MechanismPoolingRequest {
        MechanismPoolingRequest {
            parent: member(self.parent, fx.disjoint[0]),
            children: self
                .children
                .iter()
                .enumerate()
                .map(|(i, version)| member(*version, fx.disjoint[i + 1]))
                .collect(),
            exchangeability,
            assumption_id: Some("regions_are_exchangeable".into()),
            tau,
            continuity: ContinuityHandling::Refuse,
            joint: None,
        }
    }

    fn pool(
        &self,
        fx: &Fixture,
        exchangeability: Exchangeability,
        tau: TauTreatment,
    ) -> antecedent::PooledMechanismSet {
        self.session
            .pool(&self.request(fx, exchangeability, tau), &fx.ledger, &ctx())
            .expect("independent contexts under a declared assumption pool")
    }
}

/// The normal-normal posterior of every unit at a fixed `tau^2`, from the formulas alone.
struct Shrunk {
    mu: f64,
    mu_variance: f64,
    own: Vec<f64>,
    mean: Vec<f64>,
    variance: Vec<f64>,
}

fn shrink(y: &[f64], v: &[f64], tau_squared: f64) -> Shrunk {
    let w: Vec<f64> = v.iter().map(|vi| 1.0 / (vi + tau_squared)).collect();
    let total: f64 = w.iter().sum();
    let mu = w.iter().zip(y).map(|(wi, yi)| wi * yi).sum::<f64>() / total;
    let mu_variance = 1.0 / total;
    let own: Vec<f64> = v.iter().map(|vi| tau_squared / (tau_squared + vi)).collect();
    let mean = own.iter().zip(y).map(|(b, yi)| b * yi + (1.0 - b) * mu).collect();
    let variance =
        own.iter().zip(v).map(|(b, vi)| b * vi + (1.0 - b) * (1.0 - b) * mu_variance).collect();
    Shrunk { mu, mu_variance, own, mean, variance }
}

fn parts(form: &MechanismForm) -> (f64, f64, f64) {
    let MechanismForm::LinearGaussian { intercept, sigma, coefficients } = form else {
        panic!("a linear-Gaussian mechanism");
    };
    assert_eq!(coefficients.len(), 1);
    (*intercept, *sigma, coefficients[0].1)
}

/// The posterior variances of the intercept and of the coefficient of one pooled mechanism.
fn posterior_variances(pooled: &PooledMechanism) -> (f64, f64) {
    let u = pooled.uncertainty().expect("a pooled linear-Gaussian mechanism has a posterior law");
    assert_eq!(u.meaning, UncertaintyMeaning::Posterior);
    assert_eq!(
        u.parameters,
        vec![ParameterTerm::Intercept, ParameterTerm::Coefficient("X".into())]
    );
    assert!(u.covariance[1].abs() < 1e-300 && u.covariance[2].abs() < 1e-300);
    (u.covariance[0], u.covariance[3])
}

fn every(pooled: &antecedent::PooledMechanismSet) -> Vec<&PooledMechanism> {
    std::iter::once(pooled.pooled().expect("a scalar pooling").parent())
        .chain(pooled.pooled().expect("a scalar pooling").children())
        .collect()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_fixed_tau_pools_intercept_and_coefficient_of_every_context_to_the_normal_normal_posterior() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // Parent and two contexts; the intercept and the coefficient carry different variances.
    let fits = [fit(0.2, 0.5, 0.01, 0.02), fit(0.6, 0.9, 0.04, 0.04), fit(-0.1, 0.1, 0.09, 0.01)];
    let intercepts = [0.2, 0.6, -0.1];
    let intercept_variances = [0.01, 0.04, 0.09];
    let coefficients = [0.5, 0.9, 0.1];
    let coefficient_variances = [0.02, 0.04, 0.01];
    let tau_squared = 0.04;
    let c = contexts(&fx, &fits);
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, TauTreatment::Fixed(tau_squared));

    let a = shrink(&intercepts, &intercept_variances, tau_squared);
    let b = shrink(&coefficients, &coefficient_variances, tau_squared);
    let units = every(&pooled);
    assert_eq!(units.len(), 3);
    for (u, unit) in units.iter().enumerate() {
        let (intercept, sigma, coefficient) = parts(unit.form());
        near(intercept, a.mean[u]);
        near(coefficient, b.mean[u]);
        // Without a reported standard error of ln sigma the scale stays as fitted.
        near(sigma, 1.0);
        let (intercept_variance, coefficient_variance) = posterior_variances(unit);
        near(intercept_variance, a.variance[u]);
        near(coefficient_variance, b.variance[u]);
        assert!(unit.log_sigma_standard_error().is_none());
    }

    let terms = pooled.pooled().expect("a scalar pooling").terms();
    assert_eq!(terms.len(), 2);
    assert_eq!(terms[0].target(), &PoolingTarget::Intercept);
    assert_eq!(terms[1].target(), &PoolingTarget::Coefficient("X".into()));
    for (term, expected) in terms.iter().zip([&a, &b]) {
        near(term.tau_squared(), tau_squared);
        near(term.common_mean(), expected.mu);
        near(term.common_mean_standard_error(), expected.mu_variance.sqrt());
        for u in 0..3 {
            near(term.own_weights()[u], expected.own[u]);
            near(term.posterior_standard_errors()[u], expected.variance[u].sqrt());
        }
    }
    assert_eq!(
        pooled.pooled().expect("a scalar pooling").exchangeability(),
        Exchangeability::ParentAndChildren
    );

    // The pooled numbers are those of a mechanism of a new composition, labelled fitted.
    let MechanismSource::FittedLinear { intercept, coefficients: pooled_coefficients, .. } =
        pooled.child_input(1).expect("the second context").source
    else {
        panic!("a pooled linear-Gaussian mechanism is labelled fitted");
    };
    near(intercept, a.mean[2]);
    near(pooled_coefficients[0].1, b.mean[2]);
    assert!(pooled.child_input(2).is_none());
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_own_weights_and_shrunk_values_of_two_contexts_are_the_hand_numbers() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // Coefficient: estimates (0.5, 0.9), variances (0.01, 0.04), tau^2 = 0.04, so the own
    // weights are B = 0.04 / 0.05 = 0.8 and 0.04 / 0.08 = 0.5, the precisions are 20 and 12.5,
    // and mu = (20 * 0.5 + 12.5 * 0.9) / 32.5; the pooled value is B y + (1 - B) mu.
    let c = contexts(&fx, &[fit(0.2, 0.5, 0.01, 0.01), fit(0.6, 0.9, 0.04, 0.04)]);
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, TauTreatment::Fixed(0.04));
    let mu = (20.0 * 0.5 + 12.5 * 0.9) / 32.5;
    let term = &pooled.pooled().expect("a scalar pooling").terms()[1];
    near(term.own_weights()[0], 0.8);
    near(term.own_weights()[1], 0.5);
    near(term.common_mean(), mu);
    near(term.common_mean_standard_error(), (1.0_f64 / 32.5).sqrt());
    let (_, _, parent) = parts(pooled.pooled().expect("a scalar pooling").parent().form());
    let (_, _, child) = parts(pooled.pooled().expect("a scalar pooling").children()[0].form());
    near(parent, 0.8 * 0.5 + 0.2 * mu);
    near(child, 0.5 * 0.9 + 0.5 * mu);
    // Posterior variance of the parent: B v + (1 - B)^2 / (sum w) = 0.8 * 0.01 + 0.04 / 32.5.
    let (_, parent_variance) =
        posterior_variances(pooled.pooled().expect("a scalar pooling").parent());
    near(parent_variance, 0.8 * 0.01 + 0.04 / 32.5);
    // The intercept is pooled on its own variances: the same arithmetic on (0.2, 0.6).
    let mu_intercept = (20.0 * 0.2 + 12.5 * 0.6) / 32.5;
    let (intercept, _, _) = parts(pooled.pooled().expect("a scalar pooling").parent().form());
    near(intercept, 0.8 * 0.2 + 0.2 * mu_intercept);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_dersimonian_laird_between_variance_is_the_closed_form() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // Intercepts y = (0, 1, 2), v = 0.1: Q = 10 * (1 + 0 + 1) = 20, C = 30 - 300 / 30 = 20 and
    // tau^2 = (Q - 2) / C = 0.9, so B = 0.9, mu = 1 and the pooled values are 0.1, 1, 1.9.
    // Coefficients are all 1: Q = 0, so tau^2 truncates to zero and every context takes mu.
    let c =
        contexts(&fx, &[fit(0.0, 1.0, 0.1, 0.1), fit(1.0, 1.0, 0.1, 0.1), fit(2.0, 1.0, 0.1, 0.1)]);
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, TauTreatment::DerSimonianLaird);
    let intercept_term = &pooled.pooled().expect("a scalar pooling").terms()[0];
    near(intercept_term.tau_squared(), 0.9);
    for b in intercept_term.own_weights() {
        near(*b, 0.9);
    }
    near(intercept_term.common_mean(), 1.0);
    near(intercept_term.common_mean_standard_error(), (1.0_f64 / 3.0).sqrt());
    let units = every(&pooled);
    for (unit, expected) in units.iter().zip([0.1, 1.0, 1.9]) {
        near(parts(unit.form()).0, expected);
        near(posterior_variances(unit).0, 0.9 * 0.1 + 0.01 / 3.0);
    }
    let coefficient_term = &pooled.pooled().expect("a scalar pooling").terms()[1];
    assert!(coefficient_term.tau_squared().abs() < TOL);
    assert!(coefficient_term.own_weights().iter().all(|b| b.abs() < TOL));
    for unit in &units {
        near(parts(unit.form()).2, 1.0);
        near(posterior_variances(unit).1, 1.0 / 30.0);
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_restricted_likelihood_between_variance_with_equal_variances_is_the_sample_variance_less_v() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // With equal variances v the restricted-likelihood score vanishes where v + tau^2 is the
    // sample variance s^2 (denominator n - 1), so tau^2 = max(0, s^2 - v). Intercepts
    // (0, 2, 4): s^2 = 4 and tau^2 = 3.9, B = 3.9 / 4 = 0.975, mu = 2, pooled 0.05, 2, 3.95.
    // Coefficients (1, 1.1, 0.9): s^2 = 0.01 < v = 0.1, so tau^2 = 0 and every context takes mu.
    let c =
        contexts(&fx, &[fit(0.0, 1.0, 0.1, 0.1), fit(2.0, 1.1, 0.1, 0.1), fit(4.0, 0.9, 0.1, 0.1)]);
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, TauTreatment::Reml);
    let intercept_term = &pooled.pooled().expect("a scalar pooling").terms()[0];
    assert!((intercept_term.tau_squared() - 3.9).abs() < 1e-8, "{}", intercept_term.tau_squared());
    for b in intercept_term.own_weights() {
        assert!((b - 0.975).abs() < 1e-8, "{b}");
    }
    near(intercept_term.common_mean(), 2.0);
    let units = every(&pooled);
    for (unit, expected) in units.iter().zip([0.05, 2.0, 3.95]) {
        assert!((parts(unit.form()).0 - expected).abs() < 1e-8);
    }
    let coefficient_term = &pooled.pooled().expect("a scalar pooling").terms()[1];
    assert!(coefficient_term.tau_squared().abs() < TOL);
    assert!(coefficient_term.own_weights().iter().all(|b| b.abs() < TOL));
    near(coefficient_term.common_mean(), 1.0);
    for unit in &units {
        near(parts(unit.form()).2, 1.0);
    }
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn log_sigma_is_pooled_on_the_log_scale_from_its_standard_errors() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // ln sigma = (0, ln 2) with standard errors (0.1, 0.2): variances (0.01, 0.04), tau^2 = 0.04.
    let fits = [fit(0.2, 0.5, 0.01, 0.01), Fit { sigma: 2.0, ..fit(0.6, 0.9, 0.04, 0.04) }];
    let c = contexts(&fx, &fits);
    let mut pooling = c.request(&fx, Exchangeability::ParentAndChildren, TauTreatment::Fixed(0.04));
    pooling.parent.log_sigma_standard_error = Some(0.1);
    pooling.children[0].log_sigma_standard_error = Some(0.2);
    let pooled = c.session.pool(&pooling, &fx.ledger, &ctx()).unwrap();

    let s = shrink(&[0.0, 2.0_f64.ln()], &[0.01, 0.04], 0.04);
    let units = every(&pooled);
    for (u, unit) in units.iter().enumerate() {
        near(parts(unit.form()).1, s.mean[u].exp());
        near(unit.log_sigma_standard_error().expect("pooled scale"), s.variance[u].sqrt());
    }
    let terms = pooled.pooled().expect("a scalar pooling").terms();
    assert_eq!(terms.len(), 3);
    assert_eq!(terms[2].target(), &PoolingTarget::LogSigma);
    near(terms[2].common_mean(), s.mu);
    near(terms[2].own_weights()[0], 0.8);
    near(terms[2].own_weights()[1], 0.5);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn contexts_around_the_parent_take_the_parent_as_the_prior_of_the_common_mean() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // Only the two contexts are exchangeable: with tau^2 = 0.04 each has precision 12.5 and the
    // parent (estimate m0, variance 0.01) is the prior of mu, with precision 100.
    //   intercepts (parent 1, contexts 1.2 and 0.8): mu = (100 + 15 + 10) / 125 = 1,
    //   coefficients (parent 0.5, contexts 0.9 and 0.7): mu = (50 + 11.25 + 8.75) / 125 = 0.56.
    // var(mu) = 1 / 125 = 0.008, B = 0.5, so a context's mean is 0.5 y + 0.5 mu and its variance
    // 0.5 * 0.04 + 0.25 * 0.008 = 0.022. The parent is returned as it was fitted.
    let c = contexts(
        &fx,
        &[fit(1.0, 0.5, 0.01, 0.01), fit(1.2, 0.9, 0.04, 0.04), fit(0.8, 0.7, 0.04, 0.04)],
    );
    let pooled = c.pool(&fx, Exchangeability::ChildrenAroundParent, TauTreatment::Fixed(0.04));
    assert_eq!(
        pooled.pooled().expect("a scalar pooling").exchangeability(),
        Exchangeability::ChildrenAroundParent
    );

    let (parent_intercept, _, parent_coefficient) =
        parts(pooled.pooled().expect("a scalar pooling").parent().form());
    near(parent_intercept, 1.0);
    near(parent_coefficient, 0.5);
    let (parent_intercept_variance, parent_coefficient_variance) =
        posterior_variances(pooled.pooled().expect("a scalar pooling").parent());
    near(parent_intercept_variance, 0.01);
    near(parent_coefficient_variance, 0.01);

    let children = pooled.pooled().expect("a scalar pooling").children();
    let (i0, _, c0) = parts(children[0].form());
    let (i1, _, c1) = parts(children[1].form());
    near(i0, 1.1);
    near(i1, 0.9);
    near(c0, 0.73);
    near(c1, 0.63);
    for child in children {
        let (iv, cv) = posterior_variances(child);
        near(iv, 0.022);
        near(cv, 0.022);
    }
    let terms = pooled.pooled().expect("a scalar pooling").terms();
    near(terms[0].common_mean(), 1.0);
    near(terms[1].common_mean(), 0.56);
    for term in terms {
        near(term.common_mean_standard_error(), 0.008_f64.sqrt());
        near(term.own_weights()[0], 1.0);
        near(term.own_weights()[1], 0.5);
        near(term.own_weights()[2], 0.5);
        near(term.posterior_standard_errors()[0], 0.1);
    }
}

// ------------------------------------------------------------------------------ finite tables

/// A binary table `P(Y = 1) = p_one` with no parents, declared in `population`.
fn table(population: &str, p_one: f64, artifact: &str, evidence: SourceId) -> MechanismInput {
    let levels = vec!["0".to_owned(), "1".to_owned()];
    let mut declaration = MechanismDeclaration {
        output: quantity("Y", population),
        parents: Vec::new(),
        conditioning_variable_ids: Vec::new(),
        origin: MechanismOriginKind::Declared,
        artifact_id: artifact.into(),
        evidence_id: evidence.to_hex(),
        latent_causes: Vec::new(),
    };
    declaration.output.units = "category".into();
    MechanismInput {
        declaration,
        source: MechanismSource::DeclaredTable {
            levels: levels.clone(),
            rows: vec![TabularRow {
                parent_levels: Vec::new(),
                probabilities: vec![("0".into(), 1.0 - p_one), ("1".into(), p_one)],
            }],
        },
        output_support: Domain::Levels(levels),
        parent_domains: Default::default(),
        uncertainty: None,
        latent_loadings: Vec::new(),
    }
}

/// A parent table and one context, each with the observations behind its single row.
fn tables(
    fx: &Fixture,
    parent_p_one: f64,
    child_p_one: f64,
) -> (MechanismRevisionSession, MechanismPoolingRequest) {
    let mut composition_request =
        request(vec![table("pop", parent_p_one, "fit:Y", fx.disjoint[0])], "pop");
    composition_request.admit_declared_mechanisms = true;
    let composition = StudyBuilder::mechanism_composition(composition_request, &ctx()).unwrap();
    let mut session = MechanismRevisionSession::introduce(composition).unwrap();
    let parent = session.version_of("Y").unwrap();
    let child = derive(
        &mut session,
        vec![("pop_1", table("pop_1", child_p_one, "fit:Y:1", fx.disjoint[1]))],
    )[0];
    let mut parent_spec = member(parent, fx.disjoint[0]);
    parent_spec.row_counts = vec![50.0];
    let mut child_spec = member(child, fx.disjoint[1]);
    child_spec.row_counts = vec![100.0];
    let pooling = MechanismPoolingRequest {
        parent: parent_spec,
        children: vec![child_spec],
        exchangeability: Exchangeability::ParentAndChildren,
        assumption_id: Some("regions_are_exchangeable".into()),
        tau: TauTreatment::Fixed(0.0),
        continuity: ContinuityHandling::Refuse,
        joint: None,
    };
    (session, pooling)
}

fn probabilities(pooled: &PooledMechanism) -> Vec<f64> {
    let MechanismForm::Tabular { levels, rows } = pooled.form() else {
        panic!("a tabular mechanism");
    };
    assert_eq!(levels, &["0".to_owned(), "1".to_owned()]);
    assert_eq!(rows.len(), 1);
    rows[0].probabilities.iter().map(|(_, p)| *p).collect()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn finite_rows_pool_on_the_log_ratio_scale_with_half_count_continuity() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    // The parent row has P(1) = 0 from 50 observations, which has no finite log-ratio.
    let (session, mut pooling) = tables(&fx, 0.0, 0.4);
    let refusal = session.pool(&pooling, &fx.ledger, &ctx()).expect_err("a boundary row");
    assert!(details(&refusal).contains(&reason::POOLING_INPUTS_INVALID));

    // Half a count in each of the two cells: p = (n p + 1/2) / (n + 1) with n = 50, so the
    // parent row is (50.5 / 51, 0.5 / 51) with an effective count of 51. The log-ratio of level
    // "0" against the last level "1" is ln(p0 / p1), with delta-method variance
    // 1 / (n p0) + 1 / (n p1). With tau^2 = 0 the pooled log-ratio is the precision-weighted mean.
    pooling.continuity = ContinuityHandling::HalfCount;
    let pooled = session.pool(&pooling, &fx.ledger, &ctx()).unwrap();
    let (p0_parent, p1_parent) = (50.5_f64 / 51.0, 0.5_f64 / 51.0);
    let eta = [(p0_parent / p1_parent).ln(), (0.6_f64 / 0.4).ln()];
    let variance = [
        1.0 / (51.0 * p0_parent) + 1.0 / (51.0 * p1_parent),
        1.0 / (100.0 * 0.6) + 1.0 / (100.0 * 0.4),
    ];
    let weights = [1.0 / variance[0], 1.0 / variance[1]];
    let total = weights[0] + weights[1];
    let mu = (weights[0] * eta[0] + weights[1] * eta[1]) / total;
    let p0 = 1.0 / (1.0 + (-mu).exp());
    let p1 = 1.0 - p0;
    let se_eta = (1.0 / total).sqrt();
    for unit in every(&pooled) {
        let p = probabilities(unit);
        near(p[0], p0);
        near(p[1], p1);
        // Each cell's standard error is p0 p1 se(eta) by the delta method.
        let se = unit.probability_standard_errors();
        assert_eq!(se.len(), 2);
        near(se[0], p0 * p1 * se_eta);
        near(se[1], p0 * p1 * se_eta);
    }
    let terms = pooled.pooled().expect("a scalar pooling").terms();
    assert_eq!(terms.len(), 1);
    assert_eq!(
        terms[0].target(),
        &PoolingTarget::LogRatio { parent_levels: Vec::new(), level: "0".into() }
    );
    near(terms[0].common_mean(), mu);
    near(terms[0].common_mean_standard_error(), se_eta);
    assert!(terms[0].own_weights().iter().all(|b| b.abs() < TOL));
    // The cell probabilities of a pooled row sum to one.
    near(
        probabilities(pooled.pooled().expect("a scalar pooling").parent()).iter().sum::<f64>(),
        1.0,
    );
}

// ----------------------------------------------------------------------------------- replay

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_sealed_pooling_replays_to_the_same_bits_and_a_tampered_artifact_is_refused() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    let c =
        contexts(&fx, &[fit(0.0, 1.0, 0.1, 0.1), fit(2.0, 1.1, 0.1, 0.1), fit(4.0, 0.9, 0.1, 0.1)]);
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, TauTreatment::Reml);
    let export = pooled.export(&ctx()).unwrap();
    let consumed = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
    )
    .unwrap();
    assert_eq!(consumed.premises_digest, export.premises_digest);
    let ConsumedRevisionPayload::Pooling { result } = consumed.payload else {
        panic!("a pooling payload");
    };
    // The replayed pooled values are the bits of the live ones.
    let live = every(&pooled);
    let mut replayed = vec![&result.parent];
    replayed.extend(result.children.iter());
    assert_eq!(replayed.len(), live.len());
    for (wire, unit) in replayed.iter().zip(&live) {
        let (intercept, sigma, coefficient) = parts(unit.form());
        let PooledFormWire::LinearGaussian { intercept_bits, sigma_bits, coefficient_bits } =
            &wire.form
        else {
            panic!("a linear-Gaussian form");
        };
        assert_eq!(*intercept_bits, intercept.to_bits());
        assert_eq!(*sigma_bits, sigma.to_bits());
        assert_eq!(coefficient_bits, &vec![("X".to_owned(), coefficient.to_bits())]);
        let law = wire.uncertainty.as_ref().expect("a posterior law");
        assert_eq!(law.covariance_bits, bits(&unit.uncertainty().unwrap().covariance));
    }
    for (wire, term) in result.terms.iter().zip(pooled.pooled().expect("a scalar pooling").terms())
    {
        assert_eq!(wire.tau_squared_bits, term.tau_squared().to_bits());
        assert_eq!(wire.common_mean_bits, term.common_mean().to_bits());
        assert_eq!(
            wire.common_mean_standard_error_bits,
            term.common_mean_standard_error().to_bits()
        );
        assert_eq!(wire.own_weight_bits, bits(term.own_weights()));
        assert_eq!(wire.posterior_standard_error_bits, bits(term.posterior_standard_errors()));
    }

    // A digest the consumer holds that is not the artifact's is refused.
    let refusal = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&"0".repeat(export.premises_digest.len())),
        None,
        &ctx(),
    )
    .expect_err("another digest");
    assert!(details(&refusal).contains(&reason::ARTIFACT_PREMISES_MISMATCH));

    // A stored result that is not what the premises replay to is refused, the digest holding.
    let mut wire = MechanismRevisionArtifactWire::decode(&export.bytes).unwrap();
    let RevisionPayloadWire::Pooling { result, .. } = &mut wire.payload else {
        panic!("a pooling payload");
    };
    result.terms[0].common_mean_bits ^= 1;
    let forged = wire.export().unwrap();
    let refusal =
        consume_mechanism_revision_artifact(&forged, Some(&export.premises_digest), None, &ctx())
            .expect_err("a forged result");
    assert!(details(&refusal).contains(&reason::ARTIFACT_POOLING_MISMATCH));

    // Bytes that do not decode are refused.
    let refusal =
        consume_mechanism_revision_artifact(&export.bytes[..16], None, None, &ctx()).unwrap_err();
    assert!(details(&refusal).contains(&reason::ARTIFACT_UNREPLAYABLE));

    // The ledger is asked again: a pooled source withdrawn since the export is refused.
    let mut withdrawn = fx.ledger.clone();
    withdrawn
        .revise_source(SourceRevision::Withdraw {
            target: fx.disjoint[1],
            reason: "retracted".into(),
        })
        .unwrap();
    let refusal = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&withdrawn),
        &ctx(),
    )
    .expect_err("a withdrawn source");
    assert!(details(&refusal).contains(&reason::POOLING_SOURCE_RETIRED));
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_sealed_finite_pooling_replays_its_probabilities_bit_for_bit() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    let (session, mut pooling) = tables(&fx, 0.0, 0.4);
    pooling.continuity = ContinuityHandling::HalfCount;
    let pooled = session.pool(&pooling, &fx.ledger, &ctx()).unwrap();
    let export = pooled.export(&ctx()).unwrap();
    let consumed = consume_mechanism_revision_artifact(
        &export.bytes,
        Some(&export.premises_digest),
        Some(&fx.ledger),
        &ctx(),
    )
    .unwrap();
    let ConsumedRevisionPayload::Pooling { result } = consumed.payload else {
        panic!("a pooling payload");
    };
    let live = probabilities(pooled.pooled().expect("a scalar pooling").parent());
    let PooledFormWire::Tabular { rows, .. } = &result.parent.form else {
        panic!("a tabular form");
    };
    let stored: Vec<u64> = rows[0].1.iter().map(|(_, bits)| *bits).collect();
    assert_eq!(stored, bits(&live));
    assert_eq!(
        result.parent.probability_standard_error_bits,
        bits(pooled.pooled().expect("a scalar pooling").parent().probability_standard_errors())
    );
}

// ----------------------------------------------------------------------------------- refusals

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_admission_gate_refuses_each_unadmissible_pooling_with_its_reason() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    let fits = [fit(0.2, 0.5, 0.01, 0.01), fit(0.6, 0.9, 0.04, 0.04)];
    let mut c = contexts(&fx, &fits);
    // A context whose quantity differs from the parent's in its units, not only its population.
    let mut odd = mechanism_of("pop_odd", &fits[1], fx.disjoint[2], "fit:Y:odd");
    odd.declaration.output.units = "other".into();
    let odd_version = derive(&mut c.session, vec![("pop_odd", odd)])[0];
    let base = c.request(&fx, Exchangeability::ParentAndChildren, TauTreatment::Fixed(0.04));
    c.session.pool(&base, &fx.ledger, &ctx()).expect("the base request is admitted");

    let refused = |pooling: &MechanismPoolingRequest, ledger: &EvidenceLedgerSession| {
        c.session.pool(pooling, ledger, &ctx()).expect_err("the pooling is refused")
    };
    let has = |refusal: &antecedent::MechanismCompositionRefusal, detail: &str| {
        assert!(details(refusal).contains(&detail), "{detail} not in {:?}", details(refusal));
    };

    // Exchangeability is a declared assumption; nothing declared, or a blank name, is refused.
    let mut undeclared = base.clone();
    undeclared.assumption_id = None;
    has(&refused(&undeclared, &fx.ledger), reason::POOLING_EXCHANGEABILITY_UNDECLARED);
    let mut blank = base.clone();
    blank.assumption_id = Some("  ".into());
    has(&refused(&blank, &fx.ledger), reason::POOLING_EXCHANGEABILITY_UNDECLARED);

    // Evidence the parent and a context share would be counted twice.
    let mut shared = base.clone();
    shared.children[0].evidence = vec![fx.overlap];
    has(&refused(&shared, &fx.ledger), reason::POOLING_EVIDENCE_DOUBLE_COUNTED);

    // Evidence whose rows were never listed cannot be shown disjoint.
    let mut unknown = base.clone();
    unknown.children[0].evidence = vec![fx.undeclared];
    has(&refused(&unknown, &fx.ledger), reason::POOLING_EVIDENCE_OVERLAP_UNKNOWN);

    // A source withdrawn from the ledger no longer supports a fit.
    let mut withdrawn = fx.ledger.clone();
    withdrawn
        .revise_source(SourceRevision::Withdraw {
            target: fx.disjoint[1],
            reason: "retracted".into(),
        })
        .unwrap();
    has(&refused(&base, &withdrawn), reason::POOLING_SOURCE_RETIRED);

    // Only contexts of one quantity pool: another unit of measurement is another coordinate.
    let mut mismatch = base.clone();
    mismatch.children = vec![member(odd_version, fx.disjoint[2])];
    has(&refused(&mismatch, &fx.ledger), reason::POOLING_COORDINATE_MISMATCH);

    // Nothing to pool with, and a version listed twice.
    let mut alone = base.clone();
    alone.children.clear();
    has(&refused(&alone, &fx.ledger), reason::POOLING_NO_CHILDREN);
    let mut repeated = base.clone();
    repeated.children = vec![base.parent.clone()];
    has(&refused(&repeated, &fx.ledger), reason::POOLING_MEMBER_REPEATED);
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn numbers_that_cannot_be_pooled_are_refused_with_the_input_reason() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let fx = fixture();
    let fits = [fit(0.2, 0.5, 0.01, 0.01), fit(0.6, 0.9, 0.04, 0.04)];
    let mut c = contexts(&fx, &fits);
    // A context fitted without reported parameter variances cannot be pooled.
    let bare = linear("Y", "pop_bare", 0.6, 1.0, &[("X", 0.9)], "fit:Y:bare", fx.disjoint[2], None);
    let bare_version = derive(&mut c.session, vec![("pop_bare", bare)])[0];
    let base = c.request(&fx, Exchangeability::ParentAndChildren, TauTreatment::Fixed(0.04));
    let invalid = |pooling: &MechanismPoolingRequest| {
        let refusal = c.session.pool(pooling, &fx.ledger, &ctx()).expect_err("refused");
        assert!(details(&refusal).contains(&reason::POOLING_INPUTS_INVALID), "{refusal:?}");
    };

    let mut without_variances = base.clone();
    without_variances.children = vec![member(bare_version, fx.disjoint[2])];
    invalid(&without_variances);

    // A standard error of ln sigma for the parent alone: it is supplied for every unit or none.
    let mut partial_scale = base.clone();
    partial_scale.parent.log_sigma_standard_error = Some(0.1);
    invalid(&partial_scale);

    // One context around the parent is not enough to be exchangeable.
    let mut too_few = base.clone();
    too_few.exchangeability = Exchangeability::ChildrenAroundParent;
    invalid(&too_few);

    // A negative between-context variance is outside its domain.
    let mut negative = base;
    negative.tau = TauTreatment::Fixed(-0.1);
    invalid(&negative);
}

// -------------------------------------------------------------------------------- the fixture

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_conformance_fixture_is_the_closed_form_shrinkage_of_the_pooled_coefficients() {
    antecedent::evidence_unit!("capability", "structural.mechanism_partial_pooling");
    let shrinkage: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/composition/mechanism_revision/expected.json"
    ))
    .expect("the conformance fixture is JSON");
    let number = |key: &str| shrinkage[key].as_f64().unwrap_or_else(|| panic!("{key} is a number"));
    let (parent_estimate, parent_variance) = (number("parent_estimate"), number("parent_variance"));
    let (child_estimate, child_variance) = (number("child_estimate"), number("child_variance"));
    let tau_squared = number("tau_squared");

    let fx = fixture();
    let c = contexts(
        &fx,
        &[
            fit(0.2, parent_estimate, parent_variance, parent_variance),
            fit(0.6, child_estimate, child_variance, child_variance),
        ],
    );
    let pooled = c.pool(&fx, Exchangeability::ParentAndChildren, TauTreatment::Fixed(tau_squared));
    let term = &pooled.pooled().expect("a scalar pooling").terms()[1];
    assert_eq!(term.target(), &PoolingTarget::Coefficient("X".into()));
    let tolerance = 1e-12;
    assert!((term.own_weights()[0] - number("parent_weight")).abs() <= tolerance);
    assert!((term.own_weights()[1] - number("child_weight")).abs() <= tolerance);
    assert!((term.common_mean() - number("common_mean")).abs() <= tolerance);
    let (_, _, parent) = parts(pooled.pooled().expect("a scalar pooling").parent().form());
    let (_, _, child) = parts(pooled.pooled().expect("a scalar pooling").children()[0].form());
    assert!((parent - number("pooled_parent")).abs() <= tolerance, "{parent}");
    assert!((child - number("pooled_child")).abs() <= tolerance, "{child}");
}
