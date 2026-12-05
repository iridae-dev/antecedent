//! Fixed flagship fixtures. The three-policy variance is the covariance quadratic
//! form. The utility update is the affine shift. The prior update matches an
//! independent cost fit. The period effect is twelve treated successes and
//! eight control successes among twenty-four units.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::BayesianConfig;
use antecedent::analysis::recalc_bayesian::{
    BayesianModel, BayesianRequest, BayesianSession, PosteriorSummarySpec,
    execute_bayesian_with_receipt,
};
use antecedent::analysis::recalc_receipt::{Columns, UtilitySpec};
use antecedent::analysis::{
    FlagshipDependence, FlagshipWorkflow, MixedDecision, PeriodReplay, PriorReplay, UtilityReplay,
};
use antecedent_contract::mixed_module::{
    CutFeedback, GaussianLaw, MixedModulePolicy, SharedParameterModel,
};
use antecedent_core::{ExecutionContext, VariableId};
use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0xF1A6)
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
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
        row_count: 24,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

fn base() -> FlagshipWorkflow {
    FlagshipWorkflow::execute(&ctx(), FlagshipDependence::Independent).unwrap()
}

fn mean_of(decision: &MixedDecision) -> f64 {
    decision.joint.value("mean").unwrap()
}

fn variance_of(decision: &MixedDecision) -> f64 {
    decision.joint.value("variance").unwrap()
}

fn shared_model() -> SharedParameterModel {
    SharedParameterModel {
        margin_prior: GaussianLaw { mean: 0.5, variance: 2.0 },
        cost_prior: GaussianLaw { mean: -0.4, variance: 1.0 },
        pooling_weight: 0.4,
        margin_observation: GaussianLaw { mean: 1.3, variance: 0.25 },
        cost_observation: GaussianLaw { mean: 2.1, variance: 0.5 },
        specific_prior: GaussianLaw { mean: 0.3, variance: 1.5 },
        feedback_weight: 0.5,
    }
}

/// Posterior correlation of `theta` and the contrast `theta + phi` under feedback strength
/// `eta`, derived by hand from the `shared_model` constants rather than read from the
/// library posterior the flagship itself uses.
///
/// The log-linear pool of `N(0.5, 2)` and `N(-0.4, 1)` at weight 0.4 has precision
/// `0.4 / 2 + 0.6 / 1`. `theta` has precision `1 / v0 + 1 / 0.25 + eta / (0.5 + 1.5)`, the
/// second observation entering through its marginal over `phi`. Given `theta`, the second
/// observation `y2 = theta + phi + e2` regresses `phi` on `theta` with slope
/// `-(1 / 0.5) / q`, `q = 1 / 1.5 + 1 / 0.5`, and residual variance `1 / q`.
fn independent_theta_contrast_correlation(eta: f64) -> f64 {
    let (s1, s2, phi_variance): (f64, f64, f64) = (0.25, 0.5, 1.5);
    let v0 = 1.0 / (0.4 / 2.0 + 0.6 / 1.0);
    let theta_variance = 1.0 / (1.0 / v0 + 1.0 / s1 + eta / (s2 + phi_variance));
    let q = 1.0 / phi_variance + 1.0 / s2;
    let carried = 1.0 - (1.0 / s2) / q;
    let contrast_variance = carried * carried * theta_variance + 1.0 / q;
    carried * theta_variance / (theta_variance * contrast_variance).sqrt()
}

/// The coherent case (`eta = 1`) is the ordinary joint Gaussian posterior: invert the 2x2
/// precision of `(theta, phi)` given both observations.
fn joint_theta_contrast_correlation() -> f64 {
    let (s1, s2, phi_variance): (f64, f64, f64) = (0.25, 0.5, 1.5);
    let v0 = 1.0 / (0.4 / 2.0 + 0.6 / 1.0);
    let (ptt, ppp, ptp) = (1.0 / v0 + 1.0 / s1 + 1.0 / s2, 1.0 / phi_variance + 1.0 / s2, 1.0 / s2);
    let det = ptt * ppp - ptp * ptp;
    let (vt, vp, c) = (ppp / det, ptt / det, -ptp / det);
    (vt + c) / (vt * (vt + vp + 2.0 * c)).sqrt()
}

fn policy_dependence(model: SharedParameterModel) -> FlagshipDependence {
    FlagshipDependence::SharedParameter {
        id: "shared-theta".into(),
        model,
        margin_temporal: 0.0,
        temporal_cost: 0.0,
    }
}

fn cost_request(prior_scale: f64) -> BayesianRequest {
    let mut treatment = Vec::new();
    let mut cost = Vec::new();
    for _ in 0..16 {
        for action in [0.0, 1.0] {
            for noise in [-0.25, 0.25] {
                treatment.push(action);
                cost.push(0.5 + 1.5 * action + noise);
            }
        }
    }
    BayesianRequest {
        columns: Columns::from(vec![
            ("treatment".to_owned(), treatment),
            ("cost".to_owned(), cost),
        ]),
        edges: vec![(0, 1)],
        treatment: VariableId::from_raw(0),
        outcome: VariableId::from_raw(1),
        model: BayesianModel::Gaussian,
        inference: BayesianConfig::conjugate().n_draws(128).prior_scale(prior_scale),
        summary: PosteriorSummarySpec::default(),
        utility: UtilitySpec { benefit_per_unit: 1.0, cost: 0.0 },
    }
}

#[doc = "antecedent-measurement-group 2005 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.flagship_mixed composition.flagship_mixed.product.1 cov.flagship_policy.not_applicable.frequentist.none.l95.flagship_policy_matches_the_fixture.v2_validation_not_applicable.policy"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn flagship_policy_matches_the_fixture() {
    let decision = base().decision().unwrap().clone();
    let (margin, temporal, cost) =
        (decision.margin.variance, decision.temporal_variance, decision.cost_variance);
    let diagonal = margin + temporal + cost;
    let base_mean = mean_of(&decision);
    let joint = joint_theta_contrast_correlation();
    assert!(
        (independent_theta_contrast_correlation(1.0) - joint).abs() <= 1e-12,
        "the hand modular posterior at eta = 1 is the joint posterior"
    );
    let mean_tol = 1e-12 * base_mean.abs().max(1.0);
    let mut truth = Vec::new();
    let policies = [
        (MixedModulePolicy::coherent_joint(), 1.0),
        (
            MixedModulePolicy::declared_modular("pooled theta, margin leads", CutFeedback::Cut)
                .unwrap(),
            0.0,
        ),
        (
            MixedModulePolicy::declared_modular(
                "pooled theta, partial return",
                CutFeedback::Feedback,
            )
            .unwrap(),
            0.5,
        ),
    ];
    for (_, eta) in &policies {
        let correlation = independent_theta_contrast_correlation(*eta);
        let expected = diagonal - 2.0 * correlation * (margin * cost).sqrt();
        truth.push((expected, 1e-9 * expected.abs()));
        truth.push((base_mean, mean_tol));
    }
    score(
        "flagship_policy_matches_the_fixture",
        "policy",
        "propagation_chain.flagship_mixed",
        "composition.flagship_mixed.product.1",
        "three_mixed_module_policies",
        "FlagshipPolicy",
        || {
            let mut returned = Vec::new();
            for (policy, _) in &policies {
                let decision = FlagshipWorkflow::execute_with_policy(
                    &ctx(),
                    policy_dependence(shared_model()),
                    policy,
                )
                .unwrap()
                .decision()
                .unwrap()
                .clone();
                returned.push(variance_of(&decision));
                returned.push(mean_of(&decision));
            }
            returned
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2006 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.flagship_utility_update composition.flagship_utility_update.product.1 cov.flagship_utility.not_applicable.frequentist.none.l95.flagship_utility_matches_the_fixture.v2_validation_not_applicable.utility"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn flagship_utility_matches_the_fixture() {
    let workflow = base();
    let before = workflow.decision().unwrap().clone();
    let truth = [
        (mean_of(&before) + before.margin.mean, 1e-12),
        (variance_of(&before) + 3.0 * before.margin.variance, 1e-12),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    ];
    score(
        "flagship_utility_matches_the_fixture",
        "utility",
        "propagation_chain.flagship_utility_update",
        "composition.flagship_utility_update.product.1",
        "benefit_doubled",
        "FlagshipUtility",
        || {
            let mut workflow = base();
            let replay: UtilityReplay = workflow.utility_only(2.0, &ctx()).unwrap();
            let after = workflow.decision().unwrap();
            vec![
                mean_of(after),
                variance_of(after),
                replay.temporal_factor_builds as f64,
                replay.temporal_identifications as f64,
                replay.bayesian_model_fits as f64,
                replay.bayesian_posterior_draws as f64,
                replay.bayesian_identifications as f64,
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2007 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.flagship_prior_update composition.flagship_prior_update.product.1 cov.flagship_prior.not_applicable.frequentist.none.l95.flagship_prior_matches_the_fixture.v2_validation_not_applicable.prior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn flagship_prior_matches_the_fixture() {
    let workflow = base();
    let before = workflow.decision().unwrap().clone();
    let old_cost = workflow.cost_mean();
    let fresh =
        execute_bayesian_with_receipt(&mut BayesianSession::new(), &cost_request(0.5), &ctx())
            .unwrap();
    let truth = [
        (mean_of(&before) + old_cost - fresh.law.mean, 1e-12),
        (fresh.law.mean, 0.0),
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 0.0),
    ];
    score(
        "flagship_prior_matches_the_fixture",
        "prior",
        "propagation_chain.flagship_prior_update",
        "composition.flagship_prior_update.product.1",
        "prior_scale_one_half",
        "FlagshipPrior",
        || {
            let mut workflow = base();
            let replay: PriorReplay = workflow.prior_change(0.5, &ctx()).unwrap();
            let after = workflow.decision().unwrap();
            vec![
                mean_of(after),
                workflow.cost_mean(),
                replay.bayesian_identifications as f64,
                f64::from(u8::from(replay.score_recomputed)),
                f64::from(u8::from(replay.identification_reused)),
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2008 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.flagship_period_update composition.flagship_period_update.product.1 cov.flagship_period.not_applicable.frequentist.none.l95.flagship_period_matches_the_fixture.v2_validation_not_applicable.period"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn flagship_period_matches_the_fixture() {
    let workflow = base();
    let before = workflow.decision().unwrap().clone();
    let cost_mean = workflow.cost_mean();
    let effect = (12.0 - 8.0) / 24.0;
    let truth = [
        (effect, 1e-12),
        (before.margin.mean + effect - cost_mean, 1e-12),
        (cost_mean, 0.0),
        (before.cost_variance, 0.0),
        (0.0, 0.0),
    ];
    score(
        "flagship_period_matches_the_fixture",
        "period",
        "propagation_chain.flagship_period_update",
        "composition.flagship_period_update.product.1",
        "twelve_treated_eight_control",
        "FlagshipPeriod",
        || {
            let mut workflow = base();
            let replay: PeriodReplay = workflow.period_change((0, 49), &ctx()).unwrap();
            let after = workflow.decision().unwrap();
            vec![
                workflow.temporal_effect(),
                mean_of(after),
                workflow.cost_mean(),
                after.cost_variance,
                replay.temporal_identifications as f64,
            ]
        },
        &truth,
    );
}
