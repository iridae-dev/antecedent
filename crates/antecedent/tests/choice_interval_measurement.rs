//! Whole-method calibration of the credible intervals of the two measured choice cells, scored on
//! the interval the compiled `ChoiceResultInterval` route publishes (owned by
//! `design_based.choice_result_interval`): the equal-tailed 95% interval of the first option's
//! share, against the share drawn from the declared prior.
//!
//! * Pooled (`choice_dirichlet_share_*`): one choice per respondent, the uniform Dirichlet
//!   prior, shares drawn from it, one final analysis. Axis: options {2, 3, 5}, respondents on
//!   the three-point grid around 50. The interval is the Beta marginal of the Dirichlet
//!   posterior, so the nominal level is exact for a correct posterior.
//! * Hierarchical (`choice_hierarchical_share_*`): three options, three choices per respondent,
//!   uniform population-share shapes and `ln kappa ~ Normal(ln 5, 1)`; shares, heterogeneity
//!   and respondents are drawn from that hyperprior, respondents on the grid around 30. The
//!   interval is the quadrature posterior's marginal quantiles. A replicate whose posterior the
//!   quadrature does not resolve is skipped and counted, not scored.
//!
//! The designs, seeds and record keys are those of the kernel suite in `antecedent-estimate`;
//! here every replicate prepares a `ChoiceInferenceSession` and reads the published scalar and
//! its calibration basis. The truth is drawn from the declared prior, so the reading is prior
//! predictive; no pointwise frequentist coverage is claimed, and stated choices do not identify
//! behaviour.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "bounded simulation sizes, small indices and nonnegative choice counts"
)]

#[path = "common/choice_dgp.rs"]
mod dgp;
#[path = "common/measured_scalar.rs"]
mod measured_scalar;
#[path = "common/measurement.rs"]
mod measurement;

use antecedent::Study;
use antecedent::analysis::choice_inference::{
    ChoiceDesignDeclaration, ChoiceInferenceSession, ChoiceLook, ChoiceRequest, ChoiceRespondent,
};
use antecedent_contract::adaptive_design::{
    AssignmentFamily, MonitoringStrategy, OutcomeStructure, ProcedureCell, StoppingRuleDeclaration,
    StoppingRuleKind, StoppingSpec,
};
use antecedent_core::ExecutionContext;
use antecedent_io_core::calibration::CalibrationBasisWire;
use dgp::{choices, dirichlet, gamma_any};
use measurement::{CoverageTally, RecordKey, grid_n, grid_seed, map_replicates, n_sim, uniform};

const UNIT: &str = "design_based.choice_result_interval";
const INTERVAL: &str = "posterior_quantile";
const LEVEL: f64 = 0.95;
const POOLED_DGP: &str =
    "uniform_dirichlet_shares_one_choice_per_respondent_dirichlet_multinomial_posterior";
const HIERARCHICAL_DGP: &str = "uniform_population_shares_ln_kappa_normal_ln5_sd1_three_choices_per_respondent_hierarchical_posterior";

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(0x62)
}

/// A final-analysis study of `options` options over `respondents`, under the uniform prior.
fn declaration(
    outcome: OutcomeStructure,
    options: usize,
    respondents: Vec<Vec<u32>>,
) -> ChoiceDesignDeclaration {
    let count = respondents.len();
    ChoiceDesignDeclaration {
        label: "choice_share".into(),
        cell: ProcedureCell {
            assignment: AssignmentFamily::FixedRandomization,
            outcome,
            monitoring: MonitoringStrategy::FinalAnalysisOnly,
            stopping: StoppingRuleKind::NoStopping,
        },
        option_labels: (0..options).map(|k| format!("option_{k}")).collect(),
        meaning: "chosen in the stated-choice task".into(),
        population: "respondents".into(),
        respondents: respondents
            .into_iter()
            .enumerate()
            .map(|(i, counts)| ChoiceRespondent { id: format!("r{i}"), counts })
            .collect(),
        initial_prior: vec![1.0; options],
        retained_sources: vec![],
        looks: Some(vec![ChoiceLook { respondents: count as _ }]),
        stopping_rule: Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::NoStopping,
            spec: StoppingSpec::NoStopping,
            ended_by_rule: false,
        }),
    }
}

/// The first option's published interval and its calibration basis.
fn published(
    declaration: ChoiceDesignDeclaration,
    request: ChoiceRequest,
) -> Option<((f64, f64), CalibrationBasisWire)> {
    let session = ChoiceInferenceSession::prepare(declaration).ok()?;
    let run =
        Study::compile_choice_interval(&session, request, "share").ok()?.execute(&ctx()).ok()?;
    let scalar = run.measured.report().scalars.first()?;
    Some(((scalar.lower, scalar.upper), scalar.calibration.basis.clone()?))
}

fn score(
    mut tally: CoverageTally,
    expected_id: &str,
    runs: Vec<Option<((f64, f64), CalibrationBasisWire, f64)>>,
) {
    for run in runs {
        let Some((interval, basis, truth)) = run else {
            tally.skip();
            continue;
        };
        measured_scalar::bind(&mut tally, basis, UNIT);
        tally.record(Some(interval), truth);
    }
    assert_eq!(tally.record_id().as_deref(), Some(expected_id));
    tally.assert();
}

fn pooled(test: &'static str, options: usize, expected_id: &str) {
    let n = grid_n(50);
    let prior = vec![1.0; options];
    let tally =
        CoverageTally::for_record(RecordKey { test, dgp: POOLED_DGP, interval: INTERVAL }, LEVEL)
            .measures("capability", UNIT);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = grid_seed(0x63_0000 + replicate);
        let theta = dirichlet(&prior, seed);
        let mut next = uniform(seed, 21);
        let counts = choices(&theta, n, &mut next);
        // One choice per respondent: `counts[k]` respondents chose option `k`.
        let respondents = counts
            .iter()
            .enumerate()
            .flat_map(|(k, count)| {
                (0..*count as usize).map(move |_| {
                    let mut one = vec![0; options];
                    one[k] = 1;
                    one
                })
            })
            .collect();
        let (interval, basis) = published(
            declaration(OutcomeStructure::CategoricalChoice, options, respondents),
            ChoiceRequest::Posterior { look: 0 },
        )?;
        Some((interval, basis, theta[0]))
    });
    score(tally, expected_id, runs);
}

fn hierarchical(test: &'static str, expected_id: &str) {
    let n = grid_n(30);
    let shapes = vec![1.0; 3];
    let (log_concentration_mean, log_concentration_sd) = (5f64.ln(), 1.0);
    let tally = CoverageTally::for_record(
        RecordKey { test, dgp: HIERARCHICAL_DGP, interval: INTERVAL },
        LEVEL,
    )
    .measures("capability", UNIT);
    let runs = map_replicates(n_sim(), |replicate| {
        let seed = grid_seed(0x64_0000 + replicate);
        let mut normal = measurement::gaussian(seed);
        let mut unit = uniform(seed, 22);
        let pi = dirichlet(&shapes, seed);
        let kappa = (log_concentration_mean + log_concentration_sd * normal()).exp();
        let mut next = uniform(seed, 23);
        let respondents: Vec<Vec<u32>> = (0..n)
            .map(|_| {
                let g: Vec<f64> =
                    pi.iter().map(|p| gamma_any(kappa * p, &mut normal, &mut unit)).collect();
                let total: f64 = g.iter().sum();
                let theta: Vec<f64> = g.iter().map(|x| x / total).collect();
                choices(&theta, 3, &mut next).iter().map(|c| *c as u32).collect()
            })
            .collect();
        let (interval, basis) = published(
            declaration(OutcomeStructure::RepeatedChoice, 3, respondents),
            ChoiceRequest::Hierarchical {
                look: 0,
                shapes: shapes.clone(),
                log_concentration_mean,
                log_concentration_sd,
            },
        )?;
        Some((interval, basis, pi[0]))
    });
    score(tally, expected_id, runs);
}

#[doc = "antecedent-measurement-group 82 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.choice_result_interval option_share:first cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_dirichlet_share_options_2_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn choice_dirichlet_share_options_2_l95() {
    pooled(
        "choice_dirichlet_share_options_2_l95",
        2,
        "cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_dirichlet_share_options_2_l95.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 83 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.choice_result_interval option_share:first cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_dirichlet_share_options_3_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn choice_dirichlet_share_options_3_l95() {
    pooled(
        "choice_dirichlet_share_options_3_l95",
        3,
        "cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_dirichlet_share_options_3_l95.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 84 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.choice_result_interval option_share:first cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_dirichlet_share_options_5_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn choice_dirichlet_share_options_5_l95() {
    pooled(
        "choice_dirichlet_share_options_5_l95",
        5,
        "cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_dirichlet_share_options_5_l95.v2_validation_not_applicable",
    );
}

#[doc = "antecedent-measurement-group 85 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.choice_result_interval option_share:first cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_hierarchical_share_options_3_l95.v2_validation_not_applicable"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn choice_hierarchical_share_options_3_l95() {
    hierarchical(
        "choice_hierarchical_share_options_3_l95",
        "cov.choice_experiment_share.not_applicable.bayesian.posterior_quantile.l95.choice_hierarchical_share_options_3_l95.v2_validation_not_applicable",
    );
}

#[test]
fn choice_adapters_admit_ordered_kernels_rankings_and_hierarchical_prior() {
    use antecedent::analysis::choice_inference::{ChoiceKernel, StudyCandidate};
    let mut study = declaration(
        OutcomeStructure::CategoricalChoice,
        2,
        vec![vec![1, 0], vec![1, 0], vec![0, 1], vec![0, 1]],
    );
    study.cell.monitoring = MonitoringStrategy::FixedInterimLooks;
    study.cell.stopping = StoppingRuleKind::DecisionTheoretic;
    study.looks = Some(vec![ChoiceLook { respondents: 2 }, ChoiceLook { respondents: 4 }]);
    study.stopping_rule = Some(StoppingRuleDeclaration {
        kind: StoppingRuleKind::DecisionTheoretic,
        spec: StoppingSpec::PosteriorExpectedLoss { loss_threshold: 0.05 },
        ended_by_rule: false,
    });
    let session = ChoiceInferenceSession::prepare(study).unwrap();
    for kernel in [
        ChoiceKernel::Fixed { theta: vec![0.25, 0.75] },
        ChoiceKernel::Fixed { theta: vec![0.75, 0.25] },
        ChoiceKernel::PriorPredictive { alpha: vec![1.0, 3.0] },
        ChoiceKernel::PriorPredictive { alpha: vec![3.0, 1.0] },
    ] {
        let result = session.operating_characteristics(&kernel, &ctx()).unwrap();
        assert!((result.selection.iter().sum::<f64>() + result.undecided - 1.0).abs() < 1e-10);
    }
    assert!(
        session
            .operating_characteristics(&ChoiceKernel::Fixed { theta: vec![0.8, 0.8] }, &ctx())
            .is_err()
    );
    let rows = [
        StudyCandidate { label: "a".into(), observations: 1, cost: 0.1 },
        StudyCandidate { label: "b".into(), observations: 2, cost: 0.2 },
    ];
    for values in [[1.0, 2.0], [2.0, 1.0]] {
        let result = session.rank_studies(0, &values, &rows, 17, &ctx()).unwrap();
        for item in result {
            let cost = if item.candidate.label == "a" { 0.1 } else { 0.2 };
            assert_eq!(item.candidate.cost.to_bits(), f64::to_bits(cost));
            assert!((item.net_value - (item.evsi - cost)).abs() < 1e-12);
        }
    }
    let repeated = declaration(
        OutcomeStructure::RepeatedChoice,
        2,
        vec![vec![2, 0], vec![0, 2], vec![1, 1], vec![1, 1]],
    );
    let session = ChoiceInferenceSession::prepare(repeated).unwrap();
    let request = |shapes| ChoiceRequest::Hierarchical {
        look: 0,
        shapes,
        log_concentration_mean: 5.0_f64.ln(),
        log_concentration_sd: 1.0,
    };
    assert!(session.analyse(&request(vec![1.0, 1.0]), &ctx()).is_ok());
    let refusal = session.analyse(&request(vec![1.0, 2.0]), &ctx()).unwrap_err();
    assert_eq!(refusal.detail, "choice_inference.prior_mismatch");
}
