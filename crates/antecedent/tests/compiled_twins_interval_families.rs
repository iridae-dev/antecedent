//! The compiled measured-interval families reproduce the deprecated direct intervals, and each
//! reports an independently known truth.
//!
//! Five program families (`CountFittedInterval`, `CohortMeanInterval`, `AdaptiveResultInterval`,
//! `ChoiceResultInterval`, `TemporalDependentInterval`) run the measured consumer of their
//! deprecated direct entry. Each twin test asserts that the compiled run carries the direct
//! entry's measured inference bit for bit (every scalar's point, lower and upper bound and level
//! by `to_bits`, its calibration slot, the whole report and the exported envelope), that a
//! refusal is the same refusal, and that the run names the measured route the direct entry's
//! coverage is recorded under.
//!
//! The independent checks never compare the route to itself:
//!
//! * count-fitted: a single fitted node with `0` and `39` counts has the posterior
//!   `Beta(40, 1)` for `P(Y = 1)`, whose mean is `40 / 41` and whose equal-tailed quantiles are
//!   `p^(1/40)` in closed form;
//! * cohort mean: rows come in pairs on one design point with opposite noise, so ordinary least
//!   squares recovers the generating coefficients exactly and the cohort-mean point is the
//!   cohort's mean of the true effect `1 + 0.5 x`; the Student-t interval is symmetric around it;
//! * adaptive and choice: the posterior of the second arm of a Thompson trial and of the first
//!   option's share of a choice study are Beta laws whose parameters are recounted from the
//!   retained history here; their mean and equal-tailed quantiles are computed by Simpson
//!   integration of the Beta density and bisection, without the library;
//! * temporal: the marginalized two-step response of an exact-count dynamic SCM panel is the
//!   hand-enumerated `0.3 * 0.33 + 0.7 * 0.46 = 0.421`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    deprecated,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "the deprecated direct intervals are the twins under test; fixture counts and indices \
              are small"
)]

use antecedent::Study;
use antecedent_core::ExecutionContext;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

/// `ln Gamma(n)` of a positive integer.
fn ln_gamma_integer(n: u32) -> f64 {
    (1..n).map(|k| f64::from(k).ln()).sum()
}

/// `P(X <= x)` for `X ~ Beta(a, b)` with integer `a, b >= 1`, by composite Simpson integration of
/// the density.
fn beta_cdf(a: u32, b: u32, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_beta = ln_gamma_integer(a) + ln_gamma_integer(b) - ln_gamma_integer(a + b);
    let density = |t: f64| {
        if t <= 0.0 || t >= 1.0 {
            let at_zero = if a == 1 { 1.0 } else { 0.0 };
            let at_one = if b == 1 { 1.0 } else { 0.0 };
            let edge = if t <= 0.0 { at_zero } else { at_one };
            return edge * (-ln_beta).exp();
        }
        (f64::from(a - 1) * t.ln() + f64::from(b - 1) * (1.0 - t).ln() - ln_beta).exp()
    };
    let steps = 20_000_u32;
    let h = x / f64::from(steps);
    let mut sum = density(0.0) + density(x);
    for i in 1..steps {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * density(f64::from(i) * h);
    }
    sum * h / 3.0
}

/// The `p` quantile of `Beta(a, b)` by bisection on the Simpson CDF.
fn beta_quantile(a: u32, b: u32, p: f64) -> f64 {
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..60 {
        let mid = 0.5 * (low + high);
        if beta_cdf(a, b, mid) < p {
            low = mid;
        } else {
            high = mid;
        }
    }
    0.5 * (low + high)
}

mod count_fitted {
    use super::{Study, ctx};
    use antecedent::analysis::count_fitted_observation::{
        CountFittedNodeWire, CountFittedObservation,
    };

    fn levels() -> Vec<String> {
        vec!["0".into(), "1".into()]
    }

    #[test]
    fn the_compiled_count_fitted_interval_recovers_the_closed_form_beta_posterior() {
        antecedent::evidence_unit!("capability", "structural.count_fitted_interval");
        // One fitted node, 39 rows all at level 1: P(Y = 1) ~ Beta(40, 1) under the uniform
        // prior, mean 40/41, quantile p^(1/40).
        let node = CountFittedNodeWire {
            name: "Y".into(),
            levels: levels(),
            parents: vec![],
            counts: Some(vec![0, 39]),
            declared_bits: None,
        };
        let observation = CountFittedObservation::new(vec![node], 39, "Y", "1", &[], Some(11))
            .unwrap()
            .with_draws(20_000)
            .unwrap();
        let run = Study::compile_count_fitted_interval(observation, 0.95)
            .unwrap()
            .execute(&ctx())
            .expect("reported");
        let scalar = &run.measured.report().scalars[0];
        assert!((scalar.point - 40.0 / 41.0).abs() < 1e-12, "point {}", scalar.point);
        let lower = 0.025_f64.powf(1.0 / 40.0);
        let upper = 0.975_f64.powf(1.0 / 40.0);
        // Monte Carlo standard errors of the 20000-draw quantiles: about 1e-3 and 3e-5.
        assert!((scalar.lower - lower).abs() < 6e-3, "lower {} vs {lower}", scalar.lower);
        assert!((scalar.upper - upper).abs() < 3e-4, "upper {} vs {upper}", scalar.upper);
    }
}

mod cohort_mean {
    use super::{Study, ctx};
    use antecedent::analysis::cohort_decision::{
        CATE_FUNCTIONAL_ID, CohortBinding, CohortColumn, CohortDecisionSource, CohortOptions,
        ContrastDeclaration, FittedEffectModel, NativeCohortFit, fit_cohort_effect,
    };
    use antecedent_io::quantity_wire::ScientificQuantityWire;

    fn wire(id: &str, role: &str, functional: &str, regime: &str) -> ScientificQuantityWire {
        ScientificQuantityWire {
            version: 1,
            variable_id: id.into(),
            variable_name: id.into(),
            role: role.into(),
            units: "unit".into(),
            population_id: "target".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: functional.into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        }
    }

    fn lcg(state: &mut u64) -> f64 {
        *state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((*state >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }

    /// The true conditional effect `1 + 0.5 x`.
    fn effect(x: f64) -> f64 {
        1.0 + 0.5 * x
    }

    /// `pairs` design points, each observed twice with opposite noise: the residuals are
    /// orthogonal to every design column, so ordinary least squares returns the generating
    /// coefficients.
    fn data(pairs: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut s = 29_u64;
        let (mut x, mut t, mut y) = (vec![], vec![], vec![]);
        for i in 0..pairs {
            let xi = 4.0 * lcg(&mut s) - 2.0;
            let ti = f64::from(u8::from(i % 2 == 0));
            let mean = 2.0 + xi + ti * effect(xi);
            let noise = lcg(&mut s) - 0.5;
            for sign in [1.0, -1.0] {
                x.push(xi);
                t.push(ti);
                y.push(mean + sign * noise);
            }
        }
        (x, t, y)
    }

    fn native_fit(x: &[f64], t: &[f64], y: &[f64]) -> NativeCohortFit {
        let response = wire(
            "y",
            "outcome",
            CATE_FUNCTIONAL_ID,
            &ContrastDeclaration::regime_of("t", 1.0, 0.0),
        );
        fit_cohort_effect(y, t, &[x], &response, &[wire("x", "covariate", "mean", "observed")])
            .unwrap()
    }

    fn source_of(native: &NativeCohortFit, cohort_x: &[f64]) -> CohortDecisionSource {
        let model = FittedEffectModel::from_compact_export(native.export()).unwrap();
        let cohort = CohortBinding::new(
            "cohort",
            "target",
            (0..cohort_x.len()).map(|i| format!("r{i}")).collect(),
            vec!["x".into()],
            vec![CohortColumn::Numeric(cohort_x.to_vec())],
            CohortBinding::uniform_weights(cohort_x.len()).unwrap(),
        )
        .unwrap();
        model.decision_source(&cohort, "unit", &CohortOptions::default(), &ctx()).unwrap()
    }

    /// Every other design point: one row of each pair.
    fn cohort_x(x: &[f64]) -> Vec<f64> {
        x.iter().step_by(2).take(100).copied().collect()
    }

    #[test]
    fn the_compiled_cohort_interval_is_centred_on_the_true_cohort_mean_effect() {
        antecedent::evidence_unit!("capability", "structural.cohort_mean_interval");
        let (x, t, y) = data(200);
        let native = native_fit(&x, &t, &y);
        let cohort = cohort_x(&x);
        let truth = cohort.iter().map(|&xi| effect(xi)).sum::<f64>() / cohort.len() as f64;
        let run = Study::compile_cohort_interval(native.clone(), source_of(&native, &cohort), 0.95)
            .unwrap()
            .execute(&ctx())
            .unwrap();
        let scalar = &run.measured.report().scalars[0];
        assert!((scalar.point - truth).abs() < 1e-9, "point {} vs truth {truth}", scalar.point);
        // A symmetric Student-t band around the point that contains the truth.
        let (below, above) = (scalar.point - scalar.lower, scalar.upper - scalar.point);
        assert!(below > 0.0 && (below - above).abs() < 1e-12, "{below} vs {above}");
        assert!(scalar.lower < truth && truth < scalar.upper);
    }
}

/// Beta-Bernoulli Thompson sampling with uniform priors, as in the adaptive facade tests.
mod adaptive {
    use super::{Study, beta_quantile, ctx};
    use antecedent::analysis::adaptive_inference::{
        AdaptiveDesignDeclaration, AdaptiveInferenceSession, AdaptiveRequest, AssignmentFamily,
        DelayMechanism, InterimAnalysis, MonitoringStrategy, OutcomeAvailability, OutcomeStructure,
        PolicyEpoch, ProcedureCell, StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
    };
    use antecedent_core::{CausalRng, SemanticDigest};
    use antecedent_stats::adaptive_inference::{BetaPosterior, best_arm_probabilities};

    fn thompson_trial(
        truth: [f64; 2],
        total: usize,
        sizes: &[usize],
        seed: u64,
    ) -> AdaptiveDesignDeclaration {
        let mut rng = CausalRng::from_seed(seed);
        let mut counts = [[0_u64; 2]; 2];
        let (mut arms, mut rows, mut outcomes) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..total {
            let posteriors = [0, 1]
                .map(|a| BetaPosterior::from_counts(1.0, 1.0, counts[a][0], counts[a][1]).unwrap());
            let best = best_arm_probabilities(&posteriors, &|| false).unwrap();
            let sum = best[0] + best[1];
            let e = [best[0] / sum, best[1] / sum];
            let arm = usize::from(rng.next_f64() >= e[0]);
            let success = rng.next_f64() < truth[arm];
            counts[arm][usize::from(!success)] += 1;
            arms.push(u32::try_from(arm).unwrap());
            rows.push(e.to_vec());
            outcomes.push(vec![f64::from(u8::from(success))]);
        }
        let looks = sizes
            .iter()
            .map(|&n| InterimAnalysis {
                units_enrolled: u32::try_from(n).unwrap(),
                information_fraction: n as f64 / total as f64,
            })
            .collect();
        let available_at_look = (0..total)
            .map(|unit| Some(u32::try_from(sizes.iter().position(|&n| unit < n).unwrap()).unwrap()))
            .collect();
        AdaptiveDesignDeclaration {
            label: "thompson".to_owned(),
            cell: ProcedureCell {
                assignment: AssignmentFamily::ThompsonBetaBernoulli,
                outcome: OutcomeStructure::SingleOutcome,
                monitoring: MonitoringStrategy::FixedInterimLooks,
                stopping: StoppingRuleKind::Efficacy,
            },
            arm_labels: vec!["control".to_owned(), "treatment".to_owned()],
            assigned_arm: arms.clone(),
            policy_history: Some(vec![PolicyEpoch {
                first_unit: 0,
                policy_identity: SemanticDigest::from_bytes([8; 32]),
            }]),
            assignment_probabilities: Some(rows),
            exposure: Some(arms),
            availability: Some(OutcomeAvailability {
                available_at_look,
                delay: DelayMechanism::Immediate,
            }),
            outcomes,
            interim_analyses: Some(looks),
            stopping_rule: Some(StoppingRuleDeclaration {
                kind: StoppingRuleKind::Efficacy,
                spec: StoppingSpec::PosteriorProbabilityBest { threshold: 0.95 },
                ended_by_rule: false,
            }),
            probability_floor: 1e-6,
        }
    }

    fn session(declaration: AdaptiveDesignDeclaration) -> AdaptiveInferenceSession {
        AdaptiveInferenceSession::prepare(declaration).expect("complete contract")
    }

    #[cfg(not(feature = "development"))]
    #[test]
    fn exact_live_adaptive_owner_controls_analysis_and_export() {
        let session = session(thompson_trial([0.3, 0.6], 20, &[10, 20], 17));
        let request = posterior();
        let error = session.analyse(&request, &ctx()).expect_err("posterior evidence is owed");
        assert_eq!(error.code, antecedent_core::reason_code!("not_supported"));
        assert_eq!(
            error.detail,
            antecedent_core::reason_details::adaptive_inference::RESULT_EVIDENCE_OWED
        );
        assert_eq!(session.export_result(&request, "owed", &ctx()).unwrap_err(), error);
    }

    fn posterior() -> AdaptiveRequest {
        AdaptiveRequest::BayesianPosterior { look: 1, prior_alpha: 1.0, prior_beta: 1.0 }
    }

    #[test]
    fn the_compiled_thompson_interval_is_the_recounted_beta_posterior() {
        antecedent::evidence_unit!("capability", "design_based.adaptive_result_interval");
        let declaration = thompson_trial([0.3, 0.5], 200, &[100, 200], 5);
        // Successes and failures of the second arm over every unit available at the last look.
        let (mut successes, mut failures) = (0_u32, 0_u32);
        for (arm, outcome) in declaration.assigned_arm.iter().zip(&declaration.outcomes) {
            if *arm == 1 {
                if outcome[0] > 0.5 {
                    successes += 1;
                } else {
                    failures += 1;
                }
            }
        }
        let (a, b) = (1 + successes, 1 + failures);
        let session = session(declaration);
        let run = Study::compile_adaptive_interval(&session, posterior(), "thompson")
            .unwrap()
            .execute(&ctx())
            .expect("reported");
        let scalar = &run.measured.report().scalars[0];
        assert_eq!(scalar.name, "treatment_success_probability");
        let mean = f64::from(a) / f64::from(a + b);
        assert!((scalar.point - mean).abs() < 1e-12, "point {} vs {mean}", scalar.point);
        let tail = (1.0 - scalar.level) / 2.0;
        assert!((scalar.level - 0.95).abs() < 1e-12);
        let (lower, upper) = (beta_quantile(a, b, tail), beta_quantile(a, b, 1.0 - tail));
        assert!((scalar.lower - lower).abs() < 1e-7, "lower {} vs {lower}", scalar.lower);
        assert!((scalar.upper - upper).abs() < 1e-7, "upper {} vs {upper}", scalar.upper);
    }
}

/// A categorical choice study: four of six respondents choose the first of three options.
mod choice {
    use super::{Study, beta_quantile, ctx};
    use antecedent::analysis::choice_inference::{
        ChoiceDesignDeclaration, ChoiceInferenceSession, ChoiceKernel, ChoiceLook, ChoiceRequest,
        ChoiceRespondent, StudyCandidate,
    };
    use antecedent_contract::adaptive_design::{
        AssignmentFamily, MonitoringStrategy, OutcomeStructure, ProcedureCell,
        StoppingRuleDeclaration, StoppingRuleKind, StoppingSpec,
    };

    fn study() -> ChoiceDesignDeclaration {
        let picks = [0, 0, 0, 0, 1, 2];
        ChoiceDesignDeclaration {
            label: "pricing".into(),
            cell: ProcedureCell {
                assignment: AssignmentFamily::FixedRandomization,
                outcome: OutcomeStructure::CategoricalChoice,
                monitoring: MonitoringStrategy::FinalAnalysisOnly,
                stopping: StoppingRuleKind::NoStopping,
            },
            option_labels: ["a", "b", "c"].map(String::from).to_vec(),
            meaning: "chosen in the pricing task".into(),
            population: "customers".into(),
            respondents: picks
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let mut counts = vec![0, 0, 0];
                    counts[*p] = 1;
                    ChoiceRespondent { id: format!("r{i}"), counts }
                })
                .collect(),
            initial_prior: vec![1.0; 3],
            retained_sources: vec![],
            looks: Some(vec![ChoiceLook { respondents: 6 }]),
            stopping_rule: Some(StoppingRuleDeclaration {
                kind: StoppingRuleKind::NoStopping,
                spec: StoppingSpec::NoStopping,
                ended_by_rule: false,
            }),
        }
    }

    fn session() -> ChoiceInferenceSession {
        ChoiceInferenceSession::prepare(study()).expect("complete study")
    }

    pub(super) fn binary_study(repeated: bool, loss_threshold: f64) -> ChoiceInferenceSession {
        let mut declaration = study();
        declaration.option_labels.truncate(2);
        declaration.initial_prior.truncate(2);
        declaration.cell.monitoring = MonitoringStrategy::FixedInterimLooks;
        declaration.cell.stopping = StoppingRuleKind::DecisionTheoretic;
        let counts = if repeated {
            declaration.cell.outcome = OutcomeStructure::RepeatedChoice;
            vec![[2, 0], [0, 2], [1, 1], [1, 1]]
        } else {
            vec![[1, 0], [1, 0], [1, 0], [1, 0], [0, 1]]
        };
        declaration.looks = Some(vec![
            ChoiceLook { respondents: 2 },
            ChoiceLook { respondents: counts.len() as _ },
        ]);
        declaration.respondents = counts
            .into_iter()
            .enumerate()
            .map(|(i, counts)| ChoiceRespondent { id: format!("r{i}"), counts: counts.to_vec() })
            .collect();
        declaration.stopping_rule = Some(StoppingRuleDeclaration {
            kind: StoppingRuleKind::DecisionTheoretic,
            spec: StoppingSpec::PosteriorExpectedLoss { loss_threshold },
            ended_by_rule: false,
        });
        ChoiceInferenceSession::prepare(declaration).expect("complete binary study")
    }

    /// The scalars the live fixtures already name, read from the public session routes.
    #[cfg(feature = "development")]
    #[allow(dead_code, reason = "read only by the measurement-internal choice point table")]
    pub(super) fn published_choice_points() -> [(&'static str, Option<&'static str>, f64, f64); 7] {
        let pooled = binary_study(false, 0.05)
            .analyse(&ChoiceRequest::Posterior { look: 1 }, &ctx())
            .expect("pooled posterior")
            .result
            .values[1];
        let stop = binary_study(false, 0.05)
            .analyse(&ChoiceRequest::Stopping { look: 1 }, &ctx())
            .expect("pooled stopping")
            .result
            .values[3];
        let hierarchical = binary_study(true, 0.75)
            .analyse(
                &ChoiceRequest::Hierarchical {
                    look: 1,
                    shapes: vec![1.0; 2],
                    log_concentration_mean: 5.0_f64.ln(),
                    log_concentration_sd: 1.0,
                },
                &ctx(),
            )
            .expect("hierarchical posterior")
            .result
            .values[0];
        let hierarchical_stop = binary_study(true, 0.75)
            .analyse(
                &ChoiceRequest::HierarchicalStopping {
                    look: 1,
                    shapes: vec![1.0; 2],
                    log_concentration_mean: 5.0_f64.ln(),
                    log_concentration_sd: 1.0,
                },
                &ctx(),
            )
            .expect("hierarchical stopping")
            .result
            .values[1];
        let enrolled = binary_study(false, 0.05)
            .operating_characteristics(&ChoiceKernel::Fixed { theta: vec![0.5; 2] }, &ctx())
            .expect("operating characteristics")
            .expected_enrolled;
        let mut declaration = binary_study(false, 0.01).contract().declaration().clone();
        declaration.respondents[1].counts = vec![0, 1];
        let evsi = ChoiceInferenceSession::prepare(declaration)
            .expect("split first look")
            .rank_studies(
                0,
                &[1.0, 1.0],
                &[StudyCandidate { label: "one".into(), observations: 1, cost: 0.02 }],
                17,
                &ctx(),
            )
            .expect("pooled study ranking")[0]
            .evsi;
        let hierarchical_evsi = binary_study(true, 0.75)
            .rank_hierarchical_studies(
                &ChoiceRequest::Hierarchical {
                    look: 1,
                    shapes: vec![1.0; 2],
                    log_concentration_mean: 5.0_f64.ln(),
                    log_concentration_sd: 1.0,
                },
                &[1.0, 0.0],
                &[StudyCandidate { label: "one".into(), observations: 1, cost: 0.02 }],
                &ctx(),
            )
            .expect("hierarchical study ranking")[0]
            .evsi;
        [
            ("pooled_posterior", None, 5.0 / 7.0, pooled),
            ("pooled_stopping", None, 1.0, stop),
            ("hierarchical_posterior", None, 0.5, hierarchical),
            ("hierarchical_stopping", None, 0.5, hierarchical_stop),
            (
                "operating_characteristics",
                Some("choice_inference.operating_characteristics.product.1"),
                3.5,
                enrolled,
            ),
            (
                "pooled_study_ranking",
                Some("choice_inference.pooled_study_ranking.product.1"),
                0.1,
                evsi,
            ),
            (
                "hierarchical_study_ranking",
                Some("choice_inference.hierarchical_study_ranking.product.1"),
                0.0,
                hierarchical_evsi,
            ),
        ]
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-8, "expected {expected}, got {actual}");
    }

    #[test]
    fn live_operating_characteristics_match_the_two_look_binomial_paths() {
        antecedent::evidence_unit!(
            "capability",
            "propagation_chain.choice_operating_characteristics"
        );
        let law = binary_study(false, 0.05)
            .operating_characteristics(&ChoiceKernel::Fixed { theta: vec![0.5; 2] }, &ctx())
            .expect("two-look law");
        // At the first look, the two equal choices give Beta(3, 1) and
        // expected loss 1/32. The two split paths have symmetric Beta(2, 2)
        // loss 3/16, so exactly two of four paths enroll through the final look.
        // Of the eight remaining three-choice paths, two give Beta(5, 2)
        // loss 9/448 and stop at the final look. The other six give Beta(4, 3)
        // loss 19/224 and reach the horizon without a rule stop.
        close(law.rule_stop[0], 0.5);
        close(law.rule_stop[1], 0.125);
        close(law.horizon_probability, 0.375);
        close(law.expected_enrolled, 3.5);
    }

    #[test]
    fn live_pooled_study_ranking_matches_the_one_choice_beta_update() {
        antecedent::evidence_unit!("capability", "propagation_chain.choice_pooled_study_ranking");
        let mut declaration = binary_study(false, 0.01).contract().declaration().clone();
        declaration.respondents[1].counts = vec![0, 1];
        let session = ChoiceInferenceSession::prepare(declaration).expect("split first look");
        let candidate = StudyCandidate { label: "one".into(), observations: 1, cost: 0.02 };
        let rows = session.rank_studies(0, &[1.0, 1.0], &[candidate], 17, &ctx()).unwrap();
        // The split first look leaves Beta(2, 2). One more choice changes the
        // winning posterior share from 1/2 to 3/5 in either predictive branch.
        close(rows[0].evsi, 0.1);
        close(rows[0].net_value, 0.08);
    }

    #[test]
    fn live_hierarchical_study_has_zero_value_when_new_data_cannot_change_the_action() {
        antecedent::evidence_unit!(
            "capability",
            "propagation_chain.choice_hierarchical_study_ranking"
        );
        let request = ChoiceRequest::Hierarchical {
            look: 1,
            shapes: vec![1.0; 2],
            log_concentration_mean: 5.0_f64.ln(),
            log_concentration_sd: 1.0,
        };
        let candidate = StudyCandidate { label: "one".into(), observations: 1, cost: 0.02 };
        let rows = binary_study(true, 0.75)
            .rank_hierarchical_studies(&request, &[1.0, 0.0], &[candidate], &ctx())
            .unwrap();
        // The first option wins for every posterior. Taking the expectation of
        // its updated utility over the predictive outcomes recovers its present utility.
        assert!(rows[0].evsi.abs() < 1e-6, "{:?}", rows[0]);
        assert!((rows[0].net_value + 0.02).abs() < 1e-6, "{:?}", rows[0]);
    }

    #[test]
    fn live_pooled_posterior_equals_the_beta_closed_form() {
        antecedent::evidence_unit!("capability", "propagation_chain.choice_pooled_posterior");
        let published = binary_study(false, 0.05)
            .analyse(&ChoiceRequest::Posterior { look: 1 }, &ctx())
            .expect("published pooled posterior");
        let values = published.result.values;
        assert_eq!(values.len(), 11);
        // Beta(5, 2) density is 30 x^4 (1 - x). Integrating below 1/2
        // gives P(b is best) = 7/64 and E[max(1 - 2x, 0)] = 9/448.
        for (actual, expected) in values[..8].iter().zip([
            5.0,
            5.0 / 7.0,
            57.0 / 64.0,
            9.0 / 448.0,
            2.0,
            2.0 / 7.0,
            7.0 / 64.0,
            9.0 / 448.0 + 3.0 / 7.0,
        ]) {
            close(*actual, expected);
        }
        assert!(
            values[8..10].iter().all(|&value| antecedent_test_support::within(value, 0.0, 0.0))
        );
    }

    #[test]
    fn live_pooled_stopping_compares_analytic_loss_to_the_rule() {
        antecedent::evidence_unit!("capability", "propagation_chain.choice_pooled_stopping");
        for (threshold, stop) in [(0.01, 0.0), (0.05, 1.0)] {
            let published = binary_study(false, threshold)
                .analyse(&ChoiceRequest::Stopping { look: 1 }, &ctx())
                .expect("published pooled stopping decision");
            let values = published.result.values;
            assert_eq!(values.len(), 4);
            assert!(antecedent_test_support::within(values[0], 0.0, 0.0), "{}", values[0]);
            close(values[1], 57.0 / 64.0);
            close(values[2], 9.0 / 448.0);
            antecedent_test_support::assert_bits_eq(values[3], stop);
        }
    }

    #[test]
    fn live_hierarchical_posterior_respects_exact_option_symmetry() {
        antecedent::evidence_unit!("capability", "propagation_chain.choice_hierarchical_posterior");
        let published = binary_study(true, 0.75)
            .analyse(
                &ChoiceRequest::Hierarchical {
                    look: 1,
                    shapes: vec![1.0; 2],
                    log_concentration_mean: 5.0_f64.ln(),
                    log_concentration_sd: 1.0,
                },
                &ctx(),
            )
            .expect("published hierarchical posterior");
        let values = published.result.values;
        assert_eq!(values.len(), 10);
        // The prior and count-vector multiset are invariant to swapping
        // options, so the posterior means and best-option masses are 1/2.
        for index in [0, 1, 3, 4] {
            close(values[index], 0.5);
        }
        close(values[2], values[5]);
        assert!((0.0..0.5).contains(&values[2]));
        assert!(values[6..].iter().all(|value| value.is_finite()));
    }

    #[test]
    fn live_hierarchical_stopping_respects_the_symmetric_loss_bound() {
        antecedent::evidence_unit!("capability", "propagation_chain.choice_hierarchical_stopping");
        let published = binary_study(true, 0.75)
            .analyse(
                &ChoiceRequest::HierarchicalStopping {
                    look: 1,
                    shapes: vec![1.0; 2],
                    log_concentration_mean: 5.0_f64.ln(),
                    log_concentration_sd: 1.0,
                },
                &ctx(),
            )
            .expect("published hierarchical stopping decision");
        let values = published.result.values;
        assert_eq!(values.len(), 4);
        assert!(
            antecedent_test_support::within(values[0], 0.0, 0.0)
                || antecedent_test_support::bits_eq(values[0], 1.0)
        );
        close(values[1], 0.5);
        // E[(1 - 2x)+] is at most E[1 - x] = 1/2. Either tied option
        // has loss below 3/4, so the declared rule must stop.
        assert!((0.0..0.5).contains(&values[2]));
        antecedent_test_support::assert_bits_eq(values[3], 1.0);
    }

    #[cfg(not(feature = "development"))]
    #[test]
    fn exact_live_choice_owner_controls_analysis_and_export() {
        let session = session();
        let request = ChoiceRequest::Posterior { look: 0 };
        let error =
            session.analyse(&request, &ctx()).expect_err("pooled posterior evidence is owed");
        assert_eq!(error.code, antecedent_core::reason_code!("not_supported"));
        assert_eq!(
            error.detail,
            antecedent_core::reason_details::choice_inference::RESULT_EVIDENCE_OWED
        );
        assert_eq!(session.export_result(&request, "owed", &ctx()).unwrap_err(), error);
    }

    #[test]
    fn the_compiled_choice_interval_is_the_beta_marginal_of_the_dirichlet_posterior() {
        antecedent::evidence_unit!("capability", "design_based.choice_result_interval");
        // Uniform Dirichlet(1, 1, 1) and counts (4, 1, 1): the posterior is Dirichlet(5, 2, 2),
        // whose first share is Beta(5, 4) with mean 5/9.
        let session = session();
        let run =
            Study::compile_choice_interval(&session, ChoiceRequest::Posterior { look: 0 }, "c")
                .unwrap()
                .execute(&ctx())
                .expect("reported");
        let scalar = &run.measured.report().scalars[0];
        assert!((scalar.point - 5.0 / 9.0).abs() < 1e-12, "point {}", scalar.point);
        let tail = (1.0 - scalar.level) / 2.0;
        let (lower, upper) = (beta_quantile(5, 4, tail), beta_quantile(5, 4, 1.0 - tail));
        assert!((scalar.lower - lower).abs() < 1e-7, "lower {} vs {lower}", scalar.lower);
        assert!((scalar.upper - upper).abs() < 1e-7, "upper {} vs {upper}", scalar.upper);
    }

    /// One prior-predictive draw of the choice study: the option shares are drawn from the
    /// study's own `Dirichlet(1, 1, 1)` prior (normalized unit exponentials), each of
    /// the respondents picks one option from those shares, and the first
    /// option's published credible interval is returned beside its drawn share. Averaged over
    /// the prior, an exact posterior's equal-tailed 95% interval covers the drawn share with
    /// probability 0.95, so the truth is the generating draw, not the posterior mean.
    #[cfg(all(feature = "measurement-internal", feature = "development"))]
    pub(super) fn drawn_choice_share_interval(
        seed: u64,
        respondents: usize,
    ) -> Option<(f64, f64, f64)> {
        let mut state = seed | 1;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
        };
        let gamma = [0; 3].map(|_| -uniform().ln());
        let total: f64 = gamma.iter().sum();
        let shares = gamma.map(|g| g / total);
        let mut declaration = study();
        declaration.respondents = (0..respondents)
            .map(|i| {
                let u = uniform();
                let pick = if u < shares[0] {
                    0
                } else if u < shares[0] + shares[1] {
                    1
                } else {
                    2
                };
                let mut counts = vec![0, 0, 0];
                counts[pick] = 1;
                ChoiceRespondent { id: format!("r{i}"), counts }
            })
            .collect();
        declaration.looks = Some(vec![ChoiceLook { respondents: respondents as _ }]);
        let session = ChoiceInferenceSession::prepare(declaration).ok()?;
        let run =
            Study::compile_choice_interval(&session, ChoiceRequest::Posterior { look: 0 }, "c")
                .ok()?
                .execute(&ctx())
                .ok()?;
        let scalar = &run.measured.report().scalars[0];
        Some((shares[0], scalar.lower, scalar.upper))
    }
}

/// The exact-count dynamic SCM panel of the estimator tests.
mod temporal {
    use super::{Study, ctx};
    use antecedent::analysis::IntervalEstimand;
    use antecedent::analysis::compiled_temporal_interval::TemporalDependentIntervalRequest;

    use antecedent_estimate::temporal_dependent_interval::{
        DependentIntervalConfig, SequenceHistory, UnitHistories,
    };
    use antecedent_estimate::temporal_initial_state::{
        InitialStateLaw, InitialStatePopulation, InitialStateSpec,
    };

    /// `P(l = 1 | s0, a1)` in tenths, indexed `[s0][a1]`.
    const P_L1: [[u64; 2]; 2] = [[3, 7], [2, 8]];
    /// Outcome mean in tenths, indexed `[s0][a1][l][a2]`.
    const M10: [[[[i64; 2]; 2]; 2]; 2] =
        [[[[3, 4], [4, 6]], [[3, 5], [5, 7]]], [[[4, 3], [7, 6]], [[6, 3], [5, 7]]]];
    const SEQUENCE: [u32; 2] = [0, 0];
    const TARGET: [(u32, f64); 2] = [(0, 0.3), (1, 0.7)];
    const SNAPSHOT: &str = "dynamic-scm-panel";

    fn unit_rows(unit: usize) -> Vec<(u32, u32, u32, u32, f64)> {
        let shift: i64 = if unit.is_multiple_of(2) { 2 } else { -2 };
        let mut rows = Vec::new();
        for s0 in 0..2_usize {
            for a1 in 0..2_usize {
                let n_one = 20 * P_L1[s0][a1];
                for l in 0..2_usize {
                    let n_l = if l == 1 { n_one } else { 200 - n_one };
                    for a2 in 0..2_usize {
                        let n_cell = n_l / 2;
                        let ones = n_cell / 10 * (M10[s0][a1][l][a2] + shift) as u64;
                        for k in 0..n_cell {
                            let y = if k < ones { 1.0 } else { 0.0 };
                            rows.push((s0 as u32, a1 as u32, l as u32, a2 as u32, y));
                        }
                    }
                }
            }
        }
        rows
    }

    fn units(count: usize) -> Vec<UnitHistories> {
        (0..count)
            .map(|unit| UnitHistories {
                unit_id: unit as u64,
                histories: unit_rows(unit)
                    .into_iter()
                    .enumerate()
                    .map(|(t, r)| SequenceHistory::two_step(t as u64, r.0, r.1, r.2, r.3, r.4))
                    .collect(),
            })
            .collect()
    }

    fn estimand() -> IntervalEstimand {
        let law =
            InitialStateLaw::new(InitialStatePopulation::Target, "target-state", TARGET.to_vec())
                .unwrap();
        IntervalEstimand::Marginalized(InitialStateSpec::Law(law))
    }

    fn config() -> DependentIntervalConfig {
        DependentIntervalConfig { replicates: 200, seed: 7, ..DependentIntervalConfig::default() }
    }

    fn request() -> TemporalDependentIntervalRequest {
        TemporalDependentIntervalRequest::new(
            SNAPSHOT,
            Some(units(30)),
            SEQUENCE,
            estimand(),
            config(),
        )
    }

    #[test]
    fn the_compiled_temporal_interval_reports_the_enumerated_marginalized_response() {
        antecedent::evidence_unit!("capability", "temporal.temporal_dependent_interval");
        let run = Study::compile_temporal_dependent_interval(request())
            .unwrap()
            .execute(&ctx())
            .expect("reported");
        let scalar = run
            .measured
            .report()
            .scalars
            .iter()
            .find(|scalar| scalar.name == "response")
            .expect("the response scalar");
        // 0.3 * 0.33 + 0.7 * 0.46, enumerated from the SCM tables.
        assert!((scalar.point - 0.421).abs() < 1e-12, "point {}", scalar.point);
        assert!(scalar.lower < 0.421 && 0.421 < scalar.upper);
    }
}

#[cfg(feature = "measurement-internal")]
#[path = "common/measurement.rs"]
mod measurement;

#[cfg(all(feature = "measurement-internal", feature = "development"))]
fn score_choice_point(label: &'static str, product: Option<&'static str>, truth: f64, point: f64) {
    use measurement::{CoverageTally, RecordKey};
    let mut tally = CoverageTally::for_record(
        RecordKey { test: "choice_point_table", dgp: label, interval: "none" },
        measurement::REPORTED_LEVEL,
    )
    .labelled(label);
    // Every label names the choice capability that publishes the point.
    let unit = format!("propagation_chain.choice_{label}");
    tally = tally.measures("capability", &unit).for_product(product.unwrap_or("point_accuracy"));
    // One execution of fixed inputs: an exact fixture, not a success rate over copies.
    tally.bind_validation(
        &measurement::Construction {
            query: "Choice".to_owned(),
            graph_class: "NotApplicable".to_owned(),
            structure: "fixed".to_owned(),
            modality: "exact".to_owned(),
            inference: "Bayesian".to_owned(),
            estimator: String::new(),
            interval_method: "none".to_owned(),
            se_kind: String::new(),
            dependence: "iid".to_owned(),
            posterior: String::new(),
            functional: "point_accuracy".to_owned(),
            identification: "point".to_owned(),
            reported_level: measurement::REPORTED_LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        measurement::ScopeFacts {
            row_count: 1,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&point, (point - truth).abs() < 1e-6);
    tally.assert_exact_fixture("fixture point");
}

#[cfg(all(feature = "measurement-internal", feature = "development"))]
#[doc = "antecedent-measurement-group 1967 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_pooled_posterior point_accuracy cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.pooled_posterior"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_pooled_stopping point_accuracy cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.pooled_stopping"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_hierarchical_posterior point_accuracy cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.hierarchical_posterior"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_hierarchical_stopping point_accuracy cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.hierarchical_stopping"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_operating_characteristics choice_inference.operating_characteristics.product.1 cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.operating_characteristics"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_pooled_study_ranking choice_inference.pooled_study_ranking.product.1 cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.pooled_study_ranking"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.choice_hierarchical_study_ranking choice_inference.hierarchical_study_ranking.product.1 cov.choice.not_applicable.bayesian.none.l95.choice_point_table.v2_validation_not_applicable.hierarchical_study_ranking"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn choice_point_table() {
    for (label, product, truth, point) in choice::published_choice_points() {
        score_choice_point(label, product, truth, point);
    }
}

/// The choice-share credible interval over prior-predictive replicates of the choice study.
///
/// Each replicate draws the option shares from the study's own prior and the respondents from
/// those shares ([`choice::drawn_choice_share_interval`]), so the published interval is scored
/// against a generating truth that varies with the replicate, two-sided at its reported level.
/// The count-fitted, cohort-mean, Thompson and dependent temporal intervals are measured by their
/// allocated studies; a fixed fixture repeated is not a coverage measurement of any of them.
#[cfg(all(feature = "measurement-internal", feature = "development"))]
#[doc = "antecedent-measurement-group 1968 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.choice_result_interval ~ cov.choice.not_applicable.bayesian.posterior_quantile.l95.compiled_interval_table.v2_validation_not_applicable.choice_share"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn compiled_interval_table() {
    use measurement::{CoverageTally, RecordKey, grid_seed, map_replicates, n_sim, stream_seed};
    const UNIT: &str = "design_based.choice_result_interval";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "compiled_interval_table",
            dgp: "dirichlet_prior_predictive_choice_shares",
            interval: "posterior_quantile",
        },
        measurement::REPORTED_LEVEL,
    )
    .labelled("choice_share")
    .measures("capability", UNIT);
    let respondents = measurement::SampleGrid::STANDARD.n(30);
    let runs = map_replicates(n_sim(), |replicate| {
        choice::drawn_choice_share_interval(grid_seed(stream_seed(0x1968, replicate)), respondents)
    });
    for drawn in &runs {
        let Some((truth, lower, upper)) = *drawn else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &measurement::Construction {
                query: "Choice".to_owned(),
                graph_class: "NotApplicable".to_owned(),
                structure: "fixed".to_owned(),
                modality: "exact".to_owned(),
                inference: "Bayesian".to_owned(),
                estimator: String::new(),
                interval_method: "posterior_quantile".to_owned(),
                se_kind: String::new(),
                dependence: "iid".to_owned(),
                posterior: String::new(),
                functional: String::new(),
                identification: "point".to_owned(),
                reported_level: measurement::REPORTED_LEVEL,
                unit: Some(format!("capability\t{UNIT}")),
            },
            measurement::ScopeFacts {
                row_count: respondents as u64,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some((lower, upper)), truth);
    }
    tally.assert();
}
