// SPDX-License-Identifier: MIT OR Apache-2.0
//! Public retained execution on the independent panel; no calibration claim.
#[path = "joint_panel_experiment_chain.rs"]
mod experiment_chain;
#[path = "../../../examples/rust/joint_panel_fixture.rs"]
mod fixture;
use antecedent::{Study, analysis::joint_panel::JointPanelFit};
use antecedent_core::ExecutionContext;
use antecedent_estimate::joint_panel::{PanelInference, PanelPrior};

fn exercise_reference_decomposition(
    result: &antecedent::analysis::joint_panel::JointPanelResult,
    ctx: &ExecutionContext,
) {
    use antecedent::analysis::joint_panel::{
        ChangeComponent, DecompositionEndpoint, MechanismPeriodMap, PanelDecompositionRequest,
    };
    let worlds = &result.request().worlds;
    let horizon = worlds[0].horizon();
    let weights = vec![
        1.0 / result.prepared().model_data().groups.len() as f64;
        result.prepared().model_data().groups.len()
    ];
    let request = PanelDecompositionRequest {
        before: DecompositionEndpoint {
            program: worlds[0].program.clone(),
            population_weights: weights.clone(),
        },
        after: DecompositionEndpoint {
            program: worlds[3].program.clone(),
            population_weights: weights,
        },
        time_weights: vec![1.0 / horizon as f64; horizon],
        order: [
            ChangeComponent::Exposure,
            ChangeComponent::Saturation,
            ChangeComponent::Population,
            ChangeComponent::Mechanism,
        ],
    };
    let parameter_periods = match &result.fit {
        JointPanelFit::Invariant(_) => vec![0; horizon],
        JointPanelFit::Varying(_) => (0..horizon).collect(),
    };
    let periods =
        MechanismPeriodMap { before: parameter_periods.clone(), after: parameter_periods };
    let decomposition = result.decompose_reference(&request, &periods, ctx).unwrap();
    let expected = result.point[3]
        .means
        .iter()
        .zip(&result.point[0].means)
        .map(|(a, b)| (a - b) / horizon as f64)
        .sum::<f64>();
    assert!((decomposition.point.total - expected).abs() < 1e-10);
    assert!((decomposition.point.shapley[0] - expected).abs() < 1e-10);
    for j in 1..4 {
        assert!(decomposition.point.shapley[j].abs() < 1e-10);
    }
    for (draw, parent) in decomposition.draws.iter().zip(&result.draws) {
        assert_eq!(draw.is_some(), parent.is_some());
        if let Some(draw) = draw {
            assert!((draw.shapley.iter().sum::<f64>() - draw.total).abs() < 1e-10);
        }
    }
    // The streamed reduction repeats every draw's evaluation, so the posterior-sized law
    // is left to the cheaper estimator-level equality test.
    if decomposition.draws.len() <= 1_000 {
        let streamed = result.decompose_reference_streamed(&request, &periods, ctx).unwrap();
        assert_eq!(streamed.point, decomposition.point);
        assert_eq!(streamed.joint, decomposition.joint_uncertainty());
        assert_eq!(streamed.requested, decomposition.draws.len());
        assert_eq!(streamed.failed, decomposition.draws.iter().filter(|d| d.is_none()).count());
    }
    match &result.fit {
        JointPanelFit::Invariant(_) => {
            assert!(result.decomposition_selection(&decomposition).unwrap().is_none());
        }
        JointPanelFit::Varying(fit) => {
            // Change-point and smoothing selection is carried through the decomposed law:
            // every complete replicate is accounted for under the specification it selected.
            let split = result.decomposition_selection(&decomposition).unwrap().unwrap();
            let complete = decomposition.draws.iter().flatten().count();
            assert_eq!((split.requested, split.complete), (decomposition.draws.len(), complete));
            assert!((split.specifications.iter().map(|s| s.mass).sum::<f64>() - 1.0).abs() < 1e-12);
            assert_eq!(split.specifications.iter().map(|s| s.slots).sum::<usize>(), complete);
            for share in &split.specifications {
                let counted = fit
                    .selection_counts
                    .iter()
                    .find(|(choice, _)| *choice == share.choice)
                    .map(|(_, count)| *count);
                assert_eq!(counted, Some(share.slots));
            }
            for j in 0..4 {
                assert!(split.between_variance[j] >= 0.0 && split.within_variance[j] >= 0.0);
                assert!((0.0..=1.0).contains(&split.selection_share[j]));
            }
            // The fixture's design earns no proof: the finer claim stays model-conditional,
            // no component step is called identified, and the missing design is named.
            let adaptive =
                result.attempt_design_adaptive_reference(&request, &periods, None, ctx).unwrap();
            assert!(!adaptive.is_complete());
            assert!(adaptive.identified_steps.is_empty());
            assert_eq!(adaptive.unidentified_components.len(), 4);
            assert_eq!(adaptive.selection.as_ref(), Some(&split));
            assert!(adaptive.next_designs.iter().any(|step| {
                step.obligation
                    == antecedent::analysis::joint_panel::ReferenceObligation::MissingIdentificationProof
            }));
        }
    }
    let bytes = result.export(ctx).unwrap();
    let independent =
        antecedent_io::joint_panel_artifact::consume_panel_execution(&bytes, ctx).unwrap();
    let replay = independent.program().decompose_reference(&request, &periods, ctx).unwrap();
    assert_eq!(decomposition.point, replay.point);
    assert_eq!(decomposition.draws, replay.draws);
    assert_eq!(result.prepared().fits_performed(), 1);
}

#[test]
fn actual_bayesian_panel_fit_preserves_mixing_diagnostics_and_shared_draw_axes() {
    let ctx = cached_context(20_261_021);
    let data = fixture::source(false);
    let request = fixture::request(
        &data,
        false,
        PanelInference::Bayesian {
            prior: PanelPrior::default(),
            sampler: fixture::engineering_posterior_sampling(),
        },
    );
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    assert_eq!(
        result.numerical_mean_source().unwrap().estimate,
        antecedent_design::decision_eval::MeanEstimate::Frequentist,
    );
    let JointPanelFit::Invariant(fit) = &result.fit else { panic!("invariant mechanism") };
    assert_eq!(result.draws.len(), 8_000);
    assert!(result.draws.iter().any(Option::is_some));
    assert!(fit.diagnostics.max_rhat.is_some());
    assert_eq!(fit.diagnostics.posterior_converged, Some(true), "{:?}", fit.diagnostics);
    assert_eq!(fit.diagnostics.calibration, "not_measured");
    assert!(
        result
            .draws
            .iter()
            .flatten()
            .all(|row| row.len() == 4 && row.iter().all(|response| response.means.len() == 24))
    );
    assert_eq!(prepared.estimate(&ctx).unwrap().point, result.point);
    assert_eq!(prepared.fits_performed(), 1);
    assert!(!prepared.inspect().identification.is_identified_claim());
    exercise_reference_decomposition(&result, &ctx);
    exercise_selected_posterior(&result, &ctx);
    experiment_chain::exercise(&prepared, &result, &ctx);
}

fn lag_zero_terminal_interaction(row: &[antecedent_estimate::joint_panel::PanelResponse]) -> f64 {
    let last = |world: usize| *row[world].means.last().unwrap();
    last(3) - last(1) - last(2) + last(0)
}

/// The lag-zero (static) panel through the Bayesian fit and the experiment-to-decision chain.
///
/// The panel is simulated from a retained known truth (`joint_panel_fixture::lag_zero_truth`)
/// with no carryover and no serial error. The posterior is sampled under the strict policy
/// (four chains, rank-normalized R-hat at most 1.01, bulk and tail ESS at least 400) and must
/// mix under it. The interaction contrast has a closed-form truth,
/// `b_ab * s(4)^2 = 1.5 * (4 / 7)^2`, because the group intercepts, the confounder and the
/// season cancel in the joint minus both marginals plus the reference.
#[test]
fn build_joint_panel_lag_zero_bayesian_chain_mixes_and_recovers_the_known_interaction() {
    let ctx = cached_context(20_261_029);
    let data = fixture::source_lag_zero();
    let request = fixture::request_lag_zero(
        &data,
        PanelInference::Bayesian {
            prior: PanelPrior::default(),
            sampler: fixture::lag_zero_sampling(),
        },
    );
    assert_eq!(request.lag_order, 0);
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    let JointPanelFit::Invariant(fit) = &result.fit else { panic!("invariant mechanism") };
    let diagnostics = &fit.diagnostics;
    let rhat = diagnostics.max_rhat.expect("sampled chains report R-hat");
    let bulk = diagnostics.min_bulk_ess.unwrap();
    let tail = diagnostics.min_tail_ess.unwrap();
    assert!(rhat < 1.01, "R-hat {rhat}");
    assert!(bulk >= 400.0 && tail >= 400.0, "ESS bulk {bulk} tail {tail}");
    assert_eq!(diagnostics.posterior_converged, Some(true), "{diagnostics:?}");
    assert!(diagnostics.optimizer_converged && diagnostics.curvature_available);
    assert_eq!(diagnostics.calibration, "not_measured");
    assert_eq!(result.draws.len(), 100_000);
    assert_eq!(diagnostics.failed_draws, 0);

    // Known answer: the interaction contrast is b_ab * s(4)^2 at every period.
    let truth = fixture::lag_zero_truth();
    let known = truth.interaction * (4.0_f64 / (4.0 + truth.half_saturation)).powi(2);
    assert!((known - 1.5 * 16.0 / 49.0).abs() < 1e-15);
    let draws: Vec<f64> =
        result.draws.iter().flatten().map(|row| lag_zero_terminal_interaction(row)).collect();
    let n = draws.len() as f64;
    let mean = draws.iter().sum::<f64>() / n;
    let sd = (draws.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    assert!(
        (mean - known).abs() < 3.0 * sd,
        "posterior interaction {mean} +- {sd} does not cover the known {known}"
    );
    assert!(sd < 0.5, "the posterior is informative: sd {sd}");
    let point = lag_zero_terminal_interaction(&result.point);
    assert!((point - known).abs() < 3.0 * sd, "point {point} vs known {known}");
    assert_eq!(prepared.fits_performed(), 1);
    experiment_chain::exercise_core(&prepared, &result, &ctx);
}

fn exercise_selected_posterior(
    result: &antecedent::analysis::joint_panel::JointPanelResult,
    ctx: &ExecutionContext,
) {
    use antecedent::analysis::joint_panel::{
        JointPanelContinuousSearchRequest, JointPanelProgramSearchResult,
        JointPanelResponseFunctional, JointPanelScientificScope, JointPanelSearchUncertainty,
    };
    use antecedent_design::{
        decision_contract::{
            ProgramObjective, ProgramSearchContract, ProgramSearchSpace, UtilityExpr,
        },
        program_search::{
            FiniteProgramDomain, ProgramControl, certified::CertificateOptions,
            continuous::ContinuousSearchOptions,
        },
        scientific_source::ScientificSourcePayload,
    };
    let request = result.request();
    let base = &request.worlds[0];
    let mut initial = Vec::new();
    let mut controls = Vec::new();
    for (channel, variable) in base.program.channels.iter().zip(&request.columns.channels) {
        for (period, value) in channel.values.iter().copied().enumerate() {
            initial.push(value);
            controls.push(ProgramControl {
                variable: *variable,
                offset: i32::try_from(period).unwrap(),
                lower: value,
                upper: value,
                unit_cost: 0.0,
            });
        }
    }
    let searched = result
        .search_program(
            JointPanelContinuousSearchRequest {
                base_world: base.world,
                scope: JointPanelScientificScope::ModelConditional,
                functional: JointPanelResponseFunctional::TerminalMean,
                uncertainty: JointPanelSearchUncertainty::AlignedLaw,
                contract: ProgramSearchContract {
                    space: ProgramSearchSpace {
                        id: "selected_posterior_response".into(),
                        variables: vec!["response".into()],
                    },
                    objective: ProgramObjective::ExpectedUtility(UtilityExpr::Input(0)),
                    constraints: vec![],
                },
                domain: FiniteProgramDomain { controls, budget: None, restrictions: vec![] },
                utility_units: "outcome".into(),
                initial,
                options: ContinuousSearchOptions {
                    max_evaluations: 1,
                    max_iterations: 1,
                    initial_step: 0.5,
                    step_tolerance: 1e-6,
                    objective_tolerance: 0.0,
                },
            },
            CertificateOptions { absolute_gap: 0.001, max_splits: 0 },
            ctx,
        )
        .unwrap();
    let JointPanelProgramSearchResult::BestFound { result: searched, .. } = searched else {
        panic!("the point-response certificate must not substitute for a posterior objective")
    };
    let source = searched.best_source.unwrap();
    let ScientificSourcePayload::Law(law) = source.as_numerical_source() else {
        panic!("selected program must retain the genuine complete posterior")
    };
    assert_eq!(
        law.metadata().identity.semantic,
        antecedent_io::quantity_wire::DistributionMeaningWire::CausalFunctionalPosterior
    );
    assert_eq!(law.draws().len(), result.draws.len());
    for (value, original) in law.draws().iter().zip(&result.draws) {
        assert!((value - original.as_ref().unwrap()[0].means.last().unwrap()).abs() < 1e-12);
    }
    assert!(!searched.search.global_certificate);
}

fn cached_context(seed: u64) -> ExecutionContext {
    // Four threads let the sampler's chains overlap; the draws do not depend on the budget.
    let mut ctx = ExecutionContext::for_tests(seed)
        .with_admission(antecedent_core::execution::AdmissionPool::fixed(4, u64::MAX));
    ctx.parallelism =
        antecedent_core::Parallelism::bounded(antecedent_core::NonZeroThreadCount::new(4).unwrap());
    ctx.cache_policy = antecedent_core::execution::CachePolicy::enabled(None);
    ctx
}

fn temporal_frame_spec() -> antecedent_estimate::joint_panel::time_varying::TemporalPanelSpec {
    use antecedent_estimate::joint_panel::time_varying::{PanelMeanParameter, TemporalPanelSpec};
    TemporalPanelSpec {
        varying: vec![PanelMeanParameter::Interaction { id: "ab".into() }],
        change_points: vec![8, 12, 16],
        minimum_segment: 4,
        weak_change_gap: 4.0,
        smooth_knots: vec![0, 8, 16, 23],
        smoothing: vec![1.0],
        path_prior_sd: 1.0,
    }
}

/// Reference worlds chosen on the time-varying fit: the early and the late fitted mechanism
/// periods stand for the before and after worlds of one unchanged program. The component
/// blocks are checked against arithmetic that does not use the decomposition owner: the
/// retained world responses, the efficiency of the exact orderings, antisymmetry under
/// swapping the endpoints, and invariance of every hybrid that does not take the changed block.
fn exercise_temporal_reference_worlds(
    result: &antecedent::analysis::joint_panel::JointPanelResult,
    ctx: &ExecutionContext,
) {
    use antecedent::analysis::joint_panel::{
        ChangeComponent, DecompositionEndpoint, MechanismPeriodMap, PanelDecompositionRequest,
    };
    let JointPanelFit::Varying(fit) = &result.fit else { panic!("time-varying fit") };
    let worlds = &result.request().worlds;
    let horizon = worlds[0].horizon();
    let groups = result.prepared().model_data().groups.len();
    let weights = vec![1.0 / groups as f64; groups];
    let endpoint = |index: usize| DecompositionEndpoint {
        program: worlds[index].program.clone(),
        population_weights: weights.clone(),
    };
    let mut terminal = vec![0.0; horizon];
    terminal[horizon - 1] = 1.0;
    let order = [
        ChangeComponent::Exposure,
        ChangeComponent::Saturation,
        ChangeComponent::Population,
        ChangeComponent::Mechanism,
    ];
    let request = |before: usize, after: usize| PanelDecompositionRequest {
        before: endpoint(before),
        after: endpoint(after),
        time_weights: terminal.clone(),
        order,
    };
    let identity: Vec<usize> = (0..horizon).collect();
    // The late-period mechanism replaces the early one at every response period.
    let early = vec![0; horizon];
    let late = vec![horizon - 1; horizon];
    let changed = MechanismPeriodMap { before: early.clone(), after: late.clone() };
    let same = MechanismPeriodMap { before: identity.clone(), after: identity.clone() };
    let forward = result.decompose_reference(&request(0, 3), &changed, ctx).unwrap();
    let swapped = result
        .decompose_reference(
            &request(3, 0),
            &MechanismPeriodMap { before: late.clone(), after: early.clone() },
            ctx,
        )
        .unwrap();
    let held = result.decompose_reference(&request(0, 3), &same, ctx).unwrap();
    assert_eq!(forward.draws.len(), result.draws.len(), "no slot is dropped or renumbered");
    let check = |a: &antecedent::analysis::joint_panel::ReferenceDecomposition,
                 b: &antecedent::analysis::joint_panel::ReferenceDecomposition| {
        assert!((a.shapley.iter().sum::<f64>() - a.total).abs() < 1e-9, "efficiency");
        assert!((a.total + b.total).abs() < 1e-9, "swapping the endpoints negates the total");
        for j in 0..4 {
            assert!((a.shapley[j] + b.shapley[j]).abs() < 1e-9, "antisymmetry");
        }
        // Complementing every block of a hybrid is the same world seen from the other endpoint.
        for mask in 0..16usize {
            assert!((a.hybrids[mask] - b.hybrids[mask ^ 15]).abs() < 1e-9, "hybrid {mask}");
        }
    };
    check(&forward.point, &swapped.point);
    for (f, s) in forward.draws.iter().zip(&swapped.draws) {
        assert_eq!(f.is_some(), s.is_some());
        if let (Some(f), Some(s)) = (f, s) {
            check(f, s);
        }
    }
    // Independent of the owner: the fit's own point worlds. With the identity map and an
    // exposure-only endpoint change the all-after hybrid is the fitted terminal response.
    let terminal_of = |world: usize| *result.point[world].means.last().unwrap();
    assert!((held.point.hybrids[0] - terminal_of(0)).abs() < 1e-9);
    assert!((held.point.hybrids[15] - terminal_of(3)).abs() < 1e-9);
    // The change block moves the response exactly when the fitted early and late periods differ.
    let early_p = &fit.point.parameters[0];
    let late_p = &fit.point.parameters[horizon - 1];
    let moved = format!("{early_p:?}") != format!("{late_p:?}");
    let mechanism_effect = forward.point.hybrids[8] - forward.point.hybrids[0];
    if !moved {
        assert!(mechanism_effect.abs() < 1e-9, "an unchanged mechanism has no change effect");
    }
    // The change-point/smoothing selection is carried through the decomposed law.
    let split = result.decomposition_selection(&forward).unwrap().unwrap();
    let complete = forward.draws.iter().flatten().count();
    assert_eq!((split.requested, split.complete), (forward.draws.len(), complete));
    assert_eq!(split.specifications.iter().map(|s| s.slots).sum::<usize>(), complete);
    assert!((split.specifications.iter().map(|s| s.mass).sum::<f64>() - 1.0).abs() < 1e-12);
    // This design earns no proof of the mechanism block: the finer claim is executed as
    // model-conditional and names the next design instead of calling any step identified.
    let adaptive =
        result.attempt_design_adaptive_reference(&request(0, 3), &changed, None, ctx).unwrap();
    assert!(!adaptive.is_complete() && adaptive.identified_steps.is_empty());
    assert!(adaptive.next_designs.iter().any(|step| {
        step.obligation
            == antecedent::analysis::joint_panel::ReferenceObligation::MissingIdentificationProof
    }));
}

#[test]
fn temporal_frequentist_frame_decomposes_on_reference_worlds_and_translates_experiments() {
    let ctx = cached_context(20_261_041);
    let data = fixture::source(false);
    let mut request = fixture::request(&data, false, PanelInference::Frequentist { draws: 8 });
    request.temporal = Some(temporal_frame_spec());
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    let JointPanelFit::Varying(fit) = &result.fit else { panic!("retained temporal program") };
    assert_eq!(fit.calibration, "not_measured");
    assert!(result.draws.iter().flatten().count() > 0);
    assert!(!prepared.inspect().identification.is_identified_claim());
    exercise_reference_decomposition(&result, &ctx);
    exercise_temporal_reference_worlds(&result, &ctx);
    experiment_chain::exercise_frequentist_boundary(&prepared, &result, &ctx);
}

#[test]
fn temporal_bayesian_frame_decomposes_on_reference_worlds_and_translates_experiments() {
    let ctx = cached_context(20_261_042);
    let data = fixture::source(false);
    // Effort and thresholds are stated for a deliberately small debug-time panel; they do not
    // change the production defaults, and the fit keeps its own convergence verdict.
    let sampler = antecedent_estimate::joint_panel::PanelSamplingOptions {
        chains: 2,
        warmup: 512,
        draws: 512,
        // This routing fixture must retain enough movement for both CDF-tail
        // indicators. Keep the diagnostic thresholds, and increase effort
        // rather than treating a zero tail ESS as converged.
        proposal_scale: 0.01,
        max_rhat: 5.0,
        min_ess: 1.0,
    };
    let mut request = fixture::request(
        &data,
        false,
        PanelInference::Bayesian { prior: PanelPrior::default(), sampler },
    );
    request.temporal = Some(temporal_frame_spec());
    let prepared = Study::prepare_joint_panel(data, request, &ctx).unwrap();
    let result = prepared.estimate(&ctx).unwrap();
    let JointPanelFit::Varying(fit) = &result.fit else { panic!("retained temporal program") };
    assert_eq!(result.draws.len(), 1024);
    assert!(fit.posterior_diagnostics.is_some());
    assert_eq!(
        fit.posterior_converged,
        Some(true),
        "experimental updating requires the declared diagnostics: {:?}",
        fit.posterior_diagnostics
    );
    assert!(!prepared.inspect().identification.is_identified_claim());
    exercise_reference_decomposition(&result, &ctx);
    exercise_temporal_reference_worlds(&result, &ctx);
    experiment_chain::exercise(&prepared, &result, &ctx);
}

mod gaussian_restriction {}

fn panel_for_excursion_bridge(
    ctx: &ExecutionContext,
) -> antecedent::PreparedStudy<antecedent::analysis::joint_panel::JointPanelState> {
    let data = fixture::source_lag_zero();
    let sampler = antecedent_estimate::joint_panel::PanelSamplingOptions {
        chains: 2,
        warmup: 20,
        draws: 128,
        max_rhat: 1.0e6,
        min_ess: 1.0,
        ..antecedent_estimate::joint_panel::PanelSamplingOptions::default()
    };
    let request = fixture::request_lag_zero(
        &data,
        PanelInference::Bayesian { prior: PanelPrior::default(), sampler },
    );
    Study::prepare_joint_panel(data, request, ctx).unwrap()
}

#[test]
fn compiled_excursion_bridge_preserves_source_and_current_authority() {
    antecedent::evidence_unit!("capability", "design_based.excursion_panel_bridge");
    let ctx = cached_context(20_261_029);
    let prepared = panel_for_excursion_bridge(&ctx);
    let result = prepared.estimate(&ctx).unwrap();
    experiment_chain::verify_compiled_excursion_update(&result, &ctx);
    experiment_chain::verify_joint_pairs_update(&result, &ctx);
    experiment_chain::verify_joint_conditioning(&prepared, &result, &ctx);
}

#[test]
fn retained_excursion_bridge_matches_the_independent_bivariate_likelihood() {
    antecedent::evidence_unit!("capability", "design_based.joint_excursion_panel_bridge");
    let ctx = cached_context(20_261_029);
    let result = panel_for_excursion_bridge(&ctx).estimate(&ctx).unwrap();
    experiment_chain::verify_joint_excursion_update(&result, &ctx);
}
