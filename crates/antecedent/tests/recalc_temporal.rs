//! Checked whole-history recalculation against an independently enumerated longitudinal SCM.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::recalc_receipt::{RecalcRequestCode, RecalcRunError};
use antecedent::analysis::recalc_temporal::{
    TemporalFunctional, TemporalHistoryWire, TemporalOutcome, TemporalRequest, TemporalSession,
    TemporalUnitWire, execute_temporal_with_receipt,
};
use antecedent::analysis::recalc_temporal::{TemporalRunError, consume_temporal_recalc_artifact};
use antecedent_core::ExecutionContext;
use antecedent_core::recalc::ResumeContext;
use antecedent_expr::execution_counts::count_static_work;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(731)
}
fn pin(group: &str, key: &str) -> f64 {
    let oracle: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/recalculation/temporal_history/expected.json"
    ))
    .unwrap();
    oracle[group][key].as_f64().unwrap()
}
fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-10, "{actual} versus {expected}");
}
// Exogenous UL is uniform on 0..4, UY uniform on 0..20. Each unit supplies
// two identical histories: treating those histories as independent is incorrect.
fn request(functional: TemporalFunctional) -> TemporalRequest {
    let mut units = Vec::new();
    for s0 in 0..2 {
        for a1 in 0..2 {
            for a2 in 0..2 {
                for ul in 0..4 {
                    for uy in 0..20 {
                        let l2 = u32::from(ul < s0 + a1 + 1);
                        let y = f64::from(uy < 2 + 4 * a1 + 3 * l2 + 5 * a2 + 2 * s0 + 2 * s0 * a1);
                        let history = TemporalHistoryWire::two_step(0, s0, a1, l2, a2, y);
                        units.push(TemporalUnitWire {
                            unit_id: u64::try_from(units.len()).unwrap(),
                            histories: vec![
                                history.clone(),
                                TemporalHistoryWire { time_id: 2, ..history },
                            ],
                        });
                    }
                }
            }
        }
    }
    TemporalRequest {
        edges: vec![(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)],
        bidirected: vec![],
        selection_targets: vec![0],
        horizon: 2,
        lag_alignment: vec![0, 1, 2, 2, 2],
        period: (0, 5),
        units,
        snapshot_id: "enumerated-dependent-source".into(),
        initial_state: [0.2, 0.8],
        initial_state_id: "given-target-law".into(),
        functional,
        benefit_per_unit: 2.,
        cost: 0.5,
    }
}
fn effect() -> TemporalRequest {
    request(TemporalFunctional::Effect { active: vec![1, 1], control: vec![0, 0] })
}
// Integrate the structural conditional probabilities, without invoking either engine.
fn mean(a1: f64, a2: f64, p1: f64) -> f64 {
    0.1375 + 0.2375 * a1 + 0.25 * a2 + 0.1375 * p1 + 0.1 * p1 * a1
}
fn run(session: &mut TemporalSession, request: &TemporalRequest) -> TemporalOutcome {
    let ((result, measured), checks) =
        antecedent_identify::execution_counts::count_checked_identifications(|| {
            count_static_work(|| execute_temporal_with_receipt(session, request, &ctx()))
        });
    let result = result.unwrap();
    let totals = result.recalc.receipt.totals();
    assert_eq!(totals.identifications, checks);
    assert_eq!(totals.factor_builds, measured.factor_builds);
    assert_eq!(totals.program_compilations, measured.program_compilations);
    assert_eq!(totals.provider_bindings, measured.provider_bindings);
    assert_eq!(totals.factor_evaluations, measured.factor_evaluations);
    assert_eq!(totals.integrations, measured.integrations);
    assert_eq!(totals.provider_calls, measured.provider_calls);
    assert_eq!(totals.law_summaries, measured.law_summaries);
    assert_eq!(totals.model_fits, 0);
    assert_eq!(totals.reweights, 0);
    assert!(result.recalc.law.std_error.is_nan());
    result
}

#[test]
fn temporal_history_response_and_effect_match_enumerated_longitudinal_truth() {
    antecedent::evidence_unit!("capability", "propagation_chain.recalculation_temporal");
    for sequence in [[0, 0], [0, 1], [1, 0], [1, 1]] {
        let r = request(TemporalFunctional::Response { sequence: sequence.to_vec() });
        let result = run(&mut TemporalSession::new(), &r);
        close(result.means[0], mean(f64::from(sequence[0]), f64::from(sequence[1]), 0.8));
        close(
            result.means[0],
            pin("target_p1_0_8", &format!("response_{}{}", sequence[0], sequence[1])),
        );
        close(result.recalc.law.ate, result.means[0]);
        assert_eq!(result.recalc.receipt.totals().factor_builds, 2);
        assert!(result.recalc.receipt.totals().integrations > 0);
    }
    let result = run(&mut TemporalSession::new(), &effect());
    close(result.means[0], pin("target_p1_0_8", "response_11"));
    close(result.means[1], pin("target_p1_0_8", "response_00"));
    close(result.recalc.law.ate, pin("target_p1_0_8", "effect_11_vs_00"));
    assert_eq!(result.recalc.receipt.totals().factor_builds, 3);
}

#[test]
fn temporal_history_unchanged_utility_and_initial_law_reuse_actual_source_fits() {
    let r = effect();
    let mut session = TemporalSession::new();
    run(&mut session, &r);
    let source = std::ptr::from_ref(session.source_factor().unwrap());
    let active = std::ptr::from_ref(session.sequence_fit(&[1, 1]).unwrap());
    let unchanged = run(&mut session, &r);
    assert_eq!(unchanged.recalc.receipt.totals().total(), 0);
    let mut utility = r.clone();
    utility.cost = 1.;
    let changed = run(&mut session, &utility);
    close(changed.recalc.decision.net_benefit, 2. * 0.5675 - 1.);
    assert_eq!(changed.recalc.receipt.totals().factor_builds, 0);
    assert_eq!(changed.recalc.receipt.totals().integrations, 0);
    let mut target = utility;
    target.initial_state = [0.75, 0.25];
    target.initial_state_id = "new-given-target-law".into();
    let updated = run(&mut session, &target);
    close(updated.means[0], pin("target_p1_0_25", "response_11"));
    close(updated.means[1], pin("target_p1_0_25", "response_00"));
    close(updated.recalc.law.ate, pin("target_p1_0_25", "effect_11_vs_00"));
    assert_eq!(updated.recalc.receipt.totals().identifications, 0);
    assert_eq!(updated.recalc.receipt.totals().factor_builds, 0);
    assert!(updated.recalc.receipt.totals().integrations > 0);
    assert_eq!(source, std::ptr::from_ref(session.source_factor().unwrap()));
    assert_eq!(active, std::ptr::from_ref(session.sequence_fit(&[1, 1]).unwrap()));
}

#[test]
fn temporal_history_new_sequence_and_new_raw_histories_invalidate_only_real_work() {
    let mut r = effect();
    let mut session = TemporalSession::new();
    run(&mut session, &r);
    let source = std::ptr::from_ref(session.source_factor().unwrap());
    r.functional = TemporalFunctional::Effect { active: vec![1, 0], control: vec![0, 1] };
    let changed = run(&mut session, &r);
    close(changed.recalc.law.ate, 0.0675);
    assert_eq!(changed.recalc.receipt.totals().factor_builds, 2);
    assert_eq!(source, std::ptr::from_ref(session.source_factor().unwrap()));
    r = effect();
    for history in &mut r.units[0].histories {
        history.y = 0.;
    }
    let updated = run(&mut session, &r);
    close(updated.recalc.law.ate, 0.57);
    assert_eq!(updated.recalc.receipt.totals().factor_builds, 3);
    let fresh = run(&mut TemporalSession::new(), &r);
    close(updated.recalc.law.ate, fresh.recalc.law.ate);
    for unit in &mut r.units {
        unit.histories.push(TemporalHistoryWire { time_id: 4, ..unit.histories[0].clone() });
    }
    r.period = (0, 7);
    let appended = run(&mut session, &r);
    assert_eq!(appended.recalc.receipt.totals().factor_builds, 3);
    assert_eq!(appended.recalc.receipt.totals().identifications, 0);
    close(appended.recalc.law.ate, 0.57);
}

#[test]
fn temporal_history_portable_flags_cannot_supply_fits_and_raw_resume_rebuilds() {
    let r = effect();
    let mut producer = TemporalSession::new();
    let expected = run(&mut producer, &r);
    let mut absent = TemporalSession::resume(
        producer.identities().clone(),
        ResumeContext {
            portable_fit: true,
            portable_scores: true,
            scores_snapshot_bound: true,
            supplied_provider: true,
            supplied_data: false,
        },
    );
    let (result, measured) =
        count_static_work(|| execute_temporal_with_receipt(&mut absent, &r, &ctx()));
    assert!(matches!(result, Err(TemporalRunError::Recalc(RecalcRunError::Refused(_)))));
    assert_eq!(measured.factor_builds, 0);
    let mut supplied = TemporalSession::resume(
        producer.identities().clone(),
        ResumeContext { supplied_data: true, ..ResumeContext::default() },
    );
    let rebuilt = run(&mut supplied, &r);
    assert_eq!(rebuilt.recalc.receipt.totals().factor_builds, 3);
    close(expected.recalc.law.ate, rebuilt.recalc.law.ate);
}

#[test]
fn temporal_history_empirical_artifact_is_independently_checked_from_raw_units() {
    let mut producer = TemporalSession::new();
    let r = effect();
    #[cfg(feature = "evidence-trace")]
    let publications = || {
        let path = std::env::var_os(antecedent::support::TRACE_ENV)?;
        let current = std::thread::current();
        let name = current.name().unwrap();
        Some(
            std::fs::read_to_string(path)
                .unwrap_or_default()
                .lines()
                .filter(|line| {
                    // A compiled route publishes `route <binary> <test> <route> <kind> <unit> ...`.
                    let fields = line.split('\t').take(6).collect::<Vec<_>>();
                    matches!(fields.as_slice(), ["route", _, test, _, "capability", "propagation_chain.recalculation_temporal"] if *test == name)
                })
                .count(),
        )
    };
    #[cfg(feature = "evidence-trace")]
    let before = publications();
    let expected = run(&mut producer, &r);
    #[cfg(feature = "evidence-trace")]
    assert_eq!(publications(), before.map(|count| count + 1));
    let bytes = producer.export_result().unwrap();
    let (replayed, measured) =
        count_static_work(|| consume_temporal_recalc_artifact(&bytes, &ctx()));
    let (_, result) = replayed.unwrap();
    close(result.recalc.law.ate, expected.recalc.law.ate);
    assert_eq!(measured.factor_builds, 3);
    assert_eq!(result.recalc.receipt.totals().factor_builds, measured.factor_builds);
    assert!(matches!(
        consume_temporal_recalc_artifact(&bytes[..bytes.len() / 2], &ctx()),
        Err(TemporalRunError::Io(_))
    ));
    let (wrong_seed, measured) = count_static_work(|| {
        consume_temporal_recalc_artifact(&bytes, &ExecutionContext::for_tests(732))
    });
    assert!(matches!(
        wrong_seed,
        Err(TemporalRunError::Recalc(RecalcRunError::Request(
            RecalcRequestCode::TemporalArtifactSeedMismatch
        )))
    ));
    assert_eq!(measured.factor_builds, 0);
    #[cfg(feature = "evidence-trace")]
    assert_eq!(publications(), before.map(|count| count + 1));
}

#[test]
fn temporal_history_resource_window_and_support_refusals_preserve_previous_fit() {
    let r = effect();
    let mut session = TemporalSession::new();
    run(&mut session, &r);
    let source = std::ptr::from_ref(session.source_factor().unwrap());
    let cancelled = ctx();
    cancelled.cancellation.cancel();
    let (result, work) =
        count_static_work(|| execute_temporal_with_receipt(&mut session, &r, &cancelled));
    assert!(matches!(
        result,
        Err(TemporalRunError::Recalc(RecalcRunError::Request(RecalcRequestCode::Cancelled)))
    ));
    assert_eq!(work.factor_builds, 0);
    let mut changed = r.clone();
    changed.units[0].histories[0].y = 0.;
    let mut small = ctx();
    small.set_memory_limit(Some(1));
    let (result, work) =
        count_static_work(|| execute_temporal_with_receipt(&mut session, &changed, &small));
    assert!(matches!(
        result,
        Err(TemporalRunError::Recalc(RecalcRunError::Request(
            RecalcRequestCode::MemoryBudgetExceeded
        )))
    ));
    assert_eq!(work.factor_builds, 0);
    let mut horizon = r.clone();
    horizon.horizon = 3;
    let mut lag = r.clone();
    lag.lag_alignment[2] = 1;
    let mut incomplete_window = r.clone();
    incomplete_window.period.1 = 4;
    let mut missing_units = r.clone();
    missing_units.units.clear();
    let mut unsupported = r.clone();
    unsupported.units[0].histories[0].y = 0.5;
    let mut missing_state = r.clone();
    missing_state.units.retain(|u| u.histories[0].s0 == 0);
    let mut wrong_selection = r.clone();
    wrong_selection.selection_targets = vec![2];
    for (invalid, refusal) in [
        (horizon, antecedent_core::reason_details::temporal_refresh::LAG_ALIGNMENT_CHANGED),
        (lag, antecedent_core::reason_details::temporal_refresh::LAG_ALIGNMENT_CHANGED),
        (incomplete_window, "InvalidTemporalWindow"),
        (missing_units, "InvalidTemporalWindow"),
        (unsupported, "temporal_recalc.binary_history_scope"),
        (missing_state, antecedent_core::reason_details::initial_state::SUPPORT_GAP),
        (wrong_selection, "temporal_initial_shift.source_scope"),
    ] {
        let error = execute_temporal_with_receipt(&mut session, &invalid, &ctx())
            .err()
            .expect("an invalid request is refused");
        assert!(format!("{error:?}").contains(refusal), "{refusal}: {error:?}");
        assert_eq!(source, std::ptr::from_ref(session.source_factor().unwrap()));
        assert_eq!(run(&mut session, &r).recalc.receipt.totals().total(), 0);
    }
}

#[test]
fn temporal_history_artifact_rechecks_resealed_data_and_binds_unit_ownership() {
    use antecedent::analysis::recalc_temporal::TemporalRecalcArtifactWire;
    let mut session = TemporalSession::new();
    run(&mut session, &effect());
    let wire = TemporalRecalcArtifactWire::decode(&session.export_result().unwrap()).unwrap();
    let mut ownership = wire.clone();
    ownership.request.units[0].unit_id = 10000;
    assert!(
        matches!(
            ownership.export(),
            Err(antecedent_io_core::IoError::Refused { code: "invalid_argument", message })
                if message == "temporal_recalc.artifact_invalid: premise/data identity mismatch"
        ),
        "unit ownership is bound by the data digest"
    );
    let mut changed = wire.request.clone();
    for history in &mut changed.units[0].histories {
        history.y = 0.;
    }
    let forged =
        TemporalRecalcArtifactWire::seal(changed, wire.seed, wire.reports.clone(), wire.value)
            .unwrap()
            .export()
            .unwrap();
    let (result, work) = count_static_work(|| consume_temporal_recalc_artifact(&forged, &ctx()));
    assert!(matches!(
        result,
        Err(TemporalRunError::Recalc(RecalcRunError::Request(
            RecalcRequestCode::TemporalArtifactMismatch
        )))
    ));
    assert_eq!(
        work.factor_builds, 3,
        "a resealed envelope must still execute the checked source consumer"
    );
    let mut graph = wire.request.clone();
    graph.edges.retain(|edge| *edge != (0, 4));
    let graph_forgery =
        TemporalRecalcArtifactWire::seal(graph, wire.seed, wire.reports.clone(), wire.value)
            .unwrap()
            .export()
            .unwrap();
    assert!(matches!(
        consume_temporal_recalc_artifact(&graph_forgery, &ctx()),
        Err(TemporalRunError::Recalc(RecalcRunError::Request(
            RecalcRequestCode::TemporalArtifactMismatch
        )))
    ));
    let mut wrong_program = wire.clone();
    wrong_program.reports[0].source_proof.executable_root = 0;
    assert!(matches!(
        consume_temporal_recalc_artifact(&wrong_program.export().unwrap(), &ctx()),
        Err(TemporalRunError::Recalc(RecalcRunError::Request(
            RecalcRequestCode::TemporalArtifactMismatch
        )))
    ));
    let mut wrong_trace = wire.clone();
    wrong_trace.reports[0].source_proof.derivation.clear();
    assert!(matches!(
        consume_temporal_recalc_artifact(&wrong_trace.export().unwrap(), &ctx()),
        Err(TemporalRunError::Recalc(RecalcRunError::Request(
            RecalcRequestCode::TemporalArtifactMismatch
        )))
    ));
}

#[test]
fn temporal_history_source_program_uses_only_reachable_actual_observational_source_leaves() {
    use antecedent::analysis::recalc_temporal::TemporalRecalcArtifactWire;
    use antecedent_expr::{DomainRef, ExprId, ExprNode};
    let mut session = TemporalSession::new();
    run(&mut session, &effect());
    let wire = TemporalRecalcArtifactWire::decode(&session.export_result().unwrap()).unwrap();
    for report in wire.reports {
        let proof = report.source_proof;
        assert_eq!(proof.method, "general_id");
        assert_eq!(proof.population, "source");
        let arena =
            antecedent_io::expr_wire::expr_arena_from_wire(&proof.executable_expression).unwrap();
        let mut pending = vec![ExprId::from_raw(proof.executable_root)];
        let mut visited = std::collections::BTreeSet::new();
        let mut leaves = 0;
        while let Some(id) = pending.pop() {
            if !visited.insert(id.raw()) {
                continue;
            }
            match arena.node(id) {
                ExprNode::Distribution { domain, population, regime, intervention, .. } => {
                    leaves += 1;
                    assert_eq!(*domain, DomainRef::Observational);
                    assert_eq!(arena.population(*population), "source");
                    assert_eq!(*regime, Some(antecedent_core::RegimeId::from_raw(0)));
                    assert!(arena.intervention_assignments(*intervention).is_empty());
                }
                ExprNode::Kernel { body, .. } => pending.push(*body),
                ExprNode::Product(list) => pending.extend(arena.list(*list)),
                ExprNode::SumOut { expr, .. } | ExprNode::IntegralOut { expr, .. } => {
                    pending.push(*expr);
                }
                ExprNode::Ratio { numerator, denominator } => {
                    pending.extend([*numerator, *denominator]);
                }
                _ => panic!("source proof must execute a joint distribution"),
            }
        }
        assert!(leaves > 0);
        assert!(
            visited.len() < arena.len(),
            "original unbound nodes remain inspectable but cannot execute"
        );
    }
}

#[test]
fn temporal_history_uncertainty_rejects_not_measured_scope_and_checks_graph() {
    use antecedent_estimate::temporal_dependent_interval::{
        DependentIntervalConfig, IntervalMethod,
    };
    let r = effect();
    let mut session = TemporalSession::new();
    run(&mut session, &r);
    // The default studentized interval needs exact balanced unit scores, which this panel does
    // not have: that is a refusal of the construction, not of its calibration.
    let unbalanced = session
        .dependent_interval(&DependentIntervalConfig {
            replicates: 20,
            ..DependentIntervalConfig::default()
        })
        .unwrap_err();
    let detail = match &unbalanced {
        TemporalRunError::Estimation(error) => {
            error.coded_refusal().and_then(|(_, message)| message.detail()).map(str::to_owned)
        }
        TemporalRunError::Io(antecedent_io::IoError::Refused { message, .. }) => {
            message.split_once(": ").map(|(detail, _)| detail.to_owned())
        }
        _ => None,
    };
    assert_eq!(
        detail.as_deref(),
        Some(antecedent_core::reason_details::temporal_interval::STUDENTIZED_UNBALANCED),
        "{unbalanced}"
    );
    // A request outside the measured protocol is reported, annotated `not_measured`.
    let reported = session
        .dependent_interval(&DependentIntervalConfig {
            replicates: 20,
            method: IntervalMethod::Percentile,
            ..DependentIntervalConfig::default()
        })
        .expect("the interval is reported");
    assert_eq!(reported.report().calibration, "not_measured");
    let mut confounded = r.clone();
    confounded.bidirected.push((1, 4));
    let (result, work) =
        count_static_work(|| execute_temporal_with_receipt(&mut session, &confounded, &ctx()));
    assert!(
        format!("{:?}", result.as_ref().err()).contains(
            "temporal_initial_shift.source_scope: requires a DAG with selection only at root S0"
        ),
        "the actual checked whole-sequence proof must reject latent action/outcome confounding: {:?}",
        result.as_ref().err()
    );
    assert_eq!(
        work.factor_builds, 0,
        "identification refusal precedes fitting empirical history laws"
    );
    assert_eq!(run(&mut session, &r).recalc.receipt.totals().total(), 0);
}

#[cfg(feature = "measurement-internal")]
#[test]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "percentile indices are bounded by the 20 retained draws"
)]
fn temporal_history_closed_candidate_replays_whole_unit_identities_without_coverage_claim() {
    use antecedent_estimate::temporal_dependent_interval::{
        DependentIntervalConfig, IntervalMethod,
    };
    let r = effect();
    let mut session = TemporalSession::new();
    run(&mut session, &r);
    let config = DependentIntervalConfig {
        method: IntervalMethod::Percentile,
        replicates: 20,
        seed: 901,
        ..DependentIntervalConfig::default()
    };
    let (result, work) = count_static_work(|| session.candidate_interval_internal(&config, &ctx()));
    let result = result.unwrap();
    close(result.point, 0.5675);
    assert_eq!(result.units, 640);
    assert_eq!(result.calibration, "not_measured");
    assert_eq!(result.replicates.len(), 20);
    // A percentile interval uses the original panel and each paired whole-unit draw;
    // unlike BCa, it does not fit delete-one jackknife panels.
    assert_eq!(
        work.factor_builds,
        3 * (1 + u64::try_from(config.replicates).unwrap()),
        "one source joint and two sequence mechanisms for the point and each paired unit draw"
    );
    let mut points = result.replicates.iter().filter_map(|r| r.point).collect::<Vec<_>>();
    assert_eq!(points.len() + result.failed, config.replicates);
    assert!(points.len() >= 2);
    points.sort_by(f64::total_cmp);
    // Type-7 percentile endpoints, evaluated directly from the retained draws.
    let percentile = |p: f64| {
        let position = p * (points.len() - 1) as f64;
        let lo = position.floor() as usize;
        let hi = position.ceil() as usize;
        points[lo] + (points[hi] - points[lo]) * (position - lo as f64)
    };
    let tail = (1.0 - config.level) / 2.0;
    close(result.lower, percentile(tail));
    close(result.upper, percentile(1.0 - tail));
    let replay = session.candidate_interval_internal(&config, &ctx()).unwrap();
    assert_eq!(result, replay);
    let mut relabeled = r.clone();
    relabeled.units[0].unit_id = 10000;
    let mut other = TemporalSession::new();
    run(&mut other, &relabeled);
    let changed = other.candidate_interval_internal(&config, &ctx()).unwrap();
    close(changed.point, result.point);
    assert_ne!(changed.panel_digest, result.panel_digest);
    assert_ne!(changed.replicate_digest(), result.replicate_digest());
    let reported = session.dependent_interval(&config).expect("the interval is reported");
    assert_eq!(reported.report().calibration, "not_measured");
}

#[cfg(feature = "measurement-internal")]
#[test]
fn checked_response_retired_intervals_refuse_before_resampling() {
    use antecedent_estimate::temporal_dependent_interval::{
        DependentIntervalConfig, IntervalMethod,
    };
    let mut session = TemporalSession::new();
    run(&mut session, &request(TemporalFunctional::Response { sequence: vec![0, 0] }));
    for method in [IntervalMethod::Percentile, IntervalMethod::Basic] {
        let config = DependentIntervalConfig {
            method,
            replicates: 20,
            seed: 901,
            ..DependentIntervalConfig::default()
        };
        let (result, work) =
            count_static_work(|| session.candidate_interval_internal(&config, &ctx()));
        let error = result.unwrap_err();
        let detail = match &error {
            TemporalRunError::Estimation(error) => {
                error.coded_refusal().and_then(|(_, message)| message.detail())
            }
            _ => None,
        };
        assert_eq!(
            detail,
            Some(antecedent_core::reason_details::temporal_interval::RETIRED_RESPONSE_METHOD)
        );
        assert_eq!(work.factor_builds, 0);
        assert_eq!(work.factor_evaluations, 0);
    }
}

// The panel size has no fixed limit: a request above the former unit ceiling runs under the
// default context, and a context that does not fund its work refuses it.
#[test]
fn temporal_history_panel_size_is_bounded_by_the_execution_context_only() {
    let base = effect();
    let mut large = base.clone();
    large.units = (0..14)
        .flat_map(|copy| {
            base.units.iter().map(move |unit| TemporalUnitWire {
                unit_id: unit.unit_id + copy * 1_000_000,
                histories: unit.histories.clone(),
            })
        })
        .collect();
    assert!(large.units.len() > 8192);
    let result = run(&mut TemporalSession::new(), &large);
    close(result.means[0], pin("target_p1_0_8", "response_11"));

    let unfunded = ctx().with_composition_work_limit(1);
    let (outcome, work) = count_static_work(|| {
        execute_temporal_with_receipt(&mut TemporalSession::new(), &large, &unfunded)
    });
    assert!(matches!(
        outcome,
        Err(TemporalRunError::Io(antecedent_io::IoError::Refused { code, .. }))
            if code == "execution_resource_limit"
    ));
    assert_eq!(work.factor_builds, 0);
}

// The artifact of a request above the former unit and history ceilings is read back under the
// default context; a context whose byte ceiling is below the artifact's size refuses it as an
// execution resource limit.
#[test]
fn temporal_history_artifact_above_the_former_ceilings_is_bounded_by_the_context_bytes() {
    let base = effect();
    let cells: Vec<TemporalHistoryWire> =
        base.units.iter().map(|unit| unit.histories[0].clone()).collect();
    let mut large = base.clone();
    large.period = (0, 40);
    large.units = (0..14u64)
        .flat_map(|copy| {
            cells.iter().enumerate().map(move |(index, cell)| TemporalUnitWire {
                unit_id: copy * 1_000_000 + index as u64,
                histories: (0..16u64)
                    .map(|step| TemporalHistoryWire { time_id: 2 * step, ..cell.clone() })
                    .collect(),
            })
        })
        .collect();
    assert!(large.units.len() > 8192);
    assert!(large.units.iter().map(|unit| unit.histories.len()).sum::<usize>() > 131_072);
    let mut producer = TemporalSession::new();
    let expected = run(&mut producer, &large);
    let bytes = producer.export_result().unwrap();
    let (_, replayed) = consume_temporal_recalc_artifact(&bytes, &ctx()).unwrap();
    close(replayed.recalc.law.ate, expected.recalc.law.ate);
    let small = ctx().with_memory_limit(Some(u64::try_from(bytes.len() / 2).unwrap()));
    assert!(matches!(
        consume_temporal_recalc_artifact(&bytes, &small),
        Err(TemporalRunError::Io(antecedent_io::IoError::Refused { code, .. }))
            if code == "execution_resource_limit"
    ));
}

// Cancellation is observed before any budget is consulted: a cancelled context with no work or
// memory left reports cancellation, not a resource limit.
#[test]
fn temporal_history_cancellation_precedes_admission() {
    let context = ctx().with_composition_work_limit(1).with_memory_limit(Some(1));
    context.cancellation.cancel();
    let outcome = execute_temporal_with_receipt(&mut TemporalSession::new(), &effect(), &context);
    assert!(matches!(
        outcome,
        Err(TemporalRunError::Recalc(RecalcRunError::Request(RecalcRequestCode::Cancelled)))
    ));
}
