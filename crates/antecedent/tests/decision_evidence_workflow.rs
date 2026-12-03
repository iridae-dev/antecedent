//! Maintained end-to-end decision-evidence workflow: a cluster-randomized experiment with a
//! limited number of independent clusters, three related outcomes, a nonlinear margin, and the
//! decision classified as robust, assumption-dependent or unresolved.
#![allow(clippy::cast_precision_loss, reason = "small deterministic fixtures")]
#![allow(
    deprecated,
    reason = "compares the deprecated direct joint cluster kernels with the compiled source"
)]

use antecedent::decision_evidence::*;

const ROWS_PER_CLUSTER: usize = 12;

/// Deterministic cluster-level shocks shared by every outcome of a cluster, so the outcomes
/// are dependent through the clusters (a cluster that buys more also buys larger baskets).
fn shock(cluster: usize, salt: f64) -> f64 {
    ((cluster as f64 + 1.0) * 12.9898 + salt).sin() * 0.5
}

struct Fixture {
    totals: [Vec<f64>; 3],
    assigned: Vec<bool>,
    rows: usize,
}

fn fixture(clusters: usize) -> Fixture {
    let assigned: Vec<bool> = (0..clusters).map(|c| c % 2 == 0).collect();
    let mut totals = [vec![], vec![], vec![]];
    for (c, treated) in assigned.iter().enumerate() {
        let u = shock(c, 0.0);
        let (mut f, mut v, mut k) = (0.0, 0.0, 0.0);
        for r in 0..ROWS_PER_CLUSTER {
            let row_noise = ((c * 31 + r * 17) as f64 * 0.7).sin() * 0.2;
            f += 2.0 + if *treated { 0.3 } else { 0.0 } + 0.6 * u + row_noise;
            v += 10.0 + if *treated { 1.0 } else { 0.0 } + 2.0 * u + 0.5 * row_noise;
            k += 6.0 + 0.1 * shock(c, 3.0);
        }
        totals[0].push(f);
        totals[1].push(v);
        totals[2].push(k);
    }
    Fixture { totals, assigned, rows: clusters * ROWS_PER_CLUSTER }
}

fn components() -> Vec<OutcomeComponent> {
    [("frequency", "orders"), ("value", "usd"), ("cost", "usd")]
        .iter()
        .map(|(n, u)| OutcomeComponent {
            name: (*n).into(),
            variable_id: format!("outcome.{n}"),
            units: (*u).into(),
        })
        .collect()
}

fn request() -> Request {
    Request {
        population_id: "active_customers".into(),
        treated_regime_id: "free_shipping".into(),
        control_regime_id: "standard_shipping".into(),
        horizon: 4,
        target: Target::ExperimentalContrast,
    }
}

/// margin per customer = orders * (basket value - unit cost)
fn margin(cost: InputBinding) -> DerivedQuantity {
    DerivedQuantity {
        name: "margin_per_customer".into(),
        units: "usd".into(),
        expr: UtilityExpr::product(
            UtilityExpr::Input(0),
            UtilityExpr::difference(UtilityExpr::Input(1), UtilityExpr::Input(2)),
        ),
        inputs: vec![
            InputBinding::Measured("frequency".into()),
            InputBinding::Measured("value".into()),
            cost,
        ],
    }
}

fn frame(threshold: f64) -> DecisionFrame {
    DecisionFrame {
        treated_action: "launch_free_shipping".into(),
        control_action: "keep_standard".into(),
        threshold,
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn switchback_uses_independent_sequences_and_preserves_period_identity() {
    antecedent::evidence_unit!("capability", "design_based.switchback_evidence");
    let nseq = 40;
    let periods = 4;
    let design = compile_joint_switchback(JointSwitchbackDesign {
        sequence_ids: (0..nseq)
            .flat_map(|s| (0..periods).map(move |_| format!("seq-{s}")))
            .collect(),
        period_ids: (0..nseq).flat_map(|_| (0..periods).map(|p| format!("period-{p}"))).collect(),
        treatment_probabilities: vec![0.5; nseq * periods],
        no_carryover_assumption_id: "carryover-zero".into(),
        washout_rule_id: "washout-zero".into(),
        washout_periods: 0,
        independent_sequences_assumption_id: "sequences-independent".into(),
        consistency_assumption_id: "consistency".into(),
    })
    .unwrap();
    let assigned: Vec<bool> =
        (0..nseq * periods).map(|i| (i + (i / periods) % 3) % 2 == 0).collect();
    let y0: Vec<f64> = (0..nseq * periods)
        .map(|i| {
            2.0 + (i / periods) as f64 * 0.02
                + if assigned[i] { 0.3 + 0.02 * ((i / periods) as f64).sin() } else { 0.0 }
        })
        .collect();
    let y1: Vec<f64> = (0..nseq * periods)
        .map(|i| 4.0 + (i / periods) as f64 * 0.01 + if assigned[i] { 0.5 } else { 0.0 })
        .collect();
    let components = ["frequency", "value"]
        .into_iter()
        .map(|n| OutcomeComponent { name: n.into(), variable_id: n.into(), units: "u".into() })
        .collect();
    let ctx = antecedent_core::ExecutionContext::for_tests(42);
    let bound = compile_and_evidence_from_joint_switchback(
        &design,
        &[&y0, &y1],
        &assigned,
        "switchback",
        "pop",
        ("t", "c"),
        1,
        components,
        Exposure::NoBetweenUnitInterference { assumption_id: "no-interference".into() },
        &ctx,
    )
    .unwrap();
    let ev = bound.numerical_evidence();
    assert_eq!(ev.design.treated_units, nseq);
    let Dependence::JointArms { covariance } = &ev.dependence else {
        panic!("joint arms required")
    };
    // Independent arithmetic reference: sequence-level HT contrast scores and their sample
    // cross covariance. This checks the polarization-based joint estimator, not only a diagonal.
    let score = |y: &[f64], s: usize| {
        (0..periods)
            .map(|p| {
                let i = s * periods + p;
                if assigned[i] { 2.0 * y[i] } else { -2.0 * y[i] }
            })
            .sum::<f64>()
            / periods as f64
    };
    let scores0: Vec<_> = (0..nseq).map(|s| score(&y0, s)).collect();
    let scores1: Vec<_> = (0..nseq).map(|s| score(&y1, s)).collect();
    let mean0 = scores0.iter().sum::<f64>() / nseq as f64;
    let mean1 = scores1.iter().sum::<f64>() / nseq as f64;
    let reference =
        scores0.iter().zip(&scores1).map(|(a, b)| (a - mean0) * (b - mean1)).sum::<f64>()
            / (nseq * (nseq - 1)) as f64;
    let actual = covariance[1] - covariance[3] - covariance[9] + covariance[11];
    assert!((reference - actual).abs() < 1e-10);
    let req = Request {
        population_id: "pop".into(),
        treated_regime_id: "t".into(),
        control_regime_id: "c".into(),
        horizon: 1,
        target: Target::ExperimentalContrast,
    };
    let q = DerivedQuantity {
        name: "margin".into(),
        units: "u".into(),
        expr: UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Input(1)),
        inputs: vec![
            InputBinding::Measured("frequency".into()),
            InputBinding::Measured("value".into()),
        ],
    };
    assert!(derive(ev, &req, &q).unwrap().sampling.is_some());
    let single = DerivedQuantity {
        name: "frequency-effect".into(),
        units: "u".into(),
        expr: UtilityExpr::Input(0),
        inputs: vec![InputBinding::Measured("frequency".into())],
    };
    let joint = derive(ev, &req, &single).unwrap();
    let ids: Vec<&str> = design.design.sequence_ids.iter().map(String::as_str).collect();
    let marginal = antecedent_estimate::switchback::switchback_itt(
        &y0,
        &assigned,
        &design.design.treatment_probabilities,
        &ids,
    )
    .unwrap();
    assert!((joint.contrast.unwrap() - marginal.effect).abs() < 1e-10);
    let interval = joint.sampling.unwrap();
    assert!((interval.standard_error.powi(2) - marginal.variance).abs() < 1e-10);
    let marginal_interval = marginal.interval_95.unwrap();
    assert!((interval.lower - marginal_interval[0]).abs() < 1e-10);
    assert!((interval.upper - marginal_interval[1]).abs() < 1e-10);
    let mut bad = design.design.clone();
    bad.period_ids[1] = bad.period_ids[0].clone();
    assert!(compile_joint_switchback(bad).is_err());
    let mut nonzero_washout = design.design.clone();
    nonzero_washout.washout_periods = 1;
    assert!(compile_joint_switchback(nonzero_washout).is_err());
    let mut sparse = design.design.clone();
    sparse.sequence_ids.truncate(20 * periods);
    sparse.period_ids.truncate(20 * periods);
    sparse.treatment_probabilities.truncate(20 * periods);
    assert!(compile_joint_switchback(sparse).is_err());
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn observational_whole_regime_reuses_gformula_and_keeps_missing_joint_uncertainty() {
    use antecedent_estimate::temporal_design::{
        dense_labels,
        regime::{RegimeMethod, RegimePanel, RegimeRows, StaticRegimes, regime_point_estimate},
    };
    antecedent::evidence_unit!("capability", "design_based.joint_static_regime_evidence");
    let units = 120;
    let periods = 2;
    let n = units * periods;
    let unit_ids: Vec<String> =
        (0..units).flat_map(|u| (0..periods).map(move |_| format!("u-{u}"))).collect();
    let period: Vec<i64> = (0..units).flat_map(|_| [0, 1]).collect();
    let assignment: Vec<bool> = (0..units).flat_map(|u| [u % 2 == 0, (u / 2) % 2 == 0]).collect();
    let confounder: Vec<f64> = (0..n)
        .map(|i| ((i / periods) as f64 * (0.13 + 0.04 * (i % periods) as f64)).sin())
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let u = i / periods;
            1.0 + 0.5 * confounder[i]
                + 0.03 * ((u * 17 + i % periods * 7) % 13) as f64
                + if assignment[u * 2] { 1.0 } else { 0.0 }
                + if i % periods == 1 && assignment[u * 2 + 1] { 2.0 } else { 0.0 }
        })
        .collect();
    let design = JointStaticRegimeDesign {
        unit_ids: unit_ids.clone(),
        periods: period.clone(),
        realized_assignment: assignment.clone(),
        confounder_ids: vec!["history".into()],
        active_path: vec![true, true],
        reference_path: vec![false, false],
        method: "g_formula".into(),
        min_probability: 0.05,
        positivity_assumption_id: "positivity".into(),
        exchangeability_assumption_id: "exchangeability".into(),
        consistency_assumption_id: "consistency".into(),
        followup_assumption_id: "complete".into(),
        model_assumption_id: "specified-model".into(),
    };
    let compiled = compile_joint_static_regime(design).unwrap();
    let components = vec![OutcomeComponent {
        name: "value".into(),
        variable_id: "value".into(),
        units: "u".into(),
    }];
    let ev = evidence_from_joint_static_regime(
        &compiled,
        &[&y],
        std::slice::from_ref(&confounder),
        "history-study",
        "pop",
        ("active", "reference"),
        components,
        Exposure::NoBetweenUnitInterference { assumption_id: "no-spill".into() },
    )
    .unwrap();
    let request = Request {
        population_id: "pop".into(),
        treated_regime_id: "active".into(),
        control_regime_id: "reference".into(),
        horizon: 2,
        target: Target::Regime {
            periods: 2,
            exchangeability_assumption_id: "exchangeability".into(),
        },
    };
    let q = DerivedQuantity {
        name: "regime-value".into(),
        units: "u".into(),
        expr: UtilityExpr::Input(0),
        inputs: vec![InputBinding::Measured("value".into())],
    };
    let result = derive(&ev, &request, &q).unwrap();
    let ctx = antecedent_core::ExecutionContext::for_tests(1);
    let retained = compile_and_evidence_from_joint_static_regime(
        &compiled,
        &[&y],
        std::slice::from_ref(&confounder),
        "history-study",
        "pop",
        ("active", "reference"),
        vec![OutcomeComponent {
            name: "value".into(),
            variable_id: "value".into(),
            units: "u".into(),
        }],
        Exposure::NoBetweenUnitInterference { assumption_id: "no-spill".into() },
        &ctx,
    )
    .unwrap();
    assert_eq!(retained.numerical_evidence(), &ev);
    let artifact = retained.source().export_artifact().unwrap();
    assert_eq!(
        retained.source().prepared().consume_current(&artifact, &ctx).unwrap().law(),
        retained.source().law()
    );
    assert!(result.sampling.is_none());
    assert_eq!(result.unresolved, vec![UnresolvedReason::JointLawMissing]);
    assert!((result.contrast.unwrap() - 3.0).abs() < 0.1);
    let (dense, _) = dense_labels(&unit_ids);
    let panel = RegimePanel::new(RegimeRows {
        unit: &dense,
        period: &period,
        outcome: &y,
        treated: &assignment,
        confounders: std::slice::from_ref(&confounder),
    })
    .unwrap();
    let (reference, _) = regime_point_estimate(
        &panel,
        StaticRegimes { active: &[true, true], reference: &[false, false] },
        RegimeMethod::GFormula,
        0.05,
    )
    .unwrap();
    assert!((result.contrast.unwrap() - reference[0]).abs() < 1e-10);
    assert!(
        matches!(&ev.design_details, Some(DesignDetails::TemporalRegime { observed_minimum_probabilities, .. }) if observed_minimum_probabilities == &[None])
    );
    for (name, method) in [
        ("inverse_probability_weighting", RegimeMethod::InverseProbability),
        ("doubly_robust", RegimeMethod::DoublyRobust),
    ] {
        let mut spec = compiled.design.clone();
        spec.method = name.into();
        let prepared = compile_joint_static_regime(spec).unwrap();
        let estimate = evidence_from_joint_static_regime(
            &prepared,
            &[&y],
            std::slice::from_ref(&confounder),
            "history-study",
            "pop",
            ("active", "reference"),
            vec![OutcomeComponent {
                name: "value".into(),
                variable_id: "value".into(),
                units: "u".into(),
            }],
            Exposure::NoBetweenUnitInterference { assumption_id: "no-spill".into() },
        )
        .unwrap();
        let (expected, _) = regime_point_estimate(
            &panel,
            StaticRegimes { active: &[true, true], reference: &[false, false] },
            method,
            0.05,
        )
        .unwrap();
        assert!(
            (derive(&estimate, &request, &q).unwrap().contrast.unwrap() - expected[0]).abs()
                < 1e-10
        );
        assert!(
            matches!(&estimate.design_details,Some(DesignDetails::TemporalRegime{observed_minimum_probabilities,..}) if observed_minimum_probabilities[0].is_some())
        );
    }
    let mut bad = request.clone();
    bad.target = Target::Excursion { lag: 1, assignment_law_id: "law".into() };
    assert!(derive(&ev, &bad, &q).is_err());
    let decision = decide(&ev, &request, &q, &frame(0.0)).unwrap();
    assert!(matches!(decision.verdict, Verdict::Unresolved { .. }));
    let bridge = TemporalEffectBridge {
        source: TemporalEstimand::StaticRegime {
            active_regime_id: "active".into(),
            reference_regime_id: "reference".into(),
            horizon: 2,
            exchangeability_assumption_id: "exchangeability".into(),
        },
        target: TemporalEstimand::ModelResponse {
            model_id: "response-model-v1".into(),
            active_schedule_id: "active-path".into(),
            reference_schedule_id: "reference-path".into(),
            horizon: 2,
        },
        source_component: "value".into(),
        target_variable_id: "value".into(),
        target_units: "u".into(),
        mapping: ProxyMapping::CausalEffectBounds {
            multiplier: (1.0, 1.0),
            residual: (0.0, 0.0),
            assumption_id: "model-bridge".into(),
            mapping_evidence_id: "mapping-evidence".into(),
        },
    };
    let bridged = decide_with_temporal_bridge(&ev, &request, &bridge, &frame(0.0)).unwrap();
    assert!(matches!(bridged.decision.verdict, Verdict::Unresolved { .. }));
    assert_eq!(bridged.decision.evidence_ids, vec!["history-study", "mapping-evidence"]);
}

#[test]
#[allow(
    clippy::cast_possible_wrap,
    clippy::items_after_statements,
    clippy::too_many_lines,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn joint_excursion_matches_independent_rational_oracle() {
    antecedent::evidence_unit!("capability", "design_based.joint_excursion_evidence");
    #[cfg(all(feature = "development", feature = "evidence-trace"))]
    let receipts = || {
        let path = std::env::var_os("ANTECEDENT_EVIDENCE_TRACE")?;
        let thread = std::thread::current();
        let name = thread.name().unwrap();
        Some(
            std::fs::read_to_string(path)
                .unwrap_or_default()
                .lines()
                .filter_map(|line| {
                    // A compiled route publishes `route <binary> <test> <route> <kind> <unit> ...`.
                    let fields: Vec<_> = line.split('\t').take(6).collect();
                    match fields.as_slice() {
                        ["route", _, test, _, "capability", owner] if *test == name => {
                            Some((*owner).to_owned())
                        }
                        _ => None,
                    }
                })
                .collect::<Vec<_>>(),
        )
    };
    let units = 32;
    let periods = 4;
    let n = units * periods;
    let assignments: Vec<bool> =
        (0..n).map(|i| ((i / periods * 7 + i % periods * 5) % 11) < 5).collect();
    let mut y = vec![0.0; n];
    let mut z = vec![0.0; n];
    for u in 0..units {
        for p in 0..periods - 1 {
            let treated = assignments[u * periods + p];
            y[u * periods + p + 1] =
                2.0 + (u % 7) as f64 / 5.0 + p as f64 / 4.0 + if treated { 1.5 } else { 0.0 };
            z[u * periods + p + 1] =
                4.0 + (u % 5) as f64 / 3.0 - p as f64 / 5.0 + if treated { 2.0 / 3.0 } else { 0.0 };
        }
    }
    let design = compile_joint_excursion(JointExcursionDesign {
        unit_ids: (0..units).flat_map(|u| (0..periods).map(move |_| format!("u{u}"))).collect(),
        periods: (0..units).flat_map(|_| (0..periods).map(|p| p as i64)).collect(),
        treatment_probabilities: vec![0.5; n],
        lag: 1,
        min_probability: 0.1,
        assignment_law_id: "half".into(),
        independent_units_assumption_id: "independent".into(),
        administrative_followup_assumption_id: "administrative".into(),
        consistency_assumption_id: "consistency".into(),
    })
    .unwrap();
    let components: Vec<_> = ["y", "z"]
        .into_iter()
        .map(|v| OutcomeComponent { name: v.into(), variable_id: v.into(), units: "u".into() })
        .collect();
    let ctx = antecedent_core::ExecutionContext::for_tests(42);
    #[cfg(all(feature = "development", feature = "evidence-trace"))]
    let before = receipts();
    let bound = compile_and_evidence_from_joint_excursion(
        &design,
        &[&y, &z],
        &assignments,
        "study",
        "pop",
        ("on", "off"),
        3,
        components.clone(),
        Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
        &ctx,
    )
    .unwrap();
    #[cfg(all(feature = "development", feature = "evidence-trace"))]
    if let (Some(before), Some(after)) = (before, receipts()) {
        assert_eq!(&after[before.len()..], &["design_based.joint_excursion_evidence"]);
        assert!(
            compile_and_evidence_from_joint_excursion(
                &design,
                &[&y, &z],
                &assignments,
                "study",
                "pop",
                ("on", "off"),
                3,
                components[..1].to_vec(),
                Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
                &ctx,
            )
            .is_err()
        );
        assert_eq!(receipts(), Some(after));
    }
    let evidence = bound.numerical_evidence();
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("oracle_data/joint_excursion_reference.json")).unwrap();
    let means: Vec<_> =
        evidence.treated_means.iter().chain(&evidence.control_means).copied().collect();
    let Dependence::JointArms { covariance } = &evidence.dependence else {
        panic!("joint law required")
    };
    for (actual, expected) in means.iter().zip(expected["means"].as_array().unwrap()) {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    for (actual, expected) in covariance.iter().zip(expected["covariance"].as_array().unwrap()) {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    use antecedent::analysis::joint_panel::designs::PreparedNativeJointDesign;
    use antecedent_estimate::joint_design::{
        compiled::{JointDesignInference, JointDesignRecipe, JointNativeDesignLaw},
        excursion::{ExcursionOutcome, JointExcursionRecipe},
    };
    let source = JointDesignRecipe::Excursion {
        recipe: JointExcursionRecipe {
            population: "pop".into(),
            treated_regime_id: "on".into(),
            control_regime_id: "off".into(),
            unit_ids: design.design.unit_ids.clone(),
            periods: design.design.periods.clone(),
            treatment_probabilities: vec![0.5; n],
            assignments,
            outcomes: vec![
                ExcursionOutcome {
                    component_name: "y".into(),
                    variable_id: "y".into(),
                    units: "u".into(),
                    values: y,
                },
                ExcursionOutcome {
                    component_name: "z".into(),
                    variable_id: "z".into(),
                    units: "u".into(),
                    values: z,
                },
            ],
            lag: 1,
            horizon: 3,
            min_probability: 0.1,
            assignment_law: "half".into(),
            independence: "independent".into(),
            followup: "administrative".into(),
            consistency: "versions".into(),
            isolation: "isolation".into(),
        },
    };
    let prepared = PreparedNativeJointDesign::compile(source.clone(), &ctx).unwrap();
    assert_eq!(prepared.identification().target_kind, "sequential_randomized_lagged_excursion");
    let result = prepared.execute(JointDesignInference::Frequentist, &ctx).unwrap();
    let JointNativeDesignLaw::Excursion(law) = result.law() else {
        panic!("excursion law required")
    };
    for (actual, expected) in law.means.iter().zip(expected["means"].as_array().unwrap()) {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    for (actual, expected) in law.covariance.iter().zip(expected["covariance"].as_array().unwrap())
    {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    let bound =
        evidence_from_compiled_excursion(result.clone(), "study", ("on", "off"), 3).unwrap();
    let request = Request {
        population_id: "pop".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        horizon: 3,
        target: Target::Excursion { lag: 1, assignment_law_id: "half".into() },
    };
    let quantity = DerivedQuantity {
        name: "y".into(),
        units: "u".into(),
        expr: UtilityExpr::Input(0),
        inputs: vec![InputBinding::Measured("y".into())],
    };
    let derived = derive(bound.numerical_evidence(), &request, &quantity).unwrap();
    assert!((derived.contrast.unwrap() - (law.means[0] - law.means[2])).abs() < 1e-11);
    assert_eq!(bound.source().dependency_identity(), result.dependency_identity());
    let artifact = result.export_artifact().unwrap();
    assert_eq!(prepared.consume_current(&artifact, &ctx).unwrap().law(), result.law());
    let mut changed = source;
    let JointDesignRecipe::Excursion { recipe } = &mut changed else { unreachable!() };
    recipe.assignment_law = "different-law".into();
    let other = PreparedNativeJointDesign::compile(changed, &ctx).unwrap();
    assert!(other.consume_current(&artifact, &ctx).is_err());
    let cancelled = antecedent_core::ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    assert!(matches!(
        compiled_decision_refusal(
            PreparedNativeJointDesign::compile(prepared.recipe().clone(), &cancelled).unwrap_err()
        ),
        EvidenceRefusal::Cancelled
    ));
    let constrained = antecedent_core::ExecutionContext::for_tests(1)
        .with_admission(antecedent_core::execution::AdmissionPool::fixed(1, 1));
    assert!(matches!(
        compiled_decision_refusal(
            PreparedNativeJointDesign::compile(prepared.recipe().clone(), &constrained)
                .unwrap_err()
        ),
        EvidenceRefusal::Resource(_)
    ));
}

#[test]
fn compiled_cluster_matches_existing_estimator_and_retains_source() {
    use antecedent_estimate::joint_design::{
        cluster_decision::JointClusterRecipe, excursion::ExcursionOutcome,
        experiment::ExperimentExposure,
    };
    antecedent::evidence_unit!("capability", "design_based.cluster_evidence");
    let fx = fixture(80);
    let original: Vec<_> = fx.totals.iter().map(Vec::as_slice).collect();
    let arm_means = |assignment| {
        fx.totals
            .iter()
            .map(|outcome| {
                outcome
                    .iter()
                    .zip(&fx.assigned)
                    .filter_map(|(total, treated)| (*treated == assignment).then_some(total))
                    .sum::<f64>()
                    / (40 * ROWS_PER_CLUSTER) as f64
            })
            .collect::<Vec<_>>()
    };
    let expected_treated = arm_means(true);
    let expected_control = arm_means(false);
    let reference = complete_cluster_joint_contrast(&original, &fx.assigned, fx.rows).unwrap();
    let source = JointClusterRecipe {
        population: "active_customers".into(),
        treated_regime_id: "free_shipping".into(),
        control_regime_id: "standard_shipping".into(),
        horizon: 4,
        cluster_ids: (0..80).map(|i| format!("cluster-{i}")).collect(),
        cluster_sizes: vec![ROWS_PER_CLUSTER; 80],
        assignment_law: "complete-randomization".into(),
        treated_clusters: 40,
        consistency: "consistency".into(),
        assignments: fx.assigned,
        outcomes: components()
            .into_iter()
            .zip(fx.totals)
            .map(|(c, values)| ExcursionOutcome {
                component_name: c.name,
                variable_id: c.variable_id,
                units: c.units,
                values,
            })
            .collect(),
        adjustments: vec![],
        exposure: ExperimentExposure::NoInterference {
            assumption: "assumption.no_cross_customer_spillover".into(),
        },
    };
    let ctx = antecedent_core::ExecutionContext::for_tests(0);
    let bound = compile_and_evidence_from_cluster(source, "exp-shipping-2026q3", &ctx).unwrap();
    let ev = bound.numerical_evidence();
    for (actual, expected) in ev
        .treated_means
        .iter()
        .chain(&ev.control_means)
        .zip(expected_treated.iter().chain(&expected_control))
    {
        assert!((actual - expected).abs() < 1e-12);
    }
    assert_eq!(ev.treated_means, reference.treated_means);
    assert_eq!(ev.control_means, reference.control_means);
    let Dependence::Joint { treated, control } = &ev.dependence else {
        panic!("arm covariance required")
    };
    assert_eq!(treated, &reference.treated_covariance);
    assert_eq!(control, &reference.control_covariance);
    assert!(
        derive(ev, &request(), &margin(InputBinding::Measured("cost".into())))
            .unwrap()
            .sampling
            .is_some()
    );
    let bytes = bound.source().export_artifact().unwrap();
    assert_eq!(
        bound.source().prepared().consume_current(&bytes, &ctx).unwrap().law(),
        bound.source().law()
    );
    assert!(
        evidence_from_compiled_cluster(
            bound.source().clone(),
            "e",
            ("different", "standard_shipping"),
            4
        )
        .is_err()
    );
}

#[test]
#[allow(
    clippy::items_after_statements,
    reason = "the test keeps its existing bounded fixture and exact scientific assertions together"
)]
fn static_regime_bootstrap_refits_outcomes_with_the_same_subject_weights() {
    antecedent::evidence_unit!("capability", "design_based.joint_static_regime_bootstrap_evidence");
    let n = 120;
    let assigned: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.29).sin()).collect();
    let y: Vec<f64> = (0..n)
        .map(|i| 2.0 + x[i] + if assigned[i] { 0.7 } else { 0.0 } + 0.1 * ((i * 7 % 13) as f64))
        .collect();
    let z: Vec<f64> = y.iter().map(|v| 2.0 * v).collect();
    let design = compile_joint_static_regime(JointStaticRegimeDesign {
        unit_ids: (0..n).map(|i| format!("u{i}")).collect(),
        periods: vec![0; n],
        realized_assignment: assigned,
        confounder_ids: vec!["x".into()],
        active_path: vec![true],
        reference_path: vec![false],
        method: "g_formula".into(),
        min_probability: 0.05,
        positivity_assumption_id: "positivity".into(),
        exchangeability_assumption_id: "exchangeability".into(),
        consistency_assumption_id: "consistency".into(),
        followup_assumption_id: "followup".into(),
        model_assumption_id: "specified-model".into(),
    })
    .unwrap();
    let components = ["y", "z"]
        .into_iter()
        .map(|id| OutcomeComponent { name: id.into(), variable_id: id.into(), units: "u".into() })
        .collect();
    let ctx = antecedent_core::ExecutionContext::for_tests(7);
    let bound = compile_and_evidence_from_joint_static_regime_bootstrap(
        &design,
        &[&y, &z],
        std::slice::from_ref(&x),
        "study",
        "pop",
        ("on", "off"),
        components,
        Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
        99,
        123,
        &ctx,
    )
    .unwrap();
    use antecedent_estimate::joint_design::compiled::JointNativeDesignLaw;
    let JointNativeDesignLaw::StaticRegimeBootstrap(law) = bound.source().law() else {
        panic!("bootstrap law required")
    };
    assert_eq!(law.realizations.len(), 99);
    assert!(law.failures.iter().all(Option::is_none));
    for row in law.realizations.iter().flatten() {
        assert!((row[1] - 2.0 * row[0]).abs() < 1e-9);
        assert!((row[3] - 2.0 * row[2]).abs() < 1e-9);
    }
    let covariance = law.covariance.as_ref().unwrap();
    let rows: Vec<_> = law.realizations.iter().map(|v| v.as_ref().unwrap()).collect();
    let means: Vec<f64> =
        (0..4).map(|i| rows.iter().map(|row| row[i]).sum::<f64>() / rows.len() as f64).collect();
    for i in 0..4 {
        for j in 0..4 {
            let reference =
                rows.iter().map(|row| (row[i] - means[i]) * (row[j] - means[j])).sum::<f64>()
                    / (rows.len() - 1) as f64;
            assert!((covariance[4 * i + j] - reference).abs() < 1e-12);
        }
    }
    assert!((covariance[1] - 2.0 * covariance[0]).abs() < 1e-10);
    assert!((covariance[5] - 4.0 * covariance[0]).abs() < 1e-10);
    let request = Request {
        population_id: "pop".into(),
        treated_regime_id: "on".into(),
        control_regime_id: "off".into(),
        horizon: 1,
        target: Target::Regime {
            periods: 1,
            exchangeability_assumption_id: "exchangeability".into(),
        },
    };
    let quantity = DerivedQuantity {
        name: "y".into(),
        units: "u".into(),
        expr: UtilityExpr::Input(0),
        inputs: vec![InputBinding::Measured("y".into())],
    };
    let result = derive(bound.numerical_evidence(), &request, &quantity).unwrap();
    assert!(result.sampling.is_some());
    assert_eq!((result.support, result.calibration), ("none", "not_measured"));
    let artifact = bound.source().export_artifact().unwrap();
    assert_eq!(
        bound.source().prepared().consume_current(&artifact, &ctx).unwrap().law(),
        bound.source().law()
    );
    assert!(
        decision_interval_calibration_basis(bound.numerical_evidence(), &request, &quantity)
            .is_ok()
    );
}

#[test]
fn compiled_matched_pair_covariance_matches_rational_oracle() {
    antecedent::evidence_unit!("capability", "design_based.matched_pair_evidence");
    let n = 60;
    let assignment: Vec<_> = (0..n).map(|i| i % 2 == (i / 2) % 2).collect();
    let y: Vec<f64> = (0..n).map(|i| 2.0 + (i % 7) as f64 / 5.0 + (i / 2) as f64 / 10.0).collect();
    let z: Vec<f64> = (0..n).map(|i| 4.0 + (i % 5) as f64 / 3.0 - (i / 2) as f64 / 20.0).collect();
    let design = compile_matched_pair_design(MatchedPairDesign {
        cluster_ids: (0..n).map(|i| format!("c{i}")).collect(),
        pairs: (0..30).map(|i| (2 * i, 2 * i + 1)).collect(),
        matching_variables: vec!["pre".into()],
        treatment_probabilities: vec![0.5; n],
        cluster_sizes: vec![1; n],
        preassignment_assumption_id: "fixed".into(),
        independent_pairs_assumption_id: "independent".into(),
        consistency_assumption_id: "consistency".into(),
    })
    .unwrap();
    let components = ["y", "z"]
        .into_iter()
        .map(|v| OutcomeComponent { name: v.into(), variable_id: v.into(), units: "u".into() })
        .collect();
    let ctx = antecedent_core::ExecutionContext::for_tests(0);
    let bound = compile_and_evidence_from_matched_pairs(
        &design,
        &[&y, &z],
        &assignment,
        "e",
        "pop",
        ("on", "off"),
        1,
        components,
        Exposure::NoBetweenUnitInterference { assumption_id: "isolation".into() },
        &ctx,
    )
    .unwrap();
    let evidence = bound.numerical_evidence();
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("oracle_data/joint_matched_pair_reference.json"))
            .unwrap();
    for (actual, expected) in evidence
        .treated_means
        .iter()
        .chain(&evidence.control_means)
        .zip(reference["means"].as_array().unwrap())
    {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    let Dependence::JointArms { covariance } = &evidence.dependence else {
        panic!("joint covariance required")
    };
    for (actual, expected) in covariance.iter().zip(reference["covariance"].as_array().unwrap()) {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    let bytes = bound.source().export_artifact().unwrap();
    assert_eq!(
        bound.source().prepared().consume_current(&bytes, &ctx).unwrap().law(),
        bound.source().law()
    );
}

#[test]
fn adaptive_regime_compiler_keeps_history_joint_covariance_and_target() {
    use antecedent_estimate::joint_design::adaptive_regime::{
        AdaptiveAction, AdaptiveEpisode, AdaptivePolicy, JointAdaptiveRegimeRecipe,
    };
    antecedent::evidence_unit!("capability", "design_based.adaptive_regime_evidence");
    let mut episodes = Vec::new();
    for a in 0..2 {
        for state in 0..2 {
            for b in 0..2 {
                for repeat in 0..if a == state { 6 } else { 2 } {
                    let y = (2 * a + 3 * b + 4 * state + a * b) as f64;
                    episodes.push(AdaptiveEpisode {
                        id: format!("{a}/{state}/{b}/{repeat}"),
                        states: vec![0, state],
                        actions: vec![a, b],
                        outcomes: vec![y, 2.0 * y],
                    });
                }
            }
        }
    }
    let policy = |id: &str, first: usize, adaptive: bool| AdaptivePolicy {
        id: id.into(),
        rules: vec![
            AdaptiveAction { states: vec![0], past_actions: vec![], action: first },
            AdaptiveAction { states: vec![0, 0], past_actions: vec![first], action: 0 },
            AdaptiveAction {
                states: vec![0, 1],
                past_actions: vec![first],
                action: usize::from(adaptive),
            },
        ],
    };
    let recipe = JointAdaptiveRegimeRecipe {
        population: "pop".into(),
        state_variable_id: "state".into(),
        action_variable_id: "action".into(),
        outcomes: vec![("y".into(), "y".into(), "u".into()), ("z".into(), "z".into(), "u".into())],
        policies: [policy("adaptive", 1, true), policy("reference", 0, false)],
        episodes,
        policy_prespecification: "fixed before evaluation".into(),
        positivity: "positivity".into(),
        exchangeability: "sequential-exchangeability".into(),
        consistency: "consistency".into(),
        followup: "complete".into(),
        isolation: "independent".into(),
    };
    let ctx = antecedent_core::ExecutionContext::for_tests(1);
    let bound = compile_and_evidence_from_adaptive_regime(recipe, "adaptive-study", &ctx).unwrap();
    let ev = bound.numerical_evidence();
    assert_eq!(ev.treated_means, vec![8.0, 16.0]);
    assert_eq!(ev.control_means, vec![1.0, 2.0]);
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("oracle_data/adaptive_regime_reference.json")).unwrap();
    let Dependence::JointArms { covariance } = &ev.dependence else {
        panic!("joint covariance required")
    };
    for (actual, expected) in covariance.iter().zip(expected["covariance"].as_array().unwrap()) {
        assert!((actual - expected.as_f64().unwrap()).abs() < 1e-11);
    }
    let req = Request {
        population_id: "pop".into(),
        treated_regime_id: "adaptive".into(),
        control_regime_id: "reference".into(),
        horizon: 2,
        target: Target::AdaptiveRegime {
            periods: 2,
            exchangeability_assumption_id: "sequential-exchangeability".into(),
        },
    };
    let q = DerivedQuantity {
        name: "y".into(),
        units: "u".into(),
        expr: UtilityExpr::Input(0),
        inputs: vec![InputBinding::Measured("y".into())],
    };
    let result = derive(ev, &req, &q).unwrap();
    assert_eq!(result.contrast, Some(7.0));
    assert!(result.sampling.is_some());
    assert_eq!(result.support, "none");
    assert_eq!(result.calibration, "not_measured");
    let mut wrong = req.clone();
    wrong.target = Target::Regime {
        periods: 2,
        exchangeability_assumption_id: "sequential-exchangeability".into(),
    };
    assert!(derive(ev, &wrong, &q).is_err());
    let basis = decision_interval_calibration_basis(ev, &req, &q).unwrap();
    assert_eq!(basis.row_count, ev.design.treated_units as u64);
}

fn pinned_numbers(value: &serde_json::Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().or_else(|| v.as_str().and_then(|s| s.parse().ok())).unwrap())
        .collect()
}

fn pinned_expression(value: &serde_json::Value) -> UtilityExpr {
    if let Some(k) = value.get("in") {
        return UtilityExpr::Input(usize::try_from(k.as_u64().unwrap()).unwrap());
    }
    if let Some(c) = value.get("const") {
        return UtilityExpr::Const(c.as_f64().unwrap());
    }
    let args = value["args"].as_array().unwrap();
    let (left, right) = (pinned_expression(&args[0]), pinned_expression(&args[1]));
    match value["op"].as_str().unwrap() {
        "add" => UtilityExpr::sum(left, right),
        "sub" => UtilityExpr::difference(left, right),
        "mul" => UtilityExpr::product(left, right),
        other => panic!("unknown pinned operator {other}"),
    }
}

/// The first-order interval of a derived margin equals the delta-method interval that
/// `assurance/verification/conformance/design/decision_margin_interval/reference.py` derives in exact rational
/// arithmetic (gradient by forward-mode differentiation, normal or Student critical value),
/// for cluster, complete, matched-pair and switchback constructions.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "each design's evidence and its pinned interval are checked in one pass"
)]
fn the_margin_interval_equals_the_independent_delta_method_truth() {
    antecedent::evidence_unit!("capability", "planning.decision_margin_interval_candidates");
    let pin: serde_json::Value = serde_json::from_str(include_str!(
        "../../../assurance/verification/conformance/design/decision_margin_interval/expected.json"
    ))
    .unwrap();
    let relative = pin["tolerance"]["relative"].as_f64().unwrap();
    let close = |actual: f64, expected: f64| {
        (actual - expected).abs() <= relative * 1.0_f64.max(actual.abs()).max(expected.abs())
    };
    let cases = pin["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 4);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let components: Vec<OutcomeComponent> = case["components"]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| {
                let n = n.as_str().unwrap();
                OutcomeComponent {
                    name: n.into(),
                    variable_id: format!("outcome.{n}"),
                    units: "u".into(),
                }
            })
            .collect();
        let dependence = &case["dependence"];
        let dependence = match dependence["kind"].as_str().unwrap() {
            "arm_covariances" => Dependence::Joint {
                treated: pinned_numbers(&dependence["treated"]),
                control: pinned_numbers(&dependence["control"]),
            },
            "joint_arms" => {
                Dependence::JointArms { covariance: pinned_numbers(&dependence["covariance"]) }
            }
            other => panic!("unknown pinned dependence {other}"),
        };
        let design = &case["design"];
        let units = |key: &str| usize::try_from(design[key].as_u64().unwrap()).unwrap();
        let mut evidence = JointExperimentEvidence::new(
            "exp-pinned",
            "pop",
            ("on", "off"),
            4,
            components,
            (pinned_numbers(&case["treated_means"]), pinned_numbers(&case["control_means"])),
            dependence,
            DesignRecord {
                assignment_design: design["assignment_design"].as_str().unwrap().into(),
                treated_units: units("treated_units"),
                control_units: units("control_units"),
                outcome_rows: units("outcome_rows"),
            },
            vec![],
            Exposure::NoBetweenUnitInterference { assumption_id: "assumption.isolation".into() },
        )
        .unwrap();
        // Matched-pair and switchback evidence retains the compiled design it came from; the
        // pinned covariance is supplied directly, so the details the case's design record
        // describes are attached beside it.
        match design["assignment_design"].as_str().unwrap() {
            "matched_pairs" => {
                let pairs = units("treated_units");
                let clusters = 2 * pairs;
                evidence.design_contract_id = Some("design.pinned_matched_pairs".into());
                evidence.design_details = Some(DesignDetails::MatchedPairs {
                    cluster_ids: (0..clusters).map(|i| format!("cluster-{i}")).collect(),
                    pairs: (0..pairs).map(|i| (2 * i, 2 * i + 1)).collect(),
                    matching_variables: vec!["pretreatment_level".into()],
                    treatment_probabilities: vec![0.5; clusters],
                    cluster_sizes: vec![units("outcome_rows") / clusters; clusters],
                    realized_assignment: (0..clusters).map(|i| i % 2 == 0).collect(),
                    preassignment_assumption_id: "pairing-fixed".into(),
                    independent_pairs_assumption_id: "independent-pairs".into(),
                    consistency_assumption_id: "consistency".into(),
                });
            }
            "switchback" => {
                let sequences = units("treated_units");
                let periods = units("outcome_rows") / sequences;
                let rows = sequences * periods;
                evidence.design_contract_id = Some("design.pinned_switchback".into());
                evidence.design_details = Some(DesignDetails::Switchback {
                    sequence_ids: (0..rows).map(|i| format!("seq-{}", i / periods)).collect(),
                    period_ids: (0..rows).map(|i| format!("period-{}", i % periods)).collect(),
                    treatment_probabilities: vec![0.5; rows],
                    realized_assignment: (0..rows).map(|i| (i + i / periods) % 2 == 0).collect(),
                    no_carryover_assumption_id: "carryover-zero".into(),
                    washout_rule_id: "washout-zero".into(),
                    washout_periods: 0,
                    independent_sequences_assumption_id: "sequences-independent".into(),
                    consistency_assumption_id: "consistency".into(),
                });
            }
            _ => {}
        }
        let inputs = case["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|binding| match binding.get("measured") {
                Some(measured) => InputBinding::Measured(measured.as_str().unwrap().into()),
                None => InputBinding::Fixed(binding["fixed"].as_f64().unwrap()),
            })
            .collect();
        let quantity = DerivedQuantity {
            name: "margin".into(),
            units: "u".into(),
            expr: pinned_expression(&case["expression"]),
            inputs,
        };
        let request = Request {
            population_id: "pop".into(),
            treated_regime_id: "on".into(),
            control_regime_id: "off".into(),
            horizon: 4,
            target: Target::ExperimentalContrast,
        };
        let result = derive(&evidence, &request, &quantity).unwrap();
        let interval = result.sampling.as_ref().unwrap_or_else(|| panic!("{name}: interval"));
        let expected = &case["expected"];
        let pinned = |key: &str| expected[key].as_f64().unwrap();
        assert!(close(interval.estimate, pinned("estimate")), "{name}: estimate");
        assert!(close(result.contrast.unwrap(), pinned("estimate")), "{name}: contrast");
        assert!(close(interval.standard_error, pinned("standard_error")), "{name}: standard error");
        assert!(close(interval.lower, pinned("lower")), "{name}: lower end");
        assert!(close(interval.upper, pinned("upper")), "{name}: upper end");
        let half_width = 0.5 * (interval.upper - interval.lower);
        assert!(
            close(half_width / interval.standard_error, pinned("critical_value")),
            "{name}: critical value"
        );
    }
}

/// The facade's margin derivation under the experimental-margin interval unit is the first-order
/// delta method of the arm means: with frequency, value and cost means (2.2, 12, 6) treated and
/// (2, 11, 6) control, the margin `f * (v - c)` is 13.2 against 10, a contrast of 3.2, and the
/// gradients (6, 2.2, -2.2) and (5, 2, -2) through the declared arm covariances give the
/// variance 0.25376 + 0.1675, so the 95% interval is `3.2 -/+ 1.959964 * sqrt(0.42126)`.
#[test]
fn the_margin_derivation_is_the_delta_method_of_the_arm_means() {
    let evidence = JointExperimentEvidence::new(
        "exp-margin",
        "active_customers",
        ("free_shipping", "standard_shipping"),
        4,
        components(),
        (vec![2.2, 12.0, 6.0], vec![2.0, 11.0, 6.0]),
        Dependence::Joint {
            treated: vec![0.0004, -0.0001, 0.0, -0.0001, 0.04, 0.0, 0.0, 0.0, 0.01],
            control: vec![0.0003, 0.0, 0.0, 0.0, 0.03, 0.0, 0.0, 0.0, 0.01],
        },
        DesignRecord {
            assignment_design: "cluster".into(),
            treated_units: 30,
            control_units: 30,
            outcome_rows: 480,
        },
        vec![],
        Exposure::NoBetweenUnitInterference { assumption_id: "a.sutva".into() },
    )
    .unwrap();
    let result =
        derive(&evidence, &request(), &margin(InputBinding::Measured("cost".into()))).unwrap();
    assert!((result.treated_value.unwrap() - 13.2).abs() < 1e-12);
    assert!((result.control_value.unwrap() - 10.0).abs() < 1e-12);
    assert!((result.contrast.unwrap() - 3.2).abs() < 1e-12);
    let sampling = result.sampling.unwrap();
    let se = (0.25376_f64 + 0.1675).sqrt();
    let z = 1.959_963_984_540_054;
    assert!((sampling.standard_error - se).abs() < 1e-12, "{}", sampling.standard_error);
    assert!((sampling.lower - (3.2 - z * se)).abs() < 1e-12);
    assert!((sampling.upper - (3.2 + z * se)).abs() < 1e-12);
    assert_eq!(result.standing, Standing::Sampled);
    antecedent::evidence_unit!("capability", "planning.decision_margin_interval_candidates");
}
