//! Facade truth for the finite Markovian cross-world executor: the compiled
//! `CrossWorldFiniteExecution` route (`Study::compile_cross_world_execution(..).seal(ctx)`),
//! on the mediation model and hand-enumerated natural effects of
//! `antecedent-counterfactual/tests/cross_world_execution.rs`.
//!
//! Model: `X = U_X` (`P(U_X = 1) = 0.5`); mediator response types of `X` with
//! `q = [0.3, 0.4, 0.1, 0.2]` (never, complier, defier, always); `Y = M` when `U_Y = 0`
//! (0.75) and `Y = X` when `U_Y = 1` (0.25). Hence `E[Y_{x0}] = 0.75 * 0.3 = 0.225`,
//! `E[Y_{x1}] = 0.75 * 0.6 + 0.25 = 0.70`, `E[Y_{x1, M_x0}] = 0.75 * 0.3 + 0.25 = 0.475` and
//! `E[Y_{x0, M_x1}] = 0.75 * 0.6 = 0.45`, so NDE `0.25`, NIE `0.225`, total `0.475`. The
//! coupled joint event `Y_{x1, M_x0} = 1, Y_{x0} = 0` happens only when `U_Y = 1`: `0.25`,
//! where independent worlds would give `0.475 * 0.775`.
//!
//! The sealed execution returns no unit, so the test declares the capability its compiled
//! route gates and publishes.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::Study;
use antecedent::analysis::cross_world_execution::{
    CrossWorldExecution, ExogenousInference, ExogenousVariable, FactualUnit,
    FiniteExecutionRequest, FiniteQuantity, FiniteScm, FiniteVariable, FiniteWorld, NoiseCoupling,
    WorldAtom, WorldRoute,
};
use antecedent_contract::RequestedReading;
use antecedent_core::ExecutionContext;

const TOL: f64 = 1e-12;

fn mediation() -> FiniteScm {
    FiniteScm {
        population: "pop-a".to_owned(),
        history: "regime-1".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.5, 0.5] },
            ExogenousVariable { name: "u_m".to_owned(), pmf: vec![0.3, 0.4, 0.1, 0.2] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: vec![0.75, 0.25] },
        ],
        variables: vec![
            FiniteVariable {
                name: "x".to_owned(),
                levels: 2,
                parents: vec![],
                exogenous: 0,
                table: vec![0, 1],
            },
            FiniteVariable {
                name: "m".to_owned(),
                levels: 2,
                parents: vec![0],
                exogenous: 1,
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0, 1],
                exogenous: 2,
                table: vec![0, 1, 0, 1, 0, 0, 1, 1],
            },
        ],
    }
}

fn do_x(name: &str, level: u8) -> FiniteWorld {
    FiniteWorld { name: name.to_owned(), interventions: vec![(0, level)], routes: vec![] }
}

/// Worlds 0: `do(x0)` with `M_{x1}`; 1: `do(x1)`; 2: `do(x0)`; 3: `do(x1)` with `M_{x0}`.
fn worlds() -> Vec<FiniteWorld> {
    let route = |source| WorldRoute { parent: 1, child: 2, source };
    vec![
        FiniteWorld {
            name: "x0_m_of_x1".to_owned(),
            interventions: vec![(0, 0)],
            routes: vec![route(1)],
        },
        do_x("x1", 1),
        do_x("x0", 0),
        FiniteWorld {
            name: "x1_m_of_x0".to_owned(),
            interventions: vec![(0, 1)],
            routes: vec![route(2)],
        },
    ]
}

fn request(quantity: FiniteQuantity) -> FiniteExecutionRequest {
    let scm = mediation();
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units: vec![FactualUnit { unit: "u".to_owned(), observed: vec![] }],
        worlds: worlds(),
        quantity,
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

fn sealed_value(quantity: FiniteQuantity, ctx: &ExecutionContext) -> f64 {
    let sealed = Study::compile_cross_world_execution((&request(quantity)).into(), ctx)
        .unwrap()
        .seal(ctx)
        .unwrap();
    assert_eq!(sealed.result().label, "point_only");
    sealed.result().value
}

#[test]
fn compiled_natural_effects_are_the_enumerated_coupled_world_contrasts() {
    antecedent::evidence_unit!("capability", "structural.cross_world_finite_execution");
    let ctx = ExecutionContext::for_tests(11);
    let contrast = |plus, minus| FiniteQuantity::MeanContrast { plus, minus };
    let nde = sealed_value(contrast((3, 2), (2, 2)), &ctx);
    assert!((nde - 0.25).abs() < TOL, "NDE {nde}");
    let nie = sealed_value(contrast((0, 2), (2, 2)), &ctx);
    assert!((nie - 0.225).abs() < TOL, "NIE {nie}");
    let total = sealed_value(contrast((1, 2), (2, 2)), &ctx);
    assert!((total - 0.475).abs() < TOL, "total {total}");
    // Total = NDE + the reverse indirect effect E[Y_{x1}] - E[Y_{x1, M_x0}].
    let reverse = sealed_value(contrast((1, 2), (3, 2)), &ctx);
    assert!((nde + reverse - total).abs() < TOL);
    let atom = |world, level| WorldAtom { world, variable: 2, level };
    let joint = sealed_value(FiniteQuantity::JointProbability(vec![atom(3, 1), atom(2, 0)]), &ctx);
    assert!((joint - 0.25).abs() < TOL, "joint {joint}");
    assert!((joint - 0.475 * 0.775).abs() > 1e-2);
}

/// The compiled seal of the natural direct effect, exported, consumed by a fresh executor and
/// resumed with only the quantity changed: the resumed natural indirect effect
/// `E[Y_{x0, M_x1}] - E[Y_{x0}] = 0.75 * 0.6 - 0.75 * 0.3 = 0.225` and the coupled joint
/// probability `P(Y_{x1, M_x0} = 1, Y_{x0} = 0) = P(U_Y = 1) = 0.25` equal the hand enumeration
/// of the mediation model's exogenous response types, and the resume reuses the sealed
/// abduction instead of redoing it.
#[test]
fn a_resumed_execution_returns_the_enumerated_indirect_effect_and_coupled_joint_law() {
    let ctx = ExecutionContext::for_tests(11);
    let contrast = |plus, minus| FiniteQuantity::MeanContrast { plus, minus };
    let sealed =
        Study::compile_cross_world_execution((&request(contrast((3, 2), (2, 2)))).into(), &ctx)
            .unwrap()
            .seal(&ctx)
            .unwrap();
    assert!((sealed.result().value - 0.25).abs() < TOL, "NDE {}", sealed.result().value);
    let bytes = sealed.to_bytes("natural-direct").unwrap();
    let mut consumed = CrossWorldExecution::consume(&bytes, Some(sealed.identity()), &ctx).unwrap();

    let nie = consumed.resume(&request(contrast((0, 2), (2, 2))), &ctx).unwrap();
    antecedent::evidence_unit!("capability", "temporal.cross_world_finite_scm_resume");
    assert_eq!(nie.work.abductions, 0, "the resume redid the abduction");
    assert_eq!(nie.work.abductions_reused, 1);
    // Under do(x0), Y = M_{x1} when U_Y = 0 (0.75) and Y = 0 otherwise; M_{x1} = 1 for the
    // complier and always types (0.4 + 0.2). E[Y_{x0}] = 0.75 * P(M_{x0} = 1) = 0.75 * 0.3.
    let truth: f64 = 0.75 * (0.4 + 0.2) - 0.75 * (0.1 + 0.2);
    assert!((truth - 0.225).abs() < TOL);
    assert!((nie.value - truth).abs() < TOL, "resumed NIE {} vs {truth}", nie.value);

    // When U_Y = 0 both worlds read Y = M_{x0}, so they cannot differ; when U_Y = 1,
    // Y_{x1, M_x0} = 1 and Y_{x0} = 0. Hence the joint event has probability P(U_Y = 1).
    let atom = |world, level| WorldAtom { world, variable: 2, level };
    let joint = consumed
        .resume(&request(FiniteQuantity::JointProbability(vec![atom(3, 1), atom(2, 0)])), &ctx)
        .unwrap();
    assert!((joint.value - 0.25).abs() < TOL, "resumed joint {}", joint.value);
}

/// The selective temporal executor through its publishing facade function, on the closed-form
/// two-slice linear SCM
/// `L0 = 1 + u0`, `L1 = 0.5 + 0.8 L0 + 1.5 A0 + u1`,
/// `Y = -1 + 0.5 L0 + 0.7 A0 + 2 L1 + 1.2 A1 + u2`: replaying each unit's own noise under
/// always-treat and never-treat gives the per-unit contrast `0.7 + 2 * 1.5 + 1.2 = 4.9`.
mod temporal_selective {
    use antecedent::analysis::cross_world_execution::TemporalExecutor;
    use antecedent::analysis::temporal_counterfactual::{
        ActionHistoryWire, FactualUnitWire, FitWire, TemporalCounterfactual,
        TemporalCounterfactualRequestWire, execute_selective,
    };
    use antecedent_core::ExecutionContext;
    use antecedent_io::temporal_counterfactual_artifact::{
        CounterfactualTemporalGraphWire, TemporalCounterfactualMechanismWire,
    };

    fn simulate(noise: [f64; 3], a: [f64; 2]) -> [f64; 5] {
        let l0 = 1.0 + noise[0];
        let l1 = 0.5 + 0.8 * l0 + 1.5 * a[0] + noise[1];
        let y = -1.0 + 0.5 * l0 + 0.7 * a[0] + 2.0 * l1 + 1.2 * a[1] + noise[2];
        [l0, a[0], l1, a[1], y]
    }

    const NOISE: [[f64; 3]; 4] =
        [[0.3, -0.2, 0.5], [-0.4, 0.6, -0.1], [0.0, 0.1, 0.9], [1.1, -0.7, -0.3]];
    const FACTUAL_ACTIONS: [[f64; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]];
    const PLUS: [f64; 2] = [1.0, 1.0];
    const MINUS: [f64; 2] = [0.0, 0.0];

    fn mechanism(
        node: &str,
        intercept: f64,
        parents: &[(&str, f64)],
    ) -> TemporalCounterfactualMechanismWire {
        TemporalCounterfactualMechanismWire {
            node: node.into(),
            intercept,
            parent_coefficients: parents.iter().map(|(p, c)| ((*p).to_owned(), *c)).collect(),
            noise_halfwidth: None,
        }
    }

    fn request() -> TemporalCounterfactualRequestWire {
        let units: Vec<String> = (0..4).map(|i| format!("unit-{i}")).collect();
        let edges = [
            ("covariate_0", "covariate_1"),
            ("action_0", "covariate_1"),
            ("covariate_0", "outcome"),
            ("action_0", "outcome"),
            ("covariate_1", "outcome"),
            ("action_1", "outcome"),
        ]
        .iter()
        .map(|(p, c)| ((*p).to_owned(), (*c).to_owned()))
        .collect();
        TemporalCounterfactualRequestWire {
            graph: CounterfactualTemporalGraphWire { horizon: 2, edges, latent_confounding: false },
            fit: FitWire {
                fit_id: "fit-known-coefficients".into(),
                mechanisms: vec![
                    mechanism("covariate_0", 1.0, &[]),
                    mechanism("covariate_1", 0.5, &[("covariate_0", 0.8), ("action_0", 1.5)]),
                    mechanism(
                        "outcome",
                        -1.0,
                        &[
                            ("covariate_0", 0.5),
                            ("action_0", 0.7),
                            ("covariate_1", 2.0),
                            ("action_1", 1.2),
                        ],
                    ),
                ],
            },
            snapshot: "snapshot-1".into(),
            factual: (0..4)
                .map(|i| FactualUnitWire {
                    unit: units[i].clone(),
                    history: format!("hist-{i}"),
                    times: [0, 1],
                    values: simulate(NOISE[i], FACTUAL_ACTIONS[i]),
                })
                .collect(),
            plus: ActionHistoryWire {
                name: "always_treat".into(),
                times: [0, 1],
                actions: PLUS,
                units: units.clone(),
            },
            minus: ActionHistoryWire {
                name: "never_treat".into(),
                times: [0, 1],
                actions: MINUS,
                units,
            },
        }
    }

    /// the same closed-form SCM through the one-shot `TemporalCounterfactual::evaluate`, equal to
    /// the staged answer and the hand outcomes
    #[test]
    fn the_selective_executor_replays_each_units_noise_in_both_histories() {
        antecedent::evidence_unit!("capability", "temporal.temporal_selective_execution");
        antecedent::evidence_unit!("capability", "temporal.temporal_fixed_population");
        let ctx = ExecutionContext::for_tests(7);
        let mut executor = TemporalExecutor::new();
        let first = execute_selective(&mut executor, &request(), &ctx).expect("first execution");
        let second = execute_selective(&mut executor, &request(), &ctx).expect("reused execution");
        assert!(second.execution.work.abductions_reused > 0, "the second run reuses abduction");
        for done in [&first, &second] {
            let report = &done.report;
            assert_eq!(report.units.len(), NOISE.len());
            let (mut plus_sum, mut minus_sum) = (0.0, 0.0);
            for ((row, noise), factual) in report.units.iter().zip(NOISE).zip(FACTUAL_ACTIONS) {
                assert!((row.factual_outcome - simulate(noise, factual)[4]).abs() < 1e-9);
                assert!((row.plus_outcome - simulate(noise, PLUS)[4]).abs() < 1e-9);
                assert!((row.minus_outcome - simulate(noise, MINUS)[4]).abs() < 1e-9);
                plus_sum += simulate(noise, PLUS)[4];
                minus_sum += simulate(noise, MINUS)[4];
            }
            assert!((report.mean_plus - plus_sum / 4.0).abs() < 1e-9);
            assert!((report.mean_minus - minus_sum / 4.0).abs() < 1e-9);
            assert!((report.mean_contrast - 4.9).abs() < 1e-9);
        }
        // The staged answer is the one-shot evaluator's, bit for bit.
        let one_shot = TemporalCounterfactual::evaluate(&request(), &ctx).expect("one-shot");
        assert_eq!(one_shot.report().units, second.report.units);
        assert_eq!(
            one_shot.report().mean_contrast.to_bits(),
            second.report.mean_contrast.to_bits()
        );
    }
}

/// The whole-path spread and interval of the finite executor, on a two-variable model whose
/// per-unit counterfactuals are enumerated here from the structural tables.
///
/// `X = U_X` (`P = [0.6, 0.4]`); `Y = table[X + 2 U_Y]` with `table = [0, 0, 0, 1, 1, 0, 1, 1]`
/// and `P(U_Y) = [0.2, 0.5, 0.1, 0.2]`. The quantity is `P(Y_{x0} = 0)` for three units: a case
/// (`X = 1, Y = 1`), a clean unit (`X = 0, Y = 0`) and an open unit (no evidence).
mod whole_path {
    use antecedent::Study;
    use antecedent::analysis::cross_world_execution::{
        CrossWorldExecution, ExogenousInference, ExogenousVariable, FactualUnit,
        FiniteExecutionRequest, FiniteQuantity, FiniteScm, FiniteVariable, FiniteWorld,
        NoiseCoupling, UnitSampling, WorldAtom,
    };
    use antecedent_contract::RequestedReading;
    use antecedent_core::ExecutionContext;

    const P_X: [f64; 2] = [0.6, 0.4];
    const P_Y: [f64; 4] = [0.2, 0.5, 0.1, 0.2];
    const TABLE: [u8; 8] = [0, 0, 0, 1, 1, 0, 1, 1];

    fn scm() -> FiniteScm {
        FiniteScm {
            population: "pop-a".to_owned(),
            history: "regime-1".to_owned(),
            exogenous: vec![
                ExogenousVariable { name: "u_x".to_owned(), pmf: P_X.to_vec() },
                ExogenousVariable { name: "u_y".to_owned(), pmf: P_Y.to_vec() },
            ],
            variables: vec![
                FiniteVariable {
                    name: "x".to_owned(),
                    levels: 2,
                    parents: vec![],
                    exogenous: 0,
                    table: vec![0, 1],
                },
                FiniteVariable {
                    name: "y".to_owned(),
                    levels: 2,
                    parents: vec![0],
                    exogenous: 1,
                    table: TABLE.to_vec(),
                },
            ],
        }
    }

    fn request() -> FiniteExecutionRequest {
        let scm = scm();
        FiniteExecutionRequest {
            evidence_history: scm.history.clone(),
            scm,
            units: vec![
                FactualUnit { unit: "case".into(), observed: vec![(0, 1), (1, 1)] },
                FactualUnit { unit: "clean".into(), observed: vec![(0, 0), (1, 0)] },
                FactualUnit { unit: "open".into(), observed: vec![] },
            ],
            worlds: vec![
                FiniteWorld { name: "x0".into(), interventions: vec![(0, 0)], routes: vec![] },
                FiniteWorld { name: "x1".into(), interventions: vec![(0, 1)], routes: vec![] },
            ],
            quantity: FiniteQuantity::Probability(WorldAtom { world: 0, variable: 1, level: 0 }),
            coupling: NoiseCoupling::SharedAbducedExogenous,
            exogenous: ExogenousInference::ExactEnumeration,
            target_population: None,
            reading: RequestedReading::Point,
        }
    }

    fn y_of(x: usize, u: usize) -> u8 {
        TABLE[x + 2 * u]
    }

    /// `P(Y_{x0} = 0 | evidence)` of one unit by enumerating the exogenous pair.
    fn unit_value(evidence: Option<(usize, u8)>) -> f64 {
        let (mut mass, mut hit) = (0.0, 0.0);
        for (ux, px) in P_X.iter().enumerate() {
            for (uy, py) in P_Y.iter().enumerate() {
                if let Some((x, y)) = evidence
                    && (ux != x || y_of(ux, uy) != y)
                {
                    continue;
                }
                mass += px * py;
                if y_of(0, uy) == 0 {
                    hit += px * py;
                }
            }
        }
        hit / mass
    }

    /// The mean, the realized-mean predictive variance `sum v (1 - v) / n^2` and the independent
    /// sampling variance of the mean `s^2 / n` of the three units' values.
    fn truth() -> (f64, f64, f64) {
        let values = [unit_value(Some((1, 1))), unit_value(Some((0, 0))), unit_value(None)];
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let predictive = values.iter().map(|v| v * (1.0 - v)).sum::<f64>() / (n * n);
        let sample = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        (mean, predictive, sample / n)
    }

    fn sealed(ctx: &ExecutionContext) -> CrossWorldExecution {
        Study::compile_cross_world_execution((&request()).into(), ctx).unwrap().seal(ctx).unwrap()
    }

    /// three-unit finite SCM enumerated by hand: mean 169/210, predictive variance 2029/44100,
    /// independent sampling variance 2526/264600
    #[test]
    fn the_whole_path_spread_equals_the_enumerated_mean_and_variances() {
        antecedent::evidence_unit!("capability", "temporal.cross_world_whole_path_spread");
        let ctx = ExecutionContext::for_tests(11);
        let (mean, predictive, sampling) = truth();
        // The hand values: 169/210, 2029/44100 and 2526/264600.
        assert!((mean - 169.0 / 210.0).abs() < 1e-12);
        let account =
            sealed(&ctx).whole_path_uncertainty(UnitSampling::IndependentSample, &ctx).unwrap();
        let spread = account.uncertainty();
        assert!((spread.value - mean).abs() < 1e-12, "{} vs {mean}", spread.value);
        assert!((spread.realized_mean_predictive_variance - predictive).abs() < 1e-12);
        let published = spread.unit_mean_sampling_variance.expect("an independent sample");
        assert!((published - sampling).abs() < 1e-12, "{published} vs {sampling}");
    }

    /// same enumerated model: interval is the mean plus/minus the df=2 closed-form t quantile times
    /// the hand sampling variance root
    #[test]
    fn the_measured_interval_is_the_student_t_band_of_the_enumerated_mean() {
        antecedent::evidence_unit!(
            "capability",
            "structural.cross_world_sampled_and_interval_readings"
        );
        let ctx = ExecutionContext::for_tests(11);
        let (mean, _, sampling) = truth();
        let interval =
            sealed(&ctx).measured_interval(UnitSampling::IndependentSample, &ctx).unwrap();
        // Student t on n - 1 = 2 degrees of freedom has the closed-form quantile
        // (2p - 1) / sqrt(2 p (1 - p)).
        let p = 0.975_f64;
        let quantile = (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt();
        let half = quantile * sampling.sqrt();
        assert!((interval.level - 0.95).abs() < 1e-12);
        assert!((interval.point - mean).abs() < 1e-12);
        assert!(
            (interval.lower - (mean - half)).abs() < 1e-6,
            "{} vs {}",
            interval.lower,
            mean - half
        );
        assert!(
            (interval.upper - (mean + half)).abs() < 1e-6,
            "{} vs {}",
            interval.upper,
            mean + half
        );
    }
}
