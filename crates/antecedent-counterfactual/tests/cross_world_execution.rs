//! Cross-world selective execution against enumerated, hand-computed truth.
//!
//! The response-type model: `X = U_X` with `P(U_X = 1) = 0.4`; `Y = f(X, U_Y)`
//! with `U_Y` over four response types (never, complier, defier, always) with
//! masses `q = [0.2, 0.5, 0.1, 0.2]`. Every expected value below is computed by
//! hand from `q` in the comment above it.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::RequestedReading;
use antecedent_core::ExecutionContext;
use antecedent_counterfactual::selective::{
    ExogenousInference, ExogenousVariable, FactualUnit, FiniteExecutionRequest, FiniteQuantity,
    FiniteScm, FiniteScmExecutor, FiniteVariable, FiniteWorld, NoiseCoupling, WorldAtom,
    WorldRoute,
};

const TOL: f64 = 1e-12;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(11)
}

fn response_types(q: [f64; 4]) -> FiniteScm {
    FiniteScm {
        population: "pop-a".to_owned(),
        history: "regime-1".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "u_x".to_owned(), pmf: vec![0.6, 0.4] },
            ExogenousVariable { name: "u_y".to_owned(), pmf: q.to_vec() },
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
                // never, complier, defier, always; cfg = X.
                table: vec![0, 0, 0, 1, 1, 0, 1, 1],
            },
        ],
    }
}

fn do_x(name: &str, level: u8) -> FiniteWorld {
    FiniteWorld { name: name.to_owned(), interventions: vec![(0, level)], routes: vec![] }
}

fn unit(id: &str, observed: &[(usize, u8)]) -> FactualUnit {
    FactualUnit { unit: id.to_owned(), observed: observed.to_vec() }
}

fn request(
    scm: FiniteScm,
    units: Vec<FactualUnit>,
    worlds: Vec<FiniteWorld>,
    quantity: FiniteQuantity,
) -> FiniteExecutionRequest {
    FiniteExecutionRequest {
        evidence_history: scm.history.clone(),
        scm,
        units,
        worlds,
        quantity,
        coupling: NoiseCoupling::SharedAbducedExogenous,
        exogenous: ExogenousInference::ExactEnumeration,
        target_population: None,
        reading: RequestedReading::Point,
    }
}

fn atom(world: usize, variable: usize, level: u8) -> WorldAtom {
    WorldAtom { world, variable, level }
}

// P(Y_{x0}=0 | X=1, Y=1): the consistent response types are complier (0.5) and
// always (0.2); under do(x0) the complier gives 0 and always gives 1, so the
// probability of necessity is 0.5 / 0.7 = 5/7. P(evidence) = 0.4 * 0.7 = 0.28.
#[test]
fn probability_of_necessity_is_the_abduced_posterior_mass() {
    let req = request(
        response_types([0.2, 0.5, 0.1, 0.2]),
        vec![unit("case", &[(0, 1), (1, 1)])],
        vec![do_x("x0", 0), do_x("x1", 1)],
        FiniteQuantity::Probability(atom(0, 1, 0)),
    );
    let mut exec = FiniteScmExecutor::new();
    let out = exec.execute_kernel(&req, &ctx()).unwrap();
    assert!((out.value - 5.0 / 7.0).abs() < TOL, "{}", out.value);
    assert!((out.units[0].evidence_probability - 0.28).abs() < TOL);
    assert_eq!(out.label, "point_only");
    assert_eq!(out.work.mechanism_fits, 0);
    assert_eq!(out.work.shared_draws, 0);
    assert_eq!(out.work.abductions, 1);
    assert_eq!(out.work.abduction_states_enumerated, 8);
    assert_eq!(out.matrix_row, "counterfactual.finite_markovian_scm.marginal");
}

// Mediation: X = U_X (0.5), M response types qm = [0.3, 0.4, 0.1, 0.2] of X,
// Y = M when U_Y = 0 (0.75) and Y = X when U_Y = 1 (0.25).
//   P(M_{x0}=1) = 0.1 + 0.2 = 0.3, P(M_{x1}=1) = 0.4 + 0.2 = 0.6
//   E[Y_{x1,M_x0}] = 0.75*0.3 + 0.25 = 0.475
//   E[Y_{x0,M_x0}] = 0.75*0.3        = 0.225
//   E[Y_{x0,M_x1}] = 0.75*0.6        = 0.45
//   E[Y_{x1,M_x1}] = 0.75*0.6 + 0.25 = 0.70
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
                // cfg = 2 x + m. U_Y = 0: Y = m; U_Y = 1: Y = x.
                table: vec![0, 1, 0, 1, 0, 0, 1, 1],
            },
        ],
    }
}

fn mediation_worlds() -> Vec<FiniteWorld> {
    let route = |source| WorldRoute { parent: 1, child: 2, source };
    vec![
        // 0: do(x0), mediator-to-outcome read from world 1 (M_{x1}).
        FiniteWorld {
            name: "x0_m_of_x1".to_owned(),
            interventions: vec![(0, 0)],
            routes: vec![route(1)],
        },
        // 1: do(x1).
        do_x("x1", 1),
        // 2: do(x0).
        do_x("x0", 0),
        // 3: do(x1), mediator read from world 2 (M_{x0}).
        FiniteWorld {
            name: "x1_m_of_x0".to_owned(),
            interventions: vec![(0, 1)],
            routes: vec![route(2)],
        },
    ]
}

#[test]
fn natural_effects_are_recomputed_from_coupled_worlds() {
    let mut exec = FiniteScmExecutor::new();
    let run = |exec: &mut FiniteScmExecutor, quantity| {
        exec.execute_kernel(
            &request(mediation(), vec![unit("u", &[])], mediation_worlds(), quantity),
            &ctx(),
        )
        .unwrap()
    };
    // NDE = E[Y_{x1,M_x0}] - E[Y_{x0}] = 0.475 - 0.225 = 0.25.
    let nde = run(&mut exec, FiniteQuantity::MeanContrast { plus: (3, 2), minus: (2, 2) });
    assert!((nde.value - 0.25).abs() < TOL, "{}", nde.value);
    assert_eq!(nde.matrix_row, "natural_path_specific.finite_markovian_scm");
    // NIE = E[Y_{x0,M_x1}] - E[Y_{x0}] = 0.45 - 0.225 = 0.225.
    let nie = run(&mut exec, FiniteQuantity::MeanContrast { plus: (0, 2), minus: (2, 2) });
    assert!((nie.value - 0.225).abs() < TOL, "{}", nie.value);
    // Total effect E[Y_{x1}] - E[Y_{x0}] = 0.70 - 0.225 = 0.475 = NDE + the
    // reverse indirect effect E[Y_{x1}] - E[Y_{x1,M_x0}] = 0.70 - 0.475.
    let total = run(&mut exec, FiniteQuantity::MeanContrast { plus: (1, 2), minus: (2, 2) });
    assert!((total.value - 0.475).abs() < TOL);
    let reverse = run(&mut exec, FiniteQuantity::MeanContrast { plus: (1, 2), minus: (3, 2) });
    assert!((nde.value + reverse.value - total.value).abs() < TOL);
    // P(Y_{x1,M_x0} = 1 and Y_{x0} = 0): only U_Y = 1 separates the two worlds,
    // 0.25; independent worlds would give 0.475 * 0.775 = 0.368125.
    let joint =
        run(&mut exec, FiniteQuantity::JointProbability(vec![atom(3, 2, 1), atom(2, 2, 0)]));
    assert!((joint.value - 0.25).abs() < TOL, "{}", joint.value);
    assert!((joint.value - 0.368_125).abs() > 1e-2);
    // The four runs differ only by the quantity: one abduction in total.
    assert_eq!(exec.counters().abductions, 1);
    assert_eq!(exec.counters().abductions_reused, 4);
    assert_eq!(exec.counters().mechanism_fits, 0);
}

// Independent computation: structural equations written as plain functions and
// the exogenous states enumerated by hand, with no table, posterior or
// executor code. U (shared by M and Y) ~ (0.7, 0.3), E (X's own term) ~
// (0.5, 0.5); X = E, M = X or U, Y = X xor M xor U.
//
// `P(Y = 1 in the world do(X = x_do) with M read from the world do(X = m_do))`
// given the factual `(X, Y)`; `None` when the evidence has probability zero.
fn mediation_truth(evidence: Option<(u8, u8)>, x_do: u8, m_do: u8) -> Option<(f64, f64)> {
    let (mut mass, mut hit) = (0.0, 0.0);
    for (e, pe) in [(0u8, 0.5), (1, 0.5)] {
        for (u, pu) in [(0u8, 0.7), (1, 0.3)] {
            let factual_y = e ^ (e | u) ^ u;
            if evidence.is_some_and(|(ex, ey)| (e, factual_y) != (ex, ey)) {
                continue;
            }
            let w = pe * pu;
            mass += w;
            let mediator = m_do | u;
            hit += w * f64::from(x_do ^ mediator ^ u);
        }
    }
    (mass > 0.0).then_some((mass, hit / mass))
}

fn mediation_scm() -> FiniteScm {
    FiniteScm {
        population: "pop-a".to_owned(),
        history: "regime-1".to_owned(),
        exogenous: vec![
            ExogenousVariable { name: "e".to_owned(), pmf: vec![0.5, 0.5] },
            ExogenousVariable { name: "u".to_owned(), pmf: vec![0.7, 0.3] },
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
                // [u * 2 + x]: x or u.
                table: vec![0, 1, 1, 1],
            },
            FiniteVariable {
                name: "y".to_owned(),
                levels: 2,
                parents: vec![0, 1],
                exogenous: 1,
                // [u * 4 + x * 2 + m]: x xor m xor u.
                table: vec![0, 1, 1, 0, 1, 0, 0, 1],
            },
        ],
    }
}

fn nested_worlds(x_do: u8, m_do: u8) -> Vec<FiniteWorld> {
    // World 1 sets X = x_do and reads M from world 0, where X = m_do.
    let mut nested = do_x("nested", x_do);
    nested.routes = vec![WorldRoute { parent: 1, child: 2, source: 0 }];
    vec![do_x("mediator", m_do), nested]
}

#[test]
fn shared_exogenous_cross_world_values_equal_an_independent_enumeration() {
    for observed in [None, Some((1u8, 0u8)), Some((1, 1)), Some((0, 0)), Some((0, 1))] {
        let units = observed
            .map_or_else(|| vec![unit("u", &[])], |(x, y)| vec![unit("u", &[(0, x), (2, y)])]);
        let mut exec = FiniteScmExecutor::new();
        for (x_do, m_do) in [(1u8, 0u8), (0, 1), (0, 0), (1, 1)] {
            let out = exec.execute_kernel(
                &request(
                    mediation_scm(),
                    units.clone(),
                    nested_worlds(x_do, m_do),
                    FiniteQuantity::Probability(atom(1, 2, 1)),
                ),
                &ctx(),
            );
            match (out, mediation_truth(observed, x_do, m_do)) {
                (Ok(out), Some((mass, value))) => {
                    assert_eq!(out.matrix_row, "natural_path_specific.finite_shared_exogenous_scm");
                    assert!((out.value - value).abs() < TOL, "{observed:?} {x_do}{m_do}");
                    assert!((out.units[0].evidence_probability - mass).abs() < TOL);
                }
                (Err(error), None) => assert_eq!(
                    error.refusal().unwrap().detail,
                    antecedent_core::reason_details::cross_world_execution::EVIDENCE_OUTSIDE_MODEL_SUPPORT
                ),
                (out, truth) => panic!("{observed:?}: {out:?} vs {truth:?}"),
            }
        }
    }
}
