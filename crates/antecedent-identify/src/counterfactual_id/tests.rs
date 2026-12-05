use super::evaluation::{
    DenseJoint, NullExtension, TermEvaluator, domain_provider, factor_provider,
    keyed_factor_provider,
};
use super::*;

fn engine<'p, 'c>(
    problem: &'p CounterfactualIdProblem,
    ctx: &'c ExecutionContext,
) -> Engine<'p, 'c> {
    let budget = SearchBudget::with_memory(
        COUNTERFACTUAL_ID_DEFAULT_LIMITS,
        COUNTERFACTUAL_ID_MEMORY_BYTES,
        ctx,
    )
    .unwrap();
    Engine {
        problem,
        prepared: problem.prepared().unwrap(),
        parents: (0..problem.node_count())
            .map(|v| problem.parents(u32::try_from(v).unwrap()))
            .collect(),
        search: SharedSearch::new(budget),
        next_symbol: 0,
        retained_bytes: 0,
        first_graph: None,
        workspace: GraphWorkspace::default(),
    }
}

fn level(x: f64) -> CfValue {
    CfValue::Level(x.to_bits())
}

/// The effect-on-the-treated shape never reaches an ID hedge (the sweep in
/// `tests/counterfactual_id_search.rs` records none), so the hedge branch is
/// exercised on the engine directly: `P(Y_x = 1)` on the bow arc is one
/// district `{Y_x}` whose term `P_x(y)` ID refuses with a hedge.
#[test]
fn bidirected_self_loop_is_invalid_query() {
    let err = CounterfactualIdProblem::new(vec![vec![0.0, 1.0]; 2], &[], &[(0, 0)]).unwrap_err();
    assert_eq!(err.code, "invalid_argument");
    assert_eq!(err.detail, antecedent_core::reason_details::counterfactual_id::INVALID_QUERY);
    assert!(CounterfactualIdProblem::new(vec![vec![0.0, 1.0]; 2], &[], &[(0, 1)]).is_ok());
}

#[test]
fn an_id_hedge_on_a_district_term_is_a_verifiable_obstruction() {
    let problem =
        CounterfactualIdProblem::new(vec![vec![0.0, 1.0]; 2], &[(0, 1)], &[(0, 1)]).unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let mut engine = engine(&problem, &ctx);
    let event = vec![Atom { var: 1, value: level(1.0), sub: BTreeMap::from([(0, level(1.0))]) }];
    let Err(Halt::Obstruction(boxed)) = engine.id_star(event, 0) else {
        panic!("expected an obstruction")
    };
    let obstruction = *boxed;
    let CounterfactualObstruction::Hedge { treatments, outcomes, f, f_prime, .. } = &obstruction
    else {
        panic!("expected a hedge")
    };
    assert_eq!((treatments.as_slice(), outcomes.as_slice()), (&[0][..], &[1][..]));
    assert_eq!((f.as_slice(), f_prime.as_slice()), (&[0, 1][..], &[1][..]));
    obstruction.verify().unwrap();
    let refusal = CounterfactualIdRefusal::hedge(obstruction.clone());
    assert_eq!(
        (refusal.code, refusal.detail),
        (
            "route_not_supported",
            antecedent_core::reason_details::counterfactual_id::COUNTERFACTUAL_HEDGE
        )
    );
    // A tampered hedge fails the definition check.
    let mut tampered = obstruction;
    if let CounterfactualObstruction::Hedge { f_prime, .. } = &mut tampered {
        *f_prime = vec![0];
    }
    assert!(tampered.verify().is_err());
}

fn run(
    problem: &CounterfactualIdProblem,
    event: Vec<Atom>,
) -> Result<CounterfactualFunctional, Halt> {
    let ctx = ExecutionContext::for_tests(1);
    engine(problem, &ctx).id_star(event, 0)
}

fn atom(var: u32, value: f64, sub: &[(u32, f64)]) -> Atom {
    Atom { var, value: level(value), sub: sub.iter().map(|&(v, x)| (v, level(x))).collect() }
}

fn conflict_of(result: Result<CounterfactualFunctional, Halt>) -> (u32, Option<CfValue>) {
    let Err(Halt::Obstruction(boxed)) = result else { panic!("expected an obstruction") };
    boxed.verify().unwrap();
    let CounterfactualObstruction::ConflictingSubscripts { variable, event, .. } = *boxed else {
        panic!("expected a conflict")
    };
    (variable, event)
}

/// The guards the effect-on-the-treated shape cannot reach (its top-level
/// counterfactual graph has at most one copy per variable and one
/// intervened world), each reached by a synthetic conjunction on the engine.
#[test]
fn synthetic_conjunctions_reach_the_guards_the_ett_shape_cannot() {
    let binary = |n| vec![vec![0.0, 1.0]; n];
    // X -> Y, no confounding: {Y_{x=0} = 0, Y_{x=1} = 1}. The two copies of Y
    // see fixed parents at two levels, so Lemma 24 does not merge them (a
    // merge would read one node at two levels: an exact zero), and the copies
    // share Y's exogenous term, so they form one district (split, the two
    // terms would multiply as if independent). ID* fails on X.
    let chain = CounterfactualIdProblem::new(binary(2), &[(0, 1)], &[]).unwrap();
    let event = vec![atom(1, 0.0, &[(0, 0.0)]), atom(1, 1.0, &[(0, 1.0)])];
    assert_eq!(conflict_of(run(&chain, event)).0, 0);
    // X -> Y, X -> W, X <-> Y, W <-> Y: {Y_{x=1} = 1, W = 0} keeps X as a free
    // ancestor of W in the district that sets X: a free node conflicts.
    let free =
        CounterfactualIdProblem::new(binary(3), &[(0, 1), (0, 2)], &[(0, 1), (1, 2)]).unwrap();
    let event = vec![atom(1, 1.0, &[(0, 1.0)]), atom(2, 0.0, &[])];
    assert_eq!(conflict_of(run(&free, event)), (0, None));
    // P -> V, P <-> V: {V_{p=1} = 0, V = 1, P = 1}. The copies of V stay
    // unmerged (a node parent against a fixed one), no subscript conflicts
    // (P is read at the level it is set to), and by consistency V_{p=1} = V
    // when P = 1: an exact zero.
    let pv = CounterfactualIdProblem::new(binary(2), &[(0, 1)], &[(0, 1)]).unwrap();
    let event = vec![atom(1, 0.0, &[(0, 1.0)]), atom(1, 1.0, &[]), atom(0, 1.0, &[])];
    assert!(matches!(run(&pv, event), Ok(CounterfactualFunctional::Zero)));
    // X -> Y and an isolated W: W_{x=1} and W merge (no parents), so reading
    // the one node at two levels is an exact zero.
    let isolated = CounterfactualIdProblem::new(binary(3), &[(0, 1)], &[]).unwrap();
    let event = vec![atom(2, 0.0, &[(0, 1.0)]), atom(2, 1.0, &[])];
    assert!(matches!(run(&isolated, event), Ok(CounterfactualFunctional::Zero)));
}

/// A term `sum_m P(m | x) P(y | m)` with `P(X = x) = 0` and a three-level `M`:
/// its value is `sum_m q_m g(m)` for the extension `q` of `P(M | X = x)`,
/// with `g = P(y = 1 | m) = (0.5, 0.25, 0.75)`. The uniform extension and all
/// mass on the first level agree (0.5); all mass on level 1 gives 0.25, so
/// the term is refused as a positivity violation.
#[test]
fn a_summed_three_level_conditional_on_a_zero_mass_event_is_caught() {
    let (x, m, y) = (VariableId::from_raw(0), VariableId::from_raw(1), VariableId::from_raw(2));
    let mut arena = CausalExprArena::new();
    let none = arena.empty_intervention_set();
    let (xs, ms, ys) =
        (arena.intern_var_set([x]), arena.intern_var_set([m]), arena.intern_var_set([y]));
    let m_given_x = arena.intern_distribution(ms, xs, none, DomainRef::Observational);
    let y_given_m = arena.intern_distribution(ys, ms, none, DomainRef::Observational);
    let list = arena.intern_list([m_given_x, y_given_m]);
    let product = arena.intern(ExprNode::Product(list));
    let expression = arena.intern(ExprNode::SumOut { variables: ms, expr: product });
    let term = CfTerm {
        intervention: vec![(0, level(1.0))],
        event: vec![(2, level(1.0))],
        arena,
        expression,
    };
    // X = 0 always; P(m) = (0.3, 0.3, 0.4); P(y = 1 | m) = g(m). Row-major (x, m, y).
    let g = [0.5, 0.25, 0.75];
    let mut probabilities = vec![0.0; 12];
    for (level_m, (share, g)) in [0.3, 0.3, 0.4].iter().zip(g).enumerate() {
        probabilities[level_m * 2] = share * (1.0 - g);
        probabilities[level_m * 2 + 1] = share * g;
    }
    let joint = DenseJoint {
        levels: vec![vec![0.0, 1.0], vec![0.0, 1.0, 2.0], vec![0.0, 1.0]],
        probabilities,
    };
    let assignment = Assignment::from_pairs([(x, Value::f64(1.0)), (y, Value::f64(1.0))]);
    let compiled = term.arena.compile(term.expression).unwrap();
    let under = |fill| {
        let (provider, touched_null) = factor_provider(
            &joint,
            &domain_provider(&joint),
            &term.arena,
            term.expression,
            fill,
            &mut HashMap::new(),
        );
        assert!(touched_null.is_some());
        compiled
            .evaluate_with(&term.arena, &provider, &EvalContext::default(), &assignment)
            .unwrap()
    };
    assert!((under(NullExtension::Uniform) - 0.5).abs() < 1e-12);
    assert!((under(NullExtension::Level(0)) - 0.5).abs() < 1e-12);
    assert!((under(NullExtension::Level(1)) - 0.25).abs() < 1e-12);
    // The zero-mass table conditions the three-level M: every extension at or past level
    // two gives the tables of level two, so the evaluator reads levels 0..3 only.
    let tables_under = |fill| {
        let mut tables = HashMap::new();
        let (_, cardinality) = factor_provider(
            &joint,
            &domain_provider(&joint),
            &term.arena,
            term.expression,
            fill,
            &mut tables,
        );
        let cells: std::collections::BTreeMap<_, _> = tables
            .into_iter()
            .map(|((vars, cond, _), (cells, _))| ((vars, cond), cells.to_vec()))
            .collect();
        (cardinality, cells)
    };
    let last = tables_under(NullExtension::Level(2));
    assert_eq!(last.0, Some(3));
    for past in [3, 4, 9] {
        assert_eq!(tables_under(NullExtension::Level(past)), last, "level {past}");
    }
    assert_ne!(tables_under(NullExtension::Level(1)).1, last.1);
    let ctx = ExecutionContext::for_tests(1);
    let refusal = TermEvaluator::new(&joint).term(&term, &HashMap::new(), &ctx).unwrap_err();
    assert_eq!(
        refusal.detail,
        antecedent_core::reason_details::counterfactual_id::POSITIVITY_VIOLATION
    );
}

#[test]
fn a_context_cancelled_mid_decision_stops_with_a_receipt() {
    let problem =
        CounterfactualIdProblem::new(vec![vec![0.0, 1.0]; 3], &[(0, 1), (1, 2)], &[(0, 2)])
            .unwrap();
    let query = CounterfactualEventQuery::effect_on_treated(
        VariableId::from_raw(0),
        1.0,
        0.0,
        VariableId::from_raw(2),
        1.0,
    )
    .unwrap();
    let shape = classify(&problem, &query).unwrap();
    let given = vec![(0, 0.0f64.to_bits())];
    let ctx = ExecutionContext::for_tests(1);
    let full = decide_under(
        &problem,
        &query,
        shape,
        given.clone(),
        COUNTERFACTUAL_ID_DEFAULT_LIMITS,
        SharedSearch::new(SearchBudget::new(COUNTERFACTUAL_ID_DEFAULT_LIMITS, &ctx).unwrap()),
    )
    .unwrap();
    let total = full.search.operations_consumed;
    // Cancel after the first, a middle and the last-but-one charge: each stops there.
    for after in [1, total / 2, total - 1] {
        let ctx = ExecutionContext::for_tests(1);
        let mut search =
            SharedSearch::new(SearchBudget::new(COUNTERFACTUAL_ID_DEFAULT_LIMITS, &ctx).unwrap());
        search.cancel_after = Some((after, ctx.cancellation.clone()));
        let refusal = decide_under(
            &problem,
            &query,
            shape,
            given.clone(),
            COUNTERFACTUAL_ID_DEFAULT_LIMITS,
            search,
        )
        .unwrap_err();
        let receipt = refusal.receipt.expect("a receipt");
        assert_eq!(receipt.stop, SearchStop::Cancelled);
        assert_eq!(receipt.operations_consumed, Some(after));
        assert_eq!(refusal.detail, antecedent_core::reason_details::counterfactual_id::BUDGET);
    }
}

/// Every district term of `functional`.
fn terms_of<'f>(functional: &'f CounterfactualFunctional, out: &mut Vec<&'f CfTerm>) {
    match functional {
        CounterfactualFunctional::One | CounterfactualFunctional::Zero => {}
        CounterfactualFunctional::Term(term) => out.push(term),
        CounterfactualFunctional::ConsistencyComplement { interventional, .. } => {
            out.push(interventional);
        }
        CounterfactualFunctional::Sum { factors, .. } => {
            for factor in factors {
                terms_of(factor, out);
            }
        }
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "One fixture compares both table representations across all cells."
)]
fn dense_factor_tables_answer_exactly_as_the_keyed_tables() {
    // Front door with three-level mediator, X <-> Y; the law puts no mass on M = 2 under
    // X = 0, so the conditionals on that cell exercise every null-event extension.
    let problem = CounterfactualIdProblem::new(
        vec![vec![0.0, 1.0], vec![0.0, 1.0, 2.0], vec![0.0, 1.0]],
        &[(0, 1), (1, 2)],
        &[(0, 2)],
    )
    .unwrap();
    let mut probabilities = vec![0.0; 12];
    let mut state = 0x9e37_79b9_u64;
    for (cell, p) in probabilities.iter_mut().enumerate() {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        // Cells are (x, m, y) row-major; (x = 0, m = 2, *) carry no mass.
        if cell / 6 == 0 && (cell / 2) % 3 == 2 {
            continue;
        }
        *p = 0.05 + f64::from(u32::try_from(state >> 40).unwrap()) / f64::from(1_u32 << 24);
    }
    let total: f64 = probabilities.iter().sum();
    for p in &mut probabilities {
        *p /= total;
    }
    let joint = DenseJoint { levels: (0..3).map(|v| problem.levels(v)).collect(), probabilities };
    let ctx = ExecutionContext::for_tests(3);
    let query = CounterfactualEventQuery::effect_on_treated(
        VariableId::from_raw(0),
        1.0,
        0.0,
        VariableId::from_raw(2),
        1.0,
    )
    .unwrap();
    let derivation = decide_counterfactual_id(
        &problem,
        &query,
        COUNTERFACTUAL_ID_DEFAULT_LIMITS,
        COUNTERFACTUAL_ID_MEMORY_BYTES,
        &ctx,
    )
    .unwrap();
    let mut terms = Vec::new();
    for (_, functional) in &derivation.numerators {
        terms_of(functional, &mut terms);
    }
    assert!(!terms.is_empty());
    let mut compared = 0;
    let mut touched = false;
    for term in terms {
        let compiled = term.arena.compile(term.expression).unwrap();
        let mut vars: Vec<VariableId> = term
            .intervention
            .iter()
            .chain(&term.event)
            .map(|&(v, _)| VariableId::from_raw(v))
            .chain(term.arena.free_variables(term.expression))
            .collect();
        vars.sort_by_key(|v| v.raw());
        vars.dedup();
        for fill in NullExtension::all(3) {
            let mut tables = HashMap::new();
            let (dense, dense_touched) = factor_provider(
                &joint,
                &domain_provider(&joint),
                &term.arena,
                term.expression,
                fill,
                &mut tables,
            );
            let (keyed, keyed_touched) =
                keyed_factor_provider(&joint, &term.arena, term.expression, fill);
            assert_eq!(dense_touched.is_some(), keyed_touched);
            touched |= keyed_touched;
            let cards: Vec<usize> =
                vars.iter().map(|v| joint.levels[v.raw() as usize].len()).collect();
            let mut index = vec![0usize; vars.len()];
            loop {
                let assignment = Assignment::from_pairs(
                    vars.iter()
                        .zip(&index)
                        .map(|(&v, &l)| (v, Value::f64(joint.levels[v.raw() as usize][l]))),
                );
                let eval = |provider: &dyn antecedent_expr::DistributionProvider| {
                    compiled
                        .evaluate_with(&term.arena, provider, &EvalContext::default(), &assignment)
                        .map(f64::to_bits)
                };
                assert_eq!(eval(&dense), eval(&keyed), "{fill:?} at {index:?}");
                compared += 1;
                let mut k = vars.len();
                loop {
                    if k == 0 {
                        break;
                    }
                    k -= 1;
                    index[k] += 1;
                    if index[k] < cards[k] {
                        break;
                    }
                    index[k] = 0;
                }
                if index.iter().all(|&l| l == 0) {
                    break;
                }
            }
        }
    }
    assert!(touched, "the law must reach a zero-mass conditioning cell");
    assert!(compared > 0);
}

#[test]
fn per_level_masses_from_one_pass_are_the_masses_bit_for_bit() {
    // Irregular masses over (3, 4, 2) levels, so a different addition order would round
    // differently.
    let probabilities: Vec<f64> = (0..24).map(|i| f64::from(i * 7 % 11 + 1) / 137.0).collect();
    let joint = DenseJoint {
        levels: vec![vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 2.0, 3.0], vec![0.0, 1.0]],
        probabilities,
    };
    for fixed in [vec![], vec![(0, 2)], vec![(0, 1), (2, 0)], vec![(1, 3)]] {
        for variable in 0..3 {
            let masses = joint.masses_by_level(&fixed, variable);
            assert_eq!(masses.len(), joint.levels[variable].len());
            for (level, mass) in masses.iter().enumerate() {
                let mut with = fixed.clone();
                with.push((variable, level));
                assert_eq!(mass.to_bits(), joint.mass(&with).to_bits(), "{fixed:?} {variable}");
            }
        }
    }
}

/// A derivation compiled once evaluates every law bit for bit as the per-law evaluation that
/// compiles the terms it reaches: the points of a sequence of laws (some with zero-mass
/// conditioning cells, which exercise the null-event extensions) agree in every field, and a
/// law the derivation refuses is refused with the same reason.
#[test]
fn a_derivation_compiled_once_evaluates_every_law_bit_for_bit() {
    use antecedent_core::RegimeId;
    use antecedent_expr::{DiscreteAxis, LawTolerance};
    // Front door with a three-level mediator, X <-> Y.
    let problem = CounterfactualIdProblem::new(
        vec![vec![0.0, 1.0], vec![0.0, 1.0, 2.0], vec![0.0, 1.0]],
        &[(0, 1), (1, 2)],
        &[(0, 2)],
    )
    .unwrap();
    let ctx = ExecutionContext::for_tests(11);
    let query = CounterfactualEventQuery::effect_on_treated(
        VariableId::from_raw(0),
        1.0,
        0.0,
        VariableId::from_raw(2),
        1.0,
    )
    .unwrap();
    let derivation = decide_counterfactual_id(
        &problem,
        &query,
        COUNTERFACTUAL_ID_DEFAULT_LIMITS,
        COUNTERFACTUAL_ID_MEMORY_BYTES,
        &ctx,
    )
    .unwrap();
    let compiled = CompiledCounterfactualDerivation::new(&problem, &derivation);
    let axes: Vec<DiscreteAxis> = (0..3_u32)
        .map(|v| DiscreteAxis {
            variable: VariableId::from_raw(v),
            values: problem.levels(v as usize).into_iter().map(Value::f64).collect(),
        })
        .collect();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = || {
        state =
            state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        f64::from(u32::try_from(state >> 40).unwrap()) / f64::from(1_u32 << 24)
    };
    let mut refused = 0;
    let mut nulls = 0;
    for law_index in 0..64 {
        let mut probabilities: Vec<f64> = (0..12).map(|_| 0.01 + next()).collect();
        // Every fourth law empties the cells (x = 1, m = 2, *), a mediator level the treated
        // never reach; every eighth empties the untreated, x = 0, which the effect reads.
        for (cell, p) in probabilities.iter_mut().enumerate() {
            let (x, m) = (cell / 6, (cell / 2) % 3);
            if (law_index % 4 == 1 && x == 1 && m == 2) || (law_index % 8 == 7 && x == 0) {
                *p = 0.0;
            }
        }
        let total: f64 = probabilities.iter().sum();
        for p in &mut probabilities {
            *p /= total;
        }
        let law = ExactDiscreteLaw::try_new(
            "target",
            RegimeId::from_raw(0),
            [],
            axes.clone(),
            probabilities,
            "compiled-once",
            LawTolerance::default(),
        )
        .unwrap();
        let fresh = evaluate_counterfactual_functional(&problem, &derivation, &law, &ctx);
        let reused = compiled.evaluate(&law, &ctx);
        match (fresh, reused) {
            (Ok(fresh), Ok(reused)) => {
                let bits = |point: &CounterfactualIdPoint| {
                    let mut bits =
                        vec![point.conditioning_probability.to_bits(), point.probability.to_bits()];
                    bits.extend(
                        point.numerators.iter().flat_map(|(l, p)| [l.to_bits(), p.to_bits()]),
                    );
                    bits.extend(
                        [point.counterfactual_mean, point.observed_mean, point.effect]
                            .iter()
                            .map(|value| value.map_or(u64::MAX, f64::to_bits)),
                    );
                    bits
                };
                assert_eq!(bits(&fresh), bits(&reused), "law {law_index}");
                nulls += usize::from(law_index % 4 == 1);
            }
            (Err(fresh), Err(reused)) => {
                assert_eq!(fresh.to_string(), reused.to_string(), "law {law_index}");
                refused += 1;
            }
            (fresh, reused) => panic!("law {law_index}: {fresh:?} against {reused:?}"),
        }
    }
    assert!(refused > 0, "a law with no untreated mass is refused by both");
    assert!(nulls > 0, "a law with a zero-mass treated mediator cell is evaluated by both");
}

/// ADR 0037: the front-door effect on the treated is neutral under `Dirichlet(counts)`, so its
/// posterior mean is its value on the empirical law. A large-draw Monte Carlo mean of the
/// effect over `Dirichlet(counts)` draws agrees with that plug-in within its Monte Carlo error,
/// while a product reading one conditional twice is not neutral: the analysis rejects it, and
/// the posterior mean of a squared conditional differs from its plug-in by more than the Monte
/// Carlo error.
#[test]
#[allow(clippy::cast_precision_loss, reason = "counts and draw counts far below 2^53")]
fn a_neutral_contrast_has_its_plug_in_as_its_dirichlet_posterior_mean() {
    use antecedent_core::RegimeId;
    use antecedent_expr::{DiscreteAxis, LawTolerance};
    const DRAWS: usize = 40_000;
    let problem =
        CounterfactualIdProblem::new(vec![vec![0.0, 1.0]; 3], &[(0, 1), (1, 2)], &[(0, 2)])
            .unwrap();
    let ctx = ExecutionContext::for_tests(5);
    let query = CounterfactualEventQuery::effect_on_treated(
        VariableId::from_raw(0),
        1.0,
        0.0,
        VariableId::from_raw(2),
        1.0,
    )
    .unwrap();
    let derivation = decide_counterfactual_id(
        &problem,
        &query,
        COUNTERFACTUAL_ID_DEFAULT_LIMITS,
        COUNTERFACTUAL_ID_MEMORY_BYTES,
        &ctx,
    )
    .unwrap();
    assert!(derivation.neutral_under_dirichlet(), "{}", derivation.canonical_text());
    // A product that reads every conditional twice is not neutral.
    let mut squared = derivation.clone();
    for (_, functional) in &mut squared.numerators {
        *functional = CounterfactualFunctional::Sum {
            symbols: Vec::new(),
            factors: vec![functional.clone(), functional.clone()],
        };
    }
    assert!(!squared.neutral_under_dirichlet());

    // Cells (x, m, y), row-major.
    let counts = [30_u32, 12, 9, 25, 14, 31, 8, 21];
    let axes: Vec<DiscreteAxis> = (0..3_u32)
        .map(|v| DiscreteAxis {
            variable: VariableId::from_raw(v),
            values: vec![Value::f64(0.0), Value::f64(1.0)].into(),
        })
        .collect();
    let law_of = |mass: &[f64]| {
        let total: f64 = mass.iter().sum();
        ExactDiscreteLaw::try_new(
            "target",
            RegimeId::from_raw(0),
            [],
            axes.clone(),
            mass.iter().map(|m| m / total).collect::<Vec<_>>(),
            "dirichlet",
            LawTolerance::default(),
        )
        .unwrap()
    };
    let compiled = CompiledCounterfactualDerivation::new(&problem, &derivation);
    let empirical: Vec<f64> = counts.iter().map(|&c| f64::from(c)).collect();
    let plug_in = compiled.evaluate(&law_of(&empirical), &ctx).unwrap().effect.unwrap();
    // P(m = 1 | x = 1), whose square is not neutral.
    let conditional = |mass: &[f64]| (mass[6] + mass[7]) / (mass[4] + mass[5] + mass[6] + mass[7]);
    let square_plug_in = conditional(&empirical).powi(2);

    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut uniform = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 11) as f64 + 1.0) / (1_u64 << 53) as f64
    };
    let (mut sum, mut sum_sq, mut square_sum, mut square_sum_sq) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..DRAWS {
        // Gamma(count, 1) as a sum of `count` unit exponentials, one per row.
        let mass: Vec<f64> =
            counts.iter().map(|&c| (0..c).map(|_| -uniform().ln()).sum::<f64>()).collect();
        let effect = compiled.evaluate(&law_of(&mass), &ctx).unwrap().effect.unwrap();
        sum += effect;
        sum_sq += effect * effect;
        let square = conditional(&mass).powi(2);
        square_sum += square;
        square_sum_sq += square * square;
    }
    let n = DRAWS as f64;
    let mean = sum / n;
    let error = ((sum_sq / n - mean * mean) / n).sqrt();
    assert!((mean - plug_in).abs() < 4.0 * error, "mean {mean} plug-in {plug_in} (mc se {error})");
    let square_mean = square_sum / n;
    let square_error = ((square_sum_sq / n - square_mean * square_mean) / n).sqrt();
    assert!(
        (square_mean - square_plug_in).abs() > 4.0 * square_error,
        "the square's mean {square_mean} should differ from its plug-in {square_plug_in}"
    );
}
