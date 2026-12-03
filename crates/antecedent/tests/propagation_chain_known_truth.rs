//! Known-truth checks of the compiled propagation chain. Every expected value
//! is a closed form of the declared inputs (moments of a normal law, interval
//! arithmetic, the moment-generating function of a normal), never a value
//! produced by this library: the chain is compiled, executed through its
//! retained program, and compared with the algebra.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::propagation_chain::{
    PropagationChain, compile_propagation_chain, consume_propagation_chain,
    independent_product_table,
};
use antecedent_contract::dependence::SharedFactorKind;
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_core::ExecutionContext;
use antecedent_io::propagation_chain_record::{
    ChainCoefficientWire, ChainOpWire, ChainSourceWire, ChainStageWire, ChainUnaryWire,
    STATUS_CURRENT, STATUS_INVALIDATED,
};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_stats::normal_ppf;

const ROWS: usize = 1597;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(5)
}

/// Midpoint quantiles of N(mean, sd^2): a symmetric deterministic sample of the law.
fn grid(mean: f64, sd: f64) -> Vec<f64> {
    (0..ROWS).map(|i| mean + sd * normal_ppf((i as f64 + 0.5) / ROWS as f64)).collect()
}

fn rel(value: f64, truth: f64, tolerance: f64) -> bool {
    (value - truth).abs() <= tolerance * truth.abs().max(1e-12)
}

#[cfg(feature = "evidence-trace")]
fn chain_publications() -> Option<usize> {
    let path = std::env::var_os(antecedent::support::TRACE_ENV)?;
    let current = std::thread::current();
    let name = current.name().unwrap();
    Some(
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter(|line| {
                let fields = line.split('\t').collect::<Vec<_>>();
                fields.first() == Some(&"route")
                    && fields.get(2..6)
                        == Some(
                            &[
                                name,
                                "PropagationChain",
                                "capability",
                                "propagation_chain.propagation_chain",
                            ][..],
                        )
            })
            .count(),
    )
}

/// On a normal quantile grid an affine stage 0.8 x + 0.1 has mean 0.5 and variance 0.64 times 0.36
/// and the aligned difference of x and 2x + 1 has mean -1.5 and variance 0.36 (not 1.8 as an
/// independent pairing would give), within three percent. This source assertion is unearned.
#[test]
fn affine_stages_and_aligned_differences_match_the_normal_moments() {
    antecedent::evidence_unit!("capability", "propagation_chain.propagation_chain");
    // x ~ N(0.5, 0.36); y = 2x + 1 is the same draw row by row.
    let x = grid(0.5, 0.6);
    let y: Vec<f64> = x.iter().map(|value| 2.0 * value + 1.0).collect();
    let chain = PropagationChain::seal(
        PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::Spread,
            "gap",
            vec![
                ChainSourceWire::draws("x", LawMeaning::Posterior, "table", &x)
                    .with_factor(SharedFactorKind::Row, "rows-x"),
                ChainSourceWire::draws("y", LawMeaning::Posterior, "table", &y)
                    .with_factor(SharedFactorKind::Prior, "prior-y"),
            ],
            vec![
                ChainStageWire::new(
                    "mapped",
                    StageKind::MeasurementMapping,
                    &["x"],
                    ChainOpWire::affine(
                        ChainCoefficientWire::fixed(0.8),
                        ChainCoefficientWire::fixed(0.1),
                    ),
                ),
                ChainStageWire::new(
                    "gap",
                    StageKind::DerivedQuantity,
                    &["x", "y"],
                    ChainOpWire::binary("difference"),
                ),
            ],
        ),
        &ctx(),
    )
    .expect("seals");
    // 0.8 x + 0.1: mean 0.5, variance 0.64 * 0.36.
    let mapped = chain.stage("mapped").expect("mapped");
    assert!((mapped.value("mean").unwrap() - 0.5).abs() < 1e-9);
    assert!(rel(mapped.value("variance").unwrap(), 0.64 * 0.36, 0.03));
    // x - y = -x - 1 on aligned rows: mean -1.5, variance 0.36. Paired
    // independently the variance would be 0.36 + 4 * 0.36 = 1.8.
    let gap = chain.stage("gap").expect("gap");
    assert!((gap.value("mean").unwrap() + 1.5).abs() < 1e-9);
    assert!(rel(gap.value("variance").unwrap(), 0.36, 0.03), "{:?}", gap.value("variance"));
}

/// The mean of 1 - exp(-x) over a normal quantile grid of mean 0.5 and variance 0.36 equals 1 -
/// exp(-0.5 + 0.18) within 0.01 and differs from the utility of the mean by more than 0.03. This
/// source assertion is unearned.
#[test]
fn a_nonlinear_utility_is_the_normal_moment_generating_function_not_the_utility_of_the_mean() {
    antecedent::evidence_unit!("capability", "propagation_chain.propagation_chain");
    let x = grid(0.5, 0.6);
    let chain = PropagationChain::seal(
        PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::Spread,
            "utility",
            vec![ChainSourceWire::draws("x", LawMeaning::Posterior, "table", &x)],
            vec![ChainStageWire::new(
                "utility",
                StageKind::DecisionUtility,
                &["x"],
                ChainOpWire::unary(ChainUnaryWire::exponential_utility(1.0)),
            )],
        ),
        &ctx(),
    )
    .expect("seals");
    // E[1 - exp(-X)] = 1 - exp(-m + s2 / 2) for X ~ N(m, s2).
    let exact = 1.0 - (-0.5_f64 + 0.5 * 0.36).exp();
    let at_the_mean = 1.0 - (-0.5_f64).exp();
    let mean = chain.stage("utility").unwrap().value("mean").unwrap();
    assert!((mean - exact).abs() < 0.01, "{mean} vs {exact}");
    assert!((mean - at_the_mean).abs() > 0.03, "Jensen gap lost: {mean} vs {at_the_mean}");
}

/// Two independent two-point laws on {0, 2} joined by their product table give `E[XY]` = 1 to
/// 1e-12, where pairing by index would give 2. This source assertion is unearned.
#[test]
fn independent_sources_join_by_product_and_expectations_multiply() {
    antecedent::evidence_unit!("capability", "propagation_chain.propagation_chain");
    // X, Y independent two-point laws on {0, 2}: E[XY] = 1; pairing by index gives 2.
    let table = independent_product_table(&[vec![0.0, 2.0], vec![0.0, 2.0]], 16).expect("table");
    let chain = PropagationChain::seal(
        PropagationChain::draft(
            TableConstruction::IndependentProduct,
            ChainReading::Spread,
            "product",
            vec![
                ChainSourceWire::draws("x", LawMeaning::Posterior, "product-table", &table[0]),
                ChainSourceWire::draws("y", LawMeaning::Posterior, "product-table", &table[1]),
            ],
            vec![ChainStageWire::new(
                "product",
                StageKind::DerivedQuantity,
                &["x", "y"],
                ChainOpWire::binary("product"),
            )],
        ),
        &ctx(),
    )
    .expect("seals");
    let mean = chain.answer().expect("answer").value("mean").expect("mean");
    assert!((mean - 1.0).abs() < 1e-12);
}

/// The chain 2 effect - cost over effect in [0, 1] and cost in [0.1, 0.4] has enclosure [-0.4, 1.9]
/// to 1e-12 and the `propagation_enclosure` label. This source assertion is unearned.
#[test]
fn declared_intervals_propagate_to_their_interval_arithmetic_enclosure() {
    antecedent::evidence_unit!("capability", "propagation_chain.propagation_chain");
    // net = 2 effect - cost over effect in [0, 1], cost in [0.1, 0.4] lies in [-0.4, 1.9].
    let chain = PropagationChain::seal(
        PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::Enclosure,
            "net",
            vec![
                ChainSourceWire::interval("effect", 0.0, 1.0),
                ChainSourceWire::interval("cost", 0.1, 0.4),
                ChainSourceWire::point("rate", 2.0),
            ],
            vec![
                ChainStageWire::new(
                    "scaled",
                    StageKind::Transport,
                    &["effect", "rate"],
                    ChainOpWire::binary("product"),
                ),
                ChainStageWire::new(
                    "net",
                    StageKind::DerivedQuantity,
                    &["scaled", "cost"],
                    ChainOpWire::binary("difference"),
                ),
            ],
        ),
        &ctx(),
    )
    .expect("seals");
    assert_eq!(chain.label(), "propagation_enclosure");
    let net = chain.stage("net").expect("net");
    assert!((net.value("lower").unwrap() + 0.4).abs() < 1e-12);
    assert!((net.value("upper").unwrap() - 1.9).abs() < 1e-12);
}

/// Sampling draws 1, 2, 3 plus a bias in [0, 1] give row envelopes [1, 2], [2, 3], [3, 4] and
/// endpoint means 2 and 3 exactly. This source assertion is unearned.
#[test]
fn an_assumption_envelope_is_the_sampling_mean_shifted_by_the_interval_ends() {
    antecedent::evidence_unit!("capability", "propagation_chain.propagation_chain");
    // Sampling draws {1, 2, 3} plus a bias in [0, 1]: the row envelopes average to [2, 3].
    let draft = PropagationChain::draft(
        TableConstruction::JointDraws,
        ChainReading::AssumptionEnvelope,
        "answer",
        vec![
            ChainSourceWire::draws("estimate", LawMeaning::Sampling, "table", &[1.0, 2.0, 3.0]),
            ChainSourceWire::interval("bias", 0.0, 1.0),
        ],
        vec![ChainStageWire::new(
            "answer",
            StageKind::DerivedQuantity,
            &["estimate", "bias"],
            ChainOpWire::binary("sum"),
        )],
    )
    .with_output_quantity(ScientificQuantityWire {
        version: 1,
        variable_id: "study.estimate_plus_bias".into(),
        variable_name: "Estimate plus bias".into(),
        role: "outcome".into(),
        units: "points".into(),
        population_id: "target".into(),
        regime_id: "observed".into(),
        horizon: 1,
        functional_id: "mean".into(),
        conditioning: Vec::new(),
        transform_id: "identity".into(),
    });
    let plan = compile_propagation_chain(draft, &ctx()).expect("compiles");
    let chain = plan.execute(&ctx()).expect("executes");
    let (lower, upper, _) = chain.output_envelope().expect("envelope rows");
    let lower: Vec<f64> = lower.iter().map(|bits| f64::from_bits(*bits)).collect();
    let upper: Vec<f64> = upper.iter().map(|bits| f64::from_bits(*bits)).collect();
    assert_eq!(lower, vec![1.0, 2.0, 3.0]);
    assert_eq!(upper, vec![2.0, 3.0, 4.0]);
    let answer = chain.answer().expect("answer");
    assert!((answer.value("lower").unwrap() - 2.0).abs() < 1e-12);
    assert!((answer.value("upper").unwrap() - 3.0).abs() < 1e-12);
}

/// Withdrawing a source invalidates exactly the stage that depends on it, leaves the other stage
/// bit for bit unchanged, the exported record is consumed to identical results and the linear total
/// has mean 1.0. This source assertion is unearned.
#[test]
fn withdrawing_a_source_invalidates_exactly_its_dependents_and_replay_is_exact() {
    antecedent::evidence_unit!("capability", "propagation_chain.propagation_chain");
    let x = grid(0.5, 0.6);
    let z = grid(0.0, 1.0);
    let chain = PropagationChain::seal(
        PropagationChain::draft(
            TableConstruction::JointDraws,
            ChainReading::Spread,
            "total",
            vec![
                ChainSourceWire::draws("x", LawMeaning::Posterior, "table", &x)
                    .with_factor(SharedFactorKind::Row, "rows-x"),
                ChainSourceWire::draws("z", LawMeaning::Posterior, "table", &z)
                    .with_factor(SharedFactorKind::Prior, "prior-z"),
            ],
            vec![
                ChainStageWire::new(
                    "scaled",
                    StageKind::Transport,
                    &["x"],
                    ChainOpWire::affine(
                        ChainCoefficientWire::fixed(2.0),
                        ChainCoefficientWire::fixed(0.0),
                    ),
                ),
                ChainStageWire::new(
                    "total",
                    StageKind::DerivedQuantity,
                    &["scaled", "z"],
                    ChainOpWire::binary("sum"),
                ),
            ],
        ),
        &ctx(),
    )
    .expect("seals");
    assert_eq!(chain.dependents_of("z").expect("plan"), vec!["total".to_owned()]);
    let withdrawn = chain.withdraw("z", &ctx()).expect("changes");
    assert_eq!(withdrawn.stage("scaled"), chain.stage("scaled"));
    assert_eq!(withdrawn.stage("scaled").unwrap().status, STATUS_CURRENT);
    assert_eq!(withdrawn.stage("total").unwrap().status, STATUS_INVALIDATED);
    let bytes = chain.export().expect("exports");
    #[cfg(feature = "evidence-trace")]
    let before = chain_publications();
    let consumed =
        consume_propagation_chain(&bytes, Some(chain.identity()), &ctx()).expect("consumes");
    #[cfg(feature = "evidence-trace")]
    assert_eq!(chain_publications(), before);
    assert_eq!(consumed.results, chain.results());
    // total = 2x + z: mean 1.0, variance 4 * 0.36 + 1 on independent-looking aligned draws is
    // not asserted; only the linear mean is a truth independent of the pairing.
    let total = chain.stage("total").unwrap().value("mean").unwrap();
    assert!((total - 1.0).abs() < 1e-9);
}
