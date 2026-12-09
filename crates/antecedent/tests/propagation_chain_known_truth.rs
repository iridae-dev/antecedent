//! Known-truth checks of the compiled propagation chain. Every expected value
//! is a closed form of the declared inputs (moments of a normal law, interval
//! arithmetic, the moment-generating function of a normal), never a value
//! produced by this library: the chain is compiled, executed through its
//! retained program, and compared with the algebra.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::analysis::claim_decision_programs::SuppliedClaimSet;
use antecedent::analysis::composition::{BundleBuilder, NodeKind};
use antecedent::analysis::composition_decision_terminal::compile_posterior_decision_bundle_recomputation;
use antecedent::analysis::propagation_chain::{
    PropagationChain, compile_propagation_chain, consume_propagation_chain,
    independent_product_table,
};
use antecedent::analysis::tradeoff_decision_programs::compile_tradeoff_structural_decision;
use antecedent_contract::dependence::SharedFactorKind;
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, StageKind, TableConstruction,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_design::decision_adapters::{ClaimProbability, SuppliedClaim};
use antecedent_design::decision_artifact::{
    DecisionContractArtifact, DecisionResultArtifact, decision_result_fingerprint, source_digest,
};
use antecedent_design::decision_contract::{
    ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy, UtilityExpr,
};
use antecedent_design::decision_eval::{Verdict, evaluate_contract};
use antecedent_design::decision_robustness::AtomSupport;
use antecedent_design::decision_structural::AtomEvidence;
use antecedent_design::preference_certified::{CertifiedVerdict, StructuralCertifiedVerdict};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::{
    PreferenceEvaluationOptions, StructuralPreferenceEvaluation,
};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr, PreferenceParameter, PreferenceSet, ValueModel, shape,
};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::propagation_chain_record::{
    ChainCoefficientWire, ChainOpWire, ChainSourceWire, ChainStageWire, ChainUnaryWire,
    STATUS_CURRENT, STATUS_INVALIDATED,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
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
    let table =
        independent_product_table(&[vec![0.0, 2.0], vec![0.0, 2.0]], Some(16)).expect("table");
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

// --- a parameter-posterior decision recomputed from its bundle --------------------------------

fn coefficient() -> ScientificQuantity {
    ScientificQuantity {
        variable_id: "coefficient".into(),
        variable_name: "coefficient".into(),
        role: QuantityRole::Outcome,
        units: "units".into(),
        population_id: "target".into(),
        regime_id: "observational".into(),
        horizon: 0,
        functional_id: "coefficient".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// Four equally weighted parameter-posterior draws of the coefficient: 0.5, 1, 2, 4.
fn coefficient_posterior() -> DistributionArtifact {
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::ParameterPosterior,
        &[coefficient()],
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "declared".into(),
            provider_id: "fixture".into(),
            rng_id: "fixture".into(),
            snapshot_id: "one".into(),
            causal_contract_id: "model".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [4, 1],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::PointOnly,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        vec![0.5, 1.0, 2.0, 4.0],
    )
    .unwrap()
}

/// `use` is worth `x - 1.5`, `hedge` is worth `min(x, 1) - 0.75` and `baseline` is worth 0.
fn coefficient_contract() -> DecisionContract {
    let action = |id: &str, utility| DecisionAction {
        id: id.into(),
        kind: ActionKind::Policy,
        inputs: vec![coefficient()],
        utility,
    };
    DecisionContract {
        actions: vec![
            action("use", UtilityExpr::difference(UtilityExpr::Input(0), UtilityExpr::Const(1.5))),
            action(
                "hedge",
                UtilityExpr::difference(
                    UtilityExpr::Min(
                        Box::new(UtilityExpr::Input(0)),
                        Box::new(UtilityExpr::Const(1.0)),
                    ),
                    UtilityExpr::Const(0.75),
                ),
            ),
            action(
                "baseline",
                UtilityExpr::product(UtilityExpr::Input(0), UtilityExpr::Const(0.0)),
            ),
        ],
        utility_units: "units".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    }
}

/// The compiled recomputation of a parameter-posterior decision bundle returns a receipt whose
/// decision fingerprint is the fingerprint of the decision written out by hand from the four
/// posterior draws 0.5, 1, 2, 4: expected utilities 0.375 (use), 0.125 (hedge, not the 0.25 of the
/// utility at the posterior mean) and 0 (baseline); expected regrets 0.4375, 0.6875, 0.8125 and
/// largest regrets 1, 2.25, 2.5; use uniquely optimal; EVPI 0.8125 - 0.375 = 0.4375; four
/// effective draws. Every hand value is a dyadic rational, so the fingerprint comparison is exact.
#[test]
fn a_recomputed_posterior_decision_receipt_fingerprints_the_hand_scored_decision() {
    // Per-draw utilities: use (-1, -0.5, 0.5, 2.5), hedge (-0.25, 0.25, 0.25, 0.25), baseline 0;
    // the per-draw best is (0, 0.25, 0.5, 2.5), mean 0.8125.
    let hand_utility = [0.375, 0.125, 0.0];
    let hand_expected_regret = [0.4375, 0.6875, 0.8125];
    let hand_max_regret = [1.0, 2.25, 2.5];
    let hand_evpi = 0.8125 - 0.375;

    let ctx = ExecutionContext::for_tests(77);
    let source = coefficient_posterior();
    let contract = coefficient_contract();
    // The embedded terminal the bundle claims; the recomputation scores it afresh.
    let embedded = evaluate_contract(&contract, &source).unwrap();
    let mut builder = BundleBuilder::new();
    builder
        .add_artifact(
            Some("contract"),
            NodeKind::DecisionContract,
            &DecisionContractArtifact::new(contract.clone()).unwrap().to_bytes("contract").unwrap(),
        )
        .unwrap();
    builder
        .add_artifact(Some("source"), NodeKind::Distribution, &source.to_bytes("source").unwrap())
        .unwrap();
    builder
        .add_artifact(
            Some("result"),
            NodeKind::DecisionResult,
            &DecisionResultArtifact::new(embedded.clone(), &source).to_bytes("result").unwrap(),
        )
        .unwrap();
    builder.connect("contract", "result").unwrap();
    builder.connect("source", "result").unwrap();
    let bundle = builder.build().unwrap();
    let plan =
        compile_posterior_decision_bundle_recomputation(bundle, "result", contract, source.clone())
            .unwrap();
    let receipt = plan.execute(&ctx).unwrap();
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.posterior_decision_bundle_recomputation"
    );
    assert_eq!(receipt.terminal_node, "result");

    // The hand-scored decision: every number the fingerprint reads is overwritten by its hand
    // value (the identities, labels and lineage are carried from the claim).
    let mut hand = embedded;
    assert_eq!(hand.actions.len(), 3);
    for (index, action) in hand.actions.iter_mut().enumerate() {
        assert!(
            (action.expected_utility - hand_utility[index]).abs() < 1e-12,
            "{}: {}",
            action.id,
            action.expected_utility
        );
        action.admissible = true;
        action.exclusions.clear();
        action.expected_utility = hand_utility[index];
        action.value = hand_utility[index];
        action.expected_regret = Some(hand_expected_regret[index]);
        action.max_regret = Some(hand_max_regret[index]);
    }
    hand.verdict = Verdict::UniquelyOptimal("use".into());
    hand.evpi = Some(hand_evpi);
    hand.n_draws = 4;
    hand.effective_draws = 4.0;
    assert_eq!(
        receipt.decision_fingerprint,
        decision_result_fingerprint(&hand, &source_digest(&source)).unwrap()
    );
}

// --- a certified decision across structures and a preference set ------------------------------

fn tradeoff_quantity(variable: &str, action: usize, units: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: variable.into(),
        variable_name: variable.into(),
        role: QuantityRole::Outcome,
        units: units.into(),
        population_id: "target".into(),
        regime_id: format!("do(a={action})"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

fn tradeoff_attributes() -> Vec<Attribute> {
    vec![
        Attribute { id: "benefit".into(), units: "events".into() },
        Attribute { id: "cost".into(), units: "usd".into() },
    ]
}

/// Value `benefit - w * cost` with `w` in `[0, 1]`, actions A and B, worst case over structures of
/// the expected regret, and a choice required to be best everywhere in the set.
fn tradeoff_contract() -> PreferenceContract {
    let model = ValueModel {
        attributes: tradeoff_attributes(),
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "w".into(),
                units: "events/usd".into(),
                lower: 0.0,
                upper: 1.0,
                assumption_id: "w-judgment".into(),
            }],
            vec![],
        ),
        value: PreferenceExpr::difference(
            shape::rate(0),
            PreferenceExpr::product(PreferenceExpr::Parameter(0), shape::rate(1)),
        ),
        utility_units: "events".into(),
    };
    let actions = ["A", "B"]
        .iter()
        .enumerate()
        .map(|(a, id)| PreferenceAction {
            id: (*id).into(),
            kind: ActionKind::Intervention,
            inputs: model
                .attributes
                .iter()
                .map(|attribute| {
                    ActionInput::Quantity(tradeoff_quantity(&attribute.id, a, &attribute.units))
                })
                .collect(),
        })
        .collect();
    PreferenceContract {
        actions,
        model,
        criterion: DecisionCriterion::ExpectedRegret,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::Maximin,
        preference_policy: PreferencePolicy::RequireInvariantBestAction,
    }
}

/// Three draws weighted 1, 1, 2: A has benefit (8, 12, 10) and cost (3, 5, 4), B has benefit
/// (9, 5, 4) and cost 1; `scale` multiplies every benefit.
fn tradeoff_law(scale: f64) -> DistributionArtifact {
    let arms = [[[8.0, 12.0, 10.0], [3.0, 5.0, 4.0]], [[9.0, 5.0, 4.0], [1.0, 1.0, 1.0]]];
    let mut columns = Vec::new();
    for a in 0..arms.len() {
        for attribute in tradeoff_attributes() {
            columns.push(tradeoff_quantity(&attribute.id, a, &attribute.units));
        }
    }
    let mut draws = Vec::new();
    for i in 0..3 {
        for arm in &arms {
            draws.push(arm[0][i] * scale);
            draws.push(arm[1][i]);
        }
    }
    let identity = DistributionIdentity::new(
        DistributionMeaningWire::InterventionalPredictive,
        &columns,
        DrawAlignment::Joint,
        DistributionProvenance {
            source_id: "enumerated".into(),
            provider_id: "exact-law".into(),
            rng_id: "deterministic_exact".into(),
            snapshot_id: "enumeration-1".into(),
            causal_contract_id: "checked-contract".into(),
        },
    )
    .unwrap();
    DistributionArtifact::new(
        DistributionMetadata {
            version: 1,
            identity,
            axes: ["draw".into(), "quantity".into()],
            shape: [3, columns.len()],
            weights: Some(vec![1.0, 1.0, 2.0]),
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        draws,
    )
    .unwrap()
}

fn tradeoff_structure(id: &str, scale: f64) -> SuppliedClaim {
    SuppliedClaim {
        id: id.into(),
        probability: ClaimProbability::Unspecified,
        evidence: AtomEvidence::Evaluated(Box::new(tradeoff_law(scale))),
        support: AtomSupport::supported(),
    }
}

/// The compiled certified decision across two structures (benefits scaled by 1 and 0.9) and the
/// preference set `w` in `[0, 1]` chooses A as necessarily best, against the hand trade-off: per
/// draw B leads only in the first draw, so A's expected regret is `(1 + 2w) / 4` (structure 1)
/// and `(0.9 + 2w) / 4` (structure 2) and B's is `(19 - 10w) / 4` and `(17.1 - 10w) / 4`; the
/// worst case over structures is `(1 + 2w) / 4` in `[0.25, 0.75]` for A and `(19 - 10w) / 4` in
/// `[2.25, 4.75]` for B, so A has the smaller worst-case regret at every `w` (the switch would be
/// at `w = 1.5`). The combined enclosures of the worst-case expected regret contain those hand
/// ranges (outward-rounded, so containment to 1e-9).
#[test]
fn a_certified_decision_across_structures_chooses_the_hand_minimax_expected_regret_action() {
    let ctx = ExecutionContext::for_tests(17);
    let program = compile_tradeoff_structural_decision(
        tradeoff_contract(),
        None,
        PreferenceEvaluationOptions::default(),
        SuppliedClaimSet::GraphDependent(vec![
            tradeoff_structure("g1", 1.0),
            tradeoff_structure("g2", 0.9),
        ]),
        &ctx,
    )
    .unwrap();
    assert_eq!(program.lowered().route(), "TradeoffCertifiedStructuralDecision");
    let evaluation = program.execute(&ctx).unwrap();
    antecedent::evidence_unit!(
        "capability",
        "propagation_chain.tradeoff_certified_structural_decision"
    );
    let StructuralPreferenceEvaluation::Certified(result) = evaluation else {
        panic!("the worst case of expected regret is answered by the certified route");
    };
    assert_eq!(
        result.verdict,
        StructuralCertifiedVerdict::Combined(CertifiedVerdict::NecessarilyBest("A".into())),
        "{result:?}"
    );
    let combined = result.combined.as_ref().expect("Maximin combines the structures");
    let hand = [("A", 0.25, 0.75), ("B", 2.25, 4.75)];
    for (action, (id, low, high)) in combined.actions.iter().zip(hand) {
        assert_eq!(action.id, id);
        let (lower, upper) = action.value_bounds.expect("an admissible action has bounds");
        assert!(lower <= low + 1e-9 && upper >= high - 1e-9, "{id}: [{lower}, {upper}]");
    }
    assert!((combined.actions[0].best_fraction - 1.0).abs() < 1e-12, "{combined:?}");
    assert!(combined.actions[1].best_fraction.abs() < 1e-12, "{combined:?}");
}
