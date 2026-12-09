//! Measurement assays for preference, recovery and effect-constancy products that had no source
//! assay.
//!
//! * Certified preference enclosure: value `x0 - w^2 x1` over `w in [0, 1]` with two equally
//!   weighted draws, decided through the compiled trade-off route (the squared parameter is a
//!   shape parameter, so the route rule sends every policy to the certified family); by hand
//!   `A` is worth `10 - 4w^2` in `[6, 10]` and `B` is worth `6 - w^2` in `[5, 6]`, so `A` is
//!   necessarily best and `B`'s regret is `4 - 3w^2` in `[1, 4]`.
//! * Choice-model trade-off interval: logit choices at consistency 1 and trade-off 1.5 among
//!   three options; the `theta_hat +- z se` interval is scored for coverage of 1.5.
//! * Sampled observation recovery BCa: the recovered effect, the grouped delete-one jackknife,
//!   the acceleration, the bias correction and the BCa endpoints against an every-row
//!   delete-one reference and a Simpson-integral normal law written here.
//! * Effect-constancy consumers: the oriented contrast of a covariance-declared pair and of an
//!   independent all-pairs family, with the variance of a difference, the two-sided normal tail
//!   and the Holm step-down written here.
//!
//! Ignored tests run via `assurance/measurement.sh`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    reason = "small fixture sizes; each product keeps its declared truth in one test"
)]

mod common;

#[path = "../../antecedent-estimate/tests/support/recovery_scm.rs"]
mod recovery_scm;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::Study;
use antecedent::analysis::claim_decision_programs::ContractSource;
use antecedent::analysis::effect_constancy::{
    DependenceWire, EffectConstancy, EffectConstancyRequestWire, EffectEstimandWire, FamilyWire,
    PartitionWire,
};
use antecedent::analysis::effect_constancy_consumers::ConstancyConsumers;
use antecedent::analysis::preference_learning_programs::compile_choice_model;
use antecedent::analysis::tradeoff_decision_programs::compile_tradeoff_decision;
use antecedent_contract::QuantityRole;
use antecedent_contract::ScientificQuantity;
use antecedent_core::ExecutionContext;
use antecedent_design::choice_record::{
    BeliefSource, ChoiceOption, ChoiceRecord, ChoiceRecordSet, OptionBelief, Pooling,
};
use antecedent_design::decision_contract::{ActionKind, DecisionCriterion, StructuralPolicy};
use antecedent_design::preference_certified::{
    CertifiedOptions, CertifiedPreferenceResult, CertifiedVerdict,
};
use antecedent_design::preference_choice_model::{
    CALIBRATION_INTERVAL_METHOD, ChoiceModelOptions, CovarianceKind, calibration_basis,
};
use antecedent_design::preference_contract::{
    ActionInput, PreferenceAction, PreferenceContract, PreferencePolicy,
};
use antecedent_design::preference_evaluation::{PreferenceEvaluation, PreferenceEvaluationOptions};
use antecedent_design::preference_model::{
    Attribute, PreferenceExpr as P, PreferenceParameter, PreferenceSet, ValueModel,
};
use antecedent_estimate::{
    ObservationPattern, ObservationRow, SampledObservationInput, SampledRecoveryConfig,
    derive_sampled_recovery,
};
use antecedent_graph::{Admg, DenseNodeId, NodeRef};
use antecedent_identify::{RecoveredEffectQuery, RecoveryLimits};
use antecedent_io_core::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io_core::quantity_wire::DistributionMeaningWire;
use recovery_scm::{MModel, Rng, SNAPSHOT};

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_n, grid_seed, map_replicates, n_sim,
    uniform,
};

const LEVEL: f64 = 0.95;

/// Score one exact fixture of `unit`'s `product` and fail it on a miss.
fn score(
    unit: &str,
    product: &'static str,
    test: &'static str,
    query: &str,
    rows: u64,
    values: &[f64],
    passed: bool,
) {
    let mut tally =
        CoverageTally::for_record(RecordKey { test, dgp: "known_truth", interval: "none" }, LEVEL)
            .labelled("known_truth")
            .measures("capability", unit)
            .for_product(product);
    tally.bind_validation(
        &Construction {
            query: query.into(),
            graph_class: "NotApplicable".into(),
            structure: "fixed".into(),
            modality: "tabular".into(),
            inference: "Frequentist".into(),
            estimator: String::new(),
            interval_method: "none".into(),
            se_kind: String::new(),
            dependence: "iid".into(),
            posterior: String::new(),
            functional: String::new(),
            identification: "point".into(),
            reported_level: LEVEL,
            unit: Some(format!("capability\t{unit}")),
        },
        ScopeFacts {
            row_count: rows,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&values.to_vec(), passed);
    tally.assert_exact_fixture("within_the_declared_tolerance_of_the_known_truth");
}

fn flag(value: bool) -> f64 {
    f64::from(u8::from(value))
}

// ---------------------------------------------------------------------------------------------
// Certified preference enclosure
// ---------------------------------------------------------------------------------------------

const UNITS: &str = "u";

fn quantity(name: &str) -> ScientificQuantity {
    ScientificQuantity {
        variable_id: name.into(),
        variable_name: name.into(),
        role: QuantityRole::Outcome,
        units: UNITS.into(),
        population_id: "target".into(),
        regime_id: format!("do({name}=1)"),
        horizon: 0,
        functional_id: "outcome".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    }
}

/// The exact two-draw law of the gains and costs of `A` and `B`.
fn affine_law() -> DistributionArtifact {
    let names = ["a_gain", "a_cost", "b_gain", "b_cost"];
    let rows: [[f64; 4]; 2] = [[9.0, 3.0, 6.0, 0.0], [11.0, 5.0, 6.0, 2.0]];
    let columns: Vec<ScientificQuantity> = names.iter().map(|name| quantity(name)).collect();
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
            shape: [rows.len(), names.len()],
            weights: None,
            supported: None,
            calibration: DistributionCalibration::Exact,
            trust: DistributionTrust::Unverified,
            legacy_posterior: None,
            legacy_bindings: None,
        },
        rows.iter().flat_map(|row| row.iter().copied()).collect(),
    )
    .unwrap()
}

fn affine_contract(policy: PreferencePolicy) -> PreferenceContract {
    let action = |id: &str, gain: &str, cost: &str| PreferenceAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![ActionInput::Quantity(quantity(gain)), ActionInput::Quantity(quantity(cost))],
    };
    PreferenceContract {
        model: ValueModel {
            attributes: (0..2)
                .map(|k| Attribute { id: format!("x{k}"), units: UNITS.into() })
                .collect(),
            preferences: PreferenceSet::new(
                vec![PreferenceParameter {
                    id: "w".into(),
                    units: "u/u".into(),
                    lower: 0.0,
                    upper: 1.0,
                    assumption_id: "w-judgment".into(),
                }],
                vec![],
            ),
            // `w` enters squared: a shape parameter, so the contract compiles to the certified
            // family (`propagation_chain.tradeoff_certified_law_decision`) under every policy.
            value: P::difference(
                P::Attribute(0),
                P::product(P::product(P::Parameter(0), P::Parameter(0)), P::Attribute(1)),
            ),
            utility_units: UNITS.into(),
        },
        actions: vec![action("A", "a_gain", "a_cost"), action("B", "b_gain", "b_cost")],
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: vec![],
        target_population: "target".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
        preference_policy: policy,
    }
}

/// Encloses `[lo, hi]` and is within `slack` of it.
fn tight(bounds: Option<(f64, f64)>, lo: f64, hi: f64, slack: f64) -> bool {
    bounds.is_some_and(|(l, h)| l <= lo && h >= hi && lo - l <= slack && h - hi <= slack)
}

fn bounds_of(result: &CertifiedPreferenceResult, id: &str) -> Option<(f64, f64)> {
    result.actions.iter().find(|a| a.id == id).and_then(|a| a.value_bounds)
}

#[doc = "antecedent-measurement-group 2321 once"]
#[doc = "antecedent-measurement-assay capability:propagation_chain.tradeoff_certified_law_decision preference_decision.certified.enclosure cov.preference_certified.not_applicable.frequentist.none.l95.certified_enclosure_matches_the_hand_margins.v2_validation_not_applicable.known_truth"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn certified_enclosure_matches_the_hand_margins() {
    // E[x0 - w^2 x1] is 10 - 4w^2 for A and 6 - w^2 for B on w in [0, 1]: A's value lies in
    // [6, 10], B's in [5, 6], A beats B by 4 - 3w^2 >= 1 everywhere, so one box certifies A
    // necessarily best and B's worst-case regret is 4. Maximin and minimax regret both choose A.
    let test = "certified_enclosure_matches_the_hand_margins";
    let options = PreferenceEvaluationOptions {
        certified: CertifiedOptions {
            max_boxes: Some(64),
            min_width_fraction: 0.0,
            tie_tolerance: 1e-9,
        },
        ..PreferenceEvaluationOptions::default()
    };
    let ctx = ExecutionContext::for_tests(1);
    let decide = |policy: PreferencePolicy| -> CertifiedPreferenceResult {
        let evaluation = compile_tradeoff_decision(
            affine_contract(policy),
            None,
            options,
            ContractSource::Law(affine_law()),
            &ctx,
        )
        .unwrap_or_else(|error| panic!("{test}: {error:?}"))
        .execute(&ctx)
        .unwrap_or_else(|error| panic!("{test}: {error:?}"));
        match evaluation {
            PreferenceEvaluation::Certified(result) => *result,
            PreferenceEvaluation::Exact(_) => panic!("{test}: the exact route answered"),
        }
    };
    let invariant = decide(PreferencePolicy::RequireInvariantBestAction);
    let maximin = decide(PreferencePolicy::Maximin);
    let regret = decide(PreferencePolicy::MinimaxRegret);
    let a = bounds_of(&invariant, "A");
    let b = bounds_of(&invariant, "B");
    let b_regret = invariant
        .actions
        .iter()
        .find(|action| action.id == "B")
        .and_then(|action| action.worst_case_regret_bounds);
    let passed = invariant.verdict == CertifiedVerdict::NecessarilyBest("A".into())
        && tight(a, 6.0, 10.0, 1e-9)
        && tight(b, 5.0, 6.0, 1e-9)
        && b_regret.is_some_and(|(low, high)| low <= 4.0 && (4.0..4.0 + 1e-9).contains(&high))
        && maximin.verdict == CertifiedVerdict::WorstCaseChoice("A".into())
        && regret.verdict == CertifiedVerdict::MinimaxRegretChoice("A".into());
    let (a, b) = (a.unwrap_or((f64::NAN, f64::NAN)), b.unwrap_or((f64::NAN, f64::NAN)));
    let values = vec![
        a.0,
        a.1,
        b.0,
        b.1,
        b_regret.map_or(f64::NAN, |(_, high)| high),
        flag(invariant.verdict == CertifiedVerdict::NecessarilyBest("A".into())),
    ];
    assert!(passed, "{test}: {values:?}");
    score(
        "propagation_chain.tradeoff_certified_law_decision",
        "preference_decision.certified.enclosure",
        test,
        "PreferenceCertified",
        2,
        &values,
        passed,
    );
}

// ---------------------------------------------------------------------------------------------
// Choice-model trade-off interval
// ---------------------------------------------------------------------------------------------

const TRUE_TRADE_OFF: f64 = 1.5;
const CONSISTENCY: f64 = 1.0;
const OPTIONS: usize = 3;

fn choice_value_model() -> ValueModel {
    ValueModel {
        attributes: vec![
            Attribute { id: "cost".into(), units: "usd".into() },
            Attribute { id: "benefit".into(), units: "events".into() },
        ],
        preferences: PreferenceSet::new(
            vec![PreferenceParameter {
                id: "t".into(),
                units: "usd/event".into(),
                lower: -10.0,
                upper: 10.0,
                assumption_id: "declared_trade_off".into(),
            }],
            Vec::new(),
        ),
        value: P::sum(P::Attribute(0), P::product(P::Parameter(0), P::Attribute(1))),
        utility_units: "usd".into(),
    }
}

/// `n` records whose choices follow the logit model at the true consistency and trade-off.
fn choice_records(model: &ValueModel, n: usize, seed: u64) -> ChoiceRecordSet {
    let mut next = uniform(seed, 31);
    let list = (0..n)
        .map(|index| {
            let means: Vec<Vec<f64>> =
                (0..OPTIONS).map(|_| vec![4.0 * next() - 2.0, 2.0 * next()]).collect();
            let chosen = means
                .iter()
                .map(|option| {
                    let gumbel = -(-next().max(f64::MIN_POSITIVE).ln()).ln();
                    CONSISTENCY * (option[0] + TRUE_TRADE_OFF * option[1]) + gumbel
                })
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(&right.1))
                .map_or(0, |(position, _)| position);
            ChoiceRecord {
                id: format!("r{index}"),
                decider: "decider".into(),
                options: means
                    .into_iter()
                    .enumerate()
                    .map(|(position, option)| ChoiceOption {
                        id: format!("o{position}"),
                        belief: OptionBelief::Means(option),
                    })
                    .collect(),
                chosen: format!("o{chosen}"),
                belief_source: BeliefSource::RecordedForecast { source_id: "simulated".into() },
                observation_rows: vec![format!("row-{index}")],
            }
        })
        .collect();
    ChoiceRecordSet {
        attributes: model.attributes.clone(),
        population: "simulated decision makers".into(),
        records: list,
        pooling: Pooling::Pooled { assumption_id: "assumption.one_decider".into() },
    }
}

#[doc = "antecedent-measurement-group 2322 grid"]
#[doc = "antecedent-measurement-assay capability:associational.preference_choice_model preference_learning.choice_model.interval cov.preference_trade_off_from_choices.not_applicable.frequentist.wald_delta_method.l95.choice_model_interval_covers_the_simulated_trade_off.v2_validation_not_applicable"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn choice_model_interval_covers_the_simulated_trade_off() {
    // One decision-maker, three options per record, value `x0 + t x1` with `x0` uniform on
    // (-2, 2) and `x1` uniform on (0, 2); the chosen option maximises `V + Gumbel` at
    // consistency 1 and trade-off 1.5. Records on the three-point grid around 200. The record is
    // keyed by the runtime construction of `calibration_basis`.
    let test = "choice_model_interval_covers_the_simulated_trade_off";
    let n = grid_n(200);
    let model = choice_value_model();
    let options =
        ChoiceModelOptions { level: LEVEL, n_draws: 200, ..ChoiceModelOptions::default() };
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "one_decider_three_options_uniform_attributes_logit_choices_consistency_1_trade_off_1.5",
            interval: CALIBRATION_INTERVAL_METHOD,
        },
        LEVEL,
    )
    .measures("capability", "associational.preference_choice_model")
    .for_product("preference_learning.choice_model.interval");
    let basis = calibration_basis(CovarianceKind::Model, 1, n as u64, LEVEL);
    let results = map_replicates(n_sim(), |replicate| {
        let seed = grid_seed(0x3454_0000 + replicate);
        let set = choice_records(&model, n, seed);
        let ctx = ExecutionContext::for_tests(seed);
        let result =
            compile_choice_model(model.clone(), set, options, &ctx).ok()?.execute(&ctx).ok()?;
        let estimate = *result.pooled?;
        if estimate.covariance_kind != CovarianceKind::Model || estimate.n_records != n {
            return None;
        }
        Some(estimate.parameters.first()?.interval)
    });
    for result in results {
        let Some(interval) = result else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &Construction {
                query: basis.query.to_string(),
                graph_class: basis.graph_class.to_string(),
                structure: basis.structure.to_string(),
                modality: basis.modality.to_string(),
                inference: basis.inference.to_string(),
                estimator: basis.estimator.to_string(),
                interval_method: basis.interval_method.to_string(),
                se_kind: basis.se_kind.to_string(),
                dependence: basis.dependence.to_string(),
                posterior: basis.posterior.to_string(),
                functional: basis.functional.to_string(),
                identification: basis.identification.to_string(),
                reported_level: basis.level,
                unit: Some("capability\tassociational.preference_choice_model".into()),
            },
            ScopeFacts {
                row_count: basis.row_count,
                replicates_ok: basis.replicates_ok,
                posterior_draws: basis.posterior_draws,
                unidentified_mass: basis.unidentified_mass,
            },
            if basis.validation.is_empty() { "unknown" } else { &basis.validation },
        );
        tally.record(Some(interval), TRUE_TRADE_OFF);
    }
    tally.assert();
}

// ---------------------------------------------------------------------------------------------
// Sampled observation recovery BCa
// ---------------------------------------------------------------------------------------------

// Nodes: X0 = 0, X1 = 1, O = 2, R0 = 3, R1 = 4 (proxies 5, 6).
const EDGES: [(u32, u32); 3] = [(0, 1), (2, 0), (2, 1)];
const P_O: f64 = 0.4;
const P_X0: [f64; 2] = [0.3, 0.7];
const P_X1: [f64; 4] = [0.2, 0.5, 0.6, 0.8];
const P_R0: [f64; 2] = [0.5, 0.8];
const P_R1: [f64; 2] = [0.6, 0.9];

fn bern(p1: f64, level: u8) -> f64 {
    if level == 1 { p1 } else { 1.0 - p1 }
}

fn recovery_model() -> MModel {
    let mut model = MModel::new(2, 1, &EDGES, &[vec![2], vec![0]], 5).unwrap();
    model.mechanisms.insert(2, vec![P_O]);
    model.mechanisms.insert(0, P_X0.to_vec());
    model.mechanisms.insert(1, P_X1.to_vec());
    model.mechanisms.insert(3, P_R0.to_vec());
    model.mechanisms.insert(4, P_R1.to_vec());
    model
}

fn pattern_probabilities() -> BTreeMap<ObservationPattern, f64> {
    let mut out = BTreeMap::new();
    for o in 0..2u8 {
        for x0 in 0..2u8 {
            for x1 in 0..2u8 {
                for r0 in 0..2u8 {
                    for r1 in 0..2u8 {
                        let p = bern(P_O, o)
                            * bern(P_X0[usize::from(o)], x0)
                            * bern(P_X1[usize::from(2 * x0 + o)], x1)
                            * bern(P_R0[usize::from(o)], r0)
                            * bern(P_R1[usize::from(x0)], r1);
                        let pattern = ObservationPattern {
                            responses: r0 | (r1 << 1),
                            proxies: (r0 & x0) | ((r1 & x1) << 1),
                            fully: o,
                        };
                        *out.entry(pattern).or_insert(0.0) += p;
                    }
                }
            }
        }
    }
    out
}

fn seeded_rows(n: usize, seed: u64) -> Vec<ObservationRow> {
    let table: Vec<(ObservationPattern, f64)> = pattern_probabilities().into_iter().collect();
    let mut rng = Rng::new(seed);
    (0..n)
        .map(|i| {
            let u = (rng.next() >> 11) as f64 / (1u64 << 53) as f64;
            let mut acc = 0.0;
            let mut chosen = table[table.len() - 1].0;
            for (pattern, p) in &table {
                acc += p;
                if u < acc {
                    chosen = *pattern;
                    break;
                }
            }
            ObservationRow { id: i as u64, pattern: chosen }
        })
        .collect()
}

fn recovery_query(model: &MModel) -> RecoveredEffectQuery {
    let mut graph = Admg::empty();
    for n in 0..model.k + model.m {
        graph.add_node(NodeRef::Static(recovery_scm::v(n))).unwrap();
    }
    for (a, b) in EDGES {
        graph.insert_directed(DenseNodeId::from_raw(a), DenseNodeId::from_raw(b)).unwrap();
    }
    RecoveredEffectQuery {
        graph,
        outcomes: Arc::from([recovery_scm::v(1)]),
        treatments: Arc::from([recovery_scm::v(0)]),
    }
}

/// The recovered backdoor effect of `X0` on `X1` given `O`, from the counts by hand: each
/// complete cell is reweighted by the inverse response probabilities of `R0` given `O` and of
/// `R1` given `X0`.
fn independent_effect(rows: &[ObservationRow]) -> f64 {
    let n = rows.len() as f64;
    let mut o_count = [0.0; 2];
    let mut rt_count = [0.0; 2];
    let mut t_observed = [0.0; 2];
    let mut ry_observed = [0.0; 2];
    let mut complete = [[[0.0; 2]; 2]; 2];
    for row in rows {
        let p = row.pattern;
        let o = usize::from(p.fully);
        let t = usize::from(p.proxies & 1);
        let y = usize::from((p.proxies >> 1) & 1);
        o_count[o] += 1.0;
        if p.responses & 1 != 0 {
            rt_count[o] += 1.0;
            t_observed[t] += 1.0;
            if p.responses & 2 != 0 {
                ry_observed[t] += 1.0;
                complete[t][y][o] += 1.0;
            }
        }
    }
    let mut q = [[[0.0; 2]; 2]; 2];
    for t in 0..2 {
        for y in 0..2 {
            for o in 0..2 {
                q[t][y][o] = complete[t][y][o]
                    / n
                    / (rt_count[o] / o_count[o])
                    / (ry_observed[t] / t_observed[t]);
            }
        }
    }
    let total: f64 = q.iter().flatten().flatten().sum();
    (0..2)
        .map(|o| {
            let weight = (q[0][0][o] + q[0][1][o] + q[1][0][o] + q[1][1][o]) / total;
            weight
                * (q[1][1][o] / (q[1][0][o] + q[1][1][o]) - q[0][1][o] / (q[0][0][o] + q[0][1][o]))
        })
        .sum()
}

/// The standard normal law by composite Simpson integration.
fn reference_normal_cdf(x: f64) -> f64 {
    let steps = 4000;
    let h = x.abs() / f64::from(steps);
    let density = |z: f64| (-z * z / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let mut integral = density(0.0) + density(x.abs());
    for i in 1..steps {
        integral += if i % 2 == 0 { 2.0 } else { 4.0 } * density(f64::from(i) * h);
    }
    0.5 + x.signum() * integral * h / 3.0
}

fn reference_normal_inverse(p: f64) -> f64 {
    let (mut lo, mut hi) = (-8.0, 8.0);
    for _ in 0..60 {
        let mid = f64::midpoint(lo, hi);
        if reference_normal_cdf(mid) < p {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    f64::midpoint(lo, hi)
}

#[allow(
    clippy::cast_sign_loss,
    reason = "The reference indexes and counts are nonnegative in the generated fixture."
)]
#[doc = "antecedent-measurement-group 2323 once"]
#[doc = "antecedent-measurement-assay capability:structural.sampled_observation_recovery sampled_observation_recovery.bca cov.sampled_observation_recovery.not_applicable.frequentist.none.l95.bca_interval_matches_the_every_row_reference.v2_validation_not_applicable.known_truth"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[allow(
    clippy::float_cmp,
    reason = "the reference reproduces the declared exact-tie BCa convention"
)]
fn bca_interval_matches_the_every_row_reference() {
    let test = "bca_interval_matches_the_every_row_reference";
    let ctx = ExecutionContext::for_tests(1);
    let model = recovery_model();
    let derivation = derive_sampled_recovery(
        &model.graph,
        &model.query(),
        &model.catalog(),
        &recovery_query(&model),
        RecoveryLimits::default(),
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let data = SampledObservationInput {
        snapshot_id: SNAPSHOT.to_string(),
        rows: seeded_rows(2000, 8123),
    };
    let result = Study::compile_sampled_observation_recovery(
        (*derivation).clone(),
        data.clone(),
        SampledRecoveryConfig::bca(7142),
        &ctx,
    )
    .unwrap_or_else(|error| panic!("{test}: {error}"))
    .estimate(&ctx)
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let bca = result.receipt.bca.as_ref().expect("a BCa receipt");
    let mut passed = result.failed_replicates == 0
        && result.receipt.replicates.len() == 2000
        && (result.effect - independent_effect(&data.rows)).abs() < 1e-12;
    let mut every_row = Vec::with_capacity(data.rows.len());
    let mut reduced = data.rows.clone();
    for i in 0..data.rows.len() {
        let row = reduced.remove(i);
        let effect = independent_effect(&reduced);
        passed &= bca
            .jackknife
            .iter()
            .find(|r| r.pattern == row.pattern)
            .is_some_and(|grouped| (effect - grouped.effect).abs() < 1e-12);
        every_row.push(effect);
        reduced.insert(i, row);
    }
    let mean = every_row.iter().sum::<f64>() / every_row.len() as f64;
    let sum2 = every_row.iter().map(|x| (mean - x).powi(2)).sum::<f64>();
    let sum3 = every_row.iter().map(|x| (mean - x).powi(3)).sum::<f64>();
    let acceleration = sum3 / (6.0 * sum2.powf(1.5));
    passed &= (bca.acceleration - acceleration).abs() < 1e-10;
    let below = result.replicate_effects.iter().filter(|x| **x < result.effect).count();
    let ties = result.replicate_effects.iter().filter(|x| **x == result.effect).count();
    let z0 = reference_normal_inverse((below as f64 + 0.5 * ties as f64) / 2000.0);
    passed &= (bca.bias_correction - z0).abs() < 1e-7;
    let mut sorted = result.replicate_effects.clone();
    sorted.sort_by(f64::total_cmp);
    let mut endpoints = [0.0; 2];
    for (i, tail) in [0.025, 0.975].into_iter().enumerate() {
        let z = z0 + reference_normal_inverse(tail);
        let adjusted = reference_normal_cdf(z0 + z / (1.0 - acceleration * z));
        let index = adjusted * 1999.0;
        let lower = index.floor() as usize;
        endpoints[i] = sorted[lower] + (index - lower as f64) * (sorted[lower + 1] - sorted[lower]);
    }
    passed &= (result.interval.lower - endpoints[0]).abs() < 1e-7
        && (result.interval.upper - endpoints[1]).abs() < 1e-7;
    let values = vec![
        result.effect,
        bca.acceleration,
        bca.bias_correction,
        result.interval.lower,
        result.interval.upper,
        endpoints[0],
        endpoints[1],
    ];
    assert!(passed, "{test}: {values:?}");
    score(
        "structural.sampled_observation_recovery",
        "sampled_observation_recovery.bca",
        test,
        "SampledObservationRecovery",
        2000,
        &values,
        passed,
    );
}

// ---------------------------------------------------------------------------------------------
// Effect-constancy consumers
// ---------------------------------------------------------------------------------------------

/// Two-sided standard normal tails `erfc(|z| / sqrt(2))`, computed outside the product
/// (Python `math.erfc`): `z = 2` for the covariance-declared pair, and `z = d / sqrt(0.5)` for
/// `d = 1, 1.1, 0.1` in the independent family.
const P_Z2: f64 = 0.045_500_263_896_358_43;
const P_PAIRS: [f64; 3] =
    [0.157_299_207_050_285_16, 0.119_794_930_425_918_35, 0.887_537_083_981_715_2];

fn estimand() -> EffectEstimandWire {
    EffectEstimandWire {
        estimand: "ate_difference".into(),
        units: "outcome_units".into(),
        regime: "treat_vs_control".into(),
        population: "all_observed_h2".into(),
    }
}

fn partition(label: &str, effect: f64) -> PartitionWire {
    PartitionWire {
        label: label.into(),
        coordinate: format!("region:{label}"),
        support: "supported".into(),
        estimand: estimand(),
        effect,
        standard_error: 0.5,
    }
}

fn consumer(original: &EffectConstancy) -> ConstancyConsumers {
    ConstancyConsumers::consume(
        &original.export("constancy-calibration").unwrap(),
        original.identity(),
    )
    .unwrap()
}

/// Holm step-down adjusted p-values, written from the definition.
fn holm(p: &[f64]) -> Vec<f64> {
    let m = p.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let mut adjusted = vec![0.0; m];
    let mut running = 0.0_f64;
    for (rank, &index) in order.iter().enumerate() {
        running = running.max((p[index] * (m - rank) as f64).min(1.0));
        adjusted[index] = running;
    }
    adjusted
}

#[doc = "antecedent-measurement-group 2324 once"]
#[doc = "antecedent-measurement-assay capability:temporal.effect_constancy_consumers effect_constancy_consumers.1 cov.effect_constancy_review.not_applicable.frequentist.none.l95.consumer_contrasts_match_the_closed_forms.v2_validation_not_applicable.known_truth"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn consumer_contrasts_match_the_closed_forms() {
    use antecedent::analysis::effect_constancy_consumers::published_transport_diagnostic;

    // A pair with effects 1 and 2, standard errors 0.5 and covariance 0.125: Var(a - b) = 0.25,
    // so the difference -1 has standard error 0.5, z = -2 and p = erfc(sqrt 2); one contrast
    // leaves Holm the identity. An independent family 1, 2, 2.1 has pair variances 0.5 and
    // Holm-adjusted p-values from the step-down written here.
    let test = "consumer_contrasts_match_the_closed_forms";
    let covariance = EffectConstancy::evaluate_in(
        &EffectConstancyRequestWire {
            partitions: vec![partition("a", 1.0), partition("b", 2.0)],
            dependence: DependenceWire {
                kind: "covariance".into(),
                covariance: vec![0.25, 0.125, 0.125, 0.25],
            },
            family: FamilyWire { kind: "all_pairs".into(), reference: None },
            alpha: 0.05,
        },
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let ctx = ExecutionContext::for_tests(1);
    let pair = published_transport_diagnostic(&consumer(&covariance), "a", "b", &ctx)
        .unwrap_or_else(|error| panic!("{test}: {}", error.message));
    let mut values = vec![
        pair.contrast.difference,
        pair.contrast.standard_error,
        pair.contrast.p_value,
        pair.contrast.p_holm,
        flag(pair.contrast.rejected),
    ];
    let mut passed = (pair.contrast.difference + 1.0).abs() < 1e-12
        && (pair.contrast.standard_error - 0.5).abs() < 1e-12
        && (pair.contrast.p_value - P_Z2).abs() < 1e-9
        && (pair.contrast.p_holm - P_Z2).abs() < 1e-9
        && pair.contrast.rejected
        && pair.separate_transport_identification_required;
    let family = EffectConstancy::evaluate_in(
        &EffectConstancyRequestWire {
            partitions: vec![partition("p0", 1.0), partition("p1", 2.0), partition("p2", 2.1)],
            dependence: DependenceWire { kind: "independent".into(), covariance: vec![] },
            family: FamilyWire { kind: "all_pairs".into(), reference: None },
            alpha: 0.05,
        },
        &antecedent_core::ExecutionContext::for_tests(0),
    )
    .unwrap_or_else(|error| panic!("{test}: {error:?}"));
    let reader = consumer(&family);
    let adjusted = holm(&P_PAIRS);
    for (index, ((left, right), difference)) in
        [(("p0", "p1"), -1.0), (("p0", "p2"), -1.1), (("p1", "p2"), -0.1)].into_iter().enumerate()
    {
        let contrast = published_transport_diagnostic(&reader, left, right, &ctx)
            .unwrap_or_else(|error| panic!("{test}: {left}-{right}: {}", error.message))
            .contrast;
        passed &= (contrast.difference - difference).abs() < 1e-12
            && (contrast.standard_error - 0.5_f64.sqrt()).abs() < 1e-12
            && (contrast.p_value - P_PAIRS[index]).abs() < 1e-9
            && (contrast.p_holm - adjusted[index]).abs() < 1e-9
            && contrast.rejected == (adjusted[index] < 0.05);
        values.extend([
            contrast.difference,
            contrast.standard_error,
            contrast.p_value,
            contrast.p_holm,
        ]);
    }
    assert!(passed, "{test}: {values:?}");
    score(
        "temporal.effect_constancy_consumers",
        "effect_constancy_consumers.1",
        test,
        "EffectConstancyReview",
        5,
        &values,
        passed,
    );
}
