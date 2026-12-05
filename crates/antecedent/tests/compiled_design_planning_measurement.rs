//! Fixed compiled design-planning fixtures.
//!
//! Two equally weighted structures, `T -> Y` and the same edge plus `T <-> Y`.
//! The bidirected edge blocks `P(Y | do(T))`. Setting `T` removes that edge, so
//! both mutilated structures are identified. Half the posterior mass is
//! identified before the experiment and all of it after, so the identified-mass
//! gain is `1/2`.
//!
//! The adaptive policy search's held-out Wilson bound is scored by repeated sampling. A one-step
//! schedule takes the action `u` on `[0, 2]` for utility `u`; each draw's exposure is `u + e`
//! with `e ~ N(0, 1)` on common random draws, bounded by 2 with a tolerated violation share of
//! 0.1. The search selects `u` on the optimisation draws, and the held-out draws are independent
//! of that selection, so the held-out violation count is binomial with probability
//! `P(e > 2 - u) = 1 - Phi(2 - u)` of the selected `u`. That probability is the truth the
//! published upper bound must cover.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::sync::Arc;

use antecedent::analysis::design_planning_programs::{
    compile_design_ranking, compile_structure_identification,
};
use antecedent::analysis::input_decision_programs::compile_adaptive_policy_search;
use antecedent_core::{ExecutionContext, QueryId, VariableId};
use antecedent_design::adaptive_policy::{AdaptivePolicyFamily, PolicyFeature, PolicyRule};
use antecedent_design::adaptive_policy_search::{
    AdaptivePolicySearchError, ChanceBound, DrawSplit, HeldOutDesign, HeldOutRequirement,
    PolicyConstraints, PolicyObjective, PolicyPath, PolicyRolloutSource, PolicySearchOptions,
    PreparedAdaptivePolicySearch, ResponseStanding,
};
use antecedent_design::structure_identification::{GraphIdentFlag, GraphPosteriorSample};
use antecedent_design::{
    CandidateDesign, DesignCost, DesignEvaluationContext, DesignObjective, DesignRankConfig,
    DesignRanker, ExperimentPlan,
};
use antecedent_graph::{Admg, DenseNodeId};
use common::measurement::{
    Construction, CoverageSide, CoverageTally, RecordKey, ScopeFacts, gaussian, grid_n, grid_seed,
    map_replicates, n_sim, stream_seed,
};

const LEVEL: f64 = 0.95;
const T: u32 = 0;
const Y: u32 = 1;

fn v(raw: u32) -> VariableId {
    VariableId::from_raw(raw)
}

fn samples() -> Vec<GraphPosteriorSample> {
    let mut plain = Admg::with_variables(2);
    plain.insert_directed(DenseNodeId::from_raw(T), DenseNodeId::from_raw(Y)).unwrap();
    let mut confounded = plain.clone();
    confounded.insert_bidirected(DenseNodeId::from_raw(T), DenseNodeId::from_raw(Y)).unwrap();
    vec![
        GraphPosteriorSample { weight: 1.0, key: 1, graph: plain },
        GraphPosteriorSample { weight: 1.0, key: 2, graph: confounded },
    ]
}

#[allow(
    clippy::too_many_arguments,
    reason = "The fixture names each input of its independent reference calculation."
)]
fn score(
    test: &'static str,
    label: &'static str,
    unit: &'static str,
    product: &'static str,
    dgp: &'static str,
    query: &'static str,
    compute: impl Fn() -> Vec<f64> + Sync,
    truth: &[(f64, f64)],
) {
    let mut tally = CoverageTally::for_record(RecordKey { test, dgp, interval: "none" }, LEVEL)
        .labelled(label)
        .measures("capability", unit)
        .for_product(product);
    let construction = Construction {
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
    };
    let scope = ScopeFacts {
        row_count: 2,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    {
        let returned = compute();
        let matched = returned.len() == truth.len()
            && returned.iter().zip(truth).all(|(got, (want, tol))| (got - want).abs() <= *tol);
        assert!(matched, "{label}: {returned:?} vs {truth:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&returned, matched);
    }
    tally.assert_exact_fixture("every_component_within_the_fixture_tolerance");
}

fn flag(value: GraphIdentFlag, want: GraphIdentFlag) -> f64 {
    f64::from(u8::from(value == want))
}

#[doc = "antecedent-measurement-group 2017 once"]
#[doc = "antecedent-measurement-assay capability:planning.structure_identification design.structure_identification.product.1 cov.structure_identification.not_applicable.frequentist.none.l95.structure_identification_matches_the_fixture.v2_validation_not_applicable.bidirected"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn structure_identification_matches_the_fixture() {
    let truth = [(1.0, 0.0); 4];
    score(
        "structure_identification_matches_the_fixture",
        "bidirected",
        "planning.structure_identification",
        "design.structure_identification.product.1",
        "plain_edge_and_bidirected_edge",
        "StructureIdentification",
        || {
            let ctx = ExecutionContext::for_tests(1);
            let readout =
                compile_structure_identification(samples(), v(T), v(Y), Some(vec![v(T)]), &ctx)
                    .unwrap()
                    .execute(&ctx)
                    .unwrap();
            let identified = readout.posterior.identified.as_ref();
            let intervened = readout.under_intervention.as_deref().unwrap();
            vec![
                flag(identified[0], GraphIdentFlag::Identified),
                flag(identified[1], GraphIdentFlag::Unidentified),
                flag(intervened[0], GraphIdentFlag::Identified),
                flag(intervened[1], GraphIdentFlag::Identified),
            ]
        },
        &truth,
    );
}

#[doc = "antecedent-measurement-group 2018 once"]
#[doc = "antecedent-measurement-assay capability:planning.design_ranking design.objective_ranking.product.1 cov.objective_ranking.not_applicable.frequentist.none.l95.objective_ranking_matches_the_fixture.v2_validation_not_applicable.mass_gain"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn objective_ranking_matches_the_fixture() {
    let truth = [(0.5, 1e-12), (1.0, 0.0)];
    score(
        "objective_ranking_matches_the_fixture",
        "mass_gain",
        "planning.design_ranking",
        "design.objective_ranking.product.1",
        "half_identified_until_treatment_is_set",
        "ObjectiveRanking",
        || {
            let ctx = ExecutionContext::for_tests(3);
            let readout =
                compile_structure_identification(samples(), v(T), v(Y), Some(vec![v(T)]), &ctx)
                    .unwrap()
                    .execute(&ctx)
                    .unwrap();
            let graphs = readout.posterior;
            let flags = readout.under_intervention.unwrap();
            let query = QueryId::from_raw(0);
            let candidates = vec![CandidateDesign::Intervene(ExperimentPlan {
                targets: Arc::from([v(T)]),
                cost: DesignCost::zero(),
                tag: 1,
            })];
            let eval = DesignEvaluationContext::<(), ()> {
                graphs: &graphs,
                effect_width: None,
                model_loglik: None,
                decisions: None,
                query_id_unlock: None,
                env_id_unlock: None,
                identified_under_intervention: Some(&flags),
                graph_features: None,
            };
            let ranker = DesignRanker::new().with_config(DesignRankConfig {
                min_batches: 2,
                max_batches: 4,
                batch_size: 4,
                rank_uncertainty_threshold: 1.0,
            });
            let ranking = compile_design_ranking(
                &ranker,
                DesignObjective::IncreaseIdentificationProbability { query },
                candidates,
                &eval,
                &ctx,
            )
            .unwrap()
            .execute(&eval, &ctx)
            .unwrap();
            vec![ranking.ranked[0].score, ranking.ranked.len() as f64]
        },
        &truth,
    );
}

/// Exposure bound of the chance constraint.
const EXPOSURE_BOUND: f64 = 2.0;
/// Tolerated share of draws whose exposure exceeds the bound.
const TOLERATED_VIOLATION: f64 = 0.1;
/// Draws on each split at the base grid point.
const POLICY_DRAWS: usize = 200;

/// A one-step source on common random draws: the action `u` earns utility `u` and accrues the
/// exposure `u + e`, with the standard normal `e` fixed per draw and split.
struct NoisyExposure {
    optimisation: Vec<f64>,
    held_out: Vec<f64>,
}

impl NoisyExposure {
    fn new(n: usize, seed: u64) -> Self {
        let draws = |stream: u64| {
            let mut next = gaussian(stream_seed(seed, stream));
            (0..n).map(|_| next()).collect::<Vec<f64>>()
        };
        Self { optimisation: draws(1), held_out: draws(2) }
    }

    fn draws(&self, split: DrawSplit) -> &[f64] {
        match split {
            DrawSplit::Optimization => &self.optimisation,
            DrawSplit::HeldOut => &self.held_out,
        }
    }
}

impl PolicyRolloutSource for NoisyExposure {
    fn identity(&self) -> String {
        "noisy-exposure-source".into()
    }
    fn n_draws(&self, split: DrawSplit) -> usize {
        self.draws(split).len()
    }
    fn horizon(&self) -> usize {
        1
    }
    fn standing(&self) -> ResponseStanding {
        ResponseStanding { identified: false, basis: "declared simulator".into() }
    }
    fn heldout_design(&self) -> HeldOutDesign {
        HeldOutDesign::IndependentDraws
    }
    fn rollout(
        &self,
        family: &AdaptivePolicyFamily,
        theta: &[f64],
        split: DrawSplit,
        _ctx: &ExecutionContext,
    ) -> Result<Vec<PolicyPath>, AdaptivePolicySearchError> {
        let u = family
            .action(theta, 0, &[0.0])
            .map_err(|e| AdaptivePolicySearchError::Source(e.to_string()))?;
        Ok(self
            .draws(split)
            .iter()
            .map(|e| PolicyPath {
                utility: u,
                actions: vec![u],
                step_costs: vec![0.0],
                step_exposures: vec![u + e],
            })
            .collect())
    }
}

fn exposure_search(seed: u64) -> PreparedAdaptivePolicySearch {
    let schedule = AdaptivePolicyFamily::new(
        "schedule",
        vec![PolicyFeature::Current(VariableId::from_raw(0))],
        &[(-4.0, 4.0)],
        PolicyRule::Schedule { steps: 1 },
        (0.0, 2.0),
        (-1.0, 1.0),
    )
    .unwrap();
    PreparedAdaptivePolicySearch::compile(
        vec![schedule],
        None,
        PolicyConstraints {
            cumulative_exposure: Some(ChanceBound {
                bound: EXPOSURE_BOUND,
                max_violation_probability: TOLERATED_VIOLATION,
            }),
            ..PolicyConstraints::default()
        },
        PolicyObjective::ExpectedUtility,
        PolicySearchOptions {
            seed,
            max_evaluations: 300,
            held_out: HeldOutRequirement::Required,
            ..PolicySearchOptions::default()
        },
    )
    .unwrap()
}

/// The held-out Wilson upper bound of the selected policy and that policy's true violation
/// probability, from one simulated study through the compiled route.
fn held_out_violation_bound(n: usize, seed: u64) -> Option<(f64, f64)> {
    let ctx = ExecutionContext::for_tests(seed);
    let source = NoisyExposure::new(n, seed);
    let result = compile_adaptive_policy_search(exposure_search(seed), &ctx)
        .ok()?
        .execute(&source, &ctx)
        .ok()?;
    let family = result.families.first()?;
    let report = family
        .held_out
        .as_ref()?
        .constraints
        .iter()
        .find(|report| report.id == "cumulative_exposure")?;
    assert_eq!(report.n_draws, n, "the held-out report covers every held-out draw");
    let truth = antecedent_kernels::norm_sf(EXPOSURE_BOUND - family.theta[0]);
    Some((report.violation_rate_upper, truth))
}

/// The held-out Wilson upper bound covers the selected policy's true violation probability.
#[doc = "antecedent-measurement-group 2501 grid"]
#[doc = "antecedent-measurement-assay capability:planning.adaptive_policy_search design.adaptive_policy_search.held_out_violation_upper cov.adaptive_policy_search.not_applicable.frequentist.wilson_upper.l95.held_out_wilson_bound_covers_the_violation_probability.v2_validation_not_applicable.cumulative_exposure"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn held_out_wilson_bound_covers_the_violation_probability() {
    const TEST: &str = "held_out_wilson_bound_covers_the_violation_probability";
    const UNIT: &str = "planning.adaptive_policy_search";
    let n = grid_n(POLICY_DRAWS);
    let mut tally = CoverageTally::for_record(
        RecordKey { test: TEST, dgp: "gaussian_exposure_noise", interval: "wilson_upper" },
        LEVEL,
    )
    .labelled("cumulative_exposure")
    .measures("capability", UNIT)
    .for_product("design.adaptive_policy_search.held_out_violation_upper");
    let construction = Construction {
        query: "AdaptivePolicySearch".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: String::new(),
        interval_method: "wilson_upper".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "held_out_violation_probability".into(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{UNIT}")),
    };
    let scope = ScopeFacts {
        row_count: u64::try_from(n).expect("the row count fits u64"),
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    let runs = map_replicates(n_sim(), |replicate| {
        held_out_violation_bound(n, grid_seed(0x5a00_0000 + replicate))
    });
    for run in runs {
        let Some((upper, truth)) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some((0.0, upper)), truth);
    }
    tally.assert_one_sided(
        CoverageSide::Upper,
        "the held-out Wilson upper bound is at or above the selected policy's true violation \
         probability at least at the nominal level",
    );
}
