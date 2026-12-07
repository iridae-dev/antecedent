//! Adaptive choice experiment posterior.
//!
//! Two profiles, one task and responses (first, first, second) on the grid 1/4, 2/4, 3/4 give
//! posterior masses 0.15, 0.4 and 0.45 and mean weights 0.575 and 0.425.
//!
//! A second design draws the weights of three profiles from the prior the route updates and
//! runs a randomized contested-first experiment, so the equal-tail 0.95 interval of the
//! published profile-weight posterior is scored for coverage of the weight that generated the
//! responses.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::adaptive_choice_arrival::{
    AdaptiveChoicePlan, ChoiceGridPrior, ChoiceProfile, ChoiceSelectionKind, ChoiceSelectionRule,
    ChoiceStopping, adaptive_choice_posterior,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, StreamDomain};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use serde_json::json;

use common::measurement::{
    Construction, CoverageTally, RecordKey, ScopeFacts, grid_seed, map_replicates, n_sim,
};

const LEVEL: f64 = 0.95;
const INTERVAL: &str = "posterior_equal_tail";
const EXPLORATION: f64 = 0.25;
const RESOLUTION: u32 = 8;

fn plan() -> AdaptiveChoicePlan {
    let quantity = |profile: &str| {
        ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: "choice_weight".into(),
            variable_name: "choice_weight".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "respondents".into(),
            regime_id: format!("profile:{profile}"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    };
    AdaptiveChoicePlan {
        label: "pricing".into(),
        population: "respondents".into(),
        participant_namespace: "responses".into(),
        attributes: vec!["price".into()],
        profiles: vec![
            ChoiceProfile { id: "a".into(), levels: vec!["low".into()] },
            ChoiceProfile { id: "b".into(), levels: vec!["high".into()] },
        ],
        tasks: vec![vec![0, 1]],
        tasks_per_participant: 1,
        selection: ChoiceSelectionRule { kind: ChoiceSelectionKind::Balanced, exploration: 0.0 },
        stopping: ChoiceStopping { looks: vec![3], leader_margin: None },
        prior: ChoiceGridPrior { resolution: 4, concentration: vec![1.0, 1.0] },
        quantities: vec![quantity("a"), quantity("b")],
    }
}

fn returned() -> Vec<f64> {
    let rows: Vec<_> = [0, 0, 1]
        .iter()
        .enumerate()
        .map(
            |(i, c)| json!({"participant": format!("p{i}"), "position": 0, "task": 0, "chosen": c}),
        )
        .collect();
    let bytes =
        serde_json::to_vec(&json!({"participants": ["p0", "p1", "p2"], "rows": rows})).unwrap();
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let posterior =
        adaptive_choice_posterior(&bytes, &retained, &plan(), &ExecutionContext::for_tests(3))
            .unwrap();
    let mut values = posterior.weights;
    values.extend(posterior.means);
    values
}

#[doc = "antecedent-measurement-group 2699 once"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_choice_arrival adaptive_choice_arrival.1 cov.adaptive_choice_arrival.not_applicable.bayesian.none.l95.posterior_matches_hand_enumeration.v2_validation_not_applicable.profile_weights"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn posterior_matches_hand_enumeration() {
    let test = "posterior_matches_hand_enumeration";
    let unit = "design_based.adaptive_choice_arrival";
    let mut tally = CoverageTally::for_record(
        RecordKey { test, dgp: "three_respondent_two_profile_grid", interval: "none" },
        LEVEL,
    )
    .labelled("profile_weights")
    .measures("capability", unit)
    .for_product("adaptive_choice_arrival.1");
    let construction = Construction {
        query: "AdaptiveChoiceArrival".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "luce_grid_enumeration_v1".into(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 3,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for values in map_replicates(1, |_| returned()) {
        let expected = [0.15, 0.4, 0.45, 0.575, 0.425];
        let matched = values.len() == expected.len()
            && values.iter().zip(expected).all(|(got, want)| (got - want).abs() <= 1e-12);
        assert!(matched, "profile weights: {values:?}");
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record_exact_fixture(&values, matched);
    }
    tally.assert_exact_fixture("within_1e-12_of_the_profile_weights");
}

fn randomized_plan() -> AdaptiveChoicePlan {
    let base = plan();
    let quantity = |profile: &str| {
        ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: "choice_weight".into(),
            variable_name: "choice_weight".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "respondents".into(),
            regime_id: format!("profile:{profile}"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    };
    AdaptiveChoicePlan {
        profiles: ["a", "b", "c"]
            .iter()
            .enumerate()
            .map(|(i, id)| ChoiceProfile { id: (*id).into(), levels: vec![format!("l{i}")] })
            .collect(),
        tasks: vec![vec![0, 1], vec![1, 2], vec![0, 2]],
        tasks_per_participant: 2,
        selection: ChoiceSelectionRule {
            kind: ChoiceSelectionKind::ContestedFirst,
            exploration: EXPLORATION,
        },
        stopping: ChoiceStopping { looks: vec![4], leader_margin: None },
        prior: ChoiceGridPrior { resolution: RESOLUTION, concentration: vec![1.0; 3] },
        quantities: ["a", "b", "c"].iter().map(|id| quantity(id)).collect(),
        ..base
    }
}

/// Every weight vector of the declared grid: positive multiples of `1 / RESOLUTION`.
fn grid() -> Vec<[f64; 3]> {
    let mut points = Vec::new();
    for a in 1..RESOLUTION {
        for b in 1..RESOLUTION - a {
            let c = RESOLUTION - a - b;
            let d = f64::from(RESOLUTION);
            points.push([f64::from(a) / d, f64::from(b) / d, f64::from(c) / d]);
        }
    }
    points
}

/// One replicate: weights drawn from the flat grid prior, four participants answering two of
/// the three pair tasks each under the declared contested-first rule, and the equal-tail 0.95
/// interval of the published weight of the first profile for the weight that generated the
/// responses. The rule is written out here from its declaration, not taken from the route.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a quantile or grid index is a non-negative value below the length it indexes"
)]
fn replicate(seed: u64) -> Option<((f64, f64), f64)> {
    let tasks: [[usize; 2]; 3] = [[0, 1], [1, 2], [0, 2]];
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xC1);
    let points = grid();
    let truth = points[((rng.next_f64() * points.len() as f64) as usize).min(points.len() - 1)];
    let (mut shown, mut wins) = ([0u32; 3], [0u32; 3]);
    let rate = |shown: &[u32; 3], wins: &[u32; 3], p: usize| {
        (f64::from(wins[p]) + 1.0) / (f64::from(shown[p]) + 2.0)
    };
    let mut participants = Vec::new();
    let mut rows = Vec::new();
    for index in 0..4 {
        participants.push(format!("p{index}"));
        let mut seen = [false; 3];
        for position in 0..2 {
            let admissible: Vec<usize> = (0..3).filter(|t| !seen[*t]).collect();
            let spread = |task: usize| {
                let rates = tasks[task].map(|p| rate(&shown, &wins, p));
                rates[0].max(rates[1]) - rates[0].min(rates[1])
            };
            let (mut greedy, mut best) = (0usize, f64::INFINITY);
            for (slot, &task) in admissible.iter().enumerate() {
                if spread(task) < best - 1e-12 {
                    (greedy, best) = (slot, spread(task));
                }
            }
            let share = EXPLORATION / admissible.len() as f64;
            let probabilities: Vec<f64> = (0..admissible.len())
                .map(|slot| share + if slot == greedy { 1.0 - EXPLORATION } else { 0.0 })
                .collect();
            let mut cut = rng.next_f64();
            let mut slot = 0;
            while slot + 1 < probabilities.len() && cut >= probabilities[slot] {
                cut -= probabilities[slot];
                slot += 1;
            }
            let task = admissible[slot];
            let pool: f64 = tasks[task].iter().map(|&p| truth[p]).sum();
            let chosen = if rng.next_f64() * pool < truth[tasks[task][0]] {
                tasks[task][0]
            } else {
                tasks[task][1]
            };
            for p in tasks[task] {
                shown[p] += 1;
            }
            wins[chosen] += 1;
            seen[task] = true;
            let selection: Vec<_> = admissible
                .iter()
                .zip(&probabilities)
                .map(|(t, p)| json!({"task": t, "probability": p}))
                .collect();
            rows.push(json!({
                "participant": format!("p{index}"),
                "position": position,
                "task": task,
                "chosen": chosen,
                "selection": selection,
            }));
        }
    }
    let bytes = serde_json::to_vec(&json!({"participants": participants, "rows": rows})).ok()?;
    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    let posterior = adaptive_choice_posterior(
        &bytes,
        &retained,
        &randomized_plan(),
        &ExecutionContext::for_tests(seed),
    )
    .ok()?;
    let mut first: Vec<(f64, f64)> =
        posterior.points.chunks(3).map(|row| row[0]).zip(posterior.weights).collect();
    first.sort_by(|a, b| a.0.total_cmp(&b.0));
    let quantile = |q: f64| {
        let mut cumulative = 0.0;
        for &(value, mass) in &first {
            cumulative += mass;
            if cumulative >= q - 1e-12 {
                return value;
            }
        }
        first.last().map_or(f64::NAN, |&(value, _)| value)
    };
    Some(((quantile(0.025), quantile(0.975)), truth[0]))
}

#[doc = "antecedent-measurement-group 2714 once"]
#[doc = "antecedent-measurement-assay capability:design_based.adaptive_choice_arrival adaptive_choice_arrival.1 cov.adaptive_choice_arrival.not_applicable.bayesian.posterior_equal_tail.l95.weight_interval_covers_the_generating_weight_under_randomized_selection.v2_validation_not_applicable.profile_weight_posterior"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn weight_interval_covers_the_generating_weight_under_randomized_selection() {
    let test = "weight_interval_covers_the_generating_weight_under_randomized_selection";
    let unit = "design_based.adaptive_choice_arrival";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "grid_prior_weights_under_randomized_contested_first_selection",
            interval: INTERVAL,
        },
        LEVEL,
    )
    .labelled("profile_weight_posterior")
    .measures("capability", unit)
    .for_product("adaptive_choice_arrival.1");
    let construction = Construction {
        query: "AdaptiveChoiceArrival".into(),
        graph_class: "NotApplicable".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Bayesian".into(),
        estimator: String::new(),
        interval_method: INTERVAL.into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: "luce_grid_enumeration_v1".into(),
        functional: String::new(),
        identification: "point".into(),
        reported_level: LEVEL,
        unit: Some(format!("capability\t{unit}")),
    };
    let scope = ScopeFacts {
        row_count: 8,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    };
    for run in map_replicates(n_sim(), |rep| replicate(grid_seed(97_000 + rep))) {
        let Some((interval, truth)) = run else {
            tally.skip();
            continue;
        };
        tally.bind_validation(&construction, scope, "not_applicable");
        tally.record(Some(interval), truth);
    }
    tally.assert();
}
