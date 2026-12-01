//! The graphless route a study runs under is selected at lowering from its query. Before routes
//! were selected at lowering, two executors read part of the key from the published result:
//! the policy shape from the uplift bins and CATE strata the result published, and the
//! two-period difference in differences from the path that ran rather than the declared
//! design. These checks show that the selected route is the one that reading gives.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent::prelude::ExecutionContext;
use antecedent::{PanelDidQuery, Study, StudyResult};
use antecedent_core::{
    CausalQuery, DidSamplingDesign, MultiActionPolicyInputs, PolicyValueQuery, VariableId,
};
use antecedent_data::TabularData;

/// Run `query` on `outcome`; `None` when the study refuses it.
fn run(outcome: &[f64], query: CausalQuery) -> Option<StudyResult> {
    let data = TabularData::from_f64_columns([("outcome", outcome)]).unwrap();
    let ctx = ExecutionContext::for_tests(17);
    let prepared = Study::tabular(data.clone()).query(query).build().ok()?.prepare(&ctx).ok()?;
    prepared.estimate(&data, &ctx).ok()
}

/// The unit record id the result was decided under.
fn unit_id(result: &StudyResult) -> String {
    result.unit().expect("a graphless result names the route it was decided under").record_id()
}

/// The policy key read from the published result: the uplift bins and CATE strata it
/// published, not the ones its query declared.
fn key_from_published_outputs(query: &PolicyValueQuery, result: &StudyResult) -> String {
    let answer = result.policy_value().expect("a policy-value result");
    let ipw = query.mu0.is_empty();
    let (design, method, claim) = antecedent_core::policy_graphless_coordinate(
        query.multi_action.is_some(),
        ipw,
        !answer.uplift_bins.is_empty(),
        !answer.multi_action_cate.is_empty(),
        query.regret.is_some(),
        !ipw && query.crossfit_fold_ownership_valid && !query.disjoint_training_subjects,
    );
    format!("policy_value:{design}:{method}:{claim}")
}

fn binary_query(n: usize, bins: &[usize], bin_count: usize) -> PolicyValueQuery {
    PolicyValueQuery {
        outcome: VariableId::from_raw(0),
        assignment: (0..n).map(|i| i % 2 == 0).collect(),
        propensity: Arc::from([0.5]),
        actions: (0..n).map(|i| i % 3 != 0).collect(),
        reference: Arc::from(vec![false; n]),
        mu0: Arc::from([]),
        mu1: Arc::from([]),
        costs: Arc::from([0.0]),
        reference_costs: Arc::from([0.0]),
        evaluation_subject_ids: (0..n).map(|i| Arc::<str>::from(format!("s{i}"))).collect(),
        disjoint_training_subjects: false,
        crossfit_fold_ownership_valid: false,
        global_constraints_present: false,
        multi_action: None,
        uplift_bins: Arc::from(bins),
        uplift_bin_count: bin_count,
        uplift_training_subject_ids: Arc::from([Arc::<str>::from("rank-training")]),
        regret: None,
    }
}

fn multi_query(n: usize, groups: &[&str]) -> PolicyValueQuery {
    let k = 3;
    let policy = MultiActionPolicyInputs {
        action_labels: Arc::from([Arc::from("control"), Arc::from("a"), Arc::from("b")]),
        assignment: (0..n).map(|i| i % k).collect(),
        actions: Arc::from(vec![1_usize; n]),
        reference: Arc::from(vec![0_usize; n]),
        propensities: Arc::from(vec![1.0 / 3.0; n * k]),
        available: Arc::from(vec![true; n * k]),
        costs: Arc::from(vec![0.0; k]),
        reference_costs: Arc::from(vec![0.0; k]),
        capacities: Arc::from(vec![n; k]),
        reference_capacities: Arc::from(vec![n; k]),
        budget: None,
        reference_budget: None,
        cate_groups: groups.iter().map(|group| Arc::<str>::from(*group)).collect(),
    };
    let mut query = binary_query(n, &[], 0);
    query.assignment = Arc::from([]);
    query.propensity = Arc::from([]);
    query.actions = Arc::from([]);
    query.reference = Arc::from([]);
    query.costs = Arc::from([]);
    query.reference_costs = Arc::from([]);
    query.uplift_training_subject_ids = Arc::from([]);
    query.multi_action = Some(policy);
    query
}

/// A policy query that declares uplift bins or CATE strata either publishes them, and is
/// decided under the route its published outputs give, or is refused; it never publishes an
/// empty set under the declared shape's route.
#[test]
fn a_declared_policy_shape_is_the_shape_its_published_outputs_have() {
    let outcome = |n: usize| (0..n).map(|i| 1.0 + (i % 7) as f64 * 0.3).collect::<Vec<_>>();
    let mut decided = 0;
    // Uplift: two populated bins, one bin over few rows, and a declared bin no row falls in.
    for (n, bins, count) in [
        (40, (0..40).map(|i| i / 20).collect::<Vec<_>>(), 2),
        (12, (0..12).map(|i| usize::from(i >= 10)).collect(), 2),
        (40, (0..40).map(|i| i / 20).collect(), 3),
    ] {
        let query = binary_query(n, &bins, count);
        let Some(result) = run(&outcome(n), CausalQuery::PolicyValue(query.clone())) else {
            continue;
        };
        assert!(!result.policy_value().unwrap().uplift_bins.is_empty(), "uplift n={n}");
        assert_eq!(unit_id(&result), key_from_published_outputs(&query, &result), "uplift n={n}");
        decided += 1;
    }
    // CATE: two strata, a small stratum, and a stratum with no row of one action.
    let strata: [Vec<&str>; 3] = [
        (0..60).map(|i| if i < 30 { "g1" } else { "g2" }).collect(),
        (0..12).map(|i| if i < 6 { "g1" } else { "g2" }).collect(),
        (0..12).map(|i| if i < 10 { "g1" } else { "g2" }).collect(),
    ];
    for groups in &strata {
        let query = multi_query(groups.len(), groups);
        let Some(result) = run(&outcome(groups.len()), CausalQuery::PolicyValue(query.clone()))
        else {
            continue;
        };
        assert!(!result.policy_value().unwrap().multi_action_cate.is_empty(), "{groups:?}");
        assert_eq!(unit_id(&result), key_from_published_outputs(&query, &result), "{groups:?}");
        decided += 1;
    }
    assert!(decided >= 2, "the populated uplift and CATE studies run");
}

/// A balanced two-period panel.
fn two_period_panel() -> (Vec<f64>, PanelDidQuery) {
    let (mut ids, mut clusters, mut treated, mut post, mut outcome) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for group in [false, true] {
        for cluster in 0..30 {
            for after in [false, true] {
                ids.push(Arc::<str>::from(format!("subject-{group}-{cluster}")));
                clusters.push(Arc::<str>::from(format!("cluster-{group}-{cluster}")));
                treated.push(group);
                post.push(after);
                outcome.push(if after {
                    f64::from(cluster) * 0.1 + f64::from(u8::from(group))
                } else {
                    0.0
                });
            }
        }
    }
    let query = PanelDidQuery::new(VariableId::from_raw(0), treated, post, ids, clusters);
    (outcome, query)
}

/// Only the balanced panel reaches the two-period change-score path, so the route the
/// declared design selects is the one the path ran under: a two-period panel declared as any
/// other design is refused or runs that design's own path, never the two-period route.
#[test]
fn only_a_balanced_panel_runs_under_the_two_period_route() {
    const TWO_PERIOD: &str = "difference_in_differences:panel_2x2:";
    let (outcome, balanced) = two_period_panel();
    let result = run(&outcome, CausalQuery::PanelDid(balanced.clone())).expect("a 2x2 panel runs");
    assert!(unit_id(&result).starts_with(TWO_PERIOD), "{}", unit_id(&result));
    for design in [
        DidSamplingDesign::RepeatedCrossSection,
        DidSamplingDesign::StaggeredGroupTime,
        DidSamplingDesign::StaggeredEventStudy,
        DidSamplingDesign::AugmentedPanel,
        DidSamplingDesign::StaggeredHeterogeneityRobust,
        DidSamplingDesign::CovariateAdjustedTwoPeriod,
    ] {
        let mut query = balanced.clone();
        query.design = design;
        if matches!(
            design,
            DidSamplingDesign::StaggeredHeterogeneityRobust
                | DidSamplingDesign::CovariateAdjustedTwoPeriod
        ) {
            assert!(query.validate().is_err(), "{design:?} without a rollout specification");
        }
        if let Some(result) = run(&outcome, CausalQuery::PanelDid(query))
            && let Some(unit) = result.unit()
        {
            assert!(!unit.record_id().starts_with(TWO_PERIOD), "{design:?}: {}", unit.record_id());
        }
    }
}
