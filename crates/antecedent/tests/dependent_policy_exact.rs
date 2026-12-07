//! Policy values under exposure-dependent responses, derived by hand.
//!
//! Clusters of four units, the first `k` of cluster `c` treated with `k = c % 5`. The outcome
//! is linear in own treatment and in the fraction of treated cluster mates, so the value of a
//! policy that treats every unit with probability `p` is `BASE + (OWN + SPILL) p`. With a
//! deterministic cluster shift the fitted cell means differ from the truth, and every value is
//! then compared with a brute-force expectation over all `2^4` assignments of each cluster.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::dependent_policy::{
    Dependence, Exposure, Neighborhood, Policy, Request, Resampling, ResponseModel, evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::ExecutionContext;
use antecedent_io::quantity_wire::ScientificQuantityWire;
use std::collections::BTreeMap;

const BASE: f64 = 3.0;
const OWN: f64 = 1.0;
const SPILL: f64 = -2.0;
const SIZE: usize = 4;

fn quantity(id: &str) -> ScientificQuantityWire {
    ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: id.into(),
        variable_name: id.into(),
        role: QuantityRole::Outcome,
        units: "points".into(),
        population_id: "wards".into(),
        regime_id: "policy".into(),
        horizon: 0,
        functional_id: "mean".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    })
}

fn request(clusters: usize, shift: f64, probabilities: Vec<(&str, Vec<f64>)>) -> Request {
    let mut labels = Vec::new();
    let mut treatment = Vec::new();
    let mut outcome = Vec::new();
    for c in 0..clusters {
        let k = c % 5;
        let effect = shift * ((c * 7) % 5) as f64;
        for member in 0..SIZE {
            labels.push(u32::try_from(c).unwrap());
            treatment.push(member < k);
            let others = k - usize::from(member < k);
            outcome.push(BASE + OWN * f64::from(member < k) + SPILL * others as f64 / 3.0 + effect);
        }
    }
    Request {
        population: "wards".into(),
        outcome_units: "points".into(),
        outcome,
        treatment,
        clusters: Some(labels),
        neighborhood: Some(Neighborhood::WithinCluster),
        exposure: Exposure::NeighborFraction,
        dependence: Dependence::NetworkDependent,
        response_model: ResponseModel::ExposureCells,
        ignorability_assumption: "saturation was assigned independently of outcomes".into(),
        resampling: Resampling::Cluster,
        min_cell_units: 1,
        resamples: 200,
        seed: 5,
        policies: probabilities
            .into_iter()
            .map(|(id, treatment_probability)| Policy {
                id: id.into(),
                treatment_probability,
                quantity: quantity(id),
            })
            .collect(),
    }
}

/// Mean outcome by (own treatment, treated mates) computed row by row.
fn cell_means(request: &Request) -> BTreeMap<(bool, usize), f64> {
    let mut sums = BTreeMap::<(bool, usize), (f64, usize)>::new();
    for start in (0..request.outcome.len()).step_by(SIZE) {
        for member in 0..SIZE {
            let others =
                (0..SIZE).filter(|j| *j != member && request.treatment[start + *j]).count();
            let cell = sums.entry((request.treatment[start + member], others)).or_default();
            cell.0 += request.outcome[start + member];
            cell.1 += 1;
        }
    }
    sums.into_iter().map(|(key, (sum, count))| (key, sum / count as f64)).collect()
}

/// Expectation over every assignment of every cluster.
fn enumerated(cells: &BTreeMap<(bool, usize), f64>, probabilities: &[f64]) -> f64 {
    let mut total = 0.0;
    for start in (0..probabilities.len()).step_by(SIZE) {
        for mask in 0..(1_usize << SIZE) {
            let assigned: Vec<bool> = (0..SIZE).map(|j| mask >> j & 1 == 1).collect();
            let weight: f64 = (0..SIZE)
                .map(|j| {
                    let p = probabilities[start + j];
                    if assigned[j] { p } else { 1.0 - p }
                })
                .product();
            if weight == 0.0 {
                continue;
            }
            for member in 0..SIZE {
                let others = (0..SIZE).filter(|j| *j != member && assigned[*j]).count();
                total += weight * cells[&(assigned[member], others)];
            }
        }
    }
    total / probabilities.len() as f64
}

#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn policy_values_equal_the_known_linear_response_and_the_enumerated_expectation() {
    antecedent::evidence_unit!("capability", "design_based.dependent_policy_evaluation");
    let ctx = ExecutionContext::for_tests(0);
    let n = 30 * SIZE;
    // Noise-free: the fitted cells are exact, so values are the hand-derived linear truth.
    let exact = evaluate(
        &request(
            30,
            0.0,
            vec![("none", vec![0.0; n]), ("half", vec![0.5; n]), ("all", vec![1.0; n])],
        ),
        &ctx,
    )
    .expect("supported policies");
    for (value, p) in exact.point.iter().zip([0.0, 0.5, 1.0]) {
        assert!((value - (BASE + (OWN + SPILL) * p)).abs() < 1e-9, "{value} at {p}");
    }
    assert!(exact.point[0] > exact.point[1] && exact.point[1] > exact.point[2]);

    // Cluster shifts make the cells differ from the truth; compare with brute force,
    // including a policy that treats the members of each cluster unevenly.
    let targeted: Vec<f64> = (0..n).map(|i| [0.8, 0.2, 0.5, 0.5][i % SIZE]).collect();
    let shifted = request(
        30,
        0.4,
        vec![("targeted", targeted.clone()), ("half", vec![0.5; n]), ("none", vec![0.0; n])],
    );
    let cells = cell_means(&shifted);
    let evaluation = evaluate(&shifted, &ctx).expect("supported policies");
    for (value, probabilities) in
        evaluation.point.iter().zip([targeted, vec![0.5; n], vec![0.0; n]])
    {
        let reference = enumerated(&cells, &probabilities);
        assert!((value - reference).abs() < 1e-9, "{value} vs {reference}");
    }
    assert_eq!(evaluation.kept_resamples + evaluation.dropped_resamples, 200);
    for ((low, high), value) in evaluation.interval.iter().zip(&evaluation.point) {
        assert!(low <= high && low.is_finite() && high.is_finite());
        assert!(*low - 1.0 <= *value && *value <= *high + 1.0);
    }
}
