//! Policy values under exposure-dependent responses, derived by hand.
//!
//! Clusters of four units, the first `k` of cluster `c` treated with `k = c % 5`. The outcome
//! is linear in own treatment and in the fraction of treated cluster mates, so the value of a
//! policy that treats every unit with probability `p` is `BASE + (OWN + SPILL) p`. With a
//! deterministic cluster shift the fitted cell means differ from the truth, and every value is
//! then compared with a brute-force expectation over all `2^4` assignments of each cluster.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::dependent_policy::{
    Dependence, Exposure, INTERVAL_LEVEL, Neighborhood, Policy, Request, Resampling, ResponseModel,
    evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{CausalRng, ExecutionContext};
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

/// Cell means weighted by the cluster multiplicities of one resample.
fn weighted_cell_means(request: &Request, multiplicity: &[f64]) -> BTreeMap<(bool, usize), f64> {
    let mut sums = BTreeMap::<(bool, usize), (f64, f64)>::new();
    for start in (0..request.outcome.len()).step_by(SIZE) {
        let weight = multiplicity[start / SIZE];
        if weight <= 0.0 {
            continue;
        }
        for member in 0..SIZE {
            let others =
                (0..SIZE).filter(|j| *j != member && request.treatment[start + *j]).count();
            let cell = sums.entry((request.treatment[start + member], others)).or_default();
            cell.0 += weight;
            cell.1 += weight * request.outcome[start + member];
        }
    }
    sums.into_iter().map(|(key, (weight, sum))| (key, sum / weight)).collect()
}

/// Brute-force expectation over every assignment of every cluster, weighted by the cluster
/// multiplicities; `None` when an assignment needs a cell the resample does not contain.
fn weighted_enumerated(
    cells: &BTreeMap<(bool, usize), f64>,
    probabilities: &[f64],
    multiplicity: &[f64],
) -> Option<f64> {
    let (mut total, mut weights) = (0.0, 0.0);
    for start in (0..probabilities.len()).step_by(SIZE) {
        let cluster_weight = multiplicity[start / SIZE];
        if cluster_weight <= 0.0 {
            continue;
        }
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
                total += cluster_weight * weight * cells.get(&(assigned[member], others))?;
            }
        }
        weights += cluster_weight * SIZE as f64;
    }
    Some(total / weights)
}

/// Linear-interpolated percentile of ascending values.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "A position in [0, len - 1] and a uniform draw scaled by the cluster count are non-negative indices."
)]
fn reference_percentile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let below = position.floor() as usize;
    let above = position.ceil() as usize;
    sorted[below] + (sorted[above] - sorted[below]) * (position - below as f64)
}

/// The percentile cluster bootstrap written out directly: the declared seed, one uniform draw
/// per cluster per resample, a resample dropped when any policy needs an absent cell.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "A position in [0, len - 1] and a uniform draw scaled by the cluster count are non-negative indices."
)]
fn reference_bootstrap(request: &Request, probabilities: &[&[f64]]) -> (usize, Vec<(f64, f64)>) {
    let clusters = request.outcome.len() / SIZE;
    let mut rng = CausalRng::from_seed(request.seed);
    let mut columns = vec![Vec::<f64>::new(); probabilities.len()];
    let mut kept = 0;
    for _ in 0..request.resamples {
        let mut multiplicity = vec![0.0_f64; clusters];
        for _ in 0..clusters {
            let pick = (rng.next_f64() * clusters as f64) as usize;
            multiplicity[pick.min(clusters - 1)] += 1.0;
        }
        let cells = weighted_cell_means(request, &multiplicity);
        let row: Option<Vec<f64>> =
            probabilities.iter().map(|p| weighted_enumerated(&cells, p, &multiplicity)).collect();
        if let Some(row) = row {
            kept += 1;
            for (column, value) in columns.iter_mut().zip(row) {
                column.push(value);
            }
        }
    }
    let tail = (1.0 - INTERVAL_LEVEL) / 2.0;
    let intervals = columns
        .into_iter()
        .map(|mut draws| {
            draws.sort_by(f64::total_cmp);
            (reference_percentile(&draws, tail), reference_percentile(&draws, 1.0 - tail))
        })
        .collect();
    (kept, intervals)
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
        evaluation.point.iter().zip([targeted.clone(), vec![0.5; n], vec![0.0; n]])
    {
        let reference = enumerated(&cells, &probabilities);
        assert!((value - reference).abs() < 1e-9, "{value} vs {reference}");
    }
    assert_eq!(evaluation.kept_resamples + evaluation.dropped_resamples, 200);
    let uniform = vec![0.5; n];
    let none = vec![0.0; n];
    let (kept, reference) =
        reference_bootstrap(&shifted, &[&targeted[..], &uniform[..], &none[..]]);
    assert_eq!(evaluation.kept_resamples, kept);
    for (((low, high), (ref_low, ref_high)), value) in
        evaluation.interval.iter().zip(&reference).zip(&evaluation.point)
    {
        assert!(low <= high && low.is_finite() && high.is_finite());
        assert!((low - ref_low).abs() < 1e-9, "{low} vs {ref_low}");
        assert!((high - ref_high).abs() < 1e-9, "{high} vs {ref_high}");
        assert!(*low - 1.0 <= *value && *value <= *high + 1.0);
    }
}
