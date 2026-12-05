//! Interference graphless rows through the study facade, against the hand computations their
//! kernel checks use, on the same designs.
//!
//! * Cluster-total randomization (Welch interval): cluster totals scaled by `K / n`, the
//!   treated-minus-control mean, the Neyman variance and the Welch-Satterthwaite degrees of
//!   freedom (`graphless_published_intervals_known_truth.rs`).
//! * Observational known exposure (cluster-t interval): the Horvitz-Thompson contrast with known
//!   probabilities, the CR1 cluster variance and `clusters - 1` degrees of freedom (same file).
//! * Two-stage saturation (cluster Neyman-Welch interval): exposure probability
//!   `(0.8^3 + 0.2^3) / 2 = 0.26`, the cluster scores, the arm-share weighted variance and the
//!   Welch-Satterthwaite degrees of freedom (`graphless_interference_saturation_known_truth.rs`).
//!
//! Every expected value is written from the data alone; the Student critical value is checked
//! against the published t table (interpolated in `1 / df`, error below 1e-3), never against the
//! library's quantile. A supported result names the row it was decided under; the support
//! decision itself is traced when the interval is published.
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::needless_range_loop,
    reason = "fixtures build small counters; hand formulas are written by index"
)]

use std::sync::Arc;

use antecedent::{InterferenceSpec, RefuteSuite, Study, StudyResult};
use antecedent_core::{
    AssignmentDesign, CausalQuery, ExecutionContext, ExposureLevel, ExposureMapping,
    ExposurePropensityProvenance, InterferenceFunctional, InterferenceQuery, VariableId,
};
use antecedent_data::{NetworkData, NetworkEdge, TabularData};
use antecedent_graph::Dag;

const CLUSTER_TOTAL: &str = "interference:cluster_randomization_total:cluster_total_neyman_welch:exposure_contrast_pointwise_95_student_interval";
const OBSERVATIONAL_KNOWN: &str = "interference:observational_known_exposure:observational_known_exposure_cluster_t:exposure_contrast_pointwise_95_student_interval";
const SATURATION: &str = "interference:two_stage_saturation:saturation_cluster_neyman_welch:exposure_contrast_pointwise_95_student_interval";

fn spread(key: u64) -> f64 {
    let mut z = key.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

fn close(got: f64, want: f64, tol: f64, what: &str) {
    assert!((got - want).abs() <= tol * (1.0 + want.abs()), "{what}: got {got}, want {want}");
}

/// Published two-sided 97.5% Student-t critical values, interpolated in 1 / df.
const T_TABLE: [(f64, f64); 11] = [
    (10.0, 2.2281),
    (12.0, 2.1788),
    (15.0, 2.1314),
    (20.0, 2.0860),
    (24.0, 2.0639),
    (30.0, 2.0423),
    (40.0, 2.0211),
    (50.0, 2.0086),
    (60.0, 2.0003),
    (80.0, 1.9901),
    (120.0, 1.9799),
];

fn table_critical(df: f64) -> f64 {
    let (lo, hi) = T_TABLE
        .windows(2)
        .map(|w| (w[0], w[1]))
        .find(|(a, b)| a.0 <= df && df <= b.0)
        .expect("degrees of freedom inside the t table");
    let share = (1.0 / lo.0 - 1.0 / df) / (1.0 / lo.0 - 1.0 / hi.0);
    lo.1 + share * (hi.1 - lo.1)
}

fn sample_variance(values: &[f64]) -> f64 {
    let m = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (values.len() - 1) as f64
}

fn total_contrast(assignment: AssignmentDesign, mapping: ExposureMapping) -> InterferenceQuery {
    InterferenceQuery::new(
        assignment,
        mapping,
        InterferenceFunctional::ExposureContrast {
            outcome: VariableId::from_raw(0),
            from: ExposureLevel { own: 0.0, neighbors: 0.0 },
            to: ExposureLevel { own: 1.0, neighbors: 1.0 },
        },
    )
}

/// Run the interference study on outcome column `y` over `edges` with `assignment`.
fn run(
    outcomes: &[f64],
    query: InterferenceQuery,
    edges: Vec<NetworkEdge>,
    assignment: Vec<bool>,
    seed: u64,
) -> StudyResult {
    let data = TabularData::from_f64_columns([("y", outcomes)]).unwrap();
    let network = NetworkData::try_new(data.clone(), edges).unwrap();
    let ctx = ExecutionContext::for_tests(seed);
    Study::tabular(data.clone())
        .graph(Dag::with_variables(1))
        .query(CausalQuery::Interference(query))
        .interference(InterferenceSpec { network, assignment: Arc::from(assignment) })
        .refute(RefuteSuite::None)
        .build()
        .unwrap()
        .prepare(&ctx)
        .unwrap()
        .estimate(&data, &ctx)
        .unwrap()
}

/// The published method, and the row a supported result was decided under.
fn assert_row(result: &StudyResult, method: &str, row: &str) {
    let inference = result.interference_inference().expect("an interference answer");
    assert_eq!(inference.method, method);
    if let Some(unit) = result.unit().filter(|unit| unit.kind() == "graphless") {
        assert_eq!(unit.record_id(), row);
    }
}

/// A symmetric interval at `point` whose critical value is the t table's at its df.
fn assert_student_interval(lower: f64, upper: f64, point: f64, se: f64, df: f64) {
    let critical = (upper - point) / se;
    close((point - lower) / se, critical, 1e-9, "interval is symmetric");
    assert!((critical - table_critical(df)).abs() < 1e-3, "t critical {critical} at df {df}");
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`cluster_total_facade_welch_interval_matches_the_hand_computed_construction`)
#[test]
fn cluster_total_facade_welch_interval_matches_the_hand_computed_construction() {
    antecedent::evidence_unit!("graphless", CLUSTER_TOTAL);
    let k = 20_usize;
    let sizes: Vec<usize> = (0..k).map(|c| 3 + c % 2).collect();
    let n: usize = sizes.iter().sum();
    let mut clusters = Vec::new();
    let mut edges = Vec::new();
    let mut first = 0_u64;
    for (c, &size) in sizes.iter().enumerate() {
        for j in 0..size {
            clusters.push(c as u32);
            let (from, to) = (first + j as u64, first + ((j + 1) % size) as u64);
            edges.push(NetworkEdge::new(from, to, 1.0));
            edges.push(NetworkEdge::new(to, from, 1.0));
        }
        first += size as u64;
    }
    let treated_cluster = |c: usize| c.is_multiple_of(2) || c == 5; // 10 + 1 = 11 treated clusters
    let treated_count = (0..k).filter(|&c| treated_cluster(c)).count();
    let assignment: Vec<bool> = clusters.iter().map(|&c| treated_cluster(c as usize)).collect();
    let outcomes: Vec<f64> = (0..n)
        .map(|i| {
            let c = clusters[i] as usize;
            2.0 + 1.5 * f64::from(assignment[i])
                + 2.0 * (spread(100 + c as u64) - 0.5)
                + 0.5 * (spread(900 + i as u64) - 0.5)
        })
        .collect();
    let query = total_contrast(
        AssignmentDesign::ClusterRandomization {
            clusters: Arc::from(clusters.clone()),
            treated_clusters: treated_count,
        },
        ExposureMapping::NeighborFraction,
    );
    let result = run(&outcomes, query, edges, assignment, 911);
    assert_row(&result, "cluster_total_neyman_welch", CLUSTER_TOTAL);

    let scale = k as f64 / n as f64;
    let mut totals = vec![0.0; k];
    for i in 0..n {
        totals[clusters[i] as usize] += outcomes[i] * scale;
    }
    let treated: Vec<f64> = (0..k).filter(|&c| treated_cluster(c)).map(|c| totals[c]).collect();
    let control: Vec<f64> = (0..k).filter(|&c| !treated_cluster(c)).map(|c| totals[c]).collect();
    let effect = treated.iter().sum::<f64>() / treated.len() as f64
        - control.iter().sum::<f64>() / control.len() as f64;
    let vt = sample_variance(&treated) / treated.len() as f64;
    let vc = sample_variance(&control) / control.len() as f64;
    let df = (vt + vc).powi(2)
        / (vt.powi(2) / (treated.len() - 1) as f64 + vc.powi(2) / (control.len() - 1) as f64);
    let se = (vt + vc).sqrt();
    close(result.effect(), effect, 1e-11, "HT total effect");
    let interval = result
        .interference_inference()
        .unwrap()
        .interval
        .as_ref()
        .expect("11 and 9 clusters publish an interval");
    close(interval.standard_error, se, 1e-11, "interval standard error");
    close(interval.degrees_of_freedom, df, 1e-9, "Welch-Satterthwaite df");
    assert_eq!(interval.first_stage_arm_clusters, [9, 11]);
    assert_student_interval(interval.lower, interval.upper, effect, se, df);
}

/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`observational_known_exposure_facade_cluster_t_interval_matches_the_hand_computation`)
#[test]
fn observational_known_exposure_facade_cluster_t_interval_matches_the_hand_computation() {
    antecedent::evidence_unit!("graphless", OBSERVATIONAL_KNOWN);
    let clusters_n = 40_usize;
    let n = 2 * clusters_n;
    let mut edges = Vec::new();
    let mut assignment = vec![false; n];
    for c in 0..clusters_n {
        let (a, b) = ((2 * c) as u64, (2 * c + 1) as u64);
        edges.push(NetworkEdge::new(a, b, 1.0));
        edges.push(NetworkEdge::new(b, a, 1.0));
        match c % 10 {
            0..=2 => {
                assignment[2 * c] = true;
                assignment[2 * c + 1] = true; // both treated: exposure (own 1, neighbours 1)
            }
            3..=5 => {}                    // both untreated: exposure (0, 0)
            _ => assignment[2 * c] = true, // mixed: neither requested level
        }
    }
    let cluster_of: Vec<u32> = (0..n).map(|i| (i / 2) as u32).collect();
    let outcomes: Vec<f64> = (0..n)
        .map(|i| {
            1.0 + 0.7 * f64::from(assignment[i])
                + (spread(77 + (i / 2) as u64) - 0.5)
                + 0.4 * (spread(3_000 + i as u64) - 0.5)
        })
        .collect();
    let (p_from, p_to) = (0.3_f64, 0.25_f64);
    let query = total_contrast(
        AssignmentDesign::ObservedExposure {
            clusters: Arc::from(cluster_of),
            propensity_from: Arc::from(vec![p_from; n]),
            propensity_to: Arc::from(vec![p_to; n]),
            provenance: ExposurePropensityProvenance::Known,
            assume_network_exchangeability: true,
        },
        ExposureMapping::NeighborCount,
    );
    let result = run(&outcomes, query, edges, assignment.clone(), 912);
    assert_row(&result, "observational_known_exposure_cluster_t", OBSERVATIONAL_KNOWN);

    // Unit i is "to" iff both cluster members are treated, "from" iff neither.
    let (mut to_sum, mut from_sum) = (0.0, 0.0);
    let mut influence = vec![0.0; clusters_n];
    let (mut to_clusters, mut from_clusters) = (0, 0);
    for c in 0..clusters_n {
        let (a, b) = (assignment[2 * c], assignment[2 * c + 1]);
        let is_to = a && b;
        let is_from = !a && !b;
        to_clusters += usize::from(is_to);
        from_clusters += usize::from(is_from);
        for i in [2 * c, 2 * c + 1] {
            let to_score = if is_to { outcomes[i] / p_to } else { 0.0 };
            let from_score = if is_from { outcomes[i] / p_from } else { 0.0 };
            to_sum += to_score;
            from_sum += from_score;
            influence[c] += (to_score - from_score) / n as f64;
        }
    }
    let ht = (to_sum - from_sum) / n as f64;
    let g = clusters_n as f64;
    let mean_inf = influence.iter().sum::<f64>() / g;
    let variance = g / (g - 1.0) * influence.iter().map(|v| (v - mean_inf).powi(2)).sum::<f64>();
    let se = variance.sqrt();
    assert_eq!((to_clusters, from_clusters), (12, 12));
    close(result.effect(), ht, 1e-11, "HT contrast");
    let inference = result.interference_inference().unwrap();
    assert_eq!((inference.from_exposed_clusters, inference.to_exposed_clusters), (12, 12));
    let interval = inference.interval.as_ref().expect("known propensities and 40 clusters publish");
    close(interval.standard_error, se, 1e-11, "interval standard error");
    close(interval.degrees_of_freedom, g - 1.0, 1e-12, "df = clusters - 1");
    assert_student_interval(interval.lower, interval.upper, ht, se, g - 1.0);
}

#[allow(
    clippy::items_after_statements,
    reason = "The local reference declarations sit with the calculation they check."
)]
#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
/// facade test runs the unit through Study on its kernel-check fixture and asserts the published
/// values against exact enumeration, closed form, hand computation or a frozen reference
/// (`saturation_facade_pointwise_interval_matches_the_cluster_neyman_welch_construction`)
#[test]
fn saturation_facade_pointwise_interval_matches_the_cluster_neyman_welch_construction() {
    antecedent::evidence_unit!("graphless", SATURATION);
    const CLUSTERS: usize = 48;
    const SIZE: usize = 3;
    const EXPOSURE_PROBABILITY: f64 = 0.26;
    let n = CLUSTERS * SIZE;
    // Each unit has the other two members of its cluster as in-neighbours.
    let edges: Vec<NetworkEdge> = (0..CLUSTERS)
        .flat_map(|c| {
            (0..SIZE).flat_map(move |w| {
                let first = c * SIZE;
                [1, 2].map(|k| {
                    NetworkEdge::new((first + (w + k) % SIZE) as u64, (first + w) as u64, 1.0)
                })
            })
        })
        .collect();
    // Alternate high and low clusters; 24 each.
    let high: Vec<bool> = (0..CLUSTERS).map(|c| c % 2 == 0).collect();
    let mut assignment = vec![false; n];
    for (c, &is_high) in high.iter().enumerate() {
        let slot = c / 2;
        for w in 0..SIZE {
            let i = c * SIZE + w;
            assignment[i] = if is_high {
                slot % 2 == 0 || spread(i as u64) < 0.8
            } else {
                slot % 2 != 0 && spread(500 + i as u64) < 0.2
            };
        }
    }
    let outcomes: Vec<f64> = (0..n)
        .map(|i| {
            let (c, w) = (i / SIZE, i % SIZE);
            let first = c * SIZE;
            let own = f64::from(assignment[i]);
            let nbr = f64::midpoint(
                f64::from(assignment[first + (w + 1) % SIZE]),
                f64::from(assignment[first + (w + 2) % SIZE]),
            );
            let cluster_shock = 1.5 * (spread(10_000 + c as u64) - 0.5);
            let unit_noise = 0.5 * (spread(20_000 + i as u64) - 0.5);
            1.0 + 2.0 * own + 3.0 * nbr + own * nbr + cluster_shock + unit_noise
        })
        .collect();
    let query = total_contrast(
        AssignmentDesign::TwoStageSaturation {
            clusters: Arc::from((0..n).map(|i| (i / SIZE) as u32).collect::<Vec<_>>()),
            low_probability: 0.2,
            high_probability: 0.8,
            high_clusters: CLUSTERS / 2,
            realized_saturation: Arc::from(
                (0..n).map(|i| if high[i / SIZE] { 0.8 } else { 0.2 }).collect::<Vec<_>>(),
            ),
        },
        ExposureMapping::NeighborFraction,
    );
    let result = run(&outcomes, query, edges, assignment.clone(), 913);
    assert_row(&result, "saturation_cluster_neyman_welch", SATURATION);

    let exposure = |i: usize| {
        let first = (i / SIZE) * SIZE;
        match (0..SIZE).filter(|w| assignment[first + w]).count() {
            3 => Some(true),
            0 => Some(false),
            _ => None,
        }
    };
    let (mut sum_to, mut sum_from) = (0.0, 0.0);
    let mut total_to = vec![0.0; CLUSTERS];
    let mut total_from = vec![0.0; CLUSTERS];
    for i in 0..n {
        match exposure(i) {
            Some(true) => {
                sum_to += outcomes[i] / EXPOSURE_PROBABILITY;
                total_to[i / SIZE] += outcomes[i] / EXPOSURE_PROBABILITY;
            }
            Some(false) => {
                sum_from += outcomes[i] / EXPOSURE_PROBABILITY;
                total_from[i / SIZE] += outcomes[i] / EXPOSURE_PROBABILITY;
            }
            None => {}
        }
    }
    let point = sum_to / n as f64 - sum_from / n as f64;
    close(result.effect(), point, 1e-11, "Horvitz-Thompson contrast");

    let k = CLUSTERS as f64;
    let scale = k / n as f64;
    let scores: Vec<f64> = (0..CLUSTERS).map(|c| scale * (total_to[c] - total_from[c])).collect();
    let component = |want_high: bool| -> (f64, f64) {
        let arm: Vec<f64> =
            (0..CLUSTERS).filter(|&c| high[c] == want_high).map(|c| scores[c]).collect();
        let m = arm.len() as f64;
        ((m / k).powi(2) * sample_variance(&arm) / m, m)
    };
    let (v_high, m_high) = component(true);
    let (v_low, m_low) = component(false);
    let variance = v_high + v_low;
    let df = variance.powi(2) / (v_high.powi(2) / (m_high - 1.0) + v_low.powi(2) / (m_low - 1.0));
    let se = variance.sqrt();
    let interval = result
        .interference_inference()
        .unwrap()
        .interval
        .as_ref()
        .expect("24 + 24 clusters publish an interval");
    assert_eq!(interval.first_stage_arm_clusters, [24, 24]);
    close(interval.standard_error, se, 1e-11, "interval standard error");
    assert!((interval.degrees_of_freedom - df).abs() <= 1e-8 * df, "Welch-Satterthwaite df");
    assert_student_interval(interval.lower, interval.upper, point, se, df);
}
