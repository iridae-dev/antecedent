//! Coverage of the cluster-bootstrap interval of a policy value against known truth.
//!
//! Clusters of four with a balanced, shuffled number of treated members and a cluster-level
//! random effect; the response is linear in own treatment and the fraction of treated cluster mates, so the
//! population value of the policy that treats every unit with probability one half is
//! `BASE + (OWN + SPILL) / 2`. The sample grid varies the number of clusters.
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::dependent_policy::{
    Dependence, Exposure, Neighborhood, Policy, Request, Resampling, ResponseModel, evaluate,
};
use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::{ExecutionContext, StreamDomain};
use antecedent_io::quantity_wire::ScientificQuantityWire;
use antecedent_kernels::{shuffle, standard_normal};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim,
};

const INTERVAL: &str = "cluster_bootstrap_percentile";
const BASE: f64 = 3.0;
const OWN: f64 = 1.0;
const SPILL: f64 = -2.0;
const SIZE: usize = 4;
const TRUTH: f64 = BASE + (OWN + SPILL) * 0.5;

fn wire() -> ScientificQuantityWire {
    ScientificQuantityWire::from(&ScientificQuantity {
        variable_id: "half".into(),
        variable_name: "half".into(),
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

/// One replicate: simulate `clusters` clusters and return the interval of the half policy
/// with the row count.
fn replicate(clusters: usize, seed: u64) -> Option<((f64, f64), u64)> {
    let mut rng = ExecutionContext::for_tests(seed).rng.stream_for(StreamDomain::Test, 0xD9);
    // Positivity by construction: the five saturation levels are dealt round-robin and shuffled,
    // so every level appears in every sample (cell means do not depend on the level mix).
    let mut saturation: Vec<usize> = (0..clusters).map(|c| c % 5).collect();
    shuffle(&mut rng, &mut saturation);
    let (mut labels, mut treatment, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for (c, &k) in saturation.iter().enumerate() {
        let shift = standard_normal(&mut rng);
        for member in 0..SIZE {
            labels.push(u32::try_from(c).unwrap());
            treatment.push(member < k);
        }
        for member in 0..SIZE {
            let others = k - usize::from(member < k);
            outcome.push(
                BASE + OWN * f64::from(member < k)
                    + SPILL * others as f64 / 3.0
                    + shift
                    + 0.5 * standard_normal(&mut rng),
            );
        }
    }
    let n = outcome.len();
    let request = Request {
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
        seed,
        policies: vec![Policy {
            id: "half".into(),
            treatment_probability: vec![0.5; n],
            quantity: wire(),
        }],
    };
    let evaluation = evaluate(&request, &ExecutionContext::for_tests(seed)).ok()?;
    Some((evaluation.interval[0], n as u64))
}

fn construction() -> Construction {
    Construction {
        query: "PolicyValue".into(),
        graph_class: "None".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "exposure_cells".into(),
        interval_method: INTERVAL.into(),
        se_kind: "cluster".into(),
        dependence: "cluster".into(),
        posterior: String::new(),
        functional: "policy_value.mean".into(),
        identification: "declared_exposure_response".into(),
        reported_level: REPORTED_LEVEL,
        unit: Some("capability\tdesign_based.dependent_policy_evaluation".into()),
    }
}

#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
#[doc = "antecedent-measurement-group 2696 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.dependent_policy_evaluation policy_value.mean cov.policy_value.none.frequentist.cluster_bootstrap_percentile.l95.dependent_policy_cluster_bootstrap_interval.v2_validation_not_applicable"]
fn dependent_policy_cluster_bootstrap_interval() {
    let clusters = grid_n(40);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "dependent_policy_cluster_bootstrap_interval",
            dgp: "cluster_random_effect_exposure_response",
            interval: INTERVAL,
        },
        REPORTED_LEVEL,
    );
    for row in map_replicates(n_sim(), |rep| replicate(clusters, grid_seed(91_000 + rep))) {
        let Some((interval, rows)) = row else {
            tally.skip();
            continue;
        };
        tally.bind_validation(
            &construction(),
            ScopeFacts {
                row_count: rows,
                replicates_ok: None,
                posterior_draws: None,
                unidentified_mass: 0.0,
            },
            "not_applicable",
        );
        tally.record(Some(interval), TRUTH);
    }
    tally.assert();
}
