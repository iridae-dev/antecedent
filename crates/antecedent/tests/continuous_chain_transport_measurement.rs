//! Whole-contrast coverage under a randomized linear sequential DAG. Independent
//! source units and target baselines are regenerated each replicate; the
//! compiler refits both worlds on each paired bootstrap resample. This grid is
//! ignored and does not establish coverage until run and reviewed.

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use antecedent::analysis::temporal_path_transport::{
    ContinuousChainSourceRow, ContinuousChainTransportRequest, compile_continuous_chain_transport,
};
use antecedent_core::{CalibrationBasis, ExecutionContext};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, grid_seed,
    map_replicates, n_sim, uniform,
};

const UNIT: &str = "temporal.continuous_chain_transport";
const TEST: &str = "continuous_chain_transport_l95";
const DGP: &str = "randomized_linear_sequential_dag_independent_target";
const INTERVAL: &str = "paired_stratified_percentile_bootstrap_95";

fn replicate(seed: u64, n: usize) -> Option<((f64, f64), CalibrationBasis)> {
    let mut next = uniform(seed, 0xC017_1A01);
    let mut source = Vec::with_capacity(n);
    for i in 0..n {
        let treated = i >= n / 2;
        let a = if treated { 1.0 } else { 0.0 };
        let baseline = 2.0 * next() - 1.0;
        let m1 = baseline + a + (2.0 * next() - 1.0);
        let m2 = 2.0 * m1 + 3.0 * a + (2.0 * next() - 1.0);
        let outcome = 3.0 + baseline + m2 + 4.0 * a + (2.0 * next() - 1.0);
        source.push(ContinuousChainSourceRow {
            baseline,
            treated,
            mediators: vec![m1, m2],
            outcome,
        });
    }
    // Target support is strictly inside the source support; finite-sample
    // overlap failures remain refusals and are counted by the tally.
    let target_baseline = (0..n).map(|_| next() - 0.5).collect();
    let request = ContinuousChainTransportRequest {
        source,
        target_baseline,
        mediator_parents: vec![vec![], vec![0], vec![0, 1]],
        treatment_edges: vec![true, true, true],
        active_treatment_edges: vec![true, false, false],
        bootstrap_replicates: 200,
    };
    let ctx = ExecutionContext::for_tests(seed ^ 0xC017_2001);
    let plan = compile_continuous_chain_transport(request, &ctx).ok()?;
    let candidate = plan.calibration_candidate(&ctx).ok()?;
    assert_eq!(plan.plan_view().unit_support().expect("a compiled publisher").unit(), UNIT);
    assert_eq!(candidate.basis.interval_method.as_ref(), INTERVAL);
    Some((candidate.result.interval, candidate.basis))
}

#[doc = "antecedent-measurement-group 1821 grid whole"]
#[doc = "antecedent-measurement-assay capability:temporal.continuous_chain_transport sequential_edge_dag:scope=422b745cad7e2b34a5b37efe9af3e9c73e20f4a3cc54dea526f46140617f7aad cov.path_specific.randomized_sequential_edge_dag.frequentist.paired_stratified_percentile_bootstrap_95.l95.continuous_chain_transport_l95.v2_validation_none"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn continuous_chain_transport_l95() {
    let n = grid_n(240);
    let mut tally = CoverageTally::for_record(
        RecordKey { test: TEST, dgp: DGP, interval: INTERVAL },
        REPORTED_LEVEL,
    );
    for result in map_replicates(n_sim(), |rep| replicate(grid_seed(0xC017_7001 + rep), n)) {
        if let Some((interval, basis)) = result {
            let construction = Construction {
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
                unit: Some(format!("capability\t{UNIT}")),
            };
            tally.bind_validation(
                &construction,
                ScopeFacts {
                    row_count: basis.row_count,
                    replicates_ok: basis.replicates_ok,
                    posterior_draws: basis.posterior_draws,
                    unidentified_mass: basis.unidentified_mass,
                },
                &basis.validation,
            );
            // Activating only X -> M1 changes M1 by 1, M2 by 2, and Y by 2.
            tally.record(Some(interval), 2.0);
        } else {
            tally.skip();
        }
    }
    tally.assert();
}

/// linear sequential DAG: structural contrast 2, asserted within 0.3 (about 6 se) on a fixed seed
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn the_continuous_chain_contrast_is_the_structural_edge_effect() {
    antecedent::evidence_unit!("capability", "temporal.continuous_chain_transport");
    // The same randomized linear sequential DAG as the coverage grid:
    // m1 = b + a + e1, m2 = 2 m1 + 3 a + e2, y = 3 + b + m2 + 4 a + e3. Activating only the
    // X -> M1 edge moves M1 by 1, M2 by 2 and Y by 2, so the structural contrast is 2.
    let n = 400;
    let mut next = uniform(0x5EED_C0DE, 0xC017_1A01);
    let mut source = Vec::with_capacity(n);
    for i in 0..n {
        let treated = i >= n / 2;
        let a = if treated { 1.0 } else { 0.0 };
        let baseline = 2.0 * next() - 1.0;
        let m1 = baseline + a + (2.0 * next() - 1.0);
        let m2 = 2.0 * m1 + 3.0 * a + (2.0 * next() - 1.0);
        let outcome = 3.0 + baseline + m2 + 4.0 * a + (2.0 * next() - 1.0);
        source.push(ContinuousChainSourceRow {
            baseline,
            treated,
            mediators: vec![m1, m2],
            outcome,
        });
    }
    let target_baseline = (0..n).map(|_| next() - 0.5).collect();
    let request = ContinuousChainTransportRequest {
        source,
        target_baseline,
        mediator_parents: vec![vec![], vec![0], vec![0, 1]],
        treatment_edges: vec![true, true, true],
        active_treatment_edges: vec![true, false, false],
        bootstrap_replicates: 100,
    };
    let ctx = ExecutionContext::for_tests(0x5EED_C0DE);
    let plan = compile_continuous_chain_transport(request, &ctx).expect("the chain compiles");
    assert_eq!(plan.plan_view().unit_support().expect("a compiled publisher").unit(), UNIT);
    let result = plan.execute(&ctx).expect("the chain executes");
    // The standard error of the fitted contrast is about 0.05 at this size.
    assert!((result.contrast - 2.0).abs() < 0.3, "contrast {}", result.contrast);
    assert!((result.active - result.baseline - result.contrast).abs() < 1e-12);
    assert!(result.interval.0 <= result.interval.1);
}
