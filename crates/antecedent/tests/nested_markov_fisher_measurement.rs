//! Frozen repeated-row Verma-SCM design for the expected-Fisher/delta intervals, scored on the
//! scalars the compiled `NestedMarkovFisher` route publishes (owned by
//! `structural.nested_markov_fisher_interval`): the two `do(X2)` means and their contrast.
//!
//! IID multinomial rows are generated independently, all three published intervals are scored
//! separately, and every refusal is skipped and counted under the shared cap. The designs, seeds
//! and record keys are those of the kernel suite in `antecedent-estimate`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(clippy::cast_precision_loss, reason = "bounded simulated integer frequency tables")]

#[path = "../../antecedent-estimate/tests/common/candidate_calibration.rs"]
mod candidate;
#[path = "common/measured_scalar.rs"]
mod measured_scalar;
#[path = "common/measurement.rs"]
mod measurement;

use antecedent::Study;
use antecedent::estimate::nested_markov_binary::{
    AdmgDeclaration, FitOptions, NestedMarkovInput, Regime, RegimeCounts,
};
use antecedent_core::ExecutionContext;
use measurement::{CoverageTally, RecordKey, grid_n, grid_seed, map_replicates, n_sim};

const UNIT: &str = "structural.nested_markov_fisher_interval";
const PRODUCT: &str = "binary_nested_markov_fisher.1.measured_scalar";
const SCALARS: [&str; 3] = ["mean0", "mean1", "contrast"];

fn sampled_verma(n: usize, seed: u64, latent: bool) -> NestedMarkovInput {
    let mut rng = candidate::Generator::new(seed);
    let mut cells = vec![0.; 16];
    for _ in 0..n {
        let x1 = rng.binary(0.5);
        let u = rng.binary(if latent { 0.3 } else { 0.0 });
        // Hidden U confounds X2 and X4; X1 provides variation in X2 without a direct Y edge.
        let p2 = if latent { 0.2 + 0.25 * x1 as f64 + 0.35 * u as f64 } else { 0.5 };
        let x2 = rng.binary(p2);
        let m = rng.binary(0.25 + 0.5 * x2 as f64);
        let py =
            if latent { 0.15 + 0.35 * m as f64 + 0.3 * u as f64 } else { 0.2 + 0.4 * m as f64 };
        let y = rng.binary(py);
        cells[8 * x1 + 4 * x2 + 2 * m + y] += 1.;
    }
    NestedMarkovInput {
        graph: AdmgDeclaration::selected(),
        regimes: vec![RegimeCounts { regime: Regime::Observational, levels: vec![2; 4], cells }],
    }
}

fn measure(latent: bool, test: &'static str, expected_ids: [&str; 3]) {
    // Independent structural sum: E[Y|do(x2)] integrates M and hidden U directly.
    let truth = if latent { [0.3275, 0.5025, 0.175] } else { [0.3, 0.5, 0.2] };
    let mut tallies = SCALARS.map(|name| {
        CoverageTally::for_record(
            RecordKey {
                test,
                dgp: if latent { "iid_latent_verma_rows" } else { "iid_markov_submodel_rows" },
                interval: "analytic_se",
            },
            0.95,
        )
        .measures("capability", UNIT)
        .for_product(PRODUCT)
        .labelled(name)
    });
    let n = grid_n(2000);
    let results = map_replicates(n_sim(), |rep| {
        let seed = grid_seed(0x43fa_1900 + rep);
        let ctx = ExecutionContext::for_tests(seed);
        let input = sampled_verma(n, seed, latent);
        let compiled =
            Study::compile_nested_markov_fisher(input, FitOptions::default(), 0.95, &ctx).ok()?;
        let (_, measured) = compiled.measure(&ctx).ok()?;
        let scalars = &measured.report().scalars;
        SCALARS
            .iter()
            .map(|name| {
                let scalar = scalars.iter().find(|scalar| scalar.name == *name)?;
                Some(((scalar.lower, scalar.upper), scalar.calibration.basis.clone()?))
            })
            .collect::<Option<Vec<_>>>()
    });
    for result in results {
        let Some(published) = result else {
            for tally in &mut tallies {
                tally.skip();
            }
            continue;
        };
        for ((tally, (interval, basis)), truth) in tallies.iter_mut().zip(published).zip(truth) {
            measured_scalar::bind(tally, basis, UNIT);
            tally.record(Some(interval), truth);
        }
    }
    for (tally, id) in tallies.into_iter().zip(expected_ids) {
        let versioned = id.replacen(test, &format!("{test}.v2_validation_not_applicable"), 1);
        assert_eq!(tally.record_id().as_deref(), Some(versioned.as_str()));
        tally.assert();
    }
}

#[doc = "antecedent-measurement-group 17 grid"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1.measured_scalar cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_latent_verma_l95.v2_validation_not_applicable.mean0"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1.measured_scalar cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_latent_verma_l95.v2_validation_not_applicable.mean1"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1.measured_scalar cov.average_effect.admg.frequentist.analytic_se.l95.nested_fisher_iid_latent_verma_l95.v2_validation_not_applicable.contrast"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn nested_fisher_iid_latent_verma_l95() {
    measure(
        true,
        "nested_fisher_iid_latent_verma_l95",
        [
            "cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_latent_verma_l95.mean0",
            "cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_latent_verma_l95.mean1",
            "cov.average_effect.admg.frequentist.analytic_se.l95.nested_fisher_iid_latent_verma_l95.contrast",
        ],
    );
}

#[doc = "antecedent-measurement-group 18 grid"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1.measured_scalar cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_markov_submodel_l95.v2_validation_not_applicable.mean0"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1.measured_scalar cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_markov_submodel_l95.v2_validation_not_applicable.mean1"]
#[doc = "antecedent-measurement-assay capability:structural.nested_markov_fisher_interval binary_nested_markov_fisher.1.measured_scalar cov.average_effect.admg.frequentist.analytic_se.l95.nested_fisher_iid_markov_submodel_l95.v2_validation_not_applicable.contrast"]
#[test]
#[ignore = "measurement: run only at the final measurement step"]
fn nested_fisher_iid_markov_submodel_l95() {
    measure(
        false,
        "nested_fisher_iid_markov_submodel_l95",
        [
            "cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_markov_submodel_l95.mean0",
            "cov.intervention_response.admg.frequentist.analytic_se.l95.nested_fisher_iid_markov_submodel_l95.mean1",
            "cov.average_effect.admg.frequentist.analytic_se.l95.nested_fisher_iid_markov_submodel_l95.contrast",
        ],
    );
}
