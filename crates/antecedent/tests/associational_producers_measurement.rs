//! External prior transport against its closed forms, through the compiled transport routes.
//!
//! The transport reweighting moves the chosen coefficient's mean to the weighted mean
//! `sum w e / sum w` of the unit effects and widens its variance by the sampling variance of
//! that mean, `sum w^2 (e - mean)^2 / (sum w)^2`, divided by the source's known residual
//! variance. A composed prior is the tempered product of precisions. The overlap of a weighted
//! target is its Kish size `(sum w)^2 / sum w^2` and its largest single-row share. Each
//! expected value below is arithmetic written in the test from those formulas.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]
#![allow(clippy::cast_precision_loss, reason = "bounded row counts convert exactly")]

mod common;

use std::sync::Arc;

use antecedent::Study;
use antecedent_core::ExecutionContext;
use antecedent_prob::{
    ExternalPriorSource, ExternalPriorWeight, GaussianCoefficientPrior, KernelFamily, PriorSet,
    PriorSpec, TransportAdjustment, TransportContext, TransportPolicy, WeightedTarget,
};

use common::measurement::{Construction, CoverageTally, RecordKey, ScopeFacts};

const LEVEL: f64 = 0.95;
const UNIT: &str = "associational.external_prior_transport";

fn gaussian(mean: &[f64], variance: &[f64]) -> PriorSet {
    let mut prior = PriorSet::new();
    prior.push(PriorSpec::GaussianCoefficients(GaussianCoefficientPrior {
        mean: Arc::from(mean.to_vec()),
        variance: Arc::from(variance.to_vec()),
    }));
    prior
}

fn source(id: &str, mean: &[f64], variance: &[f64], alpha: f64) -> ExternalPriorSource {
    ExternalPriorSource {
        id: Arc::from(id),
        prior: gaussian(mean, variance),
        weight: ExternalPriorWeight::power(alpha).expect("discount"),
        ess: None,
    }
}

fn moments(prior: &PriorSet) -> (Vec<f64>, Vec<f64>) {
    let coef = prior.gaussian_coefficients().expect("gaussian");
    (coef.mean.to_vec(), coef.variance.to_vec())
}

/// Precision-weighted product of `N(m0, v0)` with `N(m, v)^alpha`.
fn tempered(m0: f64, v0: f64, parts: &[(f64, f64, f64)]) -> (f64, f64) {
    let mut precision = 1.0 / v0;
    let mut weighted = m0 / v0;
    for &(mean, variance, alpha) in parts {
        precision += alpha / variance;
        weighted += alpha * mean / variance;
    }
    (weighted / precision, 1.0 / precision)
}

#[allow(
    clippy::too_many_lines,
    reason = "This fixture checks one complete procedure against its independent reference."
)]
#[doc = "antecedent-measurement-group 2503 once"]
#[doc = "antecedent-measurement-assay capability:associational.external_prior_transport prior.external_transport.values.1 cov.prior_transport.not_applicable.frequentist.none.l95.prior_transport_matches_the_reweighting_and_overlap_formulas.v2_validation_not_applicable.hand_value"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn prior_transport_matches_the_reweighting_and_overlap_formulas() {
    antecedent::evidence_unit!("capability", UNIT);
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "prior_transport_matches_the_reweighting_and_overlap_formulas",
            dgp: "hand_value",
            interval: "none",
        },
        LEVEL,
    )
    .labelled("hand_value")
    .measures("capability", UNIT)
    .for_product("prior.external_transport.values.1");
    let ctx = ExecutionContext::for_tests(1);
    let mut got: Vec<f64> = Vec::new();
    let mut want: Vec<f64> = Vec::new();

    // Tag transport: unit effects 0..24 with equal weights have weighted mean 12 and sampling
    // variance of the mean sum (e - 12)^2 / 25^2 = 2 (1 + 4 + ... + 144) / 625 = 2.08.
    let adjustment =
        TransportAdjustment::new((0..25).map(f64::from).collect::<Vec<_>>(), vec![1.0; 25])
            .unwrap();
    let sources = vec![source("s", &[0.3, 1.0], &[0.7, 0.4], 0.5)];
    let context = TransportContext {
        source_populations: &[Some("source")],
        target_population: Some("target"),
        policy: Some(TransportPolicy::InvariantConditionalOutcome),
        adjustment: Some(&adjustment),
        coef_index: None,
    };
    let baseline = gaussian(&[0.0, 0.0], &[100.0, 100.0]);
    let tag = Study::compile_prior_tag_transport(sources, baseline, &context, &ctx).unwrap();
    let (moved, _) = tag.apply_transport(&ctx).unwrap();
    let (mean, variance) = moments(&moved[0].prior);
    got.extend([mean[0], variance[0], mean[1], variance[1]]);
    want.extend([0.3, 0.7, 12.0, 0.4 + 2.08]);
    let (composed, _) = tag.compose_with_transport(&ctx).unwrap();
    let (mean, variance) = moments(&composed.prior);
    let (m1, v1) = tempered(0.0, 100.0, &[(12.0, 2.48, 0.5)]);
    let (m0, v0) = tempered(0.0, 100.0, &[(0.3, 0.7, 0.5)]);
    got.extend([mean[0], variance[0], mean[1], variance[1]]);
    want.extend([m0, v0, m1, v1]);

    // Weighted target: 60 rows with effect 0.5 (i mod 6), the first 30 weighing 2 and the rest
    // 1. Each residue appears five times per half, so sum w = 90, sum w^2 = 150, the weighted
    // mean is 1.25 and the Kish size is 8100 / 150 = 54.
    let effects: Vec<f64> = (0..60).map(|i| 0.5 * f64::from(i % 6)).collect();
    let weights: Vec<f64> = (0..60).map(|i| if i < 30 { 2.0 } else { 1.0 }).collect();
    let mass: f64 = weights.iter().sum();
    let mean_hand = effects.iter().zip(&weights).map(|(e, w)| w * e).sum::<f64>() / mass;
    let mean_variance_hand = effects
        .iter()
        .zip(&weights)
        .map(|(e, w)| w * w * (e - mean_hand) * (e - mean_hand))
        .sum::<f64>()
        / (mass * mass);
    let mut with_residual = source("w", &[4.0], &[0.25], 0.5);
    with_residual.prior.push(PriorSpec::KnownResidualVariance(2.0));
    let target = WeightedTarget::from_row_weights(effects, weights).unwrap();
    let weighted = Study::compile_prior_weighted_target_transport(
        vec![with_residual],
        gaussian(&[0.0], &[10.0]),
        TransportPolicy::InvariantEffectModifiers,
        target,
        None,
        &ctx,
    )
    .unwrap();
    let (moved, overlap) = weighted.apply_weighted_target_transport(&ctx).unwrap();
    let (mean, variance) = moments(&moved[0].prior);
    let v0_hand = 0.25 + mean_variance_hand / 2.0;
    got.extend([
        mean[0],
        variance[0],
        overlap.n_rows as f64,
        overlap.n_support as f64,
        overlap.kish_ess,
        overlap.max_weight_share,
    ]);
    want.extend([1.25, v0_hand, 60.0, 60.0, 54.0, 2.0 / 90.0]);
    let (composed, _) = weighted.compose_with_weighted_target_transport(&ctx).unwrap();
    let (mean, variance) = moments(&composed.prior);
    let (m, v) = tempered(0.0, 10.0, &[(1.25, v0_hand, 0.5)]);
    got.extend([mean[0], variance[0]]);
    want.extend([m, v]);

    // Kernel bandwidth sensitivity: 50 rows at distance 0.1 i with effect 1 + 0.2 i under the
    // Gaussian kernel exp(-u^2 / 2), u = d / h, at h = 2.
    let distances: Vec<f64> = (0..50).map(|i| 0.1 * f64::from(i)).collect();
    let unit_effects: Vec<f64> = (0..50).map(|i| 1.0 + 0.2 * f64::from(i)).collect();
    let h = 2.0_f64;
    let w: Vec<f64> = distances.iter().map(|d| (-0.5 * (d / h) * (d / h)).exp()).collect();
    let wsum: f64 = w.iter().sum();
    let wmean = w.iter().zip(&unit_effects).map(|(w, e)| w * e).sum::<f64>() / wsum;
    let wvar =
        w.iter().zip(&unit_effects).map(|(w, e)| w * w * (e - wmean) * (e - wmean)).sum::<f64>()
            / (wsum * wsum);
    let kish = wsum * wsum / w.iter().map(|w| w * w).sum::<f64>();
    let share = w.iter().copied().fold(0.0, f64::max) / wsum;
    let rows = Study::compile_kernel_bandwidth_sensitivity(
        KernelFamily::Gaussian,
        vec![h],
        distances,
        unit_effects,
        0.05,
        &ctx,
    )
    .unwrap()
    .sensitivity(&ctx)
    .unwrap();
    let overlap = rows[0].overlap.expect("overlap");
    got.extend([
        rows[0].weighted_mean.expect("mean"),
        rows[0].mean_variance.expect("variance"),
        overlap.kish_ess,
        overlap.max_weight_share,
        f64::from(u8::from(rows[0].overlap_ok)),
    ]);
    want.extend([wmean, wvar, kish, share, 1.0]);

    let matched = got.len() == want.len()
        && got.iter().zip(&want).all(|(a, b)| (a - b).abs() <= 1e-12 * b.abs().max(1.0));
    assert!(matched, "{got:?} vs {want:?}");
    tally.bind_validation(
        &Construction {
            query: "PriorTransport".into(),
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
            unit: Some(format!("capability\t{UNIT}")),
        },
        ScopeFacts {
            row_count: 60,
            replicates_ok: None,
            posterior_draws: None,
            unidentified_mass: 0.0,
        },
        "not_applicable",
    );
    tally.record_exact_fixture(&got, matched);
    tally.assert_exact_fixture("within_the_hand_tolerance");
}
