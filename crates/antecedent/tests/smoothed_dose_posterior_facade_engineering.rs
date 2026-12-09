//! Engineering tests of the surface `smoothed_dose_posterior_facade.rs` covers. `smoothed_dose_posterior_facade.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::needless_range_loop,
    reason = "integration test: exact markers are compared and fixture indices are small"
)]

#[path = "smoothed_dose_dgp/mod.rs"]
mod dgp;

use antecedent::analysis::bayesian_posterior_row::{
    PosteriorRowArtifactError, PosteriorRowConsumeLimits, ResidualPriorWire,
};
use antecedent::analysis::consume_smoothed_dose_posterior_artifact;
use antecedent::{PreparedSmoothedDose, StudyBuilder};
use antecedent_core::ExecutionContext;
use antecedent_estimate::SmoothedDoseOptions;
use antecedent_estimate::smoothed_dose::DoseBasis;
use antecedent_io::IoError;
use antecedent_io::smoothed_dose_posterior_artifact::{
    SmoothedDosePosteriorArtifactWire, SmoothedDosePosteriorModelWire,
};
use dgp::{Design, Scenario, diagram, draw, query};

const GRID: [f64; 3] = [1.0, 2.0, 3.0];
const H: f64 = 0.5;

fn model(draws: usize) -> SmoothedDosePosteriorModelWire {
    SmoothedDosePosteriorModelWire {
        basis: DoseBasis::default(),
        intercept_scale: 10.0,
        coefficient_scale: 10.0,
        residual: ResidualPriorWire::KnownVariance(1.0),
        min_local_rows: 50,
        draws,
        seed: 7,
    }
}

fn prepare(design: Design, seed: u64) -> (PreparedSmoothedDose, f64) {
    let input = draw(design, Scenario::Good, 4000, 3000, seed);
    let target: Vec<f64> = input.covariates[0]
        .iter()
        .zip(&input.source)
        .filter_map(|(z, in_trial)| (!*in_trial).then_some(*z))
        .collect();
    let target_mean = target.iter().sum::<f64>() / target.len() as f64;
    let (diagram, names) = diagram();
    let options = SmoothedDoseOptions { folds: 3, ..SmoothedDoseOptions::default() };
    let prepared = StudyBuilder::smoothed_dose_transport(
        diagram,
        query(&GRID, H),
        input,
        options,
        names,
        &ExecutionContext::for_tests(seed),
    )
    .unwrap();
    (prepared, target_mean)
}

fn reseal(mut wire: SmoothedDosePosteriorArtifactWire) -> Vec<u8> {
    wire.premises_digest = wire.expected_premises_digest().unwrap();
    wire.data_digest = wire.expected_data_digest().unwrap();
    wire.export().unwrap()
}

fn consume(bytes: &[u8]) -> Result<SmoothedDosePosteriorArtifactWire, PosteriorRowArtifactError> {
    SmoothedDosePosteriorArtifactWire::consume_typed(bytes, PosteriorRowConsumeLimits::default())
}

#[test]
fn posterior_artifact_context_controls_replay_and_preserves_results() {
    let (prepared, _) = prepare(Design::IndependentSamples, 17);
    let legacy = prepared
        .posterior_with_context(model(200), &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    let bytes = legacy.export().unwrap();
    let ctx = ExecutionContext::for_tests(1);
    let produced = prepared.posterior_with_context(model(200), &ctx).unwrap();
    assert_eq!(produced.unit().unwrap().as_str(), "design_based.smoothed_dose_outcome_posterior");
    assert_eq!(legacy.unit(), produced.unit());
    assert_eq!(produced.export().unwrap(), bytes);
    let consumed = antecedent::analysis::consume_smoothed_dose_posterior_artifact_with_context(
        &bytes,
        PosteriorRowConsumeLimits::default(),
        &ctx,
    )
    .unwrap();
    assert_eq!(consumed.unit(), None);
    assert_eq!(consumed.export().unwrap(), bytes);
    let tight = ExecutionContext::for_tests(1).with_memory_limit(Some(1));
    assert!(matches!(prepared.posterior_with_context(model(200), &tight),
        Err(IoError::Refused { code, .. }) if code == "transport_budget_cancel"));
    assert!(matches!(antecedent::analysis::consume_smoothed_dose_posterior_artifact_with_context(
        &bytes, PosteriorRowConsumeLimits::default(), &tight),
        Err(IoError::Refused { code, .. }) if code == "transport_budget_cancel"));
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    assert!(matches!(prepared.posterior_with_context(model(200), &cancelled),
        Err(IoError::Refused { code, .. }) if code == "transport_budget_cancel"));
    assert!(matches!(antecedent::analysis::consume_smoothed_dose_posterior_artifact_with_context(
        &bytes, PosteriorRowConsumeLimits::default(), &cancelled),
        Err(IoError::Refused { code, .. }) if code == "transport_budget_cancel"));
}

#[test]
fn retained_posterior_artifact_stays_charged_to_the_pool_until_dropped() {
    let (prepared, _) = prepare(Design::IndependentSamples, 17);
    let ctx = ExecutionContext::for_tests(1).with_memory_limit(Some(1 << 30));
    let before = ctx.admission().available().bytes();
    let produced = prepared.posterior_with_context(model(200), &ctx).unwrap();
    let held = before - ctx.admission().available().bytes();
    assert!(held > 0, "the retained rows and result are charged after the fit's leases drop");
    let bytes = produced.export().unwrap();
    let clone = produced.clone();
    drop(produced);
    assert_eq!(before - ctx.admission().available().bytes(), held, "a clone shares the lease");
    drop(clone);
    assert_eq!(ctx.admission().available().bytes(), before);
    let consumed = antecedent::analysis::consume_smoothed_dose_posterior_artifact_with_context(
        &bytes,
        PosteriorRowConsumeLimits::default(),
        &ctx,
    )
    .unwrap();
    assert!(ctx.admission().available().bytes() < before);
    drop(consumed);
    assert_eq!(ctx.admission().available().bytes(), before);
}

#[test]
fn artifact_round_trips_through_an_independent_loader_and_refuses_forgeries() {
    let (prepared, _) = prepare(Design::IndependentSamples, 5);
    let posterior = prepared
        .posterior_with_context(model(2_000), &antecedent_core::ExecutionContext::for_tests(0))
        .unwrap();
    let bytes = posterior.export().unwrap();

    let loaded =
        consume_smoothed_dose_posterior_artifact(&bytes, PosteriorRowConsumeLimits::default())
            .unwrap();
    assert_eq!(loaded.result(), posterior.result());
    let direct = consume(&bytes).unwrap();
    assert_eq!(direct.result, *posterior.result());
    assert_eq!(direct.certificate.formula, "standardize");
    assert_eq!(direct.certificate.over, [0]);

    // A changed row without resealing breaks the data digest; resealed, the replay differs.
    let mut edited = direct.clone();
    edited.input.outcome[0] += 1.0;
    assert_eq!(
        consume(&edited.export().unwrap()).unwrap_err(),
        PosteriorRowArtifactError::DataMismatch
    );
    assert_eq!(consume(&reseal(edited)).unwrap_err(), PosteriorRowArtifactError::ResultMismatch);

    // Changed premises: the prior and the seed.
    let mut prior = direct.clone();
    prior.model.intercept_scale = 1.0;
    assert_eq!(
        consume(&prior.export().unwrap()).unwrap_err(),
        PosteriorRowArtifactError::PremisesMismatch
    );
    assert_eq!(consume(&reseal(prior)).unwrap_err(), PosteriorRowArtifactError::ResultMismatch);
    let mut seed = direct.clone();
    seed.model.seed += 1;
    assert_eq!(consume(&reseal(seed)).unwrap_err(), PosteriorRowArtifactError::ResultMismatch);

    // A forged stored value or joint covariance.
    let mut mean = direct.clone();
    mean.result.mean[1] += 1e-3;
    assert_eq!(consume(&reseal(mean)).unwrap_err(), PosteriorRowArtifactError::ResultMismatch);
    let mut joint = direct.clone();
    joint.result.covariance.as_mut().unwrap()[1] = 0.0;
    assert_eq!(consume(&reseal(joint)).unwrap_err(), PosteriorRowArtifactError::ResultMismatch);

    // A certificate that is not the one the graph and query derive.
    let mut certificate = direct.clone();
    certificate.certificate.formula = "direct".into();
    certificate.certificate.over.clear();
    let refused = consume(&reseal(certificate)).unwrap_err();
    assert!(
        matches!(&refused, PosteriorRowArtifactError::Refused { detail, .. }
            if detail == antecedent_core::reason_details::smoothed_dose_posterior::CERTIFICATE_MISMATCH),
        "{refused:?}"
    );

    // A claimed support is refused before any replay.
    let mut supported = direct.clone();
    supported.result.supported = true;
    assert!(matches!(
        consume(&reseal(supported)),
        Err(PosteriorRowArtifactError::UnsupportedSemantics(_))
    ));

    // The consumer's own bound applies to the stored rows.
    let tight = PosteriorRowConsumeLimits { max_rows: Some(100), max_points: Some(1_024) };
    assert!(matches!(
        SmoothedDosePosteriorArtifactWire::consume_typed(&bytes, tight),
        Err(PosteriorRowArtifactError::LimitsExceeded("rows"))
    ));
}

#[test]
fn invalid_models_and_thin_windows_refuse_with_their_reason() {
    let (prepared, _) = prepare(Design::IndependentSamples, 3);
    let refused = |model: SmoothedDosePosteriorModelWire| match prepared
        .posterior_with_context(model, &antecedent_core::ExecutionContext::for_tests(0))
    {
        Err(IoError::Refused { code, message }) => (code, message),
        other => panic!("expected a coded refusal, got {:?}", other.map(|r| r.result().draws)),
    };
    let mut thin = model(400);
    thin.min_local_rows = 100_000;
    let (code, message) = refused(thin);
    assert_eq!(code, "invalid_argument");
    assert!(message.contains("local support failure"), "{message}");

    let mut few = model(400);
    few.draws = 10;
    assert!(refused(few).1.contains("at least 200"));

    let mut flat = model(400);
    flat.coefficient_scale = 0.0;
    assert!(refused(flat).1.contains("finite and positive"));
}
