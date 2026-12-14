//! Actual nested-model executions, each scalar annotated by its method-specific records.
use super::{MeasuredExpectation, MeasuredInference, ScalarExecution, authorize, compare_replay};
use crate::IoError;
use crate::nested_markov_artifact::{
    NestedFisherArtifact, NestedMarkovConsumeLimits, NestedMarkovExpectation, NestedOptionsWire,
};
use crate::nested_markov_bayesian_artifact::{Artifact, BayesianFunctional, Expectation, Limits};
use antecedent_core::ExecutionContext;
use antecedent_estimate::nested_markov_binary::{FitOptions, NestedMarkovInput};
use antecedent_estimate::nested_markov_uncertainty::{
    NestedFisherFunctional, NestedMarkovUncertainty,
};
use antecedent_learn::nested_markov_bayesian::{Options, Prior};

fn outside(message: &str) -> IoError {
    IoError::Refused {
        code: antecedent_core::reason_code!("route_not_supported"),
        message: format!("nested_markov.measured_scope: {message}"),
    }
}
/// Whether every original graph variable label is within the 256 UTF-8 bytes the records
/// measured. A longer label is outside the measured protocol, not refused: the estimate and
/// its interval are reported with calibration `not_measured`.
fn label_scope(names: &[String]) -> bool {
    names.iter().all(|name| name.len() <= 256)
}
fn fit_scope(options: &FitOptions) -> Result<(), IoError> {
    let frozen = FitOptions::default();
    if options.max_iterations != frozen.max_iterations
        || options.tolerance.to_bits() != frozen.tolerance.to_bits()
        || options.refuse_constraint_residual_above != frozen.refuse_constraint_residual_above
    {
        return Err(outside(
            "only the measured default constrained-likelihood fitting protocol is supported",
        ));
    }
    Ok(())
}
fn wire_fit_scope(options: NestedOptionsWire) -> Result<(), IoError> {
    fit_scope(&options.to_options())
}
fn bayesian_scope(prior: &Prior, options: &Options) -> Result<(), IoError> {
    let uniform =
        |shape: f64| prior.alpha.iter().chain(&prior.beta).all(|x| x.to_bits() == shape.to_bits());
    if !(uniform(1.0) || uniform(2.0))
        || options.chains != 4
        || options.warmup != 2048
        || options.draws != 4096
        || options.max_proposals != 5_000_000
        || options.credible_mass.to_bits() != 0.95_f64.to_bits()
    {
        return Err(outside(
            "only uniform eleven-coordinate Beta(1,1) or Beta(2,2) priors and the frozen 4-chain sampler are measured",
        ));
    }
    Ok(())
}
/// A basis for a protocol no record measured: the estimator names it, so calibration reports
/// `not_measured` and the interval is still reported.
fn tag(
    measured: bool,
    mut basis: antecedent_core::CalibrationBasis,
) -> antecedent_core::CalibrationBasis {
    if !measured {
        basis.estimator = format!("{}+outside_measured_protocol", basis.estimator).into();
    }
    basis
}
fn fisher_authority(
    artifact: &NestedFisherArtifact,
    actual: &NestedMarkovUncertainty,
) -> Result<MeasuredInference, IoError> {
    let measured = wire_fit_scope(artifact.point.options).is_ok()
        && actual.nominal_level.to_bits() == 0.95_f64.to_bits()
        && label_scope(&artifact.point.graph.variables);
    let points = [
        artifact.point.receipt.contrast.model_means[0],
        artifact.point.receipt.contrast.model_means[1],
        artifact.point.receipt.contrast.model_contrast,
    ];
    let executions = [
        ("mean0", NestedFisherFunctional::Mean0),
        ("mean1", NestedFisherFunctional::Mean1),
        ("contrast", NestedFisherFunctional::Contrast),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (name, functional))| ScalarExecution {
        name: name.into(),
        point: points[i],
        interval: (actual.interval_candidates[i][0], actual.interval_candidates[i][1]),
        basis: tag(measured, actual.calibration_basis(functional)),
    })
    .collect();
    authorize(
        "nested_fisher",
        artifact.export()?,
        &artifact.point.premises_digest,
        &artifact.point.data_digest,
        serde_json::json!({"nominal_level":0.95,"max_variable_name_bytes":256,"fit_options":artifact.point.options,"sampling":artifact.sampling,"parameter_covariance_standing":"regular-model approximation; only named scalar intervals are calibrated","model_assumptions":"declared IID multinomial, correctly specified interior Verma nested model; observations do not authenticate the generating law"}),
        executions,
    )
}
fn bayesian_authority(artifact: &Artifact) -> Result<MeasuredInference, IoError> {
    let measured = wire_fit_scope(artifact.point.options).is_ok()
        && bayesian_scope(&artifact.prior, &artifact.options).is_ok()
        && label_scope(&artifact.point.graph.variables);
    if artifact.posterior.diagnostics.len() != 14
        || artifact.posterior.diagnostics.iter().any(|d| {
            !d.rank_rhat.is_finite()
                || !d.folded_rhat.is_finite()
                || d.rank_rhat.max(d.folded_rhat) > 1.01
                || !d.bulk_ess.is_finite()
                || !d.tail_ess.is_finite()
                || d.bulk_ess < 400.0
                || d.tail_ess < 400.0
        })
    {
        return Err(IoError::Refused {
            code: antecedent_core::reason_code!("posterior_draws_not_converged"),
            message: "nested_markov.measured_scope: all fourteen original posterior diagnostics \
                      must pass the frozen Rhat/ESS criteria"
                .to_owned(),
        });
    }
    let executions = [
        ("mean0", BayesianFunctional::Mean0),
        ("mean1", BayesianFunctional::Mean1),
        ("contrast", BayesianFunctional::Contrast),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, (name, functional))| ScalarExecution {
        name: name.into(),
        point: artifact.posterior.mean[11 + i],
        interval: (artifact.posterior.credible[11 + i][0], artifact.posterior.credible[11 + i][1]),
        basis: tag(measured, artifact.calibration_basis(functional)),
    })
    .collect();
    authorize(
        "nested_bayesian",
        artifact.export()?,
        &artifact.premises_digest,
        &artifact.point.data_digest,
        serde_json::json!({"nominal_level":0.95,"max_variable_name_bytes":256,"fit_options":artifact.point.options,"prior":artifact.prior,"sampler":artifact.options,"diagnostic_scope":"all fourteen coordinates; rank/folded Rhat <=1.01 and bulk/tail ESS >=400","posterior_standing":"Monte Carlo posterior means/covariance/quantile estimates; only named scalar intervals calibrated, not simultaneous or all parameter intervals","model_assumptions":artifact.sampling}),
        executions,
    )
}
impl NestedFisherArtifact {
    /// Execute the original Fisher engine and authorize every reported scalar.
    /// The original candidate retains its `not_measured` standing.
    /// # Errors
    /// A native estimation refusal; a fit protocol, level or variable label outside the
    /// measured one is reported with calibration `not_measured`.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled NestedMarkovFisherInterval route, which runs this kernel function with the same inputs"
    )]
    pub fn build_measured(
        input: &NestedMarkovInput,
        options: &FitOptions,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(Self, MeasuredInference), IoError> {
        Self::build_measured_kernel(input, options, level, ctx)
    }

    #[doc(hidden)]
    pub fn build_measured_kernel(
        input: &NestedMarkovInput,
        options: &FitOptions,
        level: f64,
        ctx: &ExecutionContext,
    ) -> Result<(Self, MeasuredInference), IoError> {
        let (artifact, actual) = Self::build_with_uncertainty(input, options, level, ctx)?;
        let measured = fisher_authority(&artifact, &actual)?;
        Ok((artifact, measured))
    }
    /// Independently replay original source and resolve the actual scalar bases.
    /// # Errors
    /// Changed source/question/receipt, native scope refusal, or nonattesting records.
    pub fn consume_measured(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        limits: NestedMarkovConsumeLimits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, MeasuredInference), IoError> {
        let wire = super::decode_within(bytes, expected, ctx)?;
        if expected.route != "nested_fisher"
            || wire.source.len()
                > antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx)
        {
            return Err(outside("Fisher route or source bound mismatch"));
        }
        let original = NestedMarkovExpectation {
            premises_digest: Some(expected.premises_digest.clone()),
            data_digest: Some(expected.data_digest.clone()),
        };
        let (artifact, actual) =
            Self::consume_with_uncertainty(&wire.source, &original, limits, ctx)?;
        let measured = fisher_authority(&artifact, &actual)?;
        compare_replay(&wire, &measured)?;
        Ok((artifact, measured))
    }

    /// [`Self::consume_measured`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_measured`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_measured_expecting(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        limits: NestedMarkovConsumeLimits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, MeasuredInference), IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::consume_measured(bytes, expected, limits, ctx)
        })
    }
}
impl Artifact {
    /// Execute the unchanged eleven-dimensional posterior and authorize three scalars.
    /// # Errors
    /// An original refusal, or posterior diagnostics that fail the frozen Rhat/ESS criteria;
    /// an unmeasured prior, fit, sampler or variable label is reported with calibration
    /// `not_measured`.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled NestedMarkovPosterior route, which runs this kernel function with the same inputs"
    )]
    pub fn build_measured(
        input: &NestedMarkovInput,
        fit_options: &FitOptions,
        prior: Prior,
        options: Options,
        ctx: &ExecutionContext,
    ) -> Result<(Self, MeasuredInference), IoError> {
        Self::build_measured_kernel(input, fit_options, prior, options, ctx)
    }

    #[doc(hidden)]
    pub fn build_measured_kernel(
        input: &NestedMarkovInput,
        fit_options: &FitOptions,
        prior: Prior,
        options: Options,
        ctx: &ExecutionContext,
    ) -> Result<(Self, MeasuredInference), IoError> {
        let artifact = Self::build_kernel(input, fit_options, prior, options, ctx)?;
        let measured = bayesian_authority(&artifact)?;
        Ok((artifact, measured))
    }
    /// Authorize the reported scalars of an already published posterior, as
    /// [`Self::build_measured`] does after its fit.
    ///
    /// # Errors
    /// As [`Self::build_measured`], less the fit.
    #[doc(hidden)]
    pub fn authorize_measured(&self) -> Result<MeasuredInference, IoError> {
        bayesian_authority(self)
    }
    /// Independently replay the checked point and every posterior draw before support.
    /// # Errors
    /// Changed source/question/receipt, bounded native refusal, or nonattesting records.
    pub fn consume_measured(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        limits: Limits,
        ctx: &ExecutionContext,
    ) -> Result<(Self, MeasuredInference), IoError> {
        let wire = super::decode_within(bytes, expected, ctx)?;
        if expected.route != "nested_bayesian"
            || wire.source.len()
                > limits
                    .bytes
                    .min(antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx))
        {
            return Err(outside("Bayesian route or source bound mismatch"));
        }
        let original = Expectation {
            premises_digest: Some(expected.premises_digest.clone()),
            point: NestedMarkovExpectation {
                premises_digest: None,
                data_digest: Some(expected.data_digest.clone()),
            },
        };
        let artifact = Self::consume(&wire.source, &original, limits, ctx)?;
        let measured = bayesian_authority(&artifact)?;
        compare_replay(&wire, &measured)?;
        Ok((artifact, measured))
    }

    /// [`Self::consume_measured`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_measured`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_measured_expecting(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        limits: Limits,
        ctx: &ExecutionContext,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<(Self, MeasuredInference), IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::consume_measured(bytes, expected, limits, ctx)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_measured_protocol_requires_exact_original_fit_prior_and_sampler() {
        let fit = FitOptions::default();
        assert!(fit_scope(&fit).is_ok());
        assert!(fit_scope(&FitOptions { max_iterations: fit.max_iterations - 1, ..fit }).is_err());
        assert!(fit_scope(&FitOptions { tolerance: fit.tolerance * 2.0, ..fit }).is_err());
        assert!(
            fit_scope(&FitOptions { refuse_constraint_residual_above: Some(0.1), ..fit }).is_err()
        );
        let sampler = Options {
            chains: 4,
            warmup: 2048,
            draws: 4096,
            max_proposals: 5_000_000,
            seed: 817,
            credible_mass: 0.95,
        };
        assert!(bayesian_scope(&Prior::default(), &sampler).is_ok());
        assert!(bayesian_scope(&Prior { alpha: [2.0; 11], beta: [2.0; 11] }, &sampler).is_ok());
        let mut prior = Prior::default();
        prior.alpha[7] = 2.0;
        assert!(bayesian_scope(&prior, &sampler).is_err());
        for changed in [
            Options { chains: 3, ..sampler.clone() },
            Options { warmup: 2049, ..sampler.clone() },
            Options { draws: 4095, ..sampler.clone() },
            Options { max_proposals: 4_999_999, ..sampler.clone() },
            Options { credible_mass: 0.9, ..sampler },
        ] {
            assert!(bayesian_scope(&Prior::default(), &changed).is_err());
        }
    }
    #[test]
    fn measured_graph_label_bound_counts_utf8_bytes_and_does_not_refuse_the_fit() {
        assert!(label_scope(&["x".repeat(256), "é".repeat(128)]));
        assert!(!label_scope(&["x".repeat(257)]));
        assert!(!label_scope(&["é".repeat(129)]));
        let mut graph = antecedent_estimate::nested_markov_binary::AdmgDeclaration::selected();
        graph.variables[0] = "x".repeat(257);
        let input = NestedMarkovInput { graph, regimes: vec![] };
        // A longer label is outside the measured protocol, not a refusal: what refuses this
        // input is the pilot's own regime check, never the label.
        let error = NestedFisherArtifact::build_measured_kernel(
            &input,
            &FitOptions::default(),
            0.95,
            &ExecutionContext::for_tests(0),
        )
        .unwrap_err();
        assert!(
            !error
                .to_string()
                .contains(antecedent_core::reason_details::nested_markov::MEASURED_SCOPE)
        );
    }
    #[test]
    fn not_measured_nested_settings_no_longer_gate_so_invalid_data_is_what_refuses() {
        let input = NestedMarkovInput {
            graph: antecedent_estimate::nested_markov_binary::AdmgDeclaration::selected(),
            regimes: vec![],
        };
        let ctx = ExecutionContext::for_tests(0);
        let err =
            NestedFisherArtifact::build_measured_kernel(&input, &FitOptions::default(), 0.9, &ctx)
                .unwrap_err();
        // A level no record measured is not a scope refusal: the empty regimes are, at the
        // pilot's own input validation.
        assert_pilot_regime_refusal(&err);
        let err = Artifact::build_measured_kernel(
            &input,
            &FitOptions::default(),
            Prior { alpha: [3.0; 11], beta: [3.0; 11] },
            Options {
                chains: 4,
                warmup: 2048,
                draws: 4096,
                max_proposals: 5_000_000,
                seed: 0,
                credible_mass: 0.95,
            },
            &ctx,
        )
        .unwrap_err();
        assert_pilot_regime_refusal(&err);
    }
    fn assert_pilot_regime_refusal(err: &IoError) {
        match err {
            IoError::Refused { code, message } => {
                assert_eq!(*code, antecedent_core::reason_code!("route_not_supported"), "{err}");
                assert!(
                    message.contains(
                        antecedent_core::reason_details::nested_markov::OUTSIDE_BINARY_SCOPE
                    ),
                    "{err}"
                );
                assert!(
                    message.contains("the pilot needs exactly the observational regime"),
                    "{err}"
                );
            }
            other => panic!("expected the pilot's input refusal, got {other:?}"),
        }
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn nested_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        let ctx = antecedent_core::ExecutionContext::for_tests(0);
        support::assert_binds(
            Artifact::consume_measured(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                Limits::default(),
                &ctx,
            ),
            Artifact::consume_measured_expecting(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                Limits::default(),
                &ctx,
                &support::matching(),
            ),
            Artifact::consume_measured_expecting(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                Limits::default(),
                &ctx,
                &support::other(),
            ),
        );
        support::assert_binds(
            NestedFisherArtifact::consume_measured(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                NestedMarkovConsumeLimits::default(),
                &ctx,
            ),
            NestedFisherArtifact::consume_measured_expecting(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                NestedMarkovConsumeLimits::default(),
                &ctx,
                &support::matching(),
            ),
            NestedFisherArtifact::consume_measured_expecting(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                NestedMarkovConsumeLimits::default(),
                &ctx,
                &support::other(),
            ),
        );
    }
}
