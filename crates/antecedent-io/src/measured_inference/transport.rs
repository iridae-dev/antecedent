//! Checked runtime facts of the frozen Gaussian validation protocol.
//! Gaussian/IID model correctness remains a declaration, not a deduction from rows.
use crate::IoError;
use crate::joint_bayesian_transport_artifact::{
    GaussianPriorWire, JointSourceWire, JointTargetWire, PriorProvenanceWire,
};
use crate::model_codes::{
    GraphClassCode, SourceDependenceCode, SourceSharingCode, VaryingBlockCode,
};

const PROTOCOL_LEVEL_BITS: u64 = 0.95f64.to_bits();
const PROTOCOL_MIN_DRAWS: usize = 4096;
const PROTOCOL_PRIOR_VARIANCE_BITS: u64 = 1000.0f64.to_bits();
const PROTOCOL_CONFLICT_BITS: u64 = 3.0f64.to_bits();

pub(crate) struct Model<'a> {
    pub(crate) graph: GraphClassCode,
    pub(crate) features: &'a [u32],
    pub(crate) varying: VaryingBlockCode,
    pub(crate) sharing: SourceSharingCode,
    pub(crate) dependence: SourceDependenceCode,
    pub(crate) invariant: &'a GaussianPriorWire,
    pub(crate) varying_prior: &'a GaussianPriorWire,
    pub(crate) unsupported: f64,
    pub(crate) conflict: f64,
    pub(crate) degree: Option<usize>,
}
fn prior_matches(prior: &GaussianPriorWire, width: usize) -> bool {
    prior.provenance == PriorProvenanceWire::Declared
        && prior.mean.len() == width
        && prior.mean.iter().all(|v| v.to_bits() == 0.0f64.to_bits())
        && prior.covariance.len() == width * width
        && prior.covariance.iter().enumerate().all(|(i, v)| {
            v.to_bits()
                == if i / width == i % width {
                    PROTOCOL_PRIOR_VARIANCE_BITS
                } else {
                    0.0f64.to_bits()
                }
        })
}
/// The validated scope of a measured transport interval. A configuration outside the frozen
/// validation protocol is not refused: the scope records `measured_protocol: false` with the
/// reason, and [`tag_outside`] gives its basis a construction no coverage record measured, so
/// calibration reports `not_measured`. Calibration annotates the interval and never gates it.
#[allow(
    clippy::unnecessary_wraps,
    reason = "callers propagate the shared artifact error type with `?`"
)]
pub(crate) fn protocol(
    model: &Model<'_>,
    sources: &[JointSourceWire],
    target: &JointTargetWire,
    draws: usize,
    level: f64,
) -> Result<serde_json::Value, IoError> {
    match protocol_checked(model, sources, target, draws, level) {
        Err(message) => Ok(serde_json::json!({
            "measured_protocol": false,
            "outside_measured_protocol": message,
            "evidence_interpretation": "outside the frozen validation protocol: reported without a coverage claim",
            "declared_model_assumptions": ["correct invariant Gaussian effect model","independent disjoint source samples","known residual variances"],
            "sampling_assumptions_authenticated_from_rows": false,
            "source_rows": sources.iter().map(|s| s.outcome.len()).collect::<Vec<_>>(),
            "posterior_draws": draws, "level": level, "reported_scalar": "target_effect"
        })),
        Ok(scope) => Ok(scope),
    }
}

/// Give a basis a construction no record measured when its scope is outside the protocol.
pub(crate) fn tag_outside(
    scope: &serde_json::Value,
    mut basis: antecedent_core::CalibrationBasis,
) -> antecedent_core::CalibrationBasis {
    if scope.get("measured_protocol") == Some(&serde_json::Value::Bool(false)) {
        basis.estimator = format!("{}+outside_measured_protocol", basis.estimator).into();
    }
    basis
}

fn protocol_checked(
    model: &Model<'_>,
    sources: &[JointSourceWire],
    target: &JointTargetWire,
    draws: usize,
    level: f64,
) -> Result<serde_json::Value, &'static str> {
    if level.to_bits() != PROTOCOL_LEVEL_BITS
        || draws < PROTOCOL_MIN_DRAWS
        || model.graph != GraphClassCode::FixedDag
        || model.features != [1]
        || model.dependence != SourceDependenceCode::IndependentSamples
        || model.unsupported.to_bits() != 0.0f64.to_bits()
        || model.conflict.to_bits() != PROTOCOL_CONFLICT_BITS
        || sources.is_empty()
        || sources.len() > 2
        || model.degree.is_some_and(|d| d != 2)
    {
        return Err(
            "nominal level, posterior draws, model, dependence or source count differs from the frozen validation protocol",
        );
    }
    let varying_covariates = match model.varying {
        VaryingBlockCode::Intercept => false,
        VaryingBlockCode::InterceptAndCovariates => true,
    };
    let sharing = model.sharing;
    if !((sources.len() == 1
        && !varying_covariates
        && sharing == SourceSharingCode::IndependentVaryingBlocks)
        || (sources.len() == 2
            && !varying_covariates
            && matches!(
                sharing,
                SourceSharingCode::IndependentVaryingBlocks | SourceSharingCode::SharedVaryingBlock
            ))
        || (sources.len() == 2
            && varying_covariates
            && sharing == SourceSharingCode::IndependentVaryingBlocks))
    {
        return Err("varying-block/sharing configuration is not measured");
    }
    let (q, r) = match (model.degree, varying_covariates) {
        (None, false) => (3, 1),
        (None, true) => (2, 2),
        (Some(2), false) => (5, 1),
        (Some(2), true) => (3, 3),
        _ => return Err("basis is not measured"),
    };
    if !prior_matches(model.invariant, q) || !prior_matches(model.varying_prior, r) {
        return Err(
            "only zero-mean declared isotropic Gaussian priors with variance 1000 were measured; prior banks are not activated",
        );
    }
    let n = sources[0].outcome.len();
    if !(150..=600).contains(&n)
        || sources.iter().enumerate().any(|(i, s)| {
            s.outcome.len() != n
                || s.covariates.len() != 1
                || s.covariates[0].len() != n
                || s.covariates[0].iter().any(|x| !x.is_finite() || !(-1.0..=1.0).contains(x))
                || s.noise_variance.to_bits()
                    != if i == 0 { 1.0f64.to_bits() } else { 2.25f64.to_bits() }
        })
    {
        return Err(
            "balanced per-source sample sizes, known variances or covariate bounds differ from the frozen protocol",
        );
    }
    let target_design = [-0.25f64, 0.25, 0.25, 0.55];
    if target.rows != 4
        || target.covariates.len() != 1
        || target.covariates[0].len() != 4
        || target.covariates[0].iter().zip(target_design).any(|(a, b)| a.to_bits() != b.to_bits())
    {
        return Err("target covariate design differs from the measured fixed target");
    }
    Ok(serde_json::json!({
        "validation_design":if model.degree.is_some(){"known_quadratic_gaussian_invariant_effect_fixed_target"}else{"known_gaussian_invariant_effect_fixed_target"},
        "evidence_interpretation":"finite fixed-parameter validation grid; no universal prior or arbitrary-model coverage claim",
        "declared_model_assumptions":["correct invariant Gaussian effect model","independent disjoint source samples","known residual variances"],
        "sampling_assumptions_authenticated_from_rows":false,
        "validation_design_source_covariates":"uniform(-1,1)","checked_source_covariate_bounds":[-1.0,1.0],
        "validation_design_treatment_probabilities":if sources.len()==1{vec![0.5]}else{vec![0.5,0.35]},
        "validation_design_invariant_effect_coefficients":if model.degree.is_some(){vec![2.0,0.4,0.2]}else{vec![2.0,0.4]},
        "source_rows":sources.iter().map(|s|s.outcome.len()).collect::<Vec<_>>(),
        "source_ids":sources.iter().map(|s|&s.id).collect::<Vec<_>>(),"source_noise_variances":sources.iter().map(|s|s.noise_variance).collect::<Vec<_>>(),
        "target_covariates":target.covariates,"features":model.features,"basis_degree":model.degree,
        "varying":model.varying.as_str(),"sharing":model.sharing.as_str(),"prior_mean":0.0,"prior_variance":f64::from_bits(PROTOCOL_PRIOR_VARIANCE_BITS),"prior_provenance":"declared",
        "measured_protocol":true,
        "posterior_draws":draws,"posterior_draws_min":PROTOCOL_MIN_DRAWS,"level":level,"reported_scalar":"target_effect"
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::joint_bayesian_transport_artifact::DataIdentityWire;
    use crate::model_codes::{
        GraphClassCode, SourceDependenceCode, SourceSharingCode, VaryingBlockCode,
    };

    fn prior(width: usize) -> GaussianPriorWire {
        GaussianPriorWire {
            mean: vec![0.0; width],
            covariance: (0..width * width)
                .map(|i| if i / width == i % width { 1000.0 } else { 0.0 })
                .collect(),
            provenance: PriorProvenanceWire::Declared,
        }
    }
    fn inputs() -> (Vec<JointSourceWire>, JointTargetWire) {
        let identity = DataIdentityWire { snapshot_digest: "source".into(), datum_ids: vec![] };
        let sources = vec![JointSourceWire {
            id: "s0".into(),
            identity: identity.clone(),
            treatment: vec![true; 150],
            outcome: vec![0.0; 150],
            covariates: vec![vec![0.0; 150]],
            noise_variance: 1.0,
        }];
        let target =
            JointTargetWire { identity, rows: 4, covariates: vec![vec![-0.25, 0.25, 0.25, 0.55]] };
        (sources, target)
    }
    #[test]
    fn frozen_protocol_checks_actual_inputs_and_labels_assumptions_honestly() {
        let invariant = prior(3);
        let varying_prior = prior(1);
        let mut model = Model {
            graph: GraphClassCode::FixedDag,
            features: &[1],
            varying: VaryingBlockCode::Intercept,
            sharing: SourceSharingCode::IndependentVaryingBlocks,
            dependence: SourceDependenceCode::IndependentSamples,
            invariant: &invariant,
            varying_prior: &varying_prior,
            unsupported: 0.0,
            conflict: 3.0,
            degree: None,
        };
        let (mut sources, mut target) = inputs();
        let report = protocol(&model, &sources, &target, 4096, 0.95).unwrap();
        assert_eq!(report["sampling_assumptions_authenticated_from_rows"], false);
        assert_eq!(report["varying"], "intercept");
        assert_eq!(report["sharing"], "independent_varying_blocks");
        assert_eq!(report["measured_protocol"], true);
        // A configuration outside the frozen protocol is reported, not refused: the scope
        // records `measured_protocol: false` with the reason.
        let outside = |report: serde_json::Value| {
            assert_eq!(report["measured_protocol"], false, "{report}");
            assert!(report["outside_measured_protocol"].as_str().is_some(), "{report}");
        };
        outside(protocol(&model, &sources, &target, 4095, 0.95).unwrap());
        outside(protocol(&model, &sources, &target, 4096, 0.90).unwrap());
        sources[0].noise_variance = 1.1;
        outside(protocol(&model, &sources, &target, 4096, 0.95).unwrap());
        sources[0].noise_variance = 1.0;
        sources[0].covariates[0][0] = 1.1;
        outside(protocol(&model, &sources, &target, 4096, 0.95).unwrap());
        sources[0].covariates[0][0] = 0.0;
        target.covariates[0][0] = -0.20;
        outside(protocol(&model, &sources, &target, 4096, 0.95).unwrap());
        target.covariates[0][0] = -0.25;
        model.degree = Some(3);
        outside(protocol(&model, &sources, &target, 4096, 0.95).unwrap());
        model.degree = None;
        let bank = GaussianPriorWire {
            provenance: PriorProvenanceWire::Bank { bank_id: "bank".into(), consumed: vec![] },
            ..prior(3)
        };
        model.invariant = &bank;
        outside(protocol(&model, &sources, &target, 4096, 0.95).unwrap());
        model.invariant = &invariant;
        sources[0].outcome.truncate(149);
        outside(protocol(&model, &sources, &target, 4096, 0.95).unwrap());
    }
}

#[cfg(test)]
#[allow(deprecated)]
mod native_lifecycle_tests {
    use antecedent_core::{ExecutionContext, VariableId};
    use antecedent_estimate::joint_bayesian_transport::*;
    use antecedent_estimate::learned_joint_transport::{
        LearnedJointModel, fit_learned_joint_transport,
    };
    use antecedent_identify::{
        PopulationFactor, TransportCertificate, TransportFormula, TransportIdentification,
    };
    use std::sync::Arc;

    #[test]
    #[allow(
        clippy::cast_precision_loss,
        clippy::too_many_lines,
        reason = "bounded paired native execution and adversarial replay fixture"
    )]
    fn every_measured_transport_variant_matches_original_execution_basis_bit_for_bit() {
        let proof = TransportIdentification::Transportable {
            formula: TransportFormula::Standardize {
                over: Arc::from([VariableId::from_raw(1)]),
                source_response: PopulationFactor {
                    population: Arc::from("source"),
                    regime: None,
                    variables: Arc::from([VariableId::from_raw(100)]),
                    conditioned_on: Arc::from([VariableId::from_raw(1)]),
                    interventions: Arc::from([VariableId::from_raw(101)]),
                },
                target_law: PopulationFactor {
                    population: Arc::from("target"),
                    regime: None,
                    variables: Arc::from([VariableId::from_raw(1)]),
                    conditioned_on: Arc::from([]),
                    interventions: Arc::from([]),
                },
            },
            certificate: TransportCertificate {
                rule: Arc::from("transport.sid.standardize"),
                selection_targets: Arc::from([VariableId::from_raw(1)]),
                premises: Arc::from([Arc::from("standardizers are pre-treatment")]),
            },
        };
        let target = TargetData {
            identity: DataIdentity {
                snapshot_digest: "target".into(),
                datum_ids: (0..4).map(|i| format!("t{i}")).collect(),
            },
            rows: 4,
            covariates: vec![vec![-0.25, 0.25, 0.25, 0.55]],
        };
        let options = JointTransportOptions { draws: 4096, seed: 701 };
        let ctx = ExecutionContext::for_tests(19);
        for (count, varying, sharing) in [
            (1, VaryingBlock::Intercept, SourceSharing::IndependentVaryingBlocks),
            (2, VaryingBlock::Intercept, SourceSharing::IndependentVaryingBlocks),
            (2, VaryingBlock::Intercept, SourceSharing::SharedVaryingBlock),
            (2, VaryingBlock::InterceptAndCovariates, SourceSharing::IndependentVaryingBlocks),
        ] {
            let sources: Vec<_> = (0..count)
                .map(|b| {
                    let x: Vec<_> = (0..150)
                        .map(|i| (f64::from(i) * 0.71 + f64::from(b) * 0.2).sin())
                        .collect();
                    let a: Vec<_> = (0..150).map(|i| i % 3 != 0).collect();
                    let y: Vec<_> = x
                        .iter()
                        .zip(&a)
                        .enumerate()
                        .map(|(i, (x, a))| {
                            0.4 + 0.7 * f64::from(b)
                                + 0.5 * x
                                + if *a { 2.0 + 0.4 * x } else { 0.0 }
                                + 0.1 * (i as f64 * 1.37).cos()
                        })
                        .collect();
                    SourceData {
                        id: format!("s{b}"),
                        identity: DataIdentity {
                            snapshot_digest: format!("s{b}"),
                            datum_ids: (0..150).map(|i| format!("s{b}-{i}")).collect(),
                        },
                        treatment: a,
                        outcome: y,
                        covariates: vec![x],
                        noise_variance: if b == 0 { 1.0 } else { 2.25 },
                    }
                })
                .collect();
            let varying_cov = varying == VaryingBlock::InterceptAndCovariates;
            let model = JointTransportModel {
                graph: TransportGraphClass::FixedDag,
                features: vec![1],
                varying,
                sharing,
                dependence: SourceDependence::IndependentSamples,
                priors: JointPriors {
                    invariant: GaussianPrior::isotropic(
                        if varying_cov { 2 } else { 3 },
                        0.0,
                        1000.0,
                        PriorProvenance::Declared,
                    ),
                    varying: GaussianPrior::isotropic(
                        if varying_cov { 2 } else { 1 },
                        0.0,
                        1000.0,
                        PriorProvenance::Declared,
                    ),
                },
                max_unsupported_mass: 0.0,
                conflict_z_threshold: 3.0,
            };
            let joint = fit_joint_bayesian_transport(
                &proof,
                &model,
                &sources,
                Some(&target),
                &options,
                &ctx,
            )
            .unwrap();
            assert_eq!(
                joint.target_calibration_basis(0.95).unwrap().estimator.as_ref(),
                "joint_bayesian_transport"
            );
            let basis = joint.target_calibration_basis(0.95).unwrap();
            let slot = crate::calibration::calibration_slot(&super::super::basis_wire(&basis));
            let (plain_wire, plain_fit) =
                crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::build(
                    &proof, &model, &sources, &target, options, &ctx,
                )
                .unwrap();
            assert_eq!(plain_fit.target_effect_mean.to_bits(), joint.target_effect_mean.to_bits());
            assert_eq!(plain_fit.draws.values, joint.draws.values);
            let bytes = plain_wire.export().unwrap();
            assert_eq!(
                crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::decode(&bytes)
                    .unwrap()
                    .export()
                    .unwrap(),
                bytes
            );
            let result =
                crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::build_measured_kernel(
                    &proof, &model, &sources, &target, options, 0.95, &ctx,
                );
            match result {
                Ok((wire, _, measured)) => {
                    // Calibration annotates: the interval is reported with the slot the resolver gave.
                    assert_eq!(measured.report().scalars[0].calibration.status, slot.status);
                    assert!(
                        measured.report().scalars[0].lower <= measured.report().scalars[0].upper
                    );
                    assert_eq!(wire.export().unwrap(), measured.source_artifact());
                    assert_eq!(
                        measured.report().scalars[0].point.to_bits(),
                        joint.target_effect_mean.to_bits()
                    );
                    let (_,_,loaded)=crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::consume_measured(measured.export(),measured.expectation(),crate::joint_bayesian_transport_artifact::JointBayesianConsumeLimits::default(),&ctx).unwrap();
                    assert_eq!(loaded.export(), measured.export());
                    // Canonical harness identities keep the exact pre-change evidence key.
                    assert_eq!(
                        joint.target_calibration_basis(0.95).unwrap().posterior.as_ref(),
                        format!(
                            "{}.{}",
                            antecedent_estimate::joint_bayesian_transport::JOINT_TRANSPORT_SAMPLER,
                            joint.model_identity
                        )
                    );
                    let mut aliases = sources.clone();
                    for (index, source) in aliases.iter_mut().enumerate() {
                        source.id = format!("renamed-population-{index}");
                    }
                    let (_, alias_fit, alias_measured) = crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::build_measured_kernel(
                &proof, &model, &aliases, &target, options, 0.95, &ctx).unwrap();
                    assert_eq!(
                        alias_fit.target_calibration_basis(0.95).unwrap(),
                        joint.target_calibration_basis(0.95).unwrap()
                    );
                    assert_eq!(alias_fit.draws.values, joint.draws.values);
                    assert_ne!(alias_fit.model_identity, joint.model_identity);
                    assert_ne!(alias_measured.source_artifact(), measured.source_artifact());
                    assert_ne!(alias_measured.expectation(), measured.expectation());
                    let alias_loaded = crate::measured_inference::MeasuredInference::consume(
                        alias_measured.export(),
                        alias_measured.expectation(),
                        &ctx,
                    )
                    .unwrap();
                    assert_eq!(alias_loaded.export(), alias_measured.export());
                    assert!(
                        crate::measured_inference::MeasuredInference::consume(
                            alias_measured.export(),
                            measured.expectation(),
                            &ctx
                        )
                        .is_err()
                    );
                    let mut forged = crate::measured_inference::decode(
                        measured.export(),
                        measured.expectation(),
                    )
                    .unwrap();
                    forged.report.scalars[0].point += 0.1;
                    forged.report.identity.seal =
                        crate::measured_inference::report_seal(&forged.report).unwrap();
                    let forged_bytes = crate::measured_inference::container(
                        &crate::to_cbor(&forged).unwrap(),
                        &forged.report,
                    )
                    .unwrap();
                    assert!(crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::consume_measured(&forged_bytes,&forged.report.identity,crate::joint_bayesian_transport_artifact::JointBayesianConsumeLimits::default(),&ctx).is_err());

                    if count == 1 {
                        let generic = crate::measured_inference::MeasuredInference::consume(
                            measured.export(),
                            measured.expectation(),
                            &ctx,
                        )
                        .unwrap();
                        assert_eq!(generic.export(), measured.export());
                        let mut wrong_route = measured.expectation().clone();
                        wrong_route.route = "invented".into();
                        assert!(
                            crate::measured_inference::MeasuredInference::consume(
                                measured.export(),
                                &wrong_route,
                                &ctx
                            )
                            .is_err()
                        );
                        // Replacing source bytes with a valid newly produced source and
                        // resealing the entire envelope still cannot retain old scalars.
                        let mut changed_sources = sources.clone();
                        changed_sources[0].outcome[0] += 1.0;
                        let (changed_wire, _) =
                    crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::build(
                        &proof,
                        &model,
                        &changed_sources,
                        &target,
                        options,
                        &ctx,
                    )
                    .unwrap();
                        let mut swapped = crate::measured_inference::decode(
                            measured.export(),
                            measured.expectation(),
                        )
                        .unwrap();
                        swapped.source = changed_wire.export().unwrap();
                        swapped.report.identity.candidate_digest =
                            crate::identity::digest_canonical(
                                antecedent_core::IdentityDomain::Claim,
                                &swapped.source,
                            )
                            .to_hex();
                        swapped.report.identity.premises_digest = changed_wire.premises_digest;
                        swapped.report.identity.data_digest = changed_wire.data_digest;
                        swapped.report.identity.seal =
                            crate::measured_inference::report_seal(&swapped.report).unwrap();
                        let bytes = crate::measured_inference::container(
                            &crate::to_cbor(&swapped).unwrap(),
                            &swapped.report,
                        )
                        .unwrap();
                        assert!(crate::joint_bayesian_transport_artifact::JointBayesianArtifactWire::consume_measured(&bytes,&swapped.report.identity,crate::joint_bayesian_transport_artifact::JointBayesianConsumeLimits::default(),&ctx).is_err());
                    }
                }
                Err(error) => {
                    panic!("interval must be reported with its calibration status: {error:?}")
                }
            }
            let learned_model = LearnedJointModel {
                graph: model.graph,
                features: model.features,
                basis_degree: 2,
                varying,
                sharing,
                dependence: model.dependence,
                priors: JointPriors {
                    invariant: GaussianPrior::isotropic(
                        if varying_cov { 3 } else { 5 },
                        0.0,
                        1000.0,
                        PriorProvenance::Declared,
                    ),
                    varying: GaussianPrior::isotropic(
                        if varying_cov { 3 } else { 1 },
                        0.0,
                        1000.0,
                        PriorProvenance::Declared,
                    ),
                },
                max_unsupported_mass: 0.0,
                conflict_z_threshold: 3.0,
            };
            let learned = fit_learned_joint_transport(
                &proof,
                &learned_model,
                &sources,
                Some(&target),
                &options,
                &ctx,
            )
            .unwrap();
            assert_eq!(
                learned.target_calibration_basis(0.95).unwrap().estimator.as_ref(),
                "learned_joint_transport"
            );
            let basis = learned.target_calibration_basis(0.95).unwrap();
            let slot = crate::calibration::calibration_slot(&super::super::basis_wire(&basis));
            let (plain_wire, plain_fit) =
                crate::learned_joint_transport_artifact::LearnedJointArtifactWire::build_kernel(
                    &proof,
                    &learned_model,
                    &sources,
                    &target,
                    options,
                    &ctx,
                )
                .unwrap();
            assert_eq!(
                plain_fit.target_effect_mean.to_bits(),
                learned.target_effect_mean.to_bits()
            );
            assert_eq!(plain_fit.draws.values, learned.draws.values);
            let bytes = plain_wire.export().unwrap();
            assert_eq!(
                crate::learned_joint_transport_artifact::LearnedJointArtifactWire::decode(&bytes)
                    .unwrap()
                    .export()
                    .unwrap(),
                bytes
            );
            let result =
                crate::learned_joint_transport_artifact::LearnedJointArtifactWire::build_measured_kernel(
                    &proof,
                    &learned_model,
                    &sources,
                    &target,
                    options,
                    0.95,
                    &ctx,
                );
            match result {
                Ok((wire, _, measured)) => {
                    // Calibration annotates: the interval is reported with the slot the resolver gave.
                    assert_eq!(measured.report().scalars[0].calibration.status, slot.status);
                    assert!(
                        measured.report().scalars[0].lower <= measured.report().scalars[0].upper
                    );
                    assert_eq!(wire.export().unwrap(), measured.source_artifact());
                    assert_eq!(
                        measured.report().scalars[0].point.to_bits(),
                        learned.target_effect_mean.to_bits()
                    );
                    let (_,_,loaded)=crate::learned_joint_transport_artifact::LearnedJointArtifactWire::consume_measured(measured.export(),measured.expectation(),crate::learned_joint_transport_artifact::LearnedJointConsumeLimits::default(),&ctx).unwrap();
                    assert_eq!(loaded.export(), measured.export());
                    // Canonical harness identities keep the exact pre-change evidence key.
                    assert_eq!(
                        learned.target_calibration_basis(0.95).unwrap().posterior.as_ref(),
                        format!(
                            "{}.{}",
                            antecedent_estimate::learned_joint_transport::LEARNED_JOINT_SAMPLER,
                            learned.model_identity
                        )
                    );
                    let mut aliases = sources.clone();
                    for (index, source) in aliases.iter_mut().enumerate() {
                        source.id = format!("renamed-population-{index}");
                    }
                    let (_, alias_fit, alias_measured) =
                crate::learned_joint_transport_artifact::LearnedJointArtifactWire::build_measured_kernel(
                    &proof,
                    &learned_model,
                    &aliases,
                    &target,
                    options,
                    0.95,
                    &ctx,
                )
                .unwrap();
                    assert_eq!(
                        alias_fit.target_calibration_basis(0.95).unwrap(),
                        learned.target_calibration_basis(0.95).unwrap()
                    );
                    assert_eq!(alias_fit.draws.values, learned.draws.values);
                    assert_ne!(alias_fit.model_identity, learned.model_identity);
                    assert_ne!(alias_measured.source_artifact(), measured.source_artifact());
                    assert_ne!(alias_measured.expectation(), measured.expectation());
                    let alias_loaded = crate::measured_inference::MeasuredInference::consume(
                        alias_measured.export(),
                        alias_measured.expectation(),
                        &ctx,
                    )
                    .unwrap();
                    assert_eq!(alias_loaded.export(), alias_measured.export());
                    assert!(
                        crate::measured_inference::MeasuredInference::consume(
                            alias_measured.export(),
                            measured.expectation(),
                            &ctx
                        )
                        .is_err()
                    );
                    let mut forged = crate::measured_inference::decode(
                        measured.export(),
                        measured.expectation(),
                    )
                    .unwrap();
                    forged.report.scalars[0].calibration.calibration_sha = Some("0".repeat(40));
                    forged.report.identity.seal =
                        crate::measured_inference::report_seal(&forged.report).unwrap();
                    let forged_bytes = crate::measured_inference::container(
                        &crate::to_cbor(&forged).unwrap(),
                        &forged.report,
                    )
                    .unwrap();
                    assert!(crate::learned_joint_transport_artifact::LearnedJointArtifactWire::consume_measured(&forged_bytes,&forged.report.identity,crate::learned_joint_transport_artifact::LearnedJointConsumeLimits::default(),&ctx).is_err());
                }
                Err(error) => {
                    panic!("interval must be reported with its calibration status: {error:?}")
                }
            }
        }
    }
}
