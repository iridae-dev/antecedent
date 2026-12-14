//! Build a declared law from quantities and pass it to the compiled consumers.
//!
//! SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::{CanonicalWriter, ExecutionContext, SemanticDigest};
use antecedent_design::decision_artifact::DecisionContractArtifact;
use antecedent_design::decision_eval::Verdict;
use antecedent_design::law_carriage::{DrawPlan, artifact_of_law, law_of_artifact};
use antecedent_design::law_demand::NamedLaw;
use antecedent_design::law_vocabulary::declare_law;
use antecedent_io::distribution_artifact::DistributionArtifact;
use antecedent_io_core::distribution_artifact::DistributionIdentity;
use antecedent_io_core::quantity_wire::ScientificQuantityWire;
use antecedent_stats::result_law::{
    Basis, DeclaredLaw, GaussianLaw, LawEvidence, LawSet, NormalityBasis, OperationOrigin, Reading,
    ResultLaw, StateIndexedLaw, Subject,
};
use antecedent_validate::conformal_interval::ConformalMethod;
use antecedent_validate::predictive_assessment::{
    ObservationKey, PredictiveAssessmentSpec, PredictiveTarget, PredictorLaws,
};
use serde::Deserialize;
use serde_json::{Value, json};

use super::claim_decision_programs::compile_declared_law_decision;
use super::conformal_interval::{ConformalIntervalSpec, IntervalAnnotations};
use super::law_plan::RollForwardDeclaration;
use super::nowcast::{ReconciliationDeclaration, reconcile_law};
use super::predictive_assessment::{
    DependenceDeclaration, FitDeclaration, ForecastLaw, Horizon, LawSource, Outcome,
    PreparedPredictiveAssessment, RealizedObservations, ScoreKind, ValidationDesign,
};

/// A Gaussian law and the quantities of its columns.
#[derive(Deserialize)]
struct GaussianWire {
    mean: Vec<f64>,
    covariance: Vec<f64>,
    quantities: Vec<ScientificQuantityWire>,
    reading: String,
    subject: String,
    basis: String,
}

fn build(wire: &GaussianWire) -> Result<DeclaredLaw, String> {
    let names = wire
        .quantities
        .iter()
        .cloned()
        .map(TryInto::try_into)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("{error:?}"))?;
    let gaussian =
        GaussianLaw::new(wire.mean.clone(), &wire.covariance, NormalityBasis::DeclaredModelLaw)
            .map_err(|error| error.to_string())?;
    let reading = match wire.reading.as_str() {
        "observational" => Reading::Observational,
        "interventional" => Reading::Interventional,
        other => return Err(format!("unknown reading `{other}`")),
    };
    let subject = match wire.subject.as_str() {
        "outcome" => Subject::Outcome,
        "functional" => Subject::Functional,
        "parameter" => Subject::Parameter,
        "disturbance" => Subject::Disturbance,
        other => return Err(format!("unknown subject `{other}`")),
    };
    let basis = match wire.basis.as_str() {
        "predictive" => Basis::Predictive,
        "posterior" => Basis::Posterior,
        "sampling" => Basis::Sampling,
        other => return Err(format!("unknown basis `{other}`")),
    };
    let declared = declare_law(
        ResultLaw::Gaussian(gaussian),
        &names,
        reading,
        subject,
        basis,
        LawEvidence::undeclared(),
    )
    .map_err(|error| error.to_string())?;
    DeclaredLaw::new(
        declared.law().clone(),
        declared.declaration().clone(),
        OperationOrigin::ModelBacked,
    )
    .map_err(|error| error.to_string())
}

fn summary(law: &DeclaredLaw) -> Value {
    let declaration = law.declaration();
    json!({
        "reading": declaration.reading().kind().name(),
        "subject": declaration.subject().name(),
        "basis": declaration.basis().name(),
        "dimension": law.law().dimension(),
        "operations": law.operations().iter().map(antecedent_stats::result_law::Operation::name).collect::<Vec<_>>(),
        "obligations": declaration.obligations().len(),
        "evidence_declared": declaration.evidence().is_declared(),
        "identity": law.identity().to_hex(),
    })
}

/// The declaration of a Gaussian law on the given quantities.
///
/// # Errors
/// The wire declaration is malformed or its quantities and Gaussian parameters are incompatible.
pub fn describe_gaussian(wire_json: &str) -> Result<Value, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    Ok(summary(&build(&wire)?))
}

/// Sample the law into a distribution artifact. The identity is what a consumer retains.
///
/// # Errors
/// An invalid law, an inadmissible draw plan, or an artifact encoding failure.
pub fn store_gaussian(
    wire_json: &str,
    draws: usize,
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<(Vec<u8>, DistributionIdentity), String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let law = build(&wire)?;
    let names = wire
        .quantities
        .iter()
        .cloned()
        .map(TryInto::try_into)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("{error:?}"))?;
    let stored = artifact_of_law(&law, &names, DrawPlan { draws, seed }, ctx)
        .map_err(|error| error.to_string())?;
    let identity = stored.artifact.metadata().identity.clone();
    let bytes = stored.artifact.to_bytes("declared-law").map_err(|error| error.to_string())?;
    Ok((bytes, identity))
}

/// Load a distribution under both its retained bytes and its scientific identity.
///
/// # Errors
/// Refuses a different artifact before the checks in [`load_distribution`].
pub fn load_distribution_expecting(
    bytes: &[u8],
    identity: &DistributionIdentity,
    ctx: &ExecutionContext,
    retained: &antecedent_io_core::RetainedArtifactIdentity,
) -> Result<Value, String> {
    antecedent_io_core::bind_retained_artifact(bytes, retained)
        .map_err(|error| error.to_string())?;
    load_distribution(bytes, identity, ctx)
}

/// The declared law of a stored distribution.
///
/// # Errors
/// Invalid artifact bytes, a mismatched identity, or a law the artifact cannot reconstruct.
pub fn load_distribution(
    bytes: &[u8],
    identity: &DistributionIdentity,
    ctx: &ExecutionContext,
) -> Result<Value, String> {
    let artifact = DistributionArtifact::from_bytes_in(bytes, identity, ctx)
        .map_err(|error| error.to_string())?;
    let law = law_of_artifact(&artifact).map_err(|error| error.to_string())?;
    Ok(summary(&law))
}

/// Reconcile the law over a declared aggregation structure.
///
/// # Errors
/// An invalid law or reconciliation declaration, or a refusal from the reconciliation program.
pub fn reconcile_gaussian(
    wire_json: &str,
    plan: &ReconciliationDeclaration,
    ctx: &ExecutionContext,
) -> Result<super::nowcast::Reconciliation, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let law = build(&wire)?;
    let names =
        wire.quantities.iter().map(|quantity| quantity.variable_id.clone()).collect::<Vec<_>>();
    reconcile_law(law.law(), law.declaration(), &names, plan, ctx)
        .map_err(|error| error.to_string())
}

/// Decide a contract on the law.
///
/// # Errors
/// An invalid law or decision contract, or a refusal from the decision program.
pub fn decide_gaussian(
    wire_json: &str,
    contract: &[u8],
    contract_identity: &str,
    draws: usize,
    seed: u64,
    ctx: &ExecutionContext,
) -> Result<Value, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let law = build(&wire)?;
    let names = wire
        .quantities
        .iter()
        .cloned()
        .map(TryInto::try_into)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("{error:?}"))?;
    let artifact = DecisionContractArtifact::from_bytes_within(contract, contract_identity, ctx)
        .map_err(|error| error.to_string())?;
    let compiled = compile_declared_law_decision(
        artifact.contract().clone(),
        vec![NamedLaw { law, names }],
        DrawPlan { draws, seed },
        ctx,
    )
    .map_err(|error| error.to_string())?;
    let result = compiled.execute(ctx).map_err(|error| error.to_string())?;
    let verdict = match &result.verdict {
        Verdict::UniquelyOptimal(action) => action.clone(),
        Verdict::Indistinguishable(actions) => actions.join(","),
        Verdict::NoAdmissibleAction => "none".to_owned(),
    };
    Ok(json!({
        "verdict": verdict,
        "unit": result.measurement().unit(),
    }))
}

/// A split conformal interval of the law, calibrated on `outcomes`.
///
/// # Errors
/// Invalid inputs or a refusal from the conformal interval procedure.
pub fn conformal_gaussian(
    wire_json: &str,
    outcomes: &[f64],
    alpha: f64,
    ctx: &ExecutionContext,
) -> Result<Value, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let law = build(&wire)?;
    let n = outcomes.len();
    let spec = ConformalIntervalSpec {
        target: PredictiveTarget::new(
            &wire.quantities[0].variable_id,
            Horizon::Contemporaneous,
            &wire.quantities[0].population_id,
            &wire.quantities[0].units,
        ),
        calibration: vec![law.clone(); n],
        calibration_keys: (0..n)
            .map(|i| {
                ObservationKey::from_bytes(
                    CanonicalWriter::new("antecedent.declared_law.calibration")
                        .word(i as u64)
                        .finish(),
                )
            })
            .collect(),
        outcomes: outcomes.to_vec(),
        fit: FitDeclaration::NotFitted,
        test: vec![law],
        method: ConformalMethod::Split,
        alpha,
    };
    let prepared = super::conformal_interval::PreparedConformalInterval::calibrate(
        &spec,
        &IntervalAnnotations::default(),
        ctx,
    )
    .map_err(|error| error.to_string())?;
    let interval = prepared.report().outcome.intervals.first().ok_or("no interval")?;
    Ok(json!({
        "lower": interval.lower,
        "upper": interval.upper,
        "width": prepared.report().outcome.width,
    }))
}

/// Score the law on `outcomes` through the assessment program.
///
/// # Errors
/// Invalid law or observations, an unavailable score, or an assessment refusal.
pub fn assess_gaussian(
    wire_json: &str,
    outcomes: &[f64],
    ctx: &ExecutionContext,
) -> Result<Value, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let mean = *wire.mean.first().ok_or("a score needs one coordinate")?;
    let variance = *wire.covariance.first().ok_or("a score needs one coordinate")?;
    let sd = variance.sqrt();
    let target = PredictiveTarget::new(
        &wire.quantities[0].variable_id,
        Horizon::Contemporaneous,
        &wire.quantities[0].population_id,
        &wire.quantities[0].units,
    );
    let mut spec = PredictiveAssessmentSpec::new(
        RealizedObservations {
            target: target.clone(),
            ids: (0..outcomes.len())
                .map(|i| {
                    ObservationKey::from_bytes(
                        CanonicalWriter::new("antecedent.declared_law.assessment")
                            .word(i as u64)
                            .finish(),
                    )
                })
                .collect(),
            outcomes: outcomes.iter().copied().map(Outcome::Real).collect(),
        },
        vec![PredictorLaws {
            name: "declared".to_owned(),
            source: LawSource::Native { model: "declared".to_owned() },
            target,
            laws: vec![ForecastLaw::gaussian(mean, sd); outcomes.len()],
            fit: FitDeclaration::NotFitted,
        }],
        ValidationDesign::HeldOutSplit,
        vec![ScoreKind::Crps],
    );
    spec.dependence = Some(DependenceDeclaration::Iid);
    let assessed =
        PreparedPredictiveAssessment::assess(&spec, ctx).map_err(|error| error.to_string())?;
    let score = assessed
        .report()
        .predictors
        .first()
        .and_then(|predictor| predictor.scores.first())
        .map(|score| score.mean)
        .ok_or("the assessment published no score")?;
    Ok(json!({ "score": score, "cases": outcomes.len() }))
}

/// A set of two copies of the law, the set form as a result.
///
/// # Errors
/// An invalid law declaration or a refusal constructing the set.
pub fn gaussian_set(wire_json: &str) -> Result<Value, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let law = build(&wire)?;
    let class = SemanticDigest::from_bytes(
        CanonicalWriter::new("antecedent.declared_law.set").text("class").finish(),
    );
    let members = vec![
        (
            SemanticDigest::from_bytes(
                CanonicalWriter::new("antecedent.declared_law.member").text("a").finish(),
            ),
            law.clone(),
        ),
        (
            SemanticDigest::from_bytes(
                CanonicalWriter::new("antecedent.declared_law.member").text("b").finish(),
            ),
            law,
        ),
    ];
    let set = LawSet::new(class, members).map_err(|error| error.to_string())?;
    Ok(json!({ "kind": "set", "members": set.members().len() }))
}

/// The state-indexed family of a one-step linear rollout with no initial state.
///
/// # Errors
/// An invalid law declaration or a refusal constructing the rollout family.
pub fn gaussian_state_family(wire_json: &str, ctx: &ExecutionContext) -> Result<Value, String> {
    let wire: GaussianWire = serde_json::from_str(wire_json).map_err(|error| error.to_string())?;
    let law = build(&wire)?;
    let n = law.law().dimension();
    let mut transition = vec![0.0; n * n];
    let mut innovation = vec![0.0; n * n];
    for i in 0..n {
        transition[i * n + i] = 1.0;
        innovation[i * n + i] = 1.0;
    }
    let declaration = RollForwardDeclaration {
        state_columns: wire
            .quantities
            .iter()
            .map(|quantity| quantity.variable_id.clone())
            .collect(),
        steps: 1,
        transition,
        innovation_covariance: innovation,
        schedule: None,
    };
    let family: StateIndexedLaw =
        declaration.without_initial_state(&law, ctx).map_err(|error| error.to_string())?;
    let at = family.at(&law).map_err(|error| error.to_string())?;
    Ok(json!({ "kind": "state_indexed", "dimension": at.law().dimension() }))
}

/// Canonical encoding helper so the wire type is named for callers that already hold one.
///
/// # Errors
/// The distribution identity cannot be serialized as JSON.
pub fn identity_json(identity: &DistributionIdentity) -> Result<String, String> {
    serde_json::to_string(identity).map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use antecedent_io_core::RetainedArtifactIdentity;

    #[test]
    fn retained_distribution_requires_both_bytes_and_meaning() {
        let ctx = ExecutionContext::for_tests(1);
        let wire = json!({
            "mean":[0.0], "covariance":[1.0], "reading":"observational",
            "subject":"outcome", "basis":"predictive",
            "quantities":[{"version":1,"variable_id":"schema:y","variable_name":"y",
                "role":"outcome","units":"units","population_id":"target",
                "regime_id":"observational","horizon":0,"functional_id":"outcome",
                "conditioning":[],"transform_id":"identity"}]
        })
        .to_string();
        let (bytes, mut identity) = store_gaussian(&wire, 32, 7, &ctx).unwrap();
        let (other, other_identity) = store_gaussian(&wire, 32, 8, &ctx).unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        load_distribution_expecting(&bytes, &identity, &ctx, &retained).unwrap();
        let error =
            load_distribution_expecting(&other, &other_identity, &ctx, &retained).unwrap_err();
        assert!(error.contains(antecedent_io_core::retained_artifact::RETAINED_ARTIFACT_REFUSAL));
        identity.snapshot_id.push_str("-other");
        assert!(load_distribution_expecting(&bytes, &identity, &ctx, &retained).is_err());
    }
}
