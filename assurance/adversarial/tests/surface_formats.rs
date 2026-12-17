//! Evidence formats refuse what is not the artifact the consumer retained, and refuse bytes that
//! are not an artifact of their kind.
//!
//! Three rules, each stated before any artifact is read:
//!
//! * a loader that takes the identity of the artifact the consumer retained admits those bytes
//!   and refuses any other bytes with the binding refusal, before it reads them;
//! * a decoder refuses empty, garbage, truncated and kind-swapped containers with a typed
//!   error, and a valid payload under another kind is never admitted;
//! * a sealed frozen score table binds every stored value into its identity, refuses a stale
//!   expected identity, and a single flipped byte never admits a different table.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::io::Cursor;

use antecedent::analysis::longitudinal_joint_sensitivity::consume_longitudinal_joint_sensitivity;
use antecedent_core::recalc::{RetargetSupport, Stage, StageIdentities, StageIdentity};
use antecedent_core::{ExecutionContext, SemanticDigest};
use antecedent_design::composition_bundle::CompositionBundle;
use antecedent_design::decision_reliability::artifact::DecisionReliabilityArtifact;
use antecedent_design::design_ranking_artifact::DesignRankingArtifactWire;
use antecedent_design::evidence_plan_artifact::EvidencePlanArtifact;
use antecedent_design::repair_artifact::RepairReportArtifact;
use antecedent_design::rollout_artifact::RolloutArtifact;
use antecedent_estimate::{ScoreColumn, ScoreTableWire};
use antecedent_io::adaptive_inference_result_artifact::AdaptiveInferenceResultArtifact;
use antecedent_io::categorical_treatment_artifact::CategoricalTreatmentArtifact;
use antecedent_io::choice_inference_result_artifact::ChoiceInferenceResultArtifact;
use antecedent_io::cyclic_system_artifact::consume_cyclic_artifact;
use antecedent_io::effect_constancy_artifact::EffectConstancyArtifact;
use antecedent_io::external_cyclic_artifact::consume_external_cyclic_artifact;
use antecedent_io::latent_class_artifact::LatentClassArtifact;
use antecedent_io::learned_trial_wire::LearnedTrialWire;
use antecedent_io::mechanism_discrepancy_artifact::MechanismDiscrepancyArtifact;
use antecedent_io::nonlinear_mediation_artifact::NonlinearMediationArtifact;
use antecedent_io::period_refresh_artifact::{PeriodRefreshArtifactWire, PeriodRefreshSummaryWire};
use antecedent_io::predictive_assessment_artifact::PredictiveAssessmentArtifact;
use antecedent_io::sampled_counterfactual_transport_artifact::SampledCounterfactualTransportArtifactWire;
use antecedent_io::temporal_initial_state_artifact::TemporalInitialStateArtifactWire;
use antecedent_io::temporal_interval_artifact::TemporalIntervalArtifactWire;
use antecedent_io::vector_treatment_artifact::VectorTreatmentArtifact;
use antecedent_io_core::ArtifactReader;
use antecedent_io_core::artifact_codec::{
    ArtifactContainer, OutSection, container_kind, encode_container,
};
use antecedent_io_core::bridge_artifact::ScientificBridgeAny;
use antecedent_io_core::compact_export::{CompactExport, ExportLimits};
use antecedent_io_core::compiled_study::StudyInvariant;
use antecedent_io_core::cross_world_execution_artifact::CrossWorldExecutionArtifact;
use antecedent_io_core::frozen_scores_artifact::{
    FrozenScoreParts, FrozenScoreTable, FrozenScoresArtifactError,
};
use antecedent_io_core::patient_surrogate::StoredPatientSurrogate;
use antecedent_io_core::retained_artifact::{RETAINED_ARTIFACT_REFUSAL, RetainedArtifactIdentity};
use antecedent_io_core::selective_discovery_artifact::SelectiveDiscoveryArtifact;
use antecedent_io_core::staleness_artifact::StalenessBaselineWire;
use antecedent_io_core::temporal_counterfactual_artifact::TemporalCounterfactualArtifact;
use antecedent_io_core::temporal_counterfactual_general_artifact::GeneralTemporalCounterfactualArtifact;
use antecedent_io_core::transport_certificate::StructuralTransportCertificateWire;
use antecedent_io_core::transported_counterfactual_artifact::TransportedCounterfactualArtifact;

fn ctx() -> ExecutionContext {
    ExecutionContext::production_default(0)
}

fn outcome<T, E: core::fmt::Debug>(result: Result<T, E>) -> Option<String> {
    result.err().map(|error| format!("{error:?}"))
}

type Unbound = fn(&[u8]) -> Option<String>;
type Bound = fn(&[u8], &RetainedArtifactIdentity) -> Option<String>;

/// One production loader in its plain and retained-identity forms.
struct Loader {
    name: &'static str,
    unbound: Unbound,
    bound: Bound,
    /// Whether every unreadable input is an error (some decoders answer `Ok(None)` for bytes
    /// that are not their container).
    refuses_unreadable: bool,
}

macro_rules! loader {
    ($name:literal, $refuses:literal, |$b:ident| $plain:expr, |$c:ident, $r:ident| $bound:expr) => {
        Loader {
            name: $name,
            refuses_unreadable: $refuses,
            unbound: |$b| outcome($plain),
            bound: |$c, $r| outcome($bound),
        }
    };
}

fn loaders() -> Vec<Loader> {
    vec![
        loader!("scientific_bridge", true, |b| ScientificBridgeAny::from_bytes(b, None), |b, r| {
            ScientificBridgeAny::from_bytes_expecting(b, None, r)
        }),
        loader!(
            "compact_export",
            true,
            |b| CompactExport::consume(b, &ExportLimits::default(), "identity"),
            |b, r| CompactExport::consume_expecting(b, &ExportLimits::default(), "identity", r)
        ),
        loader!("compiled_study", false, |b| StudyInvariant::decode(b), |b, r| {
            StudyInvariant::decode_expecting(b, r)
        }),
        loader!(
            "cross_world_execution",
            true,
            |b| CrossWorldExecutionArtifact::from_bytes(b, None, &ctx()),
            |b, r| CrossWorldExecutionArtifact::from_bytes_expecting(b, None, &ctx(), r)
        ),
        loader!("frozen_scores", true, |b| FrozenScoreTable::from_bytes(b, None), |b, r| {
            FrozenScoreTable::from_bytes_expecting(b, None, r)
        }),
        loader!("patient_surrogate", true, |b| StoredPatientSurrogate::decode(b), |b, r| {
            StoredPatientSurrogate::decode_expecting(b, r)
        }),
        loader!(
            "selective_discovery",
            true,
            |b| SelectiveDiscoveryArtifact::from_bytes(b, None),
            |b, r| SelectiveDiscoveryArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!("staleness_baseline", true, |b| StalenessBaselineWire::consume(b), |b, r| {
            StalenessBaselineWire::consume_expecting(b, r)
        }),
        loader!(
            "temporal_counterfactual",
            true,
            |b| TemporalCounterfactualArtifact::from_bytes(b, None, &ctx()),
            |b, r| TemporalCounterfactualArtifact::from_bytes_expecting(b, None, &ctx(), r)
        ),
        loader!(
            "temporal_counterfactual_general",
            true,
            |b| GeneralTemporalCounterfactualArtifact::from_bytes(b, None, &ctx()),
            |b, r| GeneralTemporalCounterfactualArtifact::from_bytes_expecting(b, None, &ctx(), r)
        ),
        loader!(
            "transport_certificate",
            true,
            |b| StructuralTransportCertificateWire::consume(b, Default::default(), &ctx()),
            |b, r| StructuralTransportCertificateWire::consume_expecting(
                b,
                Default::default(),
                &ctx(),
                r
            )
        ),
        loader!(
            "transported_counterfactual",
            true,
            |b| TransportedCounterfactualArtifact::from_bytes(b, None),
            |b, r| TransportedCounterfactualArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!(
            "adaptive_inference_result",
            true,
            |b| AdaptiveInferenceResultArtifact::from_bytes(b, None, &ctx()),
            |b, r| AdaptiveInferenceResultArtifact::from_bytes_expecting(b, None, &ctx(), r)
        ),
        loader!(
            "categorical_treatment",
            true,
            |b| CategoricalTreatmentArtifact::from_bytes(b, None),
            |b, r| CategoricalTreatmentArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!(
            "choice_inference_result",
            true,
            |b| ChoiceInferenceResultArtifact::from_bytes(b, None, &ctx()),
            |b, r| ChoiceInferenceResultArtifact::from_bytes_expecting(b, None, &ctx(), r)
        ),
        loader!(
            "effect_constancy",
            true,
            |b| EffectConstancyArtifact::from_bytes(b, None),
            |b, r| EffectConstancyArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!("latent_class", true, |b| LatentClassArtifact::from_bytes(b, None), |b, r| {
            LatentClassArtifact::from_bytes_expecting(b, None, r)
        }),
        loader!("learned_trial", true, |b| LearnedTrialWire::consume(b), |b, r| {
            LearnedTrialWire::consume_expecting(b, r)
        }),
        loader!(
            "mechanism_discrepancy",
            true,
            |b| MechanismDiscrepancyArtifact::from_bytes(b, None),
            |b, r| MechanismDiscrepancyArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!(
            "nonlinear_mediation",
            true,
            |b| NonlinearMediationArtifact::from_bytes(b, None),
            |b, r| NonlinearMediationArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!("period_refresh_ledger", true, |b| PeriodRefreshArtifactWire::decode(b), |b, r| {
            PeriodRefreshArtifactWire::decode_expecting(b, r)
        }),
        loader!("period_refresh_summary", true, |b| PeriodRefreshSummaryWire::decode(b), |b, r| {
            PeriodRefreshSummaryWire::decode_expecting(b, r)
        }),
        loader!(
            "predictive_assessment",
            true,
            |b| PredictiveAssessmentArtifact::from_bytes(b, None, &ctx()),
            |b, r| PredictiveAssessmentArtifact::from_bytes_expecting(b, None, &ctx(), r)
        ),
        loader!(
            "sampled_counterfactual_transport",
            true,
            |b| SampledCounterfactualTransportArtifactWire::decode(b),
            |b, r| SampledCounterfactualTransportArtifactWire::decode_expecting(b, r)
        ),
        loader!(
            "temporal_initial_state",
            true,
            |b| TemporalInitialStateArtifactWire::decode(b),
            |b, r| TemporalInitialStateArtifactWire::decode_expecting(b, r)
        ),
        loader!("temporal_interval", true, |b| TemporalIntervalArtifactWire::decode(b), |b, r| {
            TemporalIntervalArtifactWire::decode_expecting(b, r)
        }),
        loader!(
            "vector_treatment",
            true,
            |b| VectorTreatmentArtifact::from_bytes(b, None),
            |b, r| VectorTreatmentArtifact::from_bytes_expecting(b, None, r)
        ),
        loader!(
            "cyclic_equilibrium",
            true,
            |b| consume_cyclic_artifact(b, "identity", &ctx()),
            |b, r| antecedent_io::cyclic_system_artifact::consume_cyclic_artifact_expecting(
                b,
                "identity",
                &ctx(),
                r
            )
        ),
        loader!(
            "external_cyclic_equilibrium",
            true,
            |b| consume_external_cyclic_artifact(b, "identity", None, &ctx()),
            |b, r| {
                antecedent_io::external_cyclic_artifact::consume_external_cyclic_artifact_expecting(
                    b,
                    "identity",
                    None,
                    &ctx(),
                    r,
                )
            }
        ),
        loader!(
            "composition_bundle",
            true,
            |b| CompositionBundle::from_bytes(b, "identity", &Default::default()),
            |b, r| CompositionBundle::from_bytes_expecting(b, "identity", &Default::default(), r)
        ),
        loader!(
            "decision_reliability",
            true,
            |b| DecisionReliabilityArtifact::from_bytes(b),
            |b, r| DecisionReliabilityArtifact::from_bytes_expecting(b, r)
        ),
        loader!("design_ranking", true, |b| DesignRankingArtifactWire::from_bytes(b), |b, r| {
            DesignRankingArtifactWire::from_bytes_expecting(b, r)
        }),
        loader!("evidence_plan", true, |b| EvidencePlanArtifact::from_bytes(b), |b, r| {
            EvidencePlanArtifact::from_bytes_expecting(b, r)
        }),
        loader!("repair_search_receipt", true, |b| RepairReportArtifact::from_bytes(b), |b, r| {
            RepairReportArtifact::from_bytes_expecting(b, r)
        }),
        loader!("rollout_state", true, |b| RolloutArtifact::from_bytes(b), |b, r| {
            RolloutArtifact::from_bytes_expecting(b, r)
        }),
    ]
}

/// Loaders with no retained-identity form.
fn plain_loaders() -> Vec<(&'static str, Unbound)> {
    let sensitivity: Unbound = |b| {
        let zero = SemanticDigest::from_bytes([0_u8; 32]);
        outcome(consume_longitudinal_joint_sensitivity(b, zero, zero, &ctx()))
    };
    vec![("longitudinal_joint_sensitivity", sensitivity)]
}

fn is_binding_refusal(text: &Option<String>) -> bool {
    text.as_deref().is_some_and(|text| text.contains(RETAINED_ARTIFACT_REFUSAL))
}

// -- retained identity -------------------------------------------------------------------------

/// A loader given the identity of other bytes refuses with the binding refusal, whatever the
/// bytes are; given the identity of its own bytes it gets past the binding and fails, if at all,
/// on the content.
#[test]
fn a_retained_identity_of_other_bytes_is_refused_and_the_matching_one_admitted() {
    let presented: Vec<Vec<u8>> =
        vec![b"an artifact the consumer did not retain".to_vec(), Vec::new(), vec![0xFF; 64]];
    for loader in loaders() {
        for bytes in &presented {
            let mut other = bytes.clone();
            other.push(0x5A);
            let stale = RetainedArtifactIdentity::of_bytes(&other);
            let refused = (loader.bound)(bytes, &stale);
            let matching = RetainedArtifactIdentity::of_bytes(bytes);
            let admitted = (loader.bound)(bytes, &matching);
            assert_eq!(
                (is_binding_refusal(&refused), is_binding_refusal(&admitted)),
                (true, false),
                "{}: other={refused:?}, retained={admitted:?}",
                loader.name
            );
        }
    }
}

// -- unreadable and kind-swapped bytes ---------------------------------------------------------

/// The same sections and payloads of `bytes` under another artifact kind.
fn retag(bytes: &[u8], kind: &str) -> Vec<u8> {
    let Ok(mut reader) = ArtifactReader::open_seek(Cursor::new(bytes)) else {
        panic!("a sealed artifact opens");
    };
    let descriptors: Vec<(String, String)> = reader
        .manifest()
        .sections
        .iter()
        .map(|section| (section.id.clone(), section.content_type.clone()))
        .collect();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for (id, _) in &descriptors {
        let Ok(section) = reader.load_section(id) else { panic!("a sealed section loads") };
        payloads.push(section.as_bytes().to_vec());
    }
    let sections: Vec<OutSection<'_>> = descriptors
        .iter()
        .zip(&payloads)
        .map(|((id, content_type), bytes)| OutSection { id, content_type, bytes })
        .collect();
    let header = ArtifactContainer {
        kind,
        note: "retagged",
        max_bytes: Some(1 << 26),
        artifact_id: "retagged-1",
        library_version: env!("CARGO_PKG_VERSION"),
    };
    let Ok(out) = encode_container(&header, &sections) else {
        panic!("a retagged container encodes")
    };
    out
}

/// Empty bytes, garbage, a truncated artifact, another artifact's container and a valid payload
/// under a foreign kind are refused by every decoder, with a typed error and no panic.
#[test]
fn unreadable_and_kind_swapped_bytes_are_refused_by_every_decoder() {
    let sealed = sealed_scores("seed-1").to_bytes("frozen-scores-test").expect("sealed bytes");
    let kind = container_kind(&sealed).expect("a sealed artifact has a kind label");
    let foreign = retag(&sealed, "foreign_artifact_kind");
    assert_eq!(container_kind(&foreign).as_deref(), Some("foreign_artifact_kind"));
    let back = retag(&foreign, &kind);
    assert!(FrozenScoreTable::from_bytes(&back, None).is_ok(), "retagging is lossless");
    assert_eq!(
        FrozenScoreTable::from_bytes(&foreign, None).err(),
        Some(FrozenScoresArtifactError::Malformed("unsupported container layout".into()))
    );

    let noise: Vec<u8> = (0..4096_u32).map(|i| (i.wrapping_mul(31) % 251) as u8).collect();
    let inputs: Vec<(&str, Vec<u8>)> = vec![
        ("empty", Vec::new()),
        ("0xFF", vec![0xFF; 16]),
        ("noise", noise),
        ("truncated", sealed[..sealed.len() / 2].to_vec()),
        ("header only", sealed[..8.min(sealed.len())].to_vec()),
        ("foreign kind", foreign),
    ];
    for loader in loaders().into_iter().filter(|loader| loader.refuses_unreadable) {
        for (label, bytes) in &inputs {
            assert!(
                (loader.unbound)(bytes).is_some(),
                "{}: {label} bytes were admitted",
                loader.name
            );
        }
        if loader.name != "frozen_scores" {
            assert!(
                (loader.unbound)(&sealed).is_some(),
                "{}: a frozen score table was admitted as another kind",
                loader.name
            );
        }
    }
    for (name, load) in plain_loaders() {
        for (label, bytes) in &inputs {
            assert!(load(bytes).is_some(), "{name}: {label} bytes were admitted");
        }
    }
}

// -- a sealed frozen score table ---------------------------------------------------------------

const ROWS: usize = 12;

fn digest(label: &str, text: &str) -> StageIdentity {
    StageIdentity::of(label, &[text.as_bytes()])
}

fn f(i: usize) -> f64 {
    f64::from(u32::try_from(i).expect("a small index"))
}

fn declared(seed: &str) -> StageIdentities {
    let mut ids = StageIdentities::new();
    for stage in [
        Stage::Graph,
        Stage::Query,
        Stage::Regime,
        Stage::Evidence,
        Stage::SourcePopulation,
        Stage::TargetPopulation,
        Stage::DataSnapshot,
        Stage::RowDesign,
        Stage::TreatmentGrid,
        Stage::Utility,
    ] {
        ids.set(stage, digest(&stage.label(), "v1"));
    }
    ids.set(Stage::LearnerFoldsRng, digest("learner", seed));
    for stage in [Stage::Identification, Stage::ScoreArtifact, Stage::Law, Stage::Decision] {
        ids.set(stage, digest(&stage.label(), "derived"));
    }
    ids
}

fn wire() -> ScoreTableWire {
    ScoreTableWire {
        observed_arm: (0..ROWS).map(|i| u32::try_from(i % 2).expect("an arm")).collect(),
        propensities: vec![0.5; 2 * ROWS],
        observed_outcome: (0..ROWS).map(|i| f(i) * 0.25).collect(),
        n_rows: ROWS as u64,
        row_index: (0..ROWS).map(|i| u64::try_from(2 * i).expect("a row id")).collect(),
        fold_ids: (0..ROWS).map(|i| u32::try_from(i % 2).expect("a fold")).collect(),
        n_folds: 2,
        scores: (0..2 * ROWS).map(|i| f(i).sin()).collect(),
        columns: vec![
            ScoreColumn { arm: 0, threshold: None },
            ScoreColumn { arm: 1, threshold: None },
        ],
        adjustment_set: vec![2],
        nuisance_provenance: "test.scores.v1".to_owned(),
        propensity_clip: Some(0.01),
        treatment: 0,
        intervened: Vec::new(),
    }
}

fn parts_with(declared: StageIdentities, table: ScoreTableWire) -> FrozenScoreParts {
    let fit = declared
        .effective(RetargetSupport::Supported)
        .get(&Stage::ScoreArtifact)
        .copied()
        .expect("fit");
    FrozenScoreParts {
        estimator: "test.scores.v1".to_owned(),
        fit_identity: fit,
        declared,
        input_rows: 30,
        table,
    }
}

fn sealed_scores(seed: &str) -> FrozenScoreTable {
    FrozenScoreTable::seal(parts_with(declared(seed), wire())).expect("a consistent table seals")
}

/// A consumer that retained an expected identity admits only the artifact with that identity,
/// and a single flipped byte never admits a table other than the sealed one.
#[test]
fn a_stale_expected_identity_is_refused_and_a_flipped_byte_never_admits_another_table() {
    let a = sealed_scores("seed-1");
    let b = sealed_scores("seed-2");
    assert_ne!(a.identity(), b.identity(), "other declarations are another artifact");
    let bytes_a = a.to_bytes("scores-a").expect("bytes");
    let bytes_b = b.to_bytes("scores-b").expect("bytes");

    assert!(FrozenScoreTable::from_bytes(&bytes_a, Some(a.identity())).is_ok());
    assert!(FrozenScoreTable::from_bytes(&bytes_a, None).is_ok());
    assert_eq!(
        FrozenScoreTable::from_bytes(&bytes_b, Some(a.identity())).err(),
        Some(FrozenScoresArtifactError::IdentityMismatch { field: "retained_identity" })
    );
    assert!(FrozenScoreTable::from_bytes(&bytes_b, Some(b.identity())).is_ok());
    let retained = RetainedArtifactIdentity::of_bytes(&bytes_a);
    assert!(FrozenScoreTable::from_bytes_expecting(&bytes_a, None, &retained).is_ok());
    assert!(FrozenScoreTable::from_bytes_expecting(&bytes_b, None, &retained).is_err());

    for index in 0..bytes_a.len() {
        let mut flipped = bytes_a.clone();
        flipped[index] ^= 0x01;
        if let Ok(admitted) = FrozenScoreTable::from_bytes(&flipped, None) {
            assert_eq!(admitted, a, "byte {index} changed the admitted table");
        }
    }
}

/// The identity covers every stored value: changing any one of them is another artifact.
#[test]
fn a_frozen_score_table_identity_binds_every_stored_value() {
    let base = sealed_scores("seed-1");
    assert_eq!(
        base.identity(),
        sealed_scores("seed-1").identity(),
        "the same inputs, one identity"
    );

    type Edit = Box<dyn Fn(&mut ScoreTableWire)>;
    let edits: Vec<(&str, Edit)> = vec![
        ("score", Box::new(|w: &mut ScoreTableWire| w.scores[3] += 0.125)),
        (
            "propensity",
            Box::new(|w: &mut ScoreTableWire| {
                w.propensities[0] = 0.4;
                w.propensities[1] = 0.6;
            }),
        ),
        ("outcome", Box::new(|w: &mut ScoreTableWire| w.observed_outcome[0] += 1.0)),
        ("arm", Box::new(|w: &mut ScoreTableWire| w.observed_arm[0] = 1 - w.observed_arm[0])),
        ("fold", Box::new(|w: &mut ScoreTableWire| w.fold_ids[0] = 1 - w.fold_ids[0])),
        ("row id", Box::new(|w: &mut ScoreTableWire| w.row_index[ROWS - 1] += 1)),
        ("adjustment set", Box::new(|w: &mut ScoreTableWire| w.adjustment_set = vec![3])),
        (
            "provenance",
            Box::new(|w: &mut ScoreTableWire| {
                w.nuisance_provenance = "test.scores.v2".to_owned();
            }),
        ),
    ];
    for (label, edit) in edits {
        let mut table = wire();
        edit(&mut table);
        let sealed = FrozenScoreTable::seal(parts_with(declared("seed-1"), table))
            .unwrap_or_else(|error| panic!("{label}: a consistent edit seals: {error:?}"));
        assert_ne!(sealed.identity(), base.identity(), "{label} is not in the identity");
    }
}

/// A table whose row ids are not inside the input rows, whose columns disagree with its rows or
/// whose thresholds are not finite is refused at seal with a typed error.
#[test]
fn malformed_frozen_score_tables_are_refused_at_seal() {
    let seal = |input_rows: u64, table: ScoreTableWire| {
        let mut parts = parts_with(declared("seed-1"), table);
        parts.input_rows = input_rows;
        FrozenScoreTable::seal(parts)
    };
    assert!(seal(30, wire()).is_ok(), "the control seals");
    assert_eq!(
        seal(20, wire()).err(),
        Some(FrozenScoresArtifactError::Malformed(
            "row ids must lie inside the input row count".into()
        ))
    );
    assert!(seal(0, wire()).is_err(), "no input rows");

    let mut unsorted = wire();
    unsorted.row_index.swap(0, 1);
    assert!(seal(30, unsorted).is_err(), "row ids out of order");

    let mut short = wire();
    short.observed_arm.pop();
    assert!(seal(30, short).is_err(), "an arm missing for one row");

    let mut threshold = wire();
    threshold.columns[0].threshold = Some(f64::NAN);
    assert!(seal(30, threshold).is_err(), "a non-finite threshold");

    let mut score = wire();
    score.scores[0] = f64::NAN;
    assert!(seal(30, score).is_err(), "a non-finite score");
}

// -- marginal sensitivity model artifact ---------------------------------------------------------

fn msm_binary(rate: f64) -> antecedent_io::msm_sensitivity_adapter::MsmOutcomeLaw {
    antecedent_io::msm_sensitivity_adapter::MsmOutcomeLaw {
        values: vec![0.0, 1.0],
        probabilities: vec![1.0 - rate, rate],
    }
}

/// The two-stratum example of the validator's marginal sensitivity tests, with `treat = ate`
/// against `skip = 0` over `Lambda` in `{1, 1.5, 2, 2.5, 3}`.
fn msm_parts() -> antecedent_io::sensitivity_artifact::SensitivityParts {
    use antecedent_io::msm_sensitivity_adapter::{
        MsmSensitivitySpec, MsmStratum, msm_ate_sensitivity, msm_sensitivity_artifact,
    };
    use antecedent_io::sensitivity_artifact::{ActionUtility, UtilityTerm};
    let strata = vec![
        MsmStratum {
            mass: 0.5,
            propensity: 0.5,
            treated: msm_binary(0.8),
            control: msm_binary(0.4),
        },
        MsmStratum {
            mass: 0.5,
            propensity: 0.25,
            treated: msm_binary(0.5),
            control: msm_binary(0.3),
        },
    ];
    let mut spec = MsmSensitivitySpec::new(3.0).with_threshold(0.0);
    spec.grid_points = 5;
    let result = msm_ate_sensitivity(&strata, &spec).expect("a marginal sensitivity result");
    let effect = antecedent_contract::ScientificQuantity {
        variable_id: "ate".into(),
        variable_name: "ate".into(),
        role: antecedent_contract::QuantityRole::Outcome,
        units: "utils".into(),
        population_id: "target".into(),
        regime_id: "do(a=1)".into(),
        horizon: 0,
        functional_id: "msm_ate".into(),
        conditioning: vec![],
        transform_id: "identity".into(),
    };
    let actions = vec![
        ActionUtility { id: "treat".into(), utility: UtilityTerm::quantity("ate") },
        ActionUtility { id: "skip".into(), utility: UtilityTerm::Const(0.0) },
    ];
    msm_sensitivity_artifact(&result, &effect, &[], actions, "checked-contract")
        .expect("an artifact")
        .parts()
        .clone()
}

fn sealed_sensitivity(
    parts: antecedent_io::sensitivity_artifact::SensitivityParts,
) -> (antecedent_io::sensitivity_artifact::SensitivityArtifact, Vec<u8>) {
    let artifact = antecedent_io::sensitivity_artifact::SensitivityArtifact::new(parts)
        .expect("a sensitivity artifact");
    let bytes = artifact.to_bytes("msm").expect("sealed bytes");
    (artifact, bytes)
}

/// A marginal sensitivity artifact is read back under the identity its consumer retained; a
/// stale identity, unreadable or truncated bytes, a sensitivity artifact another producer wrote,
/// and one resealed with another coordinate scale, an unevaluated grid point or a tipping result
/// on another coordinate are refused with the typed refusal of the rule they break, each sealed
/// afresh so only the marginal sensitivity shape can tell.
#[test]
fn a_marginal_sensitivity_artifact_is_read_only_in_its_own_shape() {
    use antecedent_io::msm_sensitivity_adapter::{
        msm_sensitivity_artifact_from_bytes, msm_sensitivity_artifact_from_bytes_within,
    };
    use antecedent_io::sensitivity_artifact::{PointSupport, SensitivityLimits};

    let (artifact, bytes) = sealed_sensitivity(msm_parts());
    let loaded = msm_sensitivity_artifact_from_bytes(&bytes, Some(artifact.identity()))
        .expect("the retained artifact is admitted");
    assert_eq!(loaded.identity(), artifact.identity());
    assert_eq!(loaded.parts(), artifact.parts());
    msm_sensitivity_artifact_from_bytes_within(&bytes, None, &SensitivityLimits::default())
        .expect("admitted under the default caps");
    let tight = SensitivityLimits { max_grid_points: 4, ..SensitivityLimits::default() };
    assert!(
        msm_sensitivity_artifact_from_bytes_within(&bytes, None, &tight).is_err(),
        "five grid points were admitted under a cap of four"
    );

    // A retained identity of another surface is refused.
    let mut other = msm_parts();
    other.actions[1].utility = antecedent_io::sensitivity_artifact::UtilityTerm::Const(0.1);
    let (other_artifact, _) = sealed_sensitivity(other);
    assert!(msm_sensitivity_artifact_from_bytes(&bytes, Some(other_artifact.identity())).is_err());

    for (label, input) in [
        ("empty", Vec::new()),
        ("0xFF", vec![0xFF; 16]),
        ("truncated", bytes[..bytes.len() / 2].to_vec()),
    ] {
        assert!(msm_sensitivity_artifact_from_bytes(&input, None).is_err(), "{label} bytes");
    }

    // Each edit is a well-formed sensitivity artifact the generic consumer admits.
    let mut producer = msm_parts();
    producer.provenance.source_kind = "joint_mechanism_sensitivity".into();
    let mut scale = msm_parts();
    scale.coordinate.scale = "log_odds_ratio_bound".into();
    let mut support = msm_parts();
    support.support[4] = PointSupport::Unevaluated;
    let mut tipping = msm_parts();
    for row in &mut tipping.provenance.source_tipping {
        row.factor = "gamma".into();
    }
    use antecedent_core::reason_details::sensitivity_decision_composition::{
        INVALID_SURFACE, WRONG_CONTRACT,
    };
    let wrong = ("decision_contract_unsatisfied", WRONG_CONTRACT);
    let invalid = ("invalid_argument", INVALID_SURFACE);
    for (label, parts, slot) in [
        ("another producer", producer, wrong),
        ("another coordinate scale", scale, invalid),
        ("an unevaluated grid point", support, invalid),
        ("a tipping result on another coordinate", tipping, wrong),
    ] {
        let (_, edited) = sealed_sensitivity(parts);
        antecedent_io::sensitivity_artifact::SensitivityArtifact::from_bytes(&edited, None)
            .expect("the generic consumer admits a well-formed surface");
        let error = msm_sensitivity_artifact_from_bytes(&edited, None).err();
        let observed = match &error {
            Some(antecedent_io::IoError::Refused { code, message }) => {
                message.split_once(':').map(|(detail, _)| (*code, detail))
            }
            _ => None,
        };
        assert_eq!(observed, Some(slot), "{label}: {error:?}");
    }
}
