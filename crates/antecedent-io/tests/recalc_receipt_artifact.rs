//! The portable selective-recalculation receipt.
//!
//! The consumer recomputes the plan from the stored previous and requested digests and the
//! stored capabilities and requires the stored table, counts, totals and identities to match;
//! every mutation below is resealed consistently (valid container, recomputed receipt
//! identity) so only the semantic checks can refuse it.

use std::collections::BTreeMap;

use antecedent_core::recalc::{
    Boundary, Branch, MissingDependency, PlannerRule, RecalcCapabilities, RecalcPlan,
    RefusalReason, RequestSupport, ResumeContext, RetargetSupport, Revalidation, Stage,
    StageIdentities, StageIdentity,
};
use antecedent_io::recalc_receipt_artifact::{
    CountsWire, DeclaredStageWire, RECALC_RECEIPT_ARTIFACT_VERSION,
    RECALC_RECEIPT_REMOVAL_FIRST_VERSION, RecalcReceiptArtifact, RecalcReceiptArtifactError,
    RecalcReceiptMeta, decode_parts, encode_parts, identities_from_wire, identities_to_wire,
    plan_from_wire, plan_to_wire, planner_rule_of_version,
};

const ID: &str = "recalc-receipt-test";

fn digest(label: &str, text: &str) -> StageIdentity {
    StageIdentity::of(label, &[text.as_bytes()])
}

fn workflow(utility: &str, seed: &str) -> StageIdentities {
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
    ] {
        ids.set(stage, digest(&stage.label(), "v1"));
    }
    ids.set(Stage::LearnerFoldsRng, digest("learner", seed));
    ids.set(Stage::Utility, digest("utility", utility));
    for stage in [Stage::Identification, Stage::ScoreArtifact, Stage::Law, Stage::Decision] {
        ids.set(stage, digest(&stage.label(), "derived"));
    }
    ids
}

fn counts(pairs: &[(Stage, CountsWire)]) -> BTreeMap<Stage, CountsWire> {
    pairs.iter().copied().collect()
}

fn decided() -> CountsWire {
    CountsWire { decisions: 1, ..CountsWire::default() }
}

fn in_process() -> RecalcCapabilities {
    RecalcCapabilities::in_process(RetargetSupport::Supported)
}

/// A utility-only change: the decision is recomputed, nothing else runs.
fn utility_only() -> RecalcReceiptArtifact {
    RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u2", "seed1"),
        &in_process(),
        &counts(&[(Stage::Decision, decided())]),
    )
    .unwrap()
}

fn table(artifact: &RecalcReceiptArtifact) -> Vec<(String, String)> {
    artifact.meta().entries.iter().map(|e| (e.stage.clone(), e.status.clone())).collect()
}

fn oracle_identity(meta: &RecalcReceiptMeta) -> String {
    let mut parts: Vec<Vec<u8>> = Vec::new();
    for entry in &meta.entries {
        parts.push(entry.stage.clone().into_bytes());
        parts.push(entry.status.clone().into_bytes());
        parts.push(StageIdentity::from_hex(&entry.identity).unwrap().as_bytes().to_vec());
        let mut counted: Vec<u8> =
            entry.counts.as_array().iter().flat_map(|n| n.to_le_bytes()).collect();
        if entry.counts.model_fits > 0 {
            counted.extend_from_slice(&entry.counts.model_fits.to_le_bytes());
        }
        let extras = [
            entry.counts.factor_builds,
            entry.counts.program_compilations,
            entry.counts.provider_bindings,
            entry.counts.factor_evaluations,
            entry.counts.integrations,
            entry.counts.provider_calls,
            entry.counts.law_summaries,
            entry.counts.posterior_draws,
            entry.counts.external_invocations,
        ];
        for (tag, n) in (1_u8..=9).zip(extras) {
            if n > 0 {
                counted.push(tag);
                counted.extend_from_slice(&n.to_le_bytes());
            }
        }
        parts.push(counted);
    }
    let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
    StageIdentity::of("recalc_receipt", &refs).to_hex()
}

/// Recompute the totals and the receipt identity so the container and the identity are
/// self-consistent after an edit.
fn reseal(mut meta: RecalcReceiptMeta) -> RecalcReceiptMeta {
    let mut totals = CountsWire::default();
    for entry in &meta.entries {
        totals.identifications += entry.counts.identifications;
        totals.fold_fits += entry.counts.fold_fits;
        totals.model_fits += entry.counts.model_fits;
        totals.score_computations += entry.counts.score_computations;
        totals.reweights += entry.counts.reweights;
        totals.decisions += entry.counts.decisions;
        totals.factor_builds += entry.counts.factor_builds;
        totals.program_compilations += entry.counts.program_compilations;
        totals.provider_bindings += entry.counts.provider_bindings;
        totals.factor_evaluations += entry.counts.factor_evaluations;
        totals.integrations += entry.counts.integrations;
        totals.provider_calls += entry.counts.provider_calls;
        totals.law_summaries += entry.counts.law_summaries;
        totals.posterior_draws += entry.counts.posterior_draws;
        totals.external_invocations += entry.counts.external_invocations;
    }
    meta.totals = totals;
    meta.receipt_identity = oracle_identity(&meta);
    meta
}

fn consume(meta: &RecalcReceiptMeta) -> Result<RecalcReceiptArtifact, RecalcReceiptArtifactError> {
    RecalcReceiptArtifact::from_bytes(&encode_parts(meta, ID).unwrap(), None)
}

#[test]
fn artifact_round_trip_preserves_table_counts_and_identities() {
    let artifact = utility_only();
    let reused = |dep: &str| format!("reused({dep})");
    let expected: Vec<(String, String)> = [
        ("graph", reused("graph")),
        ("query", reused("query")),
        ("regime", reused("regime")),
        ("evidence", reused("evidence")),
        ("source_population", reused("source_population")),
        ("target_population", reused("target_population")),
        ("data_snapshot", reused("data_snapshot")),
        ("row_design", reused("row_design")),
        ("treatment_grid", reused("treatment_grid")),
        ("learner_folds_rng", reused("learner_folds_rng")),
        ("utility", "recomputed(own:utility:modified)".to_owned()),
        ("identification", reused("graph")),
        ("score_artifact", reused("identification")),
        ("law", reused("score_artifact")),
        ("decision", "recomputed(upstream:utility<-utility:modified)".to_owned()),
    ]
    .into_iter()
    .map(|(stage, status)| (stage.to_owned(), status))
    .collect();
    assert_eq!(table(&artifact), expected);
    assert_eq!(artifact.meta().totals, decided());
    assert_eq!(artifact.meta().totals.total(), 1);
    assert!(artifact.plan().is_executable());
    assert_eq!(artifact.plan().recomputed_computations(), vec![Stage::Decision]);

    let bytes = artifact.to_bytes(ID).unwrap();
    let loaded =
        RecalcReceiptArtifact::from_bytes(&bytes, Some(artifact.receipt_identity())).unwrap();
    assert_eq!(loaded, artifact);
    assert_eq!(loaded.to_bytes(ID).unwrap(), bytes, "the container is canonical");
    assert_eq!(loaded.capabilities().unwrap(), in_process());
    assert_eq!(loaded.plan_identity(), artifact.plan().canonical_identity().to_hex());

    // The wire planner agrees with the sealed plan.
    let wire = plan_from_wire(
        &identities_to_wire(&workflow("u1", "seed1")),
        &identities_to_wire(&workflow("u2", "seed1")),
        &loaded.meta().capabilities,
    )
    .unwrap();
    assert_eq!(&wire, loaded.plan());
    assert_eq!(plan_to_wire(&wire).identity, loaded.plan_identity());
    let statuses: Vec<String> = plan_to_wire(&wire).entries.into_iter().map(|e| e.status).collect();
    assert_eq!(statuses, table(&loaded).into_iter().map(|(_, s)| s).collect::<Vec<_>>());
}

#[test]
fn artifact_off_grid_route_and_a_changed_boundary_round_trip_in_the_capabilities() {
    let caps = RecalcCapabilities {
        retarget: RetargetSupport::NotDeclared,
        request: RequestSupport::OffGrid {
            supported_route: Some("transport.smoothed_dose".into()),
        },
        boundary: Boundary::InProcess,
    };
    let artifact = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed1"),
        &caps,
        &BTreeMap::new(),
    )
    .unwrap();
    let plan = artifact.plan();
    assert_eq!(
        plan.first_refusal(),
        Some((
            Stage::TreatmentGrid,
            RefusalReason::OffGrid { supported_route: Some("transport.smoothed_dose".into()) }
        ))
    );
    let loaded = RecalcReceiptArtifact::from_bytes(&artifact.to_bytes(ID).unwrap(), None).unwrap();
    assert_eq!(loaded.capabilities().unwrap(), caps);
    // A changed capability declaration recomputes another plan and so refuses the old table.
    let mut meta = artifact.meta().clone();
    meta.capabilities.request = "on_grid".into();
    meta.capabilities.supported_route = None;
    assert!(matches!(consume(&reseal(meta)), Err(RecalcReceiptArtifactError::PlanMismatch { .. })));
}

#[test]
fn artifact_resealed_mutation_is_refused() {
    let artifact = utility_only();
    let base = artifact.meta().clone();
    let at = |stage: &str| base.entries.iter().position(|e| e.stage == stage).unwrap();

    // A reused stage that did work.
    let mut meta = base.clone();
    meta.entries[at("law")].counts.reweights = 1;
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::CountsInconsistent { stage }) if stage == "law"
    ));

    // A recomputed computation that did none of its work.
    let mut meta = base.clone();
    meta.entries[at("decision")].counts.decisions = 0;
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::CountsInconsistent { stage }) if stage == "decision"
    ));

    // Fit work counted against the decision, which does not own it.
    let mut meta = base.clone();
    meta.entries[at("decision")].counts.fold_fits = 10;
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::CountsInconsistent { .. })
    ));

    // A status rewritten to reuse the decision.
    let mut meta = base.clone();
    let row = at("decision");
    meta.entries[row].tag = "reused".into();
    meta.entries[row].detail = "law".into();
    meta.entries[row].status = "reused(law)".into();
    meta.entries[row].counts = CountsWire::default();
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::PlanMismatch { stage, field })
            if stage == "decision" && field == "status"
    ));

    // The determining dependency rewritten while the tag stays.
    let mut meta = base.clone();
    let row = at("decision");
    meta.entries[row].detail = "law".into();
    meta.entries[row].status = "recomputed(law)".into();
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::PlanMismatch { field: "status", .. })
    ));

    // A stage identity swapped for another stage's.
    let mut meta = base.clone();
    meta.entries[at("law")].identity = base.entries[at("graph")].identity.clone();
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::PlanMismatch { stage, field })
            if stage == "law" && field == "identity"
    ));

    // A previous digest edited: the recomputed plan no longer reuses the graph.
    let mut meta = base.clone();
    let row = meta.previous.iter().position(|d| d.stage == "graph").unwrap();
    meta.previous[row].own = digest("graph", "tampered").to_hex();
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::PlanMismatch { stage, field })
            if stage == "graph" && field == "status"
    ));

    // A dropped row.
    let mut meta = base.clone();
    meta.entries.remove(at("utility"));
    assert!(matches!(
        consume(&reseal(meta)),
        Err(RecalcReceiptArtifactError::PlanMismatch { stage, .. }) if stage == "*"
    ));

    // Stale totals, stale receipt identity and a swapped plan identity.
    let mut meta = base.clone();
    meta.totals.decisions = 5;
    assert!(matches!(consume(&meta), Err(RecalcReceiptArtifactError::TotalsMismatch)));
    let mut meta = base.clone();
    meta.receipt_identity = base.plan_identity.clone();
    assert!(matches!(
        consume(&meta),
        Err(RecalcReceiptArtifactError::IdentityMismatch { field: "receipt_identity" })
    ));
    let mut meta = base.clone();
    meta.plan_identity = base.receipt_identity.clone();
    assert!(matches!(
        consume(&meta),
        Err(RecalcReceiptArtifactError::IdentityMismatch { field: "plan_identity" })
    ));

    // Every refusal above is a registered, typed refusal with a namespaced detail.
    let error = consume(&{
        let mut meta = base.clone();
        meta.totals.decisions = 5;
        meta
    })
    .unwrap_err();
    let (code, detail, _) = error.refusal().unwrap();
    assert_eq!(
        (code, detail),
        ("route_not_supported", antecedent_core::reason_details::recalc_receipt::TOTALS_MISMATCH)
    );

    // The untouched artifact still consumes.
    assert_eq!(consume(&base).unwrap().receipt_identity(), artifact.receipt_identity());
}

#[test]
fn artifact_a_consistently_resealed_other_run_is_refused_against_a_retained_identity() {
    let first = utility_only();
    // Another run sealed consistently from scratch: new utility, different counts.
    let other = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u3", "seed1"),
        &in_process(),
        &counts(&[(Stage::Decision, CountsWire { decisions: 2, ..CountsWire::default() })]),
    )
    .unwrap();
    assert_ne!(other.receipt_identity(), first.receipt_identity());
    let bytes = other.to_bytes(ID).unwrap();
    assert!(RecalcReceiptArtifact::from_bytes(&bytes, None).is_ok());
    assert!(matches!(
        RecalcReceiptArtifact::from_bytes(&bytes, Some(first.receipt_identity())),
        Err(RecalcReceiptArtifactError::IdentityMismatch { field: "retained_receipt_identity" })
    ));
}

#[test]
fn artifact_a_loaded_receipt_never_claims_reuse_in_a_fresh_process() {
    let previous = workflow("u1", "seed1");
    let requested = workflow("u1", "seed1");
    let first_run = [
        (Stage::Identification, CountsWire { identifications: 1, ..CountsWire::default() }),
        (
            Stage::ScoreArtifact,
            CountsWire { fold_fits: 10, score_computations: 1, ..CountsWire::default() },
        ),
        (Stage::Law, CountsWire { reweights: 1, ..CountsWire::default() }),
        (Stage::Decision, decided()),
    ];

    // Supplied data resumes by recomputing every derived stage, never by reuse.
    let supplied = RecalcCapabilities::fresh_process(
        RetargetSupport::Supported,
        ResumeContext { supplied_data: true, ..ResumeContext::default() },
    );
    let resumed =
        RecalcReceiptArtifact::seal(&previous, &requested, &supplied, &counts(&first_run)).unwrap();
    for entry in resumed.meta().entries.iter().filter(|e| e.tag != "refused") {
        let stage = Stage::from_label(&entry.stage).unwrap();
        if !stage.is_input() {
            assert_eq!(entry.status, "recomputed(fresh_process)", "{}", entry.stage);
        }
    }
    let loaded = RecalcReceiptArtifact::from_bytes(&resumed.to_bytes(ID).unwrap(), None).unwrap();
    assert_eq!(loaded.meta().totals.fold_fits, 10);

    // A derived stage rewritten to reused, resealed consistently, is refused as a reuse claim
    // before anything else is compared.
    let mut meta = resumed.meta().clone();
    let row = meta.entries.iter().position(|e| e.stage == "law").unwrap();
    meta.entries[row].tag = "reused".into();
    meta.entries[row].detail = "score_artifact".into();
    meta.entries[row].status = "reused(score_artifact)".into();
    meta.entries[row].counts = CountsWire::default();
    let error = consume(&reseal(meta)).unwrap_err();
    assert!(
        matches!(&error, RecalcReceiptArtifactError::FreshProcessReuse { stage } if stage == "law")
    );
    let (code, detail, _) = error.refusal().unwrap();
    assert_eq!(
        (code, detail),
        (
            "score_table_unavailable",
            antecedent_core::reason_details::recalc_receipt::FRESH_PROCESS_REUSE
        )
    );

    // Even portable scores, for which the planner would reuse the score artifact, cannot be
    // sealed: a loaded receipt recreates no score table.
    let portable = RecalcCapabilities::fresh_process(
        RetargetSupport::Supported,
        ResumeContext { portable_scores: true, supplied_data: true, ..ResumeContext::default() },
    );
    let error = RecalcReceiptArtifact::seal(&previous, &requested, &portable, &BTreeMap::new())
        .unwrap_err();
    assert!(
        matches!(&error, RecalcReceiptArtifactError::FreshProcessReuse { stage } if stage == "score_artifact"),
        "{error:?}"
    );

    // Nothing supplied: the specific unavailable results, not a reuse claim.
    let bare =
        RecalcCapabilities::fresh_process(RetargetSupport::Supported, ResumeContext::default());
    let artifact = RecalcReceiptArtifact::seal(
        &previous,
        &requested,
        &bare,
        &counts(&[(
            Stage::Identification,
            CountsWire { identifications: 1, ..CountsWire::default() },
        )]),
    )
    .unwrap();
    assert_eq!(
        artifact.plan().first_refusal(),
        Some((
            Stage::DataSnapshot,
            RefusalReason::Unavailable { missing: MissingDependency::Data }
        ))
    );
    assert_eq!(
        artifact.meta().entries.iter().find(|e| e.stage == "score_artifact").unwrap().status,
        "refused(recalc.unavailable_fit)"
    );
    assert!(
        artifact
            .meta()
            .entries
            .iter()
            .all(|e| e.tag != "reused" || { Stage::from_label(&e.stage).unwrap().is_input() })
    );
}

#[test]
fn artifact_identity_is_order_independent() {
    // Declarations built in opposite orders are the same workflow.
    let forward = workflow("u1", "seed1");
    let mut backward = StageIdentities::new();
    for row in identities_to_wire(&forward).into_iter().rev() {
        let stage = Stage::from_label(&row.stage).unwrap();
        backward.set(stage, StageIdentity::from_hex(&row.own).unwrap());
    }
    assert_eq!(forward, backward);

    let artifact = utility_only();
    let bytes = artifact.to_bytes(ID).unwrap();
    // The same receipt with entries and both declaration lists shuffled loads to the same
    // canonical receipt, identity and bytes.
    let mut meta = decode_parts(&bytes).unwrap();
    meta.entries.reverse();
    meta.entries.rotate_left(4);
    meta.previous.reverse();
    meta.requested.rotate_left(3);
    let shuffled =
        RecalcReceiptArtifact::from_bytes(&encode_parts(&meta, ID).unwrap(), None).unwrap();
    assert_eq!(shuffled.receipt_identity(), artifact.receipt_identity());
    assert_eq!(shuffled.to_bytes(ID).unwrap(), bytes);
    assert_eq!(identities_from_wire(&meta.previous).unwrap(), workflow("u1", "seed1"));

    // The identity covers the counts, the status and the stage identities.
    let heavier = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u2", "seed1"),
        &in_process(),
        &counts(&[(Stage::Decision, CountsWire { decisions: 2, ..CountsWire::default() })]),
    )
    .unwrap();
    assert_ne!(heavier.receipt_identity(), artifact.receipt_identity());
    assert_eq!(heavier.plan_identity(), artifact.plan_identity(), "same plan, other work");
}

#[test]
fn artifact_is_bounded_and_versioned() {
    let artifact = utility_only();
    let bytes = artifact.to_bytes(ID).unwrap();
    assert!(matches!(
        artifact.to_bytes("  "),
        Err(RecalcReceiptArtifactError::Encode(text)) if text == "missing artifact id"
    ));
    assert!(matches!(
        RecalcReceiptArtifact::from_bytes(&bytes[..bytes.len() / 2], None),
        Err(RecalcReceiptArtifactError::Decode(_))
    ));
    assert!(matches!(
        RecalcReceiptArtifact::from_bytes_within(&vec![0_u8; 300 * 1024], None, 256 * 1024),
        Err(RecalcReceiptArtifactError::LimitsExceeded(_))
    ));

    let mut meta = artifact.meta().clone();
    meta.version = RECALC_RECEIPT_REMOVAL_FIRST_VERSION + 1;
    assert!(matches!(
        RecalcReceiptArtifact::from_bytes(&encode_parts(&meta, ID).unwrap(), None),
        Err(RecalcReceiptArtifactError::UnsupportedVersion { version: 3 })
    ));
    let mut meta = artifact.meta().clone();
    meta.feature = "recalc_receipt_v2".into();
    assert!(matches!(
        consume(&meta),
        Err(RecalcReceiptArtifactError::UnsupportedSemantics("feature marker"))
    ));
    let mut meta = artifact.meta().clone();
    meta.previous[0].stage = "no_such_stage".into();
    assert!(matches!(consume(&meta), Err(RecalcReceiptArtifactError::Malformed(_))));
    let mut meta = artifact.meta().clone();
    meta.previous[0].own = "xyz".into();
    assert!(matches!(consume(&meta), Err(RecalcReceiptArtifactError::Malformed(_))));
    let mut meta = artifact.meta().clone();
    meta.capabilities.boundary = "fresh_process".into();
    assert!(matches!(consume(&meta), Err(RecalcReceiptArtifactError::Malformed(_))));
}

#[test]
fn artifact_model_fits_are_bound_and_legacy_counts_remain_unchanged() {
    let legacy = utility_only();
    let wire = serde_json::to_string(legacy.meta()).unwrap();
    assert!(!wire.contains("model_fits"));
    assert_eq!(legacy.receipt_identity(), oracle_identity(legacy.meta()));

    let artifact = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed2"),
        &in_process(),
        &counts(&[
            (Stage::ScoreArtifact, CountsWire { model_fits: 1, ..CountsWire::default() }),
            (Stage::Law, CountsWire { reweights: 1, ..CountsWire::default() }),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap();
    assert_eq!(artifact.meta().totals.model_fits, 1);
    assert_eq!(artifact.meta().totals.total(), 3);
    assert_eq!(artifact.receipt_identity(), oracle_identity(artifact.meta()));
    let bytes = artifact.to_bytes(ID).unwrap();
    let loaded =
        RecalcReceiptArtifact::from_bytes(&bytes, Some(artifact.receipt_identity())).unwrap();
    assert_eq!(loaded, artifact);

    // A valid count for another execution cannot replace a retained receipt.
    let mut edited = artifact.meta().clone();
    let row = edited.entries.iter_mut().find(|r| r.stage == "score_artifact").unwrap();
    row.counts.model_fits = 2;
    let edited = reseal(edited);
    assert!(consume(&edited).is_ok());
    assert!(matches!(
        RecalcReceiptArtifact::from_bytes(
            &encode_parts(&edited, ID).unwrap(),
            Some(artifact.receipt_identity())
        ),
        Err(RecalcReceiptArtifactError::IdentityMismatch { field: "retained_receipt_identity" })
    ));

    // A DR CATE score stage may include a measured final-stage model fit in
    // addition to nuisance folds and score construction. Both remain bound.
    let mixed = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed2"),
        &in_process(),
        &counts(&[
            (
                Stage::ScoreArtifact,
                CountsWire {
                    fold_fits: 6,
                    model_fits: 1,
                    score_computations: 1,
                    ..CountsWire::default()
                },
            ),
            (Stage::Law, CountsWire { reweights: 1, ..CountsWire::default() }),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap();
    assert_eq!(mixed.meta().totals.total(), 10);
    let loaded = RecalcReceiptArtifact::from_bytes(
        &mixed.to_bytes(ID).unwrap(),
        Some(mixed.receipt_identity()),
    )
    .unwrap();
    assert_eq!(loaded, mixed);
    assert_eq!(mixed.receipt_identity(), oracle_identity(mixed.meta()));
    for missing_scores in [true, false] {
        let mut edited = mixed.meta().clone();
        let row = edited.entries.iter_mut().find(|r| r.stage == "score_artifact").unwrap();
        if missing_scores {
            row.counts.score_computations = 0;
        } else {
            row.counts.fold_fits = 0;
        }
        assert!(matches!(
            consume(&reseal(edited)),
            Err(RecalcReceiptArtifactError::CountsInconsistent { .. })
        ));
    }

    // Fits assigned to a reused identification stage contradict actual work ownership.
    let mut edited = artifact.meta().clone();
    edited.entries.iter_mut().find(|r| r.stage == "identification").unwrap().counts.model_fits = 1;
    assert!(matches!(
        consume(&reseal(edited)),
        Err(RecalcReceiptArtifactError::CountsInconsistent { .. })
    ));
}

#[test]
fn factor_work_counts_bind_identity_and_refuse_incomplete_or_mixed_families() {
    let legacy = serde_json::to_string(utility_only().meta()).unwrap();
    assert!(!legacy.contains("factor_builds") && !legacy.contains("provider_calls"));
    let artifact = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed2"),
        &in_process(),
        &counts(&[
            (
                Stage::ScoreArtifact,
                CountsWire {
                    factor_builds: 3,
                    program_compilations: 2,
                    provider_bindings: 1,
                    ..CountsWire::default()
                },
            ),
            (
                Stage::Law,
                CountsWire {
                    factor_evaluations: 5,
                    integrations: 2,
                    provider_calls: 8,
                    ..CountsWire::default()
                },
            ),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap();
    assert_eq!(artifact.meta().totals.total(), 22);
    assert_eq!(artifact.receipt_identity(), oracle_identity(artifact.meta()));
    let bytes = artifact.to_bytes(ID).unwrap();
    assert_eq!(
        RecalcReceiptArtifact::from_bytes(&bytes, Some(artifact.receipt_identity())).unwrap(),
        artifact
    );
    for field in ["provider", "integration", "score", "reweight", "wrong_owner", "summary"] {
        let mut mutated = artifact.meta().clone();
        let score = mutated.entries.iter_mut().find(|e| e.stage == "score_artifact").unwrap();
        match field {
            "provider" => score.counts.provider_bindings = 0,
            "score" => score.counts.score_computations = 1,
            "wrong_owner" => score.counts.provider_calls = 1,
            _ => {}
        }
        let law = mutated.entries.iter_mut().find(|e| e.stage == "law").unwrap();
        match field {
            "integration" => law.counts.integrations = 0,
            "reweight" => law.counts.reweights = 1,
            "summary" => law.counts.law_summaries = 1,
            _ => {}
        }
        assert!(
            matches!(
                consume(&reseal(mutated)),
                Err(RecalcReceiptArtifactError::CountsInconsistent { .. })
            ),
            "{field}"
        );
    }
    let mut changed = artifact.meta().clone();
    changed.entries.iter_mut().find(|e| e.stage == "law").unwrap().counts.provider_calls += 1;
    let changed = reseal(changed);
    assert!(consume(&changed).is_ok());
    assert_ne!(changed.receipt_identity, artifact.receipt_identity());
    let summary = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed2"),
        &in_process(),
        &counts(&[
            (Stage::ScoreArtifact, CountsWire { model_fits: 1, ..CountsWire::default() }),
            (Stage::Law, CountsWire { law_summaries: 1, ..CountsWire::default() }),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap();
    assert_eq!(summary.meta().totals.total(), 3);
    assert_eq!(summary.receipt_identity(), oracle_identity(summary.meta()));
    assert!(
        RecalcReceiptArtifact::from_bytes(
            &summary.to_bytes(ID).unwrap(),
            Some(summary.receipt_identity())
        )
        .is_ok()
    );
}

#[test]
fn posterior_draw_counts_preserve_legacy_identity_and_enforce_stage_family() {
    assert!(!serde_json::to_string(utility_only().meta()).unwrap().contains("posterior_draws"));
    let artifact = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed2"),
        &in_process(),
        &counts(&[
            (
                Stage::ScoreArtifact,
                CountsWire { model_fits: 1, posterior_draws: 5, ..CountsWire::default() },
            ),
            (Stage::Law, CountsWire { law_summaries: 1, ..CountsWire::default() }),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap();
    assert_eq!(artifact.meta().totals.total(), 8);
    assert_eq!(artifact.receipt_identity(), oracle_identity(artifact.meta()));
    assert_eq!(
        RecalcReceiptArtifact::from_bytes(
            &artifact.to_bytes(ID).unwrap(),
            Some(artifact.receipt_identity())
        )
        .unwrap(),
        artifact
    );
    for mutation in ["missing_fit", "mixed_factor", "mixed_score", "wrong_stage"] {
        let mut changed = artifact.meta().clone();
        let score =
            changed.entries.iter_mut().find(|entry| entry.stage == "score_artifact").unwrap();
        match mutation {
            "missing_fit" => score.counts.model_fits = 0,
            "mixed_factor" => score.counts.factor_builds = 1,
            "mixed_score" => score.counts.score_computations = 1,
            "wrong_stage" => score.counts.posterior_draws = 0,
            _ => unreachable!(),
        }
        if mutation == "wrong_stage" {
            changed
                .entries
                .iter_mut()
                .find(|entry| entry.stage == "law")
                .unwrap()
                .counts
                .posterior_draws = 5;
        }
        assert!(
            matches!(
                consume(&reseal(changed)),
                Err(RecalcReceiptArtifactError::CountsInconsistent { .. })
            ),
            "{mutation}"
        );
    }
    let mut changed = artifact.meta().clone();
    changed
        .entries
        .iter_mut()
        .find(|entry| entry.stage == "score_artifact")
        .unwrap()
        .counts
        .posterior_draws += 1;
    let changed = reseal(changed);
    assert!(consume(&changed).is_ok());
    assert_ne!(changed.receipt_identity, artifact.receipt_identity());
}

#[test]
fn external_invocations_bind_branch_work_and_preserve_zero_extension_identity() {
    assert!(
        !serde_json::to_string(utility_only().meta()).unwrap().contains("external_invocations")
    );
    let b0 = Branch::new(0).unwrap();
    let b1 = Branch::new(1).unwrap();
    let mut previous = workflow("u1", "seed1");
    for branch in [b0, b1] {
        previous.set(
            Stage::ExternalStudy(branch),
            digest("external", &format!("source{}", branch.ordinal())),
        );
        previous.set(Stage::ProviderRequest(branch), digest("provider", "checked_request"));
    }
    let mut requested = previous.clone();
    requested.set(Stage::ExternalStudy(b0), digest("external", "updated_source0"));
    let artifact = RecalcReceiptArtifact::seal(
        &previous,
        &requested,
        &in_process(),
        &counts(&[
            (
                Stage::ProviderRequest(b0),
                CountsWire { external_invocations: 1, ..CountsWire::default() },
            ),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap();
    assert_eq!(artifact.meta().totals.total(), 2);
    assert_eq!(artifact.meta().totals.external_invocations, 1);
    assert_eq!(artifact.receipt_identity(), oracle_identity(artifact.meta()));
    assert_eq!(
        RecalcReceiptArtifact::from_bytes(
            &artifact.to_bytes(ID).unwrap(),
            Some(artifact.receipt_identity())
        )
        .unwrap(),
        artifact
    );
    for mutation in
        ["missing_invocation", "wrong_law_stage", "mixed_native_fit", "reused_branch", "input_work"]
    {
        let mut changed = artifact.meta().clone();
        let provider =
            changed.entries.iter_mut().find(|e| e.stage == "provider_request.0").unwrap();
        match mutation {
            "missing_invocation" | "wrong_law_stage" => provider.counts.external_invocations = 0,
            "mixed_native_fit" => provider.counts.model_fits = 1,
            _ => {}
        }
        let target = match mutation {
            "wrong_law_stage" => Some("law"),
            "reused_branch" => Some("provider_request.1"),
            "input_work" => Some("external_study.0"),
            _ => None,
        };
        if let Some(target) = target {
            changed
                .entries
                .iter_mut()
                .find(|e| e.stage == target)
                .unwrap()
                .counts
                .external_invocations = 1;
        }
        assert!(
            matches!(
                consume(&reseal(changed)),
                Err(RecalcReceiptArtifactError::CountsInconsistent { .. })
            ),
            "{mutation}"
        );
    }
    // A resealed historical record can assert different branch counts; that
    // changes identity but does not authenticate an actual provider invocation.
    let mut changed = artifact.meta().clone();
    changed
        .entries
        .iter_mut()
        .find(|e| e.stage == "provider_request.0")
        .unwrap()
        .counts
        .external_invocations = 2;
    let changed = reseal(changed);
    assert!(consume(&changed).is_ok());
    assert_ne!(changed.receipt_identity, artifact.receipt_identity());
}

#[test]
fn many_distinct_custom_routes_remain_owned_and_do_not_exhaust_process_state() {
    for i in 0..80 {
        let name = format!("custom.route_{i}");
        let caps = RecalcCapabilities {
            retarget: RetargetSupport::NotDeclared,
            request: RequestSupport::OffGrid { supported_route: Some(name.clone().into()) },
            boundary: Boundary::InProcess,
        };
        let original = RecalcReceiptArtifact::seal(
            &workflow("u1", "seed1"),
            &workflow("u1", "seed1"),
            &caps,
            &BTreeMap::new(),
        )
        .unwrap();
        let bytes = original.to_bytes(ID).unwrap();
        let loaded =
            RecalcReceiptArtifact::from_bytes(&bytes, Some(original.receipt_identity())).unwrap();
        assert_eq!(loaded.capabilities().unwrap(), caps);
        assert_eq!(loaded.plan_identity(), original.plan_identity());
        assert_eq!(loaded.to_bytes(ID).unwrap(), bytes);
        assert_eq!(
            loaded.plan().first_refusal(),
            Some((
                Stage::TreatmentGrid,
                RefusalReason::OffGrid { supported_route: Some(name.clone().into()) }
            ))
        );
    }
    // Malformed on-grid declarations with distinct names must not consume a
    // global pool or prevent a later valid custom receipt from being accepted.
    for i in 0..80 {
        let mut meta = utility_only().meta().clone();
        meta.capabilities.supported_route = Some(format!("rejected.route_{i}"));
        assert!(consume(&meta).is_err());
    }
    let caps = RecalcCapabilities {
        retarget: RetargetSupport::NotDeclared,
        request: RequestSupport::Unsupported {
            supported_route: Some("custom.after_rejections".into()),
        },
        boundary: Boundary::InProcess,
    };
    let last = RecalcReceiptArtifact::seal(
        &workflow("u1", "seed1"),
        &workflow("u1", "seed1"),
        &caps,
        &BTreeMap::new(),
    )
    .unwrap();
    let loaded = RecalcReceiptArtifact::from_bytes(&last.to_bytes(ID).unwrap(), None).unwrap();
    assert_eq!(loaded.capabilities().unwrap(), caps);
    assert_eq!(loaded.plan_identity(), last.plan_identity());
}

/// A workflow with a calibration record whose score inputs change while the record is gone:
/// the removal-first rule withdraws the law, the first-change rule recomputes it.
fn removal_beside_a_change() -> (StageIdentities, StageIdentities, BTreeMap<Stage, CountsWire>) {
    let mut previous = workflow("u1", "seed1");
    previous.set(Stage::Calibration, digest("calibration", "record-1"));
    let mut requested = workflow("u1", "seed1");
    requested.set(Stage::ScoreArtifact, digest("score_artifact", "derived-2"));
    let work = counts(&[
        (
            Stage::ScoreArtifact,
            CountsWire { fold_fits: 2, score_computations: 1, ..CountsWire::default() },
        ),
        (Stage::Law, CountsWire { reweights: 1, ..CountsWire::default() }),
        (Stage::Decision, decided()),
    ]);
    (previous, requested, work)
}

#[test]
fn artifact_planner_rule_is_named_by_the_version_and_legacy_receipts_still_replay() {
    assert_eq!(
        planner_rule_of_version(RECALC_RECEIPT_ARTIFACT_VERSION),
        Some(PlannerRule::FirstChange)
    );
    assert_eq!(
        planner_rule_of_version(RECALC_RECEIPT_REMOVAL_FIRST_VERSION),
        Some(PlannerRule::RemovalFirst)
    );
    // A receipt both rules agree on is written exactly as before the removal-first rule.
    assert_eq!(utility_only().meta().version, RECALC_RECEIPT_ARTIFACT_VERSION);

    let (previous, requested, work) = removal_beside_a_change();
    let caps = in_process();
    let current = RecalcReceiptArtifact::seal(&previous, &requested, &caps, &work).unwrap();
    assert_eq!(current.meta().version, RECALC_RECEIPT_REMOVAL_FIRST_VERSION);
    assert_eq!(current.plan().revalidation(Stage::Law), Some(Revalidation::Withdrawn));
    assert_eq!(current.plan().revalidation(Stage::Decision), Some(Revalidation::Withdrawn));
    let bytes = current.to_bytes(ID).unwrap();
    assert_eq!(
        RecalcReceiptArtifact::from_bytes(&bytes, Some(current.receipt_identity())).unwrap(),
        current
    );

    // The receipt a release before the removal-first rule sealed for the same run: version 1,
    // the first-change table, and its own identities. It still replays, under its own rule.
    let legacy_plan =
        RecalcPlan::plan_with_rule(&previous, &requested, &caps, PlannerRule::FirstChange);
    assert_ne!(&legacy_plan, current.plan());
    assert_eq!(legacy_plan.revalidation(Stage::Law), Some(Revalidation::Recompute));
    let mut legacy = current.meta().clone();
    legacy.version = RECALC_RECEIPT_ARTIFACT_VERSION;
    for (entry, planned) in legacy.entries.iter_mut().zip(plan_to_wire(&legacy_plan).entries) {
        assert_eq!(entry.stage, planned.stage);
        entry.tag = planned.tag;
        entry.detail = planned.detail;
        entry.status = planned.status;
    }
    legacy.plan_identity = legacy_plan.canonical_identity().to_hex();
    let legacy = reseal(legacy);
    let replayed = consume(&legacy).unwrap();
    assert_eq!(replayed.plan(), &legacy_plan);
    assert_eq!(replayed.receipt_identity(), oracle_identity(&legacy));

    // Each table replays only under its own rule.
    let mut wrong = legacy.clone();
    wrong.version = RECALC_RECEIPT_REMOVAL_FIRST_VERSION;
    assert!(matches!(consume(&wrong), Err(RecalcReceiptArtifactError::PlanMismatch { .. })));
    let mut wrong = current.meta().clone();
    wrong.version = RECALC_RECEIPT_ARTIFACT_VERSION;
    assert!(matches!(consume(&wrong), Err(RecalcReceiptArtifactError::PlanMismatch { .. })));
}

/// The workflow with `branches` external studies, each with a provider request and a prior.
fn branched(branches: u32, study: &str) -> StageIdentities {
    let mut ids = workflow("u1", "seed1");
    for i in 0..branches {
        let branch = Branch::at(i);
        ids.set(Stage::ExternalStudy(branch), digest("external", &format!("{study}{i}")));
        ids.set(Stage::ProviderRequest(branch), digest("provider", "checked_request"));
        ids.set(Stage::Prior(branch), digest("prior", "v1"));
    }
    ids
}

/// A receipt in which the last of `branches` external studies changed and was re-invoked.
fn branched_receipt(branches: u32) -> RecalcReceiptArtifact {
    let previous = branched(branches, "source");
    let last = Branch::at(branches - 1);
    let mut requested = previous.clone();
    requested.set(Stage::ExternalStudy(last), digest("external", "updated"));
    RecalcReceiptArtifact::seal(
        &previous,
        &requested,
        &in_process(),
        &counts(&[
            (
                Stage::ProviderRequest(last),
                CountsWire { external_invocations: 1, ..CountsWire::default() },
            ),
            (Stage::Decision, decided()),
        ]),
    )
    .unwrap()
}

#[test]
fn receipts_with_more_than_eight_branches_round_trip() {
    for branches in [9_u32, 100] {
        let artifact = branched_receipt(branches);
        assert_eq!(artifact.meta().entries.len(), 15 + 3 * branches as usize);
        assert_eq!(artifact.receipt_identity(), oracle_identity(artifact.meta()));
        let label = format!("provider_request.{}", branches - 1);
        assert!(artifact.meta().entries.iter().any(|e| e.stage == label));
        let bytes = artifact.to_bytes(ID).unwrap();
        let loaded =
            RecalcReceiptArtifact::from_bytes(&bytes, Some(artifact.receipt_identity())).unwrap();
        assert_eq!(loaded, artifact);
        assert_eq!(loaded.to_bytes(ID).unwrap(), bytes, "the container is canonical");
        let declared = branched(branches, "source");
        assert_eq!(identities_from_wire(&identities_to_wire(&declared)).unwrap(), declared);
    }
}

#[test]
#[allow(deprecated, reason = "the legacy enumeration is the reference")]
fn a_receipt_with_three_branches_has_the_bytes_of_the_legacy_enumeration() {
    let artifact = branched_receipt(3);
    let previous = branched(3, "source");
    let mut requested = previous.clone();
    requested.set(Stage::ExternalStudy(Branch::at(2)), digest("external", "updated"));
    let legacy_wire = |ids: &StageIdentities| -> Vec<DeclaredStageWire> {
        Stage::all()
            .into_iter()
            .filter(|stage| ids.contains(*stage))
            .map(|stage| DeclaredStageWire { stage: stage.label(), own: ids.own(stage).to_hex() })
            .collect()
    };
    assert_eq!(artifact.meta().previous, legacy_wire(&previous));
    assert_eq!(artifact.meta().requested, legacy_wire(&requested));
    let legacy_order: Vec<String> = Stage::all()
        .into_iter()
        .filter(|stage| requested.contains(*stage))
        .map(Stage::label)
        .collect();
    let stored: Vec<String> = artifact.meta().entries.iter().map(|e| e.stage.clone()).collect();
    assert_eq!(stored, legacy_order);
    let mut meta = artifact.meta().clone();
    meta.previous = legacy_wire(&previous);
    meta.requested = legacy_wire(&requested);
    assert_eq!(encode_parts(&meta, ID).unwrap(), artifact.to_bytes(ID).unwrap());
}

#[test]
fn a_small_byte_ceiling_refuses_a_receipt_with_many_branches() {
    let artifact = branched_receipt(100);
    let bytes = artifact.to_bytes(ID).unwrap();
    assert!(bytes.len() > 4096);
    assert!(matches!(
        RecalcReceiptArtifact::from_bytes_within(&bytes, None, 4096),
        Err(RecalcReceiptArtifactError::LimitsExceeded(_))
    ));
    assert!(matches!(
        artifact.to_bytes_within(ID, 4096),
        Err(RecalcReceiptArtifactError::LimitsExceeded(_))
    ));
    // The ceiling alone decides: the same bytes read under a ceiling that holds them.
    assert_eq!(
        RecalcReceiptArtifact::from_bytes_within(&bytes, None, bytes.len().max(1 << 20)).unwrap(),
        artifact
    );
}

#[test]
fn stage_labels_of_any_ordinal_resolve_and_malformed_ones_do_not() {
    use antecedent_io::recalc_receipt_artifact::stage_from_label;
    for label in
        ["external_study.0", "provider_request.7", "prior.8", "provider_standing.4294967295"]
    {
        assert_eq!(stage_from_label(label).map(Stage::label).as_deref(), Some(label));
    }
    for label in ["external_study.01", "external_study.-1", "external_study.4294967296", "prior.+3"]
    {
        assert_eq!(stage_from_label(label), None, "{label}");
    }
}

#[test]
fn a_byte_ceiling_refusal_is_a_resource_limit_and_malformed_content_is_not() {
    let artifact = branched_receipt(100);
    let bytes = artifact.to_bytes(ID).unwrap();
    for error in [
        RecalcReceiptArtifact::from_bytes_within(&bytes, None, 4096).unwrap_err(),
        artifact.to_bytes_within(ID, 4096).unwrap_err(),
    ] {
        let (code, detail, _) = error.refusal().expect("a byte-ceiling refusal is registered");
        assert_eq!(
            (code, detail),
            (
                "execution_resource_limit",
                antecedent_core::reason_details::recalc_receipt::LIMITS_EXCEEDED
            )
        );
    }
    let truncated = RecalcReceiptArtifact::from_bytes(&bytes[..bytes.len() / 2], None);
    assert!(truncated.unwrap_err().refusal().is_none());
}
