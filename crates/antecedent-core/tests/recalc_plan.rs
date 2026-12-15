//! Stage model: data-driven mutation tables for `RecalcPlan`.
//!
//! Each mutation asserts the complete per-stage status table (stage label and status), that
//! every reused stage keeps an identical effective identity, and that every in-process
//! recomputed stage's effective identity really changed. The fresh-process cases assert that
//! no stage whose artifact is missing is ever reported as reused.

use std::collections::BTreeMap;

use antecedent_core::reason_code::is_registered;
use antecedent_core::recalc::{
    Boundary, Branch, CalibrationInput, ChangedDependency, CouplingInput, MissingDependency,
    PlannerRule, ProviderStandingInput, RecalcCapabilities, RecalcPlan, RefusalReason,
    RepresentationInput, RequestSupport, ResumeContext, RetargetSupport, Revalidation, Stage,
    StageIdentities, StageIdentity, StageStatus,
};

type Versions = BTreeMap<Stage, String>;
type Table = Vec<(String, String)>;

fn b(i: u8) -> Branch {
    Branch::new(i).unwrap()
}

fn native_versions() -> Versions {
    let mut v = BTreeMap::new();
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
        Stage::LearnerFoldsRng,
        Stage::Utility,
        Stage::Identification,
        Stage::ScoreArtifact,
        Stage::Law,
        Stage::Decision,
    ] {
        v.insert(stage, "v1".to_string());
    }
    v
}

/// Native branch plus two independent external studies, each with a provider request and prior.
fn full_versions() -> Versions {
    let mut v = native_versions();
    for i in 0..2 {
        for stage in [Stage::ExternalStudy(b(i)), Stage::ProviderRequest(b(i)), Stage::Prior(b(i))]
        {
            v.insert(stage, "v1".to_string());
        }
    }
    v
}

fn identities(v: &Versions) -> StageIdentities {
    let mut ids = StageIdentities::new();
    for (stage, version) in v {
        ids.set(*stage, StageIdentity::of(&stage.label(), &[version.as_bytes()]));
    }
    ids
}

fn bump(v: &Versions, stage: Stage) -> Versions {
    let mut out = v.clone();
    out.insert(stage, "v2".to_string());
    out
}

fn supported() -> RecalcCapabilities {
    RecalcCapabilities::in_process(RetargetSupport::Supported)
}

fn run(prev: &Versions, req: &Versions, caps: &RecalcCapabilities) -> RecalcPlan {
    RecalcPlan::plan(&identities(prev), &identities(req), caps)
}

fn table(plan: &RecalcPlan) -> Table {
    plan.entries().iter().map(|e| (e.stage.label(), e.status.to_string())).collect()
}

fn reused_string(stage: Stage) -> String {
    let dep =
        stage.dependencies_in(RetargetSupport::Supported, &[]).first().copied().unwrap_or(stage);
    format!("reused({dep})")
}

/// The whole expected table: every stage of `versions` reused unless overridden.
fn expected(versions: &Versions, overrides: &[(Stage, &str)]) -> Table {
    versions
        .keys()
        .map(|stage| {
            let status = overrides
                .iter()
                .find(|(s, _)| s == stage)
                .map_or_else(|| reused_string(*stage), |(_, text)| (*text).to_string());
            (stage.label(), status)
        })
        .collect()
}

fn assert_identity_consistency(
    prev: &Versions,
    req: &Versions,
    caps: &RecalcCapabilities,
    plan: &RecalcPlan,
) {
    let before = identities(prev).effective(caps.retarget);
    let after = identities(req).effective(caps.retarget);
    for entry in plan.entries() {
        assert_eq!(Some(&entry.identity), after.get(&entry.stage), "{}", entry.stage);
        let same = before.get(&entry.stage) == after.get(&entry.stage);
        match &entry.status {
            StageStatus::Reused { .. } => {
                assert!(same, "{} reused but identity changed", entry.stage);
            }
            StageStatus::Recomputed { because } if *because != ChangedDependency::FreshProcess => {
                assert!(!same, "{} recomputed but identity unchanged", entry.stage);
            }
            _ => {}
        }
    }
}

fn assert_reused_keep_identity(base: &RecalcPlan, plan: &RecalcPlan) {
    for stage in plan.reused() {
        assert_eq!(base.identity(stage), plan.identity(stage), "{stage}");
    }
}

#[test]
fn recalc_unchanged_request_reuses_every_stage() {
    let v = full_versions();
    let plan = run(&v, &v, &supported());
    assert_eq!(table(&plan), expected(&v, &[]));
    assert!(plan.recomputed().is_empty() && plan.refused().is_empty());
    assert_identity_consistency(&v, &v, &supported(), &plan);
}

#[test]
fn recalc_first_request_has_nothing_to_reuse() {
    let v = native_versions();
    let plan = RecalcPlan::plan(&StageIdentities::new(), &identities(&v), &supported());
    assert!(plan.reused().is_empty());
    assert_eq!(plan.recomputed().len(), v.len());
    assert_eq!(
        plan.status(Stage::Decision),
        Some(&StageStatus::Recomputed {
            because: ChangedDependency::Own {
                stage: Stage::Decision,
                change: antecedent_core::recalc::ChangeKind::Added,
            }
        })
    );
}

/// `(name, mutated stage, capabilities, overrides)` for in-process single-input mutations.
type MutationCase = (&'static str, Stage, RecalcCapabilities, Vec<(Stage, &'static str)>);

/// Cases that mutate the target population and the utility.
fn target_cases() -> Vec<MutationCase> {
    vec![
        (
            "utility only recomputes the decision",
            Stage::Utility,
            supported(),
            vec![
                (Stage::Utility, "recomputed(own:utility:modified)"),
                (Stage::Decision, "recomputed(upstream:utility<-utility:modified)"),
            ],
        ),
        (
            "supported target-weight change reuses frozen scores",
            Stage::TargetPopulation,
            supported(),
            vec![
                (Stage::TargetPopulation, "recomputed(own:target_population:modified)"),
                (Stage::Law, "recomputed(upstream:target_population<-target_population:modified)"),
                (Stage::Decision, "recomputed(upstream:law<-target_population:modified)"),
            ],
        ),
        (
            "undeclared retarget refits the score artifact on a target change",
            Stage::TargetPopulation,
            RecalcCapabilities::in_process(RetargetSupport::NotDeclared),
            vec![
                (Stage::TargetPopulation, "recomputed(own:target_population:modified)"),
                (
                    Stage::ScoreArtifact,
                    "recomputed(upstream:target_population<-target_population:modified)",
                ),
                (Stage::Law, "recomputed(upstream:score_artifact<-target_population:modified)"),
                (Stage::Decision, "recomputed(upstream:law<-target_population:modified)"),
            ],
        ),
        (
            "incompatible target weights are refused at the law",
            Stage::TargetPopulation,
            RecalcCapabilities::in_process(RetargetSupport::Incompatible),
            vec![
                (Stage::TargetPopulation, "recomputed(own:target_population:modified)"),
                (Stage::Law, "refused(recalc.retarget_incompatible)"),
                (Stage::Decision, "refused(recalc.blocked_by_refused_dependency[law])"),
            ],
        ),
    ]
}

/// Cases that mutate external studies, data, folds and the identified request.
fn input_cases() -> Vec<MutationCase> {
    let ext0 = Stage::ExternalStudy(b(0));
    vec![
        (
            "external study 0 invalidates only its prior, provider and the decision",
            ext0,
            supported(),
            vec![
                (ext0, "recomputed(own:external_study.0:modified)"),
                (
                    Stage::ProviderRequest(b(0)),
                    "recomputed(upstream:external_study.0<-external_study.0:modified)",
                ),
                (
                    Stage::Prior(b(0)),
                    "recomputed(upstream:external_study.0<-external_study.0:modified)",
                ),
                (Stage::Decision, "recomputed(upstream:prior.0<-external_study.0:modified)"),
            ],
        ),
        (
            "new outcomes (data snapshot) refit",
            Stage::DataSnapshot,
            supported(),
            vec![
                (Stage::DataSnapshot, "recomputed(own:data_snapshot:modified)"),
                (
                    Stage::ScoreArtifact,
                    "recomputed(upstream:data_snapshot<-data_snapshot:modified)",
                ),
                (Stage::Law, "recomputed(upstream:score_artifact<-data_snapshot:modified)"),
                (Stage::Decision, "recomputed(upstream:law<-data_snapshot:modified)"),
            ],
        ),
        (
            "changed folds or RNG refit",
            Stage::LearnerFoldsRng,
            supported(),
            vec![
                (Stage::LearnerFoldsRng, "recomputed(own:learner_folds_rng:modified)"),
                (
                    Stage::ScoreArtifact,
                    "recomputed(upstream:learner_folds_rng<-learner_folds_rng:modified)",
                ),
                (Stage::Law, "recomputed(upstream:score_artifact<-learner_folds_rng:modified)"),
                (Stage::Decision, "recomputed(upstream:law<-learner_folds_rng:modified)"),
            ],
        ),
        (
            "graph change re-identifies",
            Stage::Graph,
            supported(),
            reidentify_overrides(Stage::Graph, "graph"),
        ),
        (
            "regime change re-identifies",
            Stage::Regime,
            supported(),
            reidentify_overrides(Stage::Regime, "regime"),
        ),
        (
            "query change re-identifies",
            Stage::Query,
            supported(),
            reidentify_overrides(Stage::Query, "query"),
        ),
    ]
}

#[test]
fn recalc_mutation_tables_are_exact() {
    let mut cases = target_cases();
    cases.extend(input_cases());
    for (name, stage, caps, overrides) in cases {
        let base = if matches!(
            stage,
            Stage::ExternalStudy(_) | Stage::Graph | Stage::Query | Stage::Regime
        ) {
            full_versions()
        } else {
            native_versions()
        };
        let base_plan = run(&base, &base, &supported());
        let changed = bump(&base, stage);
        let plan = run(&base, &changed, &caps);
        assert_eq!(table(&plan), expected(&base, &overrides), "{name}");
        assert_reused_keep_identity(&base_plan, &plan);
        if caps.retarget != RetargetSupport::Incompatible {
            assert_identity_consistency(&base, &changed, &caps, &plan);
        }
    }
}

fn reidentify_overrides(stage: Stage, label: &'static str) -> Vec<(Stage, &'static str)> {
    // Leak-free static strings are required by the table, so spell each text out per label.
    let own: &'static str = match label {
        "graph" => "recomputed(own:graph:modified)",
        "regime" => "recomputed(own:regime:modified)",
        _ => "recomputed(own:query:modified)",
    };
    let ident: &'static str = match label {
        "graph" => "recomputed(upstream:graph<-graph:modified)",
        "regime" => "recomputed(upstream:regime<-regime:modified)",
        _ => "recomputed(upstream:query<-query:modified)",
    };
    let scores: &'static str = match label {
        "graph" => "recomputed(upstream:identification<-graph:modified)",
        "regime" => "recomputed(upstream:identification<-regime:modified)",
        _ => "recomputed(upstream:identification<-query:modified)",
    };
    let law: &'static str = match label {
        "graph" => "recomputed(upstream:score_artifact<-graph:modified)",
        "regime" => "recomputed(upstream:score_artifact<-regime:modified)",
        _ => "recomputed(upstream:score_artifact<-query:modified)",
    };
    let decision: &'static str = match label {
        "graph" => "recomputed(upstream:law<-graph:modified)",
        "regime" => "recomputed(upstream:law<-regime:modified)",
        _ => "recomputed(upstream:law<-query:modified)",
    };
    let mut overrides = vec![
        (stage, own),
        (Stage::Identification, ident),
        (Stage::ScoreArtifact, scores),
        (Stage::Law, law),
        (Stage::Decision, decision),
    ];
    // Both external branches are bound to the same causal request. Their data remain
    // unchanged, but their request and prior interpretation must be checked again.
    for branch in [b(0), b(1)] {
        overrides.push((Stage::ProviderRequest(branch), ident));
        overrides.push((Stage::Prior(branch), ident));
    }
    overrides
}

#[test]
fn recalc_evidence_change_reidentifies_and_rebuilds_every_prior() {
    let base = full_versions();
    let changed = bump(&base, Stage::Evidence);
    let plan = run(&base, &changed, &supported());
    let overrides = [
        (Stage::Evidence, "recomputed(own:evidence:modified)"),
        (Stage::ProviderRequest(b(0)), "recomputed(upstream:evidence<-evidence:modified)"),
        (Stage::ProviderRequest(b(1)), "recomputed(upstream:evidence<-evidence:modified)"),
        (Stage::Prior(b(0)), "recomputed(upstream:evidence<-evidence:modified)"),
        (Stage::Prior(b(1)), "recomputed(upstream:evidence<-evidence:modified)"),
        (Stage::Identification, "recomputed(upstream:evidence<-evidence:modified)"),
        (Stage::ScoreArtifact, "recomputed(upstream:identification<-evidence:modified)"),
        (Stage::Law, "recomputed(upstream:score_artifact<-evidence:modified)"),
        (Stage::Decision, "recomputed(upstream:law<-evidence:modified)"),
    ];
    assert_eq!(table(&plan), expected(&base, &overrides));
    assert_identity_consistency(&base, &changed, &supported(), &plan);
}

#[test]
fn recalc_external_requests_and_priors_bind_the_full_causal_request() {
    let base = full_versions();
    let before = run(&base, &base, &supported());
    for input in [
        Stage::Graph,
        Stage::Query,
        Stage::Regime,
        Stage::Evidence,
        Stage::SourcePopulation,
        Stage::TargetPopulation,
        Stage::TreatmentGrid,
    ] {
        let changed = bump(&base, input);
        let plan = run(&base, &changed, &supported());
        for branch in [b(0), b(1)] {
            assert!(matches!(
                plan.status(Stage::ExternalStudy(branch)),
                Some(StageStatus::Reused { .. })
            ));
            for stage in [Stage::ProviderRequest(branch), Stage::Prior(branch)] {
                assert!(
                    matches!(plan.status(stage), Some(StageStatus::Recomputed { .. })),
                    "{input}: {stage}"
                );
                assert_ne!(before.identity(stage), plan.identity(stage), "{input}: {stage}");
            }
        }
        assert_identity_consistency(&base, &changed, &supported(), &plan);
    }
}

#[test]
fn recalc_bound_score_snapshot_reuses_scores_without_claiming_supplied_data() {
    let base = native_versions();
    let resume = ResumeContext {
        portable_scores: true,
        scores_snapshot_bound: true,
        ..ResumeContext::default()
    };
    assert!(!resume.supplied_data);
    let caps = RecalcCapabilities::fresh_process(RetargetSupport::Supported, resume);
    let plan = run(&base, &base, &caps);
    assert!(plan.is_executable());
    assert!(matches!(plan.status(Stage::DataSnapshot), Some(StageStatus::Reused { .. })));
    assert!(matches!(plan.status(Stage::ScoreArtifact), Some(StageStatus::Reused { .. })));
    assert_eq!(
        plan.recomputed_computations(),
        vec![Stage::Identification, Stage::Law, Stage::Decision]
    );
    // A bound digest only supports those exact scores, not data for a refit.
    for stage in [Stage::DataSnapshot, Stage::Query, Stage::LearnerFoldsRng] {
        let changed = run(&base, &bump(&base, stage), &caps);
        assert!(!changed.is_executable(), "{stage}");
        assert!(matches!(changed.status(Stage::ScoreArtifact), Some(StageStatus::Refused { .. })));
    }
}

#[test]
fn recalc_external_study_change_leaves_unrelated_branches_identical() {
    let base = full_versions();
    let base_plan = run(&base, &base, &supported());
    let changed = bump(&base, Stage::ExternalStudy(b(0)));
    let plan = run(&base, &changed, &supported());
    for stage in [
        Stage::ExternalStudy(b(1)),
        Stage::ProviderRequest(b(1)),
        Stage::Prior(b(1)),
        Stage::Identification,
        Stage::ScoreArtifact,
        Stage::Law,
    ] {
        assert!(matches!(plan.status(stage), Some(StageStatus::Reused { .. })), "{stage}");
        assert_eq!(plan.identity(stage), base_plan.identity(stage), "{stage}");
    }
    for stage in [
        Stage::ExternalStudy(b(0)),
        Stage::ProviderRequest(b(0)),
        Stage::Prior(b(0)),
        Stage::Decision,
    ] {
        assert_ne!(plan.identity(stage), base_plan.identity(stage), "{stage}");
    }
    // Changing the other study changes the mirror-image set.
    let other = run(&base, &bump(&base, Stage::ExternalStudy(b(1))), &supported());
    assert_eq!(
        other.recomputed(),
        vec![
            Stage::ExternalStudy(b(1)),
            Stage::ProviderRequest(b(1)),
            Stage::Prior(b(1)),
            Stage::Decision
        ]
    );
}

#[test]
fn recalc_added_and_removed_external_studies_reach_only_the_decision() {
    let base = full_versions();
    let mut without = base.clone();
    for stage in [Stage::ExternalStudy(b(1)), Stage::ProviderRequest(b(1)), Stage::Prior(b(1))] {
        without.remove(&stage);
    }
    let removed = run(&base, &without, &supported());
    let overrides = [(Stage::Decision, "recomputed(upstream:prior.1<-prior.1:removed)")];
    assert_eq!(table(&removed), expected(&without, &overrides));

    let added = run(&without, &base, &supported());
    let overrides = [
        (Stage::ExternalStudy(b(1)), "recomputed(own:external_study.1:added)"),
        (Stage::ProviderRequest(b(1)), "recomputed(own:provider_request.1:added)"),
        (Stage::Prior(b(1)), "recomputed(own:prior.1:added)"),
        (Stage::Decision, "recomputed(upstream:prior.1<-prior.1:added)"),
    ];
    assert_eq!(table(&added), expected(&base, &overrides));
}

#[test]
fn recalc_off_grid_and_unsupported_requests_refuse_or_name_a_supported_route() {
    let base = full_versions();
    let cases = [
        (
            RequestSupport::OffGrid { supported_route: None },
            "refused(recalc.off_grid_request)",
            antecedent_core::reason_details::recalc::OFF_GRID_REQUEST,
            "route_not_supported",
        ),
        (
            RequestSupport::OffGrid { supported_route: Some("dose.smoothed_response".into()) },
            "refused(recalc.off_grid_request[dose.smoothed_response])",
            antecedent_core::reason_details::recalc::OFF_GRID_REQUEST,
            "route_not_supported",
        ),
        (
            RequestSupport::Unsupported { supported_route: None },
            "refused(recalc.unsupported_request)",
            antecedent_core::reason_details::recalc::UNSUPPORTED_REQUEST,
            "route_not_supported",
        ),
    ];
    for (request, grid_text, detail, code) in cases {
        let caps = RecalcCapabilities { request, ..supported() };
        let plan = run(&base, &base, &caps);
        let overrides = [
            (Stage::TreatmentGrid, grid_text),
            (
                Stage::ProviderRequest(b(0)),
                "refused(recalc.blocked_by_refused_dependency[treatment_grid])",
            ),
            (
                Stage::ProviderRequest(b(1)),
                "refused(recalc.blocked_by_refused_dependency[treatment_grid])",
            ),
            (Stage::Prior(b(0)), "refused(recalc.blocked_by_refused_dependency[treatment_grid])"),
            (Stage::Prior(b(1)), "refused(recalc.blocked_by_refused_dependency[treatment_grid])"),
            (Stage::ScoreArtifact, "refused(recalc.blocked_by_refused_dependency[treatment_grid])"),
            (Stage::Law, "refused(recalc.blocked_by_refused_dependency[score_artifact])"),
            (Stage::Decision, "refused(recalc.blocked_by_refused_dependency[law])"),
        ];
        assert_eq!(table(&plan), expected(&base, &overrides));
        let (stage, reason) = plan.first_refusal().unwrap();
        assert_eq!(stage, Stage::TreatmentGrid);
        assert_eq!(reason.detail(), detail);
        assert_eq!(reason.reason_code(), code);
        assert!(!plan.is_executable());
    }
}

#[test]
fn recalc_every_refusal_detail_is_a_namespaced_literal_with_a_registered_code() {
    let reasons = [
        RefusalReason::Unavailable { missing: MissingDependency::Fit },
        RefusalReason::Unavailable { missing: MissingDependency::Data },
        RefusalReason::Unavailable { missing: MissingDependency::Provider },
        RefusalReason::OffGrid { supported_route: None },
        RefusalReason::Unsupported { supported_route: None },
        RefusalReason::RetargetIncompatible,
        RefusalReason::Blocked { by: Stage::Law },
    ];
    for reason in reasons {
        let detail = reason.detail();
        let (namespace, name) = detail.split_once('.').unwrap();
        assert_eq!(namespace, "recalc");
        assert!(name.chars().all(|c| c.is_ascii_lowercase() || c == '_'), "{detail}");
        assert!(is_registered(reason.reason_code()), "{}", reason.reason_code());
    }
}

fn fresh(retarget: RetargetSupport, resume: ResumeContext) -> RecalcCapabilities {
    RecalcCapabilities::fresh_process(retarget, resume)
}

#[test]
fn recalc_an_ordinary_loaded_result_never_claims_reuse_of_a_derived_stage() {
    let v = full_versions();
    let caps = fresh(RetargetSupport::Supported, ResumeContext::default());
    let plan = run(&v, &v, &caps);
    let overrides = [
        (Stage::DataSnapshot, "refused(recalc.unavailable_data)"),
        (Stage::ProviderRequest(b(0)), "refused(recalc.unavailable_provider)"),
        (Stage::ProviderRequest(b(1)), "refused(recalc.unavailable_provider)"),
        (Stage::Prior(b(0)), "recomputed(fresh_process)"),
        (Stage::Prior(b(1)), "recomputed(fresh_process)"),
        (Stage::Identification, "recomputed(fresh_process)"),
        (Stage::ScoreArtifact, "refused(recalc.unavailable_fit)"),
        (Stage::Law, "refused(recalc.blocked_by_refused_dependency[score_artifact])"),
        (Stage::Decision, "refused(recalc.blocked_by_refused_dependency[law])"),
    ];
    assert_eq!(table(&plan), expected(&v, &overrides));
    for entry in plan.entries() {
        if !entry.stage.is_input() {
            assert!(
                !matches!(entry.status, StageStatus::Reused { .. }),
                "{} claimed reuse in a fresh process",
                entry.stage
            );
        }
    }
    let (_, reason) = plan.first_refusal().unwrap();
    assert_eq!(reason, RefusalReason::Unavailable { missing: MissingDependency::Data });
}

#[test]
fn recalc_supplied_data_resumes_by_recomputing_and_a_missing_callback_blocks_the_decision() {
    let v = full_versions();
    let resume = ResumeContext { supplied_data: true, ..ResumeContext::default() };
    let plan = run(&v, &v, &fresh(RetargetSupport::Supported, resume));
    let overrides = [
        (Stage::ProviderRequest(b(0)), "refused(recalc.unavailable_provider)"),
        (Stage::ProviderRequest(b(1)), "refused(recalc.unavailable_provider)"),
        (Stage::Prior(b(0)), "recomputed(fresh_process)"),
        (Stage::Prior(b(1)), "recomputed(fresh_process)"),
        (Stage::Identification, "recomputed(fresh_process)"),
        (Stage::ScoreArtifact, "recomputed(fresh_process)"),
        (Stage::Law, "recomputed(fresh_process)"),
        // The first refused edge of the decision in declared order is the missing callback.
        (Stage::Decision, "refused(recalc.blocked_by_refused_dependency[provider_request.0])"),
    ];
    assert_eq!(table(&plan), expected(&v, &overrides));

    let resume =
        ResumeContext { supplied_data: true, supplied_provider: true, ..ResumeContext::default() };
    let plan = run(&v, &v, &fresh(RetargetSupport::Supported, resume));
    for entry in plan.entries() {
        let derived = !entry.stage.is_input();
        assert_eq!(
            matches!(entry.status, StageStatus::Recomputed { .. }),
            derived,
            "{}",
            entry.stage
        );
    }
    assert!(plan.is_executable());
}

#[test]
fn recalc_portable_scores_resume_without_data_but_never_reuse_the_law_or_decision() {
    let v = native_versions();
    let resume = ResumeContext { portable_scores: true, ..ResumeContext::default() };
    let plan = run(&v, &v, &fresh(RetargetSupport::Supported, resume));
    let overrides = [
        (Stage::DataSnapshot, "refused(recalc.unavailable_data)"),
        (Stage::Identification, "recomputed(fresh_process)"),
        (Stage::Law, "recomputed(fresh_process)"),
        (Stage::Decision, "recomputed(fresh_process)"),
    ];
    assert_eq!(table(&plan), expected(&v, &overrides));

    // Portable scores do not survive changed folds without data to refit on.
    let changed = bump(&v, Stage::LearnerFoldsRng);
    let plan = run(&v, &changed, &fresh(RetargetSupport::Supported, resume));
    assert_eq!(
        plan.status(Stage::ScoreArtifact),
        Some(&StageStatus::Refused {
            reason: RefusalReason::Unavailable { missing: MissingDependency::Data }
        })
    );

    // A compatible target change still reweights portable scores.
    let retargeted = bump(&v, Stage::TargetPopulation);
    let plan = run(&v, &retargeted, &fresh(RetargetSupport::Supported, resume));
    assert_eq!(
        plan.status(Stage::ScoreArtifact),
        Some(&StageStatus::Reused { dependency: Stage::Identification })
    );
    assert_eq!(
        plan.status(Stage::Law),
        Some(&StageStatus::Recomputed {
            because: ChangedDependency::Upstream {
                via: Stage::TargetPopulation,
                origin: Stage::TargetPopulation,
                change: antecedent_core::recalc::ChangeKind::Modified,
            }
        })
    );
}

#[test]
fn recalc_missing_fit_and_snapshot_name_the_specific_dependency() {
    let v = native_versions();
    let cases = [
        (ResumeContext::default(), MissingDependency::Fit),
        (ResumeContext { portable_fit: true, ..ResumeContext::default() }, MissingDependency::Data),
    ];
    for (resume, missing) in cases {
        let plan = run(&v, &v, &fresh(RetargetSupport::Supported, resume));
        assert_eq!(
            plan.status(Stage::ScoreArtifact),
            Some(&StageStatus::Refused { reason: RefusalReason::Unavailable { missing } })
        );
        assert_eq!(
            plan.status(Stage::DataSnapshot),
            Some(&StageStatus::Refused {
                reason: RefusalReason::Unavailable { missing: MissingDependency::Data }
            })
        );
    }
    // A fit with supplied data is rebuilt, not reused.
    let resume =
        ResumeContext { portable_fit: true, supplied_data: true, ..ResumeContext::default() };
    let plan = run(&v, &v, &fresh(RetargetSupport::Supported, resume));
    assert_eq!(
        plan.status(Stage::ScoreArtifact),
        Some(&StageStatus::Recomputed { because: ChangedDependency::FreshProcess })
    );
}

#[test]
fn recalc_identity_is_canonical_and_order_independent() {
    assert_ne!(StageIdentity::of("x", &[b"ab", b"c"]), StageIdentity::of("x", &[b"a", b"bc"]));
    assert_ne!(StageIdentity::of("x", &[b"a"]), StageIdentity::of("y", &[b"a"]));
    assert!(!StageIdentity::of("x", &[]).is_absent());
    assert!(StageIdentity::ABSENT.is_absent());
    assert_eq!(StageIdentity::of("x", &[b"a"]).to_hex().len(), 64);

    let v = full_versions();
    let forward = identities(&v);
    let mut backward = StageIdentities::new();
    for (stage, version) in v.iter().rev() {
        backward.set(*stage, StageIdentity::of(&stage.label(), &[version.as_bytes()]));
    }
    assert_eq!(forward, backward);
    let a = RecalcPlan::plan(&forward, &forward, &supported());
    let c = RecalcPlan::plan(&backward, &backward, &supported());
    assert_eq!(a.canonical_identity(), c.canonical_identity());
    let changed = run(&v, &bump(&v, Stage::Utility), &supported());
    assert_ne!(a.canonical_identity(), changed.canonical_identity());
    // The retarget support is part of an effective identity: it changes which stages a target
    // change reaches.
    let supported_ids = forward.effective(RetargetSupport::Supported);
    let undeclared_ids = forward.effective(RetargetSupport::NotDeclared);
    assert_eq!(supported_ids.get(&Stage::Graph), undeclared_ids.get(&Stage::Graph));
    assert_ne!(supported_ids.get(&Stage::ScoreArtifact), undeclared_ids.get(&Stage::ScoreArtifact));
}

#[test]
fn recalc_branch_ordinals_are_not_capped_at_eight() {
    assert!(Branch::new(0).is_some());
    assert!(Branch::new(8).is_some());
    assert_eq!(Branch::new(255).unwrap().ordinal(), 255);
    assert_eq!(Branch::new(3).unwrap().ordinal(), 3);
    assert_eq!(Branch::at(u32::MAX).ordinal(), u32::MAX);
    assert_eq!(Branch::at(8), Branch::new(8).unwrap());
    let boundary = Boundary::InProcess;
    assert_eq!(supported().boundary, boundary);
}

#[test]
#[allow(deprecated, reason = "the deprecated accessor saturates")]
fn recalc_branch_index_accessor_saturates_at_a_byte() {
    assert_eq!(Branch::at(3).index(), 3);
    assert_eq!(Branch::at(255).index(), 255);
    assert_eq!(Branch::at(300).index(), 255);
}

/// The workflow with `branches` external studies, each with a provider request and a prior.
fn branched_versions(branches: u32) -> Versions {
    let mut v = native_versions();
    for i in 0..branches {
        for stage in [
            Stage::ExternalStudy(Branch::at(i)),
            Stage::ProviderRequest(Branch::at(i)),
            Stage::Prior(Branch::at(i)),
        ] {
            v.insert(stage, "v1".to_string());
        }
    }
    v
}

/// Today's effective-identity rule, written out independently of the library: the decision
/// rests on a fixed prelude of the prior and provider request of each of the first eight
/// branches, declared or not, and nothing else.
fn legacy_effective(
    ids: &StageIdentities,
    retarget: RetargetSupport,
) -> BTreeMap<Stage, StageIdentity> {
    let mut out: BTreeMap<Stage, StageIdentity> = BTreeMap::new();
    for stage in Stage::universe(8) {
        if !ids.contains(stage) {
            continue;
        }
        let dependencies = if stage == Stage::Decision {
            let mut deps = vec![Stage::Law, Stage::Utility, Stage::Calibration, Stage::Coupling];
            for i in 0..8 {
                deps.push(Stage::Prior(Branch::at(i)));
                deps.push(Stage::ProviderRequest(Branch::at(i)));
            }
            deps
        } else {
            stage.dependencies_in(retarget, &[])
        };
        let mut parts: Vec<Vec<u8>> = vec![ids.own(stage).as_bytes().to_vec()];
        for dep in dependencies {
            if dep.is_standing() && !ids.contains(dep) {
                continue;
            }
            let id = out.get(&dep).copied().unwrap_or(StageIdentity::ABSENT);
            parts.push(dep.label().into_bytes());
            parts.push(id.as_bytes().to_vec());
        }
        let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        out.insert(stage, StageIdentity::of(&stage.label(), &refs));
    }
    out
}

#[test]
fn recalc_plans_with_many_branches_enumerate_in_canonical_order() {
    for branches in [9_u32, 17, 100] {
        let v = branched_versions(branches);
        let plan = run(&v, &v, &supported());
        let stages: Vec<Stage> = plan.entries().iter().map(|e| e.stage).collect();
        let canonical: Vec<Stage> =
            Stage::universe(branches).into_iter().filter(|s| v.contains_key(s)).collect();
        assert_eq!(stages, canonical, "{branches} branches");
        assert_eq!(stages.len(), 15 + 3 * branches as usize);
        assert!(plan.is_executable() && plan.recomputed().is_empty(), "{branches} branches");
        for entry in plan.entries() {
            assert_eq!(plan.status(entry.stage), Some(&entry.status));
            assert_eq!(plan.identity(entry.stage), Some(entry.identity));
        }
        // The last branch's chain, beyond the legacy prelude, reaches the decision.
        let last = Branch::at(branches - 1);
        let bumped = bump(&v, Stage::ExternalStudy(last));
        let changed = run(&v, &bumped, &supported());
        assert_identity_consistency(&v, &bumped, &supported(), &changed);
        let table = table(&changed);
        let find = |label: &str| table.iter().find(|(l, _)| l == label).map(|(_, s)| s.clone());
        let tag = branches - 1;
        assert_eq!(
            find("decision").as_deref(),
            Some(
                format!("recomputed(upstream:prior.{tag}<-external_study.{tag}:modified)").as_str()
            )
        );
        assert_eq!(
            find("prior.0").as_deref(),
            Some("reused(external_study.0)"),
            "an unrelated branch stays reused"
        );
    }
}

#[test]
fn recalc_declared_stage_order_is_the_canonical_order_for_any_ordinal() {
    let v = branched_versions(100);
    let ids = identities(&v);
    let declared: Vec<Stage> = ids.stages().collect();
    let mut sorted = declared.clone();
    sorted.sort();
    assert_eq!(declared, sorted);
    let universe = Stage::universe(100);
    let positions: Vec<usize> =
        declared.iter().map(|s| universe.iter().position(|u| u == s).unwrap()).collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]));
    // The enumeration is deterministic: the same universe twice, and 8 branches is the legacy one.
    assert_eq!(Stage::universe(8).len(), 14 + 4 * 8 + 4);
    assert_eq!(Stage::universe(0).len(), 18);
    assert_eq!(Stage::universe(8), Stage::universe(8));
}

#[test]
fn recalc_effective_identities_up_to_eight_branches_equal_the_legacy_rule() {
    for branches in 0..=8_u32 {
        for standing in [false, true] {
            let mut ids = identities(&branched_versions(branches));
            if standing {
                ids.set_calibration(&CalibrationInput::PointOnly);
                ids.set_coupling(&CouplingInput::DeclaredIndependent);
                ids.set_provider_standing(Branch::at(0), &ProviderStandingInput::Unverified);
                if branches > 1 {
                    ids.set_provider_standing(Branch::at(1), &ProviderStandingInput::Revoked);
                }
            }
            for retarget in [
                RetargetSupport::Supported,
                RetargetSupport::NotDeclared,
                RetargetSupport::Incompatible,
            ] {
                assert_eq!(
                    ids.effective(retarget),
                    legacy_effective(&ids, retarget),
                    "{branches} branches, standing {standing}"
                );
            }
        }
    }
    // A sparse set that skips ordinals below eight is also the legacy rule.
    let mut ids = identities(&native_versions());
    for i in [1_u32, 4, 7] {
        let ordinal = u8::try_from(i).expect("the ordinals in this fixture are below eight");
        ids.set(Stage::Prior(Branch::at(i)), StageIdentity::of("prior", &[&[ordinal]]));
    }
    assert_eq!(
        ids.effective(RetargetSupport::Supported),
        legacy_effective(&ids, RetargetSupport::Supported)
    );
}

#[test]
fn recalc_decision_identity_depends_on_branches_beyond_the_prelude() {
    let eight = identities(&branched_versions(8));
    let nine = identities(&branched_versions(9));
    let decision =
        |ids: &StageIdentities| ids.effective(RetargetSupport::Supported)[&Stage::Decision];
    assert_ne!(decision(&eight), decision(&nine));
    assert_eq!(
        decision(&eight),
        legacy_effective(&eight, RetargetSupport::Supported)[&Stage::Decision]
    );
    // A ninth branch is not hidden by the legacy rule: it differs from the legacy value.
    assert_ne!(
        decision(&nine),
        legacy_effective(&nine, RetargetSupport::Supported)[&Stage::Decision]
    );
}

#[test]
fn recalc_decision_identity_separates_ordinals_and_members_beyond_the_prelude() {
    let own = StageIdentity::of("own", &[b"x"]);
    let with = |stages: &[Stage]| {
        let mut ids = identities(&native_versions());
        for stage in stages {
            ids.set(*stage, own);
        }
        ids.effective(RetargetSupport::Supported)[&Stage::Decision]
    };
    let (b8, b9) = (Branch::at(8), Branch::at(9));
    let prior8 = with(&[Stage::Prior(b8)]);
    let request8 = with(&[Stage::ProviderRequest(b8)]);
    let prior9 = with(&[Stage::Prior(b9)]);
    let both8 = with(&[Stage::Prior(b8), Stage::ProviderRequest(b8)]);
    let none = with(&[]);
    let all = [prior8, request8, prior9, both8, none];
    for (i, a) in all.iter().enumerate() {
        for other in &all[i + 1..] {
            assert_ne!(a, other);
        }
    }
    // Branches 8 and 9 in either declaration order are one workflow.
    assert_eq!(
        with(&[Stage::Prior(b8), Stage::Prior(b9)]),
        with(&[Stage::Prior(b9), Stage::Prior(b8)])
    );
    // A removed ninth branch is a withdrawn input to the decision, not a silent drop.
    let before = identities(&branched_versions(9));
    let after = identities(&branched_versions(8));
    let plan = RecalcPlan::plan(&before, &after, &supported());
    assert!(matches!(
        plan.status(Stage::Decision),
        Some(StageStatus::Recomputed {
            because: ChangedDependency::Upstream {
                change: antecedent_core::recalc::ChangeKind::Removed,
                ..
            }
        })
    ));
}

#[test]
fn recalc_stage_labels_round_trip_for_any_ordinal_and_refuse_malformed_ones() {
    for ordinal in [0_u32, 7, 8, 100, u32::MAX] {
        let branch = Branch::at(ordinal);
        for stage in [
            Stage::ExternalStudy(branch),
            Stage::ProviderStanding(branch),
            Stage::ProviderRequest(branch),
            Stage::Prior(branch),
        ] {
            assert_eq!(Stage::from_label(&stage.label()), Some(stage), "{stage}");
        }
    }
    for stage in Stage::universe(8) {
        assert_eq!(Stage::from_label(&stage.label()), Some(stage));
    }
    assert_eq!(
        Stage::from_label("external_study.4294967295").map(Stage::label).as_deref(),
        Some("external_study.4294967295")
    );
    for bad in [
        "external_study.01",
        "external_study.-1",
        "external_study.+1",
        "external_study.4294967296",
        "external_study.",
        "external_study",
        "external_study.1.2",
        "external_study. 1",
        "unknown.1",
        "graph.0",
        "",
    ] {
        assert_eq!(Stage::from_label(bad), None, "{bad:?}");
    }
}

/// Native branch plus one declared standing input of each kind and two providers.
fn standing_versions() -> Versions {
    let mut v = full_versions();
    for stage in [
        Stage::Calibration,
        Stage::Representation,
        Stage::Coupling,
        Stage::ProviderStanding(b(0)),
        Stage::ProviderStanding(b(1)),
    ] {
        v.insert(stage, "v1".to_string());
    }
    v
}

fn classes(plan: &RecalcPlan) -> BTreeMap<String, Revalidation> {
    plan.entries().iter().map(|e| (e.stage.label(), e.status.revalidation())).collect()
}

fn with_class(plan: &RecalcPlan, class: Revalidation) -> Vec<String> {
    classes(plan).into_iter().filter(|(_, c)| *c == class).map(|(s, _)| s).collect()
}

#[test]
fn undeclared_standing_inputs_do_not_reseal_existing_identities() {
    let ids = identities(&full_versions());
    let effective = ids.effective(RetargetSupport::Supported);
    // Oracle: the law's identity is the digest of its label, own digest and exactly the two
    // dependencies a workflow without standing inputs always had.
    let score = effective[&Stage::ScoreArtifact];
    let target = effective[&Stage::TargetPopulation];
    let law_own = ids.own(Stage::Law);
    let by_hand = StageIdentity::of(
        "law",
        &[
            law_own.as_bytes(),
            b"score_artifact",
            score.as_bytes(),
            b"target_population",
            target.as_bytes(),
        ],
    );
    assert_eq!(effective[&Stage::Law], by_hand);
    // Declaring the standing input is a visible, deliberate change of the identity.
    let mut declared = ids.clone();
    declared.set_calibration(&CalibrationInput::PointOnly);
    let after = declared.effective(RetargetSupport::Supported);
    assert_ne!(after[&Stage::Law], effective[&Stage::Law]);
    assert_ne!(after[&Stage::Decision], effective[&Stage::Decision]);
    assert_eq!(after[&Stage::Identification], effective[&Stage::Identification]);
    assert_eq!(after[&Stage::ScoreArtifact], effective[&Stage::ScoreArtifact]);
    // A supported retarget keeps the frozen scores off the target. Declaring the
    // route unsupported puts the target edge back. Incompatibility does not.
    let not_declared = ids.effective(RetargetSupport::NotDeclared);
    let incompatible = ids.effective(RetargetSupport::Incompatible);
    let score_identity = |eff: &BTreeMap<Stage, StageIdentity>, include_target: bool| {
        let mut parts = vec![ids.own(Stage::ScoreArtifact).as_bytes().to_vec()];
        let mut push = |stage: Stage| {
            parts.push(stage.label().into_bytes());
            parts.push(eff[&stage].as_bytes().to_vec());
        };
        for stage in [
            Stage::Identification,
            Stage::DataSnapshot,
            Stage::RowDesign,
            Stage::TreatmentGrid,
            Stage::LearnerFoldsRng,
            Stage::SourcePopulation,
        ] {
            push(stage);
        }
        if include_target {
            push(Stage::TargetPopulation);
        }
        let refs: Vec<&[u8]> = parts.iter().map(Vec::as_slice).collect();
        StageIdentity::of("score_artifact", &refs)
    };
    assert_eq!(effective[&Stage::ScoreArtifact], score_identity(&effective, false));
    assert_eq!(not_declared[&Stage::ScoreArtifact], score_identity(&not_declared, true));
    assert_ne!(effective[&Stage::ScoreArtifact], not_declared[&Stage::ScoreArtifact]);
    assert_eq!(incompatible[&Stage::ScoreArtifact], effective[&Stage::ScoreArtifact]);
    assert_eq!(not_declared[&Stage::Identification], effective[&Stage::Identification]);
}

#[test]
fn a_changed_calibration_record_recomputes_law_and_decision_only() {
    let prev = standing_versions();
    let req = bump(&prev, Stage::Calibration);
    let plan = run(&prev, &req, &supported());
    assert_eq!(
        table(&plan),
        expected(
            &req,
            &[
                (Stage::Calibration, "recomputed(own:calibration:modified)"),
                (Stage::Law, "recomputed(upstream:calibration<-calibration:modified)"),
                (Stage::Decision, "recomputed(upstream:law<-calibration:modified)"),
            ]
        )
    );
    assert_identity_consistency(&prev, &req, &supported(), &plan);
    // the siblings that do not read the calibration keep their support
    for stage in [Stage::Identification, Stage::ScoreArtifact, Stage::Prior(b(0))] {
        assert_eq!(plan.revalidation(stage), Some(Revalidation::StillValid), "{stage}");
    }
    assert_eq!(plan.revalidation(Stage::Law), Some(Revalidation::Recompute));
}

#[test]
fn a_calibration_record_that_is_gone_withdraws_what_rested_on_it() {
    let prev = standing_versions();
    let mut req = prev.clone();
    req.remove(&Stage::Calibration);
    let plan = run(&prev, &req, &supported());
    assert_eq!(plan.status(Stage::Calibration), None);
    assert_eq!(
        plan.status(Stage::Law).map(ToString::to_string).as_deref(),
        Some("recomputed(upstream:calibration<-calibration:removed)")
    );
    assert_eq!(with_class(&plan, Revalidation::Withdrawn), vec!["decision", "law"]);
    assert_eq!(plan.revalidation(Stage::ScoreArtifact), Some(Revalidation::StillValid));
    // a numerical change of the same record is not a withdrawal
    let changed = run(&prev, &bump(&prev, Stage::Calibration), &supported());
    assert!(with_class(&changed, Revalidation::Withdrawn).is_empty());
}

#[test]
fn a_removed_input_withdraws_its_dependents_beside_an_earlier_numerical_change() {
    // The law reads the scores before the calibration record: a change to the scores
    // and a calibration record that is gone must still withdraw the law and the decision,
    // never read the withdrawal as the scores' recomputation.
    let prev = standing_versions();
    let mut req = bump(&prev, Stage::ScoreArtifact);
    req.remove(&Stage::Calibration);
    let plan = run(&prev, &req, &supported());
    assert_eq!(
        plan.status(Stage::Law).map(ToString::to_string).as_deref(),
        Some("recomputed(upstream:calibration<-calibration:removed)")
    );
    assert_eq!(with_class(&plan, Revalidation::Withdrawn), vec!["decision", "law"]);
    // Without the removal the first change still names the recomputation.
    let numerical = run(&prev, &bump(&prev, Stage::ScoreArtifact), &supported());
    assert!(with_class(&numerical, Revalidation::Withdrawn).is_empty());
}

#[test]
fn the_first_change_rule_replays_recorded_plans_and_agrees_without_a_removal() {
    let prev = standing_versions();
    let mut req = bump(&prev, Stage::ScoreArtifact);
    req.remove(&Stage::Calibration);
    let legacy = RecalcPlan::plan_with_rule(
        &identities(&prev),
        &identities(&req),
        &supported(),
        PlannerRule::FirstChange,
    );
    assert_eq!(
        legacy.status(Stage::Law).map(ToString::to_string).as_deref(),
        Some("recomputed(upstream:score_artifact<-score_artifact:modified)")
    );
    assert!(with_class(&legacy, Revalidation::Withdrawn).is_empty());
    assert_eq!(
        RecalcPlan::plan_with_rule(
            &identities(&prev),
            &identities(&req),
            &supported(),
            PlannerRule::RemovalFirst
        ),
        run(&prev, &req, &supported())
    );
    // The rules agree on every plan without a removal and on a removal alone.
    let mut removed = prev.clone();
    removed.remove(&Stage::Calibration);
    for requested in [bump(&prev, Stage::ScoreArtifact), bump(&prev, Stage::Utility), removed] {
        assert_eq!(
            RecalcPlan::plan_with_rule(
                &identities(&prev),
                &identities(&requested),
                &supported(),
                PlannerRule::FirstChange
            ),
            run(&prev, &requested, &supported())
        );
    }
    assert_eq!(PlannerRule::default(), PlannerRule::RemovalFirst);
    for rule in [PlannerRule::FirstChange, PlannerRule::RemovalFirst] {
        assert_eq!(PlannerRule::from_wire(rule.as_str()), Some(rule));
    }
}

#[test]
fn a_representation_version_change_flows_through_scores_law_and_decision() {
    let prev = standing_versions();
    let req = bump(&prev, Stage::Representation);
    let plan = run(&prev, &req, &supported());
    assert_eq!(
        table(&plan),
        expected(
            &req,
            &[
                (Stage::Representation, "recomputed(own:representation:modified)"),
                (
                    Stage::ScoreArtifact,
                    "recomputed(upstream:representation<-representation:modified)"
                ),
                (Stage::Law, "recomputed(upstream:score_artifact<-representation:modified)"),
                (Stage::Decision, "recomputed(upstream:law<-representation:modified)"),
            ]
        )
    );
    assert_identity_consistency(&prev, &req, &supported(), &plan);
    assert_eq!(plan.revalidation(Stage::Identification), Some(Revalidation::StillValid));
}

#[test]
fn a_provider_standing_change_reaches_only_that_provider_and_the_decision() {
    let prev = standing_versions();
    let req = bump(&prev, Stage::ProviderStanding(b(0)));
    let plan = run(&prev, &req, &supported());
    assert_eq!(
        table(&plan),
        expected(
            &req,
            &[
                (Stage::ProviderStanding(b(0)), "recomputed(own:provider_standing.0:modified)"),
                (
                    Stage::ProviderRequest(b(0)),
                    "recomputed(upstream:provider_standing.0<-provider_standing.0:modified)"
                ),
                (
                    Stage::Prior(b(0)),
                    "recomputed(upstream:provider_standing.0<-provider_standing.0:modified)"
                ),
                (Stage::Decision, "recomputed(upstream:prior.0<-provider_standing.0:modified)"),
            ]
        )
    );
    assert_identity_consistency(&prev, &req, &supported(), &plan);
    assert_eq!(plan.revalidation(Stage::ProviderRequest(b(1))), Some(Revalidation::StillValid));
    assert_eq!(plan.revalidation(Stage::Law), Some(Revalidation::StillValid));
}

#[test]
fn a_coupling_change_recomputes_law_and_decision() {
    let prev = standing_versions();
    let req = bump(&prev, Stage::Coupling);
    let plan = run(&prev, &req, &supported());
    assert_eq!(plan.revalidation(Stage::Law), Some(Revalidation::Recompute));
    assert_eq!(plan.revalidation(Stage::Decision), Some(Revalidation::Recompute));
    assert_eq!(plan.revalidation(Stage::ScoreArtifact), Some(Revalidation::StillValid));
    assert_eq!(plan.revalidation(Stage::Calibration), Some(Revalidation::StillValid));
}

#[test]
fn refused_and_fresh_process_statuses_classify_in_the_same_vocabulary() {
    let prev = standing_versions();
    let caps =
        RecalcCapabilities::fresh_process(RetargetSupport::Supported, ResumeContext::default());
    let plan = RecalcPlan::plan(&identities(&prev), &identities(&prev), &caps);
    // nothing was supplied: the provider requests are refused, which is a withdrawal; a derived
    // stage that merely does not exist in this process recomputes
    assert_eq!(plan.revalidation(Stage::ProviderRequest(b(0))), Some(Revalidation::Withdrawn));
    assert_eq!(plan.revalidation(Stage::Graph), Some(Revalidation::StillValid));
    assert_eq!(Revalidation::from_name("withdrawn"), Some(Revalidation::Withdrawn));
    assert_eq!(Revalidation::StillValid.worst(Revalidation::Recompute), Revalidation::Recompute);
    let id = StageIdentity::of("x", &[b"a"]);
    assert_eq!(id.revalidation_since(Some(id)), Revalidation::StillValid);
    assert_eq!(id.revalidation_since(None), Revalidation::Recompute);
    assert_eq!(
        id.revalidation_since(Some(StageIdentity::of("x", &[b"b"]))),
        Revalidation::Recompute
    );
}

#[test]
fn standing_input_identities_are_typed_and_domain_separated() {
    let a = StageIdentity::of("record", &[b"a"]);
    let c = StageIdentity::of("coordinate", &[b"c"]);
    let other = StageIdentity::of("record", &[b"b"]);
    let held = CalibrationInput::Held { record: a, coordinate: c }.identity();
    let all = [
        CalibrationInput::NotMeasured.identity(),
        CalibrationInput::PointOnly.identity(),
        held,
        CalibrationInput::Held { record: other, coordinate: c }.identity(),
        CalibrationInput::Held { record: a, coordinate: a }.identity(),
        CalibrationInput::Withdrawn { record: a }.identity(),
    ];
    for (i, x) in all.iter().enumerate() {
        for y in &all[i + 1..] {
            assert_ne!(x, y);
        }
    }
    assert_eq!(held, CalibrationInput::Held { record: a, coordinate: c }.identity());
    // the same variant label in another domain is another identity
    assert_ne!(CalibrationInput::PointOnly.identity(), CouplingInput::None.identity());
    assert_ne!(
        CouplingInput::SharedExogenous { source: a }.identity(),
        CouplingInput::AlignedJoint { alignment: a }.identity()
    );
    assert_ne!(
        RepresentationInput::new("ab", "c").identity(),
        RepresentationInput::new("a", "bc").identity()
    );
    let verified = ProviderStandingInput::Verified { level: "attested".to_string(), receipt: a };
    assert_ne!(verified.identity(b(0)), verified.identity(b(1)));
    assert_ne!(verified.identity(b(0)), ProviderStandingInput::Unverified.identity(b(0)));
    assert_ne!(
        ProviderStandingInput::Revoked.identity(b(0)),
        ProviderStandingInput::Unverified.identity(b(0))
    );
}
