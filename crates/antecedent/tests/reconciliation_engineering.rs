//! Engineering tests of probabilistic reconciliation composed with the nowcast route.
//!
//! # The hand case
//!
//! Two latent random walks `a` and `b` on a clock of one period, `a_0, b_0 ~ N(0, 1)`
//! independent, each observed once with noise of variance 1: `y_a = 1`, `y_b = 3`. The posterior
//! of each is `N(y / 2, 1 / 2)`, independent: `a ~ N(0.5, 0.5)`, `b ~ N(1.5, 0.5)`. The targets
//! are `total = a + b` (mean 2, variance 1, covariance with `a` and with `b` equal to 0.5), `a`
//! and `b`. The declared structure is `total = a + b` over the bottom series `a`, `b`.
//!
//! The base law is already coherent in distribution but its independent-per-coordinate sampling
//! error is not zero draw by draw, so reconciliation changes the draws: every reconciled draw
//! must satisfy `total = a + b` to rounding.

use antecedent::Study;
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastArtifactWire, NowcastDeclaration,
    NowcastScope, NowcastTarget, ObservedSeries, ReconciliationDeclaration, StateSpaceDeclaration,
    StructureRow, TargetTerm, WindowKind, consume_in, details, reconcile_nowcast,
};
use antecedent_core::ExecutionContext;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn observed(name: &str, latent: &str, value: f64) -> ObservedSeries {
    ObservedSeries {
        name: name.into(),
        latent: latent.into(),
        kind: WindowKind::EndOfWindow,
        length: 1,
        stride: 1,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values: vec![Some(value)],
    }
}

fn target(name: &str, terms: &[(&str, f64)]) -> NowcastTarget {
    NowcastTarget::Weighted {
        name: name.into(),
        terms: terms
            .iter()
            .map(|(latent, weight)| TargetTerm {
                latent: (*latent).into(),
                period: 0,
                weight: *weight,
            })
            .collect(),
    }
}

fn plan(covariance: ErrorCovarianceDeclaration) -> ReconciliationDeclaration {
    ReconciliationDeclaration {
        bottom: vec!["a".into(), "b".into()],
        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
        covariance,
        draws: 64,
        seed: 11,
    }
}

fn declaration(reconciliation: Option<ReconciliationDeclaration>) -> NowcastDeclaration {
    NowcastDeclaration {
        model: StateSpaceDeclaration {
            n_states: 2,
            n_shocks: 2,
            transition: vec![1.0, 0.0, 0.0, 1.0],
            disturbance_loading: vec![1.0, 0.0, 0.0, 1.0],
            state_cov: vec![1.0, 0.0, 0.0, 1.0],
            initial_mean: vec![0.0, 0.0],
            initial_cov: vec![1.0, 0.0, 0.0, 1.0],
            state_input: vec![],
        },
        clock: 1,
        latent: vec![LatentSeries::selecting("a", 2, 0), LatentSeries::selecting("b", 2, 1)],
        observed: vec![observed("oa", "a", 1.0), observed("ob", "b", 3.0)],
        targets: vec![
            target("total", &[("a", 1.0), ("b", 1.0)]),
            target("a", &[("a", 1.0)]),
            target("b", &[("b", 1.0)]),
        ],
        scope: NowcastScope {
            population: "population".into(),
            regime: "regime".into(),
            units: "units".into(),
            intervention: "none".into(),
            evidence: vec![],
        },
        smooth: false,
        reconciliation,
    }
}

fn run(declared: &NowcastDeclaration) -> antecedent::analysis::nowcast::NowcastResult {
    Study::prepare_nowcast(declared, &ctx())
        .unwrap_or_else(|refusal| panic!("refused: {refusal}"))
        .execute(&ctx())
        .unwrap_or_else(|refusal| panic!("run refused: {refusal}"))
}

fn refusal_details(declared: &NowcastDeclaration) -> Vec<String> {
    match Study::prepare_nowcast(declared, &ctx()) {
        Ok(_) => panic!("accepted"),
        Err(refusal) => refusal.details().iter().map(|d| (*d).to_owned()).collect(),
    }
}

#[test]
fn the_predictive_law_matches_the_hand_posterior() {
    let result = run(&declaration(None));
    let mean = result.mean();
    assert!((mean[0] - 2.0).abs() < 1e-12);
    assert!((mean[1] - 0.5).abs() < 1e-12);
    assert!((mean[2] - 1.5).abs() < 1e-12);
    let cov = result.covariance();
    assert!((cov[0] - 1.0).abs() < 1e-12);
    assert!((cov[1] - 0.5).abs() < 1e-12);
    assert!((cov[2] - 0.5).abs() < 1e-12);
    assert!((cov[4] - 0.5).abs() < 1e-12);
    assert!(cov[5].abs() < 1e-12);
    assert!(result.reconciliation().is_none());
}

#[test]
fn reconciled_draws_are_exactly_coherent_and_the_lineage_names_the_base() {
    let result = run(&declaration(Some(plan(ErrorCovarianceDeclaration::Identity))));
    let reconciled = result.reconciliation().expect("a reconciliation was declared");
    assert_eq!(reconciled.row_names(), ["total", "a", "b"]);
    assert_eq!(reconciled.n_draws(), 64);
    let draws = reconciled.draws();
    let values = draws.values();
    assert_eq!(values.len(), 64 * 3);
    for row in values.chunks(3) {
        assert!((row[0] - (row[1] + row[2])).abs() < 1e-9, "{row:?}");
    }
    assert!(reconciled.coherence().max_violation() < 1e-9);

    // The reconciled law is its own law; its lineage names the base draws and the predictive
    // law they were taken from.
    assert_ne!(reconciled.law_identity(), result.law_identity());
    assert_ne!(reconciled.law_identity(), reconciled.base_law_identity());
    assert_eq!(reconciled.source_law_identity(), result.law_identity());

    // Another covariance choice is another reconciled law over the same base.
    let scaled = run(&declaration(Some(plan(ErrorCovarianceDeclaration::VarianceScaling {
        variances: vec![1.0, 0.5, 0.5],
    }))));
    let other = scaled.reconciliation().unwrap();
    assert_eq!(other.base_law_identity(), reconciled.base_law_identity());
    assert_ne!(other.law_identity(), reconciled.law_identity());
}

#[test]
fn the_reconciliation_after_the_fact_equals_the_composed_one() {
    let composed = run(&declaration(Some(plan(ErrorCovarianceDeclaration::Identity))));
    let base = run(&declaration(None));
    let after =
        reconcile_nowcast(&base, &plan(ErrorCovarianceDeclaration::Identity), &ctx()).unwrap();
    let inside = composed.reconciliation().unwrap();
    assert_eq!(after.law_identity(), inside.law_identity());
    assert_eq!(after.draws().values(), inside.draws().values());
}

#[test]
fn nowcast_then_reconcile_round_trips_through_one_artifact_and_replays_equal() {
    let result = run(&declaration(Some(plan(ErrorCovarianceDeclaration::Identity))));
    let bytes = result.export().unwrap();
    let replayed = consume_in(&bytes, &ctx()).unwrap();
    assert_eq!(replayed.plan_identity(), result.plan_identity());
    assert_eq!(replayed.law_identity(), result.law_identity());
    assert_eq!(replayed.mean(), result.mean());
    let before = result.reconciliation().unwrap();
    let after = replayed.reconciliation().unwrap();
    assert_eq!(after.law_identity(), before.law_identity());
    assert_eq!(after.draws().values(), before.draws().values());
    assert_eq!(after.base_law_identity(), before.base_law_identity());

    // A resealed edit of the stored reconciliation is not the replay.
    let mut wire = NowcastArtifactWire::of_result(&result).unwrap();
    wire.result.reconciliation.as_mut().unwrap().content_digest = "0".repeat(64);
    wire.seal = wire.expected_seal().unwrap();
    let refused = consume_in(&contained(&wire), &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_REFUSED]);
}

#[test]
fn a_structure_naming_an_unknown_or_unmatched_series_refuses() {
    let mut unknown = plan(ErrorCovarianceDeclaration::Identity);
    unknown.aggregates = vec![StructureRow::sum_of("total", &["a", "missing"])];
    assert_eq!(
        refusal_details(&declaration(Some(unknown))),
        [details::RECONCILIATION_UNKNOWN_SERIES]
    );

    // A target that is not a row of the structure.
    let mut extra = declaration(Some(plan(ErrorCovarianceDeclaration::Identity)));
    extra.targets.push(target("c", &[("a", 1.0)]));
    assert_eq!(refusal_details(&extra), [details::SERIES_MISMATCH]);
}

#[test]
fn an_incoherent_structure_refuses() {
    // A row summing nothing, and an aggregate that repeats a bottom series.
    let mut empty = plan(ErrorCovarianceDeclaration::Identity);
    empty.aggregates = vec![StructureRow::sum_of("total", &[])];
    assert_eq!(refusal_details(&declaration(Some(empty))), [details::INCOHERENT_STRUCTURE]);

    let mut none = plan(ErrorCovarianceDeclaration::Identity);
    none.aggregates = vec![];
    assert_eq!(refusal_details(&declaration(Some(none))), [details::INCOHERENT_STRUCTURE]);
}

#[test]
fn a_covariance_that_is_not_positive_definite_refuses() {
    let zero = plan(ErrorCovarianceDeclaration::VarianceScaling { variances: vec![1.0, 0.0, 1.0] });
    assert_eq!(
        refusal_details(&declaration(Some(zero))),
        [details::RECONCILIATION_COVARIANCE_NOT_PSD]
    );
}

#[test]
fn reconciliation_draw_counts_are_quoted_against_the_context() {
    let mut big = plan(ErrorCovarianceDeclaration::Identity);
    big.draws = usize::MAX / 64;
    let declared = declaration(Some(big));
    let small = ExecutionContext::for_tests(1).with_memory_limit(Some(1 << 20));
    match Study::prepare_nowcast(&declared, &small) {
        Ok(prepared) => {
            let refusal = prepared.execute(&small).err().expect("refused");
            assert_eq!(refusal.details(), [details::RESOURCE_LIMIT]);
            assert_eq!(refusal.code(), "execution_resource_limit");
        }
        Err(refusal) => assert_eq!(refusal.details(), [details::RESOURCE_LIMIT]),
    }
}

#[test]
fn a_reconciliation_after_the_fact_publishes_under_its_own_unit() {
    let base = run(&declaration(None));
    let after =
        reconcile_nowcast(&base, &plan(ErrorCovarianceDeclaration::Identity), &ctx()).unwrap();
    // The reconciliation of a law is its own unit; one declared in the nowcast plan runs under
    // the nowcast unit.
    assert_eq!(after.measurement().unit(), Some("capability:propagation_chain.law_reconciliation"));
    assert_eq!(base.measurement().unit(), Some("capability:temporal.nowcast"));
    let composed = run(&declaration(Some(plan(ErrorCovarianceDeclaration::Identity))));
    assert_eq!(composed.measurement().unit(), Some("capability:temporal.nowcast"));
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "the test compares the compiled report with the ledger origins on one fixture"
)]
fn rolling_reconciliation_checks_each_error_row_against_its_training_origin() {
    use antecedent::analysis::nowcast::reconcile_rolling_nowcast;
    use antecedent_contract::evidence_ledger::{
        EvidenceLedger, Lineage, ObservationId, RollingErrorOrigin, SourceDeclaration, SourceKind,
    };
    use antecedent_io::evidence_ledger_artifact::EvidenceLedgerArtifact;
    use antecedent_stats::result_law::{Supply, TableOperation};

    let context = ctx();
    let mut ledger = EvidenceLedger::new();
    let row = |index: u8| ObservationId::from_key("forecasts", &[index]);
    let mut observations = |label, indices: &[u8]| {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet)
                    .with_observations(indices.iter().copied().map(row)),
            )
            .unwrap()
    };
    let early_training = observations("first fit", &[0]);
    let early_test = observations("first error", &[1]);
    let later_training = observations("second fit", &[0, 1]);
    let later_test = observations("second error", &[2]);
    let last_training = observations("last fit", &[0, 1, 2]);
    let last_test = observations("last error", &[3]);
    let overlapping_test = observations("leaked first error", &[0, 4]);
    let unknown_test = ledger
        .add_source(SourceDeclaration::new("unknown test", SourceKind::ObservationSet))
        .unwrap();
    let origins = vec![
        RollingErrorOrigin { training: early_training, test: early_test },
        RollingErrorOrigin { training: later_training, test: later_test },
        RollingErrorOrigin { training: last_training, test: last_test },
    ];
    let plan = plan(ErrorCovarianceDeclaration::Shrinkage {
        names: ["total", "a", "b"].map(str::to_owned).to_vec(),
        rows: 3,
        data: vec![1.0, 2.0, -1.0, -2.0, -4.0, 3.0, 3.0, 1.0, 2.0],
    });
    let error_declaration =
        |origins| plan.covariance.rolling_error_source("rolling errors", origins).unwrap();
    let admissible = ledger.add_source(error_declaration(origins.clone())).unwrap();
    let mut leaked = origins.clone();
    leaked[0].test = overlapping_test;
    let leaked = ledger.add_source(error_declaration(leaked)).unwrap();
    let mut unknown = origins.clone();
    unknown[0].test = unknown_test;
    let unknown = ledger.add_source(error_declaration(unknown)).unwrap();

    let bytes = EvidenceLedgerArtifact::to_bytes(&ledger, &[], "rolling errors").unwrap();
    let replayed = EvidenceLedgerArtifact::from_bytes(&bytes, None).unwrap();
    let mut ledger = replayed.ledger().clone();
    let Lineage::RollingErrors { origins: recorded, .. } =
        &ledger.source(admissible).unwrap().declaration.lineage
    else {
        panic!("lost the per-origin lineage");
    };
    assert_eq!(recorded, &origins);
    assert_eq!(ledger.shared_observations(early_test, last_training).unwrap(), [row(1)]);

    // The matrix defers the overlap premise to execution because it needs the actual ledger.
    let premise = TableOperation::Reconcile.specification().groups[0]
        .premises
        .iter()
        .find(|premise| premise.id == "error_rows_overlap")
        .unwrap();
    assert_eq!(premise.supply, Supply::Evidence);
    assert_eq!(premise.check, None);

    let nowcast = run(&declaration(None));
    let accepted =
        reconcile_rolling_nowcast(&nowcast, &plan, &ledger, admissible, &context).unwrap();
    let unchecked = reconcile_nowcast(&nowcast, &plan, &context).unwrap();
    assert_eq!(accepted.rolling_error_source(), Some(admissible));
    assert_eq!(accepted.source_law_identity(), nowcast.law_identity());
    assert_eq!(accepted.draws().values(), unchecked.draws().values());
    assert_ne!(accepted.law_identity(), unchecked.law_identity());
    assert_eq!(accepted.to_wire().n_error_rows, Some(3));
    assert_eq!(
        reconcile_rolling_nowcast(&nowcast, &plan, &ledger, leaked, &context)
            .unwrap_err()
            .details(),
        [antecedent_core::reason_details::evidence_ledger::SHARED_OBSERVATIONS],
    );
    assert_eq!(
        reconcile_rolling_nowcast(&nowcast, &plan, &ledger, unknown, &context)
            .unwrap_err()
            .details(),
        [antecedent_core::reason_details::evidence_ledger::OVERLAP_UNKNOWN],
    );

    let mut edited = plan.clone();
    let ErrorCovarianceDeclaration::Shrinkage { data, .. } = &mut edited.covariance else {
        unreachable!();
    };
    data[0] += 1.0;
    assert_eq!(
        reconcile_rolling_nowcast(&nowcast, &edited, &ledger, admissible, &context)
            .unwrap_err()
            .details(),
        [antecedent_core::reason_details::evidence_ledger::LINEAGE_ROWS_MISMATCH],
    );
    ledger.withdraw_source(early_training, "retired early fit").unwrap();
    assert_eq!(
        reconcile_rolling_nowcast(&nowcast, &plan, &ledger, admissible, &context)
            .unwrap_err()
            .details(),
        [antecedent_core::reason_details::evidence_ledger::SOURCE_WITHDRAWN],
    );
}

#[test]
fn nowcast_plan_identity_matches_evidence_set_and_reconciliation_seed() {
    use std::collections::BTreeSet;
    let a = "11".repeat(32);
    let b = "22".repeat(32);
    let lists = [
        vec![],
        vec![a.clone()],
        vec![b.clone()],
        vec![a.clone(), b.clone()],
        vec![b.clone(), a.clone()],
        vec![a.clone(), a.clone()],
    ];
    let mut cases = Vec::new();
    for evidence in lists {
        for seed in [11, 12] {
            for reverse in [false, true] {
                let mut rec = plan(ErrorCovarianceDeclaration::Identity);
                rec.seed = seed;
                let mut request = declaration(Some(rec));
                request.scope.evidence = evidence.clone();
                if reverse {
                    request.latent.reverse();
                }
                let prepared = Study::prepare_nowcast(&request, &ctx()).unwrap();
                cases.push((
                    (evidence.iter().cloned().collect::<BTreeSet<_>>(), seed, reverse),
                    prepared.plan_identity(),
                ));
            }
        }
    }
    for (left_key, left) in &cases {
        for (right_key, right) in &cases {
            assert_eq!(left_key == right_key, left == right, "nowcast plan evidence set");
        }
    }
    let mut invalid = declaration(None);
    invalid.scope.evidence = vec!["not-a-digest".into()];
    assert!(refusal_details(&invalid).iter().any(|d| d == details::PARAMETER_INVALID));
}

#[test]
fn reconciliation_wire_binds_both_draw_matrices_and_replays() {
    let mut cases = Vec::new();
    for seed in [11, 12] {
        let mut rec = plan(ErrorCovarianceDeclaration::Identity);
        rec.seed = seed;
        let result = run(&declaration(Some(rec)));
        let reconciled = result.reconciliation().unwrap();
        let wire = reconciled.to_wire();
        let all = reconciled.draws().values();
        let bottom = reconciled.bottom_draws().values();
        let mut expected =
            antecedent_core::CanonicalWriter::new("antecedent.nowcast.reconciliation.content.v1");
        // Check the bulk writer against scalar word framing of the retained draws.
        for matrix in [all, bottom] {
            expected.word(matrix.len() as u64);
            for &value in matrix {
                expected.word(value.to_bits());
            }
        }
        assert_eq!(wire.content_digest, expected.finish_hex(), "reconciliation content");
        assert_eq!(wire.row_names, reconciled.row_names());
        assert_eq!(wire.bottom_names, reconciled.bottom_names());
        let bytes = result.export().unwrap();
        let restored = consume_in(&bytes, &ctx()).unwrap();
        assert_eq!(restored.reconciliation().unwrap().to_wire(), wire);
        cases.push((
            (
                all.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                bottom.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            ),
            wire.content_digest,
        ));
    }
    assert_ne!(cases[0].0, cases[1].0, "different seeds must exercise different retained draws");
    assert_ne!(cases[0].1, cases[1].1, "different draw matrices must change the content digest");
}

// An edited wire saved as the container a consumer reads.
fn contained(wire: &NowcastArtifactWire) -> Vec<u8> {
    antecedent_io::compiled_study::export_family_artifact(
        "nowcast_v1",
        &[wire.identity.as_str(), wire.seal.as_str()],
        &wire.encode().unwrap(),
    )
    .unwrap()
}
