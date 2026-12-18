//! Independent foreign mean callbacks, actual invocation receipts and portable replay.
// SPDX-License-Identifier: MIT OR Apache-2.0
use antecedent::analysis::recalc_external::*;
use antecedent_core::ExecutionContext;
use antecedent_core::recalc::{MissingDependency, RefusalReason, Stage, StageStatus};
use antecedent_learn::fit_counts::observe_resolved_fits;

#[path = "common/external_callback_fixture.rs"]
mod reference;
use reference::{Provider, request};
fn execute(
    session: &mut ExternalCallbackSession,
    request: &ExternalCallbackRequest,
    provider: &mut Provider,
) -> ExternalCallbackOutcome {
    let before = provider.calls;
    let (out, fits) = observe_resolved_fits(|| {
        session.execute(request, Some(&mut *provider), &ExecutionContext::for_tests(999)).unwrap()
    });
    let calls = provider.calls - before;
    assert_eq!(fits, 0);
    assert_eq!(calls, out.receipt.totals().external_invocations);
    out
}

#[test]
fn actual_attested_mean_grid_and_branch_one_receipt_reuse() {
    let mut request = request(1, CallbackPolicy::Deterministic);
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    assert!(session.plan(&request).is_executable());
    assert_eq!(provider.calls, 0);
    let first = execute(&mut session, &request, &mut provider);
    assert_eq!(first.claim.values().unwrap(), [2.5, 3.0, 3.5]);
    assert_eq!(
        first
            .receipt
            .entry(Stage::ProviderRequest(request.branch))
            .unwrap()
            .counts
            .external_invocations,
        1
    );
    assert_eq!(first.receipt.totals().model_fits + first.receipt.totals().identifications, 0);
    let counts = first
        .receipt
        .entries()
        .iter()
        .map(|entry| {
            (
                entry.stage,
                antecedent_io::recalc_receipt_artifact::CountsWire {
                    external_invocations: entry.counts.external_invocations,
                    ..Default::default()
                },
            )
        })
        .collect();
    let sealed = antecedent_io::recalc_receipt_artifact::RecalcReceiptArtifact::seal(
        &first.previous,
        &first.requested,
        &first.capabilities,
        &counts,
    )
    .unwrap();
    assert_eq!(sealed.receipt_identity(), first.receipt.identity().to_hex());
    let ptr = std::ptr::from_ref(first.claim.as_ref());
    let same = execute(&mut session, &request, &mut provider);
    assert_eq!(same.receipt.totals().total(), 0);
    assert_eq!(std::ptr::from_ref(same.claim.as_ref()), ptr);
    request.columns[0].1 = vec![0.0, 2.0];
    let changed = execute(&mut session, &request, &mut provider);
    assert_eq!(changed.claim.values().unwrap(), [4.5, 5.0, 5.5]);
    assert_eq!(changed.receipt.totals().external_invocations, 1);
}

#[test]
fn callback_request_identity_changes_when_planner_branch_changes() {
    use antecedent_core::recalc::{Branch, Stage};

    let request = request(1, CallbackPolicy::Deterministic);
    let mut other_branch = request.clone();
    other_branch.branch = Branch::new(2).unwrap();

    assert_ne!(request.digest(), other_branch.digest());

    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    let first = execute(&mut session, &request, &mut provider);
    let mut other_provider = Provider::new(&other_branch);
    let other = execute(&mut ExternalCallbackSession::new(), &other_branch, &mut other_provider);
    assert_ne!(
        first.requested.own(Stage::ExternalStudy(request.branch)),
        other.requested.own(Stage::ExternalStudy(other_branch.branch)),
    );
    let artifact = session.export_output().unwrap();
    assert!(
        matches!(
            ExternalCallbackSession::resume(&artifact, &other_branch).err(),
            Some(ExternalCallbackError::Artifact(_))
        ),
        "an attested result for one callback branch cannot be resumed for another"
    );
}

#[test]
fn side_effect_retry_key_cannot_cross_planner_branches() {
    use antecedent_core::recalc::Branch;

    let mut request = request(1, CallbackPolicy::SideEffecting);
    request.descriptor.idempotency_supported = true;
    request.idempotency_key = Some("same-provider-key".into());
    let mut provider = Provider::new(&request);
    provider.fail = true;
    let mut session = ExternalCallbackSession::new();

    assert!(matches!(
        session.execute(&request, Some(&mut provider), &ExecutionContext::for_tests(999)),
        Err(ExternalCallbackError::Attempt {
            detail: antecedent_core::reason_details::external_recalc::CALLBACK_FAILED,
            ..
        })
    ));
    assert_eq!(provider.calls, 1);

    request.branch = Branch::new(2).unwrap();
    provider.fail = false;
    assert!(matches!(
        session.execute(&request, Some(&mut provider), &ExecutionContext::for_tests(999)),
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::IDEMPOTENCY_CONFLICT
        ))
    ));
    assert_eq!(provider.calls, 1, "a changed branch must not reuse the first request's key");
}

#[test]
fn seeded_callback_rng_mutations_and_actual_fresh_replay() {
    let mut request = request(0, CallbackPolicy::Seeded);
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    let original = execute(&mut session, &request, &mut provider);
    assert_eq!(original.claim.values().unwrap(), [2.58, 3.08, 3.58]);
    request.seed = 42;
    let changed = execute(&mut session, &request, &mut provider);
    assert_eq!(changed.claim.values().unwrap(), [2.59, 3.09, 3.59]);
    let bytes = session.export_output().unwrap();
    let mut fresh = ExternalCallbackSession::resume(&bytes, &request).unwrap();
    assert!(fresh.issued_claim().is_none());
    assert!(!fresh.plan(&request).is_executable());
    let before = provider.calls;
    let refusal = fresh.execute(&request, None, &ExecutionContext::for_tests(1)).err().unwrap();
    assert!(
        matches!(
            &refusal,
            ExternalCallbackError::Refused(plan) if plan.entries().iter().any(|entry| {
                matches!(entry.stage, Stage::ProviderRequest(_))
                    && matches!(
                        entry.status,
                        StageStatus::Refused {
                            reason: RefusalReason::Unavailable {
                                missing: MissingDependency::Provider
                            }
                        }
                    )
            })
        ),
        "{refusal:?}"
    );
    assert_eq!(refusal.refusal_code(), "external_capability_missing");
    assert_eq!(provider.calls, before);
    let replayed = execute(&mut fresh, &request, &mut provider);
    assert_eq!(replayed.claim.values(), changed.claim.values());
    assert_eq!(replayed.receipt.totals().external_invocations, 1);
    let mut replaced = Provider::new(&request);
    replaced.descriptor.identity.version_id = "v2".into();
    assert!(matches!(
        fresh.execute(&request, Some(&mut replaced), &ExecutionContext::for_tests(1)),
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::PROVIDER_MISMATCH
        ))
    ));
    let mut stale = ExternalCallbackSession::resume(&bytes, &request).unwrap();
    provider.offset = 1.0;
    let before = provider.calls;
    let failure = stale.execute(&request, Some(&mut provider), &ExecutionContext::for_tests(1));
    assert!(matches!(
        failure,
        Err(ExternalCallbackError::Attempt {
            detail: antecedent_core::reason_details::external_recalc::REPLAY_MISMATCH,
            ..
        })
    ));
    assert_eq!(provider.calls - before, 1);
    assert!(stale.issued_claim().is_none());
}
#[test]
fn portable_output_is_a_container_and_an_original_frame_still_resumes() {
    use antecedent_io::external_callback_artifact::ExternalCallbackArtifact;

    let request = request(0, CallbackPolicy::Seeded);
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    let original = execute(&mut session, &request, &mut provider);
    let bytes = session.export_output().unwrap();
    assert!(bytes.starts_with(b"CAUSAL\0\0"), "new output uses the shared container");
    assert!(ExternalCallbackArtifact::recognizes(&bytes));
    let inspected = ExternalCallbackArtifact::inspect(&bytes).unwrap();
    let mut legacy = b"ANTCALLBACK1".to_vec();
    ciborium::into_writer(&inspected, &mut legacy).unwrap();
    assert!(ExternalCallbackArtifact::recognizes(&legacy));
    // The bare original frame is an earlier save: it refuses as the retired format.
    match ExternalCallbackSession::resume(&legacy, &request).err() {
        Some(ExternalCallbackError::Artifact(message)) => {
            assert!(
                message.starts_with("reason=invalid_argument: compiled_study.retired_format"),
                "{message}"
            );
        }
        other => panic!("a bare original frame is the retired format, got {other:?}"),
    }
    // The original frame held by the callback's own container still resumes.
    let family =
        antecedent_io::compiled_study::open_family_artifact(&bytes, "external_callback").unwrap();
    let framed = antecedent_io::compiled_study::wrap_family_artifact(
        &family.kind,
        &family.identity,
        &legacy,
    )
    .unwrap()
    .bytes;
    assert!(ExternalCallbackArtifact::recognizes(&framed));
    let mut fresh = ExternalCallbackSession::resume(&framed, &request).unwrap();
    let replayed = execute(&mut fresh, &request, &mut provider);
    assert_eq!(replayed.claim.values(), original.claim.values());
    let mut corrupt = bytes;
    let last = corrupt.len() - 1;
    corrupt[last] ^= 1;
    assert!(matches!(
        ExternalCallbackSession::resume(&corrupt, &request).err(),
        Some(ExternalCallbackError::Artifact(_))
    ));
}

#[test]
fn failures_preserve_success_and_keep_actual_attempt_evidence() {
    let mut request = request(0, CallbackPolicy::Deterministic);
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    let original = execute(&mut session, &request, &mut provider);
    request.columns[0].1[0] = 0.0;
    provider.fail = true;
    let before = provider.calls;
    let failure = session.execute(&request, Some(&mut provider), &ExecutionContext::for_tests(1));
    assert!(matches!(
        failure,
        Err(ExternalCallbackError::Attempt {
            report: InvocationAttempt { invocations: 1, .. },
            detail: antecedent_core::reason_details::external_recalc::CALLBACK_FAILED,
            ..
        })
    ));
    assert_eq!(provider.calls - before, 1);
    assert_eq!(session.issued_claim().unwrap().values(), original.claim.values());
    provider.fail = false;
    provider.wrong_quantity = true;
    assert!(matches!(
        session.execute(&request, Some(&mut provider), &ExecutionContext::for_tests(1)),
        Err(ExternalCallbackError::BindingAttempt { .. })
    ));
    request.columns[0].1[0] = -1.0;
    provider.wrong_quantity = false;
    assert_eq!(execute(&mut session, &request, &mut provider).receipt.totals().total(), 0);
}
#[test]
fn stateful_recomputes_and_side_effect_failure_never_silently_retries() {
    let request = request(0, CallbackPolicy::Stateful);
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    execute(&mut session, &request, &mut provider);
    provider.offset = 1.0;
    let changed = execute(&mut session, &request, &mut provider);
    assert_eq!(changed.receipt.totals().external_invocations, 1);
    assert_eq!(changed.claim.values().unwrap(), [3.5, 4.0, 4.5]);
    assert!(matches!(
        ExternalCallbackSession::resume(&session.export_output().unwrap(), &request).err(),
        Some(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::REPLAY_UNSUPPORTED
        ))
    ));
    let mut effects = request.clone();
    effects.descriptor.policy = CallbackPolicy::SideEffecting;
    let mut provider = Provider::new(&effects);
    provider.fail = true;
    let failure = session
        .execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1))
        .err()
        .unwrap();
    assert!(
        matches!(
            &failure,
            ExternalCallbackError::Attempt {
                detail: antecedent_core::reason_details::external_recalc::CALLBACK_FAILED,
                message,
                ..
            } if !message.is_empty()
        ),
        "{failure:?}"
    );
    let before = provider.calls;
    assert!(matches!(
        session.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1)),
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::RETRY_UNSAFE
        ))
    ));
    assert_eq!(provider.calls, before);
    effects.idempotency_key = Some("operation-one".into());
    assert!(matches!(
        session.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1)),
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::IDEMPOTENCY_UNSUPPORTED
        ))
    ));
    effects.descriptor.idempotency_supported = true;
    provider.descriptor = effects.descriptor.clone();
    provider.fail = false;
    execute(&mut session, &effects, &mut provider);
}
#[test]
fn pure_invalid_planning_and_cooperative_budget_and_cancel_refusals() {
    let mut request = request(0, CallbackPolicy::Unknown);
    let session = ExternalCallbackSession::new();
    assert!(!session.plan(&request).is_executable());
    request.descriptor.policy = CallbackPolicy::Deterministic;
    let mut session = ExternalCallbackSession::new();
    let mut provider = Provider::new(&request);
    let mut budget = ExecutionContext::for_tests(1);
    budget.set_memory_limit(Some(1 << 20));
    assert!(matches!(
        session.execute(&request, Some(&mut provider), &budget),
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::recalc::MEMORY_BUDGET_EXCEEDED
        ))
    ));
    assert_eq!(provider.calls, 0);
    // Request metadata over the artifact byte ceiling (the memory limit) is a resource refusal,
    // while the same request runs under the default ceiling.
    let mut tiny = ExecutionContext::for_tests(1);
    tiny.set_memory_limit(Some(1));
    let refused = session.execute(&request, Some(&mut provider), &tiny).unwrap_err();
    assert!(matches!(
        refused,
        ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::METADATA_RESOURCE_LIMIT
        )
    ));
    assert_eq!(refused.refusal_code(), antecedent_core::reason_code!("execution_resource_limit"));
    assert_eq!(provider.calls, 0);
    provider.cancel = true;
    let ctx = ExecutionContext::for_tests(1);
    let before = provider.calls;
    let failure = session.execute(&request, Some(&mut provider), &ctx);
    assert!(matches!(
        failure,
        Err(ExternalCallbackError::Attempt {
            detail: antecedent_core::reason_details::recalc::CANCELLED,
            ..
        })
    ));
    assert_eq!(provider.calls - before, 1);
    assert!(session.issued_claim().is_none());
}

#[test]
fn idempotency_key_is_bound_to_actual_first_attempt_payload() {
    let mut request = request(0, CallbackPolicy::SideEffecting);
    request.descriptor.idempotency_supported = true;
    request.idempotency_key = Some("operation-1".into());
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    execute(&mut session, &request, &mut provider);
    execute(&mut session, &request, &mut provider);
    assert_eq!(provider.calls, 2);
    request.columns[0].1 = vec![0.0, 2.0];
    let refusal = session.execute(&request, Some(&mut provider), &ExecutionContext::for_tests(1));
    assert!(matches!(
        refusal,
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::IDEMPOTENCY_CONFLICT
        ))
    ));
    assert_eq!(provider.calls, 2);
}

#[test]
fn fa7_callback_coordinates_and_parameter_pairs() {
    let mut cases = Vec::new();
    for bits in 0..64 {
        let mut r = request(1, CallbackPolicy::Deterministic);
        let mut cols = vec![("a".to_owned(), vec![1.0, 2.0]), ("b".to_owned(), vec![3.0, 4.0])];
        if bits & 1 != 0 {
            cols.reverse();
        }
        if bits & 2 != 0 {
            cols[0].1.reverse();
        }
        r.columns = cols.into();
        if bits & 4 != 0 {
            r.model_parameters.reverse();
        }
        if bits & 8 != 0 {
            r.model_parameters[0].1 += 1.0;
        }
        if bits & 16 != 0 {
            r.claim.quantities.reverse();
        }
        if bits & 32 != 0 {
            r.contract.estimand.reverse();
        }
        cases.push((bits, r.digest()));
    }
    for (a, x) in &cases {
        for (b, y) in &cases {
            assert_eq!(a == b, x == y, "{a} versus {b}");
        }
    }
}

/// Counts how often the session reads the provider's descriptor, which is caller-supplied code.
struct DescriptorReads {
    inner: Provider,
    reads: std::cell::Cell<u64>,
}
impl ExternalMeanProvider for DescriptorReads {
    fn descriptor(&self) -> &ProviderDescriptor {
        self.reads.set(self.reads.get() + 1);
        self.inner.descriptor()
    }
    fn invoke(
        &mut self,
        request: &ExternalCallbackRequest,
        ctx: &CallbackContext,
    ) -> Result<antecedent_contract::ExternalResponse, CallbackFailure> {
        self.inner.invoke(request, ctx)
    }
}

fn idempotent_effects() -> ExternalCallbackRequest {
    let mut effects = request(0, CallbackPolicy::SideEffecting);
    effects.descriptor.idempotency_supported = true;
    effects.idempotency_key = Some("operation-one".into());
    effects
}

#[test]
fn repeating_one_idempotent_request_counts_against_the_attempt_limit() {
    let effects = idempotent_effects();
    let mut provider = Provider::new(&effects);
    provider.fail = true;
    let mut session = ExternalCallbackSession::new().with_attempt_limit(2);
    for _ in 0..2 {
        let failure = session
            .execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1))
            .err()
            .unwrap();
        assert!(matches!(failure, ExternalCallbackError::Attempt { .. }), "{failure:?}");
    }
    assert_eq!(provider.calls, 2);
    let refused = session.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1));
    assert!(matches!(
        refused,
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::ATTEMPT_LIMIT
        ))
    ));
    assert_eq!(provider.calls, 2, "a repeat past the limit never reaches the provider");
}

#[test]
fn a_repeat_of_a_side_effecting_request_is_a_new_attempt_under_its_key() {
    // A side-effecting request is never answered from a stored outcome: its repeat reaches the
    // provider again under the same idempotency key, and counts against the attempt limit.
    let effects = idempotent_effects();
    let mut provider = Provider::new(&effects);
    let mut session = ExternalCallbackSession::new().with_attempt_limit(2);
    let first = execute(&mut session, &effects, &mut provider);
    let again =
        session.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1)).unwrap();
    assert_eq!(provider.calls, 2);
    assert_eq!(first.claim.values().unwrap(), again.claim.values().unwrap());
    assert!(
        session.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1)).is_err()
    );
    assert_eq!(provider.calls, 2);
}

#[test]
fn a_refused_execution_never_runs_the_providers_descriptor() {
    let effects = idempotent_effects();
    let mut provider =
        DescriptorReads { inner: Provider::new(&effects), reads: std::cell::Cell::new(0) };
    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    let mut session = ExternalCallbackSession::new();
    assert!(session.execute(&effects, Some(&mut provider), &cancelled).is_err());
    assert_eq!(provider.reads.get(), 0);
    let mut exhausted = ExternalCallbackSession::new().with_attempt_limit(0);
    assert!(
        exhausted.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1)).is_err()
    );
    assert_eq!(provider.reads.get(), 0);
    session.execute(&effects, Some(&mut provider), &ExecutionContext::for_tests(1)).unwrap();
    assert_eq!(provider.reads.get(), 1);
}

#[test]
fn a_stored_outcome_is_not_returned_for_a_different_provider() {
    let request = request(0, CallbackPolicy::Deterministic);
    let mut provider = Provider::new(&request);
    let mut session = ExternalCallbackSession::new();
    execute(&mut session, &request, &mut provider);
    let mut other = Provider::new(&request);
    other.descriptor.identity.version_id = "v2".into();
    let refused = session.execute(&request, Some(&mut other), &ExecutionContext::for_tests(1));
    assert!(matches!(
        refused,
        Err(ExternalCallbackError::Request(
            antecedent_core::reason_details::external_recalc::PROVIDER_MISMATCH
        ))
    ));
    assert_eq!(other.calls, 0);
}
