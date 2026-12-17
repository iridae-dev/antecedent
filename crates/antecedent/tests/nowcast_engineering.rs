//! Engineering tests of the nowcast route: a mixed-frequency local-level model with a ragged
//! edge, checked against hand-derived Gaussian conditioning, and its refusals and artifact.
//!
//! # The hand case
//!
//! One latent local level `x_t` on a clock of three periods: `x_0 ~ N(0, 1)`,
//! `x_{t+1} = x_t + e_t` with `Var e_t = 1`. A monthly indicator observes `x_t + n_t` with
//! `Var n_t = 1`; a quarterly series observes the sum `S = x_0 + x_1 + x_2` plus noise of
//! variance 1. The prior covariance of `(x_0, x_1, x_2)` is
//!
//! ```text
//!     [1 1 1]
//!     [1 2 2]
//!     [1 2 3]
//! ```
//!
//! so `Var S = 14`, `Cov(S, x_0) = 3`, `Cov(S, x_1) = 5`, `Cov(S, x_2) = 6`,
//! `Var x_2 = 3`, `Cov(x_2, x_0) = 1`, `Cov(x_2, x_1) = 2`.
//!
//! Observing the indicator at periods 0 and 1 (`y_0 = 1`, `y_1 = 2`; period 2 is the ragged
//! edge, and the quarterly sum is not yet released): `Cov(y) = [[2, 1], [1, 3]]`, whose inverse
//! is `[[3, -1], [-1, 2]] / 5`.
//!
//! * `S`: weights `(3, 5) inv = (0.8, 1.4)`, mean `0.8 * 1 + 1.4 * 2 = 3.6`, variance
//!   `14 - (0.8 * 3 + 1.4 * 5) = 4.6`.
//! * `x_2`: weights `(1, 2) inv = (0.2, 0.6)`, mean `0.2 + 1.2 = 1.4`, variance
//!   `3 - (0.2 * 1 + 0.6 * 2) = 1.6`, and `Cov(S, x_2 | y) = 6 - (0.8 * 1 + 1.4 * 2) = 2.4`.
//!
//! Only `y_0 = 1`: `Cov(y) = 2`, `S` mean `3 / 2 = 1.5`, variance `14 - 9 / 2 = 9.5`; `x_2` mean
//! `0.5`, variance `3 - 1 / 2 = 2.5`, `Cov(S, x_2 | y) = 6 - 3 / 2 = 4.5`.
//!
//! Period 1 missing, `y_0 = 1`, `y_2 = 2`: `Cov(y) = [[2, 1], [1, 4]]`, inverse
//! `[[4, -1], [-1, 2]] / 7`, `Cov(S, y) = (3, 6)`, weights `(6/7, 9/7)`: `S` mean `24 / 7`,
//! variance `14 - 72 / 7 = 26 / 7`.
//!
//! Only the quarterly sum, `g = 15`: `Cov(g) = 15`, `S` mean `14 * 15 / 15 = 14`, variance
//! `14 - 196 / 15 = 14 / 15`; `x_2` mean `6`, variance `3 - 36 / 15 = 0.6`,
//! `Cov(S, x_2 | g) = 6 - 14 * 6 / 15 = 0.4`.

use antecedent::Study;
use antecedent::analysis::law_plan::{
    AttributionDeclaration, AttributionLayer, DecisionLawBinding, LawDecisionDeclaration, LawPlan,
    LawPlanNode, LawPlanOperation, ModelIntervalDeclaration, NodeRecalcStatus,
    RollForwardDeclaration, StackDeclaration, StackFitDependence, StackValidationRow,
    consume_law_plan_artifact,
};
use antecedent::analysis::nowcast::{
    ErrorCovarianceDeclaration, LatentSeries, NowcastArtifactWire, NowcastDeclaration,
    NowcastRefusal, NowcastScope, NowcastTarget, ObservedSeries, ReconciliationDeclaration,
    StateSpaceDeclaration, StructureRow, WindowKind, consume_expecting_in, consume_in,
    consume_with_identity_in, details, reconcile_law,
};
use antecedent_contract::evidence_ledger::{
    EvidenceLedger, ObservationId, RollingErrorOrigin, SourceDeclaration, SourceId, SourceKind,
};
use antecedent_core::{ExecutionContext, SemanticDigest, reason_details};
use antecedent_io::RetainedArtifactIdentity;
use antecedent_io_core::evidence_ledger_artifact::EvidenceLedgerArtifact;
use antecedent_io_core::mechanism_composition_artifact::MechanismFormWire;
use antecedent_stats::result_law::{LawDeclaration, MomentsLaw, ResultLaw};

const TOL: f64 = 1e-12;

fn ctx() -> ExecutionContext {
    ExecutionContext::for_tests(1)
}

fn near(actual: f64, expected: f64) {
    assert!((actual - expected).abs() <= TOL, "{actual} vs {expected}");
}

fn local_level(state_cov: f64) -> StateSpaceDeclaration {
    StateSpaceDeclaration {
        n_states: 1,
        n_shocks: 1,
        transition: vec![1.0],
        disturbance_loading: vec![1.0],
        state_cov: vec![state_cov],
        initial_mean: vec![0.0],
        initial_cov: vec![1.0],
        state_input: vec![],
    }
}

fn scope() -> NowcastScope {
    NowcastScope {
        population: "population".into(),
        regime: "regime".into(),
        units: "units".into(),
        intervention: "none".into(),
        evidence: vec![],
    }
}

/// The monthly indicator: the latent level at each period plus noise of variance 1.
fn indicator(values: Vec<Option<f64>>) -> ObservedSeries {
    ObservedSeries {
        name: "ind".into(),
        latent: "x".into(),
        kind: WindowKind::EndOfWindow,
        length: 1,
        stride: 1,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values,
    }
}

/// The quarterly series: the sum of the latent level over three months plus noise of variance 1.
fn quarterly(values: Vec<Option<f64>>) -> ObservedSeries {
    ObservedSeries {
        name: "gdp".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        length: 3,
        stride: 3,
        offset: 0,
        allow_incomplete_trailing: false,
        variance: 1.0,
        values,
    }
}

fn targets() -> Vec<NowcastTarget> {
    vec![
        NowcastTarget::Window {
            name: "q_sum".into(),
            latent: "x".into(),
            kind: WindowKind::Sum,
            start: 0,
            length: 3,
        },
        NowcastTarget::Window {
            name: "last_month".into(),
            latent: "x".into(),
            kind: WindowKind::EndOfWindow,
            start: 2,
            length: 1,
        },
    ]
}

fn declaration(observed: Vec<ObservedSeries>) -> NowcastDeclaration {
    NowcastDeclaration {
        model: local_level(1.0),
        clock: 3,
        latent: vec![LatentSeries::selecting("x", 1, 0)],
        observed,
        targets: targets(),
        scope: scope(),
        smooth: false,
        reconciliation: None,
    }
}

fn prepare(declaration: &NowcastDeclaration) -> antecedent::analysis::nowcast::PreparedNowcast {
    match Study::prepare_nowcast(declaration, &ctx()) {
        Ok(prepared) => prepared,
        Err(refusal) => panic!("the declaration was refused: {refusal}"),
    }
}

fn refusal_of(declaration: &NowcastDeclaration, ctx: &ExecutionContext) -> NowcastRefusal {
    match Study::prepare_nowcast(declaration, ctx) {
        Ok(_) => panic!("the declaration was accepted"),
        Err(refusal) => refusal,
    }
}

fn run(declaration: &NowcastDeclaration) -> antecedent::analysis::nowcast::NowcastResult {
    match prepare(declaration).execute(&ctx()) {
        Ok(result) => result,
        Err(refusal) => panic!("the run was refused: {refusal}"),
    }
}

/// `(mean S, mean x_2, Var S, Cov(S, x_2), Var x_2)`.
fn check(
    result: &antecedent::analysis::nowcast::NowcastResult,
    expected: (f64, f64, f64, f64, f64),
) {
    assert_eq!(result.names(), ["q_sum".to_owned(), "last_month".to_owned()]);
    near(result.mean()[0], expected.0);
    near(result.mean()[1], expected.1);
    near(result.covariance()[0], expected.2);
    near(result.covariance()[1], expected.3);
    near(result.covariance()[2], expected.3);
    near(result.covariance()[3], expected.4);
}

#[test]
fn the_current_quarter_sum_matches_the_hand_computed_kalman_result() {
    // Indicator at periods 0 and 1, the ragged edge at period 2, the quarterly sum not yet
    // released.
    let result =
        run(&declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]));
    check(&result, (3.6, 1.4, 4.6, 2.4, 1.6));
    assert_eq!(result.n_used(), 2);
    assert_eq!(result.n_missing(), 2);
    assert_eq!(result.n_inconsistent(), 0);
}

#[test]
fn the_ragged_edge_is_a_missing_pattern_not_a_shorter_sample() {
    let result =
        run(&declaration(vec![indicator(vec![Some(1.0), None, None]), quarterly(vec![None])]));
    check(&result, (1.5, 0.5, 9.5, 4.5, 2.5));
}

#[test]
fn a_missing_value_is_skipped_not_imputed() {
    let result =
        run(&declaration(vec![indicator(vec![Some(1.0), None, Some(2.0)]), quarterly(vec![None])]));
    near(result.mean()[0], 24.0 / 7.0);
    near(result.covariance()[0], 26.0 / 7.0);
}

#[test]
fn the_quarterly_sum_enters_through_its_window_aggregate() {
    let result =
        run(&declaration(vec![indicator(vec![None, None, None]), quarterly(vec![Some(15.0)])]));
    check(&result, (14.0, 6.0, 14.0 / 15.0, 0.4, 0.6));
    assert_eq!(result.n_used(), 1);
}

#[test]
fn a_rerun_reproduces_the_law_identity_and_other_data_change_it() {
    let declared =
        declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]);
    let prepared = prepare(&declared);
    let first = prepared.execute(&ctx()).unwrap();
    let second = prepared.execute(&ctx()).unwrap();
    let fresh = run(&declared);
    assert_eq!(first.law_identity(), second.law_identity());
    assert_eq!(first.law_identity(), fresh.law_identity());
    assert_eq!(first.plan_identity(), prepared.plan_identity());
    assert_eq!(first.mean(), fresh.mean());

    let other =
        run(&declaration(vec![indicator(vec![Some(1.0), Some(3.0), None]), quarterly(vec![None])]));
    assert_ne!(other.law_identity(), first.law_identity());
    assert_ne!(other.plan_identity(), first.plan_identity());
}

#[test]
fn draws_share_the_law_identity_and_differ_by_stream() {
    let result =
        run(&declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]));
    let ctx = ctx();
    let a = result.draws(5, 1, &ctx).unwrap();
    let again = result.draws(5, 1, &ctx).unwrap();
    let other = result.draws(5, 2, &ctx).unwrap();
    let prefix = result.draws(3, 1, &ctx).unwrap();
    assert_eq!(a.values(), again.values());
    assert_ne!(a.values(), other.values());
    assert_eq!(a.alignment(), again.alignment());
    assert_ne!(a.alignment(), other.alignment());
    // Draw `i` depends only on `(seed, i)`, so a shorter run is a prefix of a longer one.
    assert_eq!(prefix.values(), &a.values()[..6]);
    assert_eq!(a.dimension(), 2);
}

#[test]
fn the_filter_and_smoother_summaries_are_exposed() {
    let mut declared =
        declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]);
    declared.smooth = true;
    let result = run(&declared);
    assert_eq!(result.horizon(), 3);
    assert_eq!(result.n_states(), 1);
    assert_eq!(result.filtered_means().len(), 3);
    assert_eq!(result.smoothed_means().map(<[f64]>::len), Some(3));
    // At period 0 the filtered mean is the posterior of `x_0` given `y_0 = 1`: `1 * 1 / 2`.
    near(result.filtered_means()[0], 0.5);
}

#[test]
fn an_observation_the_model_contradicts_is_counted() {
    // No state noise and a known initial state: the model determines every period, so an
    // indicator that disagrees with the determined value contradicts it.
    let mut declared = declaration(vec![indicator(vec![Some(5.0), None, None])]);
    declared.model =
        StateSpaceDeclaration { initial_cov: vec![0.0], state_cov: vec![0.0], ..local_level(0.0) };
    declared.observed[0].variance = 0.0;
    let result = run(&declared);
    assert_eq!(result.n_inconsistent(), 1);
    assert_eq!(result.inconsistent_scalars()[0].row, "ind[0]");
    near(result.inconsistent_scalars()[0].residual, 5.0);
}

#[test]
fn an_incomplete_trailing_window_is_kept_not_truncated() {
    let mut declared = declaration(vec![quarterly(vec![Some(15.0), None])]);
    declared.clock = 4;
    declared.observed[0].allow_incomplete_trailing = true;
    declared.targets = vec![NowcastTarget::Window {
        name: "first_quarter".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        start: 0,
        length: 3,
    }];
    let result = run(&declared);
    near(result.mean()[0], 14.0);

    // The incomplete window is not observable: a value for it refuses.
    declared.observed[0].values = vec![Some(15.0), Some(1.0)];
    let refusal = refusal_of(&declared, &ctx());
    assert_eq!(refusal.details(), [details::VALUES_MISALIGNED]);
}

#[test]
fn undeclared_and_duplicate_series_refuse() {
    let mut declared = declaration(vec![indicator(vec![None, None, None])]);
    declared.observed[0].latent = "missing".into();
    let refusal = refusal_of(&declared, &ctx());
    assert_eq!(refusal.details(), [details::UNKNOWN_SERIES]);
    assert_eq!(refusal.code(), "unknown_variable");

    let mut declared = declaration(vec![indicator(vec![None, None, None])]);
    declared.targets.push(declared.targets[0].clone());
    assert_eq!(refusal_of(&declared, &ctx()).details(), [details::DUPLICATE_NAME]);
}

#[test]
fn a_window_that_does_not_fit_the_clock_refuses_per_its_edge_policy() {
    // Clock of four months: the second quarter's window runs past it.
    let mut declared = declaration(vec![quarterly(vec![Some(15.0), None])]);
    declared.clock = 4;
    declared.targets = vec![NowcastTarget::Window {
        name: "first_quarter".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        start: 0,
        length: 3,
    }];
    assert_eq!(refusal_of(&declared, &ctx()).details(), [details::WINDOW_PAST_CLOCK]);

    // A target window must lie inside the clock.
    let mut declared = declaration(vec![indicator(vec![None, None, None])]);
    declared.targets = vec![NowcastTarget::Window {
        name: "past".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        start: 2,
        length: 3,
    }];
    assert_eq!(refusal_of(&declared, &ctx()).details(), [details::WINDOW_PAST_CLOCK]);

    // Values that do not line up with the windows refuse.
    let declared = declaration(vec![indicator(vec![None, None])]);
    assert_eq!(refusal_of(&declared, &ctx()).details(), [details::VALUES_MISALIGNED]);
}

#[test]
fn a_covariance_that_is_not_positive_semidefinite_refuses() {
    let mut declared = declaration(vec![indicator(vec![None, None, None])]);
    declared.model = local_level(-1.0);
    let refusal = refusal_of(&declared, &ctx());
    assert_eq!(refusal.details(), [details::COVARIANCE_NOT_PSD]);
    assert_eq!(refusal.code(), "invalid_argument");
}

#[test]
fn budgets_and_cancellation_refuse_before_allocating() {
    let declared = declaration(vec![indicator(vec![Some(1.0), None, None])]);
    let small = ExecutionContext::for_tests(1).with_memory_limit(Some(64));
    let refusal = refusal_of(&declared, &small);
    assert_eq!(refusal.details(), [details::RESOURCE_LIMIT]);
    assert_eq!(refusal.code(), "execution_resource_limit");

    let no_work = ExecutionContext::for_tests(1).with_composition_work_limit(1);
    assert_eq!(refusal_of(&declared, &no_work).details(), [details::RESOURCE_LIMIT]);

    let cancelled = ExecutionContext::for_tests(1);
    cancelled.cancellation.cancel();
    assert_eq!(refusal_of(&declared, &cancelled).details(), [details::CANCELLED]);

    // A clock far larger than any context admits is refused by the quote, not allocated.
    let mut huge = declared.clone();
    huge.clock = usize::MAX / 4;
    huge.observed = vec![];
    huge.targets = vec![NowcastTarget::Window {
        name: "all".into(),
        latent: "x".into(),
        kind: WindowKind::EndOfWindow,
        start: 0,
        length: 1,
    }];
    assert_eq!(refusal_of(&huge, &ctx()).details(), [details::RESOURCE_LIMIT]);
}

#[test]
fn the_artifact_replays_and_binds_to_an_identity_established_separately() {
    let declared =
        declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]);
    let result = run(&declared);
    let bytes = result.export().unwrap();

    let replayed = consume_in(&bytes, &ctx()).unwrap();
    assert_eq!(replayed.law_identity(), result.law_identity());
    assert_eq!(replayed.mean(), result.mean());
    assert_eq!(replayed.covariance(), result.covariance());
    assert_eq!(replayed.draws(4, 9, &ctx()).unwrap(), result.draws(4, 9, &ctx()).unwrap());

    let retained = RetainedArtifactIdentity::of_bytes(&bytes);
    assert!(consume_expecting_in(&bytes, &retained, &ctx()).is_ok());
    let other = RetainedArtifactIdentity::of_bytes(b"another artifact");
    let refused = consume_expecting_in(&bytes, &other, &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_REFUSED]);
    assert_eq!(refused.code(), "external_binding_mismatch");

    let identity = result.plan_identity().to_hex();
    assert!(consume_with_identity_in(&bytes, &identity, &ctx()).is_ok());
    let wrong = "0".repeat(64);
    let refused = consume_with_identity_in(&bytes, &wrong, &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_REFUSED]);
}

#[test]
fn a_tampered_or_resealed_artifact_does_not_replay() {
    let result =
        run(&declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]));
    let bytes = result.export().unwrap();

    // One flipped byte breaks the seal or the encoding.
    let mut flipped = bytes.clone();
    let middle = flipped.len() / 2;
    flipped[middle] ^= 0x01;
    let refused = consume_in(&flipped, &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_INVALID]);

    // Not an artifact at all.
    let refused = consume_in(b"not an artifact", &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_INVALID]);

    // A resealed edit of the stored result is not the replay of the declaration.
    let mut wire = NowcastArtifactWire::of_result(&result).unwrap();
    wire.result.mean_bits[0] ^= 1;
    wire.seal = wire.expected_seal().unwrap();
    let edited = wire.encode().unwrap();
    let refused = consume_in(&edited, &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_REFUSED]);

    // A resealed edit of the data changes the plan identity the artifact claims.
    let mut wire = NowcastArtifactWire::of_result(&result).unwrap();
    wire.declaration.observed[0].values[0] = Some(7.0);
    wire.seal = wire.expected_seal().unwrap();
    let edited = wire.encode().unwrap();
    let refused = consume_in(&edited, &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::ARTIFACT_REFUSED]);
}

#[test]
fn declared_draw_counts_are_bounded_by_the_byte_ceiling_before_allocation() {
    let mut declared =
        declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]);
    declared.reconciliation = Some(ReconciliationDeclaration {
        bottom: vec!["q_sum".into()],
        aggregates: vec![StructureRow::sum_of("twice", &["q_sum"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 4,
        seed: 3,
    });
    // The structure rows are not exactly the targets, so the plan refuses to compile; use the
    // artifact of a plan without it and edit the declared count.
    declared.reconciliation = None;
    let result = run(&declared);
    let mut wire = NowcastArtifactWire::of_result(&result).unwrap();
    wire.declaration.reconciliation = Some(ReconciliationDeclaration {
        bottom: vec!["q_sum".into(), "last_month".into()],
        aggregates: vec![StructureRow::sum_of("both", &["q_sum", "last_month"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 10_000_000_000,
        seed: 3,
    });
    wire.seal = wire.expected_seal().unwrap();
    let edited = wire.encode().unwrap();
    let refused = consume_in(&edited, &ctx()).err().unwrap();
    assert_eq!(refused.details(), [details::RESOURCE_LIMIT]);
    assert_eq!(refused.code(), "execution_resource_limit");
}

#[test]
fn a_law_that_does_not_declare_sampling_is_refused_by_the_reconciliation() {
    let result = run(&declaration(vec![indicator(vec![Some(1.0), None, None])]));
    let declaration: &LawDeclaration = result.declaration();
    let moments = ResultLaw::Moments(
        MomentsLaw::new(vec![0.0; 3], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]).unwrap(),
    );
    let names: Vec<String> = ["total", "a", "b"].iter().map(|n| (*n).to_owned()).collect();
    let plan = ReconciliationDeclaration {
        bottom: vec!["a".into(), "b".into()],
        aggregates: vec![StructureRow::sum_of("total", &["a", "b"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 8,
        seed: 1,
    };
    let refusal = reconcile_law(&moments, declaration, &names, &plan, &ctx()).err().unwrap();
    assert_eq!(refusal.details(), [details::OPERATION_UNDECLARED]);
    assert_eq!(refusal.code(), "uncertainty_representation_insufficient");
}

#[test]
fn the_compiled_nowcast_publishes_under_its_unit_with_a_stable_program_identity() {
    let declared =
        declaration(vec![indicator(vec![Some(1.0), Some(2.0), None]), quarterly(vec![None])]);
    let first = prepare(&declared);
    let second = prepare(&declared);
    // The program identity is a function of the declaration alone, and is not the plan identity.
    assert_eq!(first.identity(), second.identity());
    assert_ne!(first.identity(), first.plan_identity());
    let other =
        declaration(vec![indicator(vec![Some(1.0), Some(3.0), None]), quarterly(vec![None])]);
    assert_ne!(prepare(&other).identity(), first.identity(), "the data is a declared input");

    // Every route to a result publishes under the nowcast unit: the run, and the replay of its
    // artifact, which lowers to the same program.
    let result = first.execute(&ctx()).unwrap();
    assert_eq!(result.measurement().unit(), Some("capability:temporal.nowcast"));
    let replayed = consume_in(&result.export().unwrap(), &ctx()).unwrap();
    assert_eq!(replayed.measurement().unit(), Some("capability:temporal.nowcast"));
    // The stamp is not part of the stored result: the replay equals the run bit for bit.
    assert_eq!(replayed.to_wire(), result.to_wire());
}

fn law_plan() -> LawPlan {
    let mut forecast = declaration(vec![indicator(vec![Some(1.0), Some(2.0), None])]);
    forecast.targets.push(NowcastTarget::Window {
        name: "first_two_months".into(),
        latent: "x".into(),
        kind: WindowKind::Sum,
        start: 0,
        length: 2,
    });
    let reconciliation = ReconciliationDeclaration {
        bottom: vec!["first_two_months".into(), "last_month".into()],
        aggregates: vec![StructureRow::sum_of("q_sum", &["first_two_months", "last_month"])],
        covariance: ErrorCovarianceDeclaration::Identity,
        draws: 16,
        seed: 9,
    };
    LawPlan {
        nodes: vec![
            LawPlanNode {
                id: "forecast".into(),
                operation: LawPlanOperation::Nowcast { declaration: Box::new(forecast) },
            },
            LawPlanNode {
                id: "coherent".into(),
                operation: LawPlanOperation::Reconcile {
                    input: "forecast".into(),
                    declaration: reconciliation,
                },
            },
        ],
        output: "coherent".into(),
    }
}

struct CompiledAcceptance {
    matrix: serde_json::Value,
    checked: std::collections::BTreeMap<Vec<String>, std::collections::BTreeSet<usize>>,
}

impl CompiledAcceptance {
    fn new() -> Self {
        let matrix: serde_json::Value =
            serde_json::from_str(include_str!("../../../contract/composition_acceptance.json"))
                .unwrap();
        Self { matrix, checked: std::collections::BTreeMap::new() }
    }

    fn observed_predictive_model_fixture(&self) -> usize {
        self.matrix["fixtures"]
            .as_array()
            .unwrap()
            .iter()
            .position(|fixture| {
                fixture["form"] == "gaussian"
                    && fixture["model_backed"] == true
                    && fixture["reading"] == "observational"
                    && fixture["subject"] == "outcome"
                    && fixture["basis"] == "predictive"
            })
            .unwrap()
    }

    fn check(
        &mut self,
        operations: &[&str],
        fixture: usize,
        nodes: &[antecedent::analysis::law_plan::LawPlanNodeResult],
    ) {
        self.check_output(operations, fixture, nodes, None);
    }

    fn steps(&self, operations: &[&str], fixture: usize) -> &[serde_json::Value] {
        let section = if operations.len() == 2 { "pairs" } else { "triples" };
        let row = self.matrix[section]
            .as_array()
            .unwrap()
            .iter()
            .find(|row| row["operations"] == serde_json::json!(operations))
            .unwrap();
        row["outcomes"]
            .as_array()
            .unwrap()
            .iter()
            .find(|outcome| {
                outcome["fixtures"].as_array().unwrap().contains(&serde_json::json!(fixture))
            })
            .unwrap()["steps"]
            .as_array()
            .unwrap()
    }

    fn check_output(
        &mut self,
        operations: &[&str],
        fixture: usize,
        nodes: &[antecedent::analysis::law_plan::LawPlanNodeResult],
        terminal: Option<&str>,
    ) {
        let steps = self.steps(operations, fixture);
        assert_eq!(steps.len(), nodes.len() + usize::from(terminal.is_some()));
        for (step, node) in steps.iter().zip(nodes) {
            let prediction =
                &self.matrix["admissions"][usize::try_from(step.as_u64().unwrap()).unwrap()];
            assert_eq!(prediction["status"], "admitted");
            assert_eq!(prediction["carries_law"], true);
            assert_eq!(prediction["reading"], node.law().declaration().reading().kind().name());
            assert_eq!(prediction["form"], node.law().law().form().name());
            assert_eq!(
                prediction["model_backed"],
                matches!(
                    node.law().origin(),
                    antecedent_stats::result_law::OperationOrigin::ModelBacked
                )
            );
            assert_eq!(node.law().declaration().basis().name(), "predictive");
        }
        if let Some(standing) = terminal {
            let prediction = &self.matrix["admissions"]
                [usize::try_from(steps[nodes.len()].as_u64().unwrap()).unwrap()];
            assert_eq!(prediction["status"], "admitted");
            assert_eq!(prediction["carries_law"], false);
            assert_eq!(prediction["standing"], standing);
        }
        self.record(operations, fixture);
    }

    fn check_refusal(
        &mut self,
        operations: &[&str],
        fixture: usize,
        premise: &str,
        supply: antecedent_stats::result_law::Supply,
    ) {
        let steps = self.steps(operations, fixture);
        let prediction = &self.matrix["admissions"]
            [usize::try_from(steps.last().unwrap().as_u64().unwrap()).unwrap()];
        assert_eq!(prediction["status"], "refused");
        assert_eq!(
            prediction["reasons"],
            serde_json::json!([{"premise": premise, "supply": supply.name()}])
        );
        self.record(operations, fixture);
    }

    fn record(&mut self, operations: &[&str], fixture: usize) {
        let recorded =
            self.checked.entry(operations.iter().map(|name| (*name).into()).collect()).or_default();
        assert!(recorded.insert(fixture));
    }

    fn check_coverage(&self) {
        let mut counts = [(0usize, 0usize); 2];
        for (section, (total, executed)) in ["pairs", "triples"].into_iter().zip(&mut counts) {
            for row in self.matrix[section].as_array().unwrap() {
                let fixtures = row["outcomes"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .flat_map(|outcome| outcome["fixtures"].as_array().unwrap());
                let operations =
                    serde_json::from_value::<Vec<String>>(row["operations"].clone()).unwrap();
                let checked = self.checked.get(&operations);
                for fixture in fixtures {
                    *total += 1;
                    if checked.is_some_and(|ids| {
                        ids.contains(&(usize::try_from(fixture.as_u64().unwrap()).unwrap()))
                    }) {
                        *executed += 1;
                    }
                }
            }
        }
        let [(pairs, checked_pairs), (triples, checked_triples)] = counts;
        let coverage = format!(
            "Compiled declaration fixtures: {checked_pairs}/{pairs} pair cases, {checked_triples}/{triples} triple cases"
        );
        println!("{coverage}");
        if std::env::var_os("ANTECEDENT_REQUIRE_FULL_COMPOSITION_EXECUTION").is_some() {
            assert!(checked_pairs == pairs && checked_triples == triples, "{coverage}");
        }
    }
}

#[test]
fn law_plan_compiled_acceptance_matrix() {
    let mut acceptance = CompiledAcceptance::new();
    check_nowcast_matrix_cases(&mut acceptance);
    check_transport_matrix_cases(&mut acceptance);
    check_stacking_and_attribution_matrix_cases(&mut acceptance);
    check_transported_stacking_matrix_cases(&mut acceptance);
    check_aggregate_and_interval_matrix_cases(&mut acceptance);
    check_decision_matrix_case(&mut acceptance);
    acceptance.check_coverage();
}

fn check_nowcast_matrix_cases(acceptance: &mut CompiledAcceptance) {
    let mut plan = law_plan();
    let context = ctx();
    for operations in [&["nowcast", "reconcile"][..], &["nowcast", "reconcile", "reconcile"][..]] {
        if operations.len() == 3 {
            let LawPlanOperation::Reconcile { declaration, .. } = &plan.nodes[1].operation else {
                unreachable!("the fixture's second node is reconciliation");
            };
            plan.nodes.push(LawPlanNode {
                id: "coherent_again".into(),
                operation: LawPlanOperation::Reconcile {
                    input: plan.output.clone(),
                    declaration: declaration.clone(),
                },
            });
            plan.output = "coherent_again".into();
        }
        let compiled = plan.compile(&context).unwrap();
        let result = compiled.execute(&context).unwrap();
        acceptance.check(
            operations,
            acceptance.observed_predictive_model_fixture(),
            result.nodes(),
        );
        let output = result.output();
        let vectors = output.law().law().as_draws().unwrap();
        assert_eq!(vectors.dimension(), 3);
        assert!(!vectors.values().is_empty());
        let index = |name| output.names().iter().position(|candidate| candidate == name).unwrap();
        for row in vectors.values().chunks_exact(3) {
            near(row[index("q_sum")], row[index("first_two_months")] + row[index("last_month")]);
        }
        let bytes = result.export().unwrap();
        let replay =
            consume_law_plan_artifact(&bytes, Some(compiled.identity()), &context).unwrap();
        assert_eq!(replay.export().unwrap(), bytes);
    }
}

fn fitted_transport_plan() -> LawPlan {
    use antecedent_io_core::MechanismCompositionPremisesWire;
    use antecedent_model::compose::{
        ComposedModelSpec, Domain, MechanismContext, MechanismDescriptor, MechanismForm,
        MechanismOrigin, MechanismProvenance, ParentBinding, PosteriorDependence,
        SelectionDiagramDeclaration, SelectionNodeDeclaration,
    };

    let context = |population: &str| MechanismContext {
        population: population.into(),
        regime: "observed".into(),
    };
    let mechanism = |name: &str, population: &str, intercept, parent: Option<(&str, f64)>| {
        MechanismDescriptor {
            variable: name.into(),
            form: MechanismForm::LinearGaussian {
                intercept,
                sigma: 1.0,
                coefficients: parent
                    .map(|(name, coefficient)| (name.into(), coefficient))
                    .into_iter()
                    .collect(),
            },
            parents: parent
                .map(|(parent, _)| ParentBinding {
                    variable: parent.into(),
                    units: "u".into(),
                    transform: "identity".into(),
                    domain: Domain::Real,
                })
                .into_iter()
                .collect(),
            conditioning_set: parent.map(|(parent, _)| parent.into()).into_iter().collect(),
            output_units: "u".into(),
            output_transform: "identity".into(),
            output_support: Domain::Real,
            context: context(population),
            provenance: MechanismProvenance {
                origin: MechanismOrigin::Fitted,
                artifact_id: format!("{population}:fit:{name}"),
                evidence_id: format!("{population}:data:{name}"),
            },
            latents: Vec::new(),
            uncertainty: None,
        }
    };
    let source = ComposedModelSpec {
        target: context("source"),
        mechanisms: vec![
            mechanism("x", "source", 1.0, None),
            mechanism("y", "source", 2.0, Some(("x", 3.0))),
        ],
        edges: vec![("x".into(), "y".into())],
        invariances: Vec::new(),
        selection_diagrams: Vec::new(),
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    };
    let target = ComposedModelSpec {
        target: context("target"),
        mechanisms: vec![mechanism("x", "target", 4.0, None)],
        edges: Vec::new(),
        invariances: Vec::new(),
        selection_diagrams: vec![SelectionDiagramDeclaration {
            source_population: "source".into(),
            target_population: "target".into(),
            selection_nodes: vec![SelectionNodeDeclaration {
                name: "selection".into(),
                points_into: vec!["x".into()],
            }],
        }],
        dependence: PosteriorDependence::Unknown,
        admit_declared_mechanisms: false,
    };
    LawPlan {
        nodes: vec![
            LawPlanNode {
                id: "source".into(),
                operation: LawPlanOperation::FittedGaussian {
                    declaration: Box::new(MechanismCompositionPremisesWire::from_spec(&source)),
                },
            },
            LawPlanNode {
                id: "target".into(),
                operation: LawPlanOperation::Transport {
                    input: "source".into(),
                    declaration: Box::new(MechanismCompositionPremisesWire::from_spec(&target)),
                },
            },
        ],
        output: "target".into(),
    }
}

#[test]
fn law_plan_transports_fitted_mechanisms_and_replays_the_target_law() {
    let context = ctx();
    let mut plan = fitted_transport_plan();
    let run = plan.compile(&context).unwrap().execute(&context).unwrap();
    let source = run.nodes()[0].law();
    let target = run.output().law();
    assert_eq!(source.law().mean().unwrap(), vec![1.0, 5.0]);
    assert_eq!(target.law().mean().unwrap(), vec![4.0, 14.0]);
    let record = target.declaration().transport().unwrap();
    assert_eq!(
        &record.source_population,
        &source.declaration().coordinates().column(0).unwrap().quantity().population
    );
    assert_eq!(
        &record.target_population,
        &target.declaration().coordinates().column(0).unwrap().quantity().population
    );
    assert_ne!(record.source_population, record.target_population);
    assert!(
        target
            .declaration()
            .obligations()
            .iter()
            .any(|obligation| obligation.kind() == "selection_diagram"
                && obligation.digest() == &record.diagram)
    );
    assert_eq!(target.declaration().evidence().identities().len(), 3);
    let bytes = run.export().unwrap();
    let replay = consume_law_plan_artifact(&bytes, Some(run.identity()), &context).unwrap();
    assert_eq!(replay.export().unwrap(), bytes);

    let LawPlanOperation::Transport { declaration, .. } = &mut plan.nodes[1].operation else {
        unreachable!();
    };
    declaration.mechanisms.clear();
    let refused = plan.compile(&context).unwrap().execute(&context).err().unwrap();
    assert!(refused.details().contains(&antecedent_core::reason_details::mechanism_composition::POPULATION_SELECTION_ARROW_INTO_MECHANISM));
}

#[allow(
    clippy::too_many_lines,
    reason = "the table checks each transport refusal and its matching accepted case"
)]
fn check_transport_matrix_cases(acceptance: &mut CompiledAcceptance) {
    let context = ctx();
    let condition = |input: &str, observed: &str| LawPlanOperation::Condition {
        input: input.into(),
        evidence: vec![(observed.into(), 5.0)],
    };
    let intervene = |input: &str| LawPlanOperation::Intervene {
        input: input.into(),
        values: vec![("x".into(), 5.0)],
    };
    let roll = |input: &str| LawPlanOperation::RollForward {
        input: input.into(),
        declaration: RollForwardDeclaration {
            state_columns: vec!["x".into(), "y".into()],
            steps: 2,
            transition: vec![1.0, 0.0, 0.0, 1.0],
            innovation_covariance: vec![1.0, 0.0, 0.0, 1.0],
            schedule: None,
        },
    };
    let reconcile = |input: &str| LawPlanOperation::Reconcile {
        input: input.into(),
        declaration: ReconciliationDeclaration {
            bottom: vec!["x".into()],
            aggregates: vec![StructureRow::sum_of("y", &["x"])],
            covariance: ErrorCovarianceDeclaration::Identity,
            draws: 32,
            seed: 1,
        },
    };
    for (operations, nodes, expected_mean) in [
        (vec!["transport", "condition"], vec![condition("target", "x")], vec![17.0]),
        (vec!["transport", "reconcile"], vec![reconcile("target")], vec![]),
        (
            vec!["transport", "roll_forward", "reconcile"],
            vec![roll("target"), reconcile("roll_forward")],
            vec![],
        ),
        (vec!["transport", "intervene"], vec![intervene("target")], vec![5.0, 17.0]),
        (vec!["transport", "roll_forward"], vec![roll("target")], vec![4.0, 14.0]),
        (
            vec!["transport", "intervene", "roll_forward"],
            vec![intervene("target"), roll("intervene")],
            vec![5.0, 17.0],
        ),
        (
            vec!["transport", "intervene", "condition"],
            vec![intervene("target"), condition("intervene", "y")],
            vec![5.0],
        ),
    ] {
        let mut plan = fitted_transport_plan();
        for (name, operation) in operations[1..].iter().zip(nodes) {
            plan.nodes.push(LawPlanNode { id: (*name).into(), operation });
            plan.output = (*name).into();
        }
        let run = plan.compile(&context).unwrap().execute(&context).unwrap();
        acceptance.check(
            &operations,
            acceptance.observed_predictive_model_fixture(),
            &run.nodes()[1..],
        );
        assert!(run.nodes()[1..].iter().all(|node| node.law().declaration().transport().is_some()));
        let output = run.output().law();
        if let Some(draws) = output.law().as_draws() {
            assert_eq!(draws.values().len(), 64);
            for row in draws.values().chunks_exact(2) {
                near(row[0], row[1]);
            }
        } else {
            assert_eq!(output.law().mean().unwrap(), expected_mean);
        }
        if plan.output == "roll_forward" {
            let forecast = output.law().covariance().unwrap();
            let initial = run.nodes()[run.nodes().len() - 2].law().law().covariance().unwrap();
            for (index, (prediction, prior)) in forecast.into_iter().zip(initial).enumerate() {
                near(prediction, prior + if index % 3 == 0 { 2.0 } else { 0.0 });
            }
        }
        let bytes = run.export().unwrap();
        let replay = consume_law_plan_artifact(&bytes, Some(run.identity()), &context).unwrap();
        assert_eq!(replay.export().unwrap(), bytes);
    }

    let mut plan = fitted_transport_plan();
    plan.nodes.push(LawPlanNode { id: "reconciled".into(), operation: reconcile("target") });
    plan.nodes.push(LawPlanNode {
        id: "interval".into(),
        operation: LawPlanOperation::ModelInterval {
            input: "reconciled".into(),
            declaration: ModelIntervalDeclaration {
                column: "y".into(),
                level: 0.5,
                tolerance: 1e-8,
            },
        },
    });
    plan.output = "interval".into();
    let refusal = plan.compile(&context).unwrap().execute(&context).err().unwrap();
    let [external] = refusal.refusals.as_slice() else {
        panic!("one missing model-interval premise")
    };
    assert_eq!(external.detail, reason_details::law_plan::QUANTILE_OR_CDF);
    assert_eq!(
        reason_details::class_of(&external.detail, external.code),
        Some(antecedent_core::reason_code::RefusalClass::Scientific)
    );
    acceptance.check_refusal(
        &["transport", "reconcile", "interval.model_based"],
        acceptance.observed_predictive_model_fixture(),
        "quantile_or_cdf",
        antecedent_stats::result_law::Supply::None,
    );
}

#[test]
fn law_plan_rolls_transported_state_over_an_additive_schedule() {
    let context = ctx();
    let mut plan = fitted_transport_plan();
    plan.nodes.push(LawPlanNode {
        id: "forecast".into(),
        operation: LawPlanOperation::RollForward {
            input: "target".into(),
            declaration: RollForwardDeclaration {
                state_columns: vec!["x".into(), "y".into()],
                steps: 2,
                transition: vec![0.5, 0.0, 0.0, 1.0],
                innovation_covariance: vec![1.0, 0.0, 0.0, 1.0],
                schedule: Some(vec![vec![2.0, 0.0], vec![3.0, -2.0]]),
            },
        },
    });
    plan.output = "forecast".into();
    let run = plan.compile(&context).unwrap().execute(&context).unwrap();
    let before = run.nodes()[1].law().declaration().coordinates().column(0).unwrap();
    let output = run.output().law();
    assert_eq!(output.declaration().reading().kind().name(), "interventional");
    let after = output.declaration().coordinates().column(0).unwrap();
    assert_ne!(before.quantity().horizon, after.quantity().horizon);
    assert_eq!(before.quantity().population, after.quantity().population);
    assert!(after.regime().schedule().is_some());
    for kind in [
        "mechanism_constancy",
        "parameter_treatment",
        "model_correctness",
        "initial_state_law",
        "temporal_structure",
        "history_or_domain",
    ] {
        assert!(output.declaration().obligations().iter().any(|entry| entry.kind() == kind));
    }
    assert_eq!(output.law().mean().unwrap(), vec![5.0, 12.0]);
    let bytes = run.export().unwrap();
    let replay = consume_law_plan_artifact(&bytes, Some(run.identity()), &context).unwrap();
    assert_eq!(replay.export().unwrap(), bytes);
}

#[test]
fn a_forecast_without_an_initial_state_is_indexed_by_that_state() {
    let context = ctx();
    let state = fitted_transport_plan()
        .compile(&context)
        .unwrap()
        .execute(&context)
        .unwrap()
        .output()
        .law()
        .clone();
    let declaration = RollForwardDeclaration {
        state_columns: vec!["x".into(), "y".into()],
        steps: 2,
        transition: vec![1.0, 0.0, 0.0, 1.0],
        innovation_covariance: vec![1.0, 0.0, 0.0, 1.0],
        schedule: None,
    };
    let mut invalid = declaration.clone();
    invalid.state_columns.swap(0, 1);
    assert!(invalid.without_initial_state(&state, &context).is_err());
    invalid = declaration.clone();
    invalid.transition.clear();
    assert!(invalid.without_initial_state(&state, &context).is_err());
    let family = declaration.without_initial_state(&state, &context).unwrap();
    let marginal = family.at(&state).unwrap();
    let mut plan = fitted_transport_plan();
    plan.nodes.push(LawPlanNode {
        id: "forecast".into(),
        operation: LawPlanOperation::RollForward { input: plan.output.clone(), declaration },
    });
    plan.output = "forecast".into();
    let output = plan.compile(&context).unwrap().execute(&context).unwrap().output().law().clone();
    for (left, right) in marginal.law().mean().unwrap().iter().zip(output.law().mean().unwrap()) {
        near(*left, right);
    }
    for (left, right) in
        marginal.law().covariance().unwrap().iter().zip(output.law().covariance().unwrap())
    {
        near(*left, right);
    }
}

fn fit_candidate(id: &str, population: &str, evidence: SourceId, shift: f64) -> LawPlanNode {
    let source = fitted_transport_plan().nodes.remove(0);
    let LawPlanOperation::FittedGaussian { mut declaration } = source.operation else {
        unreachable!();
    };
    declaration.target_population = population.into();
    for mechanism in &mut declaration.mechanisms {
        mechanism.population = population.into();
        mechanism.evidence_id = evidence.to_hex();
        if mechanism.variable == "x" {
            let MechanismFormWire::LinearGaussian {
                slot: antecedent_io_core::MechanismSlotWire::LinearGaussian { intercept, .. },
            } = &mut mechanism.form
            else {
                unreachable!()
            };
            *intercept += shift;
        }
    }
    LawPlanNode { id: id.into(), operation: LawPlanOperation::FittedGaussian { declaration } }
}

#[derive(Clone, Copy)]
enum ValidationRelation {
    Disjoint,
    OwnTraining,
    OtherCandidateTraining,
    UnknownRows,
}

fn stacking_plan(
    ctx: &ExecutionContext,
    same_population: bool,
    relation: ValidationRelation,
) -> LawPlan {
    let mut ledger = EvidenceLedger::new();
    let obs = |id| ObservationId::from_key("stack fixture", &[id]);
    let mut source = |label, rows: &[u8]| {
        ledger
            .add_source(
                SourceDeclaration::new(label, SourceKind::ObservationSet)
                    .with_observations(rows.iter().copied().map(obs)),
            )
            .unwrap()
    };
    let a = source("first fit", &[0]);
    let b = source("second fit", &[1]);
    let first = match relation {
        ValidationRelation::OwnTraining => 0,
        ValidationRelation::OtherCandidateTraining => 1,
        ValidationRelation::Disjoint | ValidationRelation::UnknownRows => 2,
    };
    let early = source("early validation", &[first]);
    let later = source("later validation", &[3]);
    let early = if matches!(relation, ValidationRelation::UnknownRows) {
        ledger
            .add_source(SourceDeclaration::new("undeclared validation", SourceKind::ObservationSet))
            .unwrap()
    } else {
        early
    };
    let rows = [first, 3]
        .into_iter()
        .map(|id| StackValidationRow { observation: obs(id).to_hex(), values: vec![1.0, 5.0] })
        .collect();
    let validation_source = ledger
        .add_source(SourceDeclaration::rolling_errors(
            "ordered validation",
            vec![
                RollingErrorOrigin { training: a, test: early },
                RollingErrorOrigin { training: b, test: later },
            ],
            SemanticDigest::of_reals("stack fixture validation", &[1.0, 5.0, 1.0, 5.0]),
        ))
        .unwrap();
    let mut plan = LawPlan {
        nodes: vec![fit_candidate("a", "source", a, 0.0), fit_candidate("b", "source", b, 5.0)],
        output: "a".into(),
    };
    let result = plan.compile(ctx).unwrap().execute(ctx).unwrap();
    let validation_scope = if same_population {
        result
    } else {
        fitted_transport_plan().compile(ctx).unwrap().execute(ctx).unwrap()
    };
    let population = validation_scope
        .output()
        .law()
        .declaration()
        .coordinates()
        .column(0)
        .unwrap()
        .quantity()
        .population;
    plan.nodes.push(LawPlanNode {
        id: "stack".into(),
        operation: LawPlanOperation::Stack {
            inputs: vec!["a".into(), "b".into()],
            declaration: Box::new(StackDeclaration::Fit {
                validation_population: population.to_hex(),
                validation_source: validation_source.to_hex(),
                ledger: EvidenceLedgerArtifact::to_bytes(&ledger, &[], "stack validation").unwrap(),
                rows,
                dependence: StackFitDependence::Independent,
            }),
        },
    });
    plan.output = "stack".into();
    plan
}

fn reconcile_stack(input: &str) -> LawPlanNode {
    LawPlanNode {
        id: "coherent_stack".into(),
        operation: LawPlanOperation::Reconcile {
            input: input.into(),
            declaration: ReconciliationDeclaration {
                bottom: vec!["x".into()],
                aggregates: vec![StructureRow::sum_of("y", &["x"])],
                covariance: ErrorCovarianceDeclaration::Identity,
                draws: 32,
                seed: 1,
            },
        },
    }
}

fn attribute_stack(input: &str, factor: &str) -> LawPlanNode {
    LawPlanNode {
        id: "variance".into(),
        operation: LawPlanOperation::Attribute {
            input: input.into(),
            declaration: AttributionDeclaration {
                outcome: "y".into(),
                layers: vec![AttributionLayer {
                    name: "forecast".into(),
                    columns: vec![factor.into()],
                }],
                seed: 0,
                neighbours: Some(2),
            },
        },
    }
}

fn check_stacking_and_attribution_matrix_cases(acceptance: &mut CompiledAcceptance) {
    use antecedent_stats::result_law::{Supply, TableOperation};
    let context = ctx();
    let mut plan = stacking_plan(&context, true, ValidationRelation::Disjoint);
    plan.nodes.push(reconcile_stack("stack"));
    plan.output = "coherent_stack".into();
    let result = plan.compile(&context).unwrap().execute(&context).unwrap();
    let fixture = acceptance.observed_predictive_model_fixture();
    acceptance.check(&["stack", "reconcile"], fixture, &result.nodes()[2..]);
    let ResultLaw::Mixture(law) = result.nodes()[2].law().law() else {
        panic!("missing stacked law")
    };
    assert!(law.weights()[0] > 0.999);

    plan.nodes.push(attribute_stack("coherent_stack", "x"));
    plan.output = "variance".into();
    let prepared = plan.compile(&context).unwrap();
    let result = prepared.execute(&context).unwrap();
    let report = result.attribution().unwrap();
    acceptance.check_output(
        &["stack", "reconcile", "attribute"],
        fixture,
        &result.nodes()[2..],
        Some("unmeasurable"),
    );
    assert_eq!(report.law_identity(), result.output().law().identity());
    assert_eq!(report.id(), "variance");
    assert_eq!(report.budget().layers()[0].name(), "forecast");
    assert!(report.budget().total_variance() > 0.0);
    near(report.budget().layers()[0].share(), report.budget().total_variance());
    near(report.budget().closure_residual(), 0.0);
    let bytes = result.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
    assert_eq!(replayed.attribution().unwrap().budget(), report.budget());
    let recalculated = prepared.recalculate(&result, &context).unwrap();
    assert!(
        recalculated
            .recalculation()
            .unwrap()
            .iter()
            .all(|entry| entry.status == NodeRecalcStatus::Reused)
    );
    assert_eq!(recalculated.export().unwrap(), bytes);

    plan.nodes.pop();
    plan.nodes.push(attribute_stack("coherent_stack", "missing"));
    let refusal = plan.compile(&context).err().unwrap();
    assert_deferred_premise(TableOperation::Attribute, "layer_absent", Supply::None);
    assert_eq!(refusal.details(), [reason_details::law_plan::LAYER_ABSENT]);
}

fn check_transported_stacking_matrix_cases(acceptance: &mut CompiledAcceptance) {
    use antecedent_core::reason_code::RefusalClass;
    use antecedent_stats::result_law::{Operation, Premise, Supply, TableOperation, Unmet, admit};
    let context = ctx();
    let mut plan = stacking_plan(&context, true, ValidationRelation::Disjoint);
    let mut stack = plan.nodes.pop().unwrap();
    let LawPlanOperation::FittedGaussian { declaration: other } = &mut plan.nodes[1].operation
    else {
        unreachable!();
    };
    other.target_population = "target".into();
    for mechanism in &mut other.mechanisms {
        mechanism.population = "target".into();
    }
    let LawPlanOperation::Transport { mut declaration, .. } =
        fitted_transport_plan().nodes.remove(1).operation
    else {
        unreachable!()
    };
    declaration.mechanisms.clear();
    declaration.selection_diagrams[0].selection_nodes.clear();
    plan.nodes.push(LawPlanNode {
        id: "transport".into(),
        operation: LawPlanOperation::Transport { input: "a".into(), declaration },
    });
    plan.output = "transport".into();
    let transported = plan.compile(&context).unwrap().execute(&context).unwrap();
    let population = transported
        .output()
        .law()
        .declaration()
        .coordinates()
        .column(0)
        .unwrap()
        .quantity()
        .population;

    let LawPlanOperation::Stack { inputs, declaration } = &mut stack.operation else {
        unreachable!()
    };
    inputs[0] = "transport".into();
    let StackDeclaration::Fit { validation_population, .. } = declaration.as_mut() else {
        unreachable!()
    };
    *validation_population = population.to_hex();
    plan.output.clone_from(&stack.id);
    plan.nodes.push(stack);
    let fitted = plan.compile(&context).unwrap().execute(&context).unwrap();
    let fixture = acceptance.observed_predictive_model_fixture();
    acceptance.check(&["transport", "stack"], fixture, &fitted.nodes()[2..]);
    let declaration = fitted.output().law().declaration();
    assert!(declaration.transport().is_none());
    assert!(declaration.obligations().iter().any(|o| o.kind() == "selection_diagram"));

    let mut intervened = plan.clone();
    intervened.nodes.push(LawPlanNode {
        id: "action".into(),
        operation: LawPlanOperation::Intervene {
            input: "stack".into(),
            values: vec![("x".into(), 1.0)],
        },
    });
    intervened.output = "action".into();
    let refusal = intervened.compile(&context).unwrap().execute(&context).err().unwrap();
    let expected = Unmet {
        premise: Premise::OperationDeclared(Operation::InterventionLaw),
        supply: Supply::Assume,
    };
    assert_eq!(admit(TableOperation::Intervene, fitted.output().law()), Err(vec![expected]));
    let [external] = refusal.refusals.as_slice() else {
        panic!("one missing intervention-law premise")
    };
    assert_eq!(external.detail, details::OPERATION_UNDECLARED);
    assert_eq!(external.offending.as_deref(), Some(expected.to_string().as_str()));
    assert_eq!(
        reason_details::class_of(&external.detail, external.code),
        Some(RefusalClass::Scientific)
    );
    acceptance.check_refusal(
        &["transport", "stack", "intervene"],
        fixture,
        "intervention_law",
        Supply::Assume,
    );

    plan.nodes.push(reconcile_stack("stack"));
    plan.output = "coherent_stack".into();
    let fitted = plan.compile(&context).unwrap().execute(&context).unwrap();
    acceptance.check(&["transport", "stack", "reconcile"], fixture, &fitted.nodes()[2..]);
    let bytes = fitted.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(fitted.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
}

#[test]
fn interval_refuses_a_level_that_rounds_both_tails_to_the_median() {
    let mut plan = fitted_transport_plan();
    plan.nodes.push(LawPlanNode {
        id: "tiny".into(),
        operation: LawPlanOperation::ModelInterval {
            input: plan.output.clone(),
            declaration: ModelIntervalDeclaration {
                column: "x".into(),
                level: f64::MIN_POSITIVE,
                tolerance: 1e-8,
            },
        },
    });
    plan.output = "tiny".into();
    assert!(plan.compile(&ctx()).is_err());
}

fn check_aggregate_and_interval_matrix_cases(acceptance: &mut CompiledAcceptance) {
    let context = ctx();
    let fixture = acceptance.observed_predictive_model_fixture();
    let mut plan = fitted_transport_plan();
    plan.nodes.push(LawPlanNode {
        id: "sum".into(),
        operation: LawPlanOperation::Aggregate {
            input: "target".into(),
            rows: vec![StructureRow::sum_of("x_plus_y", &["x", "y"])],
        },
    });
    plan.output = "sum".into();
    let result = plan.compile(&context).unwrap().execute(&context).unwrap();
    acceptance.check(&["transport", "aggregate"], fixture, &result.nodes()[1..]);
    let output = result.output().law();
    assert_eq!(output.law().mean().unwrap(), vec![18.0]);
    near(output.law().covariance().unwrap()[0], 17.0);
    assert!(output.declaration().transport().is_some());
    assert_eq!(
        output.declaration().obligations(),
        result.nodes()[1].law().declaration().obligations()
    );

    plan.nodes.push(LawPlanNode {
        id: "band".into(),
        operation: LawPlanOperation::ModelInterval {
            input: "sum".into(),
            declaration: ModelIntervalDeclaration {
                column: "x_plus_y".into(),
                level: 0.5,
                tolerance: 1e-8,
            },
        },
    });
    plan.output = "band".into();
    let compiled = plan.compile(&context).unwrap();
    let result = compiled.execute(&context).unwrap();
    acceptance.check_output(
        &["transport", "aggregate", "interval.model_based"],
        fixture,
        &result.nodes()[1..],
        Some("unmeasurable"),
    );
    let report = result.model_interval().unwrap();
    assert_eq!(report.id(), "band");
    assert_eq!(report.law_identity(), result.output().law().identity());
    let bounds = report.bounds();
    assert_eq!(bounds.column(), "x_plus_y");
    near(bounds.lower().midpoint() + bounds.upper().midpoint(), 36.0);
    assert!((bounds.upper().midpoint() - 18.0 - 0.674_489_75 * 17.0_f64.sqrt()).abs() < 1e-6);
    let bytes = result.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
    assert_eq!(replayed.model_interval().unwrap().bounds(), bounds);
    let reused = compiled.recalculate(&result, &context).unwrap();
    assert!(
        reused.recalculation().unwrap().iter().all(|node| node.status == NodeRecalcStatus::Reused)
    );
    assert_eq!(reused.export().unwrap(), bytes);
}

#[test]
fn model_interval_column_level_and_tolerance_reach_compiled_report() {
    let context = ctx();
    let mut cases = Vec::new();
    for (column, mean, sd) in [("x", 4.0_f64, 1.0_f64), ("y", 14.0, 10.0_f64.sqrt())] {
        for (level, z) in [(0.5_f64, 0.674_489_750_196_081_7_f64), (0.9, 1.644_853_626_951_472_2)] {
            for tolerance in [1e-4_f64, 1e-8] {
                let mut plan = fitted_transport_plan();
                plan.nodes.push(LawPlanNode {
                    id: "band".into(),
                    operation: LawPlanOperation::ModelInterval {
                        input: "target".into(),
                        declaration: ModelIntervalDeclaration {
                            column: column.into(),
                            level,
                            tolerance,
                        },
                    },
                });
                plan.output = "band".into();
                let result = plan.compile(&context).unwrap().execute(&context).unwrap();
                let bounds = result.model_interval().unwrap().bounds();
                assert_eq!(bounds.column(), column);
                assert_eq!(bounds.level().to_bits(), level.to_bits());
                for (quantile, expected) in
                    [(bounds.lower(), mean - z * sd), (bounds.upper(), mean + z * sd)]
                {
                    assert!((quantile.midpoint() - expected).abs() < 1e-7);
                    // A Gaussian quantile is closed-form; the declared numerical
                    // tolerance does not widen its exact bracket.
                    assert_eq!(quantile.lower().to_bits(), quantile.upper().to_bits());
                    assert_eq!(quantile.tolerance().to_bits(), 0.0_f64.to_bits());
                }
                let bytes = result.export().unwrap();
                let restored =
                    consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
                assert_eq!(restored.model_interval().unwrap().bounds(), bounds);
                cases.push(((column, level.to_bits(), tolerance.to_bits()), result.identity()));
            }
        }
    }
    for (key, identity) in &cases {
        for (other_key, other_identity) in &cases {
            assert_eq!(key == other_key, identity == other_identity);
        }
    }
    for (column, level, tolerance) in [("missing", 0.5, 1e-8), ("x", 1.0, 1e-8), ("x", 0.5, 0.0)] {
        let mut plan = fitted_transport_plan();
        plan.nodes.push(LawPlanNode {
            id: "bad".into(),
            operation: LawPlanOperation::ModelInterval {
                input: "target".into(),
                declaration: ModelIntervalDeclaration { column: column.into(), level, tolerance },
            },
        });
        plan.output = "bad".into();
        assert!(plan.compile(&context).is_err());
    }
}

#[test]
fn mixture_model_interval_brackets_are_certified_at_requested_tolerance() {
    let context = ctx();
    let mut cases = Vec::new();
    for (column, index) in [("x", 0_usize), ("y", 1_usize)] {
        for level in [0.5_f64, 0.9] {
            for tolerance in [1e-3_f64, 1e-6] {
                let mut plan = stacking_plan(&context, true, ValidationRelation::Disjoint);
                plan.nodes.push(LawPlanNode {
                    id: "band".into(),
                    operation: LawPlanOperation::ModelInterval {
                        input: "stack".into(),
                        declaration: ModelIntervalDeclaration {
                            column: column.into(),
                            level,
                            tolerance,
                        },
                    },
                });
                plan.output = "band".into();
                let result = plan.compile(&context).unwrap().execute(&context).unwrap();
                let bounds = result.model_interval().unwrap().bounds();
                let ResultLaw::Mixture(law) = result.output().law().law() else {
                    panic!("expected Gaussian mixture")
                };
                assert_eq!(law.components().len(), 2);
                // Independent mixture CDF from the component means and diagonal
                // variances, rather than the mixture quantile routine.
                let cdf = |value: f64| {
                    law.weights()
                        .iter()
                        .zip(law.components())
                        .map(|(weight, component)| {
                            let mean = component.mean()[index];
                            let sd = component.covariance()[index * 2 + index].sqrt();
                            weight * antecedent_kernels::norm_cdf((value - mean) / sd)
                        })
                        .sum::<f64>()
                };
                let tail = (1.0 - level) / 2.0;
                assert_eq!(bounds.column(), column);
                assert_eq!(bounds.level().to_bits(), level.to_bits());
                for (bracket, p) in [(bounds.lower(), tail), (bounds.upper(), 1.0 - tail)] {
                    assert_eq!(bracket.tolerance().to_bits(), tolerance.to_bits());
                    assert!(bracket.width() > 0.0 && bracket.width() <= tolerance);
                    assert!(cdf(bracket.lower()) <= p + 1e-12);
                    assert!(cdf(bracket.upper()) >= p - 1e-12);
                }
                let bytes = result.export().unwrap();
                let replay =
                    consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
                assert_eq!(replay.model_interval().unwrap().bounds(), bounds);
                cases.push((
                    (column, level.to_bits(), tolerance.to_bits()),
                    result.identity(),
                    bytes,
                ));
            }
        }
    }
    for (key, identity, bytes) in &cases {
        for (other_key, other_identity, other_bytes) in &cases {
            assert_eq!(key == other_key, identity == other_identity);
            assert_eq!(key == other_key, bytes == other_bytes);
        }
    }
}

fn decision_request() -> LawDecisionDeclaration {
    use antecedent_contract::{QuantityRole, ScientificQuantity};
    use antecedent_design::decision_artifact::DecisionContractArtifact;
    use antecedent_design::decision_contract::{
        ActionKind, DecisionAction, DecisionContract, DecisionCriterion, StructuralPolicy,
        UtilityExpr,
    };
    let quantities = |regime: &str| {
        ["x", "y"].map(|variable| ScientificQuantity {
            variable_id: variable.into(),
            variable_name: variable.into(),
            role: QuantityRole::Outcome,
            units: "u".into(),
            population_id: "source".into(),
            regime_id: regime.into(),
            horizon: 0,
            functional_id: "outcome".into(),
            conditioning: Vec::new(),
            transform_id: "identity".into(),
        })
    };
    let low = quantities("do(x=1)");
    let high = quantities("do(x=2)");
    let action = |id: &str, outcome: &ScientificQuantity| DecisionAction {
        id: id.into(),
        kind: ActionKind::Intervention,
        inputs: vec![outcome.clone()],
        utility: UtilityExpr::Input(0),
    };
    let artifact = DecisionContractArtifact::new(DecisionContract {
        actions: vec![action("low", &low[1]), action("high", &high[1])],
        utility_units: "u".into(),
        criterion: DecisionCriterion::PosteriorExpectedUtility,
        constraints: Vec::new(),
        target_population: "source".into(),
        horizon: 0,
        structural_policy: StructuralPolicy::ReportOnly,
    })
    .unwrap();
    LawDecisionDeclaration {
        contract: artifact.to_bytes("law_plan_decision").unwrap(),
        contract_identity: artifact.identity().into(),
        laws: [low, high]
            .iter()
            .map(|names| DecisionLawBinding {
                quantities: names.iter().map(Into::into).collect(),
                assumed_intervention_regimes: None,
            })
            .collect(),
        draws: 256,
        seed: 39,
    }
}

fn check_decision_matrix_case(acceptance: &mut CompiledAcceptance) {
    use antecedent_contract::OBSERVATIONAL_REGIME;
    use antecedent_design::decision_eval::Verdict;
    use antecedent_design::law_demand::{IGNORABILITY_KIND, POSITIVITY_KIND};
    use antecedent_stats::result_law::{Supply, TableOperation};
    let context = ctx();
    let mut plan = fitted_transport_plan();
    plan.nodes.truncate(1);
    for (id, value) in [("low", 1.0), ("high", 2.0)] {
        plan.nodes.push(LawPlanNode {
            id: id.into(),
            operation: LawPlanOperation::Intervene {
                input: "source".into(),
                values: vec![("x".into(), value)],
            },
        });
    }
    plan.nodes.push(LawPlanNode {
        id: "decision".into(),
        operation: LawPlanOperation::Decide {
            inputs: vec!["low".into(), "high".into()],
            declaration: Box::new(decision_request()),
        },
    });
    plan.output = "decision".into();
    let result = plan.compile(&context).unwrap().execute(&context).unwrap();
    let low = result.nodes()[1].law();
    let high = result.nodes()[2].law();
    assert_eq!(low.declaration().reading().kind().name(), "interventional");
    let low_schedule = low
        .declaration()
        .coordinates()
        .column(0)
        .unwrap()
        .quantity()
        .regime
        .schedule()
        .expect("an intervention is a regime schedule");
    let high_schedule =
        high.declaration().coordinates().column(0).unwrap().quantity().regime.schedule().unwrap();
    assert_ne!(low_schedule, high_schedule);
    acceptance.check_output(
        &["intervene", "decide"],
        acceptance.observed_predictive_model_fixture(),
        &result.nodes()[1..2],
        Some("preserves"),
    );
    let verdict = &result.decision().unwrap().result().verdict;
    assert_eq!(*verdict, Verdict::UniquelyOptimal("high".into()));
    let bytes = result.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
    assert_eq!(&replayed.decision().unwrap().result().verdict, verdict);

    let LawPlanOperation::Decide { inputs, declaration } =
        &mut plan.nodes.last_mut().unwrap().operation
    else {
        unreachable!()
    };
    inputs[0] = "source".into();
    for quantity in &mut declaration.laws[0].quantities {
        quantity.regime_id = OBSERVATIONAL_REGIME.into();
    }
    let refused = plan.compile(&context).unwrap().execute(&context).err().unwrap();
    assert_eq!(refused.details(), [reason_details::law_demand::ASSUMPTION_REQUIRED]);
    let unmet =
        antecedent_stats::result_law::admit(TableOperation::Decide, result.nodes()[0].law())
            .unwrap_err();
    assert_eq!(unmet.len(), 1);
    assert_eq!(unmet[0].supply, Supply::Assume);

    let LawPlanOperation::Decide { declaration, .. } =
        &mut plan.nodes.last_mut().unwrap().operation
    else {
        unreachable!()
    };
    declaration.laws[0].assumed_intervention_regimes = Some(vec!["do(x=1)".into(); 2]);
    let supplied = plan.compile(&context).unwrap().execute(&context).unwrap();
    let report = supplied.decision().unwrap();
    for kind in [IGNORABILITY_KIND, POSITIVITY_KIND] {
        assert!(report.result().assumptions.iter().any(|note| note.contains(kind)));
    }
    let bytes = supplied.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(supplied.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
}

#[test]
fn withdrawing_upstream_evidence_invalidates_the_decision_and_history_replays() {
    use antecedent_core::recalc::ChangeKind;
    use antecedent_design::decision_eval::Verdict;

    let context = ctx();
    let mut plan = fitted_transport_plan();
    plan.nodes.truncate(1);
    for (id, value) in [("low", 1.0), ("high", 2.0)] {
        plan.nodes.push(LawPlanNode {
            id: id.into(),
            operation: LawPlanOperation::Intervene {
                input: "source".into(),
                values: vec![("x".into(), value)],
            },
        });
    }
    plan.nodes.push(LawPlanNode {
        id: "decision".into(),
        operation: LawPlanOperation::Decide {
            inputs: vec!["low".into(), "high".into()],
            declaration: Box::new(decision_request()),
        },
    });
    plan.output = "decision".into();
    let compiled = plan.compile(&context).unwrap();
    let result = compiled.execute(&context).unwrap();
    let verdict = result.decision().unwrap().result().verdict.clone();
    assert_eq!(verdict, Verdict::UniquelyOptimal("high".into()));
    let bytes = result.export().unwrap();

    let LawPlanOperation::Intervene { values, .. } = &mut plan.nodes[1].operation else {
        unreachable!("the low regime is the second node");
    };
    values[0].1 = 50.0;
    let prepared = plan.compile(&context).unwrap();
    let recalculated = prepared.recalculate(&result, &context).unwrap();
    let decision =
        recalculated.recalculation().unwrap().iter().find(|entry| entry.id == "decision").unwrap();
    assert!(matches!(
        decision.status,
        NodeRecalcStatus::Recomputed { ref origin, change: ChangeKind::Modified, .. }
            if origin == "low"
    ));
    assert_ne!(recalculated.export().unwrap(), bytes);
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.decision().unwrap().result().verdict, verdict);
    assert_eq!(replayed.export().unwrap(), bytes);
}

fn assert_deferred_premise(
    operation: antecedent_stats::result_law::TableOperation,
    premise: &str,
    supply: antecedent_stats::result_law::Supply,
) {
    let matrix: serde_json::Value =
        serde_json::from_str(include_str!("../../../contract/composition_acceptance.json"))
            .unwrap();
    let spec = matrix["specifications"]
        .as_array()
        .unwrap()
        .iter()
        .find(|spec| spec["operation"] == operation.name())
        .unwrap();
    let prediction = spec["premises"]
        .as_array()
        .unwrap()
        .iter()
        .find(|candidate| candidate["id"] == premise)
        .unwrap();
    assert_eq!(prediction["supply"], supply.name());
    assert_eq!(prediction["checked_at_admission"], false);
}

#[test]
fn law_plan_stacking_checks_population_and_each_validation_origin() {
    use antecedent_stats::result_law::{Supply, TableOperation};
    assert_deferred_premise(TableOperation::Stack, "validation_overlaps_fit", Supply::Evidence);
    assert_deferred_premise(TableOperation::Stack, "weights_across_populations", Supply::Assume);
    let context = ctx();
    for same_population in [true, false] {
        for relation in [
            ValidationRelation::Disjoint,
            ValidationRelation::OwnTraining,
            ValidationRelation::OtherCandidateTraining,
            ValidationRelation::UnknownRows,
        ] {
            let plan = stacking_plan(&context, same_population, relation);
            let result = plan.compile(&context).unwrap().execute(&context);
            let expected = if same_population {
                match relation {
                    ValidationRelation::Disjoint => None,
                    ValidationRelation::OwnTraining
                    | ValidationRelation::OtherCandidateTraining => {
                        Some(reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAPS_FIT)
                    }
                    ValidationRelation::UnknownRows => Some(
                        reason_details::mechanism_revision::MEMBERSHIP_VALIDATION_OVERLAP_UNKNOWN,
                    ),
                }
            } else {
                Some(reason_details::law_plan::WEIGHTS_ACROSS_POPULATIONS)
            };
            if let Some(expected) = expected {
                assert!(result.err().unwrap().details().contains(&expected));
            } else {
                assert!(result.is_ok());
            }
        }
    }
}

#[test]
fn sampled_source_stack_transfers_by_id_and_replays_its_draw_plan() {
    let context = ctx();
    let mut plan = stacking_plan(&context, true, ValidationRelation::Disjoint);
    let mut source = plan.nodes.pop().unwrap();
    let LawPlanOperation::Stack { inputs, declaration } = source.operation else { unreachable!() };
    source.operation = LawPlanOperation::SampledStack { inputs, declaration, draws: 41, seed: 33 };
    plan.nodes.push(source);
    let evidence = SourceId::from_digest(SemanticDigest::from_bytes([45; 32]));
    plan.nodes.push(fit_candidate("x", "target", evidence, 3.0));
    plan.nodes.push(fit_candidate("y", "target", evidence, 7.0));
    plan.nodes.push(LawPlanNode {
        id: "carried".into(),
        operation: LawPlanOperation::Stack {
            inputs: vec!["stack".into(), "y".into(), "x".into()],
            declaration: Box::new(StackDeclaration::MappedTransfer {
                assumption: "weights carry".into(),
                pairs: vec![("a".into(), "x".into()), ("b".into(), "y".into())],
            }),
        },
    });
    plan.output = "carried".into();
    let result = plan.compile(&context).unwrap().execute(&context).unwrap();
    assert_eq!(result.nodes()[2].law().law().as_draws().unwrap().len(), 41);
    let ResultLaw::Mixture(target) = result.output().law().law() else { unreachable!() };
    assert!(target.weights()[1] > 0.999);
    let bytes = result.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
}

#[test]
fn law_plan_stacking_requires_and_carries_weight_transfer_assumption() {
    let context = ctx();
    let mut plan = stacking_plan(&context, true, ValidationRelation::Disjoint);
    let evidence = SourceId::from_digest(SemanticDigest::from_bytes([45; 32]));
    plan.nodes.push(fit_candidate("target_a", "target", evidence, 3.0));
    plan.nodes.push(fit_candidate("target_b", "target", evidence, 7.0));
    for assumption in ["", "the predictive weights carry to the target"] {
        let mut candidate = plan.clone();
        candidate.nodes.push(LawPlanNode {
            id: "carried".into(),
            operation: LawPlanOperation::Stack {
                inputs: vec!["stack".into(), "target_b".into(), "target_a".into()],
                declaration: Box::new(StackDeclaration::MappedTransfer {
                    assumption: assumption.into(),
                    pairs: vec![("a".into(), "target_a".into()), ("b".into(), "target_b".into())],
                }),
            },
        });
        candidate.output = "carried".into();
        let result = candidate.compile(&context).unwrap().execute(&context);
        if assumption.is_empty() {
            assert_eq!(
                result.err().unwrap().details(),
                [reason_details::law_plan::WEIGHTS_ACROSS_POPULATIONS]
            );
        } else {
            let result = result.unwrap();
            let output = result.output().law();
            let ResultLaw::Mixture(target) = output.law() else { panic!("missing target mixture") };
            let ResultLaw::Mixture(source) = result.nodes()[2].law().law() else {
                panic!("missing source mixture")
            };
            for (&target, &source) in target.weights().iter().zip(source.weights().iter().rev()) {
                near(target, source);
            }
            assert!(
                output
                    .declaration()
                    .obligations()
                    .iter()
                    .any(|entry| entry.kind() == "weights_across_populations")
            );
            let bytes = result.export().unwrap();
            let replayed =
                consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
            assert_eq!(replayed.export().unwrap(), bytes);
        }
    }
}

#[test]
fn law_plan_runs_two_producers_and_replays_one_artifact() {
    use antecedent_core::physical_operator::PhysicalEffect;
    let plan = law_plan();
    let context = ctx();
    let prepared = plan.compile(&context).unwrap();
    let operators = prepared.lowered().physical().operators();
    assert_eq!(operators.len(), 2);
    assert_eq!(operators[0].effect(), PhysicalEffect::Scan);
    assert_eq!(operators[1].effect(), PhysicalEffect::Condition);
    let result = prepared.execute(&context).unwrap();
    assert_eq!(result.identity(), prepared.identity());
    assert_eq!(result.nodes()[0].names(), ["q_sum", "last_month", "first_two_months"]);
    assert_eq!(result.nodes()[0].unit(), "temporal.nowcast");
    let output = result.output();
    assert_eq!(output.id(), "coherent");
    assert_eq!(output.unit(), "propagation_chain.law_reconciliation");
    let total = output.names().iter().position(|name| name == "q_sum").unwrap();
    let first = output.names().iter().position(|name| name == "first_two_months").unwrap();
    let last = output.names().iter().position(|name| name == "last_month").unwrap();
    assert_ne!(output.names(), result.nodes()[0].names());
    for (index, name) in output.names().iter().enumerate() {
        let parent = &result.nodes()[0];
        let parent_index = parent.names().iter().position(|candidate| candidate == name).unwrap();
        assert_eq!(
            output.law().declaration().coordinates().column(index),
            parent.law().declaration().coordinates().column(parent_index)
        );
    }
    let values = output.law().law().as_draws().unwrap().values();
    assert_eq!(values.len(), 16 * 3);
    for row in values.chunks_exact(3) {
        near(row[total], row[first] + row[last]);
    }

    let bytes = result.export().unwrap();
    let replayed = consume_law_plan_artifact(&bytes, Some(result.identity()), &context).unwrap();
    assert_eq!(replayed.export().unwrap(), bytes);
    for (produced, replayed) in result.nodes().iter().zip(replayed.nodes()) {
        assert_eq!(produced.law(), replayed.law());
    }
    assert!(consume_law_plan_artifact(&bytes, Some(output.law().identity()), &context).is_err());
    let content = output.law().content_digest().to_hex();
    let offset =
        bytes.windows(content.len()).position(|window| window == content.as_bytes()).unwrap();
    let mut edited = bytes;
    edited[offset] = if edited[offset] == b'0' { b'1' } else { b'0' };
    assert_eq!(
        consume_law_plan_artifact(&edited, None, &context).err().unwrap().details(),
        [details::ARTIFACT_REFUSED]
    );

    let mut reversed = plan;
    reversed.nodes.reverse();
    assert!(reversed.compile(&context).is_err());
}

#[test]
fn law_plan_recalculates_only_changed_nodes_and_their_dependents() {
    use antecedent_core::recalc::ChangeKind;

    let context = ctx();
    let mut plan = law_plan();
    let LawPlanOperation::Nowcast { declaration } = &mut plan.nodes[0].operation else {
        unreachable!();
    };
    // Make the nowcast expensive enough that the reconciliation-only run can use a work
    // budget under which a fresh execution would refuse.
    declaration.clock = 40;
    declaration.observed[0].values.resize(40, None);
    let prepared = plan.compile(&context).unwrap();
    let original = prepared.execute(&context).unwrap();
    let unchanged =
        prepared.recalculate(&original, &context.with_composition_work_limit(0)).unwrap();
    assert!(
        unchanged
            .recalculation()
            .unwrap()
            .iter()
            .all(|node| node.status == NodeRecalcStatus::Reused)
    );
    assert_eq!(unchanged.export().unwrap(), original.export().unwrap());

    let LawPlanOperation::Reconcile { declaration, .. } = &mut plan.nodes[1].operation else {
        unreachable!();
    };
    declaration.seed += 1;
    let prepared = plan.compile(&context).unwrap();
    let small_budget = context.with_composition_work_limit(2_000);
    assert_eq!(prepared.execute(&small_budget).err().unwrap().details(), [details::RESOURCE_LIMIT]);
    let recalculated = prepared.recalculate(&original, &small_budget).unwrap();
    let receipt = recalculated.recalculation().unwrap();
    assert_eq!(receipt[0].id, "forecast");
    assert_eq!(receipt[0].status, NodeRecalcStatus::Reused);
    assert_eq!(receipt[1].id, "coherent");
    assert_eq!(
        receipt[1].status,
        NodeRecalcStatus::Recomputed {
            origin: "coherent".into(),
            via: None,
            change: ChangeKind::Modified,
        }
    );
    assert_eq!(
        recalculated.nodes()[0].law().content_digest(),
        original.nodes()[0].law().content_digest()
    );
    assert_ne!(
        recalculated.output().law().content_digest(),
        original.output().law().content_digest()
    );
    assert_eq!(
        recalculated.export().unwrap(),
        prepared.execute(&context).unwrap().export().unwrap()
    );

    // A changed observation reaches the nowcast and its reconciliation, but not a sibling
    // nowcast. Keep the same declarations for both copies until the change to test name binding.
    let mut independent = plan.nodes[0].clone();
    independent.id = "independent".into();
    plan.nodes.insert(1, independent);
    let previous = plan.compile(&context).unwrap().execute(&context).unwrap();
    let LawPlanOperation::Nowcast { declaration } = &mut plan.nodes[0].operation else {
        unreachable!();
    };
    declaration.observed[0].values[0] = Some(3.0);
    let prepared = plan.compile(&context).unwrap();
    let recalculated = prepared.recalculate(&previous, &context).unwrap();
    let receipt = recalculated.recalculation().unwrap();
    assert_eq!(
        receipt[0].status,
        NodeRecalcStatus::Recomputed {
            origin: "forecast".into(),
            via: None,
            change: ChangeKind::Modified,
        }
    );
    assert_eq!(receipt[1].status, NodeRecalcStatus::Reused);
    assert_eq!(
        receipt[2].status,
        NodeRecalcStatus::Recomputed {
            origin: "forecast".into(),
            via: Some("forecast".into()),
            change: ChangeKind::Modified,
        }
    );
    assert_eq!(
        recalculated.nodes()[1].law().content_digest(),
        previous.nodes()[1].law().content_digest()
    );
    assert_ne!(
        recalculated.output().law().content_digest(),
        previous.output().law().content_digest()
    );
    assert_eq!(
        recalculated.export().unwrap(),
        prepared.execute(&context).unwrap().export().unwrap()
    );
}
