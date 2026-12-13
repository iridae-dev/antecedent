//! Complete-procedure coverage of the discovered-PAG transport contrast interval.
//!
//! Every replicate runs the whole procedure on fresh data: FCI on the source rows, the
//! enumeration of the discovered PAG's members, the identification of the effect in every
//! member, the estimate over the source and target rows, and the percentile interval on the
//! contrast of a point answer. A replicate whose procedure refuses (the class is not identified
//! in every member, or the answer is a structural range) is scored as a non-report, so the
//! coverage is of the whole procedure including its discovery and the rate at which it reports.
//!
//! Ignored tests run via `assurance/measurement.sh` (release build). The interval stays
//! unbound to any record until this design is measured.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::doc_markdown,
    reason = "The assurance runner parses the machine-readable assay identifiers verbatim."
)]

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;

use antecedent::analysis::compiled_discovered_temporal_transport::{
    DiscoveredTemporalClassStage, DiscoveredTemporalClassTransportRequest,
};
use antecedent::analysis::compiled_discovered_transport::{
    DiscoveredClassEvidence, DiscoveredClassStage, DiscoveredClassStageResult,
    DiscoveredClassTransportRequest, DiscoveredClassTransportRun,
};
use antecedent::analysis::discovered_transport::DiscoveredTransportError;
use antecedent::analysis::discovered_transport_estimate::AnswerKind;
use antecedent::analysis::discovered_transport_temporal::TemporalHorizon;
use antecedent::analysis::discovered_transport_trial::{
    TransportOutcomeSupport, TrialCompatibilityOptions, TrialCompatibleTransportConfidenceSet,
    TrialRandomization,
};
use antecedent_core::{
    ContinuousDomain, ExecutionContext, GridSpec, Lag, ResponseFunctional, ResponseQuery,
    TransportQuery, VariableId,
};
use antecedent_data::{TabularData, TimeSeriesData};
use antecedent_discovery::selective::{
    CiTestSpec, StaticAlgorithm, StaticDiscoveryContract, TemporalAlgorithm,
    TemporalDiscoveryContract,
};
use antecedent_stats::ci::GSquared;
use antecedent_stats::{
    CiBatchRequest, CiBatchResult, CiResult, CiWorkspace, ConditionalIndependenceTest,
    FdrAdjustment, MultipleTestingMethod, PreparedCiTest, SparseDiscreteCi, StatsError,
};
use common::measurement::{
    Construction, CoverageTally, REPORTED_LEVEL, RecordKey, ScopeFacts, grid_n, map_replicates,
    n_sim, smoke, stream_seed, unit_uniform, validation_seed,
};

const INTERVAL: &str = "percentile_bootstrap_or_logical_support";
const REPLICATES: u32 = 200;

fn discrete_ci() -> CiTestSpec {
    CiTestSpec::declared(
        "gsquared_analytic_sparse_fallback_symbolic_cmi_199_within_stratum_permutations",
        Arc::new(SparseDiscreteCi::new(199).unwrap()),
    )
}

fn static_discrete_ci() -> CiTestSpec {
    CiTestSpec::declared(
        "gsquared_analytic_sparse_fallback_symbolic_cmi_1023_within_stratum_permutations",
        Arc::new(SparseDiscreteCi::new(1023).unwrap()),
    )
}

/// Why a replicate reported no interval, as a short stable label.
fn refusal_label(error: &DiscoveredTransportError) -> String {
    if std::env::var_os("ANTECEDENT_TRANSPORT_TRACE_REFUSAL").is_some() {
        eprintln!("transport refusal detail: {error:?}");
    }
    match error {
        DiscoveredTransportError::Refused(refusal) => refusal.detail.to_owned(),
        other => other.to_string().chars().take(96).collect(),
    }
}

/// Why a discovery run failed, as a short label.
fn discovery_label(error: &impl std::fmt::Debug) -> String {
    format!("discovery: {error:?}").chars().take(96).collect()
}

/// The compiled transport program over the class a static search of `data` returns, with
/// `stage` asked of it: the route `antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile` compiles.
fn class_run(
    contract: &StaticDiscoveryContract,
    data: &TabularData,
    selection_targets: &[VariableId],
    member_bound: usize,
    stage: DiscoveredClassStage,
    ctx: &ExecutionContext,
) -> Result<DiscoveredClassTransportRun, String> {
    let request = DiscoveredClassTransportRequest::new(
        contract.clone(),
        data.clone(),
        selection_targets.to_vec(),
        query(),
        stage,
    )
    .with_member_bound(member_bound);
    antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile(
        request, ctx,
    )
    .map_err(|error| discovery_label(&error))?
    .execute(ctx)
    .map_err(|error| discovery_label(&error))
}

/// The bounded-outcome confidence set a compiled run's stage returned, or why it returned none.
fn confidence_set(
    run: DiscoveredClassTransportRun,
) -> Result<TrialCompatibleTransportConfidenceSet, String> {
    run.transport.map_err(|error| refusal_label(&error))?;
    match run.stage {
        Some(Ok(DiscoveredClassStageResult::TrialConfidenceSet(set))) => Ok(*set),
        Some(Ok(_)) => Err("stage: another result".to_owned()),
        Some(Err(error)) => Err(refusal_label(&error)),
        None => Err("stage: none".to_owned()),
    }
}

/// Counts of the reasons replicates reported nothing, printed so a coverage shortfall that comes
/// from the rate of reporting is told apart from one that comes from the intervals.
#[derive(Default)]
struct NonReports {
    reasons: BTreeMap<String, u32>,
    widths: Vec<f64>,
    total: usize,
}

impl NonReports {
    /// Score one replicate's outcome, keeping the reason it reported nothing.
    fn interval(&mut self, outcome: Result<(f64, f64), String>) -> Option<(f64, f64)> {
        self.total += 1;
        match outcome {
            Ok(interval)
                if interval.0.is_finite() && interval.1.is_finite() && interval.0 <= interval.1 =>
            {
                self.widths.push(interval.1 - interval.0);
                Some(interval)
            }
            Ok(_) => {
                *self.reasons.entry("invalid_interval".into()).or_default() += 1;
                None
            }
            Err(reason) => {
                *self.reasons.entry(reason).or_default() += 1;
                None
            }
        }
    }

    fn print(&self, test: &str, effect: f64, manifest_point: bool) {
        eprintln!("{test}: replicates that reported nothing, by reason: {:?}", self.reasons);
        let mut widths = self.widths.clone();
        widths.sort_by(f64::total_cmp);
        let median = widths.get(widths.len() / 2).copied().unwrap_or(f64::NAN);
        #[allow(clippy::cast_precision_loss, reason = "bounded simulation replicate counts")]
        let reporting_rate = widths.len() as f64 / self.total as f64;
        let width_over_effect = median / effect.abs();
        eprintln!(
            "{test}: reporting_rate={reporting_rate:.6} median_width={median:.6} \
             median_width_over_effect={width_over_effect:.6} manifest_point={manifest_point}"
        );
        if manifest_point && !smoke() {
            assert!(reporting_rate >= 0.9, "frozen manifest reporting rate must be at least .9");
            assert!(
                width_over_effect.is_finite() && width_over_effect <= 1.5,
                "frozen manifest median width must be at most 1.5 times the true effect"
            );
        }
    }
}

/// The interval of a point answer, or why the replicate reported none.
fn point_interval(
    estimate: &antecedent::analysis::discovered_transport_estimate::DiscoveredTransportEstimate,
) -> Result<(f64, f64), String> {
    let answer = estimate.answer();
    if answer.kind != AnswerKind::Point {
        return Err("structural_range".to_owned());
    }
    answer
        .interval
        .map(|i| (i.low, i.high))
        .ok_or_else(|| format!("no_interval:{:?}", answer.interval_reason))
}

fn v(i: u32) -> VariableId {
    VariableId::from_raw(i)
}

fn bern(seed: u64, p: f64) -> f64 {
    f64::from(unit_uniform(seed) < p)
}

/// `P(y = 1 | x, z, L)` of the structural model `x -> y <- z <- {c, d}`, `y -> r`, `z -> q`,
/// with a latent `L -> w` and `L -> y`.
fn p_y(x: f64, z: f64, l: f64) -> f64 {
    0.1 + 0.3 * x + 0.2 * z + 0.2 * l + 0.15 * x * z
}

/// `P(z = 1 | c, d)`: the mechanism that differs between the populations.
fn p_z(c: f64, d: f64, target: bool) -> f64 {
    if target { 0.85 - 0.3 * c - 0.3 * d } else { 0.15 + 0.3 * c + 0.3 * d }
}

fn study(rows: usize, target: bool, seed: u64) -> TabularData {
    let mut columns: Vec<Vec<f64>> = (0..8).map(|_| Vec::with_capacity(rows)).collect();
    for i in 0..rows as u64 {
        let draw = |k: u64| stream_seed(seed, i * 16 + k);
        let (c, d, l, x) =
            (bern(draw(0), 0.5), bern(draw(1), 0.5), bern(draw(2), 0.5), bern(draw(3), 0.5));
        let z = bern(draw(4), p_z(c, d, target));
        let w = bern(draw(5), 0.2 + 0.6 * l);
        let y = bern(draw(6), p_y(x, z, l));
        let q = bern(draw(7), 0.1 + 0.7 * z);
        let r = bern(draw(8), 0.2 + 0.6 * y);
        for (column, value) in columns.iter_mut().zip([x, y, z, c, d, w, q, r]) {
            column.push(value);
        }
    }
    let names: Vec<String> = (0..8).map(|i| format!("v{i}")).collect();
    TabularData::from_f64_columns(
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

/// `E*[y | do(x = a)]` by enumerating the target population's structural model.
fn truth(a: f64) -> f64 {
    let mut total = 0.0;
    for c in [0.0, 1.0] {
        for d in [0.0, 1.0] {
            for l in [0.0, 1.0] {
                for z in [0.0, 1.0] {
                    let pz = p_z(c, d, true);
                    total += 0.125 * if z > 0.5 { pz } else { 1.0 - pz } * p_y(a, z, l);
                }
            }
        }
    }
    total
}

fn construction() -> Construction {
    Construction {
        query: "DiscoveredTransport".into(),
        graph_class: "Pag".into(),
        structure: "discovered".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "transport.empirical_table_plugin".into(),
        interval_method: INTERVAL.into(),
        se_kind: "percentile_or_logical_support".into(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: "target_interventional_contrast.fci_cutoff_0_05_sparse_1023.trial_compatibility_fisher_exact_alpha_0_01.declared_selection_joint_pretreatment_standardization.bounded_outcome_confidence_set"
            .into(),
        identification: "discovered_class".into(),
        reported_level: REPORTED_LEVEL,
        unit: None,
    }
}

fn query() -> TransportQuery {
    TransportQuery::new(
        ResponseQuery::new(ResponseFunctional::MeanCurve {
            outcome: v(1),
            treatment: ContinuousDomain::new(v(0), GridSpec::Values(Arc::from([0.0, 1.0]))),
        }),
        "trial",
        "clinic",
        [v(0)],
    )
}

/// Actual production confidence set and its separately retained point-identification status.
struct PagConfidenceInterval {
    bounds: (f64, f64),
    identified_point: bool,
    logical_reason: Option<String>,
    unit: &'static str,
}

/// The unit the trial confidence set is published under, and the product this test scores.
const PAG_UNIT: &str = "design_based.discovered_trial_confidence_set";
const PAG_PRODUCT: &str =
    "transport.discovered_trial_confidence_set.trial_bounded_outcome_confidence_set";

/// The whole static procedure on one replicate, including scientifically unresolved points,
/// through the compiled `DiscoveredClassTransport` program with the confidence-set stage.
fn pag_interval(
    contract: &StaticDiscoveryContract,
    source: &TabularData,
    target: &TabularData,
    ctx: &ExecutionContext,
) -> Result<PagConfidenceInterval, String> {
    let mut evidence = DiscoveredClassEvidence::new(source.clone(), target.clone());
    evidence.bootstrap_replicates = REPLICATES;
    evidence.limits.operations = 2_000_000_000;
    let run = class_run(
        contract,
        source,
        &[v(2)],
        256,
        DiscoveredClassStage::TrialConfidenceSet {
            evidence,
            options: TrialCompatibilityOptions {
                alpha: 0.01,
                randomization: TrialRandomization::CompletelyRandomized,
            },
            support: TransportOutcomeSupport { lower: 0.0, upper: 1.0 },
        },
        ctx,
    )?;
    let set = confidence_set(run)?;
    if let Some(estimate) = set
        .retained_estimate()
        .filter(|_| std::env::var_os("ANTECEDENT_TRANSPORT_TRACE_TRIAL").is_some())
    {
        eprintln!(
            "trial compatibility: p={}, retained={:?}, members={:?}",
            estimate.compatibility().p_value,
            estimate.compatibility().retained_members(),
            estimate.estimate().members().iter().map(|m| match m {
                antecedent::analysis::discovered_transport_estimate::MemberOutcome::Estimated(e) => format!("{} => {:?}",e.expression,e.means),
                other => format!("{other:?}"),
            }).collect::<Vec<_>>()
        );
    }
    Ok(PagConfidenceInterval {
        bounds: set.bounds(),
        identified_point: set.kind()
            == antecedent::analysis::discovered_transport_trial::TrialConfidenceSetKind::IdentifiedSamplingInterval,
        logical_reason: set.logical_reason().map(|reason| format!("{reason:?}")),
        unit: set.publication_unit().ok_or_else(|| "no_publication_unit".to_owned())?,
    })
}

// The reporting-rate and median-width gates use every replicate in the look.
#[doc = "antecedent-measurement-group 697 grid whole"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_trial_confidence_set transport.discovered_trial_confidence_set.trial_bounded_outcome_confidence_set cov.discovered_transport.pag.frequentist.percentile_bootstrap_or_logical_support.l95.discovered_pag_transport_contrast_complete_procedure_coverage.v2_validation_not_applicable.fci_cutoff_0_05_sparse_1023_trial_compatibility_fisher_exact_alpha_0_01_declared_selection_joint_pretreatment_standardization_bounded_outcome_confidence_set"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_pag_transport_contrast_complete_procedure_coverage() {
    let n = grid_n(4000);
    let effect = truth(1.0) - truth(0.0);
    let mut non_reports = NonReports::default();
    let mut identified_points = 0_u32;
    let mut logical_bounds = BTreeMap::<String, u32>::new();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "discovered_pag_transport_contrast_complete_procedure_coverage",
            dgp: "latent_confounded_selection_on_z",
            interval: INTERVAL,
        },
        REPORTED_LEVEL,
    )
    .labelled(
        "fci_cutoff_0_05_sparse_1023_trial_compatibility_fisher_exact_alpha_0_01_declared_selection_joint_pretreatment_standardization_bounded_outcome_confidence_set",
    )
    .measures("capability", PAG_UNIT)
    .for_product(PAG_PRODUCT);
    for (rep, outcome) in map_replicates(n_sim(), |rep| {
        let seed = rep.wrapping_mul(1_000_003);
        let source = study(n, false, seed);
        let target = study(n, true, seed ^ 0x5eed);
        let algorithm_seed = validation_seed(rep);
        let ctx = ExecutionContext::for_tests(algorithm_seed);
        let mut contract = StaticDiscoveryContract::new(
            StaticAlgorithm::Fci,
            (0..8).map(VariableId::from_raw).collect(),
            static_discrete_ci(),
            algorithm_seed,
        );
        // FCI's ordinary nominal independence-test cutoff preserves power for indirect
        // relations. Dividing it by the number of pairs instead encourages false
        // independences and collider orientations. Whole-procedure coverage is measured
        // separately; this cutoff makes no graph-wide error-control claim.
        contract.constraints.alpha = 0.05;
        let interval = pag_interval(&contract, &source, &target, &ctx);
        (rep, interval)
    }) {
        let _ = rep;
        let unit = outcome.as_ref().ok().map(|set| set.unit);
        let outcome = outcome.map(|set| {
            if set.identified_point {
                identified_points += 1;
            } else if let Some(reason) = set.logical_reason {
                *logical_bounds.entry(reason).or_default() += 1;
            }
            set.bounds
        });
        let outcome = non_reports.interval(outcome);
        // A replicate whose procedure refused before the stage published nothing to bind.
        if let Some(unit) = unit {
            tally.bind_validation(
                &Construction { unit: Some(format!("capability\t{unit}")), ..construction() },
                ScopeFacts {
                    row_count: n as u64,
                    replicates_ok: Some(REPLICATES),
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
        }
        tally.record(outcome, effect);
    }
    // Logical support bounds are confidence sets, never identified-point reports.
    // Include their full widths in the original usefulness metric.
    non_reports.widths.sort_by(f64::total_cmp);
    let median = non_reports.widths.get(non_reports.widths.len() / 2).copied().unwrap_or(f64::NAN);
    let reporting_rate = f64::from(identified_points) / f64::from(tally.attempts());
    let width_over_effect = median / effect.abs();
    eprintln!(
        "discovered_pag_transport_contrast_complete_procedure_coverage: \
         identified_points={identified_points} logical_bounds={logical_bounds:?} \
         errors={:?} reporting_rate={reporting_rate:.6} median_width={median:.6} \
         median_width_over_effect={width_over_effect:.6}",
        non_reports.reasons,
    );
    if !smoke() {
        assert!(reporting_rate >= 0.9, "frozen identified-point reporting floor is .9");
        assert!(
            width_over_effect.is_finite() && width_over_effect <= 1.5,
            "frozen median confidence-set width is at most 1.5 times the true effect",
        );
    }
    tally.assert();
}

fn p_y_lagged(x: f64, z: f64) -> f64 {
    0.1 + 0.4 * x + 0.3 * z + 0.1 * x * z
}

/// A binary series: `z` autoregressive with a population-specific mechanism, `x` randomized,
/// `y_t` caused by `x_{t-1}` and `z_{t-1}`.
fn series(steps: usize, target: bool, seed: u64) -> (TimeSeriesData, TabularData) {
    let (mut xs, mut ys, mut zs) = (vec![0.0], vec![0.0], vec![0.0]);
    for t in 1..steps {
        let draw = |k: u64| stream_seed(seed, t as u64 * 4 + k);
        let pz = if target { 0.6 - 0.4 * zs[t - 1] } else { 0.2 + 0.5 * zs[t - 1] };
        zs.push(bern(draw(0), pz));
        xs.push(bern(draw(1), 0.5));
        ys.push(bern(draw(2), p_y_lagged(xs[t - 1], zs[t - 1])));
    }
    let columns = [("v0", xs.as_slice()), ("v1", ys.as_slice()), ("v2", zs.as_slice())];
    (
        TimeSeriesData::from_f64_columns(columns, 1_000_000_000).unwrap(),
        TabularData::from_f64_columns(columns).unwrap(),
    )
}

/// The unit the compiled temporal class transport runs under: its program lowers to the temporal
/// class envelope cell, whose unit owns the interval of every replicate.
const TEMPORAL_UNIT: &str = "temporal.discovered_temporal_class_envelope";

/// What one replicate of the whole temporal procedure returned: the interval or why it reported
/// none, and whether the class envelope was published (the replicate then names its unit).
struct TemporalReplicate {
    outcome: Result<(f64, f64), String>,
    published: bool,
}

/// The whole temporal procedure on one replicate through its compiled route
/// (`antecedent::analysis::compiled_discovered_temporal_transport::CompiledDiscoveredTemporalClassTransport::compile`): the class the compiled PCMCI+ search
/// returns on the source series, the temporal class at `horizon` read inside the transport
/// program (which publishes the class envelope's unit), identification in every member, the
/// windowed estimate and its block-bootstrap interval; or why the replicate reported none.
fn temporal_interval(
    contract: &TemporalDiscoveryContract,
    source: &TimeSeriesData,
    source_table: &TabularData,
    target_table: &TabularData,
    horizon: TemporalHorizon,
    ctx: &ExecutionContext,
) -> TemporalReplicate {
    let unpublished = |reason: String| TemporalReplicate { outcome: Err(reason), published: false };
    let mut evidence = DiscoveredClassEvidence::new(source_table.clone(), target_table.clone());
    evidence.bootstrap_replicates = REPLICATES;
    evidence.limits.operations = 2_000_000_000;
    let request = DiscoveredTemporalClassTransportRequest::new(
        contract.clone(),
        source.clone(),
        horizon,
        vec![v(2)],
        query(),
        DiscoveredTemporalClassStage::Estimate { evidence },
    )
    .with_member_bound(256);
    let run = match antecedent::analysis::compiled_discovered_temporal_transport::CompiledDiscoveredTemporalClassTransport::compile(request, ctx)
        .map_err(|error| discovery_label(&error))
        .and_then(|compiled| compiled.execute(ctx).map_err(|error| discovery_label(&error)))
    {
        Ok(run) => run,
        Err(reason) => return unpublished(reason),
    };
    if let Err(error) = &run.transport {
        return unpublished(refusal_label(error));
    }
    match run.estimate {
        Some(Ok(estimate)) => {
            TemporalReplicate { outcome: point_interval(&estimate), published: true }
        }
        Some(Err(error)) => {
            TemporalReplicate { outcome: Err(refusal_label(&error)), published: true }
        }
        None => unpublished("stage: none".to_owned()),
    }
}

fn temporal_construction() -> Construction {
    Construction {
        graph_class: "TemporalCpdag".into(),
        dependence: "block".into(),
        interval_method: "block_percentile_bootstrap".into(),
        se_kind: "percentile".into(),
        functional: "target_interventional_contrast.pcmci_plus_full_allowed_edge_holm_including_contemporaneous.v1".into(),
        unit: Some(format!("capability\t{TEMPORAL_UNIT}")),
        ..construction()
    }
}

/// Complete-procedure coverage of the temporal contrast interval: PCMCI+ on the source series,
/// the temporal class at horizon one, identification in every member, the estimate over the
/// windowed tables and the circular block bootstrap interval, in every replicate.
#[doc = "antecedent-measurement-group 698 grid"]
#[doc = "antecedent-measurement-assay capability:temporal.discovered_temporal_class_envelope transport.cpdag_class_envelope.temporal_three_variable_complete_procedure cov.discovered_transport.temporal_cpdag.frequentist.block_percentile_bootstrap.l95.discovered_temporal_transport_contrast_complete_procedure_coverage.v2_validation_not_applicable.full_allowed_edge_holm_including_contemporaneous_v1"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_temporal_transport_contrast_complete_procedure_coverage() {
    let steps = grid_n(4000);
    let pi = 0.6 / 1.4;
    let truth = |a: f64| (1.0 - pi) * p_y_lagged(a, 0.0) + pi * p_y_lagged(a, 1.0);
    let effect = truth(1.0) - truth(0.0);
    let mut non_reports = NonReports::default();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "discovered_temporal_transport_contrast_complete_procedure_coverage",
            dgp: "lagged_selection_on_autoregressive_z",
            interval: "block_percentile_bootstrap",
        },
        REPORTED_LEVEL,
    )
    .labelled("full_allowed_edge_holm_including_contemporaneous_v1")
    .measures("capability", TEMPORAL_UNIT)
    .for_product("transport.cpdag_class_envelope.temporal_three_variable_complete_procedure");
    for replicate in map_replicates(n_sim(), |rep| {
        let seed = rep.wrapping_mul(1_000_003);
        let (source, source_table) = series(steps, false, seed);
        let (_, target_table) = series(steps, true, seed ^ 0x5eed);
        let algorithm_seed = validation_seed(rep);
        let ctx = ExecutionContext::for_tests(algorithm_seed);
        let mut contract = TemporalDiscoveryContract::new(
            TemporalAlgorithm::PcmciPlus,
            (0..3).map(VariableId::from_raw).collect(),
            discrete_ci(),
            algorithm_seed,
        );
        contract.fdr = Some(FdrAdjustment {
            method: MultipleTestingMethod::Holm,
            exclude_contemporaneous: false,
        });
        temporal_interval(
            &contract,
            &source,
            &source_table,
            &target_table,
            TemporalHorizon { horizon_steps: 1, history: None },
            &ctx,
        )
    }) {
        let outcome = non_reports.interval(replicate.outcome);
        if replicate.published {
            tally.bind_validation(
                &temporal_construction(),
                ScopeFacts {
                    row_count: steps as u64,
                    replicates_ok: Some(REPLICATES),
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
        }
        tally.record(outcome, effect);
    }
    non_reports.print(
        "discovered_temporal_transport_contrast_complete_procedure_coverage",
        effect,
        false,
    );
    tally.assert();
}

/// Six binary variables with two lags. `x` (variable 0) is randomized; `y` (1) is caused by
/// `x_{t-2}` and `z_{t-2}`; `z` (2) is autoregressive with a population-specific mechanism and is
/// the selected cause; `w` (3) is a nuisance autoregressive at lag two; `q` (4) is caused by
/// `z_{t-1}`; `r` (5) is caused by `y_{t-1}`. The template's largest lag is two.
fn series_two_lags(steps: usize, target: bool, seed: u64) -> (TimeSeriesData, TabularData) {
    let mut columns: Vec<Vec<f64>> = (0..6).map(|_| vec![0.0; 2]).collect();
    for t in 2..steps {
        let draw = |k: u64| stream_seed(seed, t as u64 * 8 + k);
        let (x, y, z, w) = (0, 1, 2, 3);
        let pz = if target { 0.6 - 0.4 * columns[z][t - 1] } else { 0.2 + 0.5 * columns[z][t - 1] };
        let values = [
            bern(draw(1), 0.5),
            bern(draw(2), p_y_lagged(columns[x][t - 2], columns[z][t - 2])),
            bern(draw(0), pz),
            bern(draw(3), 0.2 + 0.5 * columns[w][t - 2]),
            bern(draw(4), 0.1 + 0.7 * columns[z][t - 1]),
            bern(draw(5), 0.2 + 0.6 * columns[y][t - 1]),
        ];
        for (column, value) in columns.iter_mut().zip(values) {
            column.push(value);
        }
    }
    let named: Vec<(String, &[f64])> =
        columns.iter().enumerate().map(|(i, c)| (format!("v{i}"), c.as_slice())).collect();
    let pairs = || named.iter().map(|(name, column)| (name.as_str(), *column));
    (
        TimeSeriesData::from_f64_columns(pairs(), 1_000_000_000).unwrap(),
        TabularData::from_f64_columns(pairs()).unwrap(),
    )
}

/// Complete-procedure coverage of the temporal contrast interval on six variables with two
/// lags: PCMCI+ (maximum lag two) on the source series, the temporal class at horizon two,
/// identification in every member, the estimate over the windowed tables and the circular block
/// bootstrap interval, in every replicate.
// The 4,000-step grid point gates the full distribution of reported intervals.
#[doc = "antecedent-measurement-group 699 grid whole"]
#[doc = "antecedent-measurement-assay capability:temporal.discovered_temporal_class_envelope transport.cpdag_class_envelope.temporal_six_variable_complete_procedure cov.discovered_transport.temporal_cpdag.frequentist.block_percentile_bootstrap.l95.discovered_temporal_transport_two_lag_six_variable_complete_procedure_coverage.v2_validation_not_applicable.full_allowed_edge_holm_including_contemporaneous_v1"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_temporal_transport_two_lag_six_variable_complete_procedure_coverage() {
    let steps = grid_n(4000);
    let pi = 0.6 / 1.4;
    let truth = |a: f64| (1.0 - pi) * p_y_lagged(a, 0.0) + pi * p_y_lagged(a, 1.0);
    let effect = truth(1.0) - truth(0.0);
    let mut non_reports = NonReports::default();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "discovered_temporal_transport_two_lag_six_variable_complete_procedure_coverage",
            dgp: "lag_two_selection_on_autoregressive_z_six_variables",
            interval: "block_percentile_bootstrap",
        },
        REPORTED_LEVEL,
    )
    .labelled("full_allowed_edge_holm_including_contemporaneous_v1")
    .measures("capability", TEMPORAL_UNIT)
    .for_product("transport.cpdag_class_envelope.temporal_six_variable_complete_procedure");
    for replicate in map_replicates(n_sim(), |rep| {
        let seed = rep.wrapping_mul(1_000_003);
        let (source, source_table) = series_two_lags(steps, false, seed);
        let (_, target_table) = series_two_lags(steps, true, seed ^ 0x5eed);
        let algorithm_seed = validation_seed(rep);
        let ctx = ExecutionContext::for_tests(algorithm_seed);
        let mut contract = TemporalDiscoveryContract::new(
            TemporalAlgorithm::PcmciPlus,
            (0..6).map(VariableId::from_raw).collect(),
            discrete_ci(),
            algorithm_seed,
        );
        contract.constraints.temporal.max_lag = Lag::from_raw(2);
        contract.fdr = Some(FdrAdjustment {
            method: MultipleTestingMethod::Holm,
            exclude_contemporaneous: false,
        });
        temporal_interval(
            &contract,
            &source,
            &source_table,
            &target_table,
            TemporalHorizon { horizon_steps: 2, history: None },
            &ctx,
        )
    }) {
        let outcome = non_reports.interval(replicate.outcome);
        if replicate.published {
            tally.bind_validation(
                &temporal_construction(),
                ScopeFacts {
                    row_count: steps as u64,
                    replicates_ok: Some(REPLICATES),
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
        }
        tally.record(outcome, effect);
    }
    non_reports.print(
        "discovered_temporal_transport_two_lag_six_variable_complete_procedure_coverage",
        effect,
        steps == 4000,
    );
    tally.assert();
}

/// The unit that publishes the static estimate's contrast interval, and the product the whole
/// procedure scores. The compiled class transport's estimate stage calls
/// `estimate_discovered_transport`, which enters its own family cell
/// (`DiscoveredStaticTransportEstimate`) and returns the percentile-bootstrap interval under
/// that unit; the class transport route itself publishes only the envelope.
const CLASS_UNIT: &str = "design_based.discovered_static_transport_estimate";
const CLASS_PRODUCT: &str =
    "transport.cpdag_class_envelope.static_five_variable_complete_procedure";

/// `P(y = 1 | x, z)` of the causally sufficient model `x -> y <- z <- {c, d}`.
fn p_y_sufficient(x: f64, z: f64) -> f64 {
    0.1 + 0.3 * x + 0.25 * z + 0.15 * x * z
}

/// Rows of one population of the sufficient model over `x0 y1 z2 c3 d4`. Both colliders are
/// unshielded, so every edge of the class is compelled; `z`'s mechanism differs between the
/// populations (`p_z`) and is the declared selection target. The treatment is randomized.
fn sufficient_study(rows: usize, target: bool, seed: u64) -> TabularData {
    let mut columns: Vec<Vec<f64>> = (0..5).map(|_| Vec::with_capacity(rows)).collect();
    for i in 0..rows as u64 {
        let draw = |k: u64| stream_seed(seed, i * 8 + k);
        let (x, c, d) = (bern(draw(0), 0.5), bern(draw(1), 0.5), bern(draw(2), 0.5));
        let z = bern(draw(3), p_z(c, d, target));
        let y = bern(draw(4), p_y_sufficient(x, z));
        for (column, value) in columns.iter_mut().zip([x, y, z, c, d]) {
            column.push(value);
        }
    }
    let names: Vec<String> = (0..5).map(|i| format!("v{i}")).collect();
    TabularData::from_f64_columns(
        names.iter().map(String::as_str).zip(columns.iter().map(Vec::as_slice)),
    )
    .unwrap()
}

/// `E*[y | do(x = a)]` by enumerating the target population of the sufficient model.
fn sufficient_truth(a: f64) -> f64 {
    let mut total = 0.0;
    for c in [0.0, 1.0] {
        for d in [0.0, 1.0] {
            let pz = p_z(c, d, true);
            total += 0.25 * ((1.0 - pz) * p_y_sufficient(a, 0.0) + pz * p_y_sufficient(a, 1.0));
        }
    }
    total
}

/// One replicate of the whole static procedure through `antecedent::analysis::compiled_discovered_transport::CompiledDiscoveredClassTransport::compile`:
/// PC with the analytic G-squared test on the source rows, the class it returns, identification
/// in every member, the estimate over the source and target rows and its percentile interval.
/// Returns the interval or why the replicate reported none, and whether the run published.
fn static_class_interval(
    contract: &StaticDiscoveryContract,
    source: &TabularData,
    target: &TabularData,
    seed: u64,
) -> (Result<(f64, f64), String>, bool) {
    let ctx = ExecutionContext::for_tests(seed);
    let mut evidence = DiscoveredClassEvidence::new(source.clone(), target.clone());
    evidence.bootstrap_replicates = REPLICATES;
    evidence.limits.operations = 2_000_000_000;
    let run = match class_run(
        contract,
        source,
        &[v(2)],
        64,
        DiscoveredClassStage::Estimate { evidence },
        &ctx,
    ) {
        Ok(run) => run,
        Err(reason) => return (Err(reason), false),
    };
    if let Err(error) = &run.transport {
        return (Err(refusal_label(error)), false);
    }
    match run.stage {
        Some(Ok(DiscoveredClassStageResult::Estimate(estimate))) => {
            (point_interval(&estimate), true)
        }
        Some(Ok(_)) => (Err("stage: another result".to_owned()), false),
        Some(Err(error)) => (Err(refusal_label(&error)), false),
        None => (Err("stage: none".to_owned()), false),
    }
}

/// Complete-procedure coverage of the static class transport's contrast interval: every
/// replicate discovers the class from fresh source rows with PC, so the coverage is of the
/// whole procedure, including the rate at which discovery returns the compelled class and the
/// estimate reports a point.
#[doc = "antecedent-measurement-group 2502 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_static_transport_estimate transport.cpdag_class_envelope.static_five_variable_complete_procedure cov.discovered_transport.cpdag.frequentist.percentile_bootstrap.l95.discovered_static_class_transport_contrast_complete_procedure_coverage.v2_validation_not_applicable.pc_gsquared_analytic_v1"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_static_class_transport_contrast_complete_procedure_coverage() {
    let n = grid_n(2000);
    let effect = sufficient_truth(1.0) - sufficient_truth(0.0);
    let mut non_reports = NonReports::default();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: "discovered_static_class_transport_contrast_complete_procedure_coverage",
            dgp: "compelled_collider_class_selection_on_z",
            interval: "percentile_bootstrap",
        },
        REPORTED_LEVEL,
    )
    .labelled("pc_gsquared_analytic_v1")
    .measures("capability", CLASS_UNIT)
    .for_product(CLASS_PRODUCT);
    for (outcome, published) in map_replicates(n_sim(), |rep| {
        let seed = rep.wrapping_mul(1_000_003);
        let source = sufficient_study(n, false, seed);
        let target = sufficient_study(n, true, seed ^ 0x5eed);
        let seed = validation_seed(rep);
        let contract = StaticDiscoveryContract::new(
            StaticAlgorithm::Pc,
            (0..5).map(VariableId::from_raw).collect(),
            CiTestSpec::declared("gsquared_analytic", Arc::new(GSquared::new())),
            seed,
        );
        static_class_interval(&contract, &source, &target, seed)
    }) {
        let outcome = non_reports.interval(outcome);
        if published {
            tally.bind_validation(
                &Construction {
                    graph_class: "Cpdag".into(),
                    interval_method: "percentile_bootstrap".into(),
                    se_kind: "percentile".into(),
                    functional: "target_interventional_contrast.pc_gsquared_analytic.v1".into(),
                    unit: Some(format!("capability\t{CLASS_UNIT}")),
                    ..construction()
                },
                ScopeFacts {
                    row_count: n as u64,
                    replicates_ok: Some(REPLICATES),
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
        }
        tally.record(outcome, effect);
    }
    non_reports.print(
        "discovered_static_class_transport_contrast_complete_procedure_coverage",
        effect,
        false,
    );
    tally.assert();
}

// -- d-separation oracle (independent of the library's graphs) -----------------------------------

fn d_separated(parents: &[Vec<usize>], x: usize, y: usize, z: &[usize]) -> bool {
    let n = parents.len();
    let mut ancestral = vec![false; n];
    let mut stack: Vec<usize> = vec![x, y];
    stack.extend_from_slice(z);
    for &s in &stack {
        ancestral[s] = true;
    }
    while let Some(node) = stack.pop() {
        for &p in &parents[node] {
            if !ancestral[p] {
                ancestral[p] = true;
                stack.push(p);
            }
        }
    }
    let mut adj = vec![vec![false; n]; n];
    for node in 0..n {
        if !ancestral[node] {
            continue;
        }
        for &p in &parents[node] {
            adj[node][p] = true;
            adj[p][node] = true;
            for &q in &parents[node] {
                if p != q {
                    adj[p][q] = true;
                    adj[q][p] = true;
                }
            }
        }
    }
    let mut seen = vec![false; n];
    let mut frontier = vec![x];
    seen[x] = true;
    while let Some(node) = frontier.pop() {
        if node == y {
            return false;
        }
        for u in 0..n {
            if adj[node][u] && ancestral[u] && !seen[u] && !z.contains(&u) {
                seen[u] = true;
                frontier.push(u);
            }
        }
    }
    true
}

struct DsepOracle {
    parents: Vec<Vec<usize>>,
}

impl ConditionalIndependenceTest for DsepOracle {
    fn test_batch(
        &self,
        prepared: &PreparedCiTest,
        request: &CiBatchRequest<'_>,
        _workspace: &mut CiWorkspace,
        _ctx: &ExecutionContext,
    ) -> Result<CiBatchResult, StatsError> {
        prepared.ensure_compatible(request)?;
        let results = request
            .queries
            .iter()
            .map(|q| {
                let z = &request.z_flat[q.z_start..q.z_start + q.z_len];
                let separated = d_separated(&self.parents, q.x, q.y, z);
                CiResult {
                    statistic: if separated { 0.0 } else { 1.0 },
                    p_value: if separated { 1.0 } else { 0.0 },
                    df: 0.0,
                    ci: None,
                }
            })
            .collect();
        Ok(CiBatchResult { results })
    }
}

/// The interval of the static estimate conditional on the class: the d-separation oracle
/// makes PC return the CPDAG of `x -> y <- z <- {c, d}` (every edge compelled), so the interval
/// scored is the estimate's own, with the discovery step fixed by construction.
#[doc = "antecedent-measurement-group 2509 grid"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_static_transport_estimate transport.discovered_static_estimate.contrast_interval cov.discovered_transport.cpdag.frequentist.percentile_bootstrap.l95.discovered_static_transport_interval_conditional_on_the_class_coverage.v2_validation_not_applicable.dsep_oracle_class_v1"]
#[test]
#[ignore = "coverage: measure with assurance/measurement.sh"]
fn discovered_static_transport_interval_conditional_on_the_class_coverage() {
    let test = "discovered_static_transport_interval_conditional_on_the_class_coverage";
    let n = grid_n(2000);
    let effect = sufficient_truth(1.0) - sufficient_truth(0.0);
    let mut non_reports = NonReports::default();
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test,
            dgp: "compelled_collider_class_selection_on_z",
            interval: "percentile_bootstrap",
        },
        REPORTED_LEVEL,
    )
    .labelled("dsep_oracle_class_v1")
    .measures("capability", CLASS_UNIT)
    .for_product("transport.discovered_static_estimate.contrast_interval");
    for (outcome, published) in map_replicates(n_sim(), |rep| {
        let seed = rep.wrapping_mul(1_000_003);
        let source = sufficient_study(n, false, seed);
        let target = sufficient_study(n, true, seed ^ 0x5eed);
        let validation = validation_seed(rep);
        // x0 y1 z2 c3 d4: y has parents x and z; z has parents c and d.
        let parents = vec![vec![], vec![0, 2], vec![3, 4], vec![], vec![]];
        let mut contract = StaticDiscoveryContract::new(
            StaticAlgorithm::Pc,
            (0..5).map(VariableId::from_raw).collect(),
            CiTestSpec::declared("dsep:sufficient5", Arc::new(DsepOracle { parents })),
            validation,
        );
        contract.fdr = None;
        static_class_interval(&contract, &source, &target, validation)
    }) {
        let outcome = non_reports.interval(outcome);
        if published {
            tally.bind_validation(
                &Construction {
                    graph_class: "Cpdag".into(),
                    interval_method: "percentile_bootstrap".into(),
                    se_kind: "percentile".into(),
                    functional: "target_interventional_contrast.dsep_oracle_class.v1".into(),
                    unit: Some(format!("capability\t{CLASS_UNIT}")),
                    ..construction()
                },
                ScopeFacts {
                    row_count: n as u64,
                    replicates_ok: Some(REPLICATES),
                    posterior_draws: None,
                    unidentified_mass: 0.0,
                },
                "not_applicable",
            );
        }
        tally.record(outcome, effect);
    }
    non_reports.print(test, effect, false);
    tally.assert();
}

const TRIAL_ACCURACY_ROWS: usize = 200;
const TRIAL_ACCURACY_LEVEL: f64 = 0.99;

/// The contract, the table it searches and the trial rows of one exact fixture. The searched
/// table is the trial itself, or an independent-arm table whose search rejects every member.
fn exact_trial_fixture(
    shift: usize,
    outcome_ones: [usize; 2],
    discover_null: bool,
    ctx: &ExecutionContext,
) -> (StaticDiscoveryContract, TabularData, TabularData) {
    let indices = (0..TRIAL_ACCURACY_ROWS).map(|row| (37 * row + shift) % TRIAL_ACCURACY_ROWS);
    let (mut treatment, mut outcome, mut null) = (Vec::new(), Vec::new(), Vec::new());
    for index in indices {
        let arm = index / 100;
        treatment.push(f64::from(arm != 0));
        outcome.push(f64::from(index % 100 < outcome_ones[arm]));
        null.push(f64::from(index % 2 == 0));
    }
    let trial =
        TabularData::from_f64_columns([("x", &treatment[..]), ("y", &outcome[..])]).unwrap();
    let null = TabularData::from_f64_columns([("x", &treatment[..]), ("y", &null[..])]).unwrap();
    let contract = StaticDiscoveryContract::new(
        StaticAlgorithm::Fci,
        vec![v(0), v(1)],
        CiTestSpec::declared("gsquared_analytic", Arc::new(GSquared::new())),
        ctx.rng.master_seed(),
    );
    (contract, if discover_null { null } else { trial.clone() }, trial)
}

fn trial_options() -> TrialCompatibilityOptions {
    TrialCompatibilityOptions {
        alpha: 0.01,
        randomization: TrialRandomization::CompletelyRandomized,
    }
}

/// The trial-refined estimate the compiled program returns over the class of `searched`.
fn trial_estimate(
    fixture: &(StaticDiscoveryContract, TabularData, TabularData),
    ctx: &ExecutionContext,
) -> antecedent::analysis::discovered_transport_trial::TrialCompatibleTransportEstimate {
    let (contract, searched, trial) = fixture;
    let run = class_run(
        contract,
        searched,
        &[],
        32,
        DiscoveredClassStage::TrialCompatibleEstimate {
            evidence: DiscoveredClassEvidence::new(trial.clone(), trial.clone()),
            options: trial_options(),
        },
        ctx,
    )
    .unwrap();
    match run.stage {
        Some(Ok(DiscoveredClassStageResult::TrialCompatibleEstimate(estimate))) => *estimate,
        other => panic!("the trial-compatible stage returned {other:?}"),
    }
}

/// The confidence set the compiled program returns over the class of `searched`.
fn trial_set(
    fixture: &(StaticDiscoveryContract, TabularData, TabularData),
    support: TransportOutcomeSupport,
    ctx: &ExecutionContext,
) -> TrialCompatibleTransportConfidenceSet {
    let (contract, searched, trial) = fixture;
    let mut evidence = DiscoveredClassEvidence::new(trial.clone(), trial.clone());
    evidence.bootstrap_replicates = 64;
    let run = class_run(
        contract,
        searched,
        &[],
        32,
        DiscoveredClassStage::TrialConfidenceSet { evidence, options: trial_options(), support },
        ctx,
    )
    .unwrap();
    confidence_set(run).unwrap()
}

fn exact_trial_accuracy_construction(product: &str, unit: &str) -> Construction {
    Construction {
        query: "DiscoveredTransport".into(),
        graph_class: "Pag".into(),
        structure: "fixed".into(),
        modality: "tabular".into(),
        inference: "Frequentist".into(),
        estimator: "discovered_transport.trial_compatibility_fisher_exact".into(),
        interval_method: "none".into(),
        se_kind: String::new(),
        dependence: "iid".into(),
        posterior: String::new(),
        functional: product.into(),
        identification: "discovered_class".into(),
        reported_level: TRIAL_ACCURACY_LEVEL,
        unit: Some(format!("capability\t{unit}")),
    }
}

fn exact_trial_scope() -> ScopeFacts {
    ScopeFacts {
        row_count: TRIAL_ACCURACY_ROWS as u64,
        replicates_ok: None,
        posterior_draws: None,
        unidentified_mass: 0.0,
    }
}

#[doc = "antecedent-measurement-group 1852 once"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_trial_compatible_estimate trial_refined_arm_means_and_contrast cov.discovered_transport.pag.frequentist.none.l99.discovered_trial_compatible_exact_arm_accuracy.v2_validation_not_applicable"]
#[test]
#[ignore = "performance: measure with assurance/measurement.sh"]
fn discovered_trial_compatible_exact_arm_accuracy() {
    const PRODUCT: &str = "trial_refined_arm_means_and_contrast";
    const TEST: &str = "discovered_trial_compatible_exact_arm_accuracy";
    let mut tally = CoverageTally::for_record(
        RecordKey { test: TEST, dgp: "two_arm_fixed_risk_trial", interval: "none" },
        TRIAL_ACCURACY_LEVEL,
    );
    for (unit, output, success) in map_replicates(n_sim(), |replicate| {
        let seed = stream_seed(replicate, 0x28a1_49bc);
        let ctx = ExecutionContext::for_tests(seed);
        let mut counts = [12 + (seed % 12) as usize, 74 + ((seed >> 8) % 12) as usize];
        if replicate % 2 == 0 {
            counts.swap(0, 1);
        }
        let fixture = exact_trial_fixture((seed % 200) as usize, counts, false, &ctx);
        let result = trial_estimate(&fixture, &ctx);
        let unit = result.publication_unit().unwrap();
        assert_eq!(unit, "design_based.discovered_trial_compatible_estimate");
        let answer = result.answer();
        assert_eq!(answer.levels.len(), 2);
        assert!(answer.interval.is_none());
        let (contrast_low, contrast_high) = answer.contrast.unwrap();
        let output = [
            answer.levels[0].low,
            answer.levels[0].high,
            answer.levels[1].low,
            answer.levels[1].high,
            contrast_low,
            contrast_high,
        ];
        let [control, treatment] = counts.map(|count| count as f64 / 100.0);
        let effect = treatment - control;
        let expected = [control, control, treatment, treatment, effect, effect];
        let success = answer.kind == AnswerKind::Point
            && output.into_iter().zip(expected).all(|(a, b)| (a - b).abs() <= 1e-12);
        (unit, output, success)
    }) {
        tally.bind_validation(
            &exact_trial_accuracy_construction(PRODUCT, unit),
            exact_trial_scope(),
            "not_applicable",
        );
        tally.record_performance(&output[..], success);
    }
    tally.assert_performance("two_complete_arm_means_and_contrast_absolute_error_at_most_1e-12");
}

#[doc = "antecedent-measurement-group 1853 once"]
#[doc = "antecedent-measurement-assay capability:design_based.discovered_trial_confidence_set trial_confidence_set_exact_branch_and_bounds cov.discovered_transport.pag.frequentist.none.l99.discovered_trial_confidence_set_exact_branch_accuracy.v2_validation_not_applicable"]
#[test]
#[ignore = "performance: measure with assurance/measurement.sh"]
fn discovered_trial_confidence_set_exact_branch_accuracy() {
    use antecedent::analysis::discovered_transport_trial::{
        TrialConfidenceSetKind, TrialLogicalBoundReason,
    };

    const PRODUCT: &str = "trial_confidence_set_exact_branch_and_bounds";
    const TEST: &str = "discovered_trial_confidence_set_exact_branch_accuracy";
    let mut tally = CoverageTally::for_record(
        RecordKey {
            test: TEST,
            dgp: "deterministic_trial_or_rejected_null_class",
            interval: "none",
        },
        TRIAL_ACCURACY_LEVEL,
    );
    for (unit, output, success) in map_replicates(n_sim(), |replicate| {
        let seed = stream_seed(replicate, 0xa944_07c3);
        let ctx = ExecutionContext::for_tests(seed);
        let discover_null = replicate % 2 == 0;
        let effect = if replicate % 4 < 2 { 1.0 } else { -1.0 };
        let counts = if effect > 0.0 { [0, 100] } else { [100, 0] };
        let fixture = exact_trial_fixture((seed % 200) as usize, counts, discover_null, &ctx);
        let support = TransportOutcomeSupport {
            lower: -unit_uniform(stream_seed(seed, 4)),
            upper: 1.0 + unit_uniform(stream_seed(seed, 9)),
        };
        let set = trial_set(&fixture, support, &ctx);
        let unit = set.publication_unit().unwrap();
        assert_eq!(unit, "design_based.discovered_trial_confidence_set");
        let identified = set.kind() == TrialConfidenceSetKind::IdentifiedSamplingInterval;
        let (low, high) = set.bounds();
        // In the identified branch every evaluable bootstrap sample has the
        // same effect. Under complete experimental rejection the known range
        // is the largest signed difference allowed by the declared support.
        let (truth_low, truth_high, reason) = if discover_null {
            (
                support.lower - support.upper,
                support.upper - support.lower,
                Some(TrialLogicalBoundReason::TrialRejectsEveryMember),
            )
        } else {
            (effect, effect, None)
        };
        let success = identified != discover_null
            && set.logical_reason() == reason
            && (low - truth_low).abs() <= 1e-12
            && (high - truth_high).abs() <= 1e-12;
        (unit, [f64::from(identified), low, high], success)
    }) {
        tally.bind_validation(
            &exact_trial_accuracy_construction(PRODUCT, unit),
            exact_trial_scope(),
            "not_applicable",
        );
        tally.record_performance(&output[..], success);
    }
    tally.assert_performance("exact_identified_percentiles_or_logical_support_difference");
}

/// two-arm trial with 15/80 events per 100: arm means and contrast are the counts, no interval
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_trial_refined_class_publishes_the_exact_arm_means_and_contrast() {
    antecedent::evidence_unit!("capability", "design_based.discovered_trial_compatible_estimate");
    // The trial arms hold exactly 15 and 80 events in 100 rows each: the arm means and the
    // contrast are those counts over 100, with no sampling interval.
    for counts in [[15_usize, 80], [80, 15]] {
        let ctx = ExecutionContext::for_tests(7);
        let fixture = exact_trial_fixture(7, counts, false, &ctx);
        let result = trial_estimate(&fixture, &ctx);
        let answer = result.answer();
        assert_eq!(answer.kind, AnswerKind::Point);
        assert_eq!(answer.levels.len(), 2);
        assert!(answer.interval.is_none());
        let (contrast_low, contrast_high) = answer.contrast.unwrap();
        let [control, treatment] = counts.map(|count| count as f64 / 100.0);
        let effect = treatment - control;
        let published = [
            answer.levels[0].low,
            answer.levels[0].high,
            answer.levels[1].low,
            answer.levels[1].high,
            contrast_low,
            contrast_high,
        ];
        let expected = [control, control, treatment, treatment, effect, effect];
        for (got, want) in published.into_iter().zip(expected) {
            assert!((got - want).abs() <= 1e-12, "{published:?} vs {expected:?}");
        }
    }
}

/// deterministic arms give effect +-1; rejected class gives the declared-support difference
#[test]
#[ignore = "verification: earn through assurance/verification/verification_records.py"]
fn a_trial_confidence_set_is_the_exact_effect_or_the_declared_support_difference() {
    use antecedent::analysis::discovered_transport_trial::{
        TrialConfidenceSetKind, TrialLogicalBoundReason,
    };

    antecedent::evidence_unit!("capability", "design_based.discovered_trial_confidence_set");
    let support = TransportOutcomeSupport { lower: -0.25, upper: 1.5 };
    for (discover_null, effect) in [(false, 1.0), (false, -1.0), (true, 1.0)] {
        let ctx = ExecutionContext::for_tests(11);
        let counts = if effect > 0.0 { [0, 100] } else { [100, 0] };
        let fixture = exact_trial_fixture(11, counts, discover_null, &ctx);
        let set = trial_set(&fixture, support, &ctx);
        let identified = set.kind() == TrialConfidenceSetKind::IdentifiedSamplingInterval;
        let (low, high) = set.bounds();
        // Deterministic arms identify the effect; a trial that rejects every member leaves the
        // largest signed difference the declared support allows.
        let (truth_low, truth_high, reason) = if discover_null {
            (
                support.lower - support.upper,
                support.upper - support.lower,
                Some(TrialLogicalBoundReason::TrialRejectsEveryMember),
            )
        } else {
            (effect, effect, None)
        };
        assert_eq!(identified, !discover_null);
        assert_eq!(set.logical_reason(), reason);
        assert!((low - truth_low).abs() <= 1e-12, "{low} vs {truth_low}");
        assert!((high - truth_high).abs() <= 1e-12, "{high} vs {truth_high}");
    }
}
