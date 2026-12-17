//! Off-policy evaluation from logged finite trajectories: sequential
//! importance weighting with the logged assignment probabilities.
//!
//! For a trajectory logged under a behaviour policy `mu` with realized return
//! `G`, the weight of a target policy `pi` is the product over the policy
//! steps of `pi(a_t | h_t) / mu(a_t | h_t)`. Steps forced by a declared
//! stopping boundary carry weight one on both sides. The ordinary estimate
//! `mean(w G)` is unbiased for the value of `pi` when every action `pi` can
//! take in a reachable history has `mu > 0` there (positivity), under the
//! declared exchangeability of the logged assignments given the information
//! set and consistency of the logged outcomes.
//!
//! Positivity is checked on every history `pi` can reach in the declared
//! model, not only on the logged ones: a target action the logging policy
//! never takes cannot be evaluated from the log. Every logged action and
//! observation is recorded once in the evidence ledger.
//!
//! The result is the point estimate with a Wald interval from the standard error of
//! the weighted returns, `mean(w G) +- z * sqrt(var(w G) / n)` with `z` the normal
//! quantile of the nominal level ([`OFF_POLICY_INTERVAL_LEVEL`]). The interval treats the
//! weighted returns as independent and the normal approximation as adequate; no coverage
//! record measures it, so it is reported with the calibration status `not_measured`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::evidence_ledger::{
    EvidenceLedger, MAX_OBSERVATIONS_PER_SOURCE, ObservationId, SourceDeclaration, SourceKind,
};
use antecedent_core::{CanonicalWriter, ExecutionContext, RngFactory, StreamDomain};
use antecedent_io_core::calibration::CONSTRUCTION_NOT_MEASURED;
use antecedent_io_core::contract_section::CalibrationSlotWire;
use antecedent_stats::special::normal_ppf;

use super::belief::{branch_for, from_ledger, record_id};
use super::gformula::{EvaluationLimits, walk};
use super::model::{ActionRole, Compiled};
use super::policy::{ContingentPolicy, HistoryKey};
use super::{
    FiniteSequentialModel, MAX_LABEL_BYTES, SEQUENTIAL_EVALUATION_INFERENCE, SequentialResult,
    cancelled, limit_exceeded,
};

/// One logged decision cycle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoggedStep {
    /// Action taken.
    pub action: usize,
    /// Observation symbol received; `None` for a commit action.
    pub observation: Option<usize>,
    /// Probability the logging policy assigned to the action in this history;
    /// `1.0` for a step forced by a stopping boundary.
    pub assignment_probability: f64,
}

/// One logged trajectory.
#[derive(Clone, Debug, PartialEq)]
pub struct LoggedTrajectory {
    /// Unique identity of the trajectory.
    pub id: String,
    /// Decision cycles, oldest first.
    pub steps: Vec<LoggedStep>,
    /// Realized state-dependent utility (immediate, delayed and terminal
    /// outcomes), excluding the model's deterministic action costs, which
    /// are added from the model.
    pub outcome_utility: f64,
}

/// Nominal level of the Wald interval of an importance-weighted estimate.
pub const OFF_POLICY_INTERVAL_LEVEL: f64 = 0.95;

/// A Wald interval of an importance-weighted estimate with its calibration status.
#[derive(Clone, Debug, PartialEq)]
pub struct OffPolicyInterval {
    /// Nominal level.
    pub level: f64,
    /// Lower limit `ordinary - z * se`.
    pub lower: f64,
    /// Upper limit `ordinary + z * se`.
    pub upper: f64,
    /// Calibration of the interval: no coverage record measures the importance-weighted
    /// construction, so it is `not_measured`.
    pub calibration: CalibrationSlotWire,
}

impl OffPolicyInterval {
    /// The Wald interval `estimate +- z * standard_error` at `level`.
    #[must_use]
    pub fn wald(estimate: f64, standard_error: f64, level: f64) -> Self {
        let half = normal_ppf(0.5 + level / 2.0) * standard_error;
        Self {
            level,
            lower: estimate - half,
            upper: estimate + half,
            calibration: Self::calibration_slot(),
        }
    }

    /// The calibration slot of every importance-weighted interval.
    #[must_use]
    pub fn calibration_slot() -> CalibrationSlotWire {
        CalibrationSlotWire::not_measured(CONSTRUCTION_NOT_MEASURED)
    }
}

/// A policy value from logged trajectories, with an interval from its standard error.
#[derive(Clone, Debug, PartialEq)]
pub struct OffPolicyEstimate {
    /// Ordinary importance-weighted estimate `mean(w G)`.
    pub ordinary: f64,
    /// Self-normalized estimate `sum(w G) / sum(w)`: consistent, biased in
    /// finite samples.
    pub self_normalized: f64,
    /// Effective sample size `(sum w)^2 / sum w^2`.
    pub effective_sample_size: f64,
    /// Largest weight.
    pub max_weight: f64,
    /// Trajectories used.
    pub trajectories: u64,
    /// Standard error of the ordinary estimate treating the weighted returns
    /// as independent; `None` below two trajectories.
    pub uncalibrated_standard_error: Option<f64>,
    /// Wald interval of the ordinary estimate at [`OFF_POLICY_INTERVAL_LEVEL`], with its
    /// calibration status; `None` below two trajectories.
    pub interval: Option<OffPolicyInterval>,
    /// Target policy version.
    pub policy_version: String,
    /// Target policy identity (hex).
    pub policy_identity: String,
    /// Logging policy version.
    pub behaviour_version: String,
    /// Logging policy identity (hex).
    pub behaviour_identity: String,
    /// Model identity (hex).
    pub model_identity: String,
    /// Histories enumerated for the positivity check.
    pub positivity_histories_checked: u64,
    /// Observations and actions recorded once in the ledger.
    pub records_counted: u64,
    /// Whether the complete log was already in the ledger (a re-evaluation
    /// of recorded observations); nothing was recorded again.
    pub reused_recorded_log: bool,
    /// Ledger state digest after recording (hex).
    pub ledger_state: String,
    /// The inference label of the estimate, always `point_only`; the Wald `interval` field
    /// is published alongside it with calibration `not_measured`.
    pub inference: &'static str,
}

impl OffPolicyEstimate {
    /// What the measurement records say about the products of the sequential policy evaluation
    /// unit, which the estimate and its interval share.
    #[must_use = "the measurement is assembled on each call"]
    pub fn measurement(&self) -> antecedent_io_core::unit_measurement::Measurement {
        antecedent_io_core::unit_measurement::Measurement::of_unit(
            "capability",
            "structural.sequential_policy_evaluation",
        )
    }
}

fn inconsistent(id: &str, text: &str) -> super::SequentialEvaluationError {
    refusal!(
        "invalid_argument",
        antecedent_core::reason_details::sequential_evaluation::LOGGED_TRAJECTORY_INCONSISTENT,
        format!("trajectory `{id}`: {text}"),
        "log trajectories generated under the declared model, logging policy, boundaries and budget, or correct the model declaration",
    )
}

struct Weighted {
    weight: f64,
    ret: f64,
}

#[allow(
    clippy::too_many_lines,
    reason = "one flat replay of a trajectory: boundary, support, assignment, belief, resources"
)]
fn weigh(
    compiled: &Compiled,
    target: &ContingentPolicy,
    behaviour: &ContingentPolicy,
    trajectory: &LoggedTrajectory,
) -> SequentialResult<Weighted> {
    let id = trajectory.id.as_str();
    if trajectory.steps.is_empty() || trajectory.steps.len() > compiled.horizon {
        return Err(inconsistent(id, "a trajectory has between one and `horizon` decision cycles"));
    }
    if !trajectory.outcome_utility.is_finite() {
        return Err(inconsistent(id, "the realized outcome utility is not finite"));
    }
    let mut belief = compiled.initial.clone();
    let mut history = HistoryKey::root();
    let mut weight = 1.0_f64;
    let mut cost = 0.0;
    let mut resource = 0.0;
    let mut ended = false;
    for step in &trajectory.steps {
        if ended {
            return Err(inconsistent(id, "decision cycles continue after a commit"));
        }
        let spec = compiled
            .actions
            .get(step.action)
            .ok_or_else(|| inconsistent(id, "a logged action is not declared"))?;
        if let Some(boundary) = compiled.crossed_boundary(&belief) {
            let stop = compiled.boundaries[boundary].stop_action;
            if step.action != stop || step.assignment_probability.to_bits() != 1.0_f64.to_bits() {
                return Err(inconsistent(
                    id,
                    "a declared stopping boundary was crossed but the logged step is not its forced stop with assignment probability one",
                ));
            }
        } else {
            let logged = step.assignment_probability;
            if !(logged.is_finite() && logged > 0.0 && logged <= 1.0) {
                return Err(inconsistent(id, "a logged assignment probability is not in (0, 1]"));
            }
            let declared = behaviour.probability(&history, step.action);
            if declared.is_none_or(|p| p.to_bits() != logged.to_bits()) {
                return Err(inconsistent(
                    id,
                    "a logged assignment probability differs from the declared logging policy in that history",
                ));
            }
            if !compiled.support.is_supported(&history, step.action) {
                return Err(refusal!(
                    "history_support_violated",
                    antecedent_core::reason_details::sequential_evaluation::ACTION_NOT_SUPPORTED,
                    format!(
                        "trajectory `{id}` took `{}` in history {history}, where the model declares no support",
                        spec.label
                    ),
                    "declare the support evidence for the logged action, or drop the trajectory",
                ));
            }
            match target.probability(&history, step.action) {
                Some(pi) => {
                    weight *= pi / logged;
                    if !weight.is_finite() {
                        return Err(refusal!(
                            "invalid_argument",
                            antecedent_core::reason_details::sequential_evaluation::IMPORTANCE_WEIGHT_OVERFLOW,
                            format!(
                                "trajectory `{id}` has a non-finite cumulative importance weight"
                            ),
                            "use a target and logging policy with numerically representable likelihood ratios, or reduce the horizon",
                        ));
                    }
                }
                None if weight > 0.0 => {
                    return Err(refusal!(
                        "invalid_argument",
                        antecedent_core::reason_details::sequential_evaluation::POLICY_INCOMPLETE,
                        format!(
                            "the target policy declares no decision for the reachable history {history}"
                        ),
                        "declare an action for every history the target policy can reach",
                    ));
                }
                None => {}
            }
        }
        resource += spec.resource_use;
        if compiled.budget.is_some_and(|budget| resource > budget + 1e-12) {
            return Err(inconsistent(id, "the trajectory exceeds the declared resource budget"));
        }
        cost += spec.utility_cost;
        if !cost.is_finite() {
            return Err(refusal!(
                "invalid_argument",
                antecedent_core::reason_details::sequential_evaluation::RETURN_OVERFLOW,
                format!("trajectory `{id}` has a non-finite accumulated action cost"),
                "rescale the action utility costs so the cumulative return is representable",
            ));
        }
        match spec.role {
            ActionRole::Commit => {
                if step.observation.is_some() {
                    return Err(inconsistent(id, "a commit action carries an observation"));
                }
                ended = true;
            }
            ActionRole::Continue => {
                let symbol = step.observation.ok_or_else(|| {
                    inconsistent(id, "a continue action has no logged observation")
                })?;
                let branch =
                    branch_for(compiled, &belief, step.action, symbol).ok_or_else(|| {
                        inconsistent(
                            id,
                            "a logged observation has zero probability under the model",
                        )
                    })?;
                belief = branch.posterior;
                history = history.extended(step.action, symbol);
            }
        }
    }
    if !ended && trajectory.steps.len() != compiled.horizon {
        return Err(inconsistent(
            id,
            "the trajectory ends before a commit and before the horizon (censored trajectories are not evaluated)",
        ));
    }
    let ret = trajectory.outcome_utility - cost;
    if !ret.is_finite() {
        return Err(refusal!(
            "invalid_argument",
            antecedent_core::reason_details::sequential_evaluation::RETURN_OVERFLOW,
            format!("trajectory `{id}` has a non-finite net return"),
            "rescale the logged outcome and action costs so the net return is representable",
        ));
    }
    Ok(Weighted { weight, ret })
}

/// Collect the ledger identities of every logged trajectory, action and
/// observation. Identities bind the content, so a trajectory that changed
/// under the same identity overlaps the earlier record without matching it.
fn ledger_records(scope: &str, trajectories: &[&LoggedTrajectory]) -> Vec<ObservationId> {
    let mut ids = Vec::new();
    for trajectory in trajectories {
        ids.push(record_id(
            scope,
            &trajectory.id,
            &format!("trajectory:{}", trajectory.outcome_utility.to_bits()),
        ));
        for (time, step) in trajectory.steps.iter().enumerate() {
            let record = format!("{}|{time}", trajectory.id);
            ids.push(record_id(scope, &record, &format!("action:{}", step.action)));
            if let Some(symbol) = step.observation {
                ids.push(record_id(scope, &record, &format!("observation:{symbol}")));
            }
        }
    }
    ids
}

/// Evaluate a target policy from trajectories logged under a known policy.
///
/// The ledger is updated only when the whole evaluation succeeds: every
/// logged action and observation is recorded once, and a repeat (within the
/// batch or already in the ledger) is refused as double counting.
///
/// # Errors
/// A malformed model or policy; positivity violated on a reachable history;
/// a logged trajectory that is inconsistent with the model, the logging
/// policy, the boundaries or the budget; no overlap between the target and
/// the log; double counting; a bound exceeded; or cancellation.
#[allow(
    clippy::too_many_lines,
    reason = "positivity, weighting, ledger recording and estimation are one sequential contract"
)]
pub fn evaluate_off_policy(
    model: &FiniteSequentialModel,
    target: &ContingentPolicy,
    behaviour: &ContingentPolicy,
    log: &[LoggedTrajectory],
    ledger: &mut EvidenceLedger,
    limits: EvaluationLimits,
    ctx: &ExecutionContext,
) -> SequentialResult<OffPolicyEstimate> {
    let compiled = model.compile()?;
    compiled.admit(target.entry_count().max(behaviour.entry_count()), ctx)?;
    behaviour.validate()?;
    if log.is_empty() {
        return Err(refusal!(
            "invalid_argument",
            antecedent_core::reason_details::sequential_evaluation::EMPTY_LOG,
            "no logged trajectories were supplied",
            "supply the logged trajectories to evaluate against",
        ));
    }
    // Every logged trajectory is replayed through the horizon under the target and the
    // behaviour policy.
    super::charge_work(
        "the logged trajectories",
        (log.len() as u128).saturating_mul(compiled.horizon as u128 + 1),
        ctx.composition_work_limit(),
    )?;
    if log.iter().any(|t| t.id.trim().is_empty() || t.id.len() > MAX_LABEL_BYTES) {
        return Err(refusal!(
            "invalid_argument",
            antecedent_core::reason_details::sequential_evaluation::TRAJECTORY_IDENTITY,
            "every logged trajectory needs a non-blank identity of bounded length",
            "identify each trajectory so it can be counted once",
        ));
    }
    // Positivity on every history the target policy can reach in the model.
    let support = walk(&compiled, target, Some(behaviour), limits, ctx)?;
    // Canonical order: the estimate is invariant to the order of the log.
    let mut ordered: Vec<&LoggedTrajectory> = log.iter().collect();
    ordered.sort_by(|a, b| a.id.cmp(&b.id));
    if ordered.windows(2).any(|pair| pair[0].id == pair[1].id) {
        return Err(refusal!(
            "evidence_double_counted",
            antecedent_core::reason_details::sequential_evaluation::TRAJECTORY_RECORDED_TWICE,
            "a trajectory identity appears more than once in the log; its observations would be counted twice",
            "log each trajectory once, or give distinct trajectories distinct identities",
        ));
    }
    let n = ordered.len();
    let mut sum_wg = 0.0;
    let mut sum_w = 0.0;
    let mut sum_w2 = 0.0;
    let mut sum_wg2 = 0.0;
    let mut weighted_returns = antecedent_kernels::Welford::new();
    let mut max_weight = 0.0_f64;
    for (index, trajectory) in ordered.iter().enumerate() {
        if index % 256 == 0 && ctx.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let weighted = weigh(&compiled, target, behaviour, trajectory)?;
        let product = weighted.weight * weighted.ret;
        sum_wg += product;
        sum_w += weighted.weight;
        sum_w2 += weighted.weight * weighted.weight;
        sum_wg2 += product * product;
        weighted_returns.push(product);
        max_weight = max_weight.max(weighted.weight);
        if !(sum_wg.is_finite() && sum_w.is_finite() && sum_w2.is_finite() && sum_wg2.is_finite()) {
            return Err(refusal!(
                "invalid_argument",
                antecedent_core::reason_details::sequential_evaluation::WEIGHTED_SUM_OVERFLOW,
                "importance-weighted return sums exceeded the finite numeric range",
                "rescale outcomes or use a policy with less extreme importance ratios",
            ));
        }
    }
    if sum_w <= 0.0 {
        return Err(refusal!(
            "history_support_violated",
            antecedent_core::reason_details::sequential_evaluation::NO_OVERLAP,
            "no logged trajectory is consistent with the target policy: every importance weight is zero",
            "log data where the logging policy takes the actions the target policy takes",
        ));
    }
    let (staged, records_counted, reused) = stage_logged_records(behaviour, &ordered, ledger)?;
    let state = staged.state_digest().to_hex();
    let nf = n as f64;
    let ordinary = sum_wg / nf;
    let uncalibrated_standard_error = (n > 1).then(|| {
        let variance = weighted_returns.sample_variance().unwrap_or(f64::NAN);
        (variance / nf).sqrt()
    });
    if !(ordinary.is_finite()
        && self_normalized_is_finite(sum_wg, sum_w)
        && max_weight.is_finite()
        && uncalibrated_standard_error.is_none_or(f64::is_finite))
    {
        return Err(refusal!(
            "invalid_argument",
            antecedent_core::reason_details::sequential_evaluation::WEIGHTED_ESTIMATE_OVERFLOW,
            "the importance-weighted estimate or its numerical diagnostic is not finite",
            "rescale outcomes or use a policy with less extreme importance ratios",
        ));
    }
    *ledger = staged;
    let interval = uncalibrated_standard_error
        .map(|se| OffPolicyInterval::wald(ordinary, se, OFF_POLICY_INTERVAL_LEVEL));
    Ok(OffPolicyEstimate {
        ordinary,
        self_normalized: sum_wg / sum_w,
        effective_sample_size: sum_w * sum_w / sum_w2,
        max_weight,
        trajectories: n as u64,
        uncalibrated_standard_error,
        interval,
        policy_version: target.version().to_owned(),
        policy_identity: target.identity_hex(),
        behaviour_version: behaviour.version().to_owned(),
        behaviour_identity: behaviour.identity_hex(),
        model_identity: compiled.identity.clone(),
        positivity_histories_checked: support.nodes_visited,
        records_counted,
        reused_recorded_log: reused,
        ledger_state: state,
        inference: SEQUENTIAL_EVALUATION_INFERENCE,
    })
}

fn stage_logged_records(
    behaviour: &ContingentPolicy,
    ordered: &[&LoggedTrajectory],
    ledger: &EvidenceLedger,
) -> SequentialResult<(EvidenceLedger, u64, bool)> {
    // Record every action and observation once.
    let scope = format!("logged:{}", behaviour.identity_hex());
    let mut ids = ledger_records(&scope, ordered);
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(refusal!(
            "evidence_double_counted",
            antecedent_core::reason_details::sequential_evaluation::OBSERVATION_RECORDED_TWICE,
            "an action or observation is recorded twice inside the log",
            "record each action and observation once",
        ));
    }
    let known = ids.iter().filter(|id| ledger.holds(**id)).count();
    if known != 0 && known != ids.len() {
        return Err(refusal!(
            "evidence_double_counted",
            antecedent_core::reason_details::sequential_evaluation::LOG_PARTIALLY_COUNTED,
            format!(
                "{known} of {} logged records are already in the evidence ledger and the rest are not; the overlap would be counted twice",
                ids.len()
            ),
            "evaluate the complete earlier log again, or only trajectories the ledger does not hold",
        ));
    }
    let reused = known == ids.len();
    let mut staged = ledger.clone();
    if !reused {
        for (chunk, rows) in ids.chunks(MAX_OBSERVATIONS_PER_SOURCE).enumerate() {
            let mut writer = CanonicalWriter::new("antecedent.sequential_evaluation.logged_source");
            writer.text(&scope).word(chunk as u64).word(rows.len() as u64);
            let digest = writer.finish_hex();
            let declaration = SourceDeclaration::new(
                format!("logged_trajectories:{}", &digest[..32]),
                SourceKind::ObservationSet,
            )
            .with_observations(rows.iter().copied());
            staged.add_source(declaration).map_err(from_ledger)?;
        }
    }
    let records_counted = ids.len() as u64;
    Ok((staged, records_counted, reused))
}

fn self_normalized_is_finite(sum_wg: f64, sum_w: f64) -> bool {
    (sum_wg / sum_w).is_finite()
}

/// Paired bootstrap estimates of ordinary importance-weighted policy values.
/// Each column uses the same whole-trajectory resample for every policy.
#[derive(Clone, Debug, PartialEq)]
pub struct OffPolicyBootstrap {
    /// Original estimates in policy order.
    pub estimates: Vec<OffPolicyEstimate>,
    /// Replicate values in policy order, then replicate order.
    pub replicates: Vec<Vec<f64>>,
    /// Identity of the canonically ordered raw logged trajectories.
    pub log_identity: String,
    /// Bootstrap master seed.
    pub seed: u64,
    /// This is a sampling distribution, not a posterior distribution.
    pub source_paradigm: &'static str,
    /// No coverage calibration is claimed.
    pub calibration: &'static str,
}

/// Evaluate fixed policies and bootstrap whole logged trajectories using common resamples.
/// The ledger is changed only after all candidates and replicates succeed.
///
/// # Errors
/// Any underlying evaluation refusal, insufficient effective support, invalid
/// bootstrap size, nonfinite replicate, or cancellation.
#[allow(clippy::too_many_arguments, reason = "the inputs describe one bootstrap evaluation")]
#[allow(clippy::too_many_lines, reason = "one pass from validation through resampling")]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "replicates is bounded by the execution context's work limit; resampled indices are clamped below the log"
)]
pub fn bootstrap_off_policy(
    model: &FiniteSequentialModel,
    targets: &[ContingentPolicy],
    behaviour: &ContingentPolicy,
    log: &[LoggedTrajectory],
    ledger: &mut EvidenceLedger,
    limits: EvaluationLimits,
    seed: u64,
    replicates: u64,
    minimum_effective_sample_size: f64,
    ctx: &ExecutionContext,
) -> SequentialResult<OffPolicyBootstrap> {
    if targets.len() < 2
        || replicates < 2
        || !minimum_effective_sample_size.is_finite()
        || minimum_effective_sample_size < 2.0
    {
        return Err(refusal!(
            "invalid_argument",
            antecedent_core::reason_details::sequential_evaluation::BOOTSTRAP_CONFIG,
            "the paired bootstrap needs at least two target policies, at least two replicates and a finite minimum effective sample size of at least two",
            "declare at least two target policies and two replicates, and a finite minimum effective sample size of at least two"
        ));
    }
    let retained = (targets.len() as u128) * ((log.len() as u128) + u128::from(replicates));
    let resampled = (log.len() as u128) * u128::from(replicates);
    super::charge_work(
        "the bootstrap retained values",
        retained.max(resampled),
        ctx.composition_work_limit(),
    )?;
    if ctx.memory_limit_bytes().is_some_and(|limit| retained.max(resampled) * 8 > u128::from(limit))
    {
        return Err(limit_exceeded(
            "the bootstrap retained values exceed the execution context's memory limit; the number of values",
            u64::try_from(retained.max(resampled)).unwrap_or(u64::MAX),
        ));
    }
    let mut staged = ledger.clone();
    let mut estimates = Vec::with_capacity(targets.len());
    for target in targets {
        let estimate =
            evaluate_off_policy(model, target, behaviour, log, &mut staged, limits, ctx)?;
        if estimate.effective_sample_size < minimum_effective_sample_size {
            return Err(refusal!(
                "history_support_violated",
                antecedent_core::reason_details::sequential_evaluation::LOW_EFFECTIVE_SUPPORT,
                "a policy has insufficient effective sample size in the log",
                "supply more overlapping trajectories or restrict the policy set"
            ));
        }
        estimates.push(estimate);
    }
    let compiled = model.compile()?;
    // Trajectories are keyed by identity (`evaluate_off_policy` refused a repeated one), so the
    // identity, not the log's order, fixes both the digest and the resampling order.
    let ordered: Vec<&LoggedTrajectory> = antecedent_core::canonical_order::by_unique_key(
        log.iter().collect::<Vec<&LoggedTrajectory>>(),
        |trajectory| trajectory.id.clone(),
    )
    .map_err(|_| {
        refusal!(
            "evidence_double_counted",
            antecedent_core::reason_details::sequential_evaluation::TRAJECTORY_RECORDED_TWICE,
            "a trajectory identity appears more than once in the log; its observations would be counted twice",
            "log each trajectory once, or give distinct trajectories distinct identities",
        )
    })?;
    let mut log_writer = CanonicalWriter::new("antecedent.sequential_evaluation.bootstrap_log.v1");
    log_writer.ordered_items(&ordered, |log_writer, trajectory| {
        log_writer.text(&trajectory.id).word(trajectory.outcome_utility.to_bits());
        log_writer.ordered_items(&trajectory.steps, |log_writer, step| {
            log_writer
                .word(step.action as u64)
                .word(step.observation.map_or(u64::MAX, |value| value as u64))
                .word(step.assignment_probability.to_bits());
        });
    });
    let log_identity = log_writer.finish_hex();
    let mut values = Vec::with_capacity(targets.len());
    for target in targets {
        let mut row = Vec::with_capacity(ordered.len());
        for trajectory in &ordered {
            let weighted = weigh(&compiled, target, behaviour, trajectory)?;
            row.push(weighted.weight * weighted.ret);
        }
        values.push(row);
    }
    let mut output = vec![Vec::with_capacity(replicates as usize); targets.len()];
    for replicate in 0..replicates {
        if replicate % 256 == 0 && ctx.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        let mut totals = vec![0.0; targets.len()];
        for draw in 0..ordered.len() {
            let mut writer = CanonicalWriter::new("antecedent.sequential_evaluation.bootstrap.v1");
            writer.word(replicate).word(draw as u64);
            let digest = writer.finish();
            let mut word = [0_u8; 8];
            word.copy_from_slice(&digest[..8]);
            let u = RngFactory::from_seed(seed)
                .stream_for(StreamDomain::Design, u64::from_le_bytes(word))
                .next_f64();
            let index = ((u * ordered.len() as f64) as usize).min(ordered.len() - 1);
            for (total, row) in totals.iter_mut().zip(&values) {
                *total += row[index];
            }
        }
        for (row, total) in output.iter_mut().zip(totals) {
            let value = total / ordered.len() as f64;
            if !value.is_finite() {
                return Err(refusal!(
                    "invalid_argument",
                    antecedent_core::reason_details::sequential_evaluation::BOOTSTRAP_OVERFLOW,
                    "a bootstrap estimate is not finite",
                    "rescale the outcome utilities"
                ));
            }
            row.push(value);
        }
    }
    *ledger = staged;
    Ok(OffPolicyBootstrap {
        estimates,
        replicates: output,
        log_identity,
        seed,
        source_paradigm: "sampling_distribution",
        calibration: antecedent_io_core::unit_calibration::capability(
            "structural.sequential_policy_evaluation",
        ),
    })
}
