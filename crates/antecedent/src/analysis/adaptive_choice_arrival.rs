//! Producer-side authentication and replay of an adaptive choice experiment.
//!
//! The plan declares the design space (profiles of attribute levels and the choice sets a
//! participant may be shown), the task-selection rule, the stopping rule, the participant
//! namespace and the finite prior. The delivered log lists, for each participant in enrolment
//! order, the task shown at each position, the profile chosen and, when the rule randomizes, the
//! selection probabilities of every task that could have been shown.
//!
//! Authentication re-executes the declared rule on the recorded history before each row, so a
//! task shown on information that is not in the log is refused rather than trusted. Because
//! selection depends only on earlier recorded rows, the selection terms of the likelihood do not
//! involve the preference weights and cancel in the posterior; the choice likelihood is the one
//! of a fixed design, evaluated on the realized tasks. Responses follow a Luce choice model over
//! profile weights supported on a declared finite simplex grid, so the posterior is an exact
//! enumeration. Participant rows, their snapshot and the draw of a randomized task are
//! caller-attested; the log is authenticated against its declaration, not against the world.
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_contract::{QuantityRole, ScientificQuantity};
use antecedent_core::execution::AdmissionLease;
use antecedent_core::reason_details::adaptive_choice as detail_id;
use antecedent_core::{CanonicalWriter, ExecutionContext};
use antecedent_design::proposal_receipt::{ArrivalRepresentation, ArrivalRequirement};
use antecedent_io::distribution_artifact::{
    DistributionArtifact, DistributionCalibration, DistributionIdentity, DistributionMetadata,
    DistributionProvenance, DistributionTrust, DrawAlignment,
};
use antecedent_io::quantity_wire::{DistributionMeaningWire, ScientificQuantityWire};
use antecedent_io::{RetainedArtifactIdentity, bind_retained_artifact};
use antecedent_stats::result_law::LawEvidence;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::sync::Arc;

use crate::analysis::supplied_terminal::{FamilyPublication, enter_family};
use crate::planner::lowered::ProgramCell;

/// Bytes of parsed log held per byte of delivered log: an accounting estimate charged against
/// the execution's admission budget, not a bound on the log.
const PARSED_LOG_EXPANSION: u128 = 8;
/// Estimated bytes held per replayed row (its observation key and the row bookkeeping).
const ROW_BYTES: u128 = 128;
const PROBABILITY_TOLERANCE: f64 = 1e-9;
const TIE_TOLERANCE: f64 = 1e-12;

/// One alternative of the design space, named by its level on every attribute.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceProfile {
    /// Stable profile identity.
    pub id: String,
    /// One level label per declared attribute.
    pub levels: Vec<String>,
}

/// How the next task is chosen from the tasks a participant has not yet seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChoiceSelectionKind {
    /// The task presented least often so far, ties to the lowest task index.
    Balanced,
    /// The task whose profiles have the closest smoothed win rates so far, ties to the lowest
    /// task index. This depends on all earlier recorded responses.
    ContestedFirst,
}

/// Declared selection rule: a deterministic choice among admissible tasks, mixed with a uniform
/// exploration share.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceSelectionRule {
    /// Which task the deterministic part picks.
    pub kind: ChoiceSelectionKind,
    /// Probability of drawing uniformly from the admissible tasks instead; zero is deterministic.
    pub exploration: f64,
}

/// Stopping evaluated after each declared look, in completed participants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceStopping {
    /// Strictly increasing participant counts; the last is the enrolment cap.
    pub looks: Vec<u32>,
    /// Stop at a look when the best profile's smoothed win rate exceeds the second best by at
    /// least this margin. Absent means the study always runs to the last look.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leader_margin: Option<f64>,
}

/// Dirichlet-shaped prior mass on the finite grid of profile weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChoiceGridPrior {
    /// Grid denominator: weights are `k / resolution` for positive integers `k` summing to it.
    pub resolution: u32,
    /// One positive Dirichlet shape per profile; the prior mass of a grid point is proportional
    /// to the Dirichlet density at it.
    pub concentration: Vec<f64>,
}

/// Everything fixed before the first participant is enrolled.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AdaptiveChoicePlan {
    /// Human label of the experiment.
    pub label: String,
    /// Population the respondents are drawn from; the decision quantities name it.
    pub population: String,
    /// Ledger namespace of the response observation identities.
    pub participant_namespace: String,
    /// Attribute names.
    pub attributes: Vec<String>,
    /// Distinct profiles of attribute levels.
    pub profiles: Vec<ChoiceProfile>,
    /// The design space: each task is an ascending set of at least two profile indices.
    pub tasks: Vec<Vec<u32>>,
    /// Tasks every participant answers, each task at most once per participant.
    pub tasks_per_participant: u32,
    /// The adaptive task-selection rule.
    pub selection: ChoiceSelectionRule,
    /// The declared stopping procedure.
    pub stopping: ChoiceStopping,
    /// Prior over the profile weights.
    pub prior: ChoiceGridPrior,
    /// Posterior-mean weight of each profile, in profile order.
    pub quantities: Vec<ScientificQuantityWire>,
}

/// Recorded selection probability of one task that could have been shown.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChoiceSelectionEntry {
    pub task: u32,
    pub probability: f64,
}

/// One presented task and the response to it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChoiceLogRow {
    pub participant: String,
    pub position: u32,
    pub task: u32,
    pub chosen: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection: Option<Vec<ChoiceSelectionEntry>>,
}

/// The delivered participants in enrolment order and every task they answered.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct AdaptiveChoiceLog {
    pub participants: Vec<String>,
    pub rows: Vec<ChoiceLogRow>,
}

/// Refusal while replaying a delivered log.
#[doc(hidden)]
#[derive(Debug)]
pub enum AdaptiveChoiceReplayError {
    /// A declaration, log or posterior refused under its registered detail id.
    Refused {
        /// Registered `adaptive_choice.*` detail id.
        detail: &'static str,
        /// What was refused.
        message: String,
    },
    /// The execution's resource limits do not fund the replay.
    Resource,
    /// Cancellation was requested.
    Cancelled,
}

impl AdaptiveChoiceReplayError {
    /// The registered detail id of this refusal.
    #[must_use]
    pub fn detail(&self) -> &'static str {
        match self {
            Self::Refused { detail, .. } => detail,
            Self::Resource => detail_id::RESOURCE,
            Self::Cancelled => detail_id::CANCELLED,
        }
    }
}

impl std::fmt::Display for AdaptiveChoiceReplayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Refused { detail, message } => write!(f, "{detail}: {message}"),
            Self::Resource => {
                write!(
                    f,
                    "{}: the replay exceeds the execution resource limits",
                    detail_id::RESOURCE
                )
            }
            Self::Cancelled => write!(f, "{}: the replay was cancelled", detail_id::CANCELLED),
        }
    }
}

impl std::error::Error for AdaptiveChoiceReplayError {}

/// A refusal under a registered detail id.
fn refused(detail: &'static str, text: &str) -> AdaptiveChoiceReplayError {
    AdaptiveChoiceReplayError::Refused { detail, message: text.to_owned() }
}

fn nonempty(text: &str) -> bool {
    !text.trim().is_empty()
}

/// Number of strictly positive compositions of `total` into `parts`, `C(total - 1, parts - 1)`.
fn composition_count(total: u32, parts: usize) -> Option<u128> {
    let n = u128::from(total.checked_sub(1)?);
    let k = u128::try_from(parts.checked_sub(1)?).ok()?;
    if k > n {
        return Some(0);
    }
    let mut value: u128 = 1;
    for i in 1..=k {
        value = value.checked_mul(n - k + i)? / i;
    }
    Some(value)
}

impl AdaptiveChoicePlan {
    /// Exact pre-data identity of the declaration.
    ///
    /// # Errors
    /// An invalid declaration.
    pub fn identity(&self) -> Result<String, AdaptiveChoiceReplayError> {
        self.coordinates()?;
        let bytes = antecedent_io::to_cbor(self)
            .map_err(|e| refused(detail_id::INVALID_PLAN, &e.to_string()))?;
        Ok(CanonicalWriter::new("antecedent.adaptive_choice_arrival.plan.v1")
            .bytes(&bytes)
            .finish_hex())
    }

    /// Last declared look: the enrolment cap and the planned sample count.
    pub(crate) fn participant_cap(&self) -> u32 {
        self.stopping.looks.last().copied().unwrap_or(0)
    }

    /// Validate the declaration and return its ordered decision coordinates.
    #[allow(
        clippy::too_many_lines,
        reason = "One flat sequence of independent declaration checks, each returning its own refusal."
    )]
    fn coordinates(&self) -> Result<Vec<ScientificQuantity>, AdaptiveChoiceReplayError> {
        let bad = |text: &str| Err(refused(detail_id::INVALID_PLAN, text));
        if !nonempty(&self.label)
            || !nonempty(&self.population)
            || !nonempty(&self.participant_namespace)
        {
            return bad("label, population and participant namespace are required");
        }
        let attributes: BTreeSet<_> = self.attributes.iter().collect();
        if self.attributes.is_empty()
            || attributes.len() != self.attributes.len()
            || self.attributes.iter().any(|name| !nonempty(name))
        {
            return bad("attributes must be distinct and nonempty");
        }
        let profile_count = self.profiles.len();
        // A choice needs at least two alternatives.
        if profile_count < 2 {
            return bad("a design space needs at least two profiles");
        }
        let ids: BTreeSet<_> = self.profiles.iter().map(|p| &p.id).collect();
        let levels: BTreeSet<_> = self.profiles.iter().map(|p| &p.levels).collect();
        if ids.len() != profile_count
            || levels.len() != profile_count
            || self.profiles.iter().any(|profile| {
                !nonempty(&profile.id)
                    || profile.levels.len() != self.attributes.len()
                    || profile.levels.iter().any(|level| !nonempty(level))
            })
        {
            return bad("profiles need distinct ids, distinct levels and one level per attribute");
        }
        if self.tasks.is_empty() {
            return bad("the design space needs at least one task");
        }
        let distinct: BTreeSet<_> = self.tasks.iter().collect();
        if distinct.len() != self.tasks.len()
            || self.tasks.iter().any(|task| {
                task.len() < 2
                    || task.windows(2).any(|pair| pair[0] >= pair[1])
                    || task.iter().any(|&p| p as usize >= profile_count)
            })
        {
            return bad("each task is a distinct ascending set of two or more declared profiles");
        }
        if self.tasks_per_participant == 0 || self.tasks_per_participant as usize > self.tasks.len()
        {
            return bad("tasks per participant must be positive and at most the design space");
        }
        let exploration = self.selection.exploration;
        if !exploration.is_finite() || !(0.0..1.0).contains(&exploration) {
            return bad("exploration must be in [0, 1)");
        }
        let looks = &self.stopping.looks;
        if looks.is_empty()
            || looks[0] == 0
            || looks.windows(2).any(|pair| pair[0] >= pair[1])
            || self
                .stopping
                .leader_margin
                .is_some_and(|margin| !margin.is_finite() || margin <= 0.0 || margin > 1.0)
        {
            return bad("looks must increase from one and any leader margin must be in (0, 1]");
        }
        let prior = &self.prior;
        if prior.concentration.len() != profile_count
            || prior.concentration.iter().any(|a| !a.is_finite() || *a <= 0.0)
            || (prior.resolution as usize) < profile_count
        {
            return bad(
                "prior needs one positive concentration per profile and a grid that can hold them",
            );
        }
        // The grid size is charged against the execution's resources when the posterior is
        // enumerated; here it only has to be representable and nonempty.
        if composition_count(prior.resolution, profile_count).is_none_or(|count| count == 0) {
            return bad("the weight grid size is not representable");
        }
        let quantities = self
            .quantities
            .iter()
            .cloned()
            .map(ScientificQuantity::try_from)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| refused(detail_id::INVALID_PLAN, e))?;
        if quantities.len() != profile_count {
            return bad("one posterior-mean coordinate is required per profile");
        }
        for (q, profile) in quantities.iter().zip(&self.profiles) {
            q.validate().map_err(|e| {
                refused(detail_id::INVALID_PLAN, &format!("invalid quantity: {e:?}"))
            })?;
            if q.role != QuantityRole::Outcome
                || q.population_id != self.population
                || q.regime_id != format!("profile:{}", profile.id)
                || q.functional_id != "mean"
                || q.units != "probability"
                || q.horizon != 0
                || q.transform_id != "identity"
                || !q.conditioning.is_empty()
            {
                return bad("coordinate does not name its profile's posterior-mean choice weight");
            }
        }
        Ok(quantities)
    }
}

/// Choice and exposure tallies of every earlier row, the only inputs to the declared rule.
struct History {
    shown: Vec<u64>,
    wins: Vec<u64>,
    presented: Vec<u64>,
}

impl History {
    fn new(profiles: usize, tasks: usize) -> Self {
        Self { shown: vec![0; profiles], wins: vec![0; profiles], presented: vec![0; tasks] }
    }

    fn record(&mut self, task_index: usize, task: &[u32], chosen: u32) {
        self.presented[task_index] += 1;
        for &profile in task {
            self.shown[profile as usize] += 1;
        }
        self.wins[chosen as usize] += 1;
    }

    fn rate(&self, profile: usize) -> f64 {
        (self.wins[profile] as f64 + 1.0) / (self.shown[profile] as f64 + 2.0)
    }

    fn spread(&self, task: &[u32]) -> f64 {
        let rates = task.iter().map(|&p| self.rate(p as usize));
        let high = rates.clone().fold(f64::NEG_INFINITY, f64::max);
        let low = rates.fold(f64::INFINITY, f64::min);
        high - low
    }

    /// Whether the declared margin between the two best shown profiles has been reached.
    fn leader_margin_reached(&self, margin: f64) -> bool {
        let mut rates: Vec<f64> =
            (0..self.shown.len()).filter(|&p| self.shown[p] > 0).map(|p| self.rate(p)).collect();
        rates.sort_by(|a, b| b.total_cmp(a));
        rates.len() >= 2 && rates[0] - rates[1] >= margin - TIE_TOLERANCE
    }
}

/// Probability of each admissible task under the declared rule given the recorded history.
fn selection_distribution(
    plan: &AdaptiveChoicePlan,
    history: &History,
    admissible: &[usize],
) -> Vec<f64> {
    let mut greedy = 0usize;
    let mut best = f64::INFINITY;
    for (position, &task) in admissible.iter().enumerate() {
        let score = match plan.selection.kind {
            ChoiceSelectionKind::Balanced => history.presented[task] as f64,
            ChoiceSelectionKind::ContestedFirst => history.spread(&plan.tasks[task]),
        };
        if score < best - TIE_TOLERANCE {
            best = score;
            greedy = position;
        }
    }
    let exploration = plan.selection.exploration;
    let share = exploration / admissible.len() as f64;
    (0..admissible.len())
        .map(|position| share + if position == greedy { 1.0 - exploration } else { 0.0 })
        .collect()
}

/// Compare a recorded selection with the rule's own distribution.
fn check_selection(
    plan: &AdaptiveChoicePlan,
    admissible: &[usize],
    computed: &[f64],
    row: &ChoiceLogRow,
) -> Result<(), AdaptiveChoiceReplayError> {
    let support: Vec<usize> =
        (0..admissible.len()).filter(|&position| computed[position] > 0.0).collect();
    match &row.selection {
        None if plan.selection.exploration > 0.0 => {
            return Err(refused(
                detail_id::SELECTION_RECORD_MISSING,
                "a randomized rule needs the recorded selection probabilities of every row",
            ));
        }
        None => {}
        Some(entries) => {
            let total: f64 = entries.iter().map(|entry| entry.probability).sum();
            if entries
                .iter()
                .any(|entry| !entry.probability.is_finite() || entry.probability <= 0.0)
                || !total.is_finite()
                || (total - 1.0).abs() > PROBABILITY_TOLERANCE
            {
                return Err(refused(
                    detail_id::SELECTION_NOT_NORMALIZED,
                    "recorded selection probabilities must be positive and sum to one",
                ));
            }
            if entries.len() != support.len()
                || entries.iter().zip(&support).any(|(entry, &position)| {
                    entry.task as usize != admissible[position]
                        || (entry.probability - computed[position]).abs() > PROBABILITY_TOLERANCE
                })
            {
                return Err(refused(
                    detail_id::SELECTION_DIFFERS_FROM_RULE,
                    "recorded selection probabilities differ from the declared rule on the recorded history",
                ));
            }
        }
    }
    let shown = row.task as usize;
    if !support.iter().any(|&position| admissible[position] == shown) {
        return Err(refused(
            detail_id::SELECTION_DIFFERS_FROM_RULE,
            "the presented task is not one the declared rule can select on the recorded history; selection depends on information that is not recorded",
        ));
    }
    Ok(())
}

/// A log that follows its declaration, reduced to the sufficient counts for the likelihood.
#[derive(Debug)]
pub(crate) struct AuthenticatedChoiceLog {
    pub participants: Vec<String>,
    pub observation_keys: Vec<String>,
    /// Times each profile was chosen, by task.
    pub counts: Vec<Vec<u64>>,
}

#[allow(
    clippy::too_many_lines,
    reason = "One sequential authentication of the plan, the receipt and the replayed rows against each other."
)]
fn authenticate(
    plan: &AdaptiveChoicePlan,
    log: &AdaptiveChoiceLog,
    ctx: &ExecutionContext,
) -> Result<AuthenticatedChoiceLog, AdaptiveChoiceReplayError> {
    plan.coordinates()?;
    let participants = &log.participants;
    let enrolled = participants.len();
    let roster: BTreeSet<&String> = participants.iter().collect();
    if enrolled == 0 || roster.len() != enrolled || participants.iter().any(String::is_empty) {
        return Err(refused(
            detail_id::PARTICIPANTS,
            "participant identities must be unique and nonempty",
        ));
    }
    let looks = &plan.stopping.looks;
    let enrolled_count = u32::try_from(enrolled).unwrap_or(u32::MAX);
    if !looks.contains(&enrolled_count) {
        return Err(refused(
            detail_id::STOP_NOT_AT_LOOK,
            "the delivered participant count is not one of the declared looks",
        ));
    }
    let per = plan.tasks_per_participant as usize;
    let expected_rows = (enrolled as u128) * (per as u128);
    if (log.rows.len() as u128) > expected_rows {
        return Err(refused(
            detail_id::UNMATCHED_ROWS,
            "the log has more rows than its participants answered tasks",
        ));
    }
    if (log.rows.len() as u128) < expected_rows {
        return Err(refused(
            detail_id::UNMATCHED_ROWS,
            "a participant has fewer rows than the declared tasks per participant",
        ));
    }
    // Replay re-executes the rule on every row over every task of the design space; charge that
    // work and the replay's own tallies before they are allocated.
    let rows = log.rows.len() as u128;
    let tasks = plan.tasks.len() as u128;
    let profiles = plan.profiles.len() as u128;
    let per_row = tasks.saturating_mul(profiles.saturating_add(2));
    charge_work(ctx, rows.saturating_mul(per_row).checked_add(tasks.saturating_mul(profiles)))?;
    let _replay_hold = admit(
        ctx,
        tasks
            .saturating_mul(profiles)
            .saturating_mul(16)
            .saturating_add(rows.saturating_mul(ROW_BYTES)),
        AdaptiveChoiceReplayError::Resource,
    )?;
    let mut history = History::new(plan.profiles.len(), plan.tasks.len());
    let mut counts = vec![vec![0u64; plan.profiles.len()]; plan.tasks.len()];
    let mut keys = Vec::with_capacity(log.rows.len());
    let mut stopped = false;
    for (index, participant) in participants.iter().enumerate() {
        let mut seen = BTreeSet::new();
        for position in 0..per {
            if keys.len() % 1024 == 0 && ctx.cancellation.is_cancelled() {
                return Err(AdaptiveChoiceReplayError::Cancelled);
            }
            let row = &log.rows[index * per + position];
            if !roster.contains(&row.participant) {
                return Err(refused(
                    detail_id::UNMATCHED_ROWS,
                    "a row names a participant who is not enrolled",
                ));
            }
            if &row.participant != participant || row.position as usize != position {
                return Err(refused(
                    detail_id::DUPLICATE_OR_MISORDERED_ROWS,
                    "rows must follow enrolment order with consecutive positions and no repeats",
                ));
            }
            let task = row.task as usize;
            if task >= plan.tasks.len() || seen.contains(&task) {
                return Err(refused(
                    detail_id::INADMISSIBLE_TASK,
                    "the presented task is outside the design space or repeats one this participant answered",
                ));
            }
            if !plan.tasks[task].contains(&row.chosen) {
                return Err(refused(
                    detail_id::INADMISSIBLE_RESPONSE,
                    "the chosen profile was not in the presented task",
                ));
            }
            let admissible: Vec<usize> =
                (0..plan.tasks.len()).filter(|candidate| !seen.contains(candidate)).collect();
            let computed = selection_distribution(plan, &history, &admissible);
            check_selection(plan, &admissible, &computed, row)?;
            seen.insert(task);
            history.record(task, &plan.tasks[task], row.chosen);
            counts[task][row.chosen as usize] += 1;
            keys.push(format!("{}#{}", row.participant, row.position));
        }
        let completed = u32::try_from(index + 1).unwrap_or(u32::MAX);
        if looks.contains(&completed)
            && plan.stopping.leader_margin.is_some_and(|m| history.leader_margin_reached(m))
        {
            if index + 1 < enrolled {
                return Err(refused(
                    detail_id::LATE_STOP,
                    "enrolment continued after the declared stopping rule was met",
                ));
            }
            stopped = true;
        }
    }
    if !stopped && enrolled_count != plan.participant_cap() {
        return Err(refused(
            detail_id::EARLY_STOP,
            "enrolment stopped before the declared stopping rule was met or the cap was reached",
        ));
    }
    let distinct: BTreeSet<&String> = keys.iter().collect();
    if distinct.len() != keys.len() {
        return Err(refused(
            detail_id::DUPLICATE_OR_MISORDERED_ROWS,
            "observation identities repeat",
        ));
    }
    Ok(AuthenticatedChoiceLog {
        participants: participants.clone(),
        observation_keys: keys,
        counts,
    })
}

/// Refuse when the work implied by declared sizes exceeds the execution's composition work
/// ceiling; `None` is a count that does not fit the checked arithmetic.
fn charge_work(
    ctx: &ExecutionContext,
    work: Option<u128>,
) -> Result<(), AdaptiveChoiceReplayError> {
    match work {
        Some(work) if work <= u128::from(ctx.composition_work_limit()) => Ok(()),
        _ => Err(AdaptiveChoiceReplayError::Resource),
    }
}

/// Reserve `bytes` against the execution's admission budget before they are allocated.
/// `exhausted` is the refusal when the reservation does not fit.
fn admit(
    ctx: &ExecutionContext,
    bytes: u128,
    exhausted: AdaptiveChoiceReplayError,
) -> Result<AdmissionLease, AdaptiveChoiceReplayError> {
    let Ok(bytes) = u64::try_from(bytes) else {
        return Err(exhausted);
    };
    ctx.acquire_admission(0, bytes).map_err(|_| {
        if ctx.cancellation.is_cancelled() {
            AdaptiveChoiceReplayError::Cancelled
        } else {
            exhausted
        }
    })
}

/// Parse the delivered log under a reservation for its parsed form, held until the caller
/// drops the returned lease.
fn parse_log(
    bytes: &[u8],
    ctx: &ExecutionContext,
) -> Result<(AdaptiveChoiceLog, AdmissionLease), AdaptiveChoiceReplayError> {
    let lease = admit(
        ctx,
        (bytes.len() as u128).saturating_mul(PARSED_LOG_EXPANSION),
        refused(detail_id::LOG_TOO_LARGE, "the delivered log exceeds the execution memory budget"),
    )?;
    let log = serde_json::from_slice(bytes)
        .map_err(|e| refused(detail_id::INVALID_LOG, &e.to_string()))?;
    Ok((log, lease))
}

/// Posterior over the finite weight grid.
struct GridPosterior {
    points: Vec<f64>,
    weights: Vec<f64>,
    means: Vec<f64>,
}

/// Visit every strictly positive composition of `total` into `parts` in lexicographic order.
/// Iterative, so the part count never deepens the call stack. Requires `1 <= parts <= total`.
fn for_each_composition(total: u32, parts: usize, visit: &mut dyn FnMut(&[u32])) {
    let free = parts - 1;
    let mut current = vec![1u32; free];
    let mut sum = free as u64;
    let mut row = vec![0u32; parts];
    loop {
        row[..free].copy_from_slice(&current);
        row[free] = total - u32::try_from(sum).expect("a partial sum never exceeds the total");
        visit(&row);
        let mut index = free;
        loop {
            if index == 0 {
                return;
            }
            index -= 1;
            let tail: u64 = current[index + 1..].iter().map(|&value| u64::from(value)).sum();
            let reset = (free - index - 1) as u64;
            let next_sum = sum - tail + reset + 1;
            if next_sum < u64::from(total) {
                current[index] += 1;
                for later in &mut current[index + 1..] {
                    *later = 1;
                }
                sum = next_sum;
                break;
            }
        }
    }
}

/// Grid points of the declared prior, refused when the count is not representable.
fn grid_point_count(plan: &AdaptiveChoicePlan) -> Result<u128, AdaptiveChoiceReplayError> {
    composition_count(plan.prior.resolution, plan.profiles.len())
        .ok_or(AdaptiveChoiceReplayError::Resource)
}

/// Exact enumeration of the Luce likelihood on the grid. Selection probabilities are absent
/// from the likelihood: they depend on recorded history only and cancel in the posterior.
fn grid_posterior(
    plan: &AdaptiveChoicePlan,
    counts: &[Vec<u64>],
    ctx: &ExecutionContext,
) -> Result<GridPosterior, AdaptiveChoiceReplayError> {
    let profiles = plan.profiles.len();
    let resolution = plan.prior.resolution;
    // Every grid point is enumerated once and scored against every task of the design space.
    let points = grid_point_count(plan)?;
    charge_work(
        ctx,
        points.checked_mul((profiles as u128).saturating_mul(plan.tasks.len() as u128 + 3)),
    )?;
    let mut compositions: Vec<u32> = Vec::new();
    for_each_composition(resolution, profiles, &mut |parts| {
        compositions.extend_from_slice(parts);
    });
    let n_points = compositions.len() / profiles;
    let mut points = Vec::with_capacity(compositions.len());
    let mut log_mass = Vec::with_capacity(n_points);
    let denominator = f64::from(resolution);
    for (index, parts) in compositions.chunks(profiles).enumerate() {
        if index % 1024 == 0 && ctx.cancellation.is_cancelled() {
            return Err(AdaptiveChoiceReplayError::Cancelled);
        }
        let weights: Vec<f64> = parts.iter().map(|&k| f64::from(k) / denominator).collect();
        let mut log_p: f64 =
            weights.iter().zip(&plan.prior.concentration).map(|(w, a)| (a - 1.0) * w.ln()).sum();
        for (task, chosen) in plan.tasks.iter().zip(counts) {
            let total: u64 = chosen.iter().sum();
            if total == 0 {
                continue;
            }
            let pool: f64 = task.iter().map(|&p| weights[p as usize]).sum();
            log_p -= total as f64 * pool.ln();
            for &p in task {
                log_p += chosen[p as usize] as f64 * weights[p as usize].ln();
            }
        }
        points.extend_from_slice(&weights);
        log_mass.push(log_p);
    }
    let peak = log_mass.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut weights: Vec<f64> = log_mass.iter().map(|value| (value - peak).exp()).collect();
    let total: f64 = weights.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(refused(
            detail_id::NO_POSTERIOR_MASS,
            "the declared prior and the delivered responses leave the choice posterior no finite mass",
        ));
    }
    for weight in &mut weights {
        *weight /= total;
    }
    let mut means = vec![0.0; profiles];
    for (weight, point) in weights.iter().zip(points.chunks(profiles)) {
        for (mean, value) in means.iter_mut().zip(point) {
            *mean += weight * value;
        }
    }
    Ok(GridPosterior { points, weights, means })
}

/// A replayed posterior and the memory reservation that backs it.
struct PosteriorRun {
    posterior: GridPosterior,
    participants: u32,
    observation_keys: Vec<String>,
    lease: AdmissionLease,
}

/// The identity of the question an adaptive choice posterior answers: the plan and the retained
/// artifact it replays.
fn choice_arrival_question(plan: &AdaptiveChoicePlan, retained_hex: &str) -> [u8; 32] {
    use crate::analysis::supplied_identity::{Declaration, Wire};
    let mut d = Declaration::new("antecedent.design.adaptive_choice_arrival.v2");
    d.field("plan", &Wire(plan)).field("retained", retained_hex);
    d.finish()
}

fn enter(
    ctx: &ExecutionContext,
    plan: &AdaptiveChoicePlan,
    retained: &RetainedArtifactIdentity,
) -> Result<(ExecutionContext, FamilyPublication), AdaptiveChoiceReplayError> {
    enter_family(
        ctx,
        ProgramCell::AdaptiveChoiceArrival,
        "antecedent.analysis.adaptive_choice_arrival.adaptive_choice_posterior",
        choice_arrival_question(plan, &retained.to_hex()),
    )
    .map_err(|refusal| refused(detail_id::ROUTE_NOT_SUPPORTED, refusal.message()))
}

/// Bind the retained bytes, authenticate the log and enumerate the grid posterior.
fn run_posterior(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    plan: &AdaptiveChoicePlan,
    ctx: &ExecutionContext,
    sample_check: &dyn Fn(u32) -> Result<(), AdaptiveChoiceReplayError>,
) -> Result<PosteriorRun, AdaptiveChoiceReplayError> {
    bind_retained_artifact(bytes, retained)
        .map_err(|e| refused(detail_id::IDENTITY_MISMATCH, &e.to_string()))?;
    let authenticated = {
        let (log, _hold) = parse_log(bytes, ctx)?;
        authenticate(plan, &log, ctx)?
    };
    let participants = u32::try_from(authenticated.participants.len()).unwrap_or(u32::MAX);
    sample_check(participants)?;
    let points = grid_point_count(plan)?;
    let lease = admit(
        ctx,
        points.saturating_mul(4 * (plan.profiles.len() as u128 + 2) * 8),
        AdaptiveChoiceReplayError::Resource,
    )?;
    let posterior = grid_posterior(plan, &authenticated.counts, ctx)?;
    Ok(PosteriorRun {
        posterior,
        participants,
        observation_keys: authenticated.observation_keys,
        lease,
    })
}

#[doc(hidden)]
/// The exact posterior mean weight of each profile and the aligned grid rows it averages.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveChoicePosterior {
    /// Posterior mean weight of each profile, in profile order.
    pub means: Vec<f64>,
    /// Grid weight vectors, one row of one weight per profile for each hypothesis.
    pub points: Vec<f64>,
    /// Normalized posterior mass of each grid row.
    pub weights: Vec<f64>,
    /// Participants in the authenticated log.
    pub participants: u32,
}

#[doc(hidden)]
/// Authenticate a retained task and response log against its declared plan and return the
/// exact posterior over the declared weight grid, entered as one compiled program.
///
/// # Errors
/// A changed byte identity, a log that does not follow the declared design, selection rule or
/// stopping rule, a resource bound or cancellation.
pub fn adaptive_choice_posterior(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    plan: &AdaptiveChoicePlan,
    ctx: &ExecutionContext,
) -> Result<AdaptiveChoicePosterior, AdaptiveChoiceReplayError> {
    plan.coordinates()?;
    let (scoped, publication) = enter(ctx, plan, retained)?;
    publication.finish(run_posterior(bytes, retained, plan, &scoped, &|_| Ok(())).map(|run| {
        AdaptiveChoicePosterior {
            means: run.posterior.means,
            points: run.posterior.points,
            weights: run.posterior.weights,
            participants: run.participants,
        }
    }))
}

/// The authenticated, replayed choice posterior and the carriers built from it.
pub(crate) struct ReplayedChoiceArrival {
    pub means: Vec<f64>,
    pub quantities: Vec<ScientificQuantity>,
    pub snapshot: String,
    pub participants: u32,
    /// Ledger observation identity of each response row, in log order.
    pub observation_ids: Vec<String>,
    pub law: Option<DistributionArtifact>,
    pub lease: Option<Arc<AdmissionLease>>,
}

/// Bind the retained bytes, authenticate the log against the proposal-bound plan and replay the
/// exact grid posterior.
#[allow(
    clippy::too_many_arguments,
    reason = "the replay keeps each independent expectation and its execution context explicit"
)]
pub(crate) fn replay_adaptive_choice_arrival(
    bytes: &[u8],
    retained: &RetainedArtifactIdentity,
    plan: &AdaptiveChoicePlan,
    requirement: &ArrivalRequirement,
    planned_sample_count: u64,
    causal_contract_id: &str,
    ctx: &ExecutionContext,
) -> Result<ReplayedChoiceArrival, AdaptiveChoiceReplayError> {
    let quantities = plan.coordinates()?;
    let plan_identity = plan.identity()?;
    let expected =
        requirement.coordinates().map_err(|error| refused(detail_id::PLAN_MISMATCH, error))?;
    if requirement.protocol_identity != plan_identity
        || !matches!(
            requirement.representation,
            ArrivalRepresentation::Mean | ArrivalRepresentation::JointDraws
        )
        || expected.len() != quantities.len()
        || expected.iter().zip(&quantities).any(|(a, b)| a.require_same_coordinate(b).is_err())
        || planned_sample_count != u64::from(plan.participant_cap())
    {
        return Err(refused(
            detail_id::PLAN_MISMATCH,
            "the adaptive choice plan differs from the proposal protocol",
        ));
    }
    let (scoped, publication) = enter(ctx, plan, retained)?;
    let run =
        publication.finish(run_posterior(bytes, retained, plan, &scoped, &|participants| {
            requirement
                .check_sample_count(planned_sample_count, u64::from(participants))
                .map_err(|error| refused(detail_id::PLAN_MISMATCH, error))
        }))?;
    let (posterior, participants, lease) = (run.posterior, run.participants, run.lease);
    let (observation_ids, observation_digests): (Vec<String>, Vec<_>) = run
        .observation_keys
        .iter()
        .map(|key| {
            let id = super::evidence_ledger::ObservationId::from_key(
                &plan.participant_namespace,
                key.as_bytes(),
            );
            (id.to_hex(), id.digest())
        })
        .unzip();
    let snapshot = CanonicalWriter::new("antecedent.adaptive_choice_arrival.snapshot.v1")
        .text(&plan_identity)
        .text(&retained.to_hex())
        .finish_hex();
    let law = if requirement.representation == ArrivalRepresentation::JointDraws {
        let identity = DistributionIdentity::new(
            DistributionMeaningWire::CausalFunctionalPosterior,
            &quantities,
            DrawAlignment::Joint,
            DistributionProvenance {
                source_id: retained.to_hex(),
                provider_id: plan_identity.clone(),
                rng_id: "none:adaptive_choice_luce_grid_enumeration_v1".into(),
                snapshot_id: snapshot.clone(),
                causal_contract_id: causal_contract_id.into(),
            },
        )
        .map_err(|e| refused(detail_id::INVALID_PLAN, &e.to_string()))?;
        let n = posterior.weights.len();
        Some(
            DistributionArtifact::new(
                DistributionMetadata {
                    version: 1,
                    identity,
                    axes: ["draw".into(), "quantity".into()],
                    shape: [n, quantities.len()],
                    weights: Some(posterior.weights.clone()),
                    supported: Some(vec![true; quantities.len()]),
                    calibration: DistributionCalibration::NotMeasured,
                    trust: DistributionTrust::NativeSupported,
                    legacy_posterior: None,
                    legacy_bindings: None,
                },
                posterior.points,
            )
            .map_err(|e| refused(detail_id::NO_POSTERIOR_MASS, &e.to_string()))?
            .with_evidence(LawEvidence::declared(observation_digests)),
        )
    } else {
        None
    };
    Ok(ReplayedChoiceArrival {
        means: posterior.means,
        quantities,
        snapshot,
        participants,
        observation_ids,
        lease: law.as_ref().map(|_| Arc::new(lease)),
        law,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantity(profile: &str) -> ScientificQuantityWire {
        ScientificQuantityWire::from(&ScientificQuantity {
            variable_id: "choice_weight".into(),
            variable_name: "choice_weight".into(),
            role: QuantityRole::Outcome,
            units: "probability".into(),
            population_id: "respondents".into(),
            regime_id: format!("profile:{profile}"),
            horizon: 0,
            functional_id: "mean".into(),
            conditioning: vec![],
            transform_id: "identity".into(),
        })
    }

    #[test]
    fn choice_arrival_question_is_deterministic_and_binds_plan_and_artifact() {
        let base = choice_arrival_question(&plan(0.1, None), "aa");
        assert_eq!(base, choice_arrival_question(&plan(0.1, None), "aa"));
        assert_ne!(base, choice_arrival_question(&plan(0.2, None), "aa"));
        assert_ne!(base, choice_arrival_question(&plan(0.1, None), "bb"));
    }

    /// Authenticate under a fresh context; any refusal is reported as its text.
    fn authenticated(
        plan: &AdaptiveChoicePlan,
        log: &AdaptiveChoiceLog,
    ) -> Result<AuthenticatedChoiceLog, AdaptiveChoiceReplayError> {
        authenticate(plan, log, &ExecutionContext::production_default(0))
    }

    /// The registered detail a refused authentication carries.
    fn refusal_of(plan: &AdaptiveChoicePlan, log: &AdaptiveChoiceLog) -> &'static str {
        authenticated(plan, log).unwrap_err().detail()
    }

    fn plan(exploration: f64, margin: Option<f64>) -> AdaptiveChoicePlan {
        AdaptiveChoicePlan {
            label: "pricing".into(),
            population: "respondents".into(),
            participant_namespace: "responses".into(),
            attributes: vec!["price".into()],
            profiles: ["a", "b", "c"]
                .iter()
                .enumerate()
                .map(|(i, id)| ChoiceProfile { id: (*id).into(), levels: vec![format!("l{i}")] })
                .collect(),
            tasks: vec![vec![0, 1], vec![1, 2], vec![0, 2]],
            tasks_per_participant: 2,
            selection: ChoiceSelectionRule {
                kind: ChoiceSelectionKind::ContestedFirst,
                exploration,
            },
            stopping: ChoiceStopping { looks: vec![1, 2, 3], leader_margin: margin },
            prior: ChoiceGridPrior { resolution: 6, concentration: vec![1.0; 3] },
            quantities: ["a", "b", "c"].iter().map(|id| quantity(id)).collect(),
        }
    }

    /// Build the log the declared rule produces when each participant picks the lowest profile
    /// of the shown task.
    fn follow_rule(plan: &AdaptiveChoicePlan, participants: usize) -> AdaptiveChoiceLog {
        let mut history = History::new(plan.profiles.len(), plan.tasks.len());
        let mut rows = Vec::new();
        let mut names = Vec::new();
        for index in 0..participants {
            let name = format!("p{index}");
            let mut seen = BTreeSet::new();
            for position in 0..plan.tasks_per_participant {
                let admissible: Vec<usize> =
                    (0..plan.tasks.len()).filter(|t| !seen.contains(t)).collect();
                let probabilities = selection_distribution(plan, &history, &admissible);
                let best = probabilities
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
                    .map(|(i, _)| i)
                    .unwrap();
                let task = admissible[best];
                let chosen = plan.tasks[task][0];
                let selection = (plan.selection.exploration > 0.0).then(|| {
                    admissible
                        .iter()
                        .zip(&probabilities)
                        .map(|(&t, &p)| ChoiceSelectionEntry {
                            task: u32::try_from(t).unwrap(),
                            probability: p,
                        })
                        .collect()
                });
                rows.push(ChoiceLogRow {
                    participant: name.clone(),
                    position,
                    task: u32::try_from(task).unwrap(),
                    chosen,
                    selection,
                });
                history.record(task, &plan.tasks[task], chosen);
                seen.insert(task);
            }
            names.push(name);
        }
        AdaptiveChoiceLog { participants: names, rows }
    }

    #[test]
    fn rule_followed_log_authenticates_and_refusals_are_typed() {
        let plan = plan(0.2, None);
        let mut log = follow_rule(&plan, 3);
        assert!(authenticated(&plan, &log).is_ok());

        let mut missing = log.clone();
        missing.rows[1].selection = None;
        assert_eq!(refusal_of(&plan, &missing), detail_id::SELECTION_RECORD_MISSING);

        let mut unnormalized = log.clone();
        unnormalized.rows[0].selection.as_mut().unwrap()[0].probability += 0.1;
        assert_eq!(refusal_of(&plan, &unnormalized), detail_id::SELECTION_NOT_NORMALIZED);

        let mut outside = log.clone();
        outside.rows[0].task = 9;
        assert_eq!(refusal_of(&plan, &outside), detail_id::INADMISSIBLE_TASK);

        let mut repeated = log.clone();
        repeated.rows[1].task = repeated.rows[0].task;
        assert_eq!(refusal_of(&plan, &repeated), detail_id::INADMISSIBLE_TASK);

        let mut duplicate = log.clone();
        duplicate.rows[1] = duplicate.rows[0].clone();
        assert_eq!(refusal_of(&plan, &duplicate), detail_id::DUPLICATE_OR_MISORDERED_ROWS);

        let mut stranger = log.clone();
        stranger.rows[0].participant = "ghost".into();
        assert_eq!(refusal_of(&plan, &stranger), detail_id::UNMATCHED_ROWS);

        log.rows.pop();
        assert_eq!(refusal_of(&plan, &log), detail_id::UNMATCHED_ROWS);

        let early = follow_rule(&plan, 2);
        assert_eq!(refusal_of(&plan, &early), detail_id::EARLY_STOP);
    }

    #[test]
    fn unrecorded_dependence_and_stopping_are_refused() {
        let deterministic = plan(0.0, None);
        let mut log = follow_rule(&deterministic, 3);
        assert!(authenticated(&deterministic, &log).is_ok());
        // A deterministic rule has one admissible selection; any other task used information
        // that the recorded history does not contain.
        let other = (0..3u32).find(|t| *t != log.rows[0].task && *t != log.rows[1].task).unwrap();
        log.rows[1].task = other;
        log.rows[1].chosen = deterministic.tasks[other as usize][0];
        assert_eq!(refusal_of(&deterministic, &log), detail_id::SELECTION_DIFFERS_FROM_RULE);

        let stopping = plan(0.2, Some(0.01));
        // The margin is reached at the first look, so one participant may stop and three may not.
        assert!(authenticated(&stopping, &follow_rule(&stopping, 1)).is_ok());
        let long = follow_rule(&stopping, 3);
        assert_eq!(refusal_of(&stopping, &long), detail_id::LATE_STOP);
    }

    #[test]
    fn mean_representation_carries_posterior_means_without_a_law() {
        use antecedent_design::proposal_receipt::ArrivalSampleCount;
        let plan = plan(0.0, None);
        let log = follow_rule(&plan, 3);
        let bytes = serde_json::to_vec(&log).unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let ctx = ExecutionContext::production_default(0);
        let requirement = |representation| ArrivalRequirement {
            protocol_identity: plan.identity().unwrap(),
            quantities: plan.quantities.clone(),
            representation,
            sample_count: ArrivalSampleCount::UpToPlanned,
        };
        let cap = u64::from(plan.participant_cap());
        let mean = replay_adaptive_choice_arrival(
            &bytes,
            &retained,
            &plan,
            &requirement(ArrivalRepresentation::Mean),
            cap,
            "contract",
            &ctx,
        )
        .ok()
        .unwrap();
        assert!(mean.law.is_none() && mean.lease.is_none());
        assert_eq!(mean.participants, 3);
        let total: f64 = mean.means.iter().sum();
        assert!((total - 1.0).abs() < 1e-9, "{:?}", mean.means);
        // The joint-draw carrier reduces to the same means under its own weights.
        let joint = replay_adaptive_choice_arrival(
            &bytes,
            &retained,
            &plan,
            &requirement(ArrivalRepresentation::JointDraws),
            cap,
            "contract",
            &ctx,
        )
        .ok()
        .unwrap();
        let law = joint.law.as_ref().expect("joint draws");
        let declared = LawEvidence::declared(
            joint
                .observation_ids
                .iter()
                .map(|id| {
                    super::super::evidence_ledger::ObservationId::from_hex(id)
                        .expect("observation id")
                        .digest()
                })
                .collect(),
        );
        assert_eq!(law.evidence(), &declared);
        assert_eq!(law.metadata().identity.source_id, retained.to_hex());
        for (a, b) in mean.means.iter().zip(&joint.means) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn work_beyond_the_execution_ceiling_refuses_as_a_resource_limit() {
        let plan = plan(0.0, None);
        let log = follow_rule(&plan, 3);
        let small = ExecutionContext::production_default(0).with_composition_work_limit(1);
        let refusal = authenticate(&plan, &log, &small).expect_err("refused");
        assert!(matches!(refusal, AdaptiveChoiceReplayError::Resource), "{refusal}");
        let counts = vec![vec![0u64; 3]; plan.tasks.len()];
        assert!(matches!(
            grid_posterior(&plan, &counts, &small),
            Err(AdaptiveChoiceReplayError::Resource)
        ));
        // The same declaration is accepted once the context authorizes the work.
        let roomy = ExecutionContext::production_default(0).with_composition_work_limit(1 << 40);
        assert!(authenticate(&plan, &log, &roomy).is_ok());
    }

    #[test]
    fn strongly_informative_prior_is_declarable_and_an_unusable_one_has_no_mass() {
        let mut strong = plan(0.0, None);
        strong.prior.concentration = vec![5000.0; 3];
        assert!(strong.identity().is_ok());
        let counts = vec![vec![1, 0, 0], vec![0, 0, 1], vec![0, 0, 0]];
        let ctx = ExecutionContext::production_default(0);
        assert!(grid_posterior(&strong, &counts, &ctx).is_ok());
        let mut overflowing = plan(0.0, None);
        overflowing.prior.concentration = vec![f64::MAX; 3];
        let error = grid_posterior(&overflowing, &counts, &ctx).err().expect("no mass");
        assert_eq!(error.detail(), detail_id::NO_POSTERIOR_MASS);
    }

    #[test]
    fn a_plan_that_differs_from_the_requirement_is_a_plan_mismatch() {
        use antecedent_design::proposal_receipt::ArrivalSampleCount;
        let plan = plan(0.0, None);
        let log = follow_rule(&plan, 3);
        let bytes = serde_json::to_vec(&log).unwrap();
        let retained = RetainedArtifactIdentity::of_bytes(&bytes);
        let requirement = ArrivalRequirement {
            protocol_identity: "0".repeat(64),
            quantities: plan.quantities.clone(),
            representation: ArrivalRepresentation::Mean,
            sample_count: ArrivalSampleCount::UpToPlanned,
        };
        let error = replay_adaptive_choice_arrival(
            &bytes,
            &retained,
            &plan,
            &requirement,
            u64::from(plan.participant_cap()),
            "contract",
            &ExecutionContext::production_default(0),
        )
        .err()
        .expect("refused");
        assert_eq!(error.detail(), detail_id::PLAN_MISMATCH);
    }

    #[test]
    fn iterative_composition_enumeration_matches_the_count() {
        for (total, parts) in [(3u32, 3usize), (6, 3), (7, 4), (5, 2)] {
            let mut seen = Vec::new();
            for_each_composition(total, parts, &mut |row| seen.push(row.to_vec()));
            assert_eq!(seen.len() as u128, composition_count(total, parts).unwrap());
            assert!(
                seen.iter()
                    .all(|row| row.iter().all(|&v| v >= 1) && row.iter().sum::<u32>() == total)
            );
            assert!(seen.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }

    #[test]
    fn grid_posterior_matches_direct_enumeration() {
        let plan = AdaptiveChoicePlan {
            tasks: vec![vec![0, 1], vec![1, 2]],
            tasks_per_participant: 2,
            ..plan(0.0, None)
        };
        // Two answers: profile 0 over 1 in the first task, profile 2 over 1 in the second.
        let counts = vec![vec![1, 0, 0], vec![0, 0, 1]];
        let ctx = ExecutionContext::production_default(0);
        let posterior = grid_posterior(&plan, &counts, &ctx).ok().unwrap();
        let mut mass = Vec::new();
        let mut points = Vec::new();
        for a in 1..=4u32 {
            for b in 1..=(5 - a) {
                let c = 6 - a - b;
                let w = [f64::from(a) / 6.0, f64::from(b) / 6.0, f64::from(c) / 6.0];
                mass.push(w[0] / (w[0] + w[1]) * w[2] / (w[1] + w[2]));
                points.push(w);
            }
        }
        let total: f64 = mass.iter().sum();
        assert_eq!(posterior.weights.len(), mass.len());
        for (weight, expected) in posterior.weights.iter().zip(&mass) {
            assert!((weight - expected / total).abs() < 1e-12);
        }
        let mean0: f64 = points.iter().zip(&mass).map(|(w, m)| w[0] * m / total).sum();
        assert!((posterior.means[0] - mean0).abs() < 1e-12);
    }
}
