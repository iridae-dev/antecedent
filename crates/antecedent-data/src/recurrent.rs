//! Checked reduction of completely observed recurrent event trajectories to unit outcomes.
//!
//! This is data preparation, not an event-process or censoring estimator. Each unit contributes
//! one row to an ordinary downstream study; dependence within a unit is retained in that row.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeSet;

/// The selected outcome, both defined over one fixed, completely observed window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RecurrentEstimand {
    /// Total events while eligible over the window.
    Count,
    /// Whether at least one event occurred while eligible over the window.
    FirstEvent,
}

/// Caller declarations and subject-major event histories.
#[derive(Clone, Debug)]
pub struct RecurrentInput {
    /// Unique nonempty unit identities, one per trajectory.
    pub units: Vec<String>,
    /// Strictly increasing finite period boundaries, including both endpoints.
    pub boundaries: Vec<f64>,
    /// Nonnegative event counts for every unit and period, subject-major.
    pub counts: Vec<u32>,
    /// Eligibility for an event in each period; false is not censoring.
    pub at_risk: Vec<bool>,
    /// Whether the unit is completely observed in each period.
    pub observed: Vec<bool>,
    /// Caller asserts distinct unit trajectories are independent.
    pub independent_units: bool,
    /// Caller asserts the observed eligibility process is part of the target outcome.
    pub risk_is_outcome: bool,
    /// Selected outcome.
    pub estimand: RecurrentEstimand,
}

/// A validated, immutable outcome and its data-preparation identity.
#[derive(Clone, Debug)]
pub struct PreparedRecurrent {
    outcome: Vec<f64>,
    identity: String,
    units: usize,
    periods: usize,
    start: f64,
    end: f64,
    estimand: RecurrentEstimand,
}

impl PreparedRecurrent {
    /// Per-unit bounded counts or first-event indicators in input order.
    #[must_use]
    pub fn outcome(&self) -> &[f64] {
        &self.outcome
    }
    /// Identity of all source counts, risk, observation, units and declarations.
    #[must_use]
    pub fn identity(&self) -> &str {
        &self.identity
    }
    /// Number of unit trajectories.
    #[must_use]
    pub const fn units(&self) -> usize {
        self.units
    }
    /// Number of periods.
    #[must_use]
    pub const fn periods(&self) -> usize {
        self.periods
    }
    /// Inclusive start boundary of the declared risk window.
    #[must_use]
    pub const fn start(&self) -> f64 {
        self.start
    }
    /// End boundary of the declared risk window.
    #[must_use]
    pub const fn end(&self) -> f64 {
        self.end
    }
    /// Outcome selected during preparation.
    #[must_use]
    pub const fn estimand(&self) -> RecurrentEstimand {
        self.estimand
    }
}

/// An invalid or unsupported trajectory declaration.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecurrentError(&'static str);

impl std::fmt::Display for RecurrentError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for RecurrentError {}

/// Prepare one per-unit outcome without imposing any within-unit independence model.
///
/// # Errors
/// Refuses missing follow-up, invalid dimensions, repeated unit identities, an event off risk,
/// unstated independence or risk semantics, invalid boundaries, and a bounded-work overflow.
pub fn prepare_recurrent(input: &RecurrentInput) -> Result<PreparedRecurrent, RecurrentError> {
    let n = input.units.len();
    let p =
        input.boundaries.len().checked_sub(1).ok_or(RecurrentError("window needs boundaries"))?;
    if n == 0
        || n > 1_000_000
        || p == 0
        || p > 4096
        || n.checked_mul(p).is_none_or(|cells| cells > 10_000_000)
    {
        return Err(RecurrentError("the number of units and periods must be positive and bounded"));
    }
    let cells = n * p;
    if input.counts.len() != cells || input.at_risk.len() != cells || input.observed.len() != cells
    {
        return Err(RecurrentError("counts, risk and observation must cover every unit-period"));
    }
    if !input.independent_units || !input.risk_is_outcome {
        return Err(RecurrentError(
            "independent units and risk as part of the outcome must be declared",
        ));
    }
    if input.units.iter().map(String::len).sum::<usize>() > 16_000_000
        || input.units.iter().any(|id| id.trim().is_empty() || id.len() > 1024)
        || input.units.iter().collect::<BTreeSet<_>>().len() != n
    {
        return Err(RecurrentError("unit identities must be nonempty and unique"));
    }
    if input.boundaries.iter().any(|time| !time.is_finite())
        || input.boundaries.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(RecurrentError("window boundaries must be finite and strictly increasing"));
    }
    if input.observed.iter().any(|observed| !observed) {
        return Err(RecurrentError("incomplete follow-up is not supported"));
    }
    if input.counts.iter().zip(&input.at_risk).any(|(count, risk)| *count != 0 && !risk) {
        return Err(RecurrentError("events cannot occur outside the declared risk set"));
    }
    let mut outcome = Vec::with_capacity(n);
    for unit in 0..n {
        let count =
            input.counts[unit * p..(unit + 1) * p].iter().map(|&x| u64::from(x)).sum::<u64>();
        // p <= 10 million and counts <= u32::MAX, so the sum remains below 2^56;
        // require exact representation in the ordinary f64 table.
        if count > (1_u64 << 53) {
            return Err(RecurrentError("unit count exceeds exact f64 range"));
        }
        outcome.push(match input.estimand {
            RecurrentEstimand::Count => count as f64,
            RecurrentEstimand::FirstEvent => f64::from(u8::from(count > 0)),
        });
    }
    let mut digest = blake3::Hasher::new();
    digest.update(b"antecedent.recurrent.prepare.v1\0");
    digest.update(&(n as u64).to_le_bytes());
    digest.update(&(p as u64).to_le_bytes());
    digest.update(&[u8::from(input.estimand == RecurrentEstimand::FirstEvent)]);
    for id in &input.units {
        digest.update(&(id.len() as u64).to_le_bytes());
        digest.update(id.as_bytes());
    }
    for value in &input.boundaries {
        digest.update(&value.to_bits().to_le_bytes());
    }
    for ((count, risk), observed) in input.counts.iter().zip(&input.at_risk).zip(&input.observed) {
        digest.update(&count.to_le_bytes());
        digest.update(&[u8::from(*risk), u8::from(*observed)]);
    }
    Ok(PreparedRecurrent {
        outcome,
        identity: digest.finalize().to_hex().to_string(),
        units: n,
        periods: p,
        start: input.boundaries[0],
        end: input.boundaries[p],
        estimand: input.estimand,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input() -> RecurrentInput {
        RecurrentInput {
            units: vec!["a".into(), "b".into()],
            boundaries: vec![0.0, 1.0, 2.0, 3.0],
            counts: vec![1, 0, 2, 0, 1, 0],
            at_risk: vec![true; 6],
            observed: vec![true; 6],
            independent_units: true,
            risk_is_outcome: true,
            estimand: RecurrentEstimand::Count,
        }
    }

    #[test]
    fn count_and_first_event_differ_and_provenance_binds_risk() {
        let mut data = input();
        let recurrent = prepare_recurrent(&data).unwrap();
        assert_eq!(recurrent.outcome(), &[3.0, 1.0]);
        data.estimand = RecurrentEstimand::FirstEvent;
        let first = prepare_recurrent(&data).unwrap();
        assert_eq!(first.outcome(), &[1.0, 1.0]);
        assert_ne!(first.identity(), recurrent.identity());
        data.at_risk[1] = false;
        assert_ne!(prepare_recurrent(&data).unwrap().identity(), first.identity());
        data.at_risk[0] = false;
        assert!(prepare_recurrent(&data).is_err());
    }

    #[test]
    fn refuses_incomplete_followup_and_duplicate_units() {
        let mut data = input();
        data.observed[0] = false;
        assert!(prepare_recurrent(&data).is_err());
        data.observed[0] = true;
        data.units[1] = data.units[0].clone();
        assert!(prepare_recurrent(&data).is_err());
    }
}
