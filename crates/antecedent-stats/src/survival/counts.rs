// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{SurvivalEndpoint, SurvivalRows, for_each_resampled_subject};

#[derive(Clone, Copy, Default)]
struct Bin {
    exits: usize,
    events: usize,
    targets: usize,
}

struct Subject {
    last: usize,
    event: bool,
    target: bool,
    other: bool,
}

pub(super) struct CountDraws {
    subjects: Vec<Subject>,
    bins: Vec<[Bin; 2]>,
    times: Vec<f64>,
    endpoint: SurvivalEndpoint,
}

pub(super) struct Contrast {
    pub(super) horizon: f64,
    pub(super) rmst: f64,
    pub(super) supremum: f64,
}

impl CountDraws {
    // The original summary has validated the rows. Zero-time exits retain
    // the general path, including its signed-zero grid conventions.
    pub(super) fn new(
        rows: &SurvivalRows<'_>,
        times: &[f64],
        endpoint: SurvivalEndpoint,
    ) -> Option<Self> {
        if rows.delayed_entry.is_some() || rows.duration.contains(&0.0) {
            return None;
        }
        let tau = *times.last()?;
        let subjects = rows
            .duration
            .iter()
            .zip(rows.event_code)
            .map(|(&time, &cause)| {
                let target = match endpoint {
                    SurvivalEndpoint::Survival => false,
                    SurvivalEndpoint::CumulativeIncidence { target_cause } => target_cause == cause,
                };
                Subject {
                    last: times.partition_point(|&t| t <= time) - 1,
                    event: cause > 0 && time <= tau,
                    target,
                    other: cause > 0 && !target,
                }
            })
            .collect();
        Some(Self {
            subjects,
            bins: vec![[Bin::default(); 2]; times.len()],
            times: times.to_vec(),
            endpoint,
        })
    }

    pub(super) fn sample(
        &mut self,
        arms: &[Vec<usize>; 2],
        rng: &mut u64,
        reference: Option<&[f64]>,
    ) -> Option<Contrast> {
        self.bins.fill([Bin::default(); 2]);
        let mut target = false;
        let mut other = false;
        for_each_resampled_subject(arms, rng, |i, arm| {
            let row = &self.subjects[i];
            let bin = &mut self.bins[row.last][usize::from(arm)];
            bin.exits += 1;
            bin.events += usize::from(row.event);
            bin.targets += usize::from(row.event && row.target);
            // Cause support includes events beyond the restriction horizon.
            target |= row.target;
            other |= row.other;
        });
        let survival_endpoint = self.endpoint == SurvivalEndpoint::Survival;
        if !survival_endpoint && !(target && other) {
            return None;
        }
        let mut risk = [arms[0].len(), arms[1].len()];
        let mut survival = [1.0; 2];
        let mut incidence = [0.0; 2];
        let mut previous = [0.0; 2];
        let mut rmst = [0.0; 2];
        let mut supremum = 0.0_f64;
        let mut horizon = 0.0;
        for (j, (&time, bins)) in self.times.iter().zip(&self.bins).enumerate() {
            for arm in 0..2 {
                let b = bins[arm];
                if risk[arm] == 0 {
                    return None;
                }
                // Only this arm's sampled events split its RMST integral.
                if b.events > 0 {
                    rmst[arm] += (time - previous[arm]) * survival[arm];
                    previous[arm] = time;
                    if !survival_endpoint {
                        incidence[arm] += survival[arm] * b.targets as f64 / risk[arm] as f64;
                    }
                    survival[arm] *= 1.0 - b.events as f64 / risk[arm] as f64;
                }
                risk[arm] -= b.exits;
            }
            horizon = if survival_endpoint {
                survival[1] - survival[0]
            } else {
                incidence[1] - incidence[0]
            };
            if let Some(points) = reference {
                supremum = supremum.max((horizon - points[j]).abs());
            }
        }
        let tau = *self.times.last()?;
        for arm in 0..2 {
            rmst[arm] += (tau - previous[arm]) * survival[arm];
        }
        Some(Contrast { horizon, rmst: rmst[1] - rmst[0], supremum })
    }
}
