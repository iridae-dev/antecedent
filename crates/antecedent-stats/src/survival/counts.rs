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
    delayed: Option<(Vec<usize>, Vec<[usize; 2]>)>,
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
        if rows.duration.contains(&0.0) {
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
        // An entrant joins strictly after the last grid time <= entry.
        // Index zero alone cannot distinguish positive entries before the
        // first event from true time-zero entrants. Keep that flag separately.
        let delayed = rows.delayed_entry.map(|entry| {
            let starts = entry
                .iter()
                .map(|&left| if left == 0.0 { 0 } else { times.partition_point(|&t| t <= left) })
                .collect();
            (starts, vec![[0; 2]; times.len() + 1])
        });
        Some(Self {
            delayed,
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
        if let Some((_, starts)) = &mut self.delayed {
            starts.fill([0; 2]);
        }
        let mut target = false;
        let mut other = false;
        for_each_resampled_subject(arms, rng, |i, arm| {
            if let Some((index, starts)) = &mut self.delayed {
                starts[index[i]][usize::from(arm)] += 1;
            }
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
        if !(survival_endpoint || (target && other)) {
            return None;
        }
        let mut risk = [arms[0].len(), arms[1].len()];
        if let Some((_, starts)) = &self.delayed {
            risk = starts[0];
            if risk.contains(&0) {
                return None;
            }
        }
        let mut survival = [1.0; 2];
        let mut incidence = [0.0; 2];
        let mut previous = [0.0; 2];
        let mut rmst = [0.0; 2];
        let mut supremum = 0.0_f64;
        let mut horizon = 0.0;
        for (j, (&time, bins)) in self.times.iter().zip(&self.bins).enumerate() {
            for arm in 0..2 {
                let b = bins[arm];

                // A point estimate permits gaps between sampled events. The
                // band needs support everywhere on the original grid.
                if (risk[arm] == 0 && (b.events > 0 || reference.is_some()))
                    || (j + 1 == self.times.len() && b.exits == 0)
                {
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
                // Rows entering and exiting between grid points cancel
                // before the next risk set. Add those entries before removal.
                if let Some((_, starts)) = &self.delayed {
                    risk[arm] += starts[j + 1][arm];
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

#[test]
fn count_draws_match_reconstructed_subjects() {
    use super::{band_grid_has_risk_sets, band_supremum, randomized_survival_summary};
    let arms = [(0..12).collect(), (12..24).collect()];
    let treated: Vec<_> = (0..24).map(|i| i >= 12).collect();
    let duration: Vec<_> = (0..24).map(|i| f64::from(1 + i % 12) * 0.7).collect();
    let entry: Vec<_> = duration
        .iter()
        .enumerate()
        .map(|(i, &t)| if i % 7 == 0 { 0.0 } else { t - 0.42 })
        .collect();
    for endpoint in
        [SurvivalEndpoint::Survival, SurvivalEndpoint::CumulativeIncidence { target_cause: 2 }]
    {
        let codes: Vec<_> = (0..24)
            .map(|i| if i % 5 == 1 && endpoint != SurvivalEndpoint::Survival { 2 } else { i % 2 })
            .collect();
        for left in [None, Some(entry.as_slice())] {
            let rows = SurvivalRows {
                duration: &duration,
                event_code: &codes,
                treated: &treated,
                delayed_entry: left,
            };
            let tau = 6.9;
            let source = randomized_survival_summary(&rows, tau, endpoint).unwrap();
            let mut plan = CountDraws::new(&rows, &source.times, endpoint).unwrap();
            let points: Vec<_> =
                source.treated.iter().zip(&source.control).map(|(t, c)| t - c).collect();
            for seed in 0..256 {
                let mut rng = seed;
                let mut ids = Vec::new();
                for_each_resampled_subject(&arms, &mut rng, |i, _| ids.push(i));
                let d: Vec<_> = ids.iter().map(|&i| duration[i]).collect();
                let e: Vec<_> = ids.iter().map(|&i| codes[i]).collect();
                let l: Vec<_> = ids.iter().map(|&i| entry[i]).collect();
                let sample = SurvivalRows {
                    duration: &d,
                    event_code: &e,
                    treated: &treated,
                    delayed_entry: left.map(|_| l.as_slice()),
                };
                let expected = randomized_survival_summary(&sample, tau, endpoint).ok();
                let mut draw_seed = seed;
                let got = plan.sample(&arms, &mut draw_seed, None);
                assert_eq!(draw_seed, rng);
                assert_eq!(got.is_some(), expected.is_some());
                if let (Some(draw), Some(curve)) = (got, &expected) {
                    assert_eq!(
                        draw.horizon.to_bits(),
                        (curve.treated.last().unwrap() - curve.control.last().unwrap()).to_bits()
                    );
                    if let Some(t) = curve.rmst_treated {
                        assert_eq!(
                            draw.rmst.to_bits(),
                            (t - curve.rmst_control.unwrap()).to_bits()
                        );
                    }
                }
                let band = expected.filter(|_| {
                    left.is_none() || band_grid_has_risk_sets(&sample, &l, &source.times, 1)
                });
                let mut draw_seed = seed;
                assert_eq!(
                    plan.sample(&arms, &mut draw_seed, Some(&points)).map(|d| d.supremum.to_bits()),
                    band.map(|b| band_supremum(&source.times, &points, &b).to_bits())
                );
            }
        }
    }
}
