//! Engineering tests of the surface `nested_markov_bayesian_calibration.rs` covers. `nested_markov_bayesian_calibration.rs` keeps the
//! registered verification assertions and measurement tests of that surface.
//!
#![allow(clippy::too_many_lines, reason = "fixed three-functional simulation summaries")]
#[path = "../../antecedent/tests/common/calibration.rs"]
mod calibration;
#[path = "../../antecedent-estimate/tests/common/candidate_calibration.rs"]
mod candidate;
use std::io::Read;

use calibration::grid_seed;

const RAW: [[f64; 11]; 2] = [
    [0.43, 0.68, 0.31, 0.37, 0.61, 0.29, 0.64, 0.18, 0.28, 0.24, 0.46],
    [0.36, 0.59, 0.24, 0.28, 0.66, 0.38, 0.73, 0.17, 0.22, 0.27, 0.50],
];
// Fixed-size sufficient moments retain the exact replicate-order updates across
// the shared 400 -> 2000 extension; no posterior draws/artifacts are checkpointed.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Auxiliary {
    fixture: String,
    attempts: u32,
    successful: u32,
    sums: [f64; 3],
    cross: [[f64; 3]; 3],
    sum_cov: [[f64; 3]; 3],
    failures: std::collections::BTreeMap<String, u32>,
    largest_endpoint: f64,
    worst_rhat: f64,
    smallest_ess: Option<f64>,
}
impl Auxiliary {
    fn empty(fixture: String) -> Self {
        Self {
            fixture,
            attempts: 0,
            successful: 0,
            sums: [0.0; 3],
            cross: [[0.0; 3]; 3],
            sum_cov: [[0.0; 3]; 3],
            failures: std::collections::BTreeMap::default(),
            largest_endpoint: 0.0,
            worst_rhat: 0.0,
            smallest_ess: None,
        }
    }
    fn success(
        &mut self,
        values: [f64; 3],
        cov: [[f64; 3]; 3],
        endpoint: f64,
        rhat: f64,
        ess: f64,
    ) {
        self.attempts += 1;
        self.successful += 1;
        self.largest_endpoint = self.largest_endpoint.max(endpoint);
        self.worst_rhat = self.worst_rhat.max(rhat);
        self.smallest_ess = Some(self.smallest_ess.map_or(ess, |prior| prior.min(ess)));
        for i in 0..3 {
            for j in 0..3 {
                self.cross[i][j] += values[i] * values[j];
                self.sum_cov[i][j] += cov[i][j];
            }
            self.sums[i] += values[i];
        }
    }
    fn failure(&mut self, reason: &str) {
        self.attempts += 1;
        // Diagnostic category text is bounded independently of replicate count.
        let category: String = reason.chars().take(512).collect();
        *self.failures.entry(category).or_default() += 1;
        assert!(self.failures.len() <= 4096, "auxiliary failure category bound");
    }
    fn decode(bytes: &[u8], fixture: &str, start: u32) -> Result<Self, String> {
        if bytes.len() > 4 * 1024 * 1024 {
            return Err("auxiliary checkpoint byte bound".into());
        }
        let state: Self = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if state.fixture != fixture
            || state.attempts != start
            || state.successful > start
            || u64::from(state.successful)
                + state.failures.values().map(|v| u64::from(*v)).sum::<u64>()
                != u64::from(start)
            || state.failures.len() > 4096
            || state.failures.keys().any(|k| k.chars().count() > 512)
            || !state
                .sums
                .iter()
                .chain(state.cross.iter().flatten())
                .chain(state.sum_cov.iter().flatten())
                .all(|v| v.is_finite())
            || !state.largest_endpoint.is_finite()
            || !state.worst_rhat.is_finite()
            || state.smallest_ess.is_some_and(|v| !v.is_finite() || v <= 0.0)
            || (state.successful > 0) != state.smallest_ess.is_some()
        {
            return Err("incompatible auxiliary checkpoint fixture, prefix or moments".into());
        }
        Ok(state)
    }
}
fn fixture(coordinate: usize, test: &str, n: usize) -> String {
    let declaration = serde_json::to_vec(&(
        "nested_bayes_aux_v1",
        test,
        n,
        RAW[coordinate],
        coordinate + 1,
        4,
        2048,
        4096,
        5_000_000,
        0.95,
        0.20,
        0.25,
        grid_seed(0x48be_a190 + coordinate as u64 * 0x100_0000),
        antecedent_learn::nested_markov_bayesian::METHOD,
        antecedent_learn::nested_markov_bayesian::RNG,
        calibration::measured_at(),
    ))
    .unwrap();
    blake3::hash(&declaration).to_hex().to_string()
}

#[test]
fn auxiliary_checkpoint_extends_exact_prefix_and_rejects_incompatible_state() {
    fn feed(state: &mut Auxiliary, rep: u32) {
        if rep.is_multiple_of(7) {
            state.failure("synthetic:numerical");
        } else {
            let x = f64::from(rep) / 2048.0;
            state.success(
                [x, 1.0 - x, 1.0 - 2.0 * x],
                [[0.01; 3]; 3],
                x / 10.0,
                1.0 + x / 1000.0,
                1000.0 - x,
            );
        }
    }
    let identity = fixture(0, "synthetic", 4000);
    let mut whole = Auxiliary::empty(identity.clone());
    for rep in 0..2000 {
        feed(&mut whole, rep);
    }
    let mut first = Auxiliary::empty(identity.clone());
    for rep in 0..400 {
        feed(&mut first, rep);
    }
    let bytes = serde_json::to_vec(&first).unwrap();
    let mut restored = Auxiliary::decode(&bytes, &identity, 400).unwrap();
    for rep in 400..2000 {
        feed(&mut restored, rep);
    }
    assert_eq!(whole, restored, "all auxiliary moments and extrema include original400");
    assert!(Auxiliary::decode(&bytes, &fixture(1, "synthetic", 4000), 400).is_err());
    assert!(Auxiliary::decode(&bytes, &fixture(0, "synthetic", 8000), 400).is_err());
    assert!(Auxiliary::decode(&bytes, &identity, 399).is_err());
    let mut inconsistent = first.clone();
    inconsistent.successful += 1;
    assert!(
        Auxiliary::decode(&serde_json::to_vec(&inconsistent).unwrap(), &identity, 400).is_err()
    );
    assert!(Auxiliary::decode(&vec![0; 4 * 1024 * 1024 + 1], &identity, 400).is_err());
}
