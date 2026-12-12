//! The state side of a linear-Gaussian state-space model.
//!
//! `alpha_{t+1} = T alpha_t + c_t + R eps_t`, `eps_t ~ N(0, Q)`, with the initial state
//! `alpha_0 ~ N(a0, P0)`. The state equation is time-invariant; the optional deterministic
//! input `c_t` is indexed by period. The observation side (the loadings, offsets and the
//! diagonal observation variances) lives in the observation design, so the state and
//! observation variances are never one object.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent_core::identity::{CanonicalWriter, SemanticDigest};

use super::dense::{numerical, psd_factor, shape};
use crate::error::ModelError;

const TAG_MODEL: &str = "antecedent.model.statespace.model.v1";

/// Relative tolerance for the symmetry check of a covariance: entries `(i, j)` and `(j, i)`
/// may differ by this fraction of the largest entry.
const SYMMETRY_TOLERANCE: f64 = 1e-10;

fn check_len(name: &str, got: usize, rows: usize, cols: usize) -> Result<(), ModelError> {
    if rows.checked_mul(cols) == Some(got) {
        Ok(())
    } else {
        Err(shape(format!("{name}: expected a {rows}x{cols} row-major matrix, got {got} entries")))
    }
}

fn check_finite(name: &str, data: &[f64]) -> Result<(), ModelError> {
    match data.iter().position(|v| !v.is_finite()) {
        Some(index) => Err(numerical(format!("{name}: entry {index} is not finite"))),
        None => Ok(()),
    }
}

fn not_semidefinite(name: &str, defect: String) -> ModelError {
    ModelError::CovarianceNotPositiveSemidefinite { name: name.to_owned(), defect }
}

fn check_covariance(name: &str, data: &[f64], n: usize) -> Result<(), ModelError> {
    check_len(name, data.len(), n, n)?;
    check_finite(name, data)?;
    let scale = data.iter().fold(0.0_f64, |best, v| best.max(v.abs()));
    for i in 0..n {
        if data[i * n + i] < 0.0 {
            return Err(not_semidefinite(name, format!("diagonal entry {i} is negative")));
        }
        for j in 0..i {
            if (data[i * n + j] - data[j * n + i]).abs() > SYMMETRY_TOLERANCE * scale {
                return Err(not_semidefinite(
                    name,
                    format!("entries ({i}, {j}) and ({j}, {i}) differ"),
                ));
            }
        }
    }
    if psd_factor(data, n).is_none() {
        return Err(not_semidefinite(name, "not positive semidefinite".into()));
    }
    Ok(())
}

/// A validated linear-Gaussian state equation with `n` states and `r` disturbances.
///
/// Matrices are dense, row-major. The state covariance `Q` and the initial covariance `P0`
/// may be singular, including zero.
#[derive(Clone, Debug, PartialEq)]
pub struct StateSpaceModel {
    n: usize,
    r: usize,
    transition: Vec<f64>,
    disturbance_loading: Vec<f64>,
    state_cov: Vec<f64>,
    initial_mean: Vec<f64>,
    initial_cov: Vec<f64>,
    state_input: Vec<Vec<f64>>,
}

impl StateSpaceModel {
    /// Build a model from `T` (`n x n`), `R` (`n x r`), `Q` (`r x r`), the initial mean `a0`
    /// (`n`) and the initial covariance `P0` (`n x n`).
    ///
    /// # Errors
    /// [`ModelError::Shape`] naming the object for a dimension mismatch or `n == 0`;
    /// [`ModelError::CovarianceNotPositiveSemidefinite`] naming the object for an asymmetric,
    /// negative-diagonal or non-semidefinite `Q` or `P0`;
    /// [`ModelError::Numerical`] naming the object for a non-finite entry.
    pub fn new(
        n_states: usize,
        n_shocks: usize,
        transition: Vec<f64>,
        disturbance_loading: Vec<f64>,
        state_cov: Vec<f64>,
        initial_mean: Vec<f64>,
        initial_cov: Vec<f64>,
    ) -> Result<Self, ModelError> {
        if n_states == 0 {
            return Err(shape("state-space model: the state dimension is zero".into()));
        }
        check_len("transition matrix T", transition.len(), n_states, n_states)?;
        check_finite("transition matrix T", &transition)?;
        check_len("disturbance loading R", disturbance_loading.len(), n_states, n_shocks)?;
        check_finite("disturbance loading R", &disturbance_loading)?;
        check_covariance("state covariance Q", &state_cov, n_shocks)?;
        check_len("initial mean a0", initial_mean.len(), n_states, 1)?;
        check_finite("initial mean a0", &initial_mean)?;
        check_covariance("initial covariance P0", &initial_cov, n_states)?;
        Ok(Self {
            n: n_states,
            r: n_shocks,
            transition,
            disturbance_loading,
            state_cov,
            initial_mean,
            initial_cov,
            state_input: Vec::new(),
        })
    }

    /// Attach the deterministic state input: row `t` (length `n`) is added in the transition
    /// from period `t` to `t + 1`. Periods beyond the rows supplied have zero input.
    ///
    /// # Errors
    /// [`ModelError::Shape`] when a row is not of length `n`; [`ModelError::Numerical`] for a
    /// non-finite entry.
    pub fn with_state_input(mut self, rows: Vec<Vec<f64>>) -> Result<Self, ModelError> {
        for (t, row) in rows.iter().enumerate() {
            if row.len() != self.n {
                return Err(shape(format!(
                    "state input c_{t}: expected {} entries, got {}",
                    self.n,
                    row.len()
                )));
            }
            check_finite(&format!("state input c_{t}"), row)?;
        }
        self.state_input = rows;
        Ok(self)
    }

    /// Number of states `n`.
    #[must_use]
    pub fn state_dim(&self) -> usize {
        self.n
    }

    /// Number of state disturbances `r`.
    #[must_use]
    pub fn shock_dim(&self) -> usize {
        self.r
    }

    /// `T`, `n x n` row-major.
    #[must_use]
    pub fn transition(&self) -> &[f64] {
        &self.transition
    }

    /// `R`, `n x r` row-major.
    #[must_use]
    pub fn disturbance_loading(&self) -> &[f64] {
        &self.disturbance_loading
    }

    /// `Q`, `r x r` row-major.
    #[must_use]
    pub fn state_cov(&self) -> &[f64] {
        &self.state_cov
    }

    /// The initial mean `a0`.
    #[must_use]
    pub fn initial_mean(&self) -> &[f64] {
        &self.initial_mean
    }

    /// The initial covariance `P0`, `n x n` row-major.
    #[must_use]
    pub fn initial_cov(&self) -> &[f64] {
        &self.initial_cov
    }

    /// The deterministic input `c_t` of period `t`, or `None` when none was supplied.
    #[must_use]
    pub fn state_input_at(&self, t: usize) -> Option<&[f64]> {
        self.state_input.get(t).map(Vec::as_slice)
    }

    /// The identity of the state equation: its dimensions, every matrix, the initial law and
    /// the deterministic input by period. Two models with equal identity are the same law of
    /// the state path.
    #[must_use]
    pub fn identity(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new(TAG_MODEL);
        writer
            .word(self.n as u64)
            .word(self.r as u64)
            .reals(&self.transition)
            .reals(&self.disturbance_loading)
            .reals(&self.state_cov)
            .reals(&self.initial_mean)
            .reals(&self.initial_cov)
            .word(self.state_input.len() as u64);
        for row in &self.state_input {
            writer.reals(row);
        }
        SemanticDigest::from_bytes(writer.finish())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_model() -> Result<StateSpaceModel, ModelError> {
        StateSpaceModel::new(1, 1, vec![0.5], vec![1.0], vec![1.0], vec![0.0], vec![1.0])
    }

    fn refusal_names(result: Result<StateSpaceModel, ModelError>, object: &str) {
        match result {
            Err(ModelError::Shape { message } | ModelError::Numerical { message }) => {
                assert!(message.contains(object), "{message} does not name {object}");
            }
            Err(ModelError::CovarianceNotPositiveSemidefinite { name, .. }) => {
                assert!(name.contains(object), "{name} does not name {object}");
            }
            other => panic!("expected a refusal naming {object}, got {other:?}"),
        }
    }

    #[test]
    fn validation_refusals_name_the_offending_object() {
        assert!(ok_model().is_ok());
        refusal_names(
            StateSpaceModel::new(
                2,
                1,
                vec![1.0; 3],
                vec![1.0; 2],
                vec![1.0],
                vec![0.0; 2],
                vec![1.0, 0.0, 0.0, 1.0],
            ),
            "transition matrix T",
        );
        refusal_names(
            StateSpaceModel::new(1, 1, vec![f64::NAN], vec![1.0], vec![1.0], vec![0.0], vec![1.0]),
            "transition matrix T",
        );
        refusal_names(
            StateSpaceModel::new(1, 1, vec![1.0], vec![1.0], vec![-1.0], vec![0.0], vec![1.0]),
            "state covariance Q",
        );
        refusal_names(
            StateSpaceModel::new(
                2,
                2,
                vec![1.0, 0.0, 0.0, 1.0],
                vec![1.0, 0.0, 0.0, 1.0],
                vec![1.0, 2.0, 0.0, 1.0],
                vec![0.0; 2],
                vec![1.0, 0.0, 0.0, 1.0],
            ),
            "state covariance Q",
        );
        refusal_names(
            StateSpaceModel::new(
                2,
                1,
                vec![1.0, 0.0, 0.0, 1.0],
                vec![1.0, 0.0],
                vec![1.0],
                vec![0.0; 2],
                vec![1.0, 0.5, 0.0, 1.0],
            ),
            "initial covariance P0",
        );
        refusal_names(
            StateSpaceModel::new(
                2,
                1,
                vec![1.0, 0.0, 0.0, 1.0],
                vec![1.0, 0.0],
                vec![1.0],
                vec![0.0; 2],
                vec![1.0, 2.0, 2.0, 1.0],
            ),
            "initial covariance P0",
        );
        refusal_names(
            StateSpaceModel::new(
                1,
                1,
                vec![1.0],
                vec![1.0],
                vec![1.0],
                vec![f64::INFINITY],
                vec![1.0],
            ),
            "initial mean a0",
        );
        assert!(ok_model().and_then(|m| m.with_state_input(vec![vec![1.0, 2.0]])).is_err());
    }

    #[test]
    fn zero_and_singular_covariances_are_accepted() {
        let model = StateSpaceModel::new(
            2,
            2,
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0, 1.0],
            vec![1.0, 0.0, 0.0, 0.0],
            vec![0.0; 2],
            vec![0.0; 4],
        );
        assert!(model.is_ok());
    }
}
