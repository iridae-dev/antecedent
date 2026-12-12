//! Linear-Gaussian state-space models with declared observation operators.
//!
//! A multivariate kernel for mixed-frequency nowcasting and temporal counterfactuals:
//!
//! `alpha_{t+1} = T alpha_t + c_t + R eps_t`, `eps_t ~ N(0, Q)`;
//! `y_t = Z_t alpha_t + d_t + eta_t`, `eta_t ~ N(0, H)` with `H` diagonal;
//! `alpha_0 ~ N(a0, P0)`.
//!
//! State and observation variances are separate objects: [`StateSpaceModel`] owns the state
//! side, [`ObservationDesign`] the observation side (built from explicit rows or from an
//! [`crate::aggregate::AggregateOperator`] over a latent process), [`Observations`] the data.
//!
//! * [`filter()`]: the sequential filter, innovations and the log-likelihood.
//! * [`smooth()`]: state and disturbance smoothing, lag-one covariances, checkpointed storage.
//! * [`simulation_smoother()`]: joint posterior draws of states and disturbances.
//! * [`replay()`]: abduction-action-prediction from one [`DisturbanceSet`] under an [`Overlay`].
//! * [`predictive_law()`]: the joint law of aggregate-operator rows over the latent series,
//!   including a nowcast of a window that extends past the last observation, as a result law
//!   with a declaration built from the model, the design and the data.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

#![allow(
    clippy::too_many_arguments,
    reason = "kernels take the system, the data, the options and the output buffers explicitly"
)]

mod budget;
mod dense;
mod design;
mod filter;
mod forecast;
mod model;
mod replay;
mod simulate;
mod smoother;
mod system;
#[cfg(test)]
mod tests;

pub use design::{LatentLoading, ObservationDesign, ObservationRowSpec, Observations};
pub use filter::{
    FilterOptions, FilterOutput, Innovation, ScalarConflict, ZERO_INFORMATION_TOLERANCE, filter,
};
pub use forecast::{PredictiveLaw, PredictiveScope, predictive_law};
pub use model::StateSpaceModel;
pub use replay::{DisturbanceSet, Overlay, ReplayOutput, replay};
pub use simulate::simulation_smoother;
pub use smoother::{SmootherOptions, SmootherOutput, smooth};
