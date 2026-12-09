//! Measured posterior interval of a conditional probability computed from tables fitted
//! to counts.
//!
//! A declared model's posterior probability is exact and has no sampling distribution.
//! A model whose conditionals were estimated from a sample does. This route retains the
//! per-parent-configuration counts and the row count `n`, places an independent
//! Dirichlet posterior over every fitted conditional, and reports the equal-tailed
//! posterior quantiles of `P(target = level | evidence)` by Monte Carlo over joint table
//! draws and exact enumeration. A consumer replays the draws from the retained counts,
//! prior, seed and level and recomputes the interval bit for bit; the reported scalar
//! must resolve to a currently attesting coverage record. Declared nodes (a measured
//! signal with known error rates) are fixed, not redrawn.
//!
//! Any draw count from the supported minimum ([`MEASURED_DRAWS`]) up to the bound is
//! accepted, and the actual draws and seed are part of the replay identity. The
//! endpoints are quantiles of a finite Monte Carlo sample, so the route reports their
//! Monte Carlo standard errors and refuses an interval whose larger error exceeds
//! [`MAX_ENDPOINT_MCSE_FRACTION`] of its width: the draws have not converged enough
//! for the endpoints to mean what they say.
// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{
    MeasuredExpectation, MeasuredInference, ScalarExecution, authorize, compare_replay, decode,
};
use super::{invalid, refused};
use crate::IoError;
use antecedent_core::IdentityDomain;
use antecedent_estimate::count_fitted_posterior::{
    CountFittedModel, CountNode, FUNCTIONAL_ID, INTERVAL_METHOD, MAX_DRAWS, NodeTable,
    PosteriorInterval, PosteriorQuery, calibration_basis,
};
use serde::{Deserialize, Serialize};

/// Route name the measured envelope is consumed under.
pub const ROUTE: &str = "count_fitted_interval";
/// The only prior concentration that was measured.
pub const MEASURED_PRIOR_ALPHA: f64 = 1.0;
/// The supported minimum (and default) Monte Carlo draw count. Larger counts are
/// accepted; each measured draw class
/// ([`MEASURED_DRAW_CLASSES`](antecedent_estimate::count_fitted_posterior::MEASURED_DRAW_CLASSES))
/// has its own coverage record.
pub const MEASURED_DRAWS: u32 = 2000;
/// Largest accepted ratio of an endpoint's Monte Carlo standard error to the interval
/// width; one rule shared with every posterior-draw route.
pub use antecedent_estimate::count_fitted_posterior::MAX_ENDPOINT_MCSE_FRACTION;

fn protocol(message: &str) -> IoError {
    invalid(antecedent_core::reason_details::measured_interval::INVALID_SOURCE, message)
}

#[allow(clippy::needless_pass_by_value, reason = "used as an owned map_err callback")]
fn estimation_error(error: antecedent_estimate::EstimationError) -> IoError {
    if error.reason_code() == Some(antecedent_core::reason_code!("transport_budget_cancel")) {
        IoError::Refused {
            code: antecedent_core::reason_code!("transport_budget_cancel"),
            message: error.to_string(),
        }
    } else {
        invalid(
            antecedent_core::reason_details::measured_inference::INVALID_REPORT,
            &error.to_string(),
        )
    }
}

/// One node of the retained model.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountFittedNodeWire {
    /// Variable name.
    pub name: String,
    /// Level names, in table column order.
    pub levels: Vec<String>,
    /// Parent node indices (each earlier than this node).
    pub parents: Vec<u32>,
    /// Counts per parent configuration (first parent slowest), for a fitted node.
    pub counts: Option<Vec<u64>>,
    /// Declared conditional probabilities as IEEE bit patterns, for a declared node.
    pub declared_bits: Option<Vec<u64>>,
}

/// The retained source of a count-fitted interval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountFittedIntervalArtifactWire {
    /// Format version.
    pub version: u32,
    /// Nodes in topological order.
    pub nodes: Vec<CountFittedNodeWire>,
    /// Rows the counts were fitted from.
    pub rows: u64,
    /// Target variable name.
    pub target: String,
    /// Target level name.
    pub target_level: String,
    /// Observed `(variable, level)` evidence.
    pub evidence: Vec<(String, String)>,
    /// Nominal credible mass bits.
    pub level_bits: u64,
    /// Dirichlet prior concentration bits.
    pub prior_alpha_bits: u64,
    /// Monte Carlo draws.
    pub draws: u32,
    /// Monte Carlo seed.
    pub seed: u64,
}

struct Resolved {
    model: CountFittedModel,
    query: PosteriorQuery,
    level: f64,
    prior_alpha: f64,
}

impl CountFittedIntervalArtifactWire {
    fn resolve(&self) -> Result<Resolved, IoError> {
        if self.version != 1 || self.nodes.is_empty() {
            return Err(invalid(
                antecedent_core::reason_details::measured_inference::ARTIFACT_MISMATCH,
                "count-fitted source is not a version 1 model with at least one node",
            ));
        }
        let mut nodes = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let table = match (&node.counts, &node.declared_bits) {
                (Some(counts), None) => NodeTable::Counts(counts.clone()),
                (None, Some(bits)) => {
                    NodeTable::Declared(bits.iter().map(|b| f64::from_bits(*b)).collect())
                }
                _ => {
                    return Err(invalid(
                        antecedent_core::reason_details::measured_inference::ARTIFACT_MISMATCH,
                        "a node carries both or neither of counts and a declared table",
                    ));
                }
            };
            nodes.push(CountNode {
                cardinality: node.levels.len(),
                parents: node.parents.iter().map(|p| *p as usize).collect(),
                table,
            });
        }
        // Complete rows: every fitted node was counted from exactly `rows` observations.
        for node in &nodes {
            if let NodeTable::Counts(counts) = &node.table
                && counts.iter().try_fold(0u64, |n, k| n.checked_add(*k)) != Some(self.rows)
            {
                return Err(protocol(
                    "every fitted node must be counted from the same complete rows",
                ));
            }
        }
        let model = CountFittedModel::new(nodes, self.rows).map_err(estimation_error)?;
        let find = |name: &str, level: &str| -> Result<(usize, usize), IoError> {
            let node = self.nodes.iter().position(|n| n.name == name).ok_or_else(|| {
                refused(
                    antecedent_core::reason_code!("unknown_variable"),
                    antecedent_core::reason_details::observation_query::UNKNOWN_VARIABLE,
                    name,
                )
            })?;
            let l = self.nodes[node].levels.iter().position(|l| l == level).ok_or_else(|| {
                invalid(antecedent_core::reason_details::observation_query::UNKNOWN_LEVEL, level)
            })?;
            Ok((node, l))
        };
        let (target, level_index) = find(&self.target, &self.target_level)?;
        let evidence =
            self.evidence.iter().map(|(n, l)| find(n, l)).collect::<Result<Vec<_>, IoError>>()?;
        Ok(Resolved {
            model,
            query: PosteriorQuery { target, level: level_index, evidence },
            level: f64::from_bits(self.level_bits),
            prior_alpha: f64::from_bits(self.prior_alpha_bits),
        })
    }

    /// The conditional probability under the posterior-mean tables (counts plus the prior).
    ///
    /// # Errors
    /// A malformed source, an unknown variable or level, or evidence of probability zero.
    pub fn point(&self) -> Result<f64, IoError> {
        let resolved = self.resolve()?;
        resolved.model.point(&resolved.query, resolved.prior_alpha).map_err(|e| {
            invalid(
                antecedent_core::reason_details::measured_inference::INVALID_REPORT,
                &e.to_string(),
            )
        })
    }

    /// Serialize a retained count-fitted source.
    ///
    /// # Errors
    /// Encoding failure.
    pub fn encode(&self) -> Result<Vec<u8>, IoError> {
        crate::to_cbor(self)
    }

    /// The draw count lies in the computable range. A count below [`MEASURED_DRAWS`] is computed
    /// and reported; its calibration is `outside_measured_scope`, and the Monte Carlo error rule
    /// refuses an interval whose endpoints have not converged.
    ///
    /// # Errors
    /// No draws, or a count above the estimator's draw bound.
    pub fn check_draws(&self) -> Result<(), IoError> {
        if self.draws == 0 || self.draws as usize > MAX_DRAWS {
            return Err(protocol(&format!(
                "posterior draws must lie in 1..={MAX_DRAWS}, got {}",
                self.draws
            )));
        }
        Ok(())
    }

    /// Identity of the premises the interval is conditional on: the model, the question,
    /// the level and prior, and the actual draw count and seed.
    fn premises_identity(&self) -> Result<String, IoError> {
        crate::digest_hex(
            IdentityDomain::Claim,
            &(
                "count_fitted_premises_v1",
                self.nodes
                    .iter()
                    .map(|n| (&n.name, &n.levels, &n.parents, &n.declared_bits))
                    .collect::<Vec<_>>(),
                &self.target,
                &self.target_level,
                &self.evidence,
                self.level_bits,
                self.prior_alpha_bits,
                self.draws,
                self.seed,
            ),
        )
    }

    /// Replay the posterior draws from the retained counts, check the measured protocol
    /// and the Monte Carlo error of the endpoints against `mcse_tolerance`.
    fn replay(&self, mcse_tolerance: f64) -> Result<PosteriorInterval, IoError> {
        let resolved = self.resolve()?;
        self.check_draws()?;
        let interval = resolved
            .model
            .posterior_interval(
                &resolved.query,
                resolved.level,
                resolved.prior_alpha,
                self.draws,
                self.seed,
            )
            .map_err(estimation_error)?;
        let fraction = interval.mcse_width_fraction();
        if fraction.is_nan() || fraction > mcse_tolerance {
            return Err(refused(
                antecedent_core::reason_code!("posterior_draws_not_converged"),
                antecedent_core::reason_details::measured_interval::DRAWS_NOT_CONVERGED,
                &format!(
                    "the Monte Carlo standard error of an interval endpoint ({:.3e} lower, \
                     {:.3e} upper) is {fraction:.3} of the interval width, above the \
                     {mcse_tolerance} tolerance; use more posterior draws",
                    interval.lower_mcse, interval.upper_mcse
                ),
            ));
        }
        Ok(interval)
    }

    /// Replay the posterior draws from the retained counts and bind the interval to the
    /// current calibration evidence.
    ///
    /// # Errors
    /// A non-canonical or malformed source, a draw count of zero or above the bound,
    /// incomplete rows, endpoints whose Monte Carlo error exceeds
    /// [`MAX_ENDPOINT_MCSE_FRACTION`] of the width, or evidence of probability zero. A prior or
    /// draw count no record measured still reports its interval, annotated by calibration.
    #[deprecated(
        since = "3.1.0",
        note = "use the compiled CountFittedInterval route, which runs this kernel function with the same inputs"
    )]
    pub fn measure(bytes: &[u8]) -> Result<MeasuredInference, IoError> {
        Self::measure_kernel(bytes)
    }

    #[doc(hidden)]
    pub fn measure_kernel(bytes: &[u8]) -> Result<MeasuredInference, IoError> {
        let wire: Self = crate::from_cbor(bytes)?;
        if crate::to_cbor(&wire)? != bytes {
            return Err(invalid(
                antecedent_core::reason_details::measured_inference::ARTIFACT_MISMATCH,
                "count-fitted source is not canonical",
            ));
        }
        let interval = wire.replay(MAX_ENDPOINT_MCSE_FRACTION)?;
        let premises = wire.premises_identity()?;
        let data = crate::digest_hex(
            IdentityDomain::Claim,
            &(wire.rows, wire.nodes.iter().map(|n| &n.counts).collect::<Vec<_>>()),
        )?;
        let scope = serde_json::json!({
            "validation_design": "confounded_common_cause_finite_tables_counts_fitted_with_and_without_declared_signal",
            "evidence_interpretation": "finite validation grid for count-fitted binary tables of a confounded three-variable model with an optional declared measured signal; sparse parent configurations and rare conditioning events are named boundaries",
            "declared_model_assumptions": [
                "independent complete rows",
                "model structure (parents) correct",
                "declared nodes (known signal error rates) exact"
            ],
            "interval_method": INTERVAL_METHOD,
            "posterior": "dirichlet_uniform_prior_per_parent_configuration",
            "rows": wire.rows,
            "draws": wire.draws,
            "seed": wire.seed,
            "endpoint_mcse": {
                "lower": interval.lower_mcse,
                "upper": interval.upper_mcse,
                "width_fraction": interval.mcse_width_fraction(),
                "tolerance": MAX_ENDPOINT_MCSE_FRACTION,
            },
            "level": interval.level,
            "target": wire.target,
            "target_level": wire.target_level,
            "evidence": wire.evidence,
            "reported_scalar": FUNCTIONAL_ID,
        });
        authorize(
            "count_fitted_interval",
            bytes.to_vec(),
            &premises,
            &data,
            scope,
            vec![ScalarExecution {
                name: FUNCTIONAL_ID.into(),
                point: interval.point,
                interval: (interval.lower, interval.upper),
                basis: {
                    let mut basis =
                        calibration_basis(interval.rows, interval.level, interval.draws);
                    if f64::from_bits(wire.prior_alpha_bits).to_bits()
                        != MEASURED_PRIOR_ALPHA.to_bits()
                    {
                        // Another prior is another posterior: no record measured it.
                        basis.posterior = "dirichlet.prior_not_measured".into();
                    }
                    basis
                },
            }],
        )
    }

    /// Consume a measured envelope by replaying its source and comparing the report.
    ///
    /// # Errors
    /// Any source, expected identity, protocol, evidence or scalar mismatch.
    pub fn consume_measured(
        bytes: &[u8],
        expected: &MeasuredExpectation,
    ) -> Result<MeasuredInference, IoError> {
        let wire = decode(bytes, expected)?;
        let measured = Self::measure_kernel(&wire.source)?;
        compare_replay(&wire, &measured)?;
        Ok(measured)
    }

    /// [`Self::consume_measured`], admitting only the artifact the consumer retained: the bytes
    /// bind to `retained` ([`antecedent_io_core::bind_retained_artifact`]) before they are read.
    ///
    /// # Errors
    ///
    /// As [`Self::consume_measured`], and `external_binding_mismatch` when the bytes are not the
    /// retained artifact.
    pub fn consume_measured_expecting(
        bytes: &[u8],
        expected: &MeasuredExpectation,
        retained: &antecedent_io_core::RetainedArtifactIdentity,
    ) -> Result<MeasuredInference, IoError> {
        antecedent_io_core::load_expecting(bytes, retained, |bytes| {
            Self::consume_measured(bytes, expected)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn levels() -> Vec<String> {
        vec!["0".into(), "1".into()]
    }

    /// `Z -> Y`, 100 rows: Z = 1 in 40 rows, and Y = 1 in 30 of those; Y = 1 in 12 of the
    /// 60 rows with Z = 0.
    fn wire(draws: u32) -> CountFittedIntervalArtifactWire {
        CountFittedIntervalArtifactWire {
            version: 1,
            nodes: vec![
                CountFittedNodeWire {
                    name: "Z".into(),
                    levels: levels(),
                    parents: vec![],
                    counts: Some(vec![60, 40]),
                    declared_bits: None,
                },
                CountFittedNodeWire {
                    name: "Y".into(),
                    levels: levels(),
                    parents: vec![0],
                    counts: Some(vec![48, 12, 10, 30]),
                    declared_bits: None,
                },
            ],
            rows: 100,
            target: "Y".into(),
            target_level: "1".into(),
            evidence: vec![("Z".into(), "1".into())],
            level_bits: 0.95_f64.to_bits(),
            prior_alpha_bits: MEASURED_PRIOR_ALPHA.to_bits(),
            draws,
            seed: 7,
        }
    }

    fn detail(error: &IoError) -> String {
        let IoError::Refused { message, .. } = error else { panic!("not a refusal: {error:?}") };
        message.clone()
    }

    #[test]
    fn malformed_parent_lists_and_excessive_replay_work_are_refused() {
        let mut malformed = wire(MEASURED_DRAWS);
        malformed.nodes[1].parents = vec![0; usize::BITS as usize];
        malformed.nodes[1].counts = None;
        malformed.nodes[1].declared_bits = Some(vec![]);
        let error = malformed.resolve().err().expect("duplicate parents refused");
        assert!(error.to_string().contains("duplicate parent"));

        let mut excessive = wire(MEASURED_DRAWS);
        excessive.nodes = (0..20)
            .map(|i| CountFittedNodeWire {
                name: format!("n{i}"),
                levels: levels(),
                parents: vec![],
                counts: Some(vec![50, 50]),
                declared_bits: None,
            })
            .collect();
        excessive.target = "n0".into();
        excessive.evidence.clear();
        let error = excessive.replay(1.0).unwrap_err();
        assert!(matches!(error, IoError::Refused { code: "transport_budget_cancel", .. }));
        assert!(error.to_string().contains("enumeration-work limit"));
    }

    #[test]
    fn every_draw_count_from_the_supported_minimum_replays() {
        let mut fractions = Vec::new();
        for draws in [2000, 3000, 4000, 8000] {
            let interval = wire(draws).replay(MAX_ENDPOINT_MCSE_FRACTION).expect("replays");
            assert_eq!(interval.draws, draws);
            assert!(interval.lower < interval.point && interval.point < interval.upper);
            assert!(interval.lower_mcse > 0.0 && interval.upper_mcse > 0.0);
            fractions.push(interval.mcse_width_fraction());
        }
        // Four times the draws halves the error; the order-statistic estimate is noisy
        // enough that only the ends of the range are compared.
        assert!(fractions[3] < fractions[0], "{fractions:?}");
        // The retained draws and seed are the replay: the same source reproduces the
        // interval bit for bit, and a different draw count or seed is another source.
        let (a, b) = (wire(3000), wire(3000));
        let (first, second) = (a.replay(1.0).unwrap(), b.replay(1.0).unwrap());
        assert_eq!(first.lower.to_bits(), second.lower.to_bits());
        assert_eq!(first.upper.to_bits(), second.upper.to_bits());
        assert_ne!(a.encode().unwrap(), wire(4000).encode().unwrap());
        let reseeded = CountFittedIntervalArtifactWire { seed: 8, ..wire(3000) };
        assert_ne!(a.encode().unwrap(), reseeded.encode().unwrap());
    }

    #[test]
    fn zero_draws_or_draws_above_the_bound_are_refused() {
        for draws in [0, u32::try_from(MAX_DRAWS).unwrap() + 1] {
            let error = wire(draws).replay(MAX_ENDPOINT_MCSE_FRACTION).unwrap_err();
            let message = detail(&error);
            assert!(message.contains("invalid_source"), "{draws}: {message}");
            assert!(message.contains(&format!("got {draws}")), "{message}");
        }
        assert!(wire(u32::try_from(MAX_DRAWS).unwrap()).replay(1.0).is_ok());
    }

    #[test]
    fn a_non_measured_prior_is_computed_and_replays() {
        let other =
            CountFittedIntervalArtifactWire { prior_alpha_bits: 0.5_f64.to_bits(), ..wire(2000) };
        let interval = other.replay(1.0).expect("another prior is computed");
        assert!(interval.lower < interval.upper);
    }

    #[test]
    fn endpoints_whose_monte_carlo_error_exceeds_the_tolerance_are_refused() {
        let source = wire(2000);
        let fraction = source.replay(1.0).unwrap().mcse_width_fraction();
        assert!(fraction > 0.0 && fraction < MAX_ENDPOINT_MCSE_FRACTION, "{fraction}");
        // The same draws pass at a tolerance just above their error and are refused
        // just below it, naming the error, the fraction and the tolerance.
        assert!(source.replay(fraction * 1.001).is_ok());
        let message = detail(&source.replay(fraction * 0.999).unwrap_err());
        assert!(
            message
                .contains(antecedent_core::reason_details::measured_interval::DRAWS_NOT_CONVERGED),
            "{message}"
        );
        assert!(message.contains("more posterior draws"), "{message}");
    }

    #[test]
    fn a_draw_count_below_the_supported_minimum_is_refused_naming_it() {
        assert_eq!(MEASURED_DRAWS, 2000);
        assert!(wire(0).check_draws().is_err() && wire(200).check_draws().is_ok());
        assert!(wire(MEASURED_DRAWS).replay(1.0).is_ok());
        assert!(wire(1999).replay(1.0).is_ok());
    }

    #[test]
    fn three_thousand_draws_that_have_not_converged_are_refused_naming_the_diagnostic() {
        let source = wire(3000);
        let interval = source.replay(1.0).expect("replays at any tolerance");
        let fraction = interval.mcse_width_fraction();
        assert!(fraction > 0.0 && fraction < MAX_ENDPOINT_MCSE_FRACTION, "{fraction}");
        // Forcing the endpoint error above the tolerance (a tolerance just under the
        // error these draws have, as draws that mix poorly would leave) is refused with
        // the diagnostic, both endpoint errors and the tolerance named.
        let message = detail(&source.replay(fraction * 0.5).unwrap_err());
        assert!(
            message
                .contains(antecedent_core::reason_details::measured_interval::DRAWS_NOT_CONVERGED),
            "{message}"
        );
        assert!(message.contains("Monte Carlo standard error"), "{message}");
        assert!(message.contains(&format!("{:.3e} lower", interval.lower_mcse)), "{message}");
        assert!(message.contains(&format!("{:.3e} upper", interval.upper_mcse)), "{message}");
        assert!(message.contains(&format!("{} tolerance", fraction * 0.5)), "{message}");
    }

    #[test]
    fn a_draw_count_below_the_supported_minimum_is_computed_not_refused() {
        assert!(wire(0).check_draws().is_err() && wire(200).check_draws().is_ok());
        assert!(wire(MEASURED_DRAWS).replay(1.0).is_ok());
        assert!(wire(1999).replay(1.0).is_ok());
    }

    #[test]
    fn draws_whose_monte_carlo_error_exceeds_the_tolerance_are_refused_naming_it() {
        // (draws, tolerance factor below the draws' own error): the same draws pass at a
        // tolerance just above their error and are refused below it.
        for (draws, factor) in [(2000, 0.999), (3000, 0.5)] {
            let source = wire(draws);
            let interval = source.replay(1.0).expect("replays at any tolerance");
            let fraction = interval.mcse_width_fraction();
            assert!(
                fraction > 0.0 && fraction < MAX_ENDPOINT_MCSE_FRACTION,
                "{draws} draws: {fraction}"
            );
            assert!(source.replay(fraction * 1.001).is_ok(), "{draws} draws pass above");
            let message = detail(&source.replay(fraction * factor).unwrap_err());
            assert!(
                message.contains(
                    antecedent_core::reason_details::measured_interval::DRAWS_NOT_CONVERGED
                ),
                "{draws} draws: {message}"
            );
            assert!(message.contains("more posterior draws"), "{draws} draws: {message}");
            assert!(message.contains("Monte Carlo standard error"), "{draws} draws: {message}");
            assert!(
                message.contains(&format!("{:.3e} lower", interval.lower_mcse)),
                "{draws} draws: {message}"
            );
            assert!(
                message.contains(&format!("{:.3e} upper", interval.upper_mcse)),
                "{draws} draws: {message}"
            );
            assert!(
                message.contains(&format!("{} tolerance", fraction * factor)),
                "{draws} draws: {message}"
            );
        }
    }

    #[test]
    fn draws_and_seed_are_in_the_replay_identity_and_replay_reproduces_the_draws() {
        let source = wire(3000);
        let identity = source.premises_identity().unwrap();
        assert_eq!(identity, wire(3000).premises_identity().unwrap());
        // Changing the draw count or the seed changes the identity and the retained bytes.
        let other_draws = wire(4000);
        let other_seed = CountFittedIntervalArtifactWire { seed: 8, ..wire(3000) };
        for other in [&other_draws, &other_seed] {
            assert_ne!(other.premises_identity().unwrap(), identity);
            assert_ne!(other.encode().unwrap(), source.encode().unwrap());
        }
        // Replaying the retained source reproduces the actual draws, bit for bit, from the
        // bytes alone.
        let decoded: CountFittedIntervalArtifactWire =
            crate::from_cbor(&source.encode().unwrap()).unwrap();
        assert_eq!(decoded, source);
        let (first, again) = (source.replay(1.0).unwrap(), decoded.replay(1.0).unwrap());
        assert_eq!(first.draws, 3000);
        for (a, b) in [
            (first.lower, again.lower),
            (first.upper, again.upper),
            (first.lower_mcse, again.lower_mcse),
            (first.upper_mcse, again.upper_mcse),
        ] {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        // A different seed draws different tables: the interval is not the same one.
        let moved = other_seed.replay(1.0).unwrap();
        assert_ne!(moved.lower.to_bits(), first.lower.to_bits());
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;

    #[test]
    fn count_fitted_interval_expecting_binds_the_retained_bytes() {
        use crate::retained_test_support as support;
        support::assert_binds(
            CountFittedIntervalArtifactWire::consume_measured(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
            ),
            CountFittedIntervalArtifactWire::consume_measured_expecting(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                &support::matching(),
            ),
            CountFittedIntervalArtifactWire::consume_measured_expecting(
                support::BYTES,
                &crate::retained_test_support::measured_expectation(),
                &support::other(),
            ),
        );
    }
}
