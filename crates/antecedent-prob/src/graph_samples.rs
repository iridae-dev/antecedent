//! Weighted graph samples for effect envelopes.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_core::CausalRng;

use crate::error::ProbError;

/// One graph sample's identification flag (does not invent identification).
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GraphIdentFlag {
    /// Nonparametrically identified under this graph.
    Identified,
    /// Not identified under this graph.
    Unidentified,
}

/// Result of an Interactive stratified graph subsample.
#[derive(Clone, Debug)]
pub struct GraphEnvelopeSubsample {
    /// Ensemble used for the mixture (excluded identified atoms flagged
    /// Unidentified so the mixture skips them; their mass is
    /// [`Self::leftover_identified_mass`], not unidentified mass).
    pub graphs: WeightedGraphSamples,
    /// Absolute weight of identified graphs reclassified as Unidentified for UI.
    pub leftover_identified_mass: f64,
    /// True when the ensemble was truncated below the full identified set.
    pub approximate: bool,
}

/// Columnar ensemble of weighted graphs.
///
/// Weights are stored as a flat `f64` array (normalized or not). Edge / orientation
/// marginals are optional flat arrays — never one boxed graph object per sample
/// for hot-path aggregation.
#[derive(Clone, Debug, PartialEq)]
pub struct WeightedGraphSamples {
    /// Number of graph samples.
    pub n_samples: usize,
    /// Per-sample weight (length `n_samples`).
    pub weights: Arc<[f64]>,
    /// Per-sample identification flag.
    pub identified: Arc<[GraphIdentFlag]>,
    /// Optional opaque graph keys (e.g. hash / index into an external store).
    pub graph_keys: Arc<[u64]>,
    /// Optional edge-marginal probabilities (caller-defined packing).
    pub edge_marginals: Option<Arc<[f64]>>,
    /// Optional orientation-marginal probabilities.
    pub orientation_marginals: Option<Arc<[f64]>>,
}

impl WeightedGraphSamples {
    /// Construct from parallel arrays.
    ///
    /// # Errors
    ///
    /// Length mismatch, empty ensemble, invalid weights, or non-positive/nonfinite total mass.
    pub fn new(
        weights: impl Into<Arc<[f64]>>,
        identified: impl Into<Arc<[GraphIdentFlag]>>,
        graph_keys: impl Into<Arc<[u64]>>,
    ) -> Result<Self, ProbError> {
        let weights = weights.into();
        let identified = identified.into();
        let graph_keys = graph_keys.into();
        let n = weights.len();
        if n == 0 {
            return Err(ProbError::Shape { message: "empty graph ensemble" });
        }
        if identified.len() != n || graph_keys.len() != n {
            return Err(ProbError::Shape { message: "weights/identified/keys length mismatch" });
        }
        validate_weights(&weights)?;
        Ok(Self {
            n_samples: n,
            weights,
            identified,
            graph_keys,
            edge_marginals: None,
            orientation_marginals: None,
        })
    }

    /// Total weight mass.
    #[must_use]
    pub fn total_weight(&self) -> f64 {
        antecedent_stats::result_law::canonical_weight_sum(self.weights.iter().copied())
    }

    /// Weight mass on unidentified graphs; `+0.0` when there are none.
    ///
    /// Added in ascending order from `+0.0`, so neither the listing order of the graphs nor an
    /// empty set (whose `Iterator::sum` is `-0.0`) reaches the value.
    #[must_use]
    pub fn unidentified_mass(&self) -> f64 {
        self.mass_where(GraphIdentFlag::Unidentified)
    }

    fn mass_where(&self, flag: GraphIdentFlag) -> f64 {
        antecedent_stats::result_law::canonical_weight_sum(
            self.weights
                .iter()
                .zip(self.identified.iter())
                .filter(|(_, f)| **f == flag)
                .map(|(w, _)| *w),
        )
    }

    /// Weight mass on identified graphs; `+0.0` when there are none.
    #[must_use]
    pub fn identified_mass(&self) -> f64 {
        self.mass_where(GraphIdentFlag::Identified)
    }

    /// Return a copy with weights normalized to sum to 1 (if total > 0).
    ///
    /// # Errors
    ///
    /// Invalid weights, a non-positive total, or inconsistent public array lengths.
    pub fn normalized(&self) -> Result<Self, ProbError> {
        if self.n_samples != self.weights.len() {
            return Err(ProbError::Shape { message: "sample count/weights length mismatch" });
        }
        // Fields are public, so revalidate parallel-array shape as well as weights.
        Self::new(
            Arc::clone(&self.weights),
            Arc::clone(&self.identified),
            Arc::clone(&self.graph_keys),
        )?;
        let total = self.total_weight();
        let weights: Arc<[f64]> =
            Arc::from(self.weights.iter().map(|w| w / total).collect::<Vec<_>>());
        Ok(Self {
            n_samples: self.n_samples,
            weights,
            identified: Arc::clone(&self.identified),
            graph_keys: Arc::clone(&self.graph_keys),
            edge_marginals: self.edge_marginals.clone(),
            orientation_marginals: self.orientation_marginals.clone(),
        })
    }

    /// Interactive subsample: keep the `max_identified` highest-weight Identified
    /// graphs (plus all Unidentified), flipping leftover Identified flags to
    /// Unidentified so their mass is never silently dropped. The flag only
    /// excludes them from the mixture; callers report
    /// [`GraphEnvelopeSubsample::leftover_identified_mass`] as subsampled-out
    /// (not evaluated) mass, separate from genuinely unidentified mass.
    ///
    /// Retention is by posterior weight, so the kept set carries the most
    /// identified mass any budget-sized subset can; a uniform subset would drop
    /// a dominant graph as readily as a negligible one. Graphs of equal weight
    /// are ordered by a uniform shuffle (`rng`), so ties are broken without
    /// favouring enumeration order.
    ///
    /// Total weight is unchanged. Mixture draws use E[τ | identified-in-subset].
    ///
    /// # Errors
    ///
    /// Empty ensemble.
    pub fn stratified_interactive_subsample(
        &self,
        max_identified: usize,
        rng: &mut CausalRng,
    ) -> Result<GraphEnvelopeSubsample, ProbError> {
        if self.n_samples == 0 {
            return Err(ProbError::Shape { message: "empty graph ensemble" });
        }
        let mut identified_idx: Vec<usize> = (0..self.n_samples)
            .filter(|&i| self.identified[i] == GraphIdentFlag::Identified)
            .collect();
        if identified_idx.len() <= max_identified {
            return Ok(GraphEnvelopeSubsample {
                graphs: self.clone(),
                leftover_identified_mass: 0.0,
                approximate: false,
            });
        }
        // Shuffle first so the stable weight-descending sort breaks ties uniformly;
        // the first `max_identified` slots are then the keep set.
        antecedent_kernels::shuffle(rng, &mut identified_idx);
        identified_idx.sort_by(|&a, &b| self.weights[b].total_cmp(&self.weights[a]));
        let mut flags = self.identified.to_vec();
        for &i in &identified_idx[max_identified..] {
            flags[i] = GraphIdentFlag::Unidentified;
        }
        let leftover = antecedent_stats::result_law::canonical_weight_sum(
            identified_idx[max_identified..].iter().map(|&i| self.weights[i]),
        );
        let graphs = Self {
            n_samples: self.n_samples,
            weights: Arc::clone(&self.weights),
            identified: Arc::from(flags),
            graph_keys: Arc::clone(&self.graph_keys),
            edge_marginals: self.edge_marginals.clone(),
            orientation_marginals: self.orientation_marginals.clone(),
        };
        Ok(GraphEnvelopeSubsample {
            graphs,
            leftover_identified_mass: leftover,
            approximate: leftover > 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identified_and_unidentified_mass_are_preserved_exactly() {
        let g = WeightedGraphSamples::new(
            vec![0.5, 0.3, 0.2],
            vec![
                GraphIdentFlag::Identified,
                GraphIdentFlag::Unidentified,
                GraphIdentFlag::Identified,
            ],
            vec![1, 2, 3],
        )
        .unwrap();
        assert!((g.unidentified_mass() - 0.3).abs() < 1e-12);
        assert!((g.identified_mass() - 0.7).abs() < 1e-12);

        // An empty mass is positive zero, not a negative zero or rounding residue.
        let all_identified = WeightedGraphSamples::new(
            vec![0.5, 0.5],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Identified],
            vec![1, 2],
        )
        .unwrap();
        assert_eq!(all_identified.unidentified_mass().to_bits(), 0.0_f64.to_bits());
        let none =
            WeightedGraphSamples::new(vec![1.0], vec![GraphIdentFlag::Unidentified], vec![1])
                .unwrap();
        assert_eq!(none.identified_mass().to_bits(), 0.0_f64.to_bits());

        // A tiny identified mass does not cancel against a large unidentified mass.
        let small = WeightedGraphSamples::new(
            vec![1e-20, 1.0],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
            vec![0, 1],
        )
        .unwrap();
        assert_eq!(small.identified_mass().to_bits(), 1e-20_f64.to_bits());
    }

    #[test]
    fn stratified_subsample_moves_leftover_to_unidentified() {
        let g = WeightedGraphSamples::new(
            vec![0.25, 0.25, 0.25, 0.25],
            vec![
                GraphIdentFlag::Identified,
                GraphIdentFlag::Identified,
                GraphIdentFlag::Identified,
                GraphIdentFlag::Unidentified,
            ],
            vec![10, 11, 12, 13],
        )
        .unwrap();
        let mut rng = CausalRng::from_seed(7);
        let sub = g.stratified_interactive_subsample(1, &mut rng).unwrap();
        assert!(sub.approximate);
        assert!(sub.leftover_identified_mass > 0.0);
        assert!((sub.graphs.total_weight() - g.total_weight()).abs() < 1e-12);
        let expected_uid = g.unidentified_mass() + sub.leftover_identified_mass;
        assert!((sub.graphs.unidentified_mass() - expected_uid).abs() < 1e-12);
        let n_id =
            sub.graphs.identified.iter().filter(|f| **f == GraphIdentFlag::Identified).count();
        assert_eq!(n_id, 1);
    }

    #[test]
    fn subsample_retains_graphs_by_weight_not_position_or_seed() {
        // Weights [0.90, 0.01 x 10], all identified, budget 5: a uniform subset
        // drops the 0.90 graph with probability 6/11; a weight-aware one never does.
        let mut w = vec![0.90];
        w.extend(std::iter::repeat_n(0.01, 10));
        let g = WeightedGraphSamples::new(
            w,
            vec![GraphIdentFlag::Identified; 11],
            (0..11).collect::<Vec<u64>>(),
        )
        .unwrap();
        for seed in 0..64 {
            let mut rng = CausalRng::from_seed(seed);
            let sub = g.stratified_interactive_subsample(5, &mut rng).unwrap();
            assert_eq!(sub.graphs.identified[0], GraphIdentFlag::Identified, "seed {seed}");
            let kept =
                sub.graphs.identified.iter().filter(|f| **f == GraphIdentFlag::Identified).count();
            assert_eq!(kept, 5);
            // Retained: 0.90 + 4 x 0.01; leftover: 6 x 0.01.
            assert!((sub.leftover_identified_mass - 0.06).abs() < 1e-12);
            assert!(sub.approximate);
        }

        // Retention follows weight, not position: of [0.1, 0.4, 0.2, 0.3] the two
        // heaviest (indices 1 and 3) are kept.
        let g = WeightedGraphSamples::new(
            vec![0.1, 0.4, 0.2, 0.3],
            vec![GraphIdentFlag::Identified; 4],
            vec![0, 1, 2, 3],
        )
        .unwrap();
        let mut rng = CausalRng::from_seed(1);
        let sub = g.stratified_interactive_subsample(2, &mut rng).unwrap();
        let flags: Vec<bool> =
            sub.graphs.identified.iter().map(|f| *f == GraphIdentFlag::Identified).collect();
        assert_eq!(flags, vec![false, true, false, true]);
        assert!((sub.leftover_identified_mass - 0.3).abs() < 1e-12);
    }

    /// Every mass adds its weights in ascending order, so listing the graphs in another order
    /// gives the same bits. Ascending, 1 + 1 + 1 is 3 and 3 + 1e16 is the one rounded sum.
    #[test]
    fn masses_are_bit_identical_under_any_listing_order() {
        use GraphIdentFlag::{Identified, Unidentified};
        let samples = |weights: Vec<f64>, flags: Vec<GraphIdentFlag>| {
            let keys = (0..weights.len() as u64).collect::<Vec<_>>();
            WeightedGraphSamples::new(weights, flags, keys).unwrap()
        };
        let forward = samples(
            vec![1e16, 1.0, 1.0, 1.0, 2e16],
            vec![Unidentified, Unidentified, Unidentified, Unidentified, Identified],
        );
        let reversed = samples(
            vec![2e16, 1.0, 1.0, 1.0, 1e16],
            vec![Identified, Unidentified, Unidentified, Unidentified, Unidentified],
        );
        let unidentified = 3.0_f64 + 1e16;
        let total = 3.0_f64 + 1e16 + 2e16;
        for graphs in [&forward, &reversed] {
            assert_eq!(graphs.unidentified_mass().to_bits(), unidentified.to_bits());
            assert_eq!(graphs.total_weight().to_bits(), total.to_bits());
            assert_eq!(graphs.identified_mass().to_bits(), 2e16_f64.to_bits());
        }
        // The retained set keeps the heaviest graph; the dropped weights add ascending.
        let all = |weights: Vec<f64>| {
            let flags = vec![Identified; weights.len()];
            samples(weights, flags)
        };
        for weights in [vec![2e16, 1e16, 1.0, 1.0, 1.0], vec![1.0, 1.0, 1e16, 1.0, 2e16]] {
            let mut rng = CausalRng::from_seed(3);
            let sub = all(weights).stratified_interactive_subsample(1, &mut rng).unwrap();
            assert_eq!(sub.leftover_identified_mass.to_bits(), unidentified.to_bits());
        }
    }
}

fn validate_weights(weights: &[f64]) -> Result<(), ProbError> {
    let total = antecedent_stats::result_law::canonical_weight_sum(weights.iter().copied());
    if weights.iter().any(|w| !w.is_finite() || *w < 0.0) || !total.is_finite() || total <= 0.0 {
        return Err(ProbError::Shape {
            message: "graph weights must be finite and nonnegative with positive finite total mass",
        });
    }
    Ok(())
}

#[cfg(test)]
mod weight_validation_tests {
    use super::*;

    #[test]
    fn normalization_rechecks_public_shape_and_preserves_marginals() {
        let mut graphs = WeightedGraphSamples::new(
            vec![1e-20, 1e-20],
            vec![GraphIdentFlag::Identified, GraphIdentFlag::Unidentified],
            vec![1, 2],
        )
        .unwrap();
        graphs.edge_marginals = Some(Arc::from([0.25]));
        graphs.orientation_marginals = Some(Arc::from([0.75]));
        let normalized = graphs.normalized().unwrap();
        assert_eq!(normalized.weights.as_ref(), &[0.5, 0.5]);
        assert_eq!(normalized.edge_marginals.as_deref(), Some([0.25].as_slice()));
        assert_eq!(normalized.orientation_marginals.as_deref(), Some([0.75].as_slice()));
        let mut bad = graphs.clone();
        bad.identified = Arc::from([GraphIdentFlag::Identified]);
        assert!(bad.normalized().is_err());
        let mut bad = graphs.clone();
        bad.graph_keys = Arc::from([1]);
        assert!(bad.normalized().is_err());
        let mut bad = graphs.clone();
        bad.n_samples = 3;
        assert!(bad.normalized().is_err());
        let mut bad = graphs;
        bad.weights = Arc::from([f64::NAN, 1.0]);
        assert!(bad.normalized().is_err());
    }

    #[test]
    fn invalid_graph_probabilities_are_rejected() {
        for weights in [
            vec![-1.0, 2.0],
            vec![f64::NAN, 1.0],
            vec![f64::INFINITY, 1.0],
            vec![0.0, 0.0],
            vec![f64::MAX, f64::MAX],
        ] {
            assert!(
                WeightedGraphSamples::new(weights, vec![GraphIdentFlag::Identified; 2], vec![0, 1])
                    .is_err()
            );
        }
    }
}
