//! Stable semantic coordinates for scientific values and distributions.
//!
//! A display label or array position is never sufficient to identify a causal
//! quantity. These types deliberately make no identification or calibration
//! claim; a producer must bind them to a separately checked causal contract.

use std::fmt::Write as _;

/// The causal role of a variable in a quantity.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum QuantityRole {
    /// A treatment or action variable.
    Treatment,
    /// A response or outcome variable.
    Outcome,
    /// A measured covariate.
    Covariate,
    /// A mediator on a specified causal path.
    Mediator,
    /// A selection or observation indicator.
    Selection,
    /// A utility or cost quantity.
    Utility,
}

/// A condition bound by stable variable and value IDs.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct QuantityCondition {
    /// Stable variable identity, not its display label.
    pub variable_id: String,
    /// Stable value or event identity.
    pub value_id: String,
}

/// The full semantic coordinate of one scalar scientific quantity.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ScientificQuantity {
    /// Stable schema-qualified variable identity.
    pub variable_id: String,
    /// Human-readable label, never used alone for matching.
    pub variable_name: String,
    /// Variable's causal role.
    pub role: QuantityRole,
    /// Declared unit identity, including `dimensionless` when appropriate.
    pub units: String,
    /// Stable population identity.
    pub population_id: String,
    /// Exact intervention or regime identity; `observational` is explicit.
    pub regime_id: String,
    /// Number of ordered causal steps to this quantity; zero is static.
    pub horizon: u32,
    /// Functional identity, such as `mean`, `risk`, or `outcome`.
    pub functional_id: String,
    /// Explicit conditioning coordinates in canonical order.
    pub conditioning: Vec<QuantityCondition>,
    /// Declared scale and transform, such as `identity` or `log_odds`.
    pub transform_id: String,
}

/// Why two quantity coordinates cannot be composed directly.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantityMismatch {
    /// A required semantic identity is empty or conditioning is ambiguous.
    InvalidCoordinate,
    /// The stable variable or role differs.
    Variable,
    /// The units differ; implicit conversion is prohibited.
    Units,
    /// The source and target populations differ.
    Population,
    /// The interventions or regimes differ.
    Regime,
    /// The time horizons differ.
    Horizon,
    /// The causal functionals differ.
    Functional,
    /// The conditioning events differ.
    Conditioning,
    /// The scales or transforms differ.
    Transform,
}

impl ScientificQuantity {
    /// Unambiguous semantic identity excluding the mutable display label.
    /// Length framing prevents identities containing separators from colliding.
    #[must_use]
    pub fn canonical_identity(&self) -> String {
        let role = format!("{:?}", self.role);
        let horizon = self.horizon.to_string();
        let mut result = String::new();
        for field in [
            self.variable_id.as_str(),
            role.as_str(),
            self.units.as_str(),
            self.population_id.as_str(),
            self.regime_id.as_str(),
            horizon.as_str(),
            self.functional_id.as_str(),
            self.transform_id.as_str(),
        ] {
            let _ = write!(result, "{}:{field}", field.len());
        }
        let conditions = self.canonical_conditions();
        let _ = write!(result, "{}:", conditions.len());
        for condition in conditions {
            for field in [&condition.variable_id, &condition.value_id] {
                let _ = write!(result, "{}:{field}", field.len());
            }
        }
        result
    }

    fn canonical_conditions(&self) -> Vec<&QuantityCondition> {
        let mut conditions: Vec<_> = self.conditioning.iter().collect();
        conditions.sort_unstable_by(|left, right| {
            (&left.variable_id, &left.value_id).cmp(&(&right.variable_id, &right.value_id))
        });
        conditions.dedup();
        conditions
    }

    /// Write every identity field into `stream`: each id as text, the role as a tag word
    /// (never its `Debug` name, so a derive change cannot move a digest), the horizon, then
    /// the conditioning count and each condition.
    pub fn write_canonical(&self, stream: &mut antecedent_core::identity::CanonicalWriter) {
        let conditions = self.canonical_conditions();
        stream
            .text(&self.variable_id)
            .text(&self.variable_name)
            .text(&self.units)
            .text(&self.population_id)
            .text(&self.regime_id)
            .text(&self.functional_id)
            .text(&self.transform_id)
            .word(match self.role {
                QuantityRole::Treatment => 1,
                QuantityRole::Outcome => 2,
                QuantityRole::Covariate => 3,
                QuantityRole::Mediator => 4,
                QuantityRole::Selection => 5,
                QuantityRole::Utility => 6,
            })
            .word(u64::from(self.horizon))
            .word(conditions.len() as u64);
        for condition in conditions {
            stream.text(&condition.variable_id).text(&condition.value_id);
        }
    }

    /// Validate required identities and canonical conditioning before binding.
    ///
    /// # Errors
    /// Returns an error for empty identity fields or duplicate/unsorted conditions.
    pub fn validate(&self) -> Result<(), QuantityMismatch> {
        if [
            &self.variable_id,
            &self.variable_name,
            &self.units,
            &self.population_id,
            &self.regime_id,
            &self.functional_id,
            &self.transform_id,
        ]
        .into_iter()
        .any(|value| value.trim().is_empty())
        {
            return Err(QuantityMismatch::InvalidCoordinate);
        }
        if self.conditioning.iter().any(|condition| {
            condition.variable_id.trim().is_empty() || condition.value_id.trim().is_empty()
        }) || self.conditioning.windows(2).any(|pair| pair[0].variable_id >= pair[1].variable_id)
        {
            return Err(QuantityMismatch::InvalidCoordinate);
        }
        Ok(())
    }

    /// Check whether two coordinates denote the same scientific quantity.
    ///
    /// A different display name is allowed when the stable variable ID agrees.
    /// No unit conversion or causal equivalence is inferred here.
    ///
    /// # Errors
    /// Returns the first mismatched semantic dimension.
    pub fn require_same_coordinate(&self, other: &Self) -> Result<(), QuantityMismatch> {
        self.validate()?;
        other.validate()?;
        if self.variable_id != other.variable_id || self.role != other.role {
            return Err(QuantityMismatch::Variable);
        }
        if self.units != other.units {
            return Err(QuantityMismatch::Units);
        }
        if self.population_id != other.population_id {
            return Err(QuantityMismatch::Population);
        }
        if self.regime_id != other.regime_id {
            return Err(QuantityMismatch::Regime);
        }
        if self.horizon != other.horizon {
            return Err(QuantityMismatch::Horizon);
        }
        if self.functional_id != other.functional_id {
            return Err(QuantityMismatch::Functional);
        }
        if self.conditioning != other.conditioning {
            return Err(QuantityMismatch::Conditioning);
        }
        if self.transform_id != other.transform_id {
            return Err(QuantityMismatch::Transform);
        }
        Ok(())
    }
}

/// Positions of the first occurrence of each coordinate, in order.
///
/// A later coordinate that [`ScientificQuantity::require_same_coordinate`]
/// accepts as an earlier one is omitted. The first coordinate is kept.
#[must_use]
pub fn deduped_coordinate_positions(coordinates: &[ScientificQuantity]) -> Vec<usize> {
    let mut kept: Vec<&ScientificQuantity> = Vec::new();
    let mut positions = Vec::new();
    for (index, coordinate) in coordinates.iter().enumerate() {
        let duplicate =
            kept.iter().any(|earlier| earlier.require_same_coordinate(coordinate).is_ok());
        if !duplicate {
            kept.push(coordinate);
            positions.push(index);
        }
    }
    positions
}

/// What the randomness in a distribution represents.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum DistributionMeaning {
    /// Posterior uncertainty in model parameters.
    ParameterPosterior,
    /// Posterior uncertainty in a causal functional.
    CausalFunctionalPosterior,
    /// Posterior prediction of observed outcomes.
    PosteriorPredictive,
    /// Posterior prediction of outcomes under an intervention.
    InterventionalPredictive,
    /// Repeated-sampling distribution of an estimator.
    EstimatorSampling,
    /// Resampling distribution conditional on one data snapshot.
    Bootstrap,
    /// Empirical distribution of observed outcomes.
    EmpiricalOutcome,
}

impl DistributionMeaning {
    /// Whether draws can directly answer an interventional outcome threshold.
    /// A posterior over a mean effect cannot stand in for outcome draws.
    #[must_use]
    pub const fn answers_interventional_outcome_threshold(self) -> bool {
        matches!(self, Self::InterventionalPredictive)
    }
}

/// Stable name of a meaning, for canonical digests that must not move with a derive.
pub(crate) const fn meaning_tag(meaning: DistributionMeaning) -> &'static str {
    match meaning {
        DistributionMeaning::ParameterPosterior => "parameter_posterior",
        DistributionMeaning::CausalFunctionalPosterior => "causal_functional_posterior",
        DistributionMeaning::PosteriorPredictive => "posterior_predictive",
        DistributionMeaning::InterventionalPredictive => "interventional_predictive",
        DistributionMeaning::EstimatorSampling => "estimator_sampling",
        DistributionMeaning::Bootstrap => "bootstrap",
        DistributionMeaning::EmpiricalOutcome => "empirical_outcome",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantity() -> ScientificQuantity {
        ScientificQuantity {
            variable_id: "schema:y".into(),
            variable_name: "outcome".into(),
            role: QuantityRole::Outcome,
            units: "kg".into(),
            population_id: "target".into(),
            regime_id: "do(a=1)".into(),
            horizon: 2,
            functional_id: "mean".into(),
            conditioning: vec![QuantityCondition {
                variable_id: "schema:z".into(),
                value_id: "high".into(),
            }],
            transform_id: "identity".into(),
        }
    }

    #[test]
    fn quantity_identity_checks_each_scientific_dimension() {
        let base = quantity();
        let mut other = base.clone();
        other.variable_name = "renamed label".into();
        assert_eq!(base.require_same_coordinate(&other), Ok(()));
        other.units = "lb".into();
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Units));
        other = base.clone();
        other.population_id = "source".into();
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Population));
        other = base.clone();
        other.regime_id = "observational".into();
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Regime));
        other = base.clone();
        other.horizon = 1;
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Horizon));
        other = base.clone();
        other.functional_id = "risk".into();
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Functional));
        other = base.clone();
        other.conditioning.clear();
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Conditioning));
        other = base.clone();
        other.transform_id = "log".into();
        assert_eq!(base.require_same_coordinate(&other), Err(QuantityMismatch::Transform));
    }

    #[test]
    fn posterior_over_effect_is_not_an_outcome_law() {
        assert!(
            !DistributionMeaning::CausalFunctionalPosterior
                .answers_interventional_outcome_threshold()
        );
        assert!(
            !DistributionMeaning::PosteriorPredictive.answers_interventional_outcome_threshold()
        );
        assert!(
            DistributionMeaning::InterventionalPredictive
                .answers_interventional_outcome_threshold()
        );
    }

    fn digest_of(quantity: &ScientificQuantity) -> String {
        let mut stream = antecedent_core::identity::CanonicalWriter::new("test.quantity");
        quantity.write_canonical(&mut stream);
        stream.finish_hex()
    }

    #[test]
    fn canonical_identity_is_a_pinned_golden_vector() {
        assert_eq!(
            digest_of(&quantity()),
            "5270447c4db4d02e5214b005479722aa74dc03b066f3aba388edd8eae74b4069"
        );
    }

    #[test]
    fn canonical_identity_separates_roles_and_fields() {
        let base = quantity();
        assert_eq!(digest_of(&base), digest_of(&quantity()));
        let mut renamed = quantity();
        renamed.role = QuantityRole::Treatment;
        assert_ne!(digest_of(&base), digest_of(&renamed));
        // A field boundary moved between two adjacent ids is a different identity.
        let mut shifted = quantity();
        shifted.units = format!("{}{}", base.units, base.population_id);
        shifted.population_id.clear();
        assert_ne!(digest_of(&base), digest_of(&shifted));
    }

    #[test]
    fn empty_units_and_ambiguous_conditions_are_rejected() {
        let mut value = quantity();
        value.units.clear();
        assert_eq!(value.validate(), Err(QuantityMismatch::InvalidCoordinate));
        value = quantity();
        value.conditioning.push(value.conditioning[0].clone());
        assert_eq!(value.validate(), Err(QuantityMismatch::InvalidCoordinate));
    }

    #[test]
    fn dedupe_keeps_the_first_coordinate() {
        let first = quantity();
        let mut renamed = first.clone();
        renamed.variable_name = "display name".into();
        let mut other = first.clone();
        other.regime_id = "do(a=2)".into();
        let coordinates = vec![first, other, renamed];
        assert_eq!(deduped_coordinate_positions(&coordinates), vec![0, 1]);
        assert_eq!(coordinates[0].variable_name, "outcome");
    }

    // Identity site `contract.quantity.ScientificQuantity.write_canonical`
    // (assurance/identity/identity_sites.toml): conditioning is a set admitted only in its canonical
    // (ascending, one condition per variable) spelling, and every text field is framed.

    fn quantity_digest(q: &ScientificQuantity) -> Option<[u8; 32]> {
        q.validate().ok()?;
        let mut writer = antecedent_core::identity::CanonicalWriter::new("site.quantity");
        q.write_canonical(&mut writer);
        Some(writer.finish())
    }

    #[test]
    fn site_scientific_quantity_conditioning_and_framing() {
        let condition = |variable: &str, value: &str| QuantityCondition {
            variable_id: variable.into(),
            value_id: value.into(),
        };
        let conditions =
            [condition("schema:a", "low"), condition("schema:b", "x"), condition("schema:c", "y")];
        crate::identity_laws::assert_canonical_set(&conditions, |listed| {
            let mut q = quantity();
            q.conditioning = listed.to_vec();
            quantity_digest(&q)
        });
        let mut direct = quantity();
        direct.conditioning = conditions.to_vec();
        let expected = direct.canonical_identity();
        direct.conditioning.reverse();
        direct.conditioning.push(conditions[0].clone());
        assert!(direct.validate().is_err());
        assert_eq!(direct.canonical_identity(), expected);
        let mut inputs = Vec::new();
        for units in ["kg", "kg:", ":kg", ""] {
            for transform in ["identity", "", "kgidentity"] {
                let mut q = quantity();
                q.units = units.into();
                q.transform_id = transform.into();
                inputs.push(q);
            }
        }
        crate::identity_laws::assert_injective(
            &inputs,
            |q| (q.units.clone(), q.transform_id.clone()),
            quantity_digest,
        );
    }
}
