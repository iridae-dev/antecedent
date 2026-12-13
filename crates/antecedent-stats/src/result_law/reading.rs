//! What world a law is of, what it is about and what its randomness is a law of.
//!
//! The three are separate coordinates of a declaration. Each has a fixed canonical tag, so two
//! laws that differ in reading, subject or basis are two laws.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use antecedent_core::{CanonicalEncode, CanonicalWriter, SemanticDigest};

/// The world a quantity lives in.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Reading {
    /// Outcomes in the regime nature realised.
    Observational,
    /// Outcomes under a named intervention schedule, whether or not it was ever realised.
    Interventional,
    /// Outcomes in an alternate world for units whose factual outcomes were recorded, with the
    /// coupling of the disturbances named by `coupling`.
    Counterfactual {
        /// The identity of the declared disturbance coupling.
        coupling: SemanticDigest,
    },
}

/// A reading without its coupling: the class a requirement names.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum ReadingKind {
    /// See [`Reading::Observational`].
    Observational,
    /// See [`Reading::Interventional`].
    Interventional,
    /// See [`Reading::Counterfactual`].
    Counterfactual,
}

impl ReadingKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Observational => "observational",
            Self::Interventional => "interventional",
            Self::Counterfactual => "counterfactual",
        }
    }
}

impl fmt::Display for ReadingKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Reading {
    /// The class of the reading.
    #[must_use]
    pub const fn kind(&self) -> ReadingKind {
        match self {
            Self::Observational => ReadingKind::Observational,
            Self::Interventional => ReadingKind::Interventional,
            Self::Counterfactual { .. } => ReadingKind::Counterfactual,
        }
    }

    /// The disturbance coupling of a counterfactual reading.
    #[must_use]
    pub const fn coupling(&self) -> Option<&SemanticDigest> {
        match self {
            Self::Counterfactual { coupling } => Some(coupling),
            _ => None,
        }
    }
}

impl CanonicalEncode for Reading {
    /// Tags are append-only: `1` observational, `2` interventional, `3` counterfactual.
    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Observational => {
                writer.word(1);
            }
            Self::Interventional => {
                writer.word(2);
            }
            Self::Counterfactual { coupling } => {
                writer.word(3).bytes(coupling.as_bytes());
            }
        }
    }
}

/// A law carried from a source population to a target population by a selection diagram.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct TransportRecord {
    /// The population the law was established in.
    pub source_population: SemanticDigest,
    /// The population it was carried to.
    pub target_population: SemanticDigest,
    /// The identity of the selection diagram that licensed the carriage.
    pub diagram: SemanticDigest,
}

impl CanonicalEncode for TransportRecord {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer
            .bytes(self.source_population.as_bytes())
            .bytes(self.target_population.as_bytes())
            .bytes(self.diagram.as_bytes());
    }
}

/// What a law is about. Subjects do not substitute for each other.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Subject {
    /// An outcome.
    Outcome,
    /// A functional of outcomes, such as an effect.
    Functional,
    /// A parameter.
    Parameter,
    /// The disturbance of an outcome.
    Disturbance,
}

impl Subject {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Outcome => "outcome",
            Self::Functional => "functional",
            Self::Parameter => "parameter",
            Self::Disturbance => "disturbance",
        }
    }

    /// Canonical tag word; append-only.
    pub(super) const fn tag(self) -> u64 {
        match self {
            Self::Outcome => 1,
            Self::Functional => 2,
            Self::Parameter => 3,
            Self::Disturbance => 4,
        }
    }
}

impl fmt::Display for Subject {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl CanonicalEncode for Subject {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.word(self.tag());
    }
}

/// What the randomness of a law is a law of.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Basis {
    /// The sampling distribution of an estimator.
    Sampling,
    /// A posterior.
    Posterior,
    /// A predictive law: the outcome with its disturbance.
    Predictive,
    /// The innovation of a dynamic model.
    Innovation,
    /// A bootstrap distribution.
    Bootstrap,
    /// The empirical distribution of recorded outcomes.
    Empirical,
    /// The conditional law with the parameters fixed.
    FixedParameter,
    /// The conditional law at a plug-in estimate of the parameters.
    PlugIn,
    /// A weighted belief over scenarios or models.
    WeightedBelief,
    /// Enumerated scenarios.
    Enumerated,
}

impl Basis {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sampling => "sampling",
            Self::Posterior => "posterior",
            Self::Predictive => "predictive",
            Self::Innovation => "innovation",
            Self::Bootstrap => "bootstrap",
            Self::Empirical => "empirical",
            Self::FixedParameter => "fixed_parameter",
            Self::PlugIn => "plug_in",
            Self::WeightedBelief => "weighted_belief",
            Self::Enumerated => "enumerated",
        }
    }

    /// Canonical tag word; append-only.
    pub(super) const fn tag(self) -> u64 {
        match self {
            Self::Sampling => 1,
            Self::Posterior => 2,
            Self::Predictive => 3,
            Self::Innovation => 4,
            Self::Bootstrap => 5,
            Self::Empirical => 6,
            Self::FixedParameter => 7,
            Self::PlugIn => 8,
            Self::WeightedBelief => 9,
            Self::Enumerated => 10,
        }
    }

    /// Whether the law of this basis becomes a law of the outcome once an observation model is
    /// declared: a law of parameters rather than of outcomes.
    pub(super) const fn is_parameter_law(self) -> bool {
        matches!(self, Self::Sampling | Self::Posterior | Self::FixedParameter | Self::PlugIn)
    }
}

impl fmt::Display for Basis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Scientific meaning known before a complete law declaration can be constructed.
///
/// A legacy tag can omit a facet. An omitted reading supplies no evidence of a particular
/// world, and an omitted basis supplies no evidence of how the draws were obtained.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LawFacets {
    /// What the law is about, if stated.
    pub subject: Option<Subject>,
    /// The source of randomness, if stated.
    pub basis: Option<Basis>,
    /// The world the law describes, if stated.
    pub reading: Option<Reading>,
}

impl CanonicalEncode for Basis {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.word(self.tag());
    }
}
