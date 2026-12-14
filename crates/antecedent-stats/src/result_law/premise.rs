//! The premises an admission check can fail on, and how each could be supplied.
//!
//! A failed check is a typed value: the premise that failed and the way it could be supplied.
//! A caller asks for an assumption instead of refusing whenever the supply is one a person can
//! give.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use antecedent_core::SemanticDigest;

use super::coordinates::Regime;
use super::error::Operation;
use super::reading::{Basis, LawFacets, ReadingKind, Subject};

/// How a missing premise can be supplied, in the order of preference.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Supply {
    /// An exact or certified rule yields it from what the input declares.
    Derive,
    /// A checked diagnostic can discharge it.
    Test,
    /// Only the analyst can state it; once declared it is carried as an obligation.
    Assume,
    /// Only new observations can supply it.
    Evidence,
    /// Nothing in the vocabulary supplies it.
    None,
}

impl Supply {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Derive => "derive",
            Self::Test => "test",
            Self::Assume => "assume",
            Self::Evidence => "evidence",
            Self::None => "none",
        }
    }
}

impl fmt::Display for Supply {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One component of a column's coordinates.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Component {
    /// The variable name.
    Variable,
    /// The role of the variable.
    Role,
    /// The population.
    Population,
    /// The regime, with its intervention schedule.
    Regime,
    /// The horizon.
    Horizon,
    /// The functional.
    Functional,
    /// The units.
    Units,
    /// The conditioning events.
    Conditioning,
    /// The scale or transform.
    Transform,
}

impl Component {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Variable => "variable",
            Self::Role => "role",
            Self::Population => "population",
            Self::Regime => "regime",
            Self::Horizon => "horizon",
            Self::Functional => "functional",
            Self::Units => "units",
            Self::Conditioning => "conditioning",
            Self::Transform => "transform",
        }
    }

    /// How a disagreement in this component can be bridged. A horizon, functional or transform
    /// is bridged by a declared operator and a different population, regime or unit by a
    /// declaration of the analyst; units never convert implicitly. Conditioning events need the
    /// recorded values, and a different variable has no bridge.
    #[must_use]
    pub const fn supply(self) -> Supply {
        match self {
            Self::Horizon | Self::Functional | Self::Transform => Supply::Derive,
            Self::Population | Self::Regime | Self::Units => Supply::Assume,
            Self::Conditioning => Supply::Evidence,
            Self::Variable | Self::Role => Supply::None,
        }
    }
}

impl fmt::Display for Component {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// A premise that a check found unmet.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub enum Premise {
    /// The law does not declare the operation.
    OperationDeclared(Operation),
    /// The two laws disagree in a component of a column's coordinates.
    Coordinate {
        /// The column.
        column: usize,
        /// The component.
        component: Component,
    },
    /// The two laws have different numbers of columns.
    Columns {
        /// The number of columns of the first law.
        required: usize,
        /// The number of columns of the second.
        found: usize,
    },
    /// The law has another reading than the requirement states.
    Reading {
        /// The reading required.
        required: ReadingKind,
        /// The reading the law declares.
        found: ReadingKind,
    },
    /// The record does not state this facet. A coordinate's regime label is not a substitute.
    Unstated {
        /// `reading`, `subject`, or `basis`.
        facet: &'static str,
    },
    /// The law's regime is not the regime the requirement names.
    Regime,
    /// The law's disturbance coupling is not the one the requirement names.
    Coupling,
    /// The law is about another subject than the requirement states.
    Subject {
        /// The subject required.
        required: Subject,
        /// The subject the law declares.
        found: Subject,
    },
    /// The basis of the law is not among those the requirement admits.
    Basis {
        /// The basis the law declares.
        found: Basis,
    },
    /// The law was carried to another population and the requirement does not admit that.
    Transported,
    /// The laws are not all passed through one fixed predictor: the procedure that turns each
    /// law into the point or quantile a score is taken against differs between them.
    FixedPredictor,
}

/// A failed check: the premise and how it could be supplied.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Unmet {
    /// The premise that failed.
    pub premise: Premise,
    /// How it could be supplied.
    pub supply: Supply,
}

impl fmt::Display for Unmet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unmet premise {:?} (supply: {})", self.premise, self.supply)
    }
}

/// What a consumer requires of the reading, subject and basis of a law it takes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadingRequirement {
    kind: ReadingKind,
    regime: Option<Regime>,
    coupling: Option<SemanticDigest>,
    subject: Option<Subject>,
    bases: Vec<Basis>,
    allow_transported: bool,
}

impl ReadingRequirement {
    fn of(kind: ReadingKind) -> Self {
        Self {
            kind,
            regime: None,
            coupling: None,
            subject: None,
            bases: Vec::new(),
            allow_transported: false,
        }
    }

    /// A law of outcomes in the regime nature realised.
    #[must_use]
    pub fn observational() -> Self {
        Self::of(ReadingKind::Observational)
    }

    /// A law under an intervention schedule: the one in `regime` when given, any when `None`.
    #[must_use]
    pub fn interventional(regime: Option<Regime>) -> Self {
        let mut requirement = Self::of(ReadingKind::Interventional);
        requirement.regime = regime;
        requirement
    }

    /// A counterfactual law: with the coupling named by `coupling` when given, any when `None`.
    #[must_use]
    pub fn counterfactual(coupling: Option<SemanticDigest>) -> Self {
        let mut requirement = Self::of(ReadingKind::Counterfactual);
        requirement.coupling = coupling;
        requirement
    }

    /// The input of a decision for an action in `regime`: a law of an outcome, with its
    /// disturbance (predictive basis), under the intervention the action names.
    ///
    /// The regime is the intervention schedule on the declaration's columns. A label carried
    /// on a coordinate, and a reading the record does not state, do not meet it.
    #[must_use]
    pub fn outcome_input(regime: Regime) -> Self {
        Self::interventional(Some(regime))
            .with_subject(Subject::Outcome)
            .with_bases([Basis::Predictive])
    }

    /// Whether `facets` meet this requirement.
    ///
    /// A facet the record does not state is unmet. A requirement that names a regime or a
    /// coupling is unmet from facets alone: those are coordinates of a declaration, and a
    /// regime label is not read here.
    ///
    /// # Errors
    /// The first unmet premise and how it could be supplied.
    pub fn admits_facets(&self, facets: &LawFacets) -> Result<(), Unmet> {
        let Some(reading) = facets.reading else {
            let supply = match self.kind {
                ReadingKind::Interventional | ReadingKind::Counterfactual => Supply::Assume,
                ReadingKind::Observational => Supply::None,
            };
            return Err(Unmet { premise: Premise::Unstated { facet: "reading" }, supply });
        };
        let found = reading.kind();
        if found != self.kind {
            let supply = match (found, self.kind) {
                (
                    ReadingKind::Observational,
                    ReadingKind::Interventional | ReadingKind::Counterfactual,
                )
                | (ReadingKind::Interventional, ReadingKind::Counterfactual) => Supply::Assume,
                _ => Supply::None,
            };
            return Err(Unmet {
                premise: Premise::Reading { required: self.kind, found },
                supply,
            });
        }
        if let Some(required) = self.subject {
            let Some(found) = facets.subject else {
                return Err(Unmet {
                    premise: Premise::Unstated { facet: "subject" },
                    supply: Supply::None,
                });
            };
            if found != required {
                return Err(Unmet {
                    premise: Premise::Subject { required, found },
                    supply: Supply::None,
                });
            }
        }
        if !self.bases.is_empty() {
            let Some(found) = facets.basis else {
                return Err(Unmet {
                    premise: Premise::Unstated { facet: "basis" },
                    supply: Supply::None,
                });
            };
            if !self.bases.contains(&found) {
                let supply = if found.is_parameter_law() { Supply::Assume } else { Supply::None };
                return Err(Unmet { premise: Premise::Basis { found }, supply });
            }
        }
        if self.regime.is_some() {
            return Err(Unmet { premise: Premise::Regime, supply: Supply::Assume });
        }
        if self.coupling.is_some() {
            return Err(Unmet { premise: Premise::Coupling, supply: Supply::Assume });
        }
        Ok(())
    }

    /// The same requirement for the regime `regime`.
    #[must_use]
    pub fn with_regime(mut self, regime: Regime) -> Self {
        self.regime = Some(regime);
        self
    }

    /// The same requirement for the subject `subject`.
    #[must_use]
    pub fn with_subject(mut self, subject: Subject) -> Self {
        self.subject = Some(subject);
        self
    }

    /// The same requirement admitting only these bases.
    #[must_use]
    pub fn with_bases(mut self, bases: impl IntoIterator<Item = Basis>) -> Self {
        self.bases = bases.into_iter().collect();
        self
    }

    /// The same requirement admitting a law carried to the target population.
    #[must_use]
    pub fn allowing_transport(mut self) -> Self {
        self.allow_transported = true;
        self
    }

    /// The class of reading required.
    #[must_use]
    pub const fn kind(&self) -> ReadingKind {
        self.kind
    }

    /// The regime required, when one is named.
    #[must_use]
    pub const fn regime(&self) -> Option<&Regime> {
        self.regime.as_ref()
    }

    /// The coupling required, when one is named.
    #[must_use]
    pub const fn coupling(&self) -> Option<&SemanticDigest> {
        self.coupling.as_ref()
    }

    /// The subject required, when one is named.
    #[must_use]
    pub const fn subject(&self) -> Option<Subject> {
        self.subject
    }

    /// The bases admitted; empty admits every basis.
    #[must_use]
    pub fn bases(&self) -> &[Basis] {
        &self.bases
    }

    /// Whether a law carried to another population is admitted.
    #[must_use]
    pub const fn allows_transport(&self) -> bool {
        self.allow_transported
    }
}
