//! The specification of each operation in the table of ADR 0049.
//!
//! One declaration per operation: what it requires, how a missing premise is supplied, and
//! what it does to the reading, alignment and standing of its output. [`admit`] reads that
//! declaration. It does not consult which producer made the law, and it does not keep a
//! second copy of the requirements.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::admission::{self, KernelCheck, KernelFacts, KernelOp};
use super::declared::{DeclaredLaw, OperationOrigin};
use super::error::Operation;
use super::premise::{Premise, Supply, Unmet};
use super::reading::{Basis, ReadingKind, Subject};
use super::standing::StandingEffect;

/// The operations of ADR 0049, in the order of that record.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum TableOperation {
    /// A law or model carried from a source population to a target.
    Transport,
    /// A law conditioned on recorded evidence.
    Condition,
    /// A model rolled forward under a schedule.
    RollForward,
    /// An observation layer on a latent clock.
    Nowcast,
    /// A declared linear map or counting functional.
    Aggregate,
    /// A joint law projected onto a declared aggregation structure.
    Reconcile,
    /// Laws combined on shared coordinates.
    Stack,
    /// A model-backed law under an intervention.
    Intervene,
    /// An alternate world for units with a recorded factual.
    Counterfactual,
    /// An interval, conformal or the central interval of the law.
    Interval,
    /// A scoped assessment of a law.
    Assess,
    /// A terminal decision.
    Decide,
    /// Shares of a composed result, or attribution of a change.
    Attribute,
}

impl TableOperation {
    /// Every operation, in record order.
    pub const ALL: [Self; 13] = [
        Self::Transport,
        Self::Condition,
        Self::RollForward,
        Self::Nowcast,
        Self::Aggregate,
        Self::Reconcile,
        Self::Stack,
        Self::Intervene,
        Self::Counterfactual,
        Self::Interval,
        Self::Assess,
        Self::Decide,
        Self::Attribute,
    ];

    /// The name in ADR 0049.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Transport => "transport",
            Self::Condition => "condition",
            Self::RollForward => "roll_forward",
            Self::Nowcast => "nowcast",
            Self::Aggregate => "aggregate",
            Self::Reconcile => "reconcile",
            Self::Stack => "stack",
            Self::Intervene => "intervene",
            Self::Counterfactual => "counterfactual",
            Self::Interval => "interval",
            Self::Assess => "assess",
            Self::Decide => "decide",
            Self::Attribute => "attribute",
        }
    }

    /// The specification admission reads.
    #[must_use]
    pub const fn specification(self) -> &'static OperationSpec {
        match self {
            Self::Transport => &TRANSPORT,
            Self::Condition => &CONDITION,
            Self::RollForward => &ROLL_FORWARD,
            Self::Nowcast => &NOWCAST,
            Self::Aggregate => &AGGREGATE,
            Self::Reconcile => &RECONCILE,
            Self::Stack => &STACK,
            Self::Intervene => &INTERVENE,
            Self::Counterfactual => &COUNTERFACTUAL,
            Self::Interval => &INTERVAL,
            Self::Assess => &ASSESS,
            Self::Decide => &DECIDE,
            Self::Attribute => &ATTRIBUTE,
        }
    }
}

/// What a missing premise is, as data on the specification.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PremiseSpec {
    /// Stable name of the premise within its operation.
    pub id: &'static str,
    /// How the premise can be supplied.
    pub supply: Supply,
    /// The part admission can decide from the declaration alone.
    pub check: Option<Check>,
}

/// A requirement admission decides from the declaration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Check {
    /// The law declares this operation.
    Declares(Operation),
    /// The law declares one of these operations.
    AnyDeclared(&'static [Operation]),
    /// The law is model-backed.
    ModelBacked,
    /// The law has this reading.
    Reading(ReadingKind),
    /// The law is about this subject.
    Subject(Subject),
    /// The randomness of the law is this basis.
    Basis(Basis),
}

/// What the operation does to the reading of its output.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum ReadingChange {
    /// The input's reading.
    Unchanged,
    /// Observational when the schedule is empty, interventional when it is not.
    Schedule,
    /// Interventional.
    Interventional,
    /// Counterfactual.
    Counterfactual,
    /// The output is not a law.
    NotALaw,
    /// The operation is terminal.
    Terminal,
}

impl ReadingChange {
    /// Stable name of the reading effect.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unchanged => "unchanged",
            Self::Schedule => "schedule",
            Self::Interventional => "interventional",
            Self::Counterfactual => "counterfactual",
            Self::NotALaw => "not_a_law",
            Self::Terminal => "terminal",
        }
    }
}

/// What the operation does to alignment.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum AlignmentChange {
    /// The output keeps the input's key.
    Kept,
    /// The output's key is derived from the input.
    Derived,
    /// The output draws a new key.
    Fresh,
    /// A new draw-index key.
    NewDrawIndex,
    /// The factual and the alternate world share rows.
    SharedRows,
}

impl AlignmentChange {
    /// Stable name of the alignment effect.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Kept => "kept",
            Self::Derived => "derived",
            Self::Fresh => "fresh",
            Self::NewDrawIndex => "new_draw_index",
            Self::SharedRows => "shared_rows",
        }
    }
}

/// The standing the output carries on its own, apart from what happens to the input's.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum OutputStanding {
    /// Exact where the form is exact.
    Exact,
    /// Conditional on the model.
    ModelConditional,
    /// No measurement at the new coordinate.
    NotMeasured,
    /// No coverage claim.
    NoCoverage,
    /// An attestation at the named scope only.
    Attests,
    /// A terminal result.
    Terminal,
}

impl OutputStanding {
    /// Stable name of the output standing.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::ModelConditional => "model_conditional",
            Self::NotMeasured => "not_measured",
            Self::NoCoverage => "no_coverage",
            Self::Attests => "attests",
            Self::Terminal => "terminal",
        }
    }
}

/// What the operation does to its output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Effect {
    /// The reading of the output.
    pub reading: ReadingChange,
    /// The alignment of the output.
    pub alignment: AlignmentChange,
    /// What happens to the standing of a statement passed through.
    pub standing: StandingEffect,
    /// The standing the output carries on its own.
    pub output: OutputStanding,
}

/// One way an operation can be asked. Interval has two; every other operation has one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpecGroup {
    /// Empty for the operation's only group; `conformal` or `model_based` for an interval.
    pub name: &'static str,
    /// The premises, in the order of ADR 0049.
    pub premises: &'static [PremiseSpec],
    /// What the group does to its output.
    pub effect: Effect,
}

/// The specification of one operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OperationSpec {
    /// The operation.
    pub operation: TableOperation,
    /// Its groups. The first is the one [`admit`] reads.
    pub groups: &'static [SpecGroup],
}

const fn premise(id: &'static str, supply: Supply, check: Option<Check>) -> PremiseSpec {
    PremiseSpec { id, supply, check }
}

const fn effect(
    reading: ReadingChange,
    alignment: AlignmentChange,
    standing: StandingEffect,
    output: OutputStanding,
) -> Effect {
    Effect { reading, alignment, standing, output }
}

const fn group(name: &'static str, premises: &'static [PremiseSpec], effect: Effect) -> SpecGroup {
    SpecGroup { name, premises, effect }
}

const TRANSPORT: OperationSpec = OperationSpec {
    operation: TableOperation::Transport,
    groups: &[group(
        "",
        &[
            premise("target_data_missing", Supply::Evidence, None),
            premise("non_transportability", Supply::Evidence, None),
            premise("member_unidentified", Supply::Assume, None),
            premise("outside_support", Supply::Assume, None),
            premise("units_or_clock", Supply::Assume, None),
        ],
        effect(
            ReadingChange::Unchanged,
            AlignmentChange::Derived,
            StandingEffect::Breaks,
            OutputStanding::NotMeasured,
        ),
    )],
};

const CONDITION: OperationSpec = OperationSpec {
    operation: TableOperation::Condition,
    groups: &[group(
        "",
        &[
            premise(
                "conditional_law",
                Supply::Assume,
                Some(Check::Declares(Operation::ConditionalLaw)),
            ),
            premise("intervened_evidence", Supply::None, None),
            premise("other_population", Supply::Derive, None),
            premise("indicator_as_construct", Supply::Assume, None),
            premise("aggregate_without_likelihood", Supply::Assume, None),
            premise("impossible_evidence", Supply::None, None),
        ],
        effect(
            ReadingChange::Unchanged,
            AlignmentChange::Derived,
            StandingEffect::Preserves,
            OutputStanding::Exact,
        ),
    )],
};

const ROLL_FORWARD: OperationSpec = OperationSpec {
    operation: TableOperation::RollForward,
    groups: &[group(
        "",
        &[
            premise("model", Supply::Assume, Some(Check::ModelBacked)),
            premise("initial_state", Supply::Derive, None),
            premise("temporal_structure", Supply::Assume, None),
            premise("history_or_domain", Supply::Evidence, None),
        ],
        effect(
            ReadingChange::Schedule,
            AlignmentChange::NewDrawIndex,
            StandingEffect::Preserves,
            OutputStanding::ModelConditional,
        ),
    )],
};

const NOWCAST: OperationSpec = OperationSpec {
    operation: TableOperation::Nowcast,
    groups: &[group(
        "",
        &[
            premise("model", Supply::Assume, Some(Check::ModelBacked)),
            premise("window_off_clock", Supply::None, None),
            premise("ragged_edge", Supply::Assume, None),
        ],
        effect(
            ReadingChange::Unchanged,
            AlignmentChange::Derived,
            StandingEffect::Preserves,
            OutputStanding::Exact,
        ),
    )],
};

const AGGREGATE: OperationSpec = OperationSpec {
    operation: TableOperation::Aggregate,
    groups: &[group(
        "",
        &[
            premise("linear_map", Supply::Derive, Some(Check::Declares(Operation::LinearMap))),
            premise("mixed_units_or_partition", Supply::Assume, None),
        ],
        effect(
            ReadingChange::Unchanged,
            AlignmentChange::Kept,
            StandingEffect::Preserves,
            OutputStanding::Exact,
        ),
    )],
};

const RECONCILE: OperationSpec = OperationSpec {
    operation: TableOperation::Reconcile,
    groups: &[group(
        "",
        &[
            premise("linear_map", Supply::Derive, Some(Check::Declares(Operation::LinearMap))),
            premise("rank_deficient", Supply::None, None),
            premise("error_rows_overlap", Supply::Evidence, None),
            premise("counts_as_minimum_trace", Supply::Derive, None),
            premise("readings_differ", Supply::None, None),
        ],
        effect(
            ReadingChange::Unchanged,
            AlignmentChange::Derived,
            StandingEffect::Breaks,
            OutputStanding::Exact,
        ),
    )],
};

const STACK: OperationSpec = OperationSpec {
    operation: TableOperation::Stack,
    groups: &[group(
        "",
        &[
            premise("coordinates_or_reading", Supply::None, None),
            premise("validation_overlaps_fit", Supply::Evidence, None),
            premise("weights_across_populations", Supply::Assume, None),
        ],
        effect(
            ReadingChange::Unchanged,
            AlignmentChange::Derived,
            StandingEffect::Breaks,
            OutputStanding::ModelConditional,
        ),
    )],
};

const INTERVENE: OperationSpec = OperationSpec {
    operation: TableOperation::Intervene,
    groups: &[group(
        "",
        &[
            premise(
                "intervention_law",
                Supply::Assume,
                Some(Check::Declares(Operation::InterventionLaw)),
            ),
            premise("not_identified", Supply::Assume, None),
        ],
        effect(
            ReadingChange::Interventional,
            AlignmentChange::Fresh,
            StandingEffect::Preserves,
            OutputStanding::Exact,
        ),
    )],
};

const COUNTERFACTUAL: OperationSpec = OperationSpec {
    operation: TableOperation::Counterfactual,
    groups: &[group(
        "",
        &[
            premise("model", Supply::Assume, Some(Check::ModelBacked)),
            premise("coupling", Supply::Assume, None),
            premise("units", Supply::None, None),
        ],
        effect(
            ReadingChange::Counterfactual,
            AlignmentChange::SharedRows,
            StandingEffect::Preserves,
            OutputStanding::ModelConditional,
        ),
    )],
};

const INTERVAL_PREDICTOR: [Operation; 2] = [Operation::Mean, Operation::Quantile];
const INTERVAL_DISTRIBUTION: [Operation; 2] = [Operation::Quantile, Operation::Cdf];

const INTERVAL: OperationSpec = OperationSpec {
    operation: TableOperation::Interval,
    groups: &[
        group(
            "conformal",
            &[
                premise("predictor", Supply::Assume, Some(Check::AnyDeclared(&INTERVAL_PREDICTOR))),
                premise("calibration_overlaps_fit", Supply::Evidence, None),
                premise("calibration_regime", Supply::Assume, None),
                premise("calibration_population", Supply::Assume, None),
                premise("exchangeability", Supply::Assume, None),
                premise("coverage_record", Supply::None, None),
            ],
            effect(
                ReadingChange::Unchanged,
                AlignmentChange::Derived,
                StandingEffect::Breaks,
                OutputStanding::NotMeasured,
            ),
        ),
        group(
            "model_based",
            &[premise(
                "quantile_or_cdf",
                Supply::None,
                Some(Check::AnyDeclared(&INTERVAL_DISTRIBUTION)),
            )],
            effect(
                ReadingChange::Unchanged,
                AlignmentChange::Kept,
                StandingEffect::Unmeasurable,
                OutputStanding::NoCoverage,
            ),
        ),
    ],
};

const ASSESS: OperationSpec = OperationSpec {
    operation: TableOperation::Assess,
    groups: &[group(
        "",
        &[
            premise("regime_unrealised", Supply::Assume, None),
            premise("fit_undeclared", Supply::None, None),
        ],
        effect(
            ReadingChange::NotALaw,
            AlignmentChange::Kept,
            StandingEffect::Unmeasurable,
            OutputStanding::Attests,
        ),
    )],
};

const DECIDE: OperationSpec = OperationSpec {
    operation: TableOperation::Decide,
    groups: &[group(
        "",
        &[
            premise(
                "observational_outcome",
                Supply::Assume,
                Some(Check::Reading(ReadingKind::Interventional)),
            ),
            premise("subject", Supply::None, Some(Check::Subject(Subject::Outcome))),
            premise("predictive_basis", Supply::Assume, Some(Check::Basis(Basis::Predictive))),
            premise("parameter_posterior", Supply::Derive, None),
            premise("initial_state_family", Supply::Assume, None),
            premise("marginals_for_a_joint", Supply::Assume, None),
            premise("other_population", Supply::Derive, None),
            premise("cross_world", Supply::Assume, None),
        ],
        effect(
            ReadingChange::Terminal,
            AlignmentChange::Kept,
            StandingEffect::Preserves,
            OutputStanding::Terminal,
        ),
    )],
};

const ATTRIBUTE: OperationSpec = OperationSpec {
    operation: TableOperation::Attribute,
    groups: &[group(
        "",
        &[premise("layer_absent", Supply::None, None)],
        effect(
            ReadingChange::NotALaw,
            AlignmentChange::Kept,
            StandingEffect::Unmeasurable,
            OutputStanding::NoCoverage,
        ),
    )],
};

/// Admit `law` to `operation`, reading the operation's first group.
///
/// # Errors
/// Each declaration requirement the law does not meet, with the supply the specification
/// states for that premise.
pub fn admit(operation: TableOperation, law: &DeclaredLaw) -> Result<(), Vec<Unmet>> {
    let facts = facts_of(law);
    let unmet = collect(&operation.specification().groups[0], law, facts);
    if admission::admits(kernel_op(operation), facts) && unmet.is_empty() {
        Ok(())
    } else {
        Err(unmet)
    }
}

/// Admit `law` to the named group of `operation`.
///
/// An interval is `conformal` or `model_based`. Every other operation has one group, named
/// `""`.
///
/// # Errors
/// As [`admit`], when the group is part of the specification.
///
/// # Panics
/// If `group` is not a group of the specification. The closed list is the specification.
pub fn admit_group(
    operation: TableOperation,
    group: &str,
    law: &DeclaredLaw,
) -> Result<(), Vec<Unmet>> {
    let spec = operation.specification();
    let Some(group) = spec.groups.iter().find(|candidate| candidate.name == group) else {
        panic!("`{group}` is not a group of {}", operation.name());
    };
    let facts = facts_of(law);
    let unmet = collect(group, law, facts);
    if unmet.is_empty() { Ok(()) } else { Err(unmet) }
}

fn collect(group: &SpecGroup, law: &DeclaredLaw, facts: KernelFacts) -> Vec<Unmet> {
    let mut unmet = Vec::new();
    for premise in group.premises {
        let Some(check) = premise.check else { continue };
        let Some(kind) = kernel_check(check) else { continue };
        if admission::check_fails(kind, facts) {
            unmet.push(Unmet { premise: missed(check, law), supply: premise.supply });
        }
    }
    unmet
}

fn kernel_op(operation: TableOperation) -> KernelOp {
    match operation {
        TableOperation::Transport => KernelOp::Transport,
        TableOperation::Condition => KernelOp::Condition,
        TableOperation::RollForward => KernelOp::RollForward,
        TableOperation::Nowcast => KernelOp::Nowcast,
        TableOperation::Aggregate => KernelOp::Aggregate,
        TableOperation::Reconcile => KernelOp::Reconcile,
        TableOperation::Stack => KernelOp::Stack,
        TableOperation::Intervene => KernelOp::Intervene,
        TableOperation::Counterfactual => KernelOp::Counterfactual,
        TableOperation::Interval => KernelOp::Interval,
        TableOperation::Assess => KernelOp::Assess,
        TableOperation::Decide => KernelOp::Decide,
        TableOperation::Attribute => KernelOp::Attribute,
    }
}

fn kernel_check(check: Check) -> Option<KernelCheck> {
    match check {
        Check::Declares(Operation::ConditionalLaw) => Some(KernelCheck::ConditionalLaw),
        Check::Declares(Operation::InterventionLaw) => Some(KernelCheck::InterventionLaw),
        Check::Declares(Operation::LinearMap) => Some(KernelCheck::LinearMap),
        Check::AnyDeclared(operations) if operations == [Operation::Mean, Operation::Quantile] => {
            Some(KernelCheck::MeanOrQuantile)
        }
        Check::AnyDeclared(operations) if operations == [Operation::Quantile, Operation::Cdf] => {
            Some(KernelCheck::QuantileOrCdf)
        }
        Check::ModelBacked => Some(KernelCheck::ModelBacked),
        Check::Reading(ReadingKind::Interventional) => Some(KernelCheck::ReadingInterventional),
        Check::Subject(Subject::Outcome) => Some(KernelCheck::SubjectOutcome),
        Check::Basis(Basis::Predictive) => Some(KernelCheck::BasisPredictive),
        Check::Declares(_)
        | Check::AnyDeclared(_)
        | Check::Reading(_)
        | Check::Subject(_)
        | Check::Basis(_) => None,
    }
}

fn facts_of(law: &DeclaredLaw) -> KernelFacts {
    KernelFacts {
        conditional_law: law.declares(Operation::ConditionalLaw),
        intervention_law: law.declares(Operation::InterventionLaw),
        linear_map: law.declares(Operation::LinearMap),
        mean: law.declares(Operation::Mean),
        quantile: law.declares(Operation::Quantile),
        cdf: law.declares(Operation::Cdf),
        model_backed: matches!(law.origin(), OperationOrigin::ModelBacked),
        reading_interventional: law.declaration().reading().kind() == ReadingKind::Interventional,
        subject_outcome: law.declaration().subject() == Subject::Outcome,
        basis_predictive: law.declaration().basis() == Basis::Predictive,
    }
}

fn missed(check: Check, law: &DeclaredLaw) -> Premise {
    match check {
        Check::Declares(operation) => Premise::OperationDeclared(operation),
        Check::AnyDeclared(operations) => Premise::OperationDeclared(
            operations.first().copied().unwrap_or(Operation::ConditionalLaw),
        ),
        Check::ModelBacked => Premise::OperationDeclared(Operation::ConditionalLaw),
        Check::Reading(required) => {
            Premise::Reading { required, found: law.declaration().reading().kind() }
        }
        Check::Subject(required) => {
            Premise::Subject { required, found: law.declaration().subject() }
        }
        Check::Basis(_required) => Premise::Basis { found: law.declaration().basis() },
    }
}

#[cfg(test)]
mod tests {
    use antecedent_core::SemanticDigest;

    use super::super::ResultLaw;
    use super::super::alignment::Independence;
    use super::super::coordinates::{ColumnCoordinate, Coordinates, QuantityCoordinates, Regime};
    use super::super::declaration::{LawDeclaration, LawParts, ProviderSource};
    use super::super::declared::{DeclaredLaw, OperationOrigin};
    use super::super::error::Operation;
    use super::super::gaussian::{GaussianLaw, MomentsLaw, NormalityBasis};
    use super::super::premise::{Premise, Supply};
    use super::super::product::{BetaFactor, ProductFactor, ProductLaw};
    use super::super::reading::{Basis, Reading, ReadingKind, Subject};
    use super::TableOperation;
    use crate::result_law::specification::{admit, admit_group};

    const ADR: [&str; 13] = [
        "transport",
        "condition",
        "roll_forward",
        "nowcast",
        "aggregate",
        "reconcile",
        "stack",
        "intervene",
        "counterfactual",
        "interval",
        "assess",
        "decide",
        "attribute",
    ];

    fn digest(tag: u8) -> SemanticDigest {
        SemanticDigest::from_bytes([tag; 32])
    }

    fn declared(law: ResultLaw, origin: OperationOrigin) -> DeclaredLaw {
        let quantity = QuantityCoordinates {
            population: digest(1),
            regime: Regime::observed(),
            horizon: digest(3),
            functional: digest(4),
            units: digest(5),
        };
        let declaration = LawDeclaration::new(LawParts {
            declaration: digest(6),
            coordinates: Coordinates::uniform(ColumnCoordinate::new(quantity)),
            provider: digest(7),
            source: ProviderSource::Native { mechanism_version: digest(8) },
            reading: Reading::Observational,
            subject: Subject::Outcome,
            basis: Basis::Predictive,
            evidence: super::super::obligation::LawEvidence::declared(vec![digest(9)]),
        })
        .expect("declaration");
        DeclaredLaw::new(law, declaration, origin).expect("declared")
    }

    fn moments() -> DeclaredLaw {
        let law = ResultLaw::Moments(MomentsLaw::new(vec![0.0], &[1.0]).expect("moments"));
        declared(law, OperationOrigin::Form)
    }

    fn product() -> DeclaredLaw {
        let factor = ProductFactor::Beta(BetaFactor::new(2.0, 2.0).expect("beta"));
        let independence = Independence::from_evidence(digest(2));
        let law =
            ResultLaw::Product(ProductLaw::new(vec![factor], &independence).expect("product"));
        declared(law, OperationOrigin::Form)
    }

    fn gaussian(origin: OperationOrigin) -> DeclaredLaw {
        let law = ResultLaw::Gaussian(
            GaussianLaw::new(vec![0.0], &[1.0], NormalityBasis::DeclaredModelLaw).expect("normal"),
        );
        declared(law, origin)
    }

    #[test]
    fn the_closed_list_matches_adr_0049_and_every_operation_has_a_specification() {
        let names = TableOperation::ALL.map(TableOperation::name);
        assert_eq!(names, ADR);
        for operation in TableOperation::ALL {
            let spec = operation.specification();
            assert_eq!(spec.operation, operation);
            assert!(!spec.groups.is_empty(), "{}", operation.name());
            for group in spec.groups {
                assert!(!group.premises.is_empty(), "{} {}", operation.name(), group.name);
                let mut seen = Vec::new();
                for premise in group.premises {
                    assert!(!seen.contains(&premise.id), "repeated {}", premise.id);
                    seen.push(premise.id);
                }
            }
        }
        let interval = TableOperation::Interval.specification();
        assert_eq!(
            interval.groups.iter().map(|group| group.name).collect::<Vec<_>>(),
            ["conformal", "model_based"]
        );
        for operation in TableOperation::ALL {
            if operation == TableOperation::Interval {
                continue;
            }
            assert_eq!(operation.specification().groups.len(), 1, "{}", operation.name());
        }
    }

    #[test]
    fn admission_reads_the_specification_supply() {
        // A product declares no linear map. The specification supplies that premise by
        // derivation; the form's own missing-operation supply does not.
        let unmet = admit(TableOperation::Aggregate, &product()).expect_err("no linear map");
        assert!(unmet.iter().any(|item| {
            item.premise == Premise::OperationDeclared(Operation::LinearMap)
                && item.supply == Supply::Derive
        }));
        assert!(admit(TableOperation::Aggregate, &moments()).is_ok());

        // A model-based interval needs a quantile or a CDF, and nothing supplies one for
        // moments. A conformal interval reads the declared mean, which moments have.
        let unmet = admit_group(TableOperation::Interval, "model_based", &moments())
            .expect_err("no distribution");
        assert!(unmet.iter().any(|item| {
            item.premise == Premise::OperationDeclared(Operation::Quantile)
                && item.supply == Supply::None
        }));
        assert!(admit(TableOperation::Interval, &moments()).is_ok());

        // Condition and intervene read the operations only a model declares.
        let form = gaussian(OperationOrigin::Form);
        let model = gaussian(OperationOrigin::ModelBacked);
        let unmet = admit(TableOperation::Condition, &form).expect_err("no conditional law");
        assert_eq!(unmet[0].supply, Supply::Assume);
        assert!(admit(TableOperation::Condition, &model).is_ok());
        assert!(admit(TableOperation::Intervene, &form).is_err());
        assert!(admit(TableOperation::Intervene, &model).is_ok());

        // A decision reads the interventional reading the specification requires.
        let unmet = admit(TableOperation::Decide, &moments()).expect_err("observational");
        assert!(unmet.iter().any(|item| {
            matches!(item.premise, Premise::Reading { required: ReadingKind::Interventional, .. })
                && item.supply == Supply::Assume
        }));
    }
}
