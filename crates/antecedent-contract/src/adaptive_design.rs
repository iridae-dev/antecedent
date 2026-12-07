//! The analysis contract of an adaptive experiment and the matrix of
//! procedures the engine supports, closes or carries forward.
//!
//! * [`matrix`]: assignment policy x outcome structure x monitoring strategy
//!   x stopping rule, every cell supported (per inferential paradigm), closed
//!   with a typed refusal, or carried forward with an owner. It is derived from
//!   what each analyzer declares it handles (`analyzers`).
//! * [`declaration`]: the retained analysis contract (assignment-policy
//!   history, realized assignment probabilities, exposure history, outcome
//!   availability, interim analyses, stopping rule), its completeness and
//!   consistency checks, its canonical identity and the paradigm gate.
//! * `choice`: the contract of a choice study (respondents, retained sources, looks, rule), whose
//!   evidence the ledger accounts for row by row.
//! * [`accounting`]: the observations re-used by the interim analyses, held in
//!   the evidence ledger so each observation is counted once.
//!
//! The contract does no statistics. The numerical routes are in
//! `antecedent_stats::adaptive_inference` and `antecedent_estimate`.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

mod accounting;
mod analyzers;
mod choice;
mod declaration;
mod matrix;

fn declaration_refusal(
    code: &'static str,
    detail: &'static str,
    remedy: &'static str,
) -> crate::ExternalRefusal {
    crate::ExternalRefusal::new(code, "declare", detail).with_remedy(remedy)
}

pub use accounting::{INTERIM_REUSE_STAGE, InterimEvidence};
pub use analyzers::{
    ADAPTIVE_ANALYZERS, ADAPTIVE_WEIGHTING, ARM_CONFIDENCE_SEQUENCE, AdaptiveAnalyzer,
    BETA_BERNOULLI_POSTERIOR, CHOICE_POSTERIOR, CHOICE_STOPPING, FIXED_SAMPLE, GROUP_SEQUENTIAL,
    HIERARCHICAL_CHOICE_POSTERIOR, HIERARCHICAL_CHOICE_STOPPING, PARTICIPANT_PROCEDURE,
    POSTERIOR_EXPECTED_LOSS_STOPPING, REPEATED_MEASURES_WEIGHTING,
};
pub use choice::{
    CHOICE_DESIGN_VERSION, ChoiceContractError, ChoiceDesignContract, ChoiceDesignDeclaration,
    ChoiceEvidence, ChoiceLook, ChoiceRespondent, MAX_CHOICE_CONTRACT_OPTIONS,
    MAX_CHOICE_RESPONDENTS, MAX_CHOICE_SOURCES, MAX_CHOICES_PER_RESPONDENT, RetainedChoiceProof,
    RetainedChoiceSource,
};
pub use declaration::{
    ADAPTIVE_DESIGN_VERSION, AdaptiveContractError, AdaptiveDesignContract,
    AdaptiveDesignDeclaration, BoundarySidedness, DelayMechanism, InterimAnalysis,
    MAX_CONTRACT_UNITS, OutcomeAvailability, ParticipantAggregateSource, ParticipantSourceRow,
    PolicyEpoch, RouteAuthorization, SpendingKind, StoppingRuleDeclaration, StoppingSpec,
};
pub use matrix::{
    AssignmentFamily, CellStatus, InferenceParadigm, MonitoringStrategy, OutcomeStructure,
    ProcedureCell, ProcedureComponent, ProcedureRefusal, StoppingRuleKind, procedure_cells,
    procedure_refusal, procedure_status, supported_routes,
};
