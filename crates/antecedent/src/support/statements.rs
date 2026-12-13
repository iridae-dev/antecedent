//! Operation statements: what each operation the compiler runs states, written beside it.
//!
//! A unit's claim is composed from the statements of the operations its recipe runs, never
//! written per unit or per route cell. Only operations state something: an
//! estimator ([`crate::EstimatorId`]), an identification step ([`crate::IdentifierId`]), a
//! structure-source step ([`super::SupportStructure`]: an accepted review or a graph
//! posterior), a refuter suite ([`crate::RefuteSuite`]), a construction
//! ([`super::Construction`]), a graphless procedure ([`super::GraphlessRoute`]), the operation
//! of a compiled capability route (`PlanRoute`) and a raw native product. Each statement sits
//! next to the code of its operation. An estimator or identification step without a statement
//! states its variant doc.
//!
//! `scripts/check_claims.py` reads the statements and composes a unit's claim from the
//! statements of the operations its recipe runs (`assurance/support/generated/*.toml` and the
//! identifier each cell's execution recorded). Everything else in a claim is derived: the
//! estimand and scope from the recipe, the refusal prose from the typed refusals (the recipe
//! refusals of the neighbouring coordinates and the details a statement names under `refuses`,
//! whose text is `contract/reason_details.toml`), the reference from the provenance records and
//! the guarantee from the unit id. A statement never decides support and never states the
//! evidence standing of a unit; the records hold that.
//!
//! A statement expands to a constant that names its operation, its qualifier and the refusal
//! details it cites, so a statement about an operation or a detail that no longer exists does
//! not compile. It holds no data at run time.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// State what an operation does and assumes.
///
/// ```text
/// statement! {
///     operation: EstimatorId::Aipw,
///     when: [SupportInference::Bayesian],   // optional, estimators only: under this inference
///     states: "...",                        // what the operation does and assumes
///     closed_question: "...",               // optional
///     refuses: [reason_details::family::DETAIL],
/// }
/// ```
///
/// `when` names the inference values a statement of an estimator is about; no other operation
/// is qualified. `specification` names one operation of the ADR 0049 table; the macro reads
/// the specification admission reads, and does not copy it. The fields keep this order.
macro_rules! statement {
    (
        operation: $operation:expr,
        $(when: [$($when:expr),+ $(,)?],)?
        states: $states:literal,
        $(closed_question: $closed_question:literal,)?
        $(refuses: [$($refuses:expr),+ $(,)?],)?
        $(specification: $specification:expr,)?
    ) => {
        const _: () = {
            let _ = $operation;
            $($(let _: $crate::support::SupportInference = $when;)+)?
            $($(let _: &str = $refuses;)+)?
            let _: &str = $states;
            $(let _: &str = $closed_question;)?
            $(
                let specification: ::antecedent_stats::result_law::TableOperation = $specification;
                let _ = ::antecedent_stats::result_law::TableOperation::specification(specification);
            )?
        };
    };
}

/// The thirteen operations of ADR 0049. Each has one specification, and the statement of a
/// table operation names it rather than restating it.
const OPERATION_TABLE: [::antecedent_stats::result_law::TableOperation; 13] =
    ::antecedent_stats::result_law::TableOperation::ALL;

const _: () = {
    let mut index = 0usize;
    while index < OPERATION_TABLE.len() {
        let _ =
            ::antecedent_stats::result_law::TableOperation::specification(OPERATION_TABLE[index]);
        index += 1;
    }
};
pub(crate) use statement;
