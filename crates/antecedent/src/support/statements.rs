//! Operation statements: what each operation the compiler lowers states, written beside it.
//!
//! A unit's claim is composed from the statements of the operations its recipe runs, never
//! written per unit (ADR 0034). The operations that state something are the route cells of
//! `route_lowerings!`, the estimators a recipe admits ([`crate::EstimatorId`]), the
//! constructions ([`super::Construction`]), the graphless routes ([`super::GraphlessRoute`]),
//! the capability units a lowering row names and the raw native products. Each statement
//! sits next to the code of its operation. An estimator without a statement states its
//! variant doc.
//!
//! `scripts/check_claims.py` reads the statements and composes a unit's claim from the
//! statements of the operations its recipe runs (`assurance/support/generated/*.toml`). It
//! generates the scope from the recipe and the refusal prose from the typed refusals: the
//! recipe refusals of the neighbouring coordinates and the details a statement names under
//! `refuses`, whose text is `contract/reason_details.toml`. A statement never decides support.
//!
//! A statement expands to a constant that names its operation, its qualifiers and the
//! refusal details it cites, so a statement about an operation or a detail that no longer
//! exists does not compile. It holds no data at run time.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

/// State what an operation claims.
///
/// ```text
/// statement! {
///     operation: RouteCell::StaticAteDag,
///     when: [SupportInference::Bayesian],   // optional: the coordinates the statement is about
///     estimand: "...",                      // optional
///     applies: "...",                       // optional: the population or design it is about
///     states: "...",                        // what the operation computes and its limits
///     theorem: "...",                       // optional, as are the fields below
///     reference: "...",
///     guarantee: "...",
///     graph_class: "...",
///     question: "...",
///     closed_question: "...",
///     refuses: [reason_details::family::DETAIL],
/// }
/// ```
///
/// `when` restricts the statement to the coordinates whose axes take one of the listed values
/// (values of one axis are alternatives, different axes all hold). The fields keep this order.
macro_rules! statement {
    (
        operation: $operation:expr,
        $(when: [$($when:expr),+ $(,)?],)?
        $(estimand: $estimand:literal,)?
        $(applies: $applies:literal,)?
        states: $states:literal,
        $(theorem: $theorem:literal,)?
        $(reference: $reference:literal,)?
        $(guarantee: $guarantee:literal,)?
        $(graph_class: $graph_class:literal,)?
        $(question: $question:literal,)?
        $(closed_question: $closed_question:literal,)?
        $(refuses: [$($refuses:expr),+ $(,)?],)?
    ) => {
        const _: () = {
            let _ = $operation;
            $($(let _ = $when;)+)?
            $($(let _: &str = $refuses;)+)?
            let _: &str = $states;
            $(let _: &str = $estimand;)?
            $(let _: &str = $applies;)?
            $(let _: &str = $theorem;)?
            $(let _: &str = $reference;)?
            $(let _: &str = $guarantee;)?
            $(let _: &str = $graph_class;)?
            $(let _: &str = $question;)?
            $(let _: &str = $closed_question;)?
        };
    };
}
pub(crate) use statement;
