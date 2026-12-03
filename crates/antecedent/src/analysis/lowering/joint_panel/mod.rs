//! Joint-panel family lowering: every prepared joint-panel handle carries a lowered program.
//!
//! The joint-panel families prepare through their own entry points, not through
//! `Study::compile`, and lower to the same six layers through `JointPanelLoweredParts`, which
//! names the program cell by its `JointPanelRoute`:
//!
//! - `response`: a fitted joint panel response (`JointPanelResponse`) and a response under a
//!   time-varying mechanism (`JointPanelTimeVarying`);
//! - `imputation`: a response pooled over multiply imputed completed panels
//!   (`JointPanelImputation`);
//! - `search`: program search over a fitted response (`JointPanelProgramSearch`) and held-out
//!   program selection (`JointPanelProgramSelection`);
//! - `experiment`: an experiment conditioning a panel or design law, and the decision and
//!   next-study value read from the conditioned law (`JointPanelExperiment`);
//! - `design`: a design-native joint functional (`JointDesign`).
//!
//! A lowering reads declarations and quotes only: it does not fit, sample, search, impute or
//! encode an artifact, and takes no admission lease. It grants no scientific support: a fitted
//! response stays conditional on the specified panel model unless a retained design proof
//! identifies the target. The support status it records comes from the route's capability unit
//! (`analysis::joint_panel::compiled::support_status`) and does not enter the program identity.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) mod design;
pub(crate) mod experiment;
pub(crate) mod imputation;
pub(crate) mod response;
pub(crate) mod search;

// What each capability route this family lowers states. A capability unit's claim is composed
// from the statements of the routes that run under it (ADR 0034).

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointDesign,
    states: "Which intervals of a joint-response result are reported with a calibration \
        statement, and inside which measured conditions? Estimand: A prespecified linear contrast \
        of the design's targets; the value of the selected program; the four Shapley \
        contributions of a population change; a contrast of the target worlds after an \
        experiment. Graph: Not applicable: each reading rests on a compiled design proof \
        (assignment, history, instrument, cohort or donor premises) retained by its result. \
        Scope: The population, sampling unit and target kind the compiled design retains; a local \
        or structural effect is never read as a population mean. Five readings publish a 95% \
        interval or simultaneous region together with the calibration key the result derives for \
        it: a prespecified contrast of a compiled native design, the held-out value of a selected \
        program (randomized and structural), the four contributions of a population reference \
        decomposition, and a contrast after an experiment update. The key names the procedure, \
        estimator, target, inference mode, prior model and interval construction, counts the \
        independent units behind the fit and its resampling or posterior size; it is resolved \
        against the shipped coverage records, so a reading at another level, on another \
        construction, outside the measured sample-size range, below the measured resampling or \
        posterior size, or outside the support condition reports not_measured or \
        outside_measured_scope and is never labelled calibrated. The caller supplies no record. \
        Each construction is checked against an interval computed independently from the \
        published law; coverage is an annotation measured by the calibration groups named in \
        parity/calibration_routes.toml. Bayesian readings are posterior statements under the \
        declared model. Publishes an interval; nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointPanelExperiment,
    states: "An independent experiment conditioning a joint panel or design law, and the decision \
        and next-study value read from the conditioned law. Conditional on the declared joint \
        panel model, its program worlds and its channels; readings are model-conditional and \
        intervals carry the calibration of their own measured scope only. Nothing beyond the \
        estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointPanelImputation,
    states: "A joint panel response pooled over multiply imputed completed panels. Conditional on \
        the declared joint panel model, its program worlds and its channels; readings are \
        model-conditional and intervals carry the calibration of their own measured scope \
        only. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointPanelProgramSearch,
    states: "A search for the best program over a fitted joint panel response. Conditional on the \
        declared joint panel model, its program worlds and its channels; readings are model- \
        conditional and intervals carry the calibration of their own measured scope only. \
        Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointPanelProgramSelection,
    states: "Held-out selection of a program from randomized or instrumented candidates. \
        Conditional on the declared joint panel model, its program worlds and its channels; \
        readings are model-conditional and intervals carry the calibration of their own \
        measured scope only. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointPanelResponse,
    states: "A fitted joint multi-channel panel response over its declared program worlds. \
        Conditional on the declared joint panel model, its program worlds and its channels; \
        readings are model-conditional and intervals carry the calibration of their own \
        measured scope only. Nothing beyond the estimand and scope is claimed.",
}

crate::support::statement! {
    operation: crate::planner::PlanRoute::JointPanelTimeVarying,
    states: "A fitted joint panel response under a piecewise or smooth time-varying mechanism. \
        Conditional on the declared joint panel model, its program worlds and its channels; \
        readings are model-conditional and intervals carry the calibration of their own \
        measured scope only. Nothing beyond the estimand and scope is claimed.",
}
