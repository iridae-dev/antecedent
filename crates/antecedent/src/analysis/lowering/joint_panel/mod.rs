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

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::JOINT_RESPONSE_INTERVAL_READINGS,
    estimand: "A prespecified linear contrast of the design's targets; the value of the selected \
        program; the four Shapley contributions of a population change; a contrast of the target \
        worlds after an experiment.",
    applies: "The population, sampling unit and target kind the compiled design retains; a local \
        or structural effect is never read as a population mean.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "Five readings publish a 95% interval or simultaneous region together with the \
        calibration key the result derives for it: a prespecified contrast of a compiled native \
        design, the held-out value of a selected program (randomized and structural), the four \
        contributions of a population reference decomposition, and a contrast after an experiment \
        update. The key names the procedure, estimator, target, inference mode, prior model and \
        interval construction, counts the independent units behind the fit and its resampling or \
        posterior size, and states the support condition the interval was measured under; it is \
        resolved against the shipped coverage records, so a reading at another level, on another \
        construction, outside the measured sample-size range, below the measured resampling or \
        posterior size, or outside the support condition reports not_measured or \
        outside_measured_scope and is never labelled calibrated. The caller supplies no record. \
        Each construction is checked against an interval computed independently from the \
        published law; coverage is an annotation measured by the calibration groups named in \
        parity/calibration_routes.toml. Bayesian readings are posterior statements under the \
        declared model: their repeated-sampling coverage was measured with every likelihood scale \
        declared at its generating value.",
    reference: "docs/guides/joint-intervention-responses.md",
    guarantee: "interval_reported_with_runtime_derived_calibration_key_calibrated_only_inside_measured_conditions",
    graph_class: "Not applicable: each reading rests on a compiled design proof (assignment, \
        history, instrument, cohort or donor premises) retained by its result.",
    question: "Which intervals of a joint-response result are reported with a calibration \
        statement, and inside which measured conditions?",
}
