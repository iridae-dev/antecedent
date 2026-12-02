//! Lowering of the associational cells: a noncausal association of an outcome with predictors
//! over the rows of a table or the points of one series.
//!
//! Layer one is the association functional keyed by the query's canonical digest, so two
//! association queries that differ in any column, functional or recorded refusal are different
//! programs. Layer two claims no identification: the program describes the observed law and
//! states no causal contrast. When the query follows a causal query that was refused, the
//! refusal's reason code is retained on the layer. Layer three carries the analysis the declared
//! selection rule picked from the outcome scale and the functional (a stratified law, a
//! regression, a correlation or a predictive model), the resampling under the declared sampling
//! design (a row bootstrap for rows, circular blocks for a series) or the Bayesian posterior
//! construction (closed-form Normal-Inverse-Gamma marginals for a Gaussian outcome on independent
//! unweighted rows, the Bayesian bootstrap otherwise), and the held-out folds of a predictive
//! model. Layer four is a single observational source; a decision over an association is refused
//! here, because an association ranks no action. Layer five states that the program fits no
//! quoted adjustment design. Layer six demands an associational claim.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use antecedent_contract::ClaimKind;
use antecedent_core::{
    AssociationQuery, CausalQuery, LikelihoodModel, OrdinaryBayesianLikelihood, Prior,
    ScoreFrequentist, ScoreModel, VariableId,
};
use antecedent_estimate::{
    AssociationSelection, Modality, bayesian_method, count_conjugate_method, select_analysis,
};

use super::LoweringContext;
use super::static_response::{
    CellProgram, RealizationChoice, Resampling, assemble, declared_uncertainty, slot, union,
};
use crate::InferenceMode;
use crate::analysis::execute::RouteInput;
use crate::error::CausalError;
use crate::planner::lowered::{ClaimDemand, FunctionalKind, IdentificationLayer, LoweredProgram};
use crate::planner::statistical::{
    FoldPlan, ModelRole, PosteriorAlgorithm, PosteriorPlan, Realization, ResampleUnit,
    ResamplingMethod, ResamplingPlan,
};

/// Why an association quotes no adjustment-design width.
const ASSOCIATION_WIDTH: &str = "an association fits a stratified law, a correlation or a model \
                                 sized by its selected analysis; none is a quoted adjustment \
                                 design";

fn declaration_error(error: antecedent_core::DeclarationError) -> CausalError {
    CausalError::Compile { message: error.to_string() }
}

/// Lower one cell of this family.
pub(super) fn lower(cx: &LoweringContext<'_>) -> Result<LoweredProgram, CausalError> {
    let (selection, query) = match cx.input {
        Some(RouteInput::AssociationStatic { data, query }) => {
            (select_analysis(data.storage(), query, Modality::CrossSection), query)
        }
        Some(RouteInput::AssociationTemporal { data, query }) => {
            (select_analysis(data.storage(), query, Modality::Series), query)
        }
        _ => return Err(super::not_lowered_by("associational", cx)),
    };
    let CausalQuery::Association(study_query) = &cx.study.query else {
        return Err(super::not_lowered_by("associational", cx));
    };
    if study_query != query {
        return Err(super::not_lowered_by("associational", cx));
    }
    if cx.goal.decision().is_some() || cx.goal.planning().is_some() {
        return Err(crate::compile_reason!(
            "quantity_semantics_mismatch",
            "an association describes the observed law and ranks no action, so a decision or an \
             experiment plan over it is refused. Next attempt: state the intervention as a causal \
             query, or compile the association without a decision"
        ));
    }
    let selection = selection.map_err(CausalError::from)?;
    lower_selected(cx, query, &selection)
}

/// The resampling a frequentist association draws under the declared design.
fn resampling_plan(cx: &LoweringContext<'_>, selection: &AssociationSelection) -> Resampling {
    let replicates = cx.study.settings.bootstrap_replicates;
    if replicates == 0 {
        return Resampling::Off;
    }
    let (method, unit) = match selection.modality {
        Modality::CrossSection => (ResamplingMethod::Bootstrap, ResampleUnit::Row),
        Modality::Series => (ResamplingMethod::BlockBootstrap, ResampleUnit::CalendarBlock),
    };
    Resampling::Plan(ResamplingPlan { method, replicates, unit })
}

/// The statistical realization: a score-based frequentist reading, or the declared posterior
/// construction.
fn realization(
    cx: &LoweringContext<'_>,
    query: &AssociationQuery,
    selection: &AssociationSelection,
) -> Result<RealizationChoice, CausalError> {
    let analysis = selection.analysis.as_str();
    match &cx.study.settings.inference {
        InferenceMode::Frequentist => Ok(RealizationChoice::Override {
            realization: Realization::Frequentist(ScoreFrequentist::new(
                ScoreModel::new(format!("association.{analysis}.{}", selection.modality.as_str()))
                    .map_err(declaration_error)?,
            )),
            posterior: None,
        }),
        InferenceMode::Bayesian(config) => {
            let method = crate::analysis::execute::count_prior_of(config)
                .and_then(|prior| count_conjugate_method(selection, query.weight.is_some(), prior))
                .unwrap_or_else(|| bayesian_method(selection, query.weight.is_some()));
            let prior =
                Prior::new(format!("association.prior.{method}")).map_err(declaration_error)?;
            let likelihood = LikelihoodModel::new(format!("association.{analysis}"))
                .map_err(declaration_error)?;
            let (algorithm, draws) = if method.starts_with("conjugate_") {
                (PosteriorAlgorithm::Conjugate, 0)
            } else {
                (PosteriorAlgorithm::BayesianBootstrap, config.n_draws)
            };
            Ok(RealizationChoice::Override {
                realization: Realization::Bayesian(OrdinaryBayesianLikelihood::new(
                    likelihood,
                    prior.clone(),
                )),
                posterior: Some(PosteriorPlan { algorithm, draws, prior }),
            })
        }
    }
}

fn lower_selected(
    cx: &LoweringContext<'_>,
    query: &AssociationQuery,
    selection: &AssociationSelection,
) -> Result<LoweredProgram, CausalError> {
    let study = cx.study;
    let inputs: Vec<VariableId> = union(&query.predictors, &query.conditioning);
    let models =
        vec![slot(ModelRole::Outcome, selection.analysis.as_str(), &inputs, Some(query.outcome))];
    let folds = selection.folds.map(|folds| FoldPlan {
        folds: folds as usize,
        unit: match selection.modality {
            Modality::CrossSection => ResampleUnit::Row,
            Modality::Series => ResampleUnit::CalendarBlock,
        },
        embargo: None,
    });
    let resampling = match &study.settings.inference {
        InferenceMode::Frequentist => resampling_plan(cx, selection),
        // The posterior carries the uncertainty; no bootstrap is drawn.
        InferenceMode::Bayesian(_) => Resampling::Off,
    };
    assemble(
        cx,
        CellProgram {
            target: super::query_functional(
                study,
                FunctionalKind::Association,
                Some(query.outcome),
            ),
            identification: IdentificationLayer::NotClaimed {
                refusal: query.refused_after.clone(),
            },
            realization: realization(cx, query, selection)?,
            models,
            folds,
            resampling,
            intervenes: false,
            width: ASSOCIATION_WIDTH,
            claim: ClaimDemand {
                uncertainty: declared_uncertainty(&study.settings.inference),
                kind: Some(ClaimKind::Associational),
            },
        },
    )
}

#[cfg(test)]
#[path = "associational_tests.rs"]
mod tests;

/// The lowered program's model slot of an association: the analysis name it fixed.
pub(crate) fn lowered_analysis(program: &LoweredProgram) -> Option<&str> {
    program.statistical().models().first().map(crate::planner::statistical::ModelSlot::family)
}

/// The refusal reason an association program retained, when it follows a refused causal query.
pub(crate) fn retained_refusal(program: &LoweredProgram) -> Option<Arc<str>> {
    match program.identification_layer() {
        IdentificationLayer::NotClaimed { refusal } => refusal.clone(),
        _ => None,
    }
}

// What each capability unit this family lowers states: its claim is composed from this
// statement (ADR 0034).

crate::support::statement! {
    operation: crate::support::units_generated::ASSOCIATION_CONJUGATE_COUNT_POSTERIOR,
    estimand: "P(Y > t) in each cell, the conditional probability of a 0/1 outcome in each cell, \
        or the Poisson rate per unit exposure in each cell.",
    applies: "The units observed in each cell (a stratum of the predictors and conditioning \
        columns crossed), independent and unweighted; a weighted study, a series and a continuous \
        conditional mean are refused with the next attempt.",
    states: "The equal-tailed 95% credible interval of each cell; its coverage under draws from \
        the stated prior is measured by the count_conjugate_measurement groups, and the result \
        keeps the association's not_measured calibration label until a record is earned.",
    theorem: "With a Beta(a, b) prior and k successes in n independent trials, the posterior of \
        the proportion is Beta(a + k, b + n - k), with the equal-tailed credible interval of its \
        quantiles and the beta-binomial posterior predictive. With a Gamma(s, r) prior and counts \
        y_1..y_n over unit exposure, the posterior of the rate is Gamma(s + sum y, r + n) with \
        the negative-binomial predictive. A power prior at discount alpha adds alpha times the \
        source counts.",
    reference: "docs/priors.md",
    guarantee: "closed_form_conjugate_posterior",
    graph_class: "No graph: a descriptive association of the observed columns; a prior never \
        upgrades identification and the result is not an intervention effect.",
    question: "Can the probability that an outcome exceeds a threshold in a cell, a binary \
        outcome's conditional probability, or a count outcome's rate in a cell be answered \
        through analyze or prepare with the closed-form conjugate posterior, credible interval \
        and posterior predictive under a declared, composed or data-selected Beta or Gamma prior?",
}

crate::support::statement! {
    operation: crate::support::units_generated::DATA_DIAGNOSTICS,
    estimand: "Complete and duplicate row counts and finite-sample population skewness and excess \
        kurtosis.",
    applies: "Finite input snapshots and their declared roles.",
    states: "Diagnostic quantities and recommendations are conditional on the supplied data and \
        declared policy. Sampling performance is unmeasured.",
    theorem: "The checked Rust diagnostic engine computes complete and duplicate row counts and \
        finite-sample descriptive moments using its declared deterministic sample.",
    reference: "assurance/verification/provenance/data.diagnostics.toml",
    guarantee: "conditional_descriptive_diagnostic",
    graph_class: "Standalone typed tables",
    question: "Which descriptive properties are present in this table under the supplied \
        diagnostic context?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DATA_DIAGNOSTICS_BATCH,
    estimand: "Ordered table profiles and exact per-member treatment-arm frequencies.",
    applies: "Finite input snapshots and their declared roles.",
    states: "Diagnostic quantities and recommendations are conditional on the supplied data and \
        declared policy. Sampling performance is unmeasured.",
    theorem: "The shared Rust profile is reused only for compatible table and policy inputs. \
        Per-member contexts bind each exact query. Publication requires an ordered sequence of \
        table-backed reports.",
    reference: "assurance/verification/provenance/data.diagnostics_batch.toml",
    guarantee: "conditional_descriptive_diagnostic",
    graph_class: "The producing preparation's declared graph when applicable",
    question: "Which descriptive profiles are present for each member of a prepared batch?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DATA_DIAGNOSTICS_PREPARED,
    estimand: "Complete row counts and declared treatment-arm frequencies with query roles.",
    applies: "Finite input snapshots and their declared roles.",
    states: "Diagnostic quantities and recommendations are conditional on the supplied data and \
        declared policy. Sampling performance is unmeasured.",
    theorem: "The diagnostic engine profiles the retained table and binds the study's exact query \
        roles and treatment contrasts without fitting an estimator.",
    reference: "assurance/verification/provenance/data.diagnostics_prepared.toml",
    guarantee: "conditional_descriptive_diagnostic",
    graph_class: "The producing preparation's declared graph when applicable",
    question: "Which descriptive properties and arm counts are present in the retained study's \
        declared query context?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::DATA_FILE_WEIGHTED_GAUSSIAN,
    estimand: "Weighted Gaussian sufficient statistics and coefficients on the checked two-pass \
        file cohort.",
    applies: "The retained data and target coordinates specified by the checked request.",
    states: "Current scientific evidence is owed for this exact Rust publisher.",
    theorem: "Weighted Gaussian sufficient statistics and coefficients on the checked two-pass \
        file cohort.",
    reference: "assurance/verification/provenance/data.file_weighted_gaussian.toml",
    guarantee: "data_file_weighted_gaussian",
    graph_class: "The checked Rust model, query or source declaration.",
    question: "Weighted Gaussian sufficient statistics and coefficients on the checked two-pass \
        file cohort.",
}

crate::support::statement! {
    operation: crate::support::units_generated::ESTIMATE_TEMPORAL_LINEAR_PREDICTION,
    estimand: "Per lag-aligned row, the fitted intercept plus the fitted slopes times the listed \
        lagged values with the held variable's lags at the level; and the fitted coefficients.",
    applies: "The lag-aligned rows of the one observed series, weighted equally.",
    states: "Point only: no standard error, interval or calibration is computed or claimed. A \
        rank-deficient design, a non-finite value or level, and a held variable outside the \
        listed columns are refused by the kernel. The program polls cancellation before the fit \
        and before the prediction; a cancelled run returns nothing.",
    theorem: "Ordinary least squares of target(t) on an intercept and the listed lagged columns \
        over the lag-aligned rows of one series, then the fitted line evaluated with every lag of \
        the held variable set to the level and every other column at its observed value (textbook \
        regression algebra, written in-repo). The answer is E[target_t | listed lags, variable = \
        level] under the linear fit: an association of the observed series, not do(variable = \
        level). It equals an interventional mean only if the listed columns are a valid \
        adjustment set, the relation is linear and no other listed column descends from the held \
        variable; none of that is checked, and a confounded series gives the association, not the \
        effect.",
    reference: "assurance/verification/provenance/estimate.temporal_linear_prediction.toml",
    guarantee: "exact_least_squares_algebra_point_only",
    graph_class: "None: the program reads no graph and claims no identification; the claim is \
        associational.",
    question: "Under a linear fit of a series' target on listed lagged columns, what is the \
        conditional expectation of the target on each lag-aligned row with every lag of one \
        listed variable held at a level?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_DETECTION_DEPENDENT_PREVALENCE,
    estimand: "Prevalence of the condition (point or bounds).",
    applies: "One population; presence independent of the detection covariate.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "P(D=1) = pi d(c) + (1-pi) f for a presence probability pi independent of c, so pi = \
        (sum D - n f)/(sum d(c) - n f); the variance adds Bernoulli sampling, the declared \
        parameters' covariance and Var(f). A monotone envelope gives each unit the tightest \
        bounds the anchors allow; sum d takes any value between the sums of the two bounds, so \
        [A/G(hi), A/G(lo)] is sharp for the declaration. Refused when the mean detection net of \
        false positives is at or below the floor. NOT inherited: coverage, and any interval over \
        the bounds.",
    reference: "docs/measurement-models.md",
    guarantee: "detection_adjusted_prevalence_point_or_sharp_bounds",
    graph_class: "Not applicable to the correction; a causal reading requires identification of \
        the adjustment set.",
    question: "When the chance of detecting a condition depends on a covariate such as the \
        evidence available for the unit, what is the corrected prevalence, or its sharp bounds \
        when the detection function is only partly declared?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_EXPOSURE_MISCLASSIFICATION,
    estimand: "Exposure shares among cases and controls and the exposure log odds ratio.",
    applies: "One population and regime; error may differ by outcome level and is declared for \
        each level.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "pi_y = (p_y + Sp_y - 1) / (Se_y + Sp_y - 1) within each outcome level y; the \
        exposure odds ratio [pi_1/(1-pi_1)]/[pi_0/(1-pi_0)] is the outcome odds ratio of the \
        exposure under case-control and cohort sampling. Variance is delta-method in the recorded \
        shares and the rates; independent per-level rates add, one shared pair adds its \
        derivatives before they are squared. Refused when the Youden index of either level is at \
        or below the declared minimum or a corrected share leaves (0, 1). NOT inherited: coverage.",
    reference: "docs/measurement-models.md",
    guarantee: "corrected_exposure_odds_ratio_point_with_uncalibrated_delta_method_se",
    graph_class: "Not applicable to the correction; a causal reading requires identification of \
        the adjustment set.",
    question: "With a binary exposure misclassified differently among cases and controls, what \
        are the corrected exposure shares and odds ratio with the validation uncertainty of the \
        rates propagated?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_REPEAT_CODINGS_LATENT_CLASS,
    estimand: "Latent-level prevalences and per-coding response laws.",
    applies: "One population; every unit has every coding; codings share one latent level and are \
        conditionally independent given it.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "P(c) = sum_j pi_j prod_k theta_{k j c_k} with codings conditionally independent \
        given the latent level (an assumption, not tested). Identified up to class order by \
        Kruskal's condition (k-ranks min(J, C^size) of three coding groups sum to at least 2J + \
        2: three codings for two levels), or for two codings of a binary facet by exchangeable \
        codings and a declared law of the lowest level; any other count refuses, as do codings \
        whose class-conditional laws are nearly equal. Fitted by EM from several starts. NOT \
        inherited: coverage, and robustness to dependence between codings.",
    reference: "docs/measurement-models.md",
    guarantee: "latent_class_prevalence_and_response_laws_point_with_uncalibrated_opg_se",
    graph_class: "Not applicable to the correction; a causal reading requires identification of \
        the adjustment set.",
    question: "With repeat codings of a binary or ordinal facet, what are the latent-level \
        prevalences and each coding's error law, treating the codings as replicates?",
}

crate::support::statement! {
    operation: crate::support::units_generated::MEASUREMENT_SOFT_EXPOSURE,
    estimand: "Coefficient of the exposure in a linear outcome model.",
    applies: "One population and regime; the probabilities are calibrated given the covariates.",
    states: "Inference claim interval; nothing beyond the estimand and scope is claimed.",
    theorem: "With X = q + eta, E[eta | q, Z] = 0 and Var(eta | q) = q(1-q), least squares on q \
        is consistent for the coefficient of X and its HC0 variance carries the extra residual \
        variance beta^2 q(1-q). A draw of X from q alone is Berkson noise and attenuates the \
        slope, so imputation draws X given the outcome from a Gaussian outcome model fitted by EM \
        with the probabilities as prior and bootstrapped refits, combined by Rubin's rules (valid \
        when that model is right). The reliability report compares the stated probabilities with \
        repeat codings in bins and never gates. NOT inherited: coverage.",
    reference: "docs/measurement-models.md",
    guarantee: "soft_exposure_coefficient_point_with_uncalibrated_hc0_or_rubin_se",
    graph_class: "Not applicable to the correction; a causal reading requires identification of \
        the adjustment set.",
    question: "With a per-unit probability that the exposure is present, what is the exposure \
        coefficient of a linear outcome model, with the exposure uncertainty accounted for?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREFERENCE_LEARNING_CHOICE_MODEL,
    estimand: "theta_k = beta_k / beta_0 for each learnable parameter with its delta-method \
        standard error and normal interval, the choice consistency lambda with its standard \
        error, the coefficient covariance, the log-likelihood and null log-likelihood, the \
        parameters not learnable, and a measure of parameter points over the declared set with \
        the share of draws dropped outside it.",
    applies: "The decision-makers whose choices are recorded, per decider or pooled under a named \
        assumption; the estimate describes the trade-offs those choices acted on under the stated \
        choice model and recorded expectations, not what the trade-offs should be.",
    states: "Each parameter interval is theta_hat +- z se at the requested level and carries a \
        calibration status resolved from the shipped coverage table under the construction key of \
        preference_choice_model::calibration_basis (covariance kind, learnable parameters, \
        records in the fit, level): measured only when a current, attesting record measured that \
        construction, not_measured otherwise; a caller cannot supply or declare it, and the \
        interval never refuses. The measure is a normal approximation to the sampling \
        distribution truncated to the declared set; a share computed under it is a point \
        diagnostic, not a posterior probability. The estimate is model-conditional: it assumes \
        logit choice in the declared value with the recorded expectations. Shape-parameter \
        intervals are profile likelihood-ratio intervals resolved under their own calibration key \
        and not measured until a coverage record exists.",
    theorem: "A conditional logit (McFadden 1974) in beta = (lambda, lambda theta) on the \
        features (F, T_1, ..., T_K) of each available option, with lambda > 0 the choice \
        consistency and V = F + sum_k theta_k T_k the declared value under the recorded \
        expectations, so theta_k = beta_k / beta_0. The fixed part F carries the unit of account: \
        an estimate is refused unless F differs between the options of at least one record, and \
        refused when the estimated consistency is not positive; a free parameter whose term \
        differs in no record is left out of the fit and reported as not learnable. The fit is \
        Newton's method from beta = 0 on within-set differences with Cholesky solves and step \
        halving; full column rank of the within-set centred design is checked before iterating, \
        and separation is refused when a Newton step or the coefficient direction certifies a \
        separating direction. Covariance is the cluster sandwich over decision-makers (Liang and \
        Zeger 1986) when the fit holds at least two of them, the inverse observed information \
        otherwise, with no small-sample multiplier. Standard errors of theta_k are the \
        delta-method value sqrt(V_kk - 2 theta_k V_k0 + theta_k^2 V_00) / beta_0 and intervals \
        are theta_hat +- z se. The measure over the preference set draws beta from the normal \
        approximation to the estimate (Krinsky and Robb 1986), maps to theta, keeps draws with \
        beta_0 > 0 inside the declared set, and places unresolved parameters at the midpoint of \
        their declared range as a placeholder; it is a sampling approximation, not a posterior. \
        Stated comparisons and recorded choices are never fitted together. Under a value with \
        shape parameters the log-likelihood is profiled over them: at each shape value the \
        conditional logit is fitted in the consistency and the linear trade-offs, the shape \
        values are searched from the box centre and a Sobol sequence, refined by compass search \
        and polished by Fisher scoring in the direct parameters; each shape parameter carries the \
        profile likelihood-ratio interval {v : 2 (l_max - l_p(v)) <= chi2_1(level)} (Venzon and \
        Moolgavkar 1988), its ends found by bisection on an even profile grid, and the linear \
        trade-offs keep Wald intervals from the expected information of the choice with a \
        nonlinear index. The fit is refused when a shape profile varies by less than \
        chi2_1(level) / 2 over its range, when the estimate lies on a declared bound, when two \
        separated profile maxima lie near the overall maximum, when more shape parameters must be \
        searched than the limit (3), and when the choices are separated at some shape value.",
    reference: "assurance/verification/provenance/preference_learning.choice_model.toml",
    guarantee: "conditional_logit_estimate_with_delta_method_interval_coverage_not_measured",
    graph_class: "No graph. Recorded choices with each option's expected attributes, as means or \
        weighted joint draws.",
    question: "Reading recorded choices as noisy, what trade-off rates and choice consistency are \
        most consistent with them under a conditional logit in the declared value, with what \
        sampling uncertainty, and which parameters can the records not learn?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PREFERENCE_LEARNING_COMPATIBLE_SET,
    estimand: "The learned preference set (declared set plus choice relations), each parameter's \
        learned and declared range and whether records varied and narrowed it, binding choices, \
        per-decider sets and their overlap; or a conflict with its records and the tolerance \
        needed.",
    applies: "The decision-makers whose choices are recorded, per decider or pooled under a named \
        assumption; the learned set describes the trade-offs those choices are compatible with \
        under the declared model, not what the trade-offs should be.",
    states: "A learned set is a range over the stated assumption that choices were optimal within \
        the tolerance under the declared model and recorded expectations; it is not a probability \
        statement and has no interval or calibration status. The learned set can be passed to \
        preference_decision.exact or preference_decision.certified like a declared one. Under \
        shape parameters the ranges are outer enclosures, exact only up to the box width, and a \
        learned set keeps the records as value relations, which preference_decision.certified \
        decides.",
    theorem: "With F the expected fixed part and T_k the expected linear-form terms of each \
        option under its recorded belief, a record with chosen option c and rejected available \
        option j adds the relation sum_k theta_k (T_ck - T_jk) >= -tolerance - (F_c - F_j). \
        Reading a choice as a linear inequality follows Afriat (1967) and Varian (1982), and \
        inferring value-function parameters by linear programming follows UTA (Jacquet-Lagreze \
        and Siskos 1982) and the set of compatible value functions follows Greco, Mousseau and \
        Slowinski (2008); this is not a nonparametric revealed-preference test and not UTA's \
        per-statement error variables. A choice is weakly optimal within a declared additive \
        tolerance in utility units. Differences smaller than 1e-12 times the larger operand are \
        read as zero; a relation with no remaining coefficient is not added, and if violated the \
        record contradicts the model alone. Each parameter's learned range is the minimum and \
        maximum over the declared set cut by the choice relations (two linear programs per \
        parameter), compared with the declared range restricted by the declared relations to \
        judge narrowing; binding choices are the relations tight at the optimal vertices found. \
        When the records leave no admissible point, the outcome is a conflict: a smallest \
        conflicting set of records (exhaustive search by increasing size up to a configured size \
        and a budget of 50 000 subsets, the lexicographically first), or else an irreducible set \
        from Chinneck and Dravnieks' deletion filter over groups of relations, with the least \
        common slack that makes them compatible reported as the tolerance needed. Unavailable \
        options and records with one available option teach nothing. Stated comparisons add \
        relations exactly as recorded choices do and add their named assumption. Per-decider sets \
        use only that decider's records; pooling is a named assumption. Linear programs use the \
        rechecked primal simplex of preference_decision.exact. Under a value with shape \
        parameters (found by closure: parameters inside min, max, exp or ln, or in a product of \
        two free parameters) each choice is a value relation; only the shape parameters are \
        subdivided, each shape box is outside when the interval-coefficient system of the \
        remaining linear parameters has no solution for any coefficient of the box (the united \
        solution set of Oettli and Prager, linear per sign orthant, with a chord over-estimate \
        beyond six crossing parameters), inside when one solution holds for every coefficient of \
        the box, and split otherwise, until every box is decided, the box budget (4096) is spent \
        or every width is at most a fraction (1e-4) of its range. Learned ranges are then outer \
        ranges (basis enclosure): the hull of the kept boxes for a shape parameter and of each \
        kept box's outer linear-program range for a linear one. The records conflict exactly when \
        every box is dropped; when no box is proven inside before splitting stops the outcome is \
        undetermined, and accepting it is refused.",
    reference: "assurance/verification/provenance/preference_learning.compatible_set.toml",
    guarantee: "exact_compatible_parameter_range_under_the_optimal_choice_assumption_no_probability",
    graph_class: "No graph. Recorded choices with each option's expected attributes, as means or \
        weighted joint draws, read from an analysis or stated.",
    question: "Which values of the declared trade-off parameters are compatible with the choices \
        people recorded (or stated), assuming each choice was at least as good as every rejected \
        option under the declared value model and the recorded expectations?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PRIOR_COMPOSED_NAMED_COORDINATES,
    estimand: "The coefficients of the target design under the mapped prior, and through them the \
        identified effect.",
    applies: "The population the composition's sources were transported to (a tag, a row \
        weighting or a kernel); the prior is an assumption about the coefficients and describes \
        no other population.",
    states: "A mapped prior changes the posterior or the nuisance fit and carries the calibration \
        status of the route it feeds; a power-prior discount selected from the data records its \
        criterion, selected alpha, level and the interval semantics (uniform or bias-aware under \
        a declared discrepancy bound) in the prior's provenance.",
    theorem: "A Gaussian prior is closed under marginalization and under independent extension, \
        so a prior over named coordinates restricted to the coordinates a target has (the others \
        dropped) and extended with the analysis's own declared baseline prior on the target's \
        other coordinates is the prior over the target's coefficients; the composition is the \
        power-prior precision sum, unchanged. The conjugate posterior mean under a prior N(m, V0) \
        is (X'X + V0^-1)^-1 (X'y + V0^-1 m), which both the Bayesian fit and the per-fold arm \
        model of the outcome nuisance use. A prior never upgrades identification.",
    reference: "docs/priors.md",
    guarantee: "closed_form_prior_mapping",
    graph_class: "Back-door adjustment DAG of an AverageEffect for the Bayesian design; the same \
        adjustment set for the outcome nuisance of one identified mean ATE.",
    question: "Can one composed external prior (sources, a kernel- or row-weighted target \
        transport and a power-prior discount selected from the data) be used as the prior of a \
        Bayesian g-computation and of the DML / AIPW outcome nuisance, mapped onto each by \
        coordinate name?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PRIOR_EXTERNAL_COMPOSITION,
    estimand: "The composed prior's moments (and correlation), the applied discounts, the \
        per-source and composed prior-strength ESS and the Kish ESS of the discounts; the \
        transported sources and per-source transport outcomes; a weighted target's overlap; the \
        kernel-weighted mean, its sampling variance and the overlap at each declared bandwidth.",
    applies: "The population of each source as its tag declares, moved to the target population a \
        tag or a declared row weighting names under a declared invariance policy; the composed \
        prior describes no other population.",
    states: "The composition is a closed form of declared inputs and reports no interval. The \
        variance a transport adds is the sampling variance of the reweighted mean under the \
        declared weights, a widening of the prior, not a calibrated interval; the discounts, the \
        invariance policy, the weights and the kernel bandwidth are assumptions recorded in the \
        prior's restrictions.",
    theorem: "The power prior of Ibrahim and Chen (2000) raises a historical likelihood to a \
        fixed discount a0 in [0, 1]. For a Beta-Binomial likelihood with a Beta(a, b) initial \
        prior it is Beta(a + a0 k, b + a0 (n - k)) and for a Poisson likelihood with exposure and \
        a Gamma(shape, rate) initial prior it is Gamma(shape + a0 S, rate + a0 E), with one \
        discount per historical study (Ibrahim, Chen, Gwon and Chen 2015). Gaussian coefficient \
        sources compose as the tempered product N(m0, V0) * prod_k N(m_k, V_k)^alpha_k, whose \
        precision is 1/V0 + sum alpha_k / V_k and whose mean is the precision-weighted mean, or \
        as the moment-matched mixture sum w_k N(m_k, V_k / alpha_k) + (1 - sum w) N(m0, V0). A \
        transport moves the chosen coefficient's mean to the weighted mean of declared unit \
        effects and widens its variance by the sampling variance of that mean, sum w^2 (e - \
        mean)^2 / (sum w)^2, a declared reweighting. A prior never upgrades identification.",
    reference: "assurance/verification/provenance/prior.external_composition.toml",
    guarantee: "closed_form_prior_composition",
    graph_class: "No graph: a prior over coefficients, a proportion or a rate composed from \
        declared sources; it states no intervention and upgrades no identification.",
    question: "Can declared external prior sources, each with its power-prior discount, be \
        composed with a baseline into one prior (Gaussian coefficients, a Beta proportion or a \
        Gamma rate), after moving them toward a target population declared by a tag or by a \
        weighting over the source rows, with the overlap of that target checked and the \
        sensitivity of a kernel target to its bandwidth reported?",
}

crate::support::statement! {
    operation: crate::support::units_generated::PRIOR_OUTCOME_ALPHA_SELECTION,
    estimand: "Mean prediction under the prior chosen over the complete-case outcome design, and \
        its selection-valid reported interval.",
    applies: "The selected model targets the mean prediction over the exact complete-case design.",
    states: "The report also carries fixed-alpha conditional diagnostics and a sensitivity grid. \
        The conditional diagnostics do not have a post-selection coverage claim. Release support \
        and calibration of the exact facade are unearned.",
    theorem: "The finite declared alpha grid scores a conjugate Gaussian regression on rows \
        complete on the outcome and named coefficients. The design mean defines the target \
        functional. The returned selection-valid interval is the uniform interval or a bias-aware \
        interval under the declared discrepancy bound.",
    reference: "assurance/verification/provenance/prior.outcome_alpha_selection.toml",
    guarantee: "complete_case_power_prior_selection_with_stated_discrepancy_scope",
    graph_class: "Fit-free facade over the named columns of one typed table. The selection makes \
        no causal identification claim.",
    question: "Which power-prior discount and interval does the declared selection procedure \
        produce from the outcome nuisance regression's complete data?",
    closed_question: "The exact facade and complete-case design oracle are implemented. Current \
        release evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::VALIDATE_STALENESS_ARTIFACT,
    estimand: "Staleness recommendation and diagnostics against a verified historical baseline.",
    applies: "Finite input snapshots and their declared roles.",
    states: "Diagnostic quantities and recommendations are conditional on the supplied data and \
        declared policy. Sampling performance is unmeasured.",
    theorem: "Verifies and retains the admitted baseline while computing an independent \
        comparison under the bound policy and scientific roles.",
    reference: "assurance/verification/provenance/validate.staleness_artifact.toml",
    guarantee: "conditional_descriptive_diagnostic",
    graph_class: "Verified original baseline's graph implications when present",
    question: "Does the new table satisfy the declared screens against this verified portable \
        baseline?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::VALIDATE_STALENESS_BASELINE,
    estimand: "Sealed counts and reported covariate moments required for assessment.",
    applies: "Finite input snapshots and their declared roles.",
    states: "Diagnostic quantities and recommendations are conditional on the supplied data and \
        declared policy. Sampling performance is unmeasured.",
    theorem: "Builds the row, treatment and column profiles required for a later drift comparison \
        and seals them under the retained scientific roles and policy.",
    reference: "assurance/verification/provenance/validate.staleness_baseline.toml",
    guarantee: "conditional_descriptive_diagnostic",
    graph_class: "The producing preparation's declared graph when applicable",
    question: "Which sealed descriptive summary characterizes this prepared study's retained \
        table under the declared policy?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}

crate::support::statement! {
    operation: crate::support::units_generated::VALIDATE_STALENESS_PREPARED,
    estimand: "Staleness recommendation, diagnostic statistics and changed dependency keys.",
    applies: "Finite input snapshots and their declared roles.",
    states: "Diagnostic quantities and recommendations are conditional on the supplied data and \
        declared policy. Sampling performance is unmeasured.",
    theorem: "Builds a profile of the retained table, compares the new table under the declared \
        policy and derives the recommendation and affected dependencies.",
    reference: "assurance/verification/provenance/validate.staleness_prepared.toml",
    guarantee: "conditional_descriptive_diagnostic",
    graph_class: "The producing preparation's declared graph when applicable",
    question: "Does the new table satisfy the declared drift screens against this preparation's \
        retained data?",
    closed_question: "The exact Rust publisher and known-answer assertion are available. Current \
        release scientific evidence is owed.",
}
