"""Operation-level inventory of prepared and attested callback recalculation families.

This contract selects an existing adapter, not an execution support. The adapter
must still check the request's complete identities, support and inference status.
Planner capability flags and readable artifacts never supply executable state.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum
from functools import cache

from antecedent import _reason_details

from . import _native
from .errors import CausalValueError
from .prediction import FittedEffectModel
from .recalc import RecalcSession, RecalcUnavailable, Stage
from .recalc_adjusted import AdjustedSession
from .recalc_bayesian import BayesianSession
from .recalc_cell import CellSession, CrossfitSession, ScoreResumeSession
from .recalc_design import DesignSession
from .recalc_dr import DrSession
from .recalc_external import ExternalCallbackSession
from .recalc_static import MultiSourceSession, StaticResponseSession
from .recalc_temporal import TemporalSession
from .recalc_update import UpdateSession


class Family(StrEnum):
    """One of the six prepared recalculation families (an analysis route with its own session)."""

    ADJUSTED = "adjusted_regression"
    DOUBLY_ROBUST = "doubly_robust_effects"
    STATIC = "static_response_transport"
    BAYESIAN = "bayesian_analysis"
    TEMPORAL = "temporal_analysis"
    DESIGN = "design_specific_effects"
    EXTERNAL = "external_callback"


class Operation(StrEnum):
    """A change a caller can ask a recalculation to make, named by what it alters."""

    UTILITY = "utility"
    FUNCTIONAL = "contrast_functional"
    TARGET = "target_weights_law"
    ACTION_GRID = "action_grid"
    DATA = "new_rows_outcomes"
    STRUCTURE = "graph_query_regime"
    PROVIDER = "provider_prior"
    LEARNER = "learner_folds_rng"
    INFERENCE = "inference_settings"
    RESUME = "fresh_process_resume"


class RetainedKind(StrEnum):
    """The kind of state a family retains between calls, which decides what it can reuse."""

    READABLE = "readable_result"
    LIVE_SCORES = "live_score_session"
    LIVE_FIT = "live_adjusted_fit"
    LIVE_PROGRAM = "live_static_program"
    LIVE_DESIGN = "live_checked_design"
    LIVE_POSTERIOR = "live_native_posterior"
    LIVE_LIKELIHOOD = "live_incremental_likelihood"
    LIVE_HISTORY = "live_checked_history"
    LIVE_EXTERNAL_OUTPUT = "live_attested_callback_output"
    SCORES = "verified_portable_scores"
    PREDICTOR = "verified_portable_predictor"
    DRAWS = "aligned_posterior_draws"
    PROVIDER = "executable_provider"


@dataclass(frozen=True, slots=True)
class IdentityRequirement:
    """Complete semantic fields that must enter the shared planner's stage digest."""

    stage: Stage
    fields: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Adapter:
    """One existing adapter a recalculation capability can select.

    Names the retained object kind and state type, the Python and Rust entry points, the
    ``operation`` it serves and its ``scope``. Selecting an adapter is not execution support.
    """

    retained: RetainedKind
    state_type: type[object]
    python_path: str
    rust_path: str
    operation: str
    scope: str


@dataclass(frozen=True, slots=True)
class Capability:
    """One recalculation capability: the identities it preserves and the adapters serving it.

    ``identities`` declares, per stage, the identity fields the operation must preserve or
    invalidate and ``retained_objects`` describes the state a family keeps (and what does not
    count as resumable state). Both are declarative: adapter selection inspects the actual state
    (:func:`require_adapter`), not these fields. ``refusal_code`` and ``refusal_detail`` are used
    when no adapter is available; ``inference`` states how the producing claim carries over.
    """

    family: Family
    operation: Operation
    identities: tuple[IdentityRequirement, ...]
    retained_objects: tuple[str, ...]
    adapters: tuple[Adapter, ...]
    compatible_operation: str
    refusal_code: str = "route_not_supported"
    refusal_detail: str = _reason_details.recalc.CAPABILITY_ADAPTER_UNAVAILABLE
    inference: str = "Preserve the producing claim; reuse never supports uncertainty."


_BASE = (
    IdentityRequirement(Stage.GRAPH, ("graph class", "nodes/edges", "accepted structure")),
    IdentityRequirement(
        Stage.QUERY,
        (
            "quantity",
            "treatments",
            "outcome",
            "contrast/reference levels",
            "units",
            "scale/transform",
            "horizon",
        ),
    ),
    IdentityRequirement(Stage.REGIME, ("intervention regime", "treatment coding", "history")),
    IdentityRequirement(
        Stage.EVIDENCE,
        (
            "identification proof",
            "evidence obligations",
            "consumed evidence IDs",
            "support/trust/calibration standing",
        ),
    ),
    IdentityRequirement(
        Stage.SOURCE_POPULATION,
        ("source population IDs", "sampling/dependence design", "source factor/proof leaves"),
    ),
    IdentityRequirement(
        Stage.TARGET_POPULATION,
        ("target population/law", "weights", "weight dependency variables", "target row IDs/order"),
    ),
    IdentityRequirement(
        Stage.DATA_SNAPSHOT,
        ("snapshot digest", "schema", "all used values", "outcomes", "complete-case row IDs/order"),
    ),
    IdentityRequirement(
        Stage.ROW_DESIGN,
        (
            "row/unit/cluster/time membership",
            "sampling weights",
            "overlap",
            "lag alignment",
            "missingness",
        ),
    ),
    IdentityRequirement(
        Stage.TREATMENT_GRID, ("action values/grid", "action support", "reference cell")
    ),
    IdentityRequirement(
        Stage.LEARNER_FOLDS_RNG,
        (
            "provider/version",
            "learner hyperparameters",
            "basis/features/link",
            "fold map",
            "RNG algorithm/seed/stream",
            "fit/draw/inference settings",
        ),
    ),
    IdentityRequirement(Stage.UTILITY, ("utility functional", "action mapping", "cost", "benefit")),
)


def _declared_stages(kind: str) -> tuple[Stage, ...]:
    """The named stages of one branch kind: the slots :class:`Stage` declares as members.

    A branch beyond them has the same requirements; the table lists the declared members so
    that it covers exactly the stages the enumeration does.
    """
    return tuple(stage for stage in Stage if stage.value.startswith(f"{kind}."))


_EXTERNAL = tuple(
    IdentityRequirement(
        stage,
        (
            "external study snapshot and datum IDs",
            "source/target population",
            "graph/query/regime",
            "provider/version and request",
            "prior construction/evidence already consumed",
            "factor regime/proof leaf",
            "draw alignment/weights/axes",
            "inference standing",
        ),
    )
    for stage in _declared_stages("external_study")
)

_STANDING = (
    IdentityRequirement(
        Stage.CALIBRATION,
        ("calibration record identity", "coordinate it holds at", "not_measured/point-only state"),
    ),
    IdentityRequirement(
        Stage.REPRESENTATION, ("model family", "representation version", "measurement model")
    ),
    IdentityRequirement(
        Stage.COUPLING, ("stream coupling kind", "shared exogenous source", "draw alignment")
    ),
    *(
        IdentityRequirement(
            stage,
            ("provider verification level", "verification receipt", "revocation state"),
        )
        for stage in _declared_stages("provider_standing")
    ),
)

_FAMILY_FIELDS = {
    Family.EXTERNAL: (
        "complete request payload",
        "provider implementation/version/environment",
        "declared replay policy and idempotency",
        "seed and exact scientific response coordinates",
    ),
    Family.ADJUSTED: (
        "linear/GLM link",
        "feature/basis specification",
        "treatment levels/coding",
        "joint coefficient covariance",
    ),
    Family.DOUBLY_ROBUST: (
        "AIPW/cell/DML/CATE coordinate",
        "propensity/outcome learners",
        "complete-case fold map",
        "score quantity",
        "positivity",
        "portable predictor schema and parent claim",
    ),
    Family.STATIC: (
        "identified functional and factor map",
        "source/regime proof leaves",
        "source overlap",
        "target law",
        "grid support",
        "search completeness/budget",
    ),
    Family.BAYESIAN: (
        "likelihood",
        "prior/version/construction",
        "already consumed evidence",
        "model/basis/noise",
        "draw axes/count/weights",
        "joint stream/source alignment",
        "posterior calibration",
    ),
    Family.TEMPORAL: (
        "unit/time memberships",
        "lag alignment",
        "initial-state law",
        "intervention history",
        "history/horizon support",
        "whole-unit resampling identity",
    ),
    Family.DESIGN: (
        "IV instruments/exclusion/strength",
        "RD running variable/cutoff/bandwidth/support",
        "front-door mediator models/positivity",
        "design-specific identification evidence",
    ),
}

_OBJECTS = {
    Family.EXTERNAL: (
        "ExternalCallbackSession actual issued attested output",
        "portable callback output pending actual provider replay",
    ),
    Family.ADJUSTED: (
        "AdjustedSession checked joint fit and coefficient covariance",
        "PreparedAnalysis compiled plan; not a persistent fit",
        "readable adjustment result or receipt; no fitted-state resume",
    ),
    Family.DOUBLY_ROBUST: (
        "RecalcSession/CrossfitSession/CellSession",
        "DrSession checked DML AIPW scores and optional actual CATE model",
        "FrozenScores via ScoreResumeSession",
        "FittedEffectModel via verified load",
        "readable RecalcReceipt",
    ),
    Family.STATIC: (
        "StaticResponseSession or MultiSourceSession native retained program/result",
        "prepared response/transport stage",
        "bound factor/external claim",
        "readable response/transport artifact",
    ),
    Family.BAYESIAN: (
        "Gaussian/basis fit",
        "UpdateSession per-group sufficient statistics or importance-weighted draws",
        "aligned posterior draw artifact",
        "readable posterior result",
    ),
    Family.TEMPORAL: (
        "prepared temporal stage",
        "history/initial-state artifact",
        "readable temporal result",
    ),
    Family.DESIGN: (
        "DesignSession native checked proof and fitted result",
        "PreparedAnalysis compiled design plan",
        "readable IV/RD/front-door result",
    ),
}

_LIVE = Adapter(
    RetainedKind.LIVE_SCORES,
    CellSession,
    "antecedent.recalc_cell.CellSession.execute",
    "antecedent::analysis::recalc_cell::execute_cell_with_receipt",
    "checked selective execution",
    "Cell-AIPW at its supported binary-treatment quantity; cross-fit AIPW uses RecalcSession.execute. Full supplied data, checked graph and native identities are required.",
)
_CROSSFIT = replace(
    _LIVE,
    state_type=CrossfitSession,
    python_path="antecedent.recalc_cell.CrossfitSession.execute",
    rust_path="antecedent::analysis::recalc_receipt::execute_with_receipt",
)
_RECALC = replace(
    _CROSSFIT,
    state_type=RecalcSession,
    python_path="antecedent.recalc.RecalcSession.execute",
)
_DR = replace(
    _LIVE,
    state_type=DrSession,
    python_path="antecedent.recalc_dr.DrSession.execute",
    rust_path="antecedent::analysis::recalc_dr::execute_dr_with_receipt",
    scope="Checked DML AIPW or DR-Learner with Linear/Ridge outcome and final learners; Linear/Ridge/Logistic treatment, fixed binary contrast. PLR, trimming and arbitrary providers are unsupported.",
)
_DR_PREDICT = replace(
    _DR,
    python_path="antecedent.recalc_dr.DrSession.predict",
    rust_path="antecedent::analysis::recalc_dr::DrSession::predict",
    operation="retained CATE point prediction",
    scope="Actual retained CATE map, exact ordered feature names and finite rows; no fitting or sampling covariance.",
)
_DR_RESUME = replace(
    _DR,
    python_path="antecedent.recalc_dr.DrSession.resume",
    rust_path="antecedent::analysis::recalc_dr::DrSession::resume",
    operation="supplied-data refit at process boundary",
    scope="Receipts supply identities only; fresh processes must supply raw data and refit. Verified scores/predictors separately restore their scoped consumers.",
)
_LIVE_ADAPTERS = (_LIVE, _CROSSFIT, _RECALC, _DR)
_SCORES = Adapter(
    RetainedKind.SCORES,
    ScoreResumeSession,
    "antecedent.recalc_cell.ScoreResumeSession.retarget",
    "antecedent::analysis::recalc_cell::execute_resumed_retarget",
    "same-row reweight/resummarize",
    "Loaded frozen AIPW/cell scores, unchanged snapshot/row IDs/folds/query/action grid; weights depend only on supported adjustment variables; utility may change. No new-row prediction or refit.",
)
_PREDICT = Adapter(
    RetainedKind.PREDICTOR,
    FittedEffectModel,
    "antecedent.prediction.FittedEffectModel.predict",
    "antecedent_estimate::FittedEffect::predict",
    "point CATE prediction",
    "Verified DRLearner/CausalForest portable predictor with its exact parent claim and feature schema. New feature rows only; no new-outcome fitting, training residuals, covariance or shared RecalcPlan workflow.",
)
_LOAD_PREDICT = Adapter(
    RetainedKind.PREDICTOR,
    FittedEffectModel,
    "antecedent.prediction.FittedEffectModel.load",
    "antecedent_io::decode_analysis_result_artifact",
    "verified predictor load",
    _PREDICT.scope,
)
_LOAD_SCORES = Adapter(
    RetainedKind.SCORES,
    ScoreResumeSession,
    "antecedent.recalc_cell.resume_from_scores",
    "antecedent::analysis::recalc_cell::ScoreResumeSession::resume_from_score_bytes",
    "verified score resume",
    _SCORES.scope,
)


_ADJUSTED = Adapter(
    RetainedKind.LIVE_FIT,
    AdjustedSession,
    "antecedent.recalc_adjusted.AdjustedSession.execute",
    "antecedent::analysis::recalc_adjusted::execute_adjusted_with_receipt",
    "checked selective adjusted execution",
    "Linear/GLM and vector/categorical mean contrasts over a checked common adjustment set. Compatible contrasts, same-row target weights and utility reuse the joint fit; raw snapshot/model/roles/coding changes refit. Full coefficient covariance retained; conditional analytic uncertainty has not_measured calibration. Receipts and flags provide no portable fit.",
)
_ADJUSTED_PREDICT = replace(
    _ADJUSTED,
    python_path="antecedent.recalc_adjusted.AdjustedSession.predict",
    rust_path="antecedent::analysis::recalc_adjusted::AdjustedSession::predict",
    operation="measured retained-model prediction",
    scope="Point conditional means at the retained named feature schema and checked treatment support. Actual model fit count is measured as zero; no shared-stage receipt, new outcome fitting or prediction interval is supplied.",
)
_ADJUSTED_RESUME = replace(
    _ADJUSTED,
    python_path="antecedent.recalc_adjusted.AdjustedSession.resume",
    rust_path="antecedent::analysis::recalc_adjusted::AdjustedSession::resume",
    operation="supplied-data refit at process boundary",
    scope="A receipt supplies input identities only; a fresh process must supply raw data and refit. Portable-fit/score flags cannot supply executable adjusted state.",
)


_STATIC_RESPONSE = Adapter(
    RetainedKind.LIVE_PROGRAM,
    StaticResponseSession,
    "antecedent.recalc_static.StaticResponseSession.execute",
    "antecedent::analysis::recalc_static::execute_static_response_with_receipt",
    "checked finite ADMG mean response",
    "General-ID ADMG with bidirected edges, at least two increasing finite support points, and selected mean contrasts; raw graph/data/query changes recheck native dependencies. No derivatives, arbitrary target weights or inference support.",
)
_MZ = replace(
    _STATIC_RESPONSE,
    state_type=MultiSourceSession,
    python_path="antecedent.recalc_static.MultiSourceSession.execute",
    rust_path="antecedent::analysis::recalc_static::execute_mz_with_receipt",
    operation="checked catalog-bound finite multi-source transport",
    scope="Two to four cited source populations, finite exact/count laws, declared intervention assignments and one outcome mean; changed catalog/proof/source law requires native checking. No arbitrary provider callbacks or interval promotion.",
)
_STATIC_RESUME = replace(
    _STATIC_RESPONSE,
    python_path="antecedent.recalc_static.StaticResponseSession.resume",
    rust_path="antecedent::analysis::recalc_static::StaticResponseSession::resume",
    operation="fresh supplied-input refit",
    scope="Receipt identities are historical; fresh response execution requires actual raw data. Existing result consumers verify artifacts without restoring an executable session.",
)
_MZ_RESUME = replace(
    _MZ,
    python_path="antecedent.recalc_static.MultiSourceSession.resume",
    rust_path="antecedent::analysis::recalc_static::MzRecalcSession::resume",
    operation="fresh supplied-input preparation",
    scope="Fresh transport execution requires actual graph/catalog/laws/requests; caller flags cannot create retained proof, programs or providers.",
)
_DESIGN = Adapter(
    RetainedKind.LIVE_DESIGN,
    DesignSession,
    "antecedent.recalc_design.DesignSession.execute",
    "antecedent::analysis::recalc_design::execute_design_with_receipt",
    "checked design selective execution",
    "Binary-instrument IV 2SLS, configured sharp local-linear RD, or linear front-door path product, with actual fitted native proof/state. Unsupported IV decision bounds refuse with attempted point and actual diagnostics; no new interval support.",
)
_DESIGN_RESUME = replace(
    _DESIGN,
    python_path="antecedent.recalc_design.DesignSession.resume",
    rust_path="antecedent::analysis::recalc_design::DesignSession::resume",
    operation="fresh supplied-data refit",
    scope="Actual compatible raw inputs refit; result artifacts and historical receipts never restore general executable design state.",
)


_DESIGN_REPLAY = replace(
    _DESIGN_RESUME,
    python_path="antecedent.recalc_design.consume_design_result",
    rust_path="antecedent::analysis::recalc_design::consume_design_with_data",
    operation="independent source-backed checked replay",
    scope="Original verified scientific artifact plus actual matching raw inputs rerun and compare the full contract and scientific body; historical receipts alone supply no model state.",
)


_BAYESIAN = Adapter(
    RetainedKind.LIVE_POSTERIOR,
    BayesianSession,
    "antecedent.recalc_bayesian.BayesianSession.execute",
    "antecedent::analysis::recalc_bayesian::execute_bayesian_with_receipt",
    "native-issued ordinary posterior projection",
    "Checked conjugate Gaussian identity effect model, linear or quadratic basis. Summary/utility reuse actual aligned native rows; model/data/prior/RNG/draw-budget changes refit. Posterior quantiles are model projections with not_measured calibration. Caller draws and joint transport publication are unsupported.",
)
_BAYESIAN_RESUME = replace(
    _BAYESIAN,
    python_path="antecedent.recalc_bayesian.BayesianSession.resume",
    rust_path="antecedent::analysis::recalc_bayesian::BayesianSession::resume",
    operation="fresh raw-data posterior refit",
)
_BAYESIAN_UPDATE = Adapter(
    RetainedKind.LIVE_LIKELIHOOD,
    UpdateSession,
    "antecedent.recalc_update.UpdateSession.execute",
    "antecedent::analysis::recalc_update::execute_update_with_receipt",
    "incremental update of retained likelihood state with disjoint new observations",
    "Hierarchical normal posterior kept as per-group sufficient statistics (exact) or logistic/Poisson posterior kept as importance-weighted draws (Monte Carlo, refused when the effective sample size falls below the declared fraction). New observation identities must be disjoint, and the model, prior and evidence lineage must be unchanged; otherwise the call refuses with a typed reason and a refit starts from the full data. Posterior summaries carry not_measured calibration.",
)
_TEMPORAL = Adapter(
    RetainedKind.LIVE_HISTORY,
    TemporalSession,
    "antecedent.recalc_temporal.TemporalSession.execute",
    "antecedent::analysis::recalc_temporal::execute_temporal_with_receipt",
    "checked empirical whole-history point functional",
    "Binary two-step directed root-state selection proof, raw repeated-unit histories and finite target initial-state law. Utility and compatible functional/target changes reuse held mechanisms; changed source histories/proof/RNG refit. Dependent intervals remain frozen; no arbitrary horizon or callback.",
)
_TEMPORAL_RESUME = replace(
    _TEMPORAL,
    python_path="antecedent.recalc_temporal.TemporalSession.resume",
    rust_path="antecedent::analysis::recalc_temporal::TemporalSession::resume",
    operation="fresh supplied-history refit",
)
_TEMPORAL_REPLAY = replace(
    _TEMPORAL,
    python_path="antecedent.recalc_temporal.consume_temporal_result",
    rust_path="antecedent::analysis::recalc_temporal::consume_temporal_recalc_artifact",
    operation="independent source-bound checked history replay",
)


_CALLBACK = Adapter(
    RetainedKind.LIVE_EXTERNAL_OUTPUT,
    ExternalCallbackSession,
    "antecedent.recalc_external.ExternalCallbackSession.execute",
    "antecedent::analysis::recalc_external::ExternalCallbackSession::execute",
    "bounded attested foreign mean callback",
    "Actual callable under exact program/request/payload/provider/environment/seed dependencies. Deterministic or seeded policies may reuse; stateful calls run anew. Side-effect failures require supported idempotency for automatic retry. Outputs stay externally attested with no native causal authority or uncertainty support.",
)


@cache
def capability_matrix() -> tuple[Capability, ...]:
    """Return all immutable family/operation cells, including explicit unavailable adapters.

    Identity requirements specify what the operation must preserve or invalidate,
    not proof that the current adapter supports every variation of those fields.
    Missing families retain no executable adapter in this shared workflow yet.
    """
    rows = []
    for family in Family:
        identities = (
            *_BASE,
            *_STANDING,
            *_EXTERNAL,
            IdentityRequirement(Stage.QUERY, _FAMILY_FIELDS[family]),
        )
        for operation in Operation:
            adapters: tuple[Adapter, ...] = ()
            compatible = "No family adapter; readable/prepared results do not grant this operation."
            if family == Family.ADJUSTED and operation != Operation.PROVIDER:
                adapters = (_ADJUSTED_RESUME,) if operation == Operation.RESUME else (_ADJUSTED,)
                if operation == Operation.DATA:
                    adapters = (_ADJUSTED, _ADJUSTED_PREDICT)
                compatible = {
                    Operation.UTILITY: "Reuse the checked fit and law; recompute only the changed net-benefit rule.",
                    Operation.FUNCTIONAL: "Evaluate supported numeric or declared-level mean contrasts from retained joint coefficients and covariance. Other functionals have no execution support.",
                    Operation.TARGET: "Same-row finite nonnegative weights depending only on checked adjustment variables standardize the retained response model; changed row law/data refit.",
                    Operation.ACTION_GRID: "Supported finite numeric actions and declared categorical contrasts reuse the model; changed categorical level/reference/coding declarations refit and recheck support.",
                    Operation.DATA: "New rows or outcomes in a supplied snapshot invalidate the fit; scoped retained-model prediction separately validates feature schema and treatment support without fitting.",
                    Operation.STRUCTURE: "Changed causal roles, graph or adjustment set rerun checked identification and affected fits; incompatible adjustment refuses.",
                    Operation.LEARNER: "Declared OLS covariance or GLM family/fit-option and RNG changes invalidate the model. Arbitrary learners/bases are unsupported.",
                    Operation.INFERENCE: "Declared model covariance changes invalidate the joint fit. No calibrated intervals or additional resampling/inference settings are supported.",
                    Operation.RESUME: "No adjusted fitted-state artifact loader: supplied compatible raw data refit at the fresh-process boundary; receipt-only/flag-only resume refuses.",
                }[operation]
            if family == Family.EXTERNAL and operation in (
                Operation.DATA,
                Operation.PROVIDER,
                Operation.ACTION_GRID,
                Operation.STRUCTURE,
                Operation.LEARNER,
                Operation.RESUME,
            ):
                adapters = (_CALLBACK,)
                compatible = "Complete changed dependencies require actual callback execution; portable output requires actual matching provider replay before it becomes usable. Planning never invokes a callback."
            if family == Family.STATIC:
                if operation in (
                    Operation.UTILITY,
                    Operation.FUNCTIONAL,
                    Operation.ACTION_GRID,
                    Operation.DATA,
                    Operation.STRUCTURE,
                    Operation.LEARNER,
                ):
                    adapters = (_STATIC_RESPONSE, _MZ)
                    compatible = "Reuse checked finite mean response values and compatible compiled factor programs; changed raw graph/query/support/catalog/laws recheck affected native work. Unsupported functionals and off-support actions refuse."
                elif operation in (Operation.TARGET, Operation.PROVIDER):
                    adapters = (_MZ,)
                    compatible = "Only compatible finite catalog-bound laws and actual cited source regimes; changed population/proof/provider coordinates recheck preparation. Caller callbacks and row weights supply no execution support."
                elif operation == Operation.RESUME:
                    adapters = (_STATIC_RESUME, _MZ_RESUME)
                    compatible = "Fresh supplied raw inputs require preparation; independent artifact consumers replay result proof/points without supplying executable session state."
            if family == Family.BAYESIAN:
                if operation in (
                    Operation.UTILITY,
                    Operation.FUNCTIONAL,
                    Operation.DATA,
                    Operation.STRUCTURE,
                    Operation.PROVIDER,
                    Operation.LEARNER,
                    Operation.INFERENCE,
                ):
                    adapters = (_BAYESIAN,)
                    compatible = _BAYESIAN.scope
                    if operation == Operation.DATA:
                        adapters = (_BAYESIAN, _BAYESIAN_UPDATE)
                        compatible = f"{_BAYESIAN.scope} {_BAYESIAN_UPDATE.scope}"
                elif operation == Operation.RESUME:
                    adapters = (_BAYESIAN_RESUME,)
                    compatible = "Actual supplied raw data and checked prior configuration refit; historical posterior/result/receipt flags grant no executable session authority."
            if family == Family.TEMPORAL:
                if operation in (
                    Operation.UTILITY,
                    Operation.FUNCTIONAL,
                    Operation.TARGET,
                    Operation.ACTION_GRID,
                    Operation.DATA,
                    Operation.STRUCTURE,
                    Operation.LEARNER,
                ):
                    adapters = (_TEMPORAL,)
                    compatible = _TEMPORAL.scope
                elif operation == Operation.RESUME:
                    adapters = (_TEMPORAL_RESUME, _TEMPORAL_REPLAY)
                    compatible = "Receipt identities alone supply no state; raw history inputs or an independently checked source-bound empirical artifact require actual reconstruction."
            if family == Family.DESIGN:
                if operation in (
                    Operation.UTILITY,
                    Operation.DATA,
                    Operation.STRUCTURE,
                    Operation.LEARNER,
                ):
                    adapters = (_DESIGN,)
                    compatible = "Checked IV, sharp RD or linear front-door model and causal roles; utility-only changes reuse actual results, while changed raw data/graph/window/RNG refit affected stages."
                elif operation == Operation.RESUME:
                    adapters = (
                        _DESIGN_RESUME,
                        _DESIGN_REPLAY,
                    )
                    compatible = "Fresh compatible supplied raw data refit; portable/result/receipt flags cannot create executable fitted design state."
            if family == Family.DOUBLY_ROBUST:
                if operation in (Operation.UTILITY, Operation.TARGET):
                    adapters = (*_LIVE_ADAPTERS, _SCORES)
                    compatible = "Reuse same-row supported scores; recheck target weights/support and recompute law/decision as required. A new target law is unsupported."
                elif operation == Operation.DATA:
                    adapters = (*_LIVE_ADAPTERS, _DR_PREDICT, _PREDICT)
                    compatible = "Supplied new rows/outcomes require native refitting; a portable predictor only predicts on new feature rows."
                elif operation in (
                    Operation.FUNCTIONAL,
                    Operation.ACTION_GRID,
                    Operation.STRUCTURE,
                    Operation.LEARNER,
                ):
                    adapters = _LIVE_ADAPTERS
                    compatible = "The native adapter rechecks support/identification and refits invalidated scores for its supported cell, DML AIPW or DR-Learner quantity, treatment columns, graph, folds or RNG. Arbitrary learner changes and off-grid actions remain unsupported."
                elif operation == Operation.RESUME:
                    adapters = (_LOAD_SCORES, _LOAD_PREDICT, _DR_RESUME)
                    compatible = "Verified scores resume same-row retargeting; verified predictors resume point prediction. Neither restores a general executable PreparedStudy."
            rows.append(
                Capability(family, operation, identities, _OBJECTS[family], adapters, compatible)
            )
    return tuple(rows)


def capability(family: Family | str, operation: Operation | str) -> Capability:
    """Look up a declared operation; reject unknown family/operation coordinates."""
    try:
        coordinate = Family(family), Operation(operation)
    except ValueError as error:
        raise CausalValueError(f"unknown recalculation capability: {family}/{operation}") from error
    return next(r for r in capability_matrix() if (r.family, r.operation) == coordinate)


def retained_kind(state: object) -> RetainedKind:
    """Inspect actual native-backed state; caller-set capability flags are ignored."""
    if isinstance(state, AdjustedSession):
        if isinstance(state._handle, _native.AdjustedSessionHandle) and state._handle.is_live():
            return RetainedKind.LIVE_FIT
    elif isinstance(state, (StaticResponseSession, MultiSourceSession)):
        if (
            isinstance(
                state._handle,
                (_native.StaticResponseSessionHandle, _native.MultiSourceSessionHandle),
            )
            and state._handle.is_live()
        ):
            return RetainedKind.LIVE_PROGRAM
    elif isinstance(state, BayesianSession):
        if isinstance(state._handle, _native.BayesianSessionHandle) and state._handle.is_live():
            return RetainedKind.LIVE_POSTERIOR
    elif isinstance(state, UpdateSession):
        if isinstance(state._handle, _native.UpdateSessionHandle) and state._handle.is_live():
            return RetainedKind.LIVE_LIKELIHOOD
    elif isinstance(state, TemporalSession):
        if isinstance(state._handle, _native.TemporalSessionHandle) and state._handle.is_live():
            return RetainedKind.LIVE_HISTORY
    elif isinstance(state, ExternalCallbackSession):
        if (
            isinstance(state._handle, _native.ExternalCallbackSessionHandle)
            and state._handle.is_live()
        ):
            return RetainedKind.LIVE_EXTERNAL_OUTPUT
    elif isinstance(state, DesignSession):
        if isinstance(state._handle, _native.DesignSessionHandle) and state._handle.is_live():
            return RetainedKind.LIVE_DESIGN
    elif isinstance(state, DrSession):
        if isinstance(state._handle, _native.DrSessionHandle) and state._handle.is_live():
            return RetainedKind.LIVE_SCORES
    elif isinstance(state, (RecalcSession, CrossfitSession, CellSession)):
        if (
            isinstance(
                state._handle,
                (
                    _native.RecalcSessionHandle,
                    _native.CrossfitSessionHandle,
                    _native.CellSessionHandle,
                ),
            )
            and state._handle.is_live()
        ):
            return RetainedKind.LIVE_SCORES
    elif isinstance(state, ScoreResumeSession):
        if isinstance(state._handle, _native.ScoreResumeHandle):
            return RetainedKind.SCORES
    elif isinstance(state, FittedEffectModel) and isinstance(
        state._native, _native.FittedEffectModel
    ):
        return RetainedKind.PREDICTOR
    return RetainedKind.READABLE


def require_adapter(family: Family | str, operation: Operation | str, state: object) -> Adapter:
    """Select an existing adapter for actual retained state, or refuse specifically.

    This does not run the operation or certify compatibility/reuse. Its public
    adapter must still validate the request and instrument actual execution.
    No arbitrary callback, posterior artifact or planner flag is treated as a
    provider or an executable family adapter.
    """
    row = capability(family, operation)
    kind = retained_kind(state)
    for adapter in row.adapters:
        if adapter.retained == kind and isinstance(state, adapter.state_type):
            if adapter is _DR_PREDICT and (
                not isinstance(state, DrSession)
                or not isinstance(state._handle, _native.DrSessionHandle)
                or state._handle.prediction_columns() is None
            ):
                continue
            return adapter
    raise RecalcUnavailable(
        {
            "code": row.refusal_code,
            "detail": row.refusal_detail,
            "stage": Stage.SCORE_ARTIFACT.value,
            "message": f"{row.family}/{row.operation} has no adapter for {kind}",
        }
    )


__all__ = [
    "Adapter",
    "Capability",
    "Family",
    "IdentityRequirement",
    "Operation",
    "RetainedKind",
    "capability",
    "capability_matrix",
    "require_adapter",
    "retained_kind",
]
