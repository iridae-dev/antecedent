"""Randomized experiment designs, intention-to-treat queries and direct estimator utilities.

Declare how treatment was randomized (:class:`ExperimentDesign` with Bernoulli, complete,
cluster, :class:`StratifiedRandomization` or :class:`FactorialRandomization` assignment;
:class:`MultiArmExperimentDesign`; :class:`SwitchbackDesign`) and ask a query:
:class:`RandomizedEffect` (the intention-to-treat effect), :class:`ComplierEffect` (the
complier average causal effect from encouragement and receipt), :class:`TreatmentOnTreated`
or :class:`SwitchbackEffect`. Pass the query to :func:`antecedent.analyze` or
:func:`antecedent.prepare`; the declared randomization is what identifies the effect.
Same-sample CUPED is ``estimated_cuped=EstimatedCUPED(column)`` on
:class:`RandomizedEffect`. An exact randomization test is
``exact_randomization_test=True`` on that query.

The ``estimate`` methods and the functions :func:`estimate_cuped_effect`,
:func:`estimate_ancova_effect` and :func:`exact_randomization_test` are direct estimator
utilities: each result's ``support_status`` says it is not a supported ``analyze`` route, and
its ``uncertainty`` field says what the reported standard error or bound covers.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from . import _deprecation, _direct_evidence, _direct_status, _native
from ._columns import coerce_fields, first_seen_codes, hold_unresolved, resolved, scalar_or_values
from ._native import estimate_ancova_effect as _estimate_ancova_effect
from ._native import estimate_cuped_effect as _estimate_cuped_effect
from ._native import estimate_stratified_effect as _estimate_stratified_effect
from ._native import estimate_switchback_effect as _estimate_switchback_effect
from ._native import exact_randomization_test as _exact_randomization_test
from ._native import require_common_bernoulli_probability as _require_common_bernoulli_probability
from ._native import require_multi_arm_probability_rows as _require_multi_arm_probability_rows
from ._validate import real as _real
from .errors import CausalCancelledError, CausalUnsupportedError, CausalValueError
from .execution import Execution, resolve_execution
from .interference import (
    BernoulliAssignment,
    ClusterRandomization,
    CompleteRandomization,
    ExposureContrast,
    ExposureLevel,
    InterferenceQuery,
    NeighborCount,
)
from .interference import (
    estimate as estimate_interference,
)

if TYPE_CHECKING:
    from .attrition_bounds import AttritionBounds


@dataclass(frozen=True, slots=True)
class StratifiedRandomization:
    """Complete randomization independently within named blocks."""

    treated_per_block: Mapping[str, int]

    def __post_init__(self) -> None:
        counts = dict(self.treated_per_block)
        if not counts or any(not isinstance(key, str) or not key.strip() for key in counts):
            raise CausalValueError("treated_per_block must map non-empty block names to counts")
        if any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 2
            for value in counts.values()
        ):
            raise CausalValueError(
                "each block needs at least two treated units for variance estimation"
            )
        coerce_fields(self, treated_per_block={key: int(value) for key, value in counts.items()})


@dataclass(frozen=True, slots=True)
class FactorialRandomization:
    """Fixed four-cell randomization of two binary factors.

    Cell counts are ordered (primary=0, second=0), (1,0), (0,1), (1,1).
    ``RandomizedEffect`` reports both marginal main effects and their interaction.
    """

    second_factor_assignment: Sequence[bool] | str
    cell_counts: tuple[int, int, int, int]
    second_factor_arms: tuple[str, str] = ("off", "on")
    _deferred_columns: bool = field(default=False, init=False, repr=False, compare=False)

    #: The row-aligned second-factor arm may instead name a data column; ``cell_counts``
    #: are four totals, not a per-row column, so they stay inline.
    _COLUMN_FIELDS = {"second_factor_assignment": "bool"}

    def __post_init__(self) -> None:
        if hold_unresolved(self):
            return
        coerce_fields(self, second_factor_assignment=tuple(self.second_factor_assignment))
        coerce_fields(self, cell_counts=tuple(self.cell_counts))
        coerce_fields(self, second_factor_arms=tuple(self.second_factor_arms))
        if any(not isinstance(value, (bool, np.bool_)) for value in self.second_factor_assignment):
            raise CausalValueError("second_factor_assignment entries must be bool")
        if len(self.cell_counts) != 4 or any(
            isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral) or count < 2
            for count in self.cell_counts
        ):
            raise CausalValueError("factorial cell_counts must have four counts of at least two")
        coerce_fields(
            self, second_factor_assignment=tuple(map(bool, self.second_factor_assignment))
        )
        coerce_fields(self, cell_counts=tuple(map(int, self.cell_counts)))
        if (
            len(self.second_factor_arms) != 2
            or any(not isinstance(arm, str) or not arm.strip() for arm in self.second_factor_arms)
            or self.second_factor_arms[0] == self.second_factor_arms[1]
        ):
            raise CausalValueError("second_factor_arms must contain two distinct non-empty labels")


@dataclass(frozen=True, slots=True)
class MultiArmExperimentDesign:
    """Independent randomized assignment among three or more named actions."""

    realized_assignment: Sequence[str] | str
    action_labels: Sequence[str]
    assignment_probabilities: Sequence[Sequence[float]]
    assignment_units: Sequence[str] | str
    outcome_units: Sequence[str] | str
    _deferred_columns: bool = field(default=False, init=False, repr=False, compare=False)

    #: Row-aligned inputs that may instead name a data column (see antecedent._columns).
    #: ``realized_assignment`` is the per-row action label; ``assignment_probabilities``
    #: is a per-action matrix, not a single column, so it stays inline.
    _COLUMN_FIELDS = {
        "realized_assignment": "str",
        "assignment_units": "str",
        "outcome_units": "str",
    }

    def __post_init__(self) -> None:
        if hold_unresolved(self):
            return
        for name in ("realized_assignment", "action_labels", "assignment_units", "outcome_units"):
            coerce_fields(self, **{name: tuple(getattr(self, name))})
        coerce_fields(
            self,
            assignment_probabilities=tuple(tuple(row) for row in self.assignment_probabilities),
        )
        n = len(self.realized_assignment)
        labels = self.action_labels
        if (
            n < 3
            or len(labels) < 3
            or len(set(labels)) != len(labels)
            or any(not isinstance(label, str) or not label.strip() for label in labels)
        ):
            raise CausalValueError(
                "multi-arm design requires at least three distinct non-empty action labels"
            )
        if (
            len(self.assignment_units) != n
            or len(self.outcome_units) != n
            or len(self.assignment_probabilities) != n
        ):
            raise CausalValueError(
                "multi-arm assignment, probabilities, and unit labels must align"
            )
        if any(action not in labels for action in self.realized_assignment) or set(
            self.realized_assignment
        ) != set(labels):
            raise CausalValueError("every declared multi-arm action needs observed support")
        if (
            any(
                not isinstance(unit, str) or not unit.strip()
                for unit in (*self.assignment_units, *self.outcome_units)
            )
            or len(set(self.assignment_units)) != n
            or len(set(self.outcome_units)) != n
        ):
            raise CausalValueError(
                "multi-arm assignment and outcome units must be distinct non-empty labels"
            )
        # Positivity, finiteness and unit row totals are the engine's multi-arm row check.
        _require_multi_arm_probability_rows(
            [[float(value) for value in row] for row in self.assignment_probabilities],
            len(labels),
        )


@dataclass(frozen=True, slots=True)
class SwitchbackDesign:
    """Randomized treatment switching over periods within independent sequences.

    Probabilities are marginal assignment probabilities for each unit-period.
    The variance treats each sequence as an independent cluster and allows
    arbitrary dependence among periods within a sequence.
    """

    realized_assignment: Sequence[bool] | str
    sequence_ids: Sequence[str] | str
    period_ids: Sequence[str] | str
    assignment_probabilities: Sequence[float] | str
    treatment_arms: tuple[str, str] = ("control", "treated")
    _deferred_columns: bool = field(default=False, init=False, repr=False, compare=False)

    #: Row-aligned inputs that may instead name a data column (see antecedent._columns).
    _COLUMN_FIELDS = {
        "realized_assignment": "bool",
        "sequence_ids": "str",
        "period_ids": "str",
        "assignment_probabilities": "float",
    }

    def __post_init__(self) -> None:
        if hold_unresolved(self):
            return
        for name in (
            "realized_assignment",
            "sequence_ids",
            "period_ids",
            "assignment_probabilities",
        ):
            coerce_fields(self, **{name: tuple(getattr(self, name))})
        n = len(self.realized_assignment)
        if n < 2 or any(
            len(getattr(self, name)) != n
            for name in ("sequence_ids", "period_ids", "assignment_probabilities")
        ):
            raise CausalValueError(
                "switchback assignment, sequence, period, and probability rows must align"
            )
        if any(not isinstance(value, (bool, np.bool_)) for value in self.realized_assignment):
            raise CausalValueError("switchback realized_assignment entries must be bool")
        coerce_fields(self, realized_assignment=tuple(map(bool, self.realized_assignment)))
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (*self.sequence_ids, *self.period_ids)
        ):
            raise CausalValueError("switchback sequence and period identifiers must be non-empty")
        if len(set(zip(self.sequence_ids, self.period_ids, strict=True))) != n:
            raise CausalValueError("period identifiers must be unique within each sequence")
        probabilities = np.asarray(self.assignment_probabilities, dtype=np.float64)
        if (
            not np.isfinite(probabilities).all()
            or np.any(probabilities <= 0)
            or np.any(probabilities >= 1)
        ):
            raise CausalValueError(
                "switchback assignment probabilities must be strictly between zero and one"
            )
        if len(set(self.sequence_ids)) < 2:
            raise CausalValueError(
                "switchback variance requires at least two independent sequences"
            )
        if len(set(self.realized_assignment)) != 2:
            raise CausalValueError(
                "switchback requires both observed treatment arms across the full schedule"
            )
        if (
            len(self.treatment_arms) != 2
            or any(not isinstance(arm, str) or not arm.strip() for arm in self.treatment_arms)
            or self.treatment_arms[0] == self.treatment_arms[1]
        ):
            raise CausalValueError("treatment_arms must contain two distinct non-empty labels")


@dataclass(frozen=True, slots=True)
class SwitchbackEffect:
    """ITT query for a unit-period randomized switchback experiment."""

    outcome: str
    design: SwitchbackDesign
    kind: Literal["switchback_effect"] = field(default="switchback_effect", init=False, repr=False)

    #: Recurse into the carried design so its column-name inputs resolve at prepare.
    _COLUMN_NESTED = ("design",)

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, str) or not self.outcome.strip():
            raise CausalValueError("outcome must be a non-empty variable name")

    @_direct_evidence.producer(
        native=("estimate_switchback_effect",),
    )
    def estimate(self, data: object) -> SwitchbackEstimate:
        """Estimate marginal period ITT with sequence-clustered uncertainty."""
        _deprecation.direct_path_deprecated(
            "antecedent.experiment.SwitchbackEffect.estimate",
            "antecedent.analyze(data, query=SwitchbackEffect(outcome, design))",
        )
        from ._data import as_columns

        names, columns = as_columns(data)
        if self.outcome not in names:
            raise CausalValueError(f"outcome column {self.outcome!r} is missing from data")
        outcomes = np.asarray(columns[names.index(self.outcome)], dtype=np.float64)
        if outcomes.ndim != 1 or outcomes.size != len(self.design.realized_assignment):
            raise CausalValueError("outcome must have one value per switchback unit-period")
        try:
            raw = _estimate_switchback_effect(
                outcomes,
                list(resolved(self.design.realized_assignment)),
                list(self.design.sequence_ids),
                np.asarray(self.design.assignment_probabilities, dtype=np.float64),
            )
        except ValueError as error:
            raise CausalValueError(str(error)) from error
        effect, standard_error, minimum_probability, sequences = map(float, raw)
        return SwitchbackEstimate(
            effect=effect,
            standard_error=standard_error,
            minimum_assignment_probability=minimum_probability,
            sequence_count=int(sequences),
            period_count=len(outcomes),
            treatment_arms=self.design.treatment_arms,
        )


@dataclass(frozen=True, slots=True)
class SwitchbackEstimate:
    """The unit-period intention-to-treat effect of a switchback experiment.

    Returned by :meth:`SwitchbackEffect.estimate`. A point estimate with a standard error; no
    interval is reported.

    Fields:

    * ``effect`` -- the Horvitz-Thompson ITT estimate: mean unit-period outcome under treatment
      minus under control, weighting by the declared marginal assignment probabilities.
    * ``standard_error`` -- sandwich standard error treating each sequence as an independent
      cluster, with arbitrary dependence among periods within a sequence.
    * ``minimum_assignment_probability`` -- the smallest declared assignment probability, a
      positivity check.
    * ``sequence_count`` / ``period_count`` -- the independent sequences and the unit-period rows
      used.
    * ``treatment_arms`` -- the ``(control, treated)`` labels of the design.
    * ``estimand``, ``uncertainty``, ``support_status`` and ``assumptions`` -- fixed labels: what
      is estimated, what the standard error covers, that this is an unsupported direct estimator
      utility, and the premises it rests on (notably no carryover between periods).
    """

    effect: float
    standard_error: float
    minimum_assignment_probability: float
    sequence_count: int
    period_count: int
    treatment_arms: tuple[str, str]
    estimand: str = "unit_period_itt"
    uncertainty: str = "independent_sequence_cluster_sandwich_standard_error_no_interval"
    support_status: str = _direct_status.UNSUPPORTED_DIRECT_ESTIMATOR_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )
    assumptions: tuple[str, ...] = (
        "known marginal randomization probability for every unit-period",
        "independent assignment sequences with arbitrary within-sequence dependence",
        "no carryover from earlier period assignments to the current period outcome",
        "both treatment arms observed across the full schedule",
        "consistency and no interference between independent sequences",
    )


AssignmentDesign = (
    BernoulliAssignment
    | CompleteRandomization
    | ClusterRandomization
    | StratifiedRandomization
    | FactorialRandomization
)


@dataclass(frozen=True, slots=True)
class ExperimentDesign:
    """Randomization and unit mapping for a two-arm experiment.

    ``assignment_units`` and ``outcome_units`` are aligned to rows in the
    supplied outcome table. One assignment unit per outcome row is required
    for Bernoulli and complete randomization. Cluster assignment may repeat an
    assignment unit across outcome rows; its cluster IDs must match the design.
    The retained ``analyze`` route supports Bernoulli, complete, stratified,
    cluster, and fixed-cell factorial assignment. SwitchbackEffect uses the
    retained route with sequence and period metadata. ComplierEffect uses a
    separate retained encouragement query with observed treatment receipt.
    """

    assignment: AssignmentDesign
    realized_assignment: Sequence[bool] | str
    assignment_units: Sequence[str] | str
    outcome_units: Sequence[str] | str
    _: KW_ONLY
    blocks: Sequence[str] | str | None = None
    treatment_arms: tuple[str, str] = ("control", "treated")
    estimand: Literal["itt"] = "itt"
    kind: Literal["experiment_design"] = field(default="experiment_design", init=False, repr=False)
    _deferred_columns: bool = field(default=False, init=False, repr=False, compare=False)

    #: Row-aligned inputs that may instead name a data column (see antecedent._columns).
    _COLUMN_FIELDS = {
        "realized_assignment": "bool",
        "assignment_units": "str",
        "outcome_units": "str",
        "blocks": "str",
    }
    #: Recurse into the assignment design so a FactorialRandomization second-factor
    #: column (or any future opted-in assignment design) resolves at prepare.
    _COLUMN_NESTED = ("assignment",)

    def __post_init__(self) -> None:
        if hold_unresolved(self):
            return
        coerce_fields(self, realized_assignment=tuple(self.realized_assignment))
        coerce_fields(self, assignment_units=tuple(self.assignment_units))
        coerce_fields(self, outcome_units=tuple(self.outcome_units))
        if not isinstance(self.treatment_arms, str):
            coerce_fields(self, treatment_arms=tuple(self.treatment_arms))
        if self.blocks is not None:
            coerce_fields(self, blocks=tuple(self.blocks))
        if isinstance(self.assignment, BernoulliAssignment):
            probability = self.assignment.probabilities
            if not isinstance(probability, Real):
                probability = tuple(scalar_or_values(probability))
            coerce_fields(self, assignment=BernoulliAssignment(probability))
        elif isinstance(self.assignment, ClusterRandomization):
            coerce_fields(
                self,
                assignment=ClusterRandomization(
                    tuple(self.assignment.clusters), self.assignment.treated_clusters
                ),
            )
        elif isinstance(self.assignment, StratifiedRandomization):
            coerce_fields(
                self, assignment=StratifiedRandomization(dict(self.assignment.treated_per_block))
            )
        if not isinstance(
            self.assignment,
            (
                BernoulliAssignment,
                CompleteRandomization,
                ClusterRandomization,
                StratifiedRandomization,
                FactorialRandomization,
            ),
        ):
            raise CausalValueError("unsupported experiment assignment design")
        n = len(self.realized_assignment)
        # A column name was resolved to its array before this validation re-ran.
        realized = resolved(self.realized_assignment)
        if n == 0 or len(self.assignment_units) != n or len(self.outcome_units) != n:
            raise CausalValueError(
                "realized_assignment, assignment_units, and outcome_units must have equal non-zero length"
            )
        if any(
            not isinstance(unit, str) or not unit.strip()
            for unit in (*self.assignment_units, *self.outcome_units)
        ):
            raise CausalValueError("unit identifiers must be non-empty")
        if self.blocks is not None and (
            len(self.blocks) != n
            or any(not isinstance(block, str) or not block.strip() for block in self.blocks)
        ):
            raise CausalValueError("blocks must contain one non-empty string per outcome row")
        if (
            isinstance(self.treatment_arms, str)
            or len(self.treatment_arms) != 2
            or any(not isinstance(arm, str) or not arm.strip() for arm in self.treatment_arms)
            or self.treatment_arms[0] == self.treatment_arms[1]
        ):
            raise CausalValueError("treatment_arms must be two distinct non-empty labels")
        if any(not isinstance(assigned, (bool, np.bool_)) for assigned in self.realized_assignment):
            raise CausalValueError("realized_assignment entries must be bool")
        coerce_fields(self, realized_assignment=tuple(map(bool, self.realized_assignment)))
        if len(set(self.outcome_units)) != n:
            raise CausalValueError("outcome_units must identify one outcome row each")
        if (
            not isinstance(self.assignment, ClusterRandomization)
            and len(set(self.assignment_units)) != n
        ):
            raise CausalValueError(
                "Bernoulli and complete randomization require one assignment unit per outcome row"
            )
        if isinstance(self.assignment, BernoulliAssignment):
            probabilities = self.assignment.probabilities
            if not isinstance(probabilities, Real):
                probability_count = 1 if isinstance(probabilities, float) else len(probabilities)
                if probability_count not in (1, n):
                    raise CausalValueError(
                        "Bernoulli probabilities must be scalar or have one value per outcome row"
                    )
        if isinstance(self.assignment, CompleteRandomization) and self.assignment.treated >= n:
            raise CausalValueError("complete randomization treated count must be less than n")
        if isinstance(self.assignment, CompleteRandomization) and sum(realized) != (
            self.assignment.treated
        ):
            raise CausalValueError(
                "realized_assignment must contain exactly the declared treated count"
            )
        if isinstance(self.assignment, ClusterRandomization):
            if len(self.assignment.clusters) != n:
                raise CausalValueError("cluster IDs must have one entry per outcome row")
            distinct, expected = first_seen_codes(self.assignment_units)
            if list(self.assignment.clusters) != expected:
                raise CausalValueError(
                    "cluster randomization IDs must encode assignment_units in first-seen order"
                )
            if self.assignment.treated_clusters >= len(distinct):
                raise CausalValueError("treated_clusters must be less than the cluster count")
            assignments_by_cluster: dict[int, bool] = {}
            for cluster, assigned in zip(self.assignment.clusters, realized, strict=True):
                if (
                    cluster in assignments_by_cluster
                    and assignments_by_cluster[cluster] != assigned
                ):
                    raise CausalValueError(
                        "realized_assignment must be constant within each randomized cluster"
                    )
                assignments_by_cluster[cluster] = assigned
            if sum(assignments_by_cluster.values()) != self.assignment.treated_clusters:
                raise CausalValueError(
                    "realized_assignment must treat exactly the declared cluster count"
                )
        if isinstance(self.assignment, StratifiedRandomization):
            if self.blocks is None:
                raise CausalValueError("stratified randomization requires one block label per row")
            observed_blocks = set(self.blocks)
            if observed_blocks != set(self.assignment.treated_per_block):
                raise CausalValueError(
                    "treated_per_block keys must match the observed block labels"
                )
            for block, treated_count in self.assignment.treated_per_block.items():
                indices = [i for i, value in enumerate(self.blocks) if value == block]
                if treated_count > len(indices) - 2:
                    raise CausalValueError(
                        "each block needs at least two treated and two control assignment units"
                    )
                if sum(realized[i] for i in indices) != treated_count:
                    raise CausalValueError(
                        f"realized_assignment must contain exactly {treated_count} treated units in block {block!r}"
                    )
        if isinstance(self.assignment, FactorialRandomization):
            factorial = self.assignment
            if self.blocks is not None:
                raise CausalValueError("factorial design does not combine with block metadata")
            if len(factorial.second_factor_assignment) != n or sum(factorial.cell_counts) != n:
                raise CausalValueError(
                    "factorial second-factor assignment and four-cell counts must align with rows"
                )
            observed = [0, 0, 0, 0]
            for primary, second in zip(
                realized, resolved(factorial.second_factor_assignment), strict=True
            ):
                observed[int(primary) + 2 * int(second)] += 1
            if tuple(observed) != factorial.cell_counts:
                raise CausalValueError(
                    "observed factorial assignments must match the four declared cell counts"
                )
        if self.estimand != "itt":
            raise CausalValueError("RandomizedEffect currently supports the ITT estimand")


@dataclass(frozen=True, slots=True)
class FixedCUPED:
    """Pre-assignment covariate with a coefficient fixed outside this trial's outcomes."""

    covariate: str
    coefficient: float

    def __post_init__(self) -> None:
        if not isinstance(self.covariate, str) or not self.covariate.strip():
            raise CausalValueError("CUPED covariate must be a non-empty column name")
        if not np.isfinite(self.coefficient):
            raise CausalValueError("fixed CUPED coefficient must be finite")


@dataclass(frozen=True, slots=True)
class EstimatedCUPED:
    """Pre-assignment covariate whose pooled outcome slope is estimated from this trial's rows.

    The adjusted contrast residualizes the outcome by the slope of the outcome on the centred
    covariate, estimated over both arms, then takes the Horvitz-Thompson contrast of the
    residuals. The standard error treats the slope as fixed, so the uncertainty of its estimation
    is not propagated. Bernoulli assignment only: a slope learned from the rows is not
    exchangeable the way a coefficient fixed outside the trial is (:class:`FixedCUPED`).
    """

    covariate: str

    def __post_init__(self) -> None:
        if not isinstance(self.covariate, str) or not self.covariate.strip():
            raise CausalValueError("CUPED covariate must be a non-empty column name")


@dataclass(frozen=True, slots=True)
class CUPAC:
    """CUPED whose covariate is a prediction fixed from pre-assignment information.

    The prediction is one column on the randomization unit. Aggregating a finer grain, such as
    orders up to a user or cluster, is the caller's step, done before these outcomes are used.
    The predictive model is not fit here, and its error is not in the reported variance.

    ``coefficient`` set: the slope was locked outside this trial. The residual is fixed CUPED,
    on Bernoulli rows or on cluster totals. ``coefficient`` omitted: the slope is estimated
    from this trial. On Bernoulli rows that is the pooled outcome-on-covariate slope. On a
    cluster design it is the ordinary least-squares slope of the cluster outcome totals on the
    cluster prediction totals, and the Neyman variance treats that slope as fixed.
    """

    covariate: str
    coefficient: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.covariate, str) or not self.covariate.strip():
            raise CausalValueError("CUPAC covariate must be a non-empty column name")
        if self.coefficient is not None and not np.isfinite(self.coefficient):
            raise CausalValueError("CUPAC coefficient must be finite")


def _check_sampling_weights_design(query: RandomizedEffect) -> None:
    """Sampling weights are read by unadjusted Bernoulli and complete randomization of units."""
    if isinstance(query.weights, str) and not query.weights.strip():
        raise CausalValueError("weights must name a data column or hold one weight per row")
    unsupported = (
        isinstance(query.design, MultiArmExperimentDesign)
        or query.cuped is not None
        or query.estimated_cuped is not None
        or query.cupac is not None
        or bool(query.ancova_covariates)
        or query.exact_randomization_test
        or not isinstance(query.design.assignment, (BernoulliAssignment, CompleteRandomization))
    )
    if unsupported:
        raise CausalUnsupportedError(
            "weights= are read by unadjusted Bernoulli and complete randomization of units; "
            "cluster, stratified, factorial, multi-arm, CUPED, ANCOVA and exact-randomization "
            "designs have no sampling-weighted contrast",
            reason_code="option_not_applicable",
        )


@dataclass(frozen=True, slots=True)
class RandomizedEffect:
    """Intention-to-treat contrast carried through the ordinary analysis API.

    Bernoulli, complete, stratified, and cluster designs use their corresponding
    design-based point estimates and variance contracts. Other design families
    are explicitly refused by the retained analysis route.

    ``cuped=FixedCUPED(...)`` adjusts by a pre-assignment covariate with a coefficient fixed
    outside the trial. It composes with Bernoulli rows and with cluster randomization; under a
    cluster design the adjustment is applied to cluster totals, so the cluster stays the unit of
    analysis and the estimand stays the unadjusted per-row ITT. A coefficient learned from the
    rows (``ancova_covariates``) is Bernoulli-only. Each adjusted route has its own graphless
    support row; neither inherits the unadjusted design's support.

    ``estimated_cuped=EstimatedCUPED(...)`` adjusts a Bernoulli design by the pooled slope of a
    pre-assignment covariate estimated from the rows themselves (same-sample CUPED). It is the
    compiled route of :func:`estimate_cuped_effect` (estimator
    ``randomized.estimated_cuped_ht_itt``) and returns the same effect and standard error, with
    a pointwise 95% interval where the Bernoulli score interval is supported. The result's
    ``adjustment_coefficient`` is that pooled slope.

    ``cupac=CUPAC(...)`` is that adjustment when the column is a prediction fixed from
    pre-assignment information. A locked coefficient uses the fixed-CUPED route. An omitted
    coefficient estimates the slope: the Bernoulli pooled slope, or, under cluster
    randomization, the slope of the cluster totals. The result records
    ``pre_assignment_prediction`` in place of the measured-covariate assumption.

    ``weights="w"`` names a column of sampling weights (or gives one weight per row) for an
    unadjusted Bernoulli or completely randomized design. The estimate is then the
    intention-to-treat effect in the weighted population: the difference of the arms' Hajek
    means with each row weighted by its sampling weight over the known probability of its
    assigned arm, weights normalized to mean one (the estimate does not depend on their
    scale). The variance linearizes the two ratio means treating units as independent draws
    (Neyman's conservative bound for equal weights); rows of weight zero are excluded and
    counted, and the Kish effective sample size is reported with the result. No interval is
    published: its coverage is a separate, not_measured claim.
    """

    outcome: str
    design: ExperimentDesign | MultiArmExperimentDesign
    _: KW_ONLY
    cuped: FixedCUPED | None = None
    estimated_cuped: EstimatedCUPED | None = None
    cupac: CUPAC | None = None
    ancova_covariates: tuple[str, ...] = ()
    exact_randomization_test: bool = False
    weights: str | Sequence[float] | None = None
    kind: Literal["randomized_effect"] = field(default="randomized_effect", init=False, repr=False)

    #: Recurse into the design so its column-name inputs resolve at prepare.
    _COLUMN_NESTED = ("design",)

    def __post_init__(self) -> None:
        if not isinstance(self.outcome, str) or not self.outcome.strip():
            raise CausalValueError("outcome must be a non-empty variable name")
        if self.weights is not None:
            _check_sampling_weights_design(self)
        # The design's row-length checks below re-run when resolve_columns rebuilds
        # this query with the design resolved against the data.
        deferred = getattr(self.design, "_deferred_columns", False)
        if isinstance(self.design, MultiArmExperimentDesign):
            if (
                self.cuped is not None
                or self.estimated_cuped is not None
                or self.cupac is not None
                or self.ancova_covariates
                or self.exact_randomization_test
            ):
                raise CausalValueError(
                    "multi-arm contrasts do not combine with CUPED, ANCOVA, or exact Fisher inference"
                )
            return
        if self.cupac is not None:
            if not isinstance(self.cupac, CUPAC) or self.cupac.covariate == self.outcome:
                raise CausalValueError("CUPAC requires a distinct pre-assignment prediction")
            if self.cuped is not None or self.estimated_cuped is not None or self.ancova_covariates:
                raise CausalValueError(
                    "CUPAC is the prediction form of CUPED and does not combine with another "
                    "CUPED declaration or with ANCOVA"
                )
            if self.cupac.coefficient is None:
                if self.exact_randomization_test or not isinstance(
                    self.design.assignment, (BernoulliAssignment, ClusterRandomization)
                ):
                    raise CausalValueError(
                        "a CUPAC slope estimated from this trial requires Bernoulli or cluster "
                        "assignment and cannot combine with exact randomization inference"
                    )
            elif not isinstance(
                self.design.assignment, (BernoulliAssignment, ClusterRandomization)
            ):
                raise CausalValueError(
                    "CUPAC with a coefficient fixed outside the trial requires Bernoulli or "
                    "cluster assignment"
                )
        if self.estimated_cuped is not None:
            if (
                not isinstance(self.estimated_cuped, EstimatedCUPED)
                or self.estimated_cuped.covariate == self.outcome
            ):
                raise CausalValueError("CUPED requires a distinct pre-assignment covariate")
            if (
                self.cuped is not None
                or self.ancova_covariates
                or self.exact_randomization_test
                or not isinstance(self.design.assignment, BernoulliAssignment)
            ):
                raise CausalValueError(
                    "estimated-slope CUPED requires Bernoulli assignment and cannot combine with "
                    "fixed CUPED, ANCOVA, or exact randomization inference"
                )
        if self.cuped is not None:
            if not isinstance(self.cuped, FixedCUPED) or self.cuped.covariate == self.outcome:
                raise CausalValueError("CUPED requires a distinct pre-assignment covariate")
            if not isinstance(self.design.assignment, (BernoulliAssignment, ClusterRandomization)):
                raise CausalValueError(
                    "retained fixed CUPED requires Bernoulli or cluster assignment; a coefficient "
                    "fixed outside the trial keeps the design's own unit of analysis"
                )
        if self.ancova_covariates:
            if (
                not isinstance(self.ancova_covariates, tuple)
                or any(
                    not isinstance(name, str) or not name.strip() for name in self.ancova_covariates
                )
                or len(set(self.ancova_covariates)) != len(self.ancova_covariates)
                or self.outcome in self.ancova_covariates
            ):
                raise CausalValueError(
                    "ANCOVA requires distinct, non-empty pre-assignment covariate names separate from outcome"
                )
            if self.cuped is not None or not isinstance(
                self.design.assignment, BernoulliAssignment
            ):
                raise CausalValueError(
                    "retained ANCOVA requires Bernoulli assignment and cannot combine with fixed CUPED"
                )
            if (
                not deferred
                and len(self.design.realized_assignment) <= len(self.ancova_covariates) + 2
            ):
                raise CausalValueError("ANCOVA requires residual degrees of freedom")
        if (
            isinstance(self.design.assignment, FactorialRandomization)
            and self.exact_randomization_test
        ):
            raise CausalValueError(
                "exact Fisher inference is only available for unadjusted complete two-arm designs"
            )
        if self.exact_randomization_test and (
            type(self.exact_randomization_test) is not bool
            or self.cuped is not None
            or self.cupac is not None
            or self.ancova_covariates
            or not isinstance(self.design.assignment, (CompleteRandomization, BernoulliAssignment))
        ):
            raise CausalValueError(
                "randomization inference requires an unadjusted complete two-arm design, "
                "or an unadjusted Bernoulli design of at most twenty rows"
            )

    def attrition_bounds(
        self,
        data: object,
        *,
        outcome_support: tuple[float, float],
        level: float | None = None,
        sampling: Literal["independent_superpopulation_units"] | None = None,
    ) -> AttritionBounds:
        """Bound this experiment's ITT using its original randomized denominators.

        Support must cover both potential outcomes. Supply one data row per randomized
        unit, including missing outcomes. A confidence level requires an explicit
        sampling="independent_superpopulation_units" declaration.
        """
        from ._columns import resolve_query
        from ._data import as_columns
        from .attrition_bounds import randomized_attrition_bounds

        if sampling is not None and sampling != "independent_superpopulation_units":
            raise CausalValueError("unknown attrition sampling declaration")
        if level is not None and sampling is None:
            raise CausalValueError(
                "an attrition confidence interval requires explicitly declared "
                "independent superpopulation units"
            )
        query, cohort = resolve_query(self, data)
        design = query.design
        if (
            not isinstance(design, ExperimentDesign)
            or not isinstance(design.assignment, (BernoulliAssignment, CompleteRandomization))
            or query.weights is not None
            or query.ancova_covariates
            or query.cuped is not None
            or query.estimated_cuped is not None
            or query.cupac is not None
            or query.exact_randomization_test
        ):
            raise CausalUnsupportedError(
                "attrition bounds require an unadjusted two-arm Bernoulli or complete design",
                reason_code="route_not_supported",
            )
        if isinstance(design.assignment, BernoulliAssignment):
            probabilities = design.assignment.probabilities
            if (
                not isinstance(probabilities, Real)
                and len(set(cast("Sequence[float]", probabilities))) != 1
            ):
                raise CausalUnsupportedError(
                    "attrition bounds require a common Bernoulli assignment probability",
                    reason_code="route_not_supported",
                )
        names, columns = as_columns(cohort)
        if query.outcome not in names:
            raise CausalValueError(f"outcome column {query.outcome!r} is missing from data")
        return randomized_attrition_bounds(
            [int(assigned) for assigned in resolved(design.realized_assignment)],
            columns[names.index(query.outcome)],
            outcome_support=outcome_support,
            level=level,
        )

    def to_interference_query(self) -> InterferenceQuery:
        """Lower ITT to the shared native randomization estimator contract."""
        if isinstance(self.design, MultiArmExperimentDesign):
            raise CausalValueError(
                "multi-arm designs have no two-arm ITT lowering; use analyze or prepare"
            )
        if isinstance(self.design.assignment, StratifiedRandomization):
            raise CausalValueError(
                "stratified randomization has a direct estimator but no retained analyze support cell"
            )
        return InterferenceQuery(
            self.design.assignment,
            NeighborCount(),
            ExposureContrast(
                self.outcome,
                ExposureLevel(0.0, 0.0),
                ExposureLevel(1.0, 0.0),
            ),
            network=(),
            realized_assignment=self.design.realized_assignment,
        )

    def estimate(
        self, data: object, *, execution: Execution | None = None
    ) -> RandomizedExperimentEstimate:
        """Run the native randomization estimator and retain the design record.

        This direct estimator utility supports the underlying Bernoulli,
        complete, and cluster assignment kernels. Its variance is a
        conservative design-based variance bound, not a calibrated interval
        or a support-matrix support. Exact randomization inference is available
        through the retained ``analyze`` or ``prepare`` route.

        The stratified design is deprecated here: ``analyze`` with the same query runs the
        compiled ``RandomizedEffect`` route, which returns the same effect and variance bound.
        """
        if (
            not isinstance(self.design, MultiArmExperimentDesign)
            and isinstance(self.design.assignment, StratifiedRandomization)
            and not (
                self.exact_randomization_test
                or self.ancova_covariates
                or self.cuped is not None
                or self.estimated_cuped is not None
                or self.cupac is not None
            )
        ):
            _deprecation.direct_path_deprecated(
                "antecedent.experiment.RandomizedEffect.estimate (stratified design)",
                "antecedent.analyze(data, query=RandomizedEffect(outcome, design))",
            )
        if isinstance(self.design, MultiArmExperimentDesign):
            raise CausalUnsupportedError(
                "multi-arm RandomizedEffect requires analyze or prepare to retain every arm and the assignment record",
                reason_code="route_not_supported",
            )
        if self.exact_randomization_test or self.ancova_covariates:
            raise CausalUnsupportedError(
                "exact randomization inference requires analyze or prepare; ANCOVA also requires this retained inference contract",
                reason_code="route_not_supported",
            )
        if isinstance(self.design.assignment, FactorialRandomization):
            raise CausalUnsupportedError(
                "factorial contrasts require analyze or prepare to retain all three estimands and their variance contracts",
                reason_code="route_not_supported",
            )
        if self.cuped is not None or self.estimated_cuped is not None or self.cupac is not None:
            raise CausalUnsupportedError(
                "CUPED is available through analyze or prepare; the direct estimator does not retain its adjustment",
                reason_code="route_not_supported",
            )

        assignment_kind: Literal["bernoulli", "stratified", "complete", "cluster"] = (
            "bernoulli"
            if isinstance(self.design.assignment, BernoulliAssignment)
            else "stratified"
            if isinstance(self.design.assignment, StratifiedRandomization)
            else "complete"
            if isinstance(self.design.assignment, CompleteRandomization)
            else "cluster"
        )
        realized = resolved(self.design.realized_assignment)
        if isinstance(self.design.assignment, StratifiedRandomization):
            from ._data import as_columns

            names, columns = as_columns(data)
            if self.outcome not in names:
                raise CausalValueError(f"outcome column {self.outcome!r} is missing from data")
            estimated_raw = _estimate_stratified_effect(
                np.asarray(columns[names.index(self.outcome)], dtype=np.float64),
                list(realized),
                list(self.design.blocks or ()),
            )
            effect, variance_bound, minimum_probability, _ = map(float, estimated_raw)
        else:
            estimated = estimate_interference(
                data,
                assignment=realized,
                edges=(),
                query=self.to_interference_query(),
                execution=execution,
            )
            effect = estimated.contrast.horvitz_thompson
            variance_bound = estimated.contrast.conservative_variance
            minimum_probability = estimated.minimum_exposure_probability
        return RandomizedExperimentEstimate(
            effect=effect,
            variance_upper_bound=variance_bound,
            assignment_design=assignment_kind,
            assignment_units=tuple(self.design.assignment_units),
            outcome_units=tuple(self.design.outcome_units),
            blocks=(
                tuple(resolved(self.design.blocks)) if self.design.blocks is not None else None
            ),
            treatment_arms=self.design.treatment_arms,
            control_units=len(realized) - sum(realized),
            treatment_units=sum(realized),
            minimum_assignment_probability=minimum_probability,
            uncertainty=(
                "stratified_neyman_variance_upper_bound_no_interval"
                if isinstance(self.design.assignment, StratifiedRandomization)
                else "complete_neyman_variance_upper_bound_no_interval"
                if isinstance(self.design.assignment, CompleteRandomization)
                else "cluster_conservative_variance_bound_no_interval"
                if isinstance(self.design.assignment, ClusterRandomization)
                else "bernoulli_ht_design_variance_no_interval"
            ),
            support_status="unsupported_direct_estimator_utility",
        )


@dataclass(frozen=True, slots=True)
class RandomizedExperimentEstimate:
    """Native randomized estimate with retained design and unit mapping.

    The legacy ``variance_upper_bound`` field is a sequence sandwich variance
    estimate for switchback designs. Read ``uncertainty`` for its semantics.
    ``adjustment_coefficient`` is the pooled slope of an estimated CUPED or
    cluster-CUPAC fit, and is absent for every other design.
    ``adjustment_coefficients`` holds the ANCOVA coefficient on each ``ancova_covariates`` column
    as ``(name, coefficient)`` pairs in declaration order, and is empty without covariates.
    """

    effect: float
    variance_upper_bound: float
    assignment_design: Literal[
        "bernoulli",
        "complete",
        "cluster",
        "stratified",
        "switchback",
        "factorial_2x2",
        "factorial_2x2_bernoulli",
        "multi_arm",
    ]
    assignment_units: tuple[str, ...]
    outcome_units: tuple[str, ...]
    blocks: tuple[str, ...] | None
    treatment_arms: tuple[str, str]
    control_units: int
    treatment_units: int
    minimum_assignment_probability: float
    uncertainty: str
    support_status: str
    periods: tuple[str, ...] | None = None
    estimand: Literal[
        "itt", "cace_late", "treatment_on_treated", "factorial_primary_main_effect", "multi_arm_itt"
    ] = "itt"
    intention_to_treat_effect: float | None = None
    first_stage_effect: float | None = None
    received_treatment: tuple[bool, ...] | None = None
    randomization_p_value: float | None = None
    randomization_allocations: int | None = None
    second_factor_effect: float | None = None
    factorial_interaction: float | None = None
    second_factor_variance: float | None = None
    factorial_interaction_variance: float | None = None
    multi_arm_values: tuple[tuple[str, float, float, int], ...] = ()
    standard_error: float | None = None
    interval_95: tuple[float, float] | None = None
    second_factor_interval_95: tuple[float, float] | None = None
    factorial_interaction_interval_95: tuple[float, float] | None = None
    multi_arm_intervals_95: tuple[tuple[float, float] | None, ...] = ()
    adjustment_coefficient: float | None = None
    adjustment_coefficients: tuple[tuple[str, float], ...] = ()

    @property
    def multi_arm_contrasts(self) -> tuple[MultiArmContrast, ...]:
        """Named contrasts with variance bounds and supported pointwise intervals."""
        if not self.multi_arm_values:
            return ()
        control = self.multi_arm_values[0]
        return tuple(
            MultiArmContrast(
                label,
                value,
                value - control[1],
                2.0 * (variance + control[2]),
                support,
                self.multi_arm_intervals_95[index]
                if index < len(self.multi_arm_intervals_95)
                else None,
            )
            for index, (label, value, variance, support) in enumerate(
                self.multi_arm_values[1:], start=1
            )
        )

    @property
    def variance(self) -> float:
        """Design-aware variance estimate or bound identified by ``uncertainty``."""
        return self.variance_upper_bound


@dataclass(frozen=True, slots=True)
class ComplierEffect:
    """Wald CACE/LATE from Bernoulli encouragement and observed receipt.

    Exclusion, monotonicity, and independent assignment units are declared
    identifying assumptions. The retained result has no calibrated interval.
    """

    outcome: str
    design: ExperimentDesign
    received_treatment: Sequence[bool] | str
    kind: Literal["complier_effect"] = field(default="complier_effect", init=False, repr=False)
    _deferred_columns: bool = field(default=False, init=False, repr=False, compare=False)

    #: The row-aligned treatment receipt may instead name a data column.
    _COLUMN_FIELDS = {"received_treatment": "bool"}
    #: Recurse into the carried design so its column-name inputs resolve at prepare.
    _COLUMN_NESTED = ("design",)

    def __post_init__(self) -> None:
        if hold_unresolved(self):
            return
        if not isinstance(self.outcome, str) or not self.outcome.strip():
            raise CausalValueError("outcome must be a non-empty variable name")
        if not isinstance(self.design.assignment, BernoulliAssignment):
            raise CausalValueError("retained CACE/LATE requires Bernoulli randomization")
        receipt = tuple(self.received_treatment)
        if len(receipt) != len(self.design.realized_assignment) or any(
            not isinstance(value, (bool, np.bool_)) for value in receipt
        ):
            raise CausalValueError("treatment receipt must be row-aligned booleans")
        coerce_fields(self, received_treatment=tuple(map(bool, receipt)))


@dataclass(frozen=True, slots=True)
class TreatmentOnTreated:
    """Effect among treatment recipients under one-sided noncompliance.

    Assignment is independent Bernoulli encouragement. The caller asserts
    exclusion and that a control-assigned unit could never receive treatment;
    observed control-arm receipt is checked. Under these claims recipients are
    compliers, so the Wald ratio identifies their mean treatment effect.
    """

    outcome: str
    design: ExperimentDesign
    received_treatment: Sequence[bool]
    kind: Literal["treatment_on_treated"] = field(
        default="treatment_on_treated", init=False, repr=False
    )

    def __post_init__(self) -> None:
        ComplierEffect(self.outcome, self.design, self.received_treatment)
        receipt = tuple(self.received_treatment)
        if any(
            received and not assigned
            for received, assigned in zip(receipt, self.design.realized_assignment, strict=True)
        ):
            raise CausalValueError(
                "treatment-on-treated requires no control-assigned treatment receipt"
            )
        coerce_fields(self, received_treatment=receipt)


@dataclass(frozen=True, slots=True)
class ComplierEffectEstimate:
    """ITT and Wald CACE/LATE for a randomized binary encouragement."""

    intention_to_treat_effect: float
    first_stage_effect: float
    complier_average_causal_effect: float
    standard_error: float
    interval_95: tuple[float, float] | None = None
    estimand: str = "cace_late"
    uncertainty: str = "asymptotic_influence_function_standard_error"
    support_status: str = _direct_status.UNSUPPORTED_DIRECT_ESTIMATOR_UTILITY
    assumptions: tuple[str, ...] = (
        "random assignment of the encouragement with known positive probabilities",
        "exclusion restriction: assignment affects outcome only through treatment receipt",
        "monotonicity: no unit is induced to do the opposite by assignment",
        "non-zero first stage and consistency",
        "independent assignment units for the reported influence-function standard error",
    )


@dataclass(frozen=True, slots=True)
class CUPEDEstimate:
    """A Bernoulli intention-to-treat effect adjusted by one pre-treatment covariate (CUPED).

    Returned by :func:`estimate_cuped_effect`. A point estimate with a standard error; no interval
    is reported.

    Fields:

    * ``effect`` -- the Horvitz-Thompson ITT contrast of the covariate-residualized outcomes,
      with the declared assignment probabilities.
    * ``adjustment_coefficient`` -- the pooled outcome-on-covariate slope used to residualize.
    * ``standard_error`` -- asymptotic standard error under independent assignment units.
    * ``uncertainty``, ``support_status`` and ``assumptions`` -- fixed labels: what the standard
      error covers, that this is an unsupported direct estimator utility, and its premises (the
      covariate was measured before assignment).
    """

    effect: float
    adjustment_coefficient: float
    standard_error: float
    uncertainty: str = "asymptotic_independent_unit_standard_error"
    support_status: str = _direct_status.UNSUPPORTED_DIRECT_ESTIMATOR_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )
    assumptions: tuple[str, ...] = (
        "known independent Bernoulli assignment probabilities",
        "the pre-treatment covariate is measured before assignment",
        "independent assignment units",
    )


@_direct_evidence.producer(
    native=("estimate_cuped_effect",),
)
def estimate_cuped_effect(
    outcomes: Sequence[float],
    covariate: Sequence[float],
    assignment: Sequence[bool],
    propensity: float | Sequence[float],
) -> CUPEDEstimate:
    """Estimate a precision-adjusted Bernoulli ITT using one CUPED covariate."""
    _deprecation.direct_path_deprecated(
        "antecedent.experiment.estimate_cuped_effect",
        "antecedent.analyze(data, query=RandomizedEffect(outcome, design, "
        "estimated_cuped=EstimatedCUPED(covariate)))",
    )
    y = np.asarray(outcomes, dtype=np.float64)
    x = np.asarray(covariate, dtype=np.float64)
    if y.ndim != 1 or y.size < 2 or x.shape != y.shape:
        raise CausalValueError(
            "outcomes and covariate must be one-dimensional arrays with equal rows"
        )
    z = _binary_assignment(assignment, len(y), "assignment")
    p = np.asarray(propensity, dtype=np.float64)
    if p.ndim == 0:
        p = np.full(len(y), float(p), dtype=np.float64)
    if p.ndim != 1 or len(p) not in (1, len(y)):
        raise CausalValueError("propensity must be scalar or one value per unit")
    try:
        raw = _estimate_cuped_effect(y, x, z, p)
    except ValueError as error:
        raise CausalValueError(str(error)) from error
    return CUPEDEstimate(*raw)


@dataclass(frozen=True, slots=True)
class ANCOVAEstimate:
    """Multi-covariate randomized ANCOVA with an HC0 standard error."""

    effect: float
    adjustment_coefficients: tuple[tuple[str, float], ...]
    standard_error: float
    treated_support: int
    control_support: int
    uncertainty: str = "hc0_independent_unit_standard_error_no_interval"
    support_status: str = _direct_status.UNSUPPORTED_DIRECT_ESTIMATOR_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )
    assumptions: tuple[str, ...] = (
        "independent Bernoulli assignment with a common known probability",
        "all adjustment covariates were measured before assignment",
        "linear additive outcome model with a common additive treatment effect",
        "independent outcome units and homoskedasticity not required for HC0 consistency",
    )


def _require_common_bernoulli_design(design: object) -> None:
    """Refuse a design that is not a Bernoulli assignment with one common propensity."""
    if not isinstance(design, ExperimentDesign) or not isinstance(
        design.assignment, BernoulliAssignment
    ):
        raise CausalValueError("ANCOVA requires a Bernoulli ExperimentDesign")
    probabilities = design.assignment.probabilities
    _require_common_bernoulli_probability(
        [float(probabilities)]
        if isinstance(probabilities, Real)
        else [float(value) for value in cast(Sequence[float], probabilities)]
    )


@_direct_evidence.producer(
    native=("estimate_ancova_effect",),
)
def estimate_ancova_effect(
    data: object,
    *,
    outcome: str,
    design: ExperimentDesign,
    covariates: Sequence[str],
) -> ANCOVAEstimate:
    """Fit a multi-covariate OLS ANCOVA for independent Bernoulli assignment.

    Returns the treatment coefficient, adjustment coefficients, and HC0
    independent-row sandwich standard error. The API requires a common
    Bernoulli propensity and does not produce a confidence interval or a
    support-matrix support.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.experiment.estimate_ancova_effect",
        "antecedent.analyze(data, query=RandomizedEffect(outcome, design, "
        "ancova_covariates=covariates))",
    )
    from ._data import as_columns

    _require_common_bernoulli_design(design)
    if len(set(design.assignment_units)) != len(design.assignment_units):
        raise CausalValueError("ANCOVA HC0 uncertainty requires independent unit-level assignment")
    covariate_names = tuple(covariates)
    if not covariate_names or len(set(covariate_names)) != len(covariate_names):
        raise CausalValueError("covariates must contain unique non-empty column names")
    if any(not isinstance(name, str) or not name.strip() for name in covariate_names):
        raise CausalValueError("covariates must contain unique non-empty column names")
    names, columns = as_columns(data)
    required = (outcome, *covariate_names)
    missing = [name for name in required if name not in names]
    if missing:
        raise CausalValueError(f"ANCOVA columns are missing: {', '.join(missing)}")
    y = np.asarray(columns[names.index(outcome)], dtype=np.float64)
    x = np.column_stack(
        [np.asarray(columns[names.index(name)], dtype=np.float64) for name in covariate_names]
    )
    if y.ndim != 1 or y.size != len(design.realized_assignment) or x.shape[0] != y.size:
        raise CausalValueError("ANCOVA outcomes, covariates, and design rows must align")
    try:
        raw = _estimate_ancova_effect(y, list(resolved(design.realized_assignment)), x)
    except ValueError as error:
        raise CausalValueError(str(error)) from error
    effect, standard_error, coefficients, treated, control = raw
    return ANCOVAEstimate(
        float(effect),
        tuple(
            (name, float(value)) for name, value in zip(covariate_names, coefficients, strict=True)
        ),
        float(standard_error),
        int(treated),
        int(control),
    )


@dataclass(frozen=True, slots=True)
class RandomizationTest:
    """An exact two-sided randomization test of the sharp null of no effect for any unit.

    Returned by :func:`exact_randomization_test`. A test, not an interval: it does not address the
    weak null of zero average effect.

    Fields:

    * ``observed_effect`` -- the Horvitz-Thompson contrast under the realized assignment
      (outcomes weighted by the inverse of the declared assignment probabilities).
    * ``exact_two_sided_p_value`` -- the probability, over every assignment the declared Bernoulli
      design can produce (each weighted by its assignment probability), of a statistic at least
      as extreme as the observed one.
    * ``assignments_enumerated`` -- the assignments enumerated (at most ``2**20``).
    * ``null``, ``uncertainty`` and ``support_status`` -- fixed labels.
    """

    observed_effect: float
    exact_two_sided_p_value: float
    assignments_enumerated: int
    null: str = "sharp_no_effect"
    uncertainty: str = "exact_randomization_test_under_declared_bernoulli_design"
    support_status: str = _direct_status.UNSUPPORTED_DIRECT_INFERENCE_UTILITY
    direct_evidence: _direct_evidence.DirectEvidence | None = field(
        default=None, kw_only=True, compare=False
    )


@_direct_evidence.producer(
    native=("exact_randomization_test",),
)
def exact_randomization_test(
    outcomes: Sequence[float], assignment: Sequence[bool], propensity: float | Sequence[float]
) -> RandomizationTest:
    """Enumerate a two-sided Bernoulli randomization test of the sharp null.

    Exact enumeration is limited to 20 independent assignment units. This is a
    test of the sharp no-effect null, not a confidence interval or a weak-null
    test, and it does not create a supported support coordinate.
    """
    _deprecation.direct_path_deprecated(
        "antecedent.experiment.exact_randomization_test",
        "antecedent.analyze(data, query=RandomizedEffect(outcome, design, "
        "exact_randomization_test=True))",
    )
    y = np.asarray(outcomes, dtype=np.float64)
    if y.ndim != 1 or y.size == 0 or y.size > 20 or not np.isfinite(y).all():
        raise CausalValueError("outcomes must be finite with 1 to 20 assignment units")
    z = _binary_assignment(assignment, len(y), "assignment")
    p = np.asarray(propensity, dtype=np.float64)
    if p.ndim == 0:
        p = np.full(len(y), float(p), dtype=np.float64)
    if p.ndim != 1 or len(p) not in (1, len(y)):
        raise CausalValueError("propensity must be scalar or one value per unit")
    try:
        observed, p_value, allocations = _exact_randomization_test(y, z, p)
    except ValueError as error:
        raise CausalValueError(str(error)) from error
    return RandomizationTest(float(observed), float(p_value), int(allocations))


@dataclass(frozen=True, slots=True)
class MultiArmContrast:
    """One arm of a multi-arm randomized experiment, compared with the control arm.

    Read from :attr:`RandomizedExperimentEstimate.multi_arm_contrasts`.

    Fields:

    * ``action`` -- the arm label.
    * ``value`` -- the estimated mean outcome under this arm.
    * ``effect_vs_control`` -- ``value`` minus the control arm's mean.
    * ``variance_bound_vs_control`` -- a covariance-free upper bound on the variance of
      ``effect_vs_control`` (twice the sum of the two arm variances).
    * ``observed_support`` -- the units observed under this arm.
    * ``interval_95`` -- a supported pointwise 95% interval, or ``None`` when none is reported.
    """

    action: str
    value: float
    effect_vs_control: float
    variance_bound_vs_control: float
    observed_support: int
    interval_95: tuple[float, float] | None = None


def _binary_assignment(values: Sequence[bool], n: int, name: str) -> list[bool]:
    raw = list(values)
    if len(raw) != n:
        raise CausalValueError(f"{name} must have one value per outcome row")
    if any(not isinstance(value, (bool, np.bool_)) for value in raw):
        raise CausalValueError(f"{name} must contain only booleans")
    return [bool(value) for value in raw]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRandomizedQuantile:
    """A fixed randomized trial and its declared threshold grid."""

    _program: _native.PreparedRandomizedQuantile
    _policy: Execution

    def run(self, *, execution: Execution | None = None) -> _native.RandomizedQuantileResult:
        """Invert the arm CDFs and return the difference, densities, influences and interval."""
        policy = self._policy if execution is None else resolve_execution(execution)
        _check_quantile_cancel(policy)
        result = policy._call(self._program.run)
        _check_quantile_cancel(policy)
        return result


def _check_quantile_cancel(policy: Execution) -> None:
    if policy.cancel is not None and policy.cancel.is_cancelled():
        raise CausalCancelledError("randomized quantile calculation cancelled")


def _quantile_column(values: Sequence[float], name: str) -> list[float]:
    # The dtype already proves the scalar contract for ordinary float arrays.
    if type(values) is np.ndarray and values.ndim == 1 and values.dtype == np.float64:
        return cast(list[float], values.tolist())
    return [value if type(value) is float else _real(value, name) for value in values]


def prepare_randomized_quantile_on_grid(
    outcome: Sequence[float],
    treated: Sequence[bool],
    *,
    thresholds: Sequence[float],
    tau: float,
    execution: Execution | None = None,
) -> PreparedRandomizedQuantile:
    """Bind the unadjusted randomized quantile contrast on a strictly increasing grid.

    Supply a Boolean assignment per outcome and a quantile level in (0, 1). The
    caller asserts independent rows and randomized assignment. Each run checks
    arm support and computes the iid influence standard error and 95% normal interval.
    """
    policy = resolve_execution(execution)
    _check_quantile_cancel(policy)
    assignment = _binary_assignment(treated, len(outcome), "treated")
    program = policy._call(
        _native.prepare_randomized_quantile_grid,
        _quantile_column(outcome, "outcome"),
        assignment,
        _quantile_column(thresholds, "threshold"),
        _real(tau, "tau"),
    )
    return PreparedRandomizedQuantile(program, policy)


__all__ = [
    "PreparedRandomizedQuantile",
    "prepare_randomized_quantile_on_grid",
    "ANCOVAEstimate",
    "ComplierEffect",
    "ComplierEffectEstimate",
    "TreatmentOnTreated",
    "CUPEDEstimate",
    "CUPAC",
    "EstimatedCUPED",
    "FixedCUPED",
    "FactorialRandomization",
    "ExperimentDesign",
    "MultiArmContrast",
    "MultiArmExperimentDesign",
    "RandomizedEffect",
    "RandomizedExperimentEstimate",
    "RandomizationTest",
    "StratifiedRandomization",
    "SwitchbackDesign",
    "SwitchbackEffect",
    "SwitchbackEstimate",
    "estimate_cuped_effect",
    "estimate_ancova_effect",
    "exact_randomization_test",
]
