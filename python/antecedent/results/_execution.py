"""Shared analyst-facing behavior for immutable execution results."""

from __future__ import annotations

import os
import re
import struct
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, ClassVar, Literal, get_args

if TYPE_CHECKING:
    from .._artifact_protocol import ExportedArtifact
    from .._workflow import LoadedResult
    from ..mnar_sensitivity import MnarResult
    from ..msm_sensitivity import MsmResult
    from ..prediction import FittedEffectModel
    from ..prepared import PreparedAnalysis
    from .response import CausalResponseView

from .. import _retained
from .._api import describe_refusal
from ..errors import CausalUnsupportedError
from ..outcomes import ANSWER_KINDS as ANSWER_KINDS
from ..outcomes import Answer, AnswerKind, Refused
from ._families import canonical_from_live, canonical_from_wire, wire_section_with_stated_row
from ._report import InspectionReport, as_inspection, cached_inspection
from ._slots import ReasoningSlots, SlotView


def _as_optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _as_optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


#: Calibration fields with a typed attribute. Any other field the claim's
#: calibration slot carries is kept, in order, on :attr:`CalibrationInfo.extra`.
_CALIBRATION_FIELDS = (
    "status",
    "record_id",
    "reason",
    "scope_n",
    "scope_dependence",
    "calibration_sha",
    "level",
    "observed_coverage",
    "observed",
    "replicates",
    "interval_counts",
    "panel_functional",
    "pre_treatment_periods",
    "attempted_panels",
    "returned_intervals",
    "covered_intervals",
    "nominal",
)


CalibrationStatus = Literal[
    "calibrated", "outside_measured_scope", "measured_below_nominal", "not_measured"
]
CALIBRATION_STATUSES: tuple[CalibrationStatus, ...] = get_args(CalibrationStatus)


def _calibration_status(value: Any) -> CalibrationStatus:
    """The claim's status text; an absent status is ``not_measured``, an unknown one an error."""
    if value is None or value == "":
        return "not_measured"
    if value not in CALIBRATION_STATUSES:
        raise ValueError(
            f"unknown calibration status {value!r}; expected one of {CALIBRATION_STATUSES}"
        )
    return value


@dataclass(frozen=True, slots=True)
class CalibrationInfo:
    """Calibration slot projected from ``contract["claim"]["calibration"]``.

    Calibration is an annotation on the reported interval, never a gate: the
    interval is reported whatever ``status`` says. ``status`` is the native
    string, one of :data:`CalibrationStatus`: ``calibrated`` (inside a current
    attesting coverage record's measured scope), ``outside_measured_scope`` (a
    record matches the construction but this request lies outside its measured
    scope, or the record no longer attests the current code),
    ``measured_below_nominal`` (the governing record measured coverage below
    nominal at this sample size; ``observed_coverage`` carries it) or
    ``not_measured`` (no record, or no interval reported). ``reason`` is the
    reason code when the interval is not calibrated. ``level`` / ``observed_coverage`` /
    ``replicates`` are the record's measured coverage fields when the claim
    carries them, and ``extra`` keeps every other slot field.
    """

    status: CalibrationStatus = "not_measured"
    record_id: str | None = None
    reason: str | None = None
    scope_n: int | None = None
    scope_dependence: str | None = None
    calibration_sha: str | None = None
    level: float | None = None
    observed_coverage: float | None = None
    replicates: int | None = None
    extra: tuple[tuple[str, Any], ...] = ()
    donor_count: int | None = None
    pre_treatment_periods: int | None = None
    post_treatment_periods: int | None = None
    attempted_panels: int | None = None
    returned_intervals: int | None = None
    covered_intervals: int | None = None

    @classmethod
    def from_contract(cls, contract: Mapping[str, Any] | None) -> CalibrationInfo:
        if not isinstance(contract, Mapping):
            return cls(status="not_measured", reason="not_executed")
        claim = contract.get("claim")
        raw_slot = claim.get("calibration") if isinstance(claim, Mapping) else None
        slot: Mapping[str, Any] = raw_slot if isinstance(raw_slot, Mapping) else {}
        if not slot and "calibration_status" not in contract:
            return cls(status="not_measured", reason="not_executed")

        def pick(name: str) -> Any:
            value = slot.get(name)
            if value is None:
                flat = "calibration_sha" if name == "calibration_sha" else f"calibration_{name}"
                value = contract.get(flat)
            return None if value == "" else value

        extra = tuple((str(k), v) for k, v in slot.items() if k not in _CALIBRATION_FIELDS)
        if not slot:
            extra = tuple(
                (k.removeprefix("calibration_"), v)
                for k, v in contract.items()
                if isinstance(k, str)
                and k.startswith("calibration_")
                and k.removeprefix("calibration_") not in _CALIBRATION_FIELDS
                and k != "calibration_sha"
            )
        basis = slot.get("basis") or {}
        key = basis.get("key", {}) if isinstance(basis, Mapping) else {}
        scope = basis.get("scope", {}) if isinstance(basis, Mapping) else {}
        functional = pick("panel_functional") or key.get("functional") or ""
        panel = re.fullmatch(
            r"synthetic_control/(?:posterior_average|predictive_path_average)"
            r"\+donors=(\d+)\+post_periods=(\d+)",
            functional if isinstance(functional, str) else "",
        )
        if panel:
            extra = tuple((k, v) for k, v in extra if k != "basis")
        history = pick("pre_treatment_periods")
        counts = slot.get("interval_counts") or {}
        level = pick("level")
        if level is None:
            level = pick("nominal")
        if level is None and panel:
            level = key.get("level")
        return cls(
            status=_calibration_status(pick("status")),
            record_id=pick("record_id"),
            reason=pick("reason"),
            scope_n=_as_optional_int(pick("scope_n")),
            scope_dependence=pick("scope_dependence"),
            calibration_sha=pick("calibration_sha"),
            level=_as_optional_float(level),
            observed_coverage=_as_optional_float(
                pick("observed_coverage")
                if pick("observed_coverage") is not None
                else pick("observed")
            ),
            replicates=_as_optional_int(pick("replicates")),
            extra=extra,
            donor_count=int(panel[1]) if panel else None,
            post_treatment_periods=int(panel[2]) if panel else None,
            pre_treatment_periods=_as_optional_int(
                history if history is not None else scope.get("row_count")
            )
            if panel
            else None,
            attempted_panels=_as_optional_int(counts.get("attempted", pick("attempted_panels"))),
            returned_intervals=_as_optional_int(counts.get("returned", pick("returned_intervals"))),
            covered_intervals=_as_optional_int(counts.get("covered", pick("covered_intervals"))),
        )

    @property
    def functional(self) -> str | None:
        """The precise measured-design functional this statement would match."""
        basis = dict(self.extra).get("basis")
        if isinstance(basis, Mapping):
            key = basis.get("key")
            if isinstance(key, Mapping):
                value = key.get("functional")
                if isinstance(value, str):
                    return value
        return None

    @property
    def scope_n_max(self) -> int | None:
        """Largest measured sample size in the governing coverage record."""
        return _as_optional_int(dict(self.extra).get("scope_n_max"))

    @property
    def secondary(self) -> tuple[CalibrationInfo, ...]:
        """Independent calibration readings for the remaining reported statements, in order."""
        slots = dict(self.extra).get("secondary")
        if not isinstance(slots, (list, tuple)):
            return ()
        return tuple(
            CalibrationInfo.from_contract({"claim": {"calibration": slot}})
            for slot in slots
            if isinstance(slot, Mapping)
        )

    def describe(self) -> str:
        """One line: status, then reason code, record id, and measured fields when present.

        Absent fields are omitted, never printed as ``None``.
        """
        bits: list[str] = [self.status]
        if self.reason:
            bits.append(f"reason {self.reason}")
        if self.record_id:
            bits.append(f"record {self.record_id}")
        if self.level is not None:
            bits.append(f"level {self.level:g}")
        if self.observed_coverage is not None:
            bits.append(f"observed coverage {self.observed_coverage:g}")
        if self.donor_count is not None:
            bits.append(
                f"{self.donor_count} donors, {self.pre_treatment_periods} pre-treatment "
                f"and {self.post_treatment_periods} post-treatment periods"
            )
        if self.returned_intervals is not None:
            bits.append(
                f"{self.covered_intervals}/{self.returned_intervals} returned intervals covered "
                f"across {self.attempted_panels} simulated panels"
            )
        if self.replicates is not None:
            bits.append(f"{self.replicates} replicates")
        bits.extend(f"{key} {value}" for key, value in self.extra if value not in (None, ""))
        return " · ".join(bits)


#: Portable native claim kinds retain their distinct scientific readings.
CLAIM_KIND_ANSWERS: dict[str, AnswerKind] = {
    "point": "point",
    "bounds": "bounds",
    "mixture": "partial",
    "response": "response",
    "policy_value": "policy_value",
    "associational": "associational",
    "incomplete": "unavailable",
    "refusal": "refused",
}


def _posterior_row_detail(estimator: Any) -> str:
    """The answer detail of an unsupported Bayesian randomized-design posterior."""
    return f"unsupported_posterior_{str(estimator).replace('.', '_')}"


def _scalar_bounds(value: Any) -> tuple[float, float] | None:
    if value is None:
        return None
    lower, upper = value
    return (float(lower), float(upper))


def answer_from_artifact(contract: Mapping[str, Any], payload: Mapping[str, Any]) -> Answer:
    """The :class:`Answer` of a verified portable execution, from its claim kind."""
    claim = contract.get("claim")
    claim = claim if isinstance(claim, Mapping) else {}
    claim_kind = claim.get("kind")
    kind = CLAIM_KIND_ANSWERS.get(str(claim_kind)) if claim_kind is not None else None
    if kind == "refused":
        return Refused(
            detail=str(claim.get("reason", claim.get("detail", "scientific_refusal"))),
            structured=claim,
        )
    # A rollout section answers for itself, beside a point claim or a posterior alike, as
    # the live result does; only an incomplete or refused claim withholds it.
    rollout = payload.get("quasi_rollout")
    if kind != "unavailable" and isinstance(rollout, Mapping):
        return Answer(
            "structured",
            detail=("supported" if rollout.get("supported") else "unsupported")
            + "_quasi_rollout_"
            + str(rollout.get("uncertainty")),
            structured=canonical_from_wire("quasi_rollout", rollout),
        )
    if kind is None:
        return Answer("unavailable", detail=f"unrecognized_claim_kind:{claim_kind}")
    if kind == "associational":
        section = wire_section_with_stated_row(payload, "association")
        return Answer(
            "associational",
            detail="noncausal_association",
            structured=(
                canonical_from_wire("association", section)
                if isinstance(section, Mapping)
                else None
            ),
        )
    limitation = ReasoningSlots.from_result_section(contract, payload).rendering_limitation()
    if kind == "policy_value":
        policy = payload.get("policy_value")
        if not isinstance(policy, Mapping):
            return Answer("unavailable", detail="policy_value_payload_missing")
        return Answer(
            "policy_value",
            detail="held_out_randomized_dr",
            structured=canonical_from_wire("policy_value", policy),
        )
    dose = payload.get("continuous_dose_response")
    if kind == "point" and isinstance(dose, Mapping):
        detail = (
            "fixed_group_kernel_smoothed_dose_policy_value"
            if dose.get("fixed_policy") is not None
            else "continuous_dose_response_point_only"
        )
        return Answer(
            "structured",
            detail=detail,
            structured=canonical_from_wire("continuous_dose_response", dose),
        )
    survival = payload.get("survival")
    if kind == "point" and isinstance(survival, Mapping):
        detail = (
            "randomized_survival_pointwise_bootstrap"
            if survival.get("difference_at_tau_interval") is not None
            else "randomized_survival_point_only"
        )
        return Answer(
            "structured", detail=detail, structured=canonical_from_wire("survival", survival)
        )
    posterior_row = payload.get("posterior_row")
    if kind == "point" and isinstance(posterior_row, Mapping):
        return Answer(
            "structured",
            detail=_posterior_row_detail(posterior_row.get("estimator")),
            structured=canonical_from_wire("posterior_row", posterior_row),
        )
    contrast = wire_section_with_stated_row(payload, "sequential_contrast")
    if kind == "point" and isinstance(contrast, Mapping):
        return Answer(
            "structured",
            detail=("supported" if contrast.get("supported") else "unsupported")
            + "_sequential_contrast_"
            + str(contrast.get("uncertainty")),
            structured=canonical_from_wire("sequential_contrast", contrast),
        )
    bounds_section = wire_section_with_stated_row(payload, "iv_bounds")
    if kind == "bounds" and isinstance(bounds_section, Mapping):
        return Answer(
            "bounds",
            bounds=(float(bounds_section["lower"]), float(bounds_section["upper"])),
            detail=("supported" if bounds_section.get("supported") else "unsupported")
            + "_iv_bounds_"
            + str(bounds_section.get("uncertainty")),
            structured=canonical_from_wire("iv_bounds", bounds_section),
        )
    design = wire_section_with_stated_row(payload, "temporal_design")
    if kind != "unavailable" and isinstance(design, Mapping):
        return Answer(
            "structured",
            detail=("supported" if design.get("supported") else "unsupported")
            + "_temporal_design_"
            + str(design.get("uncertainty")),
            structured=canonical_from_wire("temporal_design", design),
        )
    matched = wire_section_with_stated_row(payload, "history_match")
    if kind == "point" and isinstance(matched, Mapping):
        return Answer(
            "structured",
            detail="supported_period_history_match_fixed_b_period_interval"
            if matched.get("supported")
            else "unsupported_period_history_match_standard_error_no_interval",
            structured=canonical_from_wire("history_match", matched),
        )
    regime = payload.get("longitudinal_regime")
    if kind == "point" and isinstance(regime, Mapping):
        if regime.get("method") == "compare_schedules":
            detail = "longitudinal_simultaneous_schedule_contrasts"
        elif regime.get("method") == "learn_schedule":
            detail = "longitudinal_held_out_schedule_and_optimum_set"
        elif regime.get("method") == "marginal_structural_model":
            detail = (
                "longitudinal_msm_pointwise_cr1_interval"
                if regime.get("value_interval_95") is not None
                else "longitudinal_msm_pointwise_cr1"
            )
        elif (
            regime.get("method") == "sequential_dr" and regime.get("value_interval_95") is not None
        ):
            detail = "longitudinal_sequential_dr_pointwise_interval_conditional_q"
        else:
            detail = (
                "longitudinal_regime_pointwise_interval"
                if regime.get("value_interval_95") is not None
                else "longitudinal_regime_point_only"
            )
        return Answer(
            "structured",
            detail=detail,
            structured=canonical_from_wire("longitudinal_regime", regime),
        )
    panel = payload.get("panel_did")
    if kind == "point" and isinstance(panel, Mapping):
        if panel.get("event_time_effects"):
            detail = (
                "staggered_event_post_pointwise_intervals"
                if any(
                    interval is not None for interval in panel.get("event_time_intervals_95", ())
                )
                else "staggered_event_point_only"
            )
        else:
            detail = (
                "panel_did_independent_cluster_interval"
                if panel.get("interval_95") is not None
                else "panel_did_point_only"
            )
        return Answer(
            "structured", detail=detail, structured=canonical_from_wire("panel_did", panel)
        )
    structural = payload.get("structural_response")
    envelope = structural.get("identified_set") if isinstance(structural, Mapping) else None
    bounds = None
    if (
        isinstance(envelope, Mapping)
        and len(envelope.get("lower", [])) == len(envelope.get("upper", [])) == 1
    ):
        bounds = (float(envelope["lower"][0]), float(envelope["upper"][0]))
    if kind == "point":
        bits = claim.get("value_bits")
        if bits is None:
            return Answer("structured")
        value = struct.unpack("<d", struct.pack("<Q", bits))[0]
        if not isfinite(value):
            return Answer("unavailable", detail="non_finite_effect")
        return Answer("point", value=value)
    if kind == "unavailable":
        return Answer("unavailable", detail=limitation or str(claim_kind))
    if kind == "response":
        # A structural envelope remains an identified set even when every
        # atom is identified or its endpoints happen to coincide.
        if isinstance(envelope, Mapping) and limitation is None:
            limitation = "identified_set"
        return Answer("partial" if limitation else "response", detail=limitation)
    if kind == "bounds" and bounds is not None and limitation is None:
        # A structural identified set remains a set after loading, even when
        # all graph atoms are identified and its two endpoints coincide.
        limitation = "identified_set"
    return Answer(kind, bounds=bounds, detail=limitation)


def _payload(value: Any) -> dict[str, Any]:
    skip = {"artifact", "score_table", "score_inference", "envelope"}
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value) if f.name not in skip}
    try:
        from pydantic import BaseModel

        if isinstance(value, BaseModel):
            return {
                name: getattr(value, name)
                for name, field in type(value).model_fields.items()
                if field.exclude is not True and name not in skip
            }
    except ImportError:
        pass  # pydantic is optional; fall through to the generic value wrapper
    return {"value": value}


def calibration_slot_of(result: Any) -> CalibrationInfo:
    """The claim's calibration slot, read without the deprecated public accessor.

    The inspection slots and the rendered card still state it; ``result.measurement`` is the
    public replacement.
    """
    slot = getattr(result, "_calibration_slot", None)
    if callable(slot):
        return slot()
    return CalibrationInfo(status="not_measured", reason="not_executed")


class ResultAPI:
    """Common API; implementing dataclasses retain their historical public fields."""

    #: ``True`` on function-valued result families, whose claim kind is ``response``.
    _function_valued: ClassVar[bool] = False

    @property
    @describe_refusal
    def study(self) -> PreparedAnalysis:
        """Reusable study, when this execution retained one; never re-prepares lazily."""
        prepared = getattr(self, "_live_study", None)
        if prepared is None:
            raise CausalUnsupportedError(
                "This result has no retained study.",
                reason_code="not_executed",
            )
        return prepared

    def refute(
        self,
        data: Mapping[str, Any] | Any = None,
        *,
        suite: Any = "placebo",
        seed: int | None = None,
        threads: int | None = None,
        cancel: Any | None = None,
    ) -> Any:
        """Second-click refute via the retained prepared handle."""
        from ..ids import Refute

        if isinstance(suite, Refute):
            suite = str(suite)
        study = getattr(self, "_prepared", None)
        if study is None:
            raise CausalUnsupportedError(
                "This result has no retained statistical preparation.",
                reason_code="not_executed",
            )
        execution = getattr(self, "_execution", None)
        if execution is None:
            raise CausalUnsupportedError(
                "This result has no retained execution snapshot.",
                reason_code="not_executed",
            )
        frozen = study._frozen(execution.snapshot())
        token = {} if cancel is None else {"cancel": cancel}
        return frozen.refute(data, suite=suite, seed=seed, threads=threads, **token)

    @property
    def method_provenance(self) -> Any:
        """Provenance records behind the route this result executed.

        Deprecated: use :meth:`citations`. A
        :class:`~antecedent.citations.MethodProvenance`: the identifier and estimator records
        of the executed plan, each with its sources, documented deviations, review scope limits,
        id and digest. Descriptive only; distinct from the execution ``provenance`` mapping.
        """
        from .._deprecation import accessor_deprecated
        from ..citations import provenance_of

        accessor_deprecated("result.method_provenance", "result.citations()")
        return provenance_of(self)

    def citations(self) -> tuple[Any, ...]:
        """This result's sources, de-duplicated, each with the caveats of the records citing it.

        See :func:`antecedent.citations.bibliography` for a study's de-duplicated list.
        """
        from ..citations import provenance_of

        return provenance_of(self).citations()

    @property
    def measurement(self) -> Any:
        """What the measurement records say about this result's published products.

        A :class:`~antecedent.measurement.Measurement`, read from the records of the unit the
        result ran under: per product, the kind of measurement, its target, what was measured,
        the grid and replicates, the record and whether it is current; or why nothing is.
        """
        from ..measurement import measurement_of

        return measurement_of(self)

    def _scalar_effect(self) -> float | None:
        """Historical scalar without the legacy-field warning."""
        getter = getattr(self, "estimate", None)
        if getter is not None and hasattr(getter, "ate"):
            value = getter.ate
            return value if isinstance(value, (int, float)) else None
        if isinstance(getter, (int, float)):
            return float(getter)
        return None

    @property
    def effect(self) -> float | None:
        """Historical scalar. Prefer :attr:`answer` / :meth:`as_point`."""
        self._warn_legacy_scalar("effect")
        return self._scalar_effect()

    @property
    def ate(self) -> float | None:
        """Alias for :attr:`effect`."""
        self._warn_legacy_scalar("ate")
        return self._scalar_effect()

    def _warn_legacy_scalar(self, name: str) -> None:
        limitation = getattr(self, "rendering_limitation", lambda: None)()
        if limitation is None:
            return
        message = (
            f"result.{name} is a historical field; result.answer is the safe "
            f"interface (this execution is limited: {limitation}). "
            "Set ANTECEDENT_STRICT_ANSWER=1 to raise."
        )
        if os.environ.get("ANTECEDENT_STRICT_ANSWER") == "1":
            raise CausalUnsupportedError(message)
        warnings.warn(message, UserWarning, stacklevel=3)

    @property
    def answer(self) -> Answer:
        """Claim kind of this execution; :data:`CLAIM_KIND_ANSWERS` gives the loaded twin."""
        dose = getattr(self, "continuous_dose_response", None)
        if dose is not None:
            detail = (
                "fixed_group_kernel_smoothed_dose_policy_value"
                if dose.policy_value_estimated
                else "continuous_dose_response_point_only"
            )
            return Answer(
                "structured",
                detail=detail,
                structured=canonical_from_live("continuous_dose_response", dose),
            )
        survival = getattr(self, "survival", None)
        if survival is not None:
            detail = (
                "randomized_survival_pointwise_bootstrap"
                if getattr(survival, "survival_at_tau_difference_interval", None) is not None
                else "randomized_survival_point_only"
            )
            return Answer(
                "structured", detail=detail, structured=canonical_from_live("survival", survival)
            )
        posterior_row = getattr(self, "posterior_row", None)
        if posterior_row is not None:
            return Answer(
                "structured",
                detail=_posterior_row_detail(posterior_row.estimator),
                structured=canonical_from_live("posterior_row", posterior_row),
            )
        contrast = getattr(self, "sequential_contrast", None)
        if contrast is not None:
            return Answer(
                "structured",
                detail=("supported" if contrast.supported else "unsupported")
                + "_sequential_contrast_"
                + contrast.uncertainty,
                structured=canonical_from_live("sequential_contrast", contrast),
            )
        association = getattr(self, "association", None)
        if association is not None:
            return Answer(
                "associational",
                detail="noncausal_association",
                structured=canonical_from_live("association", association),
            )
        iv_bounds = getattr(self, "iv_bounds", None)
        if iv_bounds is not None:
            return Answer(
                "bounds",
                bounds=(float(iv_bounds.lower), float(iv_bounds.upper)),
                detail=("supported" if iv_bounds.supported else "unsupported")
                + "_iv_bounds_"
                + str(iv_bounds.uncertainty),
                structured=canonical_from_live("iv_bounds", iv_bounds),
            )
        design = getattr(self, "temporal_design", None)
        if design is not None:
            return Answer(
                "structured",
                detail=("supported" if design.supported else "unsupported")
                + "_temporal_design_"
                + str(design.uncertainty),
                structured=canonical_from_live("temporal_design", design),
            )
        rollout = getattr(self, "quasi_rollout", None)
        if rollout is not None:
            return Answer(
                "structured",
                detail=("supported" if rollout.supported else "unsupported")
                + "_quasi_rollout_"
                + str(rollout.uncertainty),
                structured=canonical_from_live("quasi_rollout", rollout),
            )
        matched = getattr(self, "history_match", None)
        if matched is not None:
            return Answer(
                "structured",
                detail="supported_period_history_match_fixed_b_period_interval"
                if matched.supported
                else "unsupported_period_history_match_standard_error_no_interval",
                structured=canonical_from_live("history_match", matched),
            )
        regime = getattr(self, "longitudinal_regime", None)
        if regime is not None:
            if regime.method == "compare_schedules":
                detail = "longitudinal_simultaneous_schedule_contrasts"
            elif regime.method == "learn_schedule":
                detail = "longitudinal_held_out_schedule_and_optimum_set"
            elif regime.method == "marginal_structural_model":
                detail = (
                    "longitudinal_msm_pointwise_cr1_interval"
                    if regime.value_interval_95 is not None
                    else "longitudinal_msm_pointwise_cr1"
                )
            elif regime.method == "sequential_dr" and regime.value_interval_95 is not None:
                detail = "longitudinal_sequential_dr_pointwise_interval_conditional_q"
            else:
                detail = (
                    "longitudinal_regime_pointwise_interval"
                    if regime.value_interval_95 is not None
                    else "longitudinal_regime_point_only"
                )
            return Answer(
                "structured",
                detail=detail,
                structured=canonical_from_live("longitudinal_regime", regime),
            )
        panel = getattr(self, "panel_did", None)
        if panel is not None:
            if getattr(panel, "effects", None):
                detail = (
                    "staggered_event_post_pointwise_intervals"
                    if any(effect.interval_95 is not None for effect in panel.effects)
                    else "staggered_event_point_only"
                )
            else:
                detail = (
                    "panel_did_independent_cluster_interval"
                    if getattr(panel, "interval_95", None) is not None
                    else "panel_did_point_only"
                )
            return Answer(
                "structured", detail=detail, structured=canonical_from_live("panel_did", panel)
            )
        policy = getattr(self, "policy_value", None)
        if policy is not None:
            return Answer(
                "policy_value",
                detail="held_out_randomized_dr",
                structured=canonical_from_live("policy_value", policy),
            )
        section = getattr(self, "transport", None)
        unavailable = getattr(section, "unavailable", None) if section is not None else None
        if unavailable:
            return Answer("unavailable", detail=unavailable)
        limitation = getattr(self, "rendering_limitation", lambda: None)()
        bounds = _scalar_bounds(getattr(self, "structural_identified_set", None))
        if self._function_valued:
            # A limited function-valued claim is partial: its envelope, not a curve.
            return Answer("partial" if limitation else "response", detail=limitation)
        if limitation == "identification_unavailable":
            return Answer("unavailable", detail=limitation)
        if bounds is not None:
            return Answer("bounds", bounds=bounds, detail=limitation)
        if limitation is not None:
            return Answer("partial", detail=limitation)
        value = self._scalar_effect()
        if value is None:
            return Answer("structured")
        if not isfinite(value):
            return Answer("unavailable", detail="non_finite_effect")
        return Answer("point", value=float(value))

    def claim(self) -> str:
        """One paragraph: identification, answer, calibration. Same table as HTML."""
        survival = getattr(self, "survival", None)
        if survival is not None:
            if hasattr(survival, "rmst_difference"):
                interval = getattr(survival, "rmst_difference_interval", None)
                suffix = (
                    f" Pointwise 95% subject-bootstrap interval "
                    f"[{interval[0]:g}, {interval[1]:g}]; full curves have no bands."
                    if interval is not None
                    else " Point-only; no calibrated interval."
                )
                return (
                    f"Randomized survival through {survival.tau:g}: restricted mean survival "
                    f"difference {survival.rmst_difference:g}." + suffix
                )
            interval = getattr(survival, "incidence_difference_interval", None)
            suffix = (
                f" Pointwise 95% subject-bootstrap interval "
                f"[{interval[0]:g}, {interval[1]:g}]; full curves have no bands."
                if interval is not None
                else " Point-only; no calibrated interval."
            )
            return (
                f"Randomized competing-risk cumulative incidence through {survival.tau:g}: "
                f"cause {survival.target_cause} difference {survival.incidence_difference:g}."
                + suffix
            )
        posterior_row = getattr(self, "posterior_row", None)
        if posterior_row is not None:
            coordinates = "; ".join(
                f"{name} {mean:g} [{lower:g}, {upper:g}]"
                for name, mean, lower, upper in zip(
                    posterior_row.coordinates,
                    posterior_row.mean,
                    posterior_row.lower,
                    posterior_row.upper,
                    strict=True,
                )
            )
            return (
                f"Unsupported Bayesian posterior ({posterior_row.estimator}) for "
                f"{posterior_row.target}: {coordinates}. Equal-tailed 95% credible intervals "
                "under the declared likelihood and prior; calibration is not_measured and the "
                "prior supplies no identifying premise."
            )
        contrast = getattr(self, "sequential_contrast", None)
        if contrast is not None:
            spread = (
                f"normal interval [{contrast.interval[0]:g}, {contrast.interval[1]:g}]"
                if contrast.interval is not None
                else "modular Bayesian-bootstrap posterior, no frequentist interval"
            )
            return (
                f"Observational sequential contrast {contrast.contrast:g} of regime "
                f"{contrast.active_regime} against {contrast.control_regime}: {spread}. "
                + (
                    "Supported: the fit meets the sequential-contrast support row, with "
                    "sequential exchangeability and correctly specified nuisance models declared."
                    if contrast.supported
                    else "No support row is stated on this section; the runtime calibration "
                    "slot is not_measured."
                )
            )
        design = getattr(self, "temporal_design", None)
        if design is not None:
            from .._temporal_design import describe_temporal_design

            return describe_temporal_design(design)
        rollout = getattr(self, "quasi_rollout", None)
        if rollout is not None and rollout.effects:
            overall = rollout.effects[0]
            label = (
                "95% credible interval"
                if str(rollout.uncertainty).startswith("bayesian_")
                else "pointwise 95% interval"
            )
            spread = (
                f"{label} [{overall.interval[0]:g}, {overall.interval[1]:g}]"
                if overall.interval is not None
                else "no interval"
            )
            return (
                f"{rollout.design} ({rollout.method}) summary {overall.estimate:g}: {spread} "
                f"({rollout.uncertainty}). Unsupported; calibration is not_measured."
            )
        association = getattr(self, "association", None)
        if association is not None:
            from ..descriptive import describe_association

            return describe_association(association)
        iv_bounds = getattr(self, "iv_bounds", None)
        if iv_bounds is not None:
            spread = (
                f" {iv_bounds.interval.level:.0%} sampling interval about the set "
                f"[{iv_bounds.interval.lower:g}, {iv_bounds.interval.upper:g}]"
                f" ({iv_bounds.interval.method})."
                if iv_bounds.interval is not None
                else " No sampling interval."
            )
            return (
                f"Average effect under a binary instrument is partially identified: "
                f"[{iv_bounds.lower:g}, {iv_bounds.upper:g}], a set and not a point."
                f"{spread} "
                + (
                    "Supported: the interval is stated for the endpoints of the set."
                    if iv_bounds.supported
                    else "Unsupported, calibration not_measured."
                )
            )
        matched = getattr(self, "history_match", None)
        if matched is not None:
            return (
                f"Within-period history-matched contrast {matched.contrast:g} on the matched "
                "treated units. "
                + (
                    f"Supported fixed-b period interval [{matched.interval_lower:g}, "
                    f"{matched.interval_upper:g}] for the expected matched contrast, with "
                    "calendar periods as the sampling units."
                    if matched.supported
                    and matched.interval_lower is not None
                    and matched.interval_upper is not None
                    else "Unsupported; the runtime calibration slot is not_measured."
                )
            )
        regime = getattr(self, "longitudinal_regime", None)
        if regime is not None:
            if regime.method == "compare_schedules":
                count = len(regime.schedule_family.contrasts)
                return (
                    f"Simultaneous 95% intervals for {count} prespecified schedule contrasts "
                    "using paired subject scores and common multipliers."
                )
            if regime.method == "learn_schedule":
                choice = regime.schedule_family.learning
                return (
                    f"Schedule {choice.selected_schedule} was selected on the training fold. "
                    f"Held-out regime value {regime.value:g}. "
                    f"Compatible optimum schedules: {', '.join(map(str, choice.optimum_set))}."
                )
            if regime.method == "marginal_structural_model":
                effects = ", ".join(f"{effect:g}" for effect in (regime.period_effects or ()))
                interval = regime.value_interval_95
                if interval is not None:
                    return (
                        f"Additive marginal structural model period effects: {effects}. "
                        f"Pointwise 95% independent-subject CR1 intervals for the intercept "
                        f"[{interval[0]:g}, {interval[1]:g}] and each period effect; "
                        "the intervals are separate, not simultaneous."
                    )
                return (
                    f"Additive marginal structural model period effects: {effects}. "
                    "Subject-clustered CR1 standard errors; no calibrated interval at this support level."
                )
            interval = regime.value_interval_95
            if interval is not None:
                if regime.method == "fitted_g_formula":
                    return (
                        f"Fitted two-decision regime value {regime.value:g}. "
                        f"Pointwise 95% whole-subject percentile interval [{interval[0]:g}, "
                        f"{interval[1]:g}] from {regime.fitted_q_bootstrap_replicates_ok} "
                        "replicates that refit and evaluate Q using the declared subject folds."
                    )
                if regime.method == "sequential_dr":
                    return (
                        f"Sequential randomized regime value {regime.value:g}. "
                        f"Pointwise 95% independent-subject interval [{interval[0]:g}, {interval[1]:g}] "
                        "conditional on caller-declared Q predictions trained outside each subject's fold; "
                        "Q training is not independently verified."
                    )
                return (
                    f"Sequential randomized regime value {regime.value:g}. "
                    f"Pointwise 95% independent-subject interval [{interval[0]:g}, {interval[1]:g}]."
                )
            return (
                f"Sequential randomized regime value {regime.value:g}. "
                "Point-only; no calibrated interval."
            )
        panel = getattr(self, "panel_did", None)
        if (
            panel is not None
            and getattr(panel, "design", None) == "balanced_staggered_adoption_event_study"
        ):
            supported = sum(effect.interval_95 is not None for effect in panel.effects)
            if supported:
                return (
                    f"Staggered adoption event study with {len(panel.effects)} cohort-period contrasts. "
                    f"{supported} post-adoption contrasts have separate pointwise 95% intervals "
                    "requiring at least 24 independent clusters in both the adoption cohort and "
                    "never-treated controls. Pre-adoption contrasts are descriptive without intervals; "
                    "parallel untreated trends are assumed, and no simultaneous band is claimed."
                )
            return (
                f"Staggered adoption event study with {len(panel.effects)} cohort-period contrasts. "
                "Point-only at this cluster support; pre-adoption contrasts are descriptive."
            )
        if panel is not None and hasattr(panel, "estimate"):
            interval = getattr(panel, "interval_95", None)
            if interval is not None:
                return (
                    f"Difference-in-differences effect {panel.estimate:g}. "
                    f"Pointwise 95% interval [{interval[0]:g}, {interval[1]:g}] "
                    "requires independent sampling clusters and parallel untreated trends."
                )
            return (
                f"Difference-in-differences effect {panel.estimate:g}. "
                "Point-only at this support level."
            )
        policy = getattr(self, "policy_value", None)
        if policy is not None:
            if policy.finite_class_regret is not None:
                regret = policy.finite_class_regret
                return (
                    f"Held-out randomized policy value {policy.policy_value:g}. Estimated gap to "
                    f"the best member of the prespecified candidate class is {regret.regret:g}; "
                    f"simultaneous 95% interval [{regret.interval_95[0]:g}, {regret.interval_95[1]:g}]. "
                    "Candidate selection and randomization are caller-declared."
                )
            return (
                f"Held-out randomized policy value {policy.policy_value:g}; reference value "
                f"{policy.reference_value:g}; incremental value {policy.incremental_value:g}; "
                f"treatment rate {policy.treatment_rate:.3f}. Its paired row-score SE is "
                f"{policy.incremental_value_standard_error:g}; uncertainty assumes independent subjects."
            )
        dose = getattr(self, "continuous_dose_response", None)
        if dose is not None:
            if dose.policy_value_estimated:
                value = dose.fixed_policy
                return (
                    f"Fixed group-dose policy kernel-smoothed value {value.policy_value:g}; "
                    f"reference {value.reference_value:g}; incremental {value.incremental_value:g}. "
                    "The target is a local intervention, not exact-dose potential-outcome value."
                )
            return f"Conditional continuous-dose response at {len(dose.points)} group-target cells. Point-only; no calibrated interval or policy value."
        from .._claim import result_claim

        identification = getattr(self, "identification", None)
        return result_claim(
            query=getattr(self, "query", None) or getattr(self, "estimand", None),
            status=getattr(identification, "status", "NotIdentified"),
            method=getattr(identification, "method", None),
            adjustment_set=tuple(getattr(identification, "adjustment_set", ()) or ()),
            answer=self.answer,
            calibration=self._calibration_slot().describe(),
        )

    def as_point(self) -> float:
        """The scalar when :attr:`answer` is ``point``; refuse any other kind."""
        answer = self.answer
        if answer.kind != "point" or answer.value is None:
            raise CausalUnsupportedError(
                f"result.as_point() requires answer.kind='point'; got {answer.kind!r}"
                + (f" ({answer.detail})" if answer.detail else ""),
                reason_code="invalid_argument",
            )
        return float(answer.value)

    def msm_sensitivity(self, *, data: Any, lambda_max: float, **options: Any) -> MsmResult:
        """Estimate MSM bounds from an explicit finite-stratum supplemental sample.

        Available for a checked binary-treatment AverageEffect. The aggregate
        result supplies its query/adjustment set, not outcome laws; the explicit
        sample supplies empirical laws. Sampling intervals remain withheld. The
        ``memory_bytes`` and ``cancel`` options bound and cancel the run.
        """
        from ..msm_sensitivity import from_analysis

        return from_analysis(self, data=data, lambda_max=lambda_max, **options)

    def mnar_sensitivity(
        self, *, data: Any, model: str | None, lower: float, upper: float, **options: Any
    ) -> MnarResult:
        """Re-run this average effect across a bounded grid of an MNAR departure.

        The result's query and checked adjustment set choose the estimand and the covariates;
        ``data`` holds the outcome column with its missing values. The range is an assumption
        range, never a confidence interval.
        """
        from ..mnar_sensitivity import from_analysis

        return from_analysis(self, data=data, model=model, lower=lower, upper=upper, **options)

    def as_response(self) -> CausalResponseView:
        """This result when it is function-valued; refuse a scalar analysis."""
        from .response import CausalResponseView

        if isinstance(self, CausalResponseView):
            return self
        raise CausalUnsupportedError(
            "result.as_response() requires a function-valued analysis "
            f"(answer.kind={self.answer.kind!r})",
            reason_code="invalid_argument",
        )

    @property
    def calibration(self) -> CalibrationInfo:
        """The calibration slot of the executed claim. Deprecated: use :attr:`measurement`."""
        from .._deprecation import accessor_deprecated

        accessor_deprecated("result.calibration", "result.measurement")
        return self._calibration_slot()

    def _calibration_slot(self) -> CalibrationInfo:
        contract = getattr(self, "_contract", None)
        if not isinstance(contract, Mapping):
            slots = getattr(self, "reasoning", None)
            contract = getattr(slots, "contract", None) if slots is not None else None
        if isinstance(contract, Mapping):
            return CalibrationInfo.from_contract(contract)
        return CalibrationInfo(status="not_measured", reason="not_executed")

    def inspect(self) -> InspectionReport:
        """Inspect this execution, including uncertainty and all available evidence."""
        return cached_inspection(self, self._build_inspection)

    def _build_inspection(self) -> InspectionReport:
        slots = getattr(self, "reasoning", None)
        if slots is None:
            slots = ReasoningSlots.from_contract({})
        identification = getattr(self, "identification", None)
        ident_payload = {} if identification is None else _payload(identification)
        ident_payload.update(slots.identification.payload)
        for field in (
            "structural_unidentified_mass",
            "structural_unevaluable_mass",
            "structural_identified_mass",
        ):
            value = getattr(self, field, None)
            if value is not None:
                ident_payload[field.removeprefix("structural_")] = value
        status = (
            slots.identification.summary
            if slots.identification.available
            else getattr(identification, "status", "unavailable")
        )
        uncertainty = getattr(self, "uncertainty", None)
        estimate = getattr(self, "estimate", None)
        posterior = getattr(self, "posterior", None)
        uncertainty_payload = dict(slots.uncertainty.payload)
        if uncertainty is not None:
            uncertainty_payload["execution"] = _payload(uncertainty)
        else:
            if estimate is not None:
                uncertainty_payload["estimate"] = _payload(estimate)
            if posterior is not None:
                uncertainty_payload["posterior"] = _payload(posterior)
            for name in (
                "structural_identified_set_interval",
                "structural_identified_set_interval_level",
                "structural_identified_set_interval_method",
                "structural_identified_set_interval_truncated",
            ):
                value = getattr(self, name, None)
                if value is not None:
                    uncertainty_payload[name.removeprefix("structural_")] = value
        assumptions = getattr(self, "assumptions", None)
        assumption_payload = dict(slots.assumptions.payload)
        if assumptions is not None:
            assumption_payload["assumptions"] = assumptions
        certificate = getattr(self, "certificate", None)
        if certificate is not None:
            assumption_payload["certificate"] = certificate
        support_payload = dict(slots.support.payload)
        support_payload["execution"] = _payload(getattr(self, "support", None))
        if "validation" not in support_payload:
            support_payload["validation"] = _payload(getattr(self, "validation", None))
        report = replace(
            slots,
            identification=SlotView(
                identification is not None or slots.identification.available,
                None if identification is not None or slots.identification.available else "missing",
                status,
                ident_payload,
            ),
            support=replace(slots.support, payload=support_payload),
            uncertainty=replace(slots.uncertainty, payload=uncertainty_payload),
            assumptions=replace(slots.assumptions, payload=assumption_payload),
            answer=self.answer,
            calibration=(
                CalibrationInfo.from_contract(contract)
                if isinstance(
                    (
                        contract := getattr(self, "_contract", None)
                        or getattr(slots, "contract", None)
                    ),
                    Mapping,
                )
                else CalibrationInfo(status="not_measured", reason="not_executed")
            ),
            diagnostics=tuple(getattr(self, "diagnostics", ())),
        )
        return as_inspection(
            self._with_portable_record(report),
            stage="executed",
            family=type(self).__name__,
            operations=("inspect", "export", "refute"),
        )

    def _with_portable_record(self, report: ReasoningSlots) -> ReasoningSlots:
        """Read retained contract metadata without exporting or parsing a container.

        Execution factories retain the native contract in reasoning/_contract.
        Portable evidence, when captured at execution/load, is retained separately;
        inspection never invents missing evidence or silently catches export errors.
        """
        section: Mapping[str, Any] | None = report.contract
        if not isinstance(section, Mapping) or section.get("format") != 2:
            retained = getattr(self, "_contract", None)
            if isinstance(retained, Mapping):
                section = retained
        if not isinstance(section, Mapping):
            return report
        return replace(report, contract=section)

    @property
    def fitted_model(self) -> FittedEffectModel:
        """Verified portable CATE predictor for this exact retained execution."""
        from ..prediction import FittedEffectModel

        return FittedEffectModel.load(bytes(self.export()), retained_identity=_retained.ADMITTED)

    def fitted_model_from_source(self, data: Any) -> FittedEffectModel:
        """Replay the fit using an explicitly supplied copy of its source table.

        The resulting portable model contains the complete source table, including
        unused columns and individual rows. Share its exported bytes accordingly.
        The source must exactly match the execution's recorded data snapshot.
        """
        from ..estimation import _prepared_columns
        from ..prediction import FittedEffectModel

        execution = getattr(self, "_execution", None)
        if execution is None:
            raise CausalUnsupportedError(
                "This result has no retained execution artifact.", reason_code="not_executed"
            )
        if getattr(self, "quantities", None) is not None:
            raise CausalUnsupportedError(
                "Source export does not support labelled scientific quantities.",
                reason_code="option_not_applicable",
            )
        names, columns, _ = _prepared_columns(data)
        return FittedEffectModel.load(
            execution.export_contracted_artifact_with_source(names, columns),
            retained_identity=_retained.ADMITTED,
        )

    @describe_refusal
    def export(
        self,
        *,
        artifact_id: str | None = None,
        quantity: Literal["result", "posterior", "record", "query"] = "result",
        source_data: Any = None,
    ) -> ExportedArtifact[LoadedResult]:
        """Export this exact execution, even after another estimate or refresh.

        ``"posterior"`` is a transferable single-estimand prior (scalar draws only);
        ``"record"`` is the full retained posterior or response record of the execution,
        including response surfaces and structural mixtures, which are not priors.
        ``source_data`` embeds the original tabular source for independent replay of
        supported operations. Supply the exact execution snapshot. The artifact includes
        every original row and column, including columns unused by estimation.
        """
        execution = getattr(self, "_execution", None)
        if execution is None:
            raise CausalUnsupportedError(
                "This result has no retained execution artifact.",
                reason_code="not_executed",
            )
        from .._artifact_protocol import ExportedArtifact, artifact_from_receipt

        if quantity not in ("result", "posterior", "record", "query"):
            from ..errors import CausalValueError

            raise CausalValueError("quantity must be result, posterior, record or query")
        if source_data is not None:
            from ..estimation import _prepared_columns

            if quantity != "result" or getattr(self, "quantities", None) is not None:
                raise CausalUnsupportedError(
                    "Source export requires a result without labelled scientific quantities.",
                    reason_code="option_not_applicable",
                )
            names, columns, _ = _prepared_columns(source_data)
            return ExportedArtifact(
                execution.export_contracted_artifact_with_source(
                    names,
                    columns,
                    artifact_id="analysis-result" if artifact_id is None else artifact_id,
                ),
                "analysis_result",
            )
        if quantity == "posterior":
            if (
                getattr(self, "posterior", None) is None
                or getattr(self, "response", None) is not None
            ):
                raise CausalUnsupportedError(
                    "posterior export requires draws of a single scalar estimand",
                    reason_code="option_not_applicable",
                )
            if getattr(self, "structural_unidentified_mass", None) is not None or getattr(
                self, "structural_identified_set", None
            ):
                raise CausalUnsupportedError(
                    "draws mixing structural completions are not a transferable single-estimand prior",
                    reason_code="option_not_applicable",
                )
        if quantity in ("posterior", "record", "query"):
            return artifact_from_receipt(
                self,
                execution.export_artifact(
                    artifact_id="prepared-result" if artifact_id is None else artifact_id,
                    payload="query" if quantity == "query" else "result",
                ),
            )
        artifact_id = "analysis-result" if artifact_id is None else artifact_id

        quantities = getattr(self, "quantities", None)
        if quantities is not None:
            import json

            data = execution.export_contracted_artifact(
                artifact_id=artifact_id,
                quantities_json=json.dumps([quantity._wire() for quantity in quantities]),
            )
        else:
            data = execution.export_contracted_artifact(artifact_id=artifact_id)
        return ExportedArtifact(data, "analysis_result")
