"""Canonical portable projection for structured result families.

The live result carries a rich Python dataclass per family (``result.panel_did``,
``result.survival``, ...); an exported artifact carries a leaner Rust wire body
whose field names differ (``effect`` for ``estimate``, ``graphless_support_status``
for ``support_status``, ...). :attr:`Answer.structured` must be identical whether it
came from the live result or from ``load(result.export())`` -- the golden-path
invariant ``load(result.export()).answer == result.answer``.

This module is the single projection both sides use. It maps each side onto one
canonical portable claim dict (wire names, JSON-native types), so the two agree by
construction. It is deliberately a projection of the *portable claim numbers*: the
descriptive metadata a family also carries (assumptions, diagnostics, design labels,
cohort/period identity, full bands) stays on ``result.<family>`` and is not part of
the portable answer. Nothing is removed from the result object; this only governs
``Answer.structured``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import Any

from .._unset_support import unset_dose_support, unset_panel_support, unset_policy_support


def _field_values(value: Any) -> dict[str, Any]:
    """A dataclass's fields by name, shallow: a retained result freezes its mappings to
    read-only proxies, which ``dataclasses.asdict`` cannot deep-copy."""
    return {field.name: getattr(value, field.name) for field in fields(value)}


def _normalize(value: Any) -> Any:
    """JSON-native, order-stable form so live (tuples) and wire (lists) compare equal."""
    if is_dataclass(value) and not isinstance(value, type):
        value = _field_values(value)
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            item = _normalize(item)
            if item is None or item == [] or item == ():
                continue  # matches the wire's omit-when-empty for conditional fields
            out[str(key)] = item
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    return value


_LONGITUDINAL_REGIME_LIVE_ONLY = frozenset(
    {
        "fold_ownership",
        "observed_subjects",
        "period_effects",
        "period_intervals_95",
        "rule_id",
        "rule_provenance",
        "rule_version",
        "stabilizing_numerator_probabilities",
        "standard_errors",
        "subject_count",
        "support_status",
    }
)


def _longitudinal_regime_live(section: Any) -> dict[str, Any]:
    raw = (
        _field_values(section)
        if is_dataclass(section) and not isinstance(section, type)
        else dict(section)
    )
    claim = {k: v for k, v in raw.items() if k not in _LONGITUDINAL_REGIME_LIVE_ONLY}
    if raw.get("support_status") == "supported":
        claim["graphless_support_status"] = "supported"
    return claim


class _FamilySpec:
    """How one structured family projects onto its canonical portable claim dict.

    Most families reconcile with a rename table plus an exclusion set. A family whose
    live dataclass and wire body decompose differently (e.g. a list of typed effects
    vs. parallel arrays) supplies ``live_fn`` / ``wire_fn`` callables instead.
    """

    __slots__ = ("live_renames", "exclude", "live_fn", "wire_fn", "wire_defaults")

    def __init__(
        self,
        *,
        live_renames: Mapping[str, str] | None = None,
        exclude: frozenset[str] = frozenset(),
        live_fn: Any = None,
        wire_fn: Any = None,
        wire_defaults: Any = None,
    ) -> None:
        # live dataclass field name -> canonical (wire) name, for the twins whose
        # spellings differ across the FFI boundary.
        self.live_renames = dict(live_renames or {})
        # canonical names that are one-sided descriptive metadata (present on only one
        # side, always), excluded from the portable claim on both sides.
        self.exclude = exclude
        self.live_fn = live_fn
        self.wire_fn = wire_fn
        # wire -> {canonical name: value} for fields the live result always fills but
        # the wire omits when unset (an unset support, derived from the wire's own
        # numbers exactly as the live estimate derives it).
        self.wire_defaults = wire_defaults

    def from_live(self, section: Any) -> dict[str, Any]:
        if self.live_fn is not None:
            return _normalize(self.live_fn(section))
        raw = (
            _field_values(section)
            if is_dataclass(section) and not isinstance(section, type)
            else dict(section)
        )
        renamed = {self.live_renames.get(key, key): item for key, item in raw.items()}
        return _normalize({k: v for k, v in renamed.items() if k not in self.exclude})

    def from_wire(self, wire: Mapping[str, Any]) -> dict[str, Any]:
        if self.wire_fn is not None:
            return _normalize(self.wire_fn(wire))
        claim = _normalize({k: v for k, v in wire.items() if k not in self.exclude})
        if self.wire_defaults is not None:
            for key, value in self.wire_defaults(wire).items():
                claim.setdefault(key, value)
        return claim


# --- panel_did: one slot, three decompositions (plain DiD, augmented, event study) ---

_PANEL_PLAIN = _FamilySpec(
    live_renames={
        "estimate": "effect",
        "control_subjects": "comparison_subjects",
        "support_status": "graphless_support_status",
    },
    exclude=frozenset({"assumptions", "cohort", "design", "period"}),
    wire_defaults=lambda wire: {
        "graphless_support_status": unset_panel_support(
            has_interval=wire.get("interval_95") is not None
        )
    },
)


def _event_study_uncertainty(any_interval: bool) -> str:
    return (
        "event_time_pointwise_normal_intervals_independent_clusters"
        if any_interval
        else "cluster_robust_se_only_pointwise_cr1_unsupported"
    )


def _panel_from_live(section: Any) -> dict[str, Any]:
    if getattr(section, "effective_control_sample_size", None) is not None:  # augmented DiD
        return {
            "effect": section.estimate,
            "treated_subjects": section.treated_subjects,
            "comparison_subjects": section.control_subjects,
            "clusters": section.clusters,
            "uncertainty": section.uncertainty,
            "propensity_min": section.propensity_min,
            "propensity_max": section.propensity_max,
            "effective_control_sample_size": section.effective_control_sample_size,
            "nuisance_predictions_cross_fitted": section.nuisance_predictions_cross_fitted,
            # Only a whole-cluster resample publishes an interval and its standard error.
            "interval_95": getattr(section, "interval_95", None),
            "standard_error": getattr(section, "standard_error", None)
            if getattr(section, "interval_95", None) is not None
            else None,
        }
    effects = getattr(section, "effects", None)
    if effects is None:
        return _PANEL_PLAIN.from_live(section)
    rows = [
        {
            "cohort": e.cohort,
            "period": e.period,
            "event_time": e.event_time,
            "estimate": e.estimate,
            "standard_error": e.standard_error,
            "treated_subjects": e.treated_subjects,
            "control_subjects": e.control_subjects,
            "clusters": e.clusters,
            "interval_95": e.interval_95,
        }
        for e in effects
    ]
    any_interval = any(e.interval_95 is not None for e in effects)
    return {"event_time_effects": rows, "uncertainty": _event_study_uncertainty(any_interval)}


def _panel_from_wire(wire: Mapping[str, Any]) -> dict[str, Any]:
    augmented = wire.get("augmented")
    if augmented is not None:  # augmented DiD: propensity_min, max, ESS, cross_fitted
        p_min, p_max, ess, declared = augmented
        return {
            "effect": wire.get("effect"),
            "treated_subjects": wire.get("treated_subjects"),
            "comparison_subjects": wire.get("comparison_subjects"),
            "clusters": wire.get("clusters"),
            "uncertainty": wire.get("uncertainty"),
            "propensity_min": p_min,
            "propensity_max": p_max,
            "effective_control_sample_size": ess,
            "nuisance_predictions_cross_fitted": declared,
            "interval_95": wire.get("interval_95"),
            "standard_error": wire.get("standard_error")
            if wire.get("interval_95") is not None
            else None,
        }
    tuples = wire.get("event_time_effects")
    if not tuples:
        return _PANEL_PLAIN.from_wire(wire)
    intervals = wire.get("event_time_intervals_95") or [None] * len(tuples)
    rows = [
        {
            "cohort": t[0],
            "period": t[1],
            "event_time": t[2],
            "estimate": t[3],
            "standard_error": t[6],
            "treated_subjects": t[4],
            "control_subjects": t[5],
            "clusters": t[7],
            "interval_95": interval,
        }
        for t, interval in zip(tuples, intervals, strict=True)
    ]
    any_interval = any(interval is not None for interval in intervals)
    return {"event_time_effects": rows, "uncertainty": _event_study_uncertainty(any_interval)}


def _policy_unset_support(wire: Mapping[str, Any]) -> dict[str, str]:
    """The label the live policy estimate publishes when the wire leaves the support unset."""
    return {
        "graphless_support_status": unset_policy_support(
            has_regret=wire.get("regret") is not None,
            has_interval=wire.get("policy_interval_95") is not None
            or any(row.get("interval_95") is not None for row in wire.get("uplift_bins") or ())
            or any(
                row.get("interval_95") is not None for row in wire.get("multi_action_cate") or ()
            ),
        )
    }


def _dose_unset_support(wire: Mapping[str, Any]) -> dict[str, str]:
    """The label the live dose estimate publishes when the wire leaves the support unset."""
    fixed = wire.get("fixed_policy")
    interval = fixed.get("incremental_interval_95") if isinstance(fixed, Mapping) else None
    return {
        "graphless_support_status": unset_dose_support(
            has_incremental_interval=interval is not None
        )
    }


#: slot on :class:`AnalysisResult` -> its portable-claim projection.
STRUCTURED_FAMILIES: dict[str, _FamilySpec] = {
    "policy_value": _FamilySpec(
        live_renames={
            "policy_value_interval_95": "policy_interval_95",
            "incremental_value_interval_95": "incremental_interval_95",
            "policy_value_standard_error": "policy_standard_error",
            "incremental_value_standard_error": "incremental_standard_error",
            "reference_value_standard_error": "reference_standard_error",
            "total_treatment_cost": "total_cost",
            "support_status": "graphless_support_status",
        },
        exclude=frozenset({"assumptions", "diagnostics", "evaluation_method"}),
        wire_defaults=_policy_unset_support,
    ),
    "panel_did": _FamilySpec(live_fn=_panel_from_live, wire_fn=_panel_from_wire),
    "survival": _FamilySpec(
        live_renames={
            "control_survival": "control",
            "treated_survival": "treated",
            "survival_at_tau_difference_interval": "difference_at_tau_interval",
        },
        exclude=frozenset(
            {
                # live-only descriptive / derived
                "assumptions",
                "censoring_survival_provenance",
                "difference_band",
                "minimum_censoring_survival",
                "minimum_event_risk_set_control",
                "minimum_event_risk_set_treated",
                "rmst_difference",
                "support_status",
                # wire-only diagnostics
                "assignment_counts",
                "minimum_event_risk_set",
                "target_cause",
            }
        ),
    ),
    # The live dataclass and the wire body spell every field alike.
    "posterior_row": _FamilySpec(),
    # The wire carries ``graphless_support_status`` only for a supported fit; the live
    # estimate's ``support_status`` is that same reading, so a supported fit carries it
    # on both sides and every other fit carries nothing on both.
    "longitudinal_regime": _FamilySpec(
        live_fn=_longitudinal_regime_live, exclude=_LONGITUDINAL_REGIME_LIVE_ONLY
    ),
    "sequential_contrast": _FamilySpec(
        exclude=frozenset(
            {
                "assumptions",
                "calibration",
                "fits_computed",
                "fits_reused",
                "supported",
                "calibration_measured",
                "support_status",
            }
        ),
    ),
    # The live dataclass and the wire body spell every field alike (the interval and the
    # posterior are nested records); an identified set carries its recomputable observed law.
    "iv_bounds": _FamilySpec(),
    # The live dataclasses spell every field as the wire body (terms are nested records); the
    # calibration ``not_measured`` and the three false flags travel on both sides.
    "association": _FamilySpec(),
    "history_match": _FamilySpec(
        exclude=frozenset({"calibration", "supported", "calibration_measured", "support_status"}),
    ),
    # The live dataclass and the wire body spell every field alike (effects are nested
    # records); calibration ``not_measured`` and ``supported`` false travel on both sides.
    "quasi_rollout": _FamilySpec(),
    # The live dataclass spells every field as the wire body; a probability floor that was
    # not reported is ``None`` on both sides.
    "temporal_design": _FamilySpec(),
    "continuous_dose_response": _FamilySpec(
        live_renames={"support_status": "graphless_support_status"},
        # Live-only descriptive labels; the method and whether a policy value was
        # estimated follow from ``fixed_policy``, which the claim carries.
        exclude=frozenset(
            {"assumptions", "diagnostics", "evaluation_method", "policy_value_estimated"}
        ),
        wire_defaults=_dose_unset_support,
    ),
}


def canonical_from_live(slot: str, section: Any) -> dict[str, Any]:
    """Portable claim dict from a live result section dataclass."""
    return STRUCTURED_FAMILIES[slot].from_live(section)


# Diagnostic code by which a result states the graphless support row its design section
# meets. The wire section's own ``supported`` stays false; the statement is the diagnostic.
SECTION_ROW_CODES: dict[str, str] = {
    "association": "estimate.association.graphless_support",
    "iv_bounds": "estimate.iv_bounds.graphless_support",
    "sequential_contrast": "estimate.sequential_contrast.graphless_support",
    "history_match": "estimate.history_match.graphless_support",
    "temporal_design": "estimate.temporal_design.graphless_support",
}


def wire_section_with_stated_row(payload: Mapping[str, Any], slot: str) -> Any:
    """The wire section of ``slot`` with ``supported`` read from the result's diagnostics.

    The live section reports the stated row as ``supported``; this gives the exported body
    the same reading.
    """
    section = payload.get(slot)
    if not isinstance(section, Mapping):
        return section
    code = SECTION_ROW_CODES[slot]
    diagnostics = payload.get("diagnostics")
    stated = isinstance(diagnostics, (list, tuple)) and any(
        isinstance(entry, Mapping) and entry.get("code") == code for entry in diagnostics
    )
    return {**section, "supported": True} if stated else section


def canonical_from_wire(slot: str, wire: Mapping[str, Any]) -> dict[str, Any]:
    """Portable claim dict from an exported artifact's wire body."""
    return STRUCTURED_FAMILIES[slot].from_wire(wire)
