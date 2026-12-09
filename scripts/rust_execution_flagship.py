"""Verify the exact flagship decision and recalculation publication boundaries."""

from _rust_digest import pin
from rust_execution_shared_publishers import (
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    _digest,
    _entry_contents,
    _item_contents,
)
from rust_execution_shared_readers import _bindings

_SOURCE = "crates/antecedent/src/analysis/flagship_mixed.rs"
_AUTHORITY = "crates/antecedent/src/analysis/flagship_authority.rs"
_UNIT = "crates/antecedent/src/support/unit.rs"
_TRACE = "crates/antecedent/src/support/trace.rs"
_OWNER = "antecedent::analysis::FlagshipWorkflow"
_BINDINGS = pin("flagship.1")

# Each entry checks the specific result after the nested prerequisites complete.
_COMMON = (
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    (_TRACE, "DeferredPublications", "capture",
     pin("flagship.trace.DeferredPublications.capture")),
    (_SOURCE, None, "compose",
     pin("flagship.source.compose")),
    (_SOURCE, None, "source_keys",
     pin("flagship.source.source_keys")),
    (_SOURCE, "FlagshipDependence", "covariance",
     pin("flagship.source.FlagshipDependence.covariance")),
)
_TEMPORAL_VARIANCE = (
    _SOURCE, None, "published_temporal_variance",
    pin("flagship.source.published_temporal_variance"),
)
_INSTALL = (
    (_SOURCE, "FlagshipWorkflow", "install",
     pin("flagship.source.FlagshipWorkflow.install")),
    (_AUTHORITY, "DecisionAuthority", "require_valid",
     pin("flagship.authority.DecisionAuthority.require_valid")),
    (_AUTHORITY, "DecisionAuthority", "rebind",
     pin("flagship.authority.DecisionAuthority.rebind")),
)
_ENTRIES = {
    "execute_with_policy": (
        pin("flagship.10"),
        (
            (_SOURCE, "FlagshipDependence", "under",
             pin("flagship.source.FlagshipDependence.under")),
            (_SOURCE, None, "on_route_stack",
             pin("flagship.source.on_route_stack")),
            (_SOURCE, "FlagshipWorkflow", "fit",
             pin("flagship.source.FlagshipWorkflow.fit")),
            _TEMPORAL_VARIANCE,
        ),
        "Publishes the composed decision after all fitted inputs and source authority exist",
    ),
    "utility_only": (
        pin("flagship.14"),
        (*_INSTALL, (_SOURCE, "FlagshipWorkflow", "replay_utility",
                     pin("flagship.source.FlagshipWorkflow.replay_utility"))),
        "Publishes the completed utility replay and its measured reuse",
    ),
    "prior_change": (
        pin("flagship.16"),
        (*_INSTALL, (_SOURCE, "FlagshipWorkflow", "replay_prior",
                     pin("flagship.source.FlagshipWorkflow.replay_prior"))),
        "Publishes the completed prior replay after rebinding cost and decision authority",
    ),
    "period_change": (
        pin("flagship.18"),
        (*_INSTALL, _TEMPORAL_VARIANCE, (_SOURCE, "FlagshipWorkflow", "replay_period",
                                       pin("flagship.source.FlagshipWorkflow.replay_period"))),
        "Publishes the completed period replay after rebinding temporal and decision authority",
    ),
}


def classify_flagship(root, fn, definition, body):
    """Recognize only the compiler-resolved flagship publisher and reviewed dependencies."""
    entry = _ENTRIES.get(fn.name)
    if definition.source != _SOURCE or fn.audit_key != f"{_OWNER}::{fn.name}" or not body or not entry:
        return None
    expected, helpers, witness = entry
    try:
        if _digest(_entry_contents(definition, root)) != expected:
            return None
        if _bindings((root / _SOURCE).read_text(encoding="utf-8")) != _BINDINGS:
            return None
        if any(_digest(_item_contents(root, source, owner, name)) != digest
               for source, owner, name, digest in (*_COMMON, *helpers)):
            return None
    except (OSError, ValueError):
        return None
    return dict(disposition="computed", source=_SOURCE, witness=witness)
