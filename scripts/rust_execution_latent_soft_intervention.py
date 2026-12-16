"""Verify retained latent-intervention publication and evidence-neutral archives."""

from _rust_digest import pin
from rust_execution_shared_publishers import (
    _COMPILED_PUBLICATION,
    _FAMILY_ENTER,
    _FAMILY_FINISH,
    _FAMILY_NESTED,
    _FIT_LATENT_LAW,
    _LATENT_PROGRAM,
    _digest,
    _entry_contents,
    _has_binding,
    _item_contents,
)

_SOURCE = "crates/antecedent/src/analysis/latent_soft_intervention.rs"
_ARTIFACT = "crates/antecedent/src/analysis/latent_soft_intervention/artifact.rs"
_PROPAGATION = "crates/antecedent/src/analysis/joint_law_propagation.rs"
_OWNER = "antecedent::analysis::latent_soft_intervention::"
_GATE_IMPORT = "use super::program_handle::{CompiledProgramHandle, ProgramPublication, gate_program};"

_PREPARED = "PreparedLatentSoftIntervention"
_FITTED = "FittedLatentSoftIntervention"
_FORECAST = (
    (_SOURCE, _FITTED, "forecast_scope",
     pin("latent_soft_intervention.source.fitted.forecast_scope")),
    (_SOURCE, _FITTED, "forecast_law",
     pin("latent_soft_intervention.source.fitted.forecast_law")),
    (_SOURCE, "RetainedLaw", "condition",
     pin("latent_soft_intervention.source.RetainedLaw.condition")),
)
_FIT = (
    (_SOURCE, _PREPARED, "execution_scope",
     pin("latent_soft_intervention.source.prepared.execution_scope")),
    (_SOURCE, _PREPARED, "fit_retained",
     pin("latent_soft_intervention.source.prepared.fit_retained")),
    _FIT_LATENT_LAW,
)
_IDENTITIES = (
    (_ARTIFACT, None, "context_digest",
     pin("latent_soft_intervention.artifact.context_digest")),
    (_ARTIFACT, None, "expectation",
     pin("latent_soft_intervention.artifact.expectation")),
)
_ENTRIES = {
    (_SOURCE, _OWNER + _PREPARED, "execute"): (
        pin("latent_soft_intervention.8"),
        (*_FIT, _LATENT_PROGRAM, *_COMPILED_PUBLICATION),
        ((_SOURCE, _GATE_IMPORT),),
        "computed",
        "Admits the retained latent-intervention compiler route and publishes its completed fit",
    ),
    (_SOURCE, _OWNER + _FITTED, "forecast"): (
        pin("latent_soft_intervention.9"),
        (*_FORECAST, _LATENT_PROGRAM, *_COMPILED_PUBLICATION),
        ((_SOURCE, _GATE_IMPORT),),
        "computed",
        "Admits the retained latent-intervention program and publishes its checked conditional law",
    ),
    (_SOURCE, _OWNER + "LatentSoftInterventionForecast", "action_marginal"): (
        pin("latent_soft_intervention.10"),
        (
            (_PROPAGATION, "JointLawInputs", "mixture",
             pin("latent_soft_intervention.propagation.JointLawInputs.mixture")),
            (_PROPAGATION, "JointLawInputs", "evaluate",
             pin("latent_soft_intervention.propagation.JointLawInputs.evaluate")),
            (_PROPAGATION, "JointLawInputs", "new",
             pin("latent_soft_intervention.propagation.JointLawInputs.new")),
            (_PROPAGATION, "JointLawInputs", "compile",
             pin("latent_soft_intervention.propagation.JointLawInputs.compile")),
            (_PROPAGATION, "CompiledJointLawPropagation", "run",
             pin("latent_soft_intervention.propagation.CompiledJointLawPropagation.run")),
            (_PROPAGATION, None, "propagate_mixture",
             pin("latent_soft_intervention.propagation.propagate_mixture")),
            (_PROPAGATION, None, "propagate", 
             pin("latent_soft_intervention.propagation.propagate")),
            (_PROPAGATION, None, "propagation_cell", 
             pin("latent_soft_intervention.propagation.propagation_cell")),
            (_PROPAGATION, None, "compile_joint_law_propagation", 
             pin("latent_soft_intervention.propagation.compile_joint_law_propagation")),
            (_PROPAGATION, "CompiledJointLawPropagation", "execute", 
             pin("latent_soft_intervention.propagation.CompiledJointLawPropagation.execute")),
            _FAMILY_ENTER, _FAMILY_FINISH, _FAMILY_NESTED,
        ),
        ((_PROPAGATION, (
            "use crate::analysis::supplied_terminal::{ Reading, TerminalError, TerminalSpec, admit_compile, "
            "compiled_terminal, enter_family, lower, nested_family,"
        )),),
        "computed",
        "Extracts a forecast coordinate and dispatches its moments to the gated known-weight mixture",
    ),
    (_ARTIFACT, _OWNER + _FITTED, "export_forecast"): (
        pin("latent_soft_intervention.16"),
        (*_FORECAST, *_IDENTITIES),
        (),
        "consumer",
        "Seals source rows, forecast context and independently retainable identities without publishing",
    ),
    (_ARTIFACT, None, "replay_forecast"): (
        pin("latent_soft_intervention.17"),
        (*_FIT, *_FORECAST, *_IDENTITIES, _LATENT_PROGRAM, *_COMPILED_PUBLICATION),
        ((_SOURCE, _GATE_IMPORT),),
        "consumer",
        "Rebuilds the checked fit and forecast and compares an independently held identity before returning",
    ),
}


def classify_latent_soft_intervention(root, fn, definition, body):
    """Resolve each exact definition through its gates and numerical helpers."""
    entry = _ENTRIES.get((definition.source, fn.impl_owner, fn.name))
    if entry is None or not body:
        return None
    fingerprint, helpers, bindings, disposition, witness = entry
    if (
        _digest(_entry_contents(definition, root)) == fingerprint
        and all(_has_binding(root, source, binding) for source, binding in bindings)
        and all(_digest(_item_contents(root, source, owner, method)) == expected
                for source, owner, method, expected in helpers)
    ):
        return dict(disposition=disposition, source=definition.source, witness=witness)
    return None
