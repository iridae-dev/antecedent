"""Verify retained latent-intervention publication and evidence-neutral archives."""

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
     "a6e0b36340c52a3289e8721fa3f287974d81cc8a157b570776f053b08cb0f515"),
    (_SOURCE, _FITTED, "forecast_law",
     "24d70ae5cca3a95cd01302fcd8009c56b2e358ab4e78222743a3c8a69a316e4b"),
    (_SOURCE, "RetainedLaw", "condition",
     "d9ec6b4738ba1bc7ec6804d7545898aca7690d5626821447170da58d81a2d545"),
)
_FIT = (
    (_SOURCE, _PREPARED, "execution_scope",
     "ed8ebffa521b88e47d4f23ba641adb416cfb3affb57278f957cbb472df2a5693"),
    (_SOURCE, _PREPARED, "fit_retained",
     "cf5168e7602040467269c1e145a1802026932652f20312bde44e75fa3c352c1d"),
    _FIT_LATENT_LAW,
)
_IDENTITIES = (
    (_ARTIFACT, None, "context_digest",
     "a8e30b4ca3f6d99129eee7d204cc70fd53bd96fd027331d9fc5175c8d9b3db55"),
    (_ARTIFACT, None, "expectation",
     "ed1d18ba1cbcfda91ca9fb38b6be8dde07257874347df764f13084a4e886bc0d"),
)
_ENTRIES = {
    (_SOURCE, _OWNER + _PREPARED, "execute"): (
        "c0dc6a93588b31b157068d4727098347c5c4b7623868d70066980978727e9511",
        (*_FIT, _LATENT_PROGRAM, *_COMPILED_PUBLICATION),
        ((_SOURCE, _GATE_IMPORT),),
        "computed",
        "Admits the retained latent-intervention compiler route and publishes its completed fit",
    ),
    (_SOURCE, _OWNER + _FITTED, "forecast"): (
        "236da7c0510f3791ccfb1a04a181d77636830ca9a11cbdd10bed9272f1f5e6de",
        (*_FORECAST, _LATENT_PROGRAM, *_COMPILED_PUBLICATION),
        ((_SOURCE, _GATE_IMPORT),),
        "computed",
        "Admits the retained latent-intervention program and publishes its checked conditional law",
    ),
    (_SOURCE, _OWNER + "LatentSoftInterventionForecast", "action_marginal"): (
        "0308933e217c1dfd9e8b4732a0703681f8cb4321bd79a45d856ba30e2368f76c",
        (
            (_PROPAGATION, None, "propagate_mixture",
             "04f04a02da6ee84aa86efda0dc2f78b21762172b5e8bf53d9a82022e573e4a90"),
            (_PROPAGATION, None, "propagate", 
             "4809d0821d5273b5fda7c031fc5c996100e89daa2f7ec3301145a7b67b5872c0"),
            (_PROPAGATION, None, "propagation_cell", 
             "cffab2b641139105ba8e20594fd9121516345314ec8d812cf00bcbfc6c266149"),
            (_PROPAGATION, None, "compile_joint_law_propagation", 
             "85c8a6f1246e897d3f1230728b464741fe68a37b5677b4f523d0e6f060bfc5fa"),
            (_PROPAGATION, "CompiledJointLawPropagation", "execute", 
             "4dd2ed3081b63ea387edfd3761f7ef3bafb6f0fdbfcfd9485f5b93fc4e094096"),
            _FAMILY_ENTER, _FAMILY_FINISH, _FAMILY_NESTED,
        ),
        ((_PROPAGATION, (
            "use crate::analysis::supplied_terminal::{ Reading, TerminalError, TerminalSpec, admit_compile, "
            "compiled_terminal, enter_family, enter_family_unscoped, lower, nested_family, rendered_question,"
        )),),
        "computed",
        "Extracts a forecast coordinate and dispatches its moments to the gated known-weight mixture",
    ),
    (_ARTIFACT, _OWNER + _FITTED, "export_forecast"): (
        "314e0c326b5c4059fd49fa7c804c6381125035e2138e269d671c1c9567f7ab86",
        (*_FORECAST, *_IDENTITIES),
        (),
        "consumer",
        "Seals source rows, forecast context and independently retainable identities without publishing",
    ),
    (_ARTIFACT, None, "replay_forecast"): (
        "70f76844dc81a12403d5ccd6ebf26e777e4767a6e79420f91d983df39377c75a",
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
