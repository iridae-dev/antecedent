"""Check typed transport publication, identity replay and claim standing."""


from _rust_digest import digest as _digest
from _rust_digest import pin, sha_hex
from rust_execution_joint_panel import _compact, _free_item, _typed_item
from rust_execution_prepared_families import _checked_body

_FACADE = "crates/antecedent/src/analysis/typed_transported_mechanism.rs"
_SUPPORT = "crates/antecedent/src/support/unit.rs"
_COMPOSITION = "crates/antecedent/src/analysis/mechanism_composition.rs"
_MODEL = "crates/antecedent-model/src/typed_mechanism_transport.rs"
_ADMISSION = "crates/antecedent-model/src/typed_mechanism_transport/admission.rs"
_EVALUATION = "crates/antecedent-model/src/typed_mechanism_transport/evaluation.rs"
_FITTING = "crates/antecedent-model/src/typed_mechanism_transport/fitting.rs"
_OWNER = "antecedent::analysis::typed_transported_mechanism::TypedTransportedComposition"

_GATE = (
    (_FACADE, None, "publication_refusal",
     pin("typed_transport.facade.publication_refusal")),
    (_SUPPORT, None, "begin_publication",
     pin("typed_transport.support.begin_publication")),
    (_SUPPORT, 'UnitPublication', "finish",
     pin("typed_transport.support.UnitPublication.finish")),
)
_FIT = (
    *_GATE,
    (_FITTING, None, "fit_mechanism_polled",
     pin("typed_transport.fitting.fit_mechanism_polled")),
)
_REFIT = (
    *_GATE,
    (_FITTING, None, "refit_in_target_polled",
     pin("typed_transport.fitting.refit_in_target_polled")),
    (_FITTING, None, "fit_mechanism_polled",
     pin("typed_transport.fitting.fit_mechanism_polled#2")),
)
_REBUILD = (
    (_FACADE, None, "rebuild_typed_transport",
     pin("typed_transport.facade.rebuild_typed_transport")),
    (_FACADE, None, "assumptions_of",
     pin("typed_transport.facade.assumptions_of")),
    (_MODEL, None, "invariance_check",
     pin("typed_transport.model.invariance_check")),
    (_ADMISSION, None, "transport_typed",
     pin("typed_transport.admission.transport_typed")),
    (_ADMISSION, None, "identity_of",
     pin("typed_transport.admission.identity_of")),
    (_ADMISSION, None, "write_mechanism",
     pin("typed_transport.admission.write_mechanism")),
)
_VERIFY = (
    *_REBUILD,
    (_FACADE, 'TypedTransportedComposition', "identity_hex",
     pin("typed_transport.facade.TypedTransportedComposition.identity_hex")),
    (_EVALUATION, 'TransportedTypedModel', "identity_hex",
     pin("typed_transport.evaluation.TransportedTypedModel.identity_hex")),
)
_POINT = (
    *_GATE,
    (_EVALUATION, 'TransportedTypedModel', "mean_contrast",
     pin("typed_transport.evaluation.TransportedTypedModel.mean_contrast")),
)
_UNCERTAINTY = (
    *_GATE,
    (_EVALUATION, 'TransportedTypedModel', "mean_contrast_uncertainty",
     pin("typed_transport.evaluation.TransportedTypedModel.mean_contrast_uncertainty")),
)
_INTERVAL = (
    *_UNCERTAINTY,
    (_COMPOSITION, 'FirstOrderInterval', "wald",
     pin("typed_transport.composition.FirstOrderInterval.wald")),
    (_SUPPORT, 'UnitPublication', "returned_interval",
     pin("typed_transport.support.UnitPublication.returned_interval")),
)
_STANDING = (
    (_FACADE, None, "typed_transport_standing",
     pin("typed_transport.facade.typed_transport_standing")),
    (_SUPPORT, None, "decide",
     pin("typed_transport.support.decide")),
)
_NODE = (
    *_STANDING,
    (_FACADE, 'TypedTransportedComposition', "claim_standing",
     pin("typed_transport.facade.TypedTransportedComposition.claim_standing")),
)

# Compiler spans bind the complete entry body, including literal owner and route.
_ENTRIES = {
    (None, "fit_typed_mechanism"): (
        pin("typed_transport.22"), _FIT, "computed",
        "The typed fit unit admits and publishes the completed fitted mechanism",
    ),
    (None, "refit_typed_mechanism_in_target"): (
        pin("typed_transport.23"), _REFIT, "computed",
        "The typed target refit unit admits and publishes the completed refit on the source design",
    ),
    (None, "transport_typed_mechanisms"): (
        pin("typed_transport.24"), (*_GATE, *_REBUILD), "computed",
        "The composition unit publishes the rebuilt model and all accepted consistency diagnostics",
    ),
    (None, "verify_typed_transport"): (
        pin("typed_transport.25"), _VERIFY, "consumer",
        "Rebuilds without live publication authority and requires the exact comparator and diagnostic identity",
    ),
    (_OWNER, "mean_contrast"): (
        pin("typed_transport.26"), _POINT, "computed",
        "The point unit publishes the returned contrast under its own admission",
    ),
    (_OWNER, "mean_contrast_uncertainty"): (
        pin("typed_transport.27"), _UNCERTAINTY, "computed",
        "The parameter uncertainty unit publishes the fitted-parameter contrast uncertainty",
    ),
    (_OWNER, "interval"): (
        pin("typed_transport.28"), _INTERVAL, "computed",
        "The interval unit publishes only the completed Wald interval under its own admission",
    ),
    (_OWNER, "claim_standing"): (
        pin("typed_transport.29"), _STANDING, "consumer",
        "Reads canonical composition support on live metadata access and withholds live authority for replay",
    ),
    (_OWNER, "composition_node"): (
        pin("typed_transport.30"), _NODE, "consumer",
        "Uses canonical composition claim standing while retaining the extrapolative transport premise",
    ),
}


def classify_typed_transport(root, fn, definition, body: str) -> dict | None:
    if definition.source != _FACADE or not body:
        return None
    entry = _ENTRIES.get((fn.impl_owner, fn.name))
    if entry is None:
        return None
    expected, helpers, disposition, witness = entry
    try:
        if sha_hex(_checked_body(definition, root)) != expected:
            return None
        for source, owner, name, expected_helper in helpers:
            helper = _typed_item(root, source, name, owner) if owner else _free_item(root, source, name)
            if _digest(helper) != expected_helper:
                return None
    except (OSError, ValueError):
        return None
    return dict(source=_FACADE, disposition=disposition, witness=witness)
