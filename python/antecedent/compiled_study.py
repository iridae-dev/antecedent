"""Save and open a study in the CAUSAL container.

The container is format 0.7, kind ``study``. ``program.invariant`` is the writer output,
byte for byte. ``program.catalog`` records each role's digest, length, and placement.
Inline bytes are ``program.body.<role>``. An external placement keeps the caller's URI and
takes its bytes from the resolver. A study may also hold a plan payload, node seals,
statements outside the identity, nodes (an embedded per-family artifact is verified by that
family's own reader when the study is loaded), stored node values and sources by id.
:func:`antecedent.load` returns the recorded outcome as a :class:`SavedStudy`. The earlier
``compiled_study_v1`` container is refused with ``compiled_study.retired_format``.

Retain the expected identity the writer returns separately from the container.
For a portable prepared study, opening with its required bodies re-quotes layer
5 and runs the saved estimator. A missing required body leaves the sealed claim
available with ``resumable`` false. A different invariant, a corrupt body, or a
claim from another program or data snapshot is refused.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import _checkpoint, _retained
from ._checkpoint import Checkpoint
from ._native import open_compiled_study, open_study_container, write_compiled_study
from ._scientific import ScientificResult
from .errors import CausalSerializationError, CausalTypeError, StructuredRefusal


@dataclass(frozen=True)
class StudyBody:
    """One catalog role stored beside the invariant."""

    role: str
    data: bytes
    uri: str | None = None
    required: bool = True
    summary_only: bool = False
    names: tuple[str, ...] = ()


@dataclass(frozen=True)
class WrittenStudy:
    """Container bytes and the program identity retained apart from them."""

    data: bytes
    expected_identity: str


@dataclass(frozen=True)
class UnresolvedBody:
    """A required role the resolver did not supply."""

    role: str
    uri: str | None


@dataclass(frozen=True)
class OpenedStudy:
    """A compiled study after acceptance."""

    resumable: bool
    unresolved: tuple[UnresolvedBody, ...]
    layer5_bytes: int | None
    estimate: float | None
    claim_intact: bool | None
    claim_estimate: float | None
    refit_refused: str | None
    callback_requires_caller: bool
    callback_live: bool
    invariant: bytes
    bodies: Mapping[str, bytes]


def write(
    invariant: bytes, bodies: Sequence[StudyBody], claim: bytes | None = None
) -> WrittenStudy:
    """Store ``invariant`` and ``bodies`` as a compiled study."""
    data, identity = write_compiled_study(
        bytes(invariant),
        [body.role for body in bodies],
        [bytes(body.data) for body in bodies],
        ["" if body.uri is None else body.uri for body in bodies],
        [body.required for body in bodies],
        [body.summary_only for body in bodies],
        [list(body.names) for body in bodies],
        None if claim is None else bytes(claim),
    )
    return WrittenStudy(data, identity)


def open_study(
    data: bytes,
    expected_identity: str,
    *,
    resolved: Mapping[str, bytes] | None = None,
    caller_supplied: bool = False,
    retained_identity: str | None = None,
) -> OpenedStudy:
    """Open ``data`` under ``expected_identity``.

    ``resolved`` maps an external URI to the bytes the caller supplies for it.
    Pass ``saved.expected_identity`` from the original write. A portable study
    with all required bodies re-executes its estimator. Read ``resumable``
    and ``unresolved`` before using ``estimate``.
    ``caller_supplied`` declares whether the caller has provided a live callback.
    ``retained_identity`` is the container identity the caller kept when the study was stored
    (``antecedent.artifacts.artifact_identity`` of the original bytes): the container is checked
    against it before the invariant is read, apart from ``expected_identity``, which binds the
    invariant alone.
    """
    uris = []
    payloads = []
    for uri, payload in (resolved or {}).items():
        uris.append(uri)
        payloads.append(bytes(payload))
    status, invariant, roles, bodies = open_compiled_study(
        bytes(data),
        expected_identity,
        uris,
        payloads,
        caller_supplied,
        _retained.native(retained_identity),
    )
    loaded = json.loads(status)
    return OpenedStudy(
        resumable=loaded["resumable"],
        unresolved=tuple(
            UnresolvedBody(item["role"], item["uri"]) for item in loaded["unresolved"]
        ),
        layer5_bytes=loaded["layer5_bytes"],
        estimate=loaded["estimate"],
        claim_intact=loaded["claim_intact"],
        claim_estimate=loaded["claim_estimate"],
        refit_refused=loaded["refit_refused"],
        callback_requires_caller=loaded["callback_requires_caller"],
        callback_live=loaded["callback_live"],
        invariant=bytes(invariant),
        bodies={role: bytes(body) for role, body in zip(roles, bodies, strict=True)},
    )


def save_checkpoint(checkpoint: Checkpoint) -> WrittenStudy:
    """Store a checkpoint and the declaration it resumes from as a compiled study.

    Retain ``expected_identity`` apart from ``data``: it binds the checkpoint's identity, the
    declaration and the operation, so another process reopens exactly this state and no other.
    The checkpoint carries computation state only, no result and no claim.
    """
    if not isinstance(checkpoint, Checkpoint):
        raise CausalTypeError("checkpoint must be a Checkpoint")
    invariant = _checkpoint._INVARIANT_MAGIC + _checkpoint.canonical(
        {
            "operation": checkpoint.operation,
            "identity": checkpoint.identity,
            "completed": checkpoint.completed,
            "total": checkpoint.total,
            "work_unit": checkpoint.work_unit,
            "stages": list(checkpoint.stages),
            "declaration": hashlib.sha256(checkpoint.declaration).hexdigest(),
        }
    )
    return write(
        invariant,
        [
            StudyBody("checkpoint", checkpoint.data),
            StudyBody("operation_declaration", checkpoint.declaration),
        ],
    )


def open_checkpoint(data: bytes, expected_identity: str) -> Checkpoint:
    """Reopen a checkpoint saved by :func:`save_checkpoint` under its retained identity.

    The container, its invariant and both bodies are checked, and the declaration must be the
    one the invariant binds. Pass the result as ``checkpoint`` to the operation's ordinary entry
    point with the same arguments; the state's bytes are checked against its checkpoint identity.
    """
    opened = open_study(bytes(data), expected_identity)
    invariant = opened.invariant
    bodies = opened.bodies
    if (
        opened.unresolved
        or not invariant.startswith(_checkpoint._INVARIANT_MAGIC)
        or "checkpoint" not in bodies
        or "operation_declaration" not in bodies
    ):
        raise _checkpoint._refusal(
            _checkpoint._BINDING_MISMATCH, "the saved study is not a checkpointed operation"
        )
    info = json.loads(invariant[len(_checkpoint._INVARIANT_MAGIC) :])
    declaration = bodies["operation_declaration"]
    if info["operation"] not in _checkpoint.OPERATIONS or (
        hashlib.sha256(declaration).hexdigest() != info["declaration"]
    ):
        raise _checkpoint._refusal(
            _checkpoint._BINDING_MISMATCH, "the saved declaration is not the one the study binds"
        )
    return Checkpoint(
        operation=info["operation"],
        data=bytes(bodies["checkpoint"]),
        identity=info["identity"],
        completed=info["completed"],
        total=info["total"],
        work_unit=info["work_unit"],
        stages=tuple(info["stages"]),
        declaration=bytes(declaration),
    )


@dataclass(repr=False, frozen=True, slots=True)
class SavedStudy(ScientificResult):
    """What a saved study records, as :func:`antecedent.load` returns it.

    ``invariant`` is the retained writer output, ``plan`` the canonical plan payload (opaque,
    ``None`` when the study holds none), ``seals`` and ``statements`` the per-node seals and
    statements as written (standing is evaluated again by whoever uses the study),
    ``nodes`` and ``edges`` the node graph, ``node_values`` the stored values by node id,
    ``sources`` the imported sources by source id and ``bodies`` the catalog roles. Every
    embedded node has been verified by its family's own reader. ``acceptance`` states that the
    recorded outcome was read and checked and that nothing was recomputed.
    """

    invariant: bytes
    plan: bytes | None
    seals: tuple[Mapping[str, Any], ...]
    statements: tuple[Mapping[str, Any], ...]
    nodes: tuple[Mapping[str, Any], ...]
    edges: tuple[Mapping[str, Any], ...]
    node_values: Mapping[str, bytes]
    sources: Mapping[str, bytes]
    bodies: Mapping[str, bytes]
    unresolved: tuple[str, ...]
    acceptance: Any = None


def _refusal(code: str, detail: str, message: str, remedy: str) -> StructuredRefusal:
    return StructuredRefusal(
        {
            "code": code,
            "stage": "load",
            "detail": detail,
            "offending": "study",
            "message": message,
            "remedy": remedy,
        }
    )


def refuse_retired_study(
    artifact: Any,
    *,
    expected_identity: str | None = None,
    retained_identity: str | None = None,
) -> Any:
    """Refuse a ``compiled_study_v1`` container and name the conversion."""
    raise _refusal(
        "invalid_argument",
        "compiled_study.retired_format",
        "a compiled_study_v1 container is no longer read",
        "open it with the release that wrote it and export the prepared study again, which "
        "writes a study container",
    )


BUNDLE_SCHEME = "composition_bundle.merkle.v1"


def is_bundle_study(data: bytes) -> bool:
    """Whether a study container is a composition bundle (its graph names the bundle scheme)."""
    from . import _native

    return _native.study_graph_scheme(data) == BUNDLE_SCHEME


def refuse_retired_bundle(
    artifact: Any,
    *,
    expected_identity: str | None = None,
    retained_identity: str | None = None,
    supplied: Any = None,
    actual_claims: Any = None,
) -> Any:
    """Refuse a ``composition_bundle_v1`` container and name the conversion."""
    raise StructuredRefusal(
        {
            "code": "invalid_argument",
            "stage": "load",
            "detail": "composition_bundle.retired_format",
            "offending": "composition_bundle",
            "message": "a composition_bundle_v1 container is no longer read",
            "remedy": "open it with the release that wrote it and export the bundle again, which "
            "writes a study container with the same nodes and edges",
        }
    )


def refuse_bare_artifact(kind: str) -> Any:
    """Refuse a per-family artifact handed to ``load`` outside a study container."""
    raise _refusal(
        "invalid_argument",
        "compiled_study.retired_format",
        f"a bare {kind} artifact is no longer a file format",
        "load the study container that export() returns for it; an artifact written by an "
        "earlier release is opened by that release and exported again",
    )


def refuse_plan_replay() -> Any:
    """Refuse replay of a saved plan, which the container holds as an opaque payload."""
    raise _refusal(
        "route_not_supported",
        "compiled_study.plan_replay_unavailable",
        "the saved plan is an opaque payload and has no recomputation path yet",
        "load the recorded outcome (replay=False)",
    )


def _verify_embedded(node: Mapping[str, Any], data: bytes) -> None:
    """Run the family's own reader on one embedded node, binding the identity it declares."""
    from ._artifact_protocol import _CONSUMERS, inspect_artifact, load_scientific
    from .outcomes import Outcome

    view = inspect_artifact(data)
    if view.kind != node["kind"] or node["kind"] not in _CONSUMERS:
        raise CausalSerializationError(
            f"embedded node {node['id']!r} of kind {node['kind']!r} has no reader to verify it"
        )
    consumed = load_scientific(
        data, expected=node["identity"], retained_identity=_retained.ADMITTED
    )
    if isinstance(consumed, Outcome) and consumed.refusal is not None:
        raise CausalSerializationError(
            f"embedded node {node['id']!r} was refused by its reader"
        ) from None


def open_family_payload(
    data: bytes, expected_identity: str | None
) -> tuple[str, Any, bytes] | None:
    """The kind, identity and bytes of the one family artifact a study container wraps.

    Opens the container under the retained invariant identity (so an edited node is refused; with
    none retained, only the container's own consistency is checked) and returns ``None`` for any
    other study.
    """
    try:
        status, sections = open_study_container(data, expected_identity, None, None, None)
    except ValueError as error:
        # An identity that is not the container's, like a damaged container, is a refusal of
        # the artifact bytes: a serialization failure, as ``load`` documents.
        raise CausalSerializationError(str(error)) from error
    family = json.loads(status)["family"]
    if family is None:
        return None
    return family["kind"], json.loads(family["identity"]), bytes(sections["embedded:artifact"])


def consume_study(
    artifact: Any,
    *,
    expected_identity: str,
    resolved: Mapping[str, bytes] | None = None,
    retained_identity: str | None = None,
) -> SavedStudy:
    """Read a saved study under the program identity the caller retained.

    The expectation is bound to the invariant before the catalog or any node is read.
    ``retained_identity`` additionally binds the container bytes, which cover the statements.
    Every embedded node is verified by its family's own reader. Loading recomputes nothing.
    """
    from ._artifact_protocol import ArtifactAcceptance, container_bytes

    data = container_bytes(artifact)
    _retained.admit(
        data,
        retained_identity,
        "antecedent.compiled_study.consume_study",
        "antecedent.load(..., retained_identity=antecedent.artifacts.artifact_identity(retained_bytes))",
        bound=True,
    )
    uris = list((resolved or {}).keys())
    payloads = [bytes(payload) for payload in (resolved or {}).values()]
    status, sections = open_study_container(
        data, expected_identity, uris, payloads, _retained.native(retained_identity)
    )
    loaded = json.loads(status)
    for node in loaded["nodes"]:
        if node["source"] == "embedded":
            _verify_embedded(node, bytes(sections[f"embedded:{node['id']}"]))

    def held(prefix: str) -> dict[str, bytes]:
        return {
            key[len(prefix) :]: bytes(value)
            for key, value in sections.items()
            if key.startswith(prefix)
        }

    unresolved = tuple(item["role"] for item in loaded["unresolved"])
    return SavedStudy(
        invariant=bytes(sections["invariant"]),
        plan=bytes(sections["plan"]) if "plan" in sections else None,
        seals=tuple(loaded["seals"]),
        statements=tuple(loaded["statements"]),
        nodes=tuple(loaded["nodes"]),
        edges=tuple(loaded["edges"]),
        node_values=held("value:"),
        sources=held("source:"),
        bodies=held("body:"),
        unresolved=unresolved,
        acceptance=ArtifactAcceptance("loaded", True, False, False, True, None, unresolved),
    )
