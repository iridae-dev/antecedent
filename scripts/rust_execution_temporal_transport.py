"""Verify checked preparation, publication and replay for temporal path transport."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import re
from functools import lru_cache

from _rust_digest import digest as _digest
from _rust_digest import pin
from rust_execution_kernel_artifacts import _compact
from rust_execution_kernel_preparation import _module_functions

_SOURCE = "crates/antecedent/src/analysis/temporal_path_transport.rs"
_CELLS = {
    "TemporalPathTransport": (
        "temporal_path_transport",
        "lower",
        pin("temporal_transport.temporal_path_transport.lower"),
        pin("temporal_transport.temporal_path_transport.lower#2"),
        pin("temporal_transport.temporal_path_transport.lower#3"),
        pin("temporal_transport.temporal_path_transport.lower#4"),
        None,
    ),
    "SampledTemporalPathTransport": (
        "sampled_temporal_path_transport",
        "lower_sampled",
        pin("temporal_transport.sampled_temporal_path_transport.lower_sampled"),
        pin("temporal_transport.sampled_temporal_path_transport.lower_sampled#2"),
        pin("temporal_transport.sampled_temporal_path_transport.lower_sampled#3"),
        pin("temporal_transport.sampled_temporal_path_transport.lower_sampled#4"),
        pin("temporal_transport.sampled_temporal_path_transport.lower_sampled#5"),
    ),
    "ContinuousChainTransport": (
        "continuous_chain_transport",
        "compile_continuous_chain_transport",
        pin("temporal_transport.continuous_chain_transport.compile_continuous_chain_transport"),
        pin("temporal_transport.continuous_chain_transport.compile_continuous_chain_transport#2"),
        pin("temporal_transport.continuous_chain_transport.compile_continuous_chain_transport#3"),
        pin("temporal_transport.continuous_chain_transport.compile_continuous_chain_transport#4"),
        pin("temporal_transport.continuous_chain_transport.compile_continuous_chain_transport#5"),
    ),
}
_RETAINED_HELPERS = {
    "lower": pin("temporal_transport.lower"),
    "lower_sampled": pin("temporal_transport.lower_sampled"),
    "compile_sampled_temporal_path_transport_as":
        pin("temporal_transport.compile_sampled_temporal_path_transport_as"),
    "matches_continuous_chain_archive":
        pin("temporal_transport.matches_continuous_chain_archive"),
    "continuous_chain_fingerprint":
        pin("temporal_transport.continuous_chain_fingerprint"),
    "continuous_chain_fingerprint_with_status":
        pin("temporal_transport.continuous_chain_fingerprint_with_status"),
}


def _fingerprint(body: str) -> str:
    return _digest(body)


@lru_cache(maxsize=4)
def _module(root, content):
    return _module_functions(root, _SOURCE, content)


def _body(methods, name):
    bodies = methods.get(name, ())
    return _compact(bodies[0]) if len(bodies) == 1 else ""


def _seals_owner(methods, syntax, cell, lower, evaluate, prepare, entry):
    owner = f"Compiled{cell}"
    if not re.search(
        rf"impl CompiledProgramHandle for {owner}\s*{{\s*"
        r"fn program\(&self\) -> &Arc<LoweredProgram>\s*\{\s*&self.lowered\s*\}\s*\}",
        syntax,
    ):
        return False
    if f"cell:ProgramCell::{cell}," not in _body(methods, lower):
        return False
    if _fingerprint(_body(methods, f"compile_{entry}")) != prepare:
        return False
    if _fingerprint(_body(methods, f"{owner}::evaluate")) != evaluate:
        return False
    calibration = ",self.unit_calibration()" if cell == "ContinuousChainTransport" else ""
    return _body(methods, f"{owner}::execute") == (
        "letscoped=ctx.enter_lowered_dispatch(self.lowered.identity());"
        "letpublication=gate_program(&scoped,self)"
        ".map_err(|refusal|TemporalPathTransportError::Invalid(refusal.message()))?;"
        f"publication.finish(self.evaluate(&scoped{calibration}))"
    )


def classify_temporal_transport(root, fn, definition, body: str) -> dict | None:
    if definition.source != _SOURCE:
        return None
    owner = (fn.impl_owner or "").rsplit("::", 1)[-1]
    for cell, (entry, lower, evaluate, prepare, export, consume, candidate) in _CELLS.items():
        if owner == f"Compiled{cell}":
            match = {
                "export": (export, "consumer", "Seals the verified result under its retained program"),
                "calibration_candidate": (candidate, "computed", "Publishes the completed typed candidate after every policy check"),
            }.get(fn.name)
        elif not owner:
            match = {
                f"compile_{entry}": (prepare, "prepared", "Checks and retains the exact temporal program before evaluation"),
                f"consume_{entry}": (consume, "consumer", "Verifies archived outputs against an externally retained identity without live publication"),
            }.get(fn.name)
        else:
            continue
        if not match:
            continue
        fingerprint, disposition, witness = match
        if fingerprint is None or _fingerprint(body) != fingerprint:
            return None
        content = (root / _SOURCE).read_text(encoding="utf-8")
        methods, syntax = _module(root, content)
        if not _seals_owner(methods, syntax, cell, lower, evaluate, prepare, entry):
            return None
        helpers = [lower] if lower in _RETAINED_HELPERS else []
        if cell == "SampledTemporalPathTransport":
            helpers.append("compile_sampled_temporal_path_transport_as")
        if cell == "ContinuousChainTransport":
            helpers.extend((
                "matches_continuous_chain_archive",
                "continuous_chain_fingerprint",
                "continuous_chain_fingerprint_with_status",
            ))
        if not all(_fingerprint(_body(methods, name)) == _RETAINED_HELPERS[name] for name in helpers):
            return None
        return dict(source=_SOURCE, disposition=disposition, witness=witness)
    return None
