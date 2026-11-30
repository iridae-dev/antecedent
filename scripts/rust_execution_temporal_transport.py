"""Verify checked preparation, publication and replay for temporal path transport."""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


from functools import lru_cache
from hashlib import sha256
import re

from rust_execution_kernel_artifacts import _compact
from rust_execution_kernel_preparation import _module_functions

_SOURCE = "crates/antecedent/src/analysis/temporal_path_transport.rs"
_CELLS = {
    "TemporalPathTransport": (
        "temporal_path_transport",
        "lower",
        "f7a870bfa5c27eada6522b2633b39e183c99a71fbf5a543ea1ef08e6615ac451",
        "d9c4dbf28ee57f284e38e1aaaf7164799537076cbe748c66c89378599e76e2bd",
        "bdbc444f8e3c76a8c63f2a5e02c2f227eca5b3eeb38c705a67543bf9e5f60352",
        "1bf0fc1b518f9e24f67e7be0b186d0f130e5448160a06c39cb3e3c99af4530d3",
        None,
    ),
    "SampledTemporalPathTransport": (
        "sampled_temporal_path_transport",
        "lower_sampled",
        "de0e8c3b9c82be22ceb46b0e967f2b60c08c8f4e4201c2de23749e3c7792311e",
        "afff7ccc3fa85fb1292c7f0ce9679866224ff776c9f72ff4eb50d771202e3304",
        "4ffd1ddcf1f466872e2679102f0dda66d5cab2051e2c4ad8c9f2b253c517e813",
        "f5fcb9b4b4d0739d5bea03ae1115c0358cee20d38e7e44e76f70121c27b77d99",
        "a98bc7e9a52257541e906d45a01939043a28a8dd1723cd3a5b2c6d22d5f9648e",
    ),
    "ContinuousChainTransport": (
        "continuous_chain_transport",
        "compile_continuous_chain_transport",
        "d1b58414ea256fb8239148bfc9f4a58f31e32214836b6549da52c6768761d552",
        "56c94488131b6c628f975a2ccb1483a032b1c8a51cb2bfdbd1750d69479e103b",
        "1950f50f67e8b5ce2b9c741b78dd222ca107dffcfe8e9c7fcc8473b9c361f9d5",
        "c79391f3bc9a7d85a02c842194c5d52db6abbfce0a9ad6e51ba093b539ea5480",
        "16286b1e6ef8ab5c8ef141b6a4da12b1e61ee4ba30dfd28e07aa6b850451a5dc",
    ),
}
_RETAINED_HELPERS = {
    "lower": "fac1786d1aac91bcaa9bda650b2783ffde948cb9cce049d68079a565fcb8f13a",
    "lower_sampled": "1055d3c4559845a6859c134da58ed3f652433357279b14724fbcb5f312ce9406",
    "compile_sampled_temporal_path_transport_as":
        "1132b9d3db2cfbfb7120eb0b64afe1211cc1d4b382c0808f5fd7775b1bb75b67",
    "matches_continuous_chain_archive":
        "64b22befb70b83db26ad0f519c6a3576c1ad6d308f5c9cd0c63b3979c213965e",
    "continuous_chain_fingerprint":
        "e51e82b51d3eb7b53c6bd5540194f968364d513b3ca9c23f6cf5b80a3ce8d138",
    "continuous_chain_fingerprint_with_status":
        "1a138ced383c7cae9d1d25c9aff3d1b515de8227c5c53dc2c066765c3f6bf1ca",
}


def _fingerprint(body: str) -> str:
    return sha256(_compact(body).encode()).hexdigest()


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
