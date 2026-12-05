"""Source proofs for the common whole-chain bootstrap artifact boundary."""
from __future__ import annotations

import re
from functools import lru_cache

from rust_execution_kernel_artifacts import _compact, _local_function

_SOURCE = "crates/antecedent/src/analysis/sampling_assumption_union.rs"
_FAMILY = r"(?:[A-Z][a-zA-Z]*)?SamplingAssumptionUnion"


@lru_cache(maxsize=4)
def _bound_recompute(root, source_digest: str | None) -> bool:
    # The checked archive computation can only return the historical view.
    return _local_function(root, _SOURCE, "recompute_union") == (
        "compute(plan,ctx,crate::support::NOT_MEASURED)"
    )


def classify_sampling(root, fn, definition, body: str) -> dict | None:
    if definition.source != _SOURCE or not _bound_recompute(root, definition.source_sha256):
        return None
    from rust_execution_audit import _closed_call, _top_level_semicolons

    if _top_level_semicolons(body) is None or re.search(r"\breturn\b(?!\s+Err\s*\()", body):
        return None
    text = _compact(body)
    if re.fullmatch(r"compile_(?:[a-z]+_)*sampling_assumption_union", fn.name):
        # The prepared handle and ProgramCell must name the same resampling
        # family. The successful value retains the lowered program unchanged.
        constructor = re.search(rf"Ok\(Compiled(?P<family>{_FAMILY})\{{", text)
        if constructor:
            family = constructor["family"]
            tail = text[constructor.start():]
            if (
                fn.ret.startswith(f"core::result::Result<antecedent::analysis::sampling_assumption_union::Compiled{family},")
                and text.count("Ok(Compiled") == 1
                and _closed_call(tail, "Ok")
                and re.search(r"(?:,|\{)lowered,?\}\)$", tail)
                and re.search(
                    rf"letlowered=Arc::new\(StandaloneCompositionLoweredParts\{{cell:"
                    rf"ProgramCell::{family},[^;]+\}}\.finish\(\),?\);",
                    text,
                )
                and "compile_propagation_chain(" in text
                and not re.search(r"\.(?:execute(?:_\w+)?|estimate(?:_\w+)?|finish_publication)\(", text)
                and len(re.findall(r"\blet\s+(?:mut\s+)?lowered\b", body)) == 1
            ):
                return dict(source=_SOURCE, disposition="prepared",
                            witness=f"Retains the compiled propagation plans and {family} ProgramCell")
    elif re.fullmatch(r"consume_(?:[a-z]+_)*sampling_assumption_union", fn.name):
        reconstruct = re.search(
            rf"letplan=compile_{fn.name.removeprefix('consume_')}\(wire\.request,ctx\)\?;"
            r"ifplan.lowered\(\).identity\(\)!=expected_program\{returnErr\([^;]+;\}"
            rf"let(?P<result>\w+)=recompute_union\(&plan,ctx,Compiled{_FAMILY}::compute\)\?;"
            r"if!matches_archive_fingerprint\(&(?P=result),wire.result_fingerprint\)\{returnErr\([^;]+;\}"
            r"Ok\((?P=result)\)$",
            text,
        )
        if reconstruct and "wire.program_identity!=*expected_program.as_bytes()" in text[:reconstruct.start()]:
            return dict(source=_SOURCE, disposition="consumer",
                        witness="Replays privately and compares retained program identity and result digest")
    elif fn.name == "export":
        recompute = r"recompute_union\(self,ctx,Self::compute\)\?"
        compare = (
            rf"(?:letlive={recompute};iffingerprint\(result\)!=fingerprint\(&live\)"
            rf"|iffingerprint\(&{recompute}\)!=fingerprint\(result\))"
            r"\{returnErr\([^;]+;\}"
        )
        if (
            re.fullmatch(rf"antecedent::analysis::sampling_assumption_union::Compiled{_FAMILY}", fn.impl_owner or "")
            and re.match(r"drop\(gate_program\(ctx,self\)\.map_err\(support_refusal\)\?\);"
                         + compare + r"letbytes=antecedent_io::to_cbor\(&\w+Wire\{", text)
            and "program_identity:*self.lowered.identity().as_bytes()" in text
            and re.search(r"result_fingerprint:fingerprint\((?:&live|result)\)", text)
            and text.endswith("Ok(bytes)")
            and ".execute(" not in text
        ):
            return dict(source=_SOURCE, disposition="consumer",
                        witness="Seals the identity and digest of a privately checked result")
    return None
