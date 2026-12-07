"""Recognize prepared handles, replay receipts and publication in composition."""
from __future__ import annotations

import re
from hashlib import sha256

_ANALYSIS = "crates/antecedent/src/analysis/"
_BUNDLE_SOURCE = {
    "composition.rs",
    "composition_cohort_decision.rs",
    "composition_decision_terminal.rs",
    "composition_ledger_decision.rs",
    "composition_sequential_bundle.rs",
}

# These reviewed execute bodies return identities after verifying retained terminals.
# Pin the bodies so a changed success branch or missing verification reopens review.
_REPLAY = {
    "CompiledAffineDecisionBundleRecomputation": (
        "78aeb6c51ecc22f82176195279530b9f0ea940a87113d97e156da5f26f3b9ae7",
        "Checks the retained terminal fingerprint under the affine decision source authority",
    ),
    "CompiledBridgeBundleRecomputation": (
        "f98a782a2a05572405cd33eb5d2d12de8aae609fb4b76bd7124311c52105ff14",
        "Compares the replayed bridge claim and artifact identities",
    ),
    "CompiledChainBundleRecomputation": (
        "38b4adeb5822c3b05694b06ea550b9de4e9ebb7a2877b67722d7caf6ffcdc3dc",
        "Checks every dependency and compares the complete retained chain",
    ),
    "CompiledCyclicPosteriorBundleRecomputation": (
        "4b0097836c906cb09850dec31a5115b63ba0602e219d2df5094e38b44b3f12ff",
        "Compares the refitted producer chain to the bundle's retained terminal",
    ),
    "CompiledCyclicPosteriorNodeBundle": (
        "846d440eceff3c750442654cf623a442a5f9b061f1c8f7735436d96fa6f7173a",
        "Checks the replayed posterior fit and terminal chain against the archived nodes",
    ),
    "CompiledDecisionBundleRecomputation": (
        "7d1fa129784aad65e30a44d2a931fb286090eb54bd73b17288e88e792f316f6b",
        "Checks the retained decision fingerprint against recomputed scoring",
    ),
    "CompiledGraphImputationTransportNodeBundle": (
        "e7c5fc5bb7c4b0d7a6709b2e9cd3619811f782fcc1655274a869ffc52e7cffd8",
        "Checks the refitted graph transport source against the archived chain terminal",
    ),
    "CompiledJointTransportEffectNodeBundle": (
        "14a5328dbab28101299e6112ba08bfa78f412a0a5d40072647c70e043c027213",
        "Checks the refitted joint transport source against the archived chain terminal",
    ),
    "CompiledPredictiveFitDecisionBundle": (
        "47fe54d1ad490b8f0b891425791b8dd67cc88daa6ab9b26f8d8f17d649509f8d",
        "Checks the predictive chain and decision fingerprints against the fitted and terminal nodes",
    ),
    "CompiledSequentialReliabilityBundle": (
        "2df7cf9050f7f38a2a78d6036b5c64cf61b38f1a27a2990e1c458c7e3253718c",
        "Checks the reassessed draw and reliability-report identities against all archived declarations",
    ),
    "CompiledTrialIpwNodeBundle": (
        "2c5be39434dd897558b3b8272fe765a3f9b7d3cf877fa3a6d253b31478ee6f77",
        "Checks the refitted trial source against the archived chain terminal",
    ),
}


def _compact(body: str) -> str:
    return re.sub(r"\s+", "", body)


def _tail(body: str, start: str) -> str:
    from rust_execution_audit import _closed_call, _top_level_semicolons

    position = body.rfind(start + "(")
    if (position < 0 or body[:position] and not body[:position].endswith((";", "}"))
            or _top_level_semicolons(body[:position]) is None):
        return ""
    tail = body[position:]
    return tail if _closed_call(tail, start) else ""


def _bundle_replay(root, definition, name: str, owner: str, body: str) -> tuple[str, str] | None:
    from _rust_source import lex
    from rust_execution_audit import _closed_call

    if name == "execute" and owner in _REPLAY:
        digest, witness = _REPLAY[owner]
        raw = lex(definition.text(root))
        checked = raw.kept[raw.kept_skeleton.index("{") + 1:raw.kept_skeleton.rindex("}")]
        if sha256(checked.encode()).hexdigest() == digest:
            return "consumer", witness
    if (
        name in {'export', 'export_portable'} and owner in _REPLAY
        and body.startswith('ifself.execute(ctx)?!=*receipt{returnErr(') and 'antecedent_io::to_cbor(' in body and ('receipt:receipt.clone()' in body) and (_tail(body, 'Ok') == 'Ok(bytes)')
    ):
        return "consumer", "Verifies the caller's retained receipt before encoding it"
    if (name == "consume" and owner == "CompiledChainBundleRecomputation") or name.startswith("consume_portable_"):
        if (_tail(body, "Ok") in {"Ok(live)", "Ok(receipt)"}
                and "expected_program" in body and ".execute(ctx)?;" in body
                and any(check in body for check in (
                    "ifwire.receipt!=live{returnErr(",
                    "iflive!=wire.receipt{returnErr(",
                    "ifreceipt!=wire.receipt{returnErr(",
                ))):
            return "consumer", "Checks the independent program identity and the complete replayed receipt"
        for call in ("consume_portable_affine_decision_bundle", "consume_portable_decision_bundle"):
            if _tail(body, call):
                return "forwarded", f"Returns the result of {call} directly"
    if name.endswith("_bundle_consumer") and _closed_call(body, "gated_native_fit_consumer"):
        return "prepared", "Constructs a registry of bundle verifiers"
    if name.startswith("compile_"):
        if _closed_call(body, "compile_predictive_fit_decision_bundle"):
            return "forwarded", "Returns the checked predictive bundle compiler handle"
        if (_tail(body, "Ok").startswith("Ok(Compiled") and ".finish()" in body
                and re.search(r"[,\{]lowered,?\}\)$", body)):
            return "prepared", "Returns the checked bundle and the retained lowered program"
    if owner == "BundleBuilder" and name.startswith("add_"):
        for call in ("self.add_predictive_fit", "self.add_sequential_node"):
            if _tail(body, call):
                return "forwarded", f"Stages the node through {call}"
        if (re.search(r"letinspected=\w+Verifier\{ctx:ctx\.clone\(\)\}\.verify\(", body)
                and re.search(
                    r"self\.nodes\.push\(BundleNode::embedded\(\w+,NodeKind::\w+,"
                    r"&inspected\.identity,bytes,?\)\);Ok\(\(\)\)$",
                    body,
                )):
            return "consumer", "Verifies the retained artifact before storing its validated identity"
    if name == "select_ledger_pooled_result" and body.endswith(
        "LedgerPoolSelection::select(&ledger,result,quantity).map_err(node_error)"
    ) and "consume_ledger_for_bundle(ledger_bytes,Some(expected_ledger),ctx)" in body:
        return "consumer", "Consumes the scoped ledger, then selects its retained result"
    return None


def _horizon_publication(name: str, raw: str, original: str, body: str) -> tuple[str, str] | None:
    from rust_execution_audit import _top_level_semicolons

    terminal = "crate::analysis::supplied_terminal::"
    cells = {
        "compose_horizons": ("JointLawLinearSpread", "letpublication=" + terminal + "enter_family_unscoped(", ""),
        "compose_horizons_with": (
            "HorizonCompositionFunctional", "let(_scoped,publication)=" + terminal + "enter_family(", "ctx,",
        ),
    }
    if name not in cells:
        return None
    cell, opening, context = cells[name]
    pattern = (
        re.escape(opening)
        + re.escape(context) + r"crate::planner::lowered::ProgramCell::" + re.escape(cell)
        + r',"",' + re.escape(terminal) + r'rendered_question\("",&\[[^\]]*\],?\),\)'
        + r"\.map_err\(publication_refusal\)\?;"
    )
    match = re.match(pattern, body)
    if (not match or "publication" in body[match.end():body.rfind("publication.finish")]):
        return None
    if not _compact(raw).split("{", 1)[-1].startswith(
        opening + context
        + f'crate::planner::lowered::ProgramCell::{cell},"antecedent.horizon_composition.{name}",'
    ):
        return None
    tail = _tail(body, "publication.finish")
    if name == "compose_horizons" and tail == "publication.finish(compose_linear_horizons(draws,coefficients,operation))":
        return "computed", "The linear spread owner publishes the complete composed horizons"
    if (name == "compose_horizons_with" and tail.startswith("publication.finish(Ok(ComposedHorizons{")
            and "letcomposed=aligned_map_draws(" in body
            and _top_level_semicolons(original) is not None):
        return "computed", "The aligned functional spread owner publishes the complete mapped horizons"
    return None


def _joint_law(root, fn, definition, body: str) -> tuple[str, str] | None:
    from gate_support import _literal_publication_match
    from test_evidence import _match_bracket, mask_rust

    if fn.name == "propagate":
        raw = mask_rust(definition.text(root))
        match = re.search(r"\blet\s+publication\s*=\s*match\s+&numbers\s*(\{)", raw.skeleton)
        if not match:
            return None
        opening = match.start(1)
        closing = _match_bracket(raw.skeleton, opening)
        units = _literal_publication_match(
            raw.code[opening + 1:closing], raw.skeleton[opening + 1:closing],
        )
        if (units and _compact(raw.skeleton[closing + 1:]) ==
                ".map_err(|refusal|Refusal::one(publication_refusal(refusal)))?;"
                "letartifact=JointLawPropagationArtifactWire::seal(declared,numbers,ctx)?;"
                "publication.finish(Ok(PropagationClaim{declared:declared.clone(),artifact}))}"):
            return "computed", f"Publishes the newly sealed joint-law claim under one of {len(units)} typed owners"
    if fn.name.startswith("propagate_"):
        for call in ("propagate", "linear_moments_reading"):
            if _tail(body, call):
                return "forwarded", f"Returns the whole live claim through {call}"
    if fn.name == "consume_joint_law_propagation_artifact" and body == (
        "letwire=JointLawPropagationArtifactWire::decode(bytes)?;"
        "wire.consume(expected_identity,ctx).map_err(Refusal::from)"
    ):
        return "consumer", "Decodes and verifies the retained joint-law artifact"
    return None


def _mechanism(root, fn, definition, body: str) -> tuple[str, str] | None:
    from test_evidence import rust_items

    prefix = "antecedent.mechanism_composition.PreparedMechanismComposition."
    if fn.name in {
        "intervention_law", "mean_contrast", "mean_contrast_uncertainty", "interval",
        "sample", "finite_law", "export",
    } and _tail(body, "publish_mechanism"):
        method_text = definition.text(root)
        mask, items = rust_items(root / definition.source)
        helpers = [mask.code[slice(*item.body)] for item in items
                   if item.kind == "fn" and item.name == "publish_mechanism"]
        inner = [mask.code[slice(*item.body)] for item in items
                 if item.kind == "fn" and item.name == "publish_mechanism_in"]
        if (f'"{prefix}{fn.name}"' in method_text and len(helpers) == 1 and len(inner) == 1
                and _compact(helpers[0]) == (
                    "{publish_mechanism_in(ctx,crate::planner::lowered::ProgramCell::"
                    "MechanismCompositionAcyclicJointModel,entry,compute,)}"
                )
                and "Some(ctx)=>crate::analysis::supplied_terminal::enter_family(ctx,cell,entry,question)"
                in _compact(inner[0])
                and "None=>crate::analysis::supplied_terminal::enter_family_unscoped(cell,entry,question)"
                in _compact(inner[0])
                and _tail(_compact(inner[0])[1:-1], "publication.finish")
                == "publication.finish(compute())"):
            return "computed", "The mechanism owner publishes the complete computed query result"
    if (fn.name == "consume_mechanism_composition_artifact"
            and "wire.consume(expected_premises_digest,ctx)" in body
            and _tail(body, "Ok").startswith("Ok(ConsumedComposition{")):
        return "consumer", "Checks the premise digest and replay before returning the archived result"
    if (fn.name == "mechanism_composition" and "let(plan,spec,executable)=build(&request)?;" in body
            and _tail(body, "Ok")
            == "Ok(PreparedMechanismComposition{request,plan,spec,executable,lineage_binding:None})"):
        return "prepared", "Builds a checked mechanism model for subsequent queries"
    if (fn.name == "refresh_mechanisms"
            and body == "self.refit_mechanisms(refits,dependence,ctx).map(|(composition,_)|composition)"):
        return "prepared", "Rebuilds the checked mechanism model from the caller's refits"
    return None


def _revision(definition, fn, body: str) -> tuple[str, str] | None:
    """A revision entry is owned by its family publication or by the artifact replay."""
    owner = (definition.impl_owner or "").rsplit("::", 1)[-1]
    tail = _tail(body, "publish_revision")
    if (owner and tail and body.endswith(tail)
            and f'"antecedent.mechanism_revision.{owner}.{fn.name}"' in tail.replace(" ", "")):
        return "computed", "The revision owner publishes the complete computed result"
    if (fn.name == "consume_mechanism_revision_artifact"
            and "wire.consume(expected_premises_digest,ctx)" in body
            and "MechanismRevisionArtifactWire::decode(bytes)" in body):
        return "consumer", "Checks the premise digest and replays the stack or pooling before returning it"
    return None


def classify_composition(root, fn, definition, original: str) -> dict | None:
    """Classify only a unique compiler definition with the reviewed return shape."""
    source = definition.source.removeprefix(_ANALYSIS)
    if source == definition.source:
        return None
    body = _compact(original)
    if re.search(r"\breturn\b(?!\s+Err\s*\()", original):
        return None
    owner = (definition.impl_owner or "").rsplit("::", 1)[-1]
    reading = None
    if source in _BUNDLE_SOURCE:
        reading = _bundle_replay(root, definition, fn.name, owner, body)
    elif source == "horizon_composition.rs":
        reading = _horizon_publication(fn.name, definition.text(root), original, body)
    elif source == "joint_law_propagation.rs":
        reading = _joint_law(root, fn, definition, body)
    elif source == "mechanism_composition.rs":
        reading = _mechanism(root, fn, definition, body)
    elif source in ("mechanism_revision.rs", "mechanism_revision/voi.rs"):
        reading = _revision(definition, fn, body)
    elif source == "recalc_composite.rs" and owner == "CompositeSession":
        if (fn.name == "execute" and body.startswith(
                "letpublication=super::recalc_receipt::begin_recalc_publication("
        ) and _tail(body, "publication.finish").startswith("publication.finish(Ok(CompositeOutcome{")):
            reading = "computed", "Recalculation's owner publishes the committed composite outcome"
        elif (fn.name == "from_native" and "native.result().is_none()" in body
              and _tail(body, "Ok").startswith("Ok(Self{native,previous:request.identities(),")):
            reading = "prepared", "Checks the retained native result before initializing the session"
    elif source == "composition_integrated_schedule.rs":
        if (fn.name == "compile_integrated_schedule_decision"
                and "CompiledScheduleEvidence::compile(" in body
                and _tail(body, "Ok").startswith("Ok(CompiledIntegratedScheduleDecision{children,lowered")):
            reading = "prepared", "Lowers the three declared evidence inputs without fitting them"
        elif (fn.name == "compile_schedule_decision_bundle"
              and body == "compile_integrated_schedule_decision(source,target,declaration,ctx)?.execute(ctx)"):
            reading = "forwarded", "Returns the integrated schedule publisher's complete result"
        elif (fn.name == "consume_schedule_decision_bundle_with_context"
              and "ifidentity!=inputs.program_identity{returnErr(" in body
              and "let_admitted=gate_program(&scoped,&compiled)" in body
              and _tail(body, "consume_program_schedule_bundle")
              == "consume_program_schedule_bundle(bytes,expected_identity,identity,&scoped)"):
            reading = "consumer", "Checks the recompiled program identity and consumes the sealed schedule"
    if (
        source == 'flagship_mixed.rs' and fn.name == 'replay_decision'
        and 'letconsumed=consume_joint_law_propagation_artifact(payload,expected,ctx)?;' in body and _tail(body, 'Ok').startswith('Ok((consumed.value(')
    ):
        reading = "consumer", "Returns retained moment fields from the verified joint-law payload"
    if reading:
        disposition, witness = reading
        return dict(disposition=disposition, source=definition.source, witness=witness)
    return None
