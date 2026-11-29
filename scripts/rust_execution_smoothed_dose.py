"""Prove smoothed-dose preparation, publication and historical replay."""

from rust_execution_shared_publishers import (
    _UNIT_BEGIN,
    _UNIT_FINISH,
    _digest,
    _entry_contents,
    _has_binding,
    _item_contents,
)
from rust_execution_transport_preparations import _entry, _local, _normalize, _ordered, _safe

_SOURCE = "crates/antecedent/src/analysis/smoothed_dose.rs"
_LEARNERS = "crates/antecedent/src/analysis/compiled_smoothed_dose_learners.rs"
_ESTIMATE = "crates/antecedent-estimate/src/smoothed_dose.rs"
_POINT = "crates/antecedent-io/src/smoothed_dose_artifact.rs"
_POSTERIOR = "crates/antecedent-io/src/smoothed_dose_posterior_artifact.rs"
_SUPPORT = "crates/antecedent/src/support/unit.rs"
_OWNER = "antecedent::PreparedSmoothedDose"

_RETURNED = (_SUPPORT, "UnitPublication", "returned",
             "2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21")
_INTERVAL_RETURNED = (_SUPPORT, "UnitPublication", "returned_interval",
                      "ec4296cbb05443a4b6096888d5f7efe220b7f03def0ad9126cd0c1a6a46bd9ed")
_POINT_KERNEL = (_ESTIMATE, None, "estimate_smoothed_dose",
                 "72b331442c15b7493c1216bc547d8f72d21dacd93c685383c76de755ec68bcc9")
_DOSE_GATE = (_SOURCE, "PreparedSmoothedDose", "publish_dose",
              "291cca709b614914d9a119f0bea3a27145ae49ee900e0b518a9198f8911d5764")
_POSTERIOR_CHAIN = (
    _INTERVAL_RETURNED,
    (_SOURCE, "PreparedSmoothedDose", "publish_posterior",
     "5bb420e4771936d3795ef581b08066237e2992d981b7a292b0588a58dfe1b074"),
    (_POSTERIOR, "SmoothedDosePosteriorArtifactWire", "checked",
     "afc5a22e24b6066c91c9f88d618ed562661c420afb4fab78905839ba0f06093b"),
    (_POSTERIOR, "SmoothedDosePosteriorArtifactWire", "checked_with_context",
     "b64ac73e91e9ae856750ec4ff942ad3eb90aaa18bda3e8faa0ef7a77e9bfda00"),
    (_POSTERIOR, "SmoothedDosePosteriorArtifactWire", "build",
     "1cc48dce3351dc1fb72a279f586cf88a10dd8a41c5b7fe232df2c4389c009f0e"),
    (_POSTERIOR, None, "evaluate",
     "e2714494034a262924710bf4923aa5d9173067049bdcbbfae8dc2af153845a08"),
    (_POSTERIOR, None, "render",
     "ce07af08b1bc001af56caef326c2c1ff4833eff0e60b433aafab1cb6539d36af"),
)
_PUBLICATIONS = {
    "estimate": (
        "0dff690681f8602a50619635b353d845b279033310b01027fdfdc0f95557433a",
        "DOSE_RESPONSE_UNIT",
        (
            _DOSE_GATE, _UNIT_FINISH, _INTERVAL_RETURNED, _POINT_KERNEL,
            (_SOURCE, "PreparedSmoothedDose", "estimate_point",
             "485577eea266e9ede3e12c95c3fe609dc1ee2a7112a65333cca8c7e99382b8be"),
            (_POINT, "SmoothedDoseArtifactWire", "checked",
             "ace3b292129d2ddce6fd7a75dd8554588175381d2202d04c08fe4e4006e85fbb"),
        ),
        "Gates the dose-response unit and publishes the checked point artifact",
    ),
    "interval": (
        "dad6432b9bf194b8e5d16eae50695aac8033afd7116ee6da247fe78dd1810c08",
        "DOSE_RESPONSE_UNIT",
        (
            _DOSE_GATE, _UNIT_FINISH, _INTERVAL_RETURNED, _POINT_KERNEL,
            (_SOURCE, "PreparedSmoothedDose", "estimate_interval",
             "fabfd0cd4d9fee541e880a6cacac2e6bc9f89a5f6d52b782cacf93499d24cb9a"),
            (_ESTIMATE, None, "smoothed_dose_interval_internal",
             "cb49727cf496ad4664df2911496b7f536bb192e5f3e647e35ec4c50893d7bca8"),
            (_SOURCE, None, "smoothed_dose_interval_slot",
             "c286f0c48b129dc009066b875bcf7ddaa7a27281247133bcdc820b8f51534d72"),
        ),
        "Gates the dose-response unit and records the interval actually reported",
    ),
    "posterior_with_context": (
        "39256a6e9ab5e7812c692a390e47added609e9e9387707f1114a149a691c89cc",
        "DOSE_OUTCOME_POSTERIOR_UNIT",
        _POSTERIOR_CHAIN,
        "Gates the model-based outcome posterior and publishes its checked joint draw quantiles",
    ),
    "posterior": (
        "c1253d77c9b1fc443be964f2ba4a24bead40f485214e0ceff24bb0a4044bf1ca",
        "DOSE_OUTCOME_POSTERIOR_UNIT",
        _POSTERIOR_CHAIN,
        "Gates and publishes the same checked outcome posterior under the native workspace cap",
    ),
}


def _publication(root, definition, name):
    fingerprint, constant, helpers, witness = _PUBLICATIONS[name]
    unit = ("transport.smoothed_dose_response" if constant == "DOSE_RESPONSE_UNIT"
            else "transport.smoothed_dose_response.outcome_posterior")
    binding = f'const {constant}: UnitId = UnitId::new("{unit}");'
    if (
        _digest(_entry_contents(definition, root)) == fingerprint
        and _has_binding(root, _SOURCE, binding)
        and _has_binding(root, _SOURCE, "use crate::support::unit::{SupportKey, UnitId, UnitRef, begin_publication};")
        and all(_digest(_item_contents(root, source, owner, method)) == expected
                for source, owner, method, expected in (_UNIT_BEGIN, _RETURNED, *helpers))
    ):
        return dict(disposition="computed", source=_SOURCE, witness=witness)
    return None

_PREPARATIONS = {
    ("antecedent::StudyBuilder", "smoothed_dose_transport"): (
        "antecedent_estimate::refuse_cancelled(ctx,\"\").map_err(estimate_err)?;",
        "query.validate().map_err(err)?;",
        "if!variable_names.is_empty()&&variable_names.len()!=diagram.causal_graph().nodes().len()",
        "letidentification=TransportIdentifier::new().identify_with_context(&diagram,&query.transport_query(),ctx)?;",
        "let(input,zero_weight_rows)=input.without_zero_weight_rows().map_err(estimate_err)?;",
        "antecedent_estimate::validate_smoothed_dose(&identification,&query,&input,&options).map_err(estimate_err)?;",
        "Ok(PreparedSmoothedDose{diagram,query,identification,input:std::sync::Arc::new(input),options,"
        "variable_names,seed:ctx.rng.master_seed(),zero_weight_rows})",
    ),
    ("antecedent::PreparedSmoothedDose", "refresh"): (
        "antecedent_estimate::refuse_cancelled(ctx,\"\").map_err(estimate_err)?;",
        "ifinput.features!=self.input.features||input.sampling!=self.input.sampling",
        "let(input,zero_weight_rows)=input.without_zero_weight_rows().map_err(estimate_err)?;",
        "antecedent_estimate::validate_smoothed_dose(&self.identification,&self.query,&input,&self.options)"
        ".map_err(estimate_err)?;",
        "Ok(Self{input:std::sync::Arc::new(input),zero_weight_rows,..self.clone()})",
    ),
    ("antecedent::PreparedSmoothedDose", "with_seed"): (
        "antecedent_estimate::refuse_cancelled(ctx,\"\").map_err(estimate_err)?;",
        "letbytes=antecedent_estimate::smoothed_dose::smoothed_dose_workspace_bytes("
        "self.query.grid.len(),&self.input,&self.options,ctx,true);",
        "letcap=antecedent_estimate::smoothed_dose::smoothed_dose_memory_cap(ctx);",
        "ifbytes.is_none_or(|bytes|bytes>cap){returnErr(IoError::Refused{",
        "letmutbranch=self.clone();branch.seed=seed;Ok(branch)",
    ),
}
_PREPARATION_CALLS = """
    .identify_with_context .into .len .map_err .nodes .self.clone Err Ok TransportIdentifier::new
    antecedent_estimate::refuse_cancelled antecedent_estimate::validate_smoothed_dose
    antecedent_estimate::smoothed_dose::smoothed_dose_memory_cap
    antecedent_estimate::smoothed_dose::smoothed_dose_workspace_bytes
    bytes.is_none_or ctx.rng.master_seed diagram.causal_graph err input.without_zero_weight_rows
    query.transport_query query.validate self.clone self.query.grid.len std::sync::Arc::new
    variable_names.is_empty variable_names.len
"""


def _validation(root) -> bool:
    body = _local(root, _ESTIMATE, "validate_smoothed_dose")
    return (
        body.count("continue;") == 1
        and _safe(body.replace("continue;", "", 1), """
            .any .collect .is_finite .iter .map Err EstimationError::data_msg Ok TransportFormula::Direct
            actual.len actual.sort_unstable check_bounds check_declared_rows check_grid_windows check_learners
            col.iter col.len density.is_finite dose.is_finite expected.sort_unstable input.covariates.iter
            input.covariates.len input.dose.len input.dose_density.len input.features.clone input.outcome.len
            input.source.len k.is_finite local_support options.basis.knots.iter options.coverage_level.is_finite
            options.min_dose_density.is_finite options.min_local_ess.is_finite
            options.quadrature_tolerance.is_finite over.iter parse_dose_density_provenance query.grid.iter
            query.validate refuse rows.len strata support_refusal v.is_finite v.raw
        """, {"format", "antecedent_core::reason_code"})
        and _ordered(body, "query.validate()?;", "parse_dose_density_provenance(&query.density_provenance)?;",
                     "check_bounds(options)?;", "check_learners(options)?;", "matchid{",
                     "ifexpected!=actual", "check_declared_rows(input,options)?;",
                     "foriin0..n{if!input.source[i]{continue;}",
                     "check_grid_windows(query)?;",
                     "for&ainquery.grid.iter(){letsupport=local_support(query,input,a);",
                     "ifsupport.effective_sample_size<options.min_local_ess",
                     "ifsupport.distinct_doses<options.min_distinct_doses",
                     "Ok(())")
    )


def _learner_preparation(root, body: str) -> bool:
    lower = _local(root, _LEARNERS, "lower")
    return (
        _normalize(body) ==
        "request.learners.admit_portable()?;request.query.validate()?;"
        "letidentification=TransportIdentifier::new().identify_with_context("
        "&request.diagram,&request.query.transport_query(),ctx)?;"
        "antecedent_estimate::validate_smoothed_dose("
        "&identification,&request.query,&request.input,&request.options)?;"
        "letlowered=lower(&request,&identification)?;Ok(CompiledSmoothedDoseLearners{request,identification,lowered})"
        and _validation(root)
        and _entry(lower, (
            "letidentification=transport_identification_to_wire(identification);",
            "question_digest(&request.diagram,&request.query,&request.options,&identification,"
            "request.learners.identity())",
            "letsource=source_digest(&request.input);",
            "PointProgram{cell:ProgramCell::SmoothedDoseLearnerTransport,",
            "question,source,source_role:EvidenceRole::Trial,evaluator:EVALUATOR,",
            "claim:ClaimKind::Response}.lower()",
        ), """
            .lower .saturating_mul Arc::from Some encoded question_digest request.input.covariates.len
            request.input.source.len request.learners.identity rows.saturating_mul source_digest
            transport_identification_to_wire
        """, {"vec"})
    )


def _point_consumer(root) -> bool:
    consume = _local(root, _POINT, "consume")
    verify = _local(root, _POINT, "verify")
    check_shape = _local(root, _POINT, "check_shape")
    return (
        _normalize(consume) ==
        "letreparse_cap=limits.max_memory_bytes.min(smoothed_dose_memory_cap(ctx));"
        "letwire=Self::decode_with_model_refusal(bytes,reparse_cap)?;"
        "letidentification=wire.verify(limits,ctx)?;Ok(ConsumedSmoothedDose{wire,identification})"
        and "r.grid.len()!=self.query.grid.len()" in _normalize(check_shape)
        and _entry(verify, (
            "ifself.version!=SMOOTHED_DOSE_ARTIFACT_VERSION",
            "self.check_shape(&limits)?;",
            "self.replay_workspace_bytes(ctx).is_none_or(|bytes|bytes>cap)",
            "crate::require_digest(&self.premises_digest,self.expected_premises_digest(),",
            "crate::require_digest(&self.data_digest,self.expected_data_digest(),",
            "crate::require_digest(&self.evidence_digest,self.expected_evidence_digest(),",
            "matchCertificateRecord::from_identification(&id){Ok(record)ifrecord==self.certificate=>{}",
            "r.folds.assignment!=smoothed_dose_fold_assignment(&self.input,self.options.folds)",
            "self.check_provenance()?;",
            "replay_ctx.cancellation=ctx.cancellation.clone();",
            "letreplay=evaluate_smoothed_dose_models(&query,&self.input,&self.options,"
            "&r.folds.assignment,&r.models,&replay_ctx).map_err(replay_refusal)?;",
            "for(stored,replayed)inr.grid.iter().zip(&replay.grid){",
            "ifstored.dose.to_bits()!=replayed.dose.to_bits()"
            "||stored.estimate.to_bits()!=replayed.estimate.to_bits()"
            "||stored.plug_in.to_bits()!=replayed.plug_in.to_bits()"
            "||stored.augmentation.to_bits()!=replayed.augmentation.to_bits()"
            "||stored.row_scores!=replayed.row_scores||!stored.estimate.is_finite()"
            "{returnErr(Refusal::PointMismatch.into());}",
            "ifstored.quadrature!=replayed.quadrature{returnErr(Refusal::QuadratureMismatch.into());}",
            "ifstored.smoothing_bias!=replayed.smoothing_bias{returnErr(Refusal::SmoothingBiasMismatch.into());}",
            "ifstored.support!=replayed.support||stored.influence_se_diagnostic.to_bits()"
            "!=replayed.influence_se_diagnostic.to_bits(){returnErr(Refusal::SupportMismatch.into());}",
            "ifreplay.diagnostics!=r.diagnostics{returnErr(Refusal::DiagnosticsMismatch.into());}",
            "ifreplay.overlap!=r.overlap{returnErr(Refusal::OverlapMismatch.into());}",
            "ifr.uncertainty!=SmoothedDoseUncertainty::for_request(self.options.bootstrap)"
            '{returnErr(Refusal::UncertaintyMismatch("").into());}',
            "Ok(id)",
        ), """
            .identify .into .is_none_or .map .map_err .min .zip CertificateRecord::from_identification Err
            ExecutionContext::production_default Ok Refusal::DataIdentityMismatch.into
            Refusal::DiagnosticsMismatch.into Refusal::EvidenceMismatch.into Refusal::FoldMismatch.into
            Refusal::InvalidRequest Refusal::LimitsExceeded Refusal::OverlapMismatch.into Refusal::PointMismatch.into
            Refusal::PremisesMismatch.into Refusal::ProofMismatch Refusal::QuadratureMismatch.into
            Refusal::SmoothingBiasMismatch.into Refusal::SupportMismatch.into Refusal::UncertaintyMismatch
            SmoothedDoseUncertainty::for_request TransportIdentifier::new VariableId::from_raw admg_from_wire
            antecedent_graph::SelectionDiagram::try_new crate::require_digest ctx.cancellation.clone
            ctx.memory_limit_bytes e.to_string evaluate_smoothed_dose_models query.transport_query query.validate
            r.grid.iter replay_ctx.set_memory_limit replayed.augmentation.to_bits replayed.dose.to_bits
            replayed.estimate.to_bits replayed.influence_se_diagnostic.to_bits replayed.plug_in.to_bits
            self.check_provenance self.check_shape self.expected_data_digest self.expected_evidence_digest
            self.expected_premises_digest self.query.to_query self.replay_workspace_bytes self.selections.iter
            smoothed_dose_fold_assignment smoothed_dose_fold_scheme smoothed_dose_memory_cap
            stored.augmentation.to_bits stored.dose.to_bits stored.estimate.is_finite stored.estimate.to_bits
            stored.influence_se_diagnostic.to_bits stored.plug_in.to_bits validate_smoothed_dose
        """)
    )


def _posterior_consumer(root) -> bool:
    consume = _local(root, _POSTERIOR, "consume")
    replay = _local(root, _POSTERIOR, "replay")
    evaluate = _local(root, _POSTERIOR, "evaluate")
    return (
        _normalize(_local(root, _POSTERIOR, "consume_typed_with_context")) ==
        "ifctx.cancellation.is_cancelled(){returnErr(cancelled());}"
        "antecedent_core::numerical_admission::with_context(ctx,||{Self::consume(bytes,limits,Some(ctx))})"
        and _normalize(_local(root, _POSTERIOR, "consume_typed")) ==
        "Self::consume(bytes,limits,None)"
        and _ordered(_local(root, _POSTERIOR, "decode"), "wire.validate_shape()?;", "Ok(wire)")
        and _ordered(_local(root, _POSTERIOR, "validate_shape"),
                     "||!is_v1_wire_status(&result.calibration)||result.supported{",
                     "ifwidth!=self.query.grid.len()", "Ok(())")
        and _entry(consume, (
            "letmutwire=Self::decode(bytes).map_err(",
            "wire.check_limits(&limits)?;",
            "Some(retain_wire(&wire.input,wire.query.grid.len(),&wire.variable_names,ctx)?);",
            "crate::require_digest(&wire.premises_digest,wire.expected_premises_digest(),",
            "crate::require_digest(&wire.data_digest,wire.expected_data_digest(),",
            "let(mutfresh,_)=wire.replay()?;fresh.calibration.clone_from(&wire.result.calibration);",
            "letstored=crate::to_cbor(&wire.result).map_err(undecodable)?;",
            "letrecomputed=crate::to_cbor(&fresh).map_err(undecodable)?;",
            "ifstored!=recomputed{returnErr(Refusal::ResultMismatch);}",
            "Ok(wire)",
        ), """
            .map_err Err Ok Refusal::Undecodable Refusal::UnsupportedSemantics Self::decode Some crate::require_digest
            crate::to_cbor e.to_string fresh.calibration.clone_from other.to_string retain_wire wire.check_limits
            wire.expected_data_digest wire.expected_premises_digest wire.query.grid.len wire.replay
        """)
        and _entry(replay, (
            "letgraph=admg_from_wire(&self.graph).map_err(undecodable)?;",
            "letid=TransportIdentifier::new().identify(&diagram,&query.transport_query()).map_err(",
            "matchCertificateRecord::from_identification(&id){Ok(record)ifrecord==self.certificate=>{}",
            "letresult=evaluate(&id,&query,&self.input,&self.model)?;",
            "Ok((result,id))",
        ), """
            .identify .map .map_err CertificateRecord::from_identification Err Ok Refusal::Undecodable
            TransportIdentifier::new VariableId::from_raw admg_from_wire antecedent_graph::SelectionDiagram::try_new
            e.to_string evaluate from_estimation invalid query.transport_query self.query.to_query self.selections.iter
        """)
        and _entry(evaluate, (
            "draws:model.draws,seed:model.seed",
            "letposterior=smoothed_dose_posterior(identification,query,input,&declared).map_err(",
            "letresult=render(query,model,&posterior);",
            "if!result.all_finite(){returnErr(",
            "Ok(result)",
        ), """
            .map_err .to_owned Err Ok from_estimation model.residual.into render result.all_finite smoothed_dose_posterior
        """, {"antecedent_core::reason_code"})
    )


def classify_smoothed_dose(root, fn, definition, body):
    """Recognize checked preparations, completed outputs and neutral replay."""
    source, name, owner = definition.source, fn.name, fn.impl_owner
    if source == _LEARNERS and (owner, name) == ("antecedent::Study", "compile_smoothed_dose_learners"):
        if _learner_preparation(root, body):
            return dict(disposition="prepared", source=source,
                        witness="Checks the certificate and portable learner inputs before lowering")
    if source != _SOURCE:
        return None
    if owner == _OWNER and name in _PUBLICATIONS:
        return _publication(root, definition, name)
    if parts := _PREPARATIONS.get((owner, name)):
        if (_entry(body, parts, _PREPARATION_CALLS, {"antecedent_core::reason_code"})
                and (name == "with_seed" or _validation(root))):
            return dict(disposition="prepared", source=source,
                        witness="Returns checked smoothed-dose premises without evaluating the dose response")
    if owner is not None:
        return None
    compact = _normalize(body)
    if (name == "consume_smoothed_dose_artifact"
            and compact == "letconsumed=SmoothedDoseArtifactWire::consume(bytes,limits,ctx)?;"
            "letidentity=consumed.wire.identity()?;Ok(SmoothedDoseResult{wire:consumed.wire,identity,unit:None})"
            and _point_consumer(root)):
        return dict(disposition="consumer", source=source,
                    witness="Revalidates stored dose evidence and replays every point through its retained fold models")
    if (name == "consume_smoothed_dose_posterior_artifact_with_context"
            and compact == "letwire=SmoothedDosePosteriorArtifactWire::consume_typed_with_context(bytes,limits,ctx)?;"
            "Ok(SmoothedDosePosteriorResult{wire,unit:None})" and _posterior_consumer(root)):
        return dict(disposition="consumer", source=source,
                    witness="Replays the certified posterior under caller authority and compares the complete result")
    if (name == "consume_smoothed_dose_posterior_artifact"
            and compact == "letwire=SmoothedDosePosteriorArtifactWire::consume_typed(bytes,limits)?;"
            "Ok(SmoothedDosePosteriorResult{wire,unit:None})" and _posterior_consumer(root)):
        return dict(disposition="consumer", source=source,
                    witness="Replays the certified posterior under native limits and compares the complete result")
    return None
