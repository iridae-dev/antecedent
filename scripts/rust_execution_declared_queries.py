"""Publication of declared observation queries and joint z-transport sensitivity."""

from __future__ import annotations

import re

from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _definition_body, _local_function

_ANALYSIS = "crates/antecedent/src/analysis/"
_OBSERVATION = _ANALYSIS + "observation_query.rs"
_POSTERIOR = _ANALYSIS + "observation_posterior.rs"
_EVIDENCE = _ANALYSIS + "observation_evidence.rs"
_JOINT = _ANALYSIS + "joint_sensitivity.rs"
_INTERVAL = _ANALYSIS + "joint_sensitivity_uncertainty.rs"
_ARCHIVE = _ANALYSIS + "joint_interval_artifact.rs"
_ADAPTER = _ANALYSIS + "sensitivity_decision.rs"


def _norm(body: str) -> str:
    return _compact(body).replace(",)", ")").replace(",}", "}")


def _ordered(body: str, *parts: str) -> bool:
    for part in parts:
        _, found, body = body.partition(part)
        if not found:
            return False
    return True


def _own_lowered(syntax: str, owner: str, field: str) -> bool:
    return bool(re.search(
        rf"\bimpl\s+CompiledProgramHandle\s+for\s+{owner}(?:<'_>)?\s*\{{\s*"
        rf"fn program\(&self\) -> &Arc<LoweredProgram>\s*\{{\s*&self\.{field}\s*\}}",
        syntax,
    ))


def _observation_publisher(root) -> bool:
    source = root / _OBSERVATION
    if not source.is_file():
        return False
    syntax = lex(source.read_text(encoding="utf-8")).kept_skeleton
    body = _norm(_local_function(root, _OBSERVATION, "seal_compiled"))
    family = _norm(_local_function(root, _OBSERVATION, "observation_family"))
    lowering = _norm(_local_function(root, _OBSERVATION, "lowered_observation"))
    if not (
        _own_lowered(syntax, "DeclaredObservationProgram", "lowered")
        and _norm(_local_function(root, _OBSERVATION, "seal")) ==
        "check_cancelled(ctx)?;letwire=ObservationQueryArtifactWire::seal(spec,query,basis,ctx)"
        ".map_err(artifact_refusal)?;Ok(ObservationClaim{wire})"
        and body.endswith(
            "letprogram=DeclaredObservationProgram{spec,query,basis,lowered};"
            "letscoped=ctx.enter_lowered_dispatch(program.lowered.identity());"
            "letpublication=gate_program(&scoped,&program).map_err(|refusal|unsupported_refusal(&refusal))?;"
            "publication.finish(seal(program.spec,program.query,program.basis,&scoped))"
        )
    ):
        return False
    return _ordered(
        body,
        "check_cancelled(ctx)?;",
        "admit_compile(ctx).map_err(|error|invalid(error.to_string()))?;",
        "letquery=query.canonical();",
        "letpremises=spec.map(MechanismCompositionPremisesWire::from_spec);",
        "lowered_observation(premises.as_ref(),&query,basis.as_str()).map_err(invalid)?",
        'returnErr(invalid("".into()))',
    ) and _ordered(
        family,
        "match(composed,query){",
        "(true,Query::ParameterRedraw{..})=>(ProgramCell::DeclaredObservation,",
        "(true,Query::GaussianAggregateOutcome{sampling,..})=>(ProgramCell::AggregateObservation,",
        "(false,Query::FinitePosterior{..}|Query::ConjugatePosterior{..})=>(ProgramCell::ObservationPosteriorUpdate,",
        "Query::RequiredObservationsConjugate{..})=>(ProgramCell::ObservationEvidenceRequirement,",
        "_=>returnNone}",
    ) and _ordered(
        lowering,
        "observation_family(premises.is_some(),query)",
        "letdeclaration=antecedent_io::to_cbor(&(premises,query,basis))",
        "letlowered=lower(TerminalSpec{cell,plan_id,functional,graph_class,",
        'question:CanonicalWriter::digest_bytes("",&declaration),evaluator:query.operation(),reading,',
    )


_OBSERVATION_CALLS = {
    "observe": "query",
    "observe_with_parameter_uncertainty": (
        "ObservationQueryWire::ParameterRedraw{target,retained:request.retained.clone(),"
        "prior:RedrawPriorWire::from(&request.prior),draws:request.draws,seed:request.seed}"
    ),
    "condition_versus_intervene": (
        "ObservationQueryWire::ConditioningVersusIntervention{outcome:outcome.to_owned(),assignment:assignment.to_vec()}"
    ),
    "threshold_crossing": (
        "ObservationQueryWire::ThresholdCrossing{outcome:outcome.to_owned(),outcome_level:outcome_level.to_owned(),"
        "signal:signal.to_owned(),background:fixed,threshold_bits:threshold.to_bits(),direction:direction.as_str().to_owned()}"
    ),
}
_DECLARED_CALLS = {
    "finite_posterior": (
        "FinitePosterior{hypotheses:model.hypotheses.clone(),prior_bits:model.prior.iter().map(|p|p.to_bits()).collect(),"
        "observation_levels:model.observation_levels.clone(),likelihood_bits:model.likelihood.iter().map(|p|p.to_bits()).collect(),"
        "observations:observations.to_vec()},basis"
    ),
    "conjugate_posterior": "ConjugatePosterior{alpha_bits:alpha.to_bits(),beta_bits:beta.to_bits(),successes,failures},basis",
    "required_bayes_factor": (
        "RequiredBayesFactor{prior_bits:prior.to_bits(),level_bits:level.to_bits(),direction:direction.as_str().to_owned()},"
        "InferenceBasis::DeclaredModel"
    ),
    "required_observations_binary_signal": (
        "RequiredObservationsBinarySignal{prior_bits:prior.to_bits(),level_bits:level.to_bits(),"
        "direction:direction.as_str().to_owned(),rate_given_hypothesis_bits:rate_given_hypothesis.to_bits(),"
        "rate_given_complement_bits:rate_given_complement.to_bits(),max_observations},basis"
    ),
    "required_observations_conjugate": (
        "RequiredObservationsConjugate{alpha_bits:alpha.to_bits(),beta_bits:beta.to_bits(),level_bits:level.to_bits(),"
        "direction:direction.as_str().to_owned(),max_observations},basis"
    ),
}


def _observation_entry(root, source: str, fn, body: str) -> bool:
    from rust_execution_audit import _top_level_semicolons

    if not _observation_publisher(root):
        return False
    if source == _OBSERVATION:
        if fn.impl_owner != "antecedent::PreparedMechanismComposition" or fn.name not in _OBSERVATION_CALLS:
            return False
        tail = f"seal_compiled(Some(self.spec()),{_OBSERVATION_CALLS[fn.name]},InferenceBasis::DeclaredModel,ctx)"
        if fn.name == "observe":
            return body == "check_cancelled(ctx)?;letquery=self.query_of(request)?;" + tail
        if not body.endswith(tail) or _top_level_semicolons(body[:-len(tail)]) is None:
            return False
        return body.startswith("check_cancelled(ctx)?;")
    return (
        fn.name in _DECLARED_CALLS
        and _norm(_local_function(root, _OBSERVATION, "seal_declared_query")) == "seal_compiled(None,query,basis,ctx)"
        and body == f"seal_declared_query(ObservationQueryWire::{_DECLARED_CALLS[fn.name]},ctx)"
    )


def _joint_publisher(root) -> bool:
    source = root / _JOINT
    if not source.is_file():
        return False
    syntax = lex(source.read_text(encoding="utf-8")).kept_skeleton
    body = _norm(_local_function(root, _JOINT, "enter_joint_sensitivity"))
    return _own_lowered(syntax, "JointSensitivityProgram", "0") and _ordered(
        body,
        "admit_compile(ctx).map_err(",
        "JointSensitivitySource::Retained(prepared)=>{bind_retained_source("
        "&mutdeclaration,prepared.diagram(),prepared.functional(),prepared.data())?;",
        "JointSensitivitySource::Artifact(bytes,limits)=>{"
        "letdigest=SemanticDigest::from_bytes(CanonicalWriter::digest_bytes(BASELINE_DOMAIN,bytes));"
        'declaration.field("",&digest)',
        'field("",&limits.evaluation.operations).field("",&limits.evaluation.depth)'
        '.field("",&limits.max_support_rows).field("",&limits.max_laws).field("",&limits.max_law_cells)',
        "JointSensitivityOperation::Range=>(ProgramCell::JointZTransportMechanismSensitivity,",
        'JointSensitivityOperation::Interval{seed,replicates,level}=>{declaration.field("",&seed)'
        '.field("",&replicates).field("",&level);(ProgramCell::JointZTransportSensitivityInterval,',
        "letlowered=lower(TerminalSpec{cell,plan_id,",
        "question:declaration.finish(),evaluator,reading,",
        "letprogram=JointSensitivityProgram(lowered);",
        "letscoped=ctx.enter_lowered_dispatch(program.0.identity());",
        "letpublication=gate_program(&scoped,&program).map_err(",
        "Ok((scoped,publication))",
    ) and body.endswith("Ok((scoped,publication))")


def _joint_entry(root, source: str, name: str, body: str) -> str | None:
    if not _joint_publisher(root):
        return None
    if name == "joint_mechanism_sensitivity" and source == _JOINT and body == (
        "let(scoped,publication)=enter_joint_sensitivity(JointSensitivitySource::Retained(self),spec,"
        "JointSensitivityOperation::Range,ctx)?;"
        "publication.finish(z_transport_joint_mechanism_sensitivity("
        "self.diagram(),self.functional(),self.data(),spec,&scoped).map_err(|error|joint_error(&error)))"
    ):
        return "computed"
    if name == "checked_with_limits" and source == _JOINT and body == (
        "let(scoped,publication)=enter_joint_sensitivity(JointSensitivitySource::Artifact(&baseline_artifact,limits),"
        "spec,JointSensitivityOperation::Range,ctx)?;"
        "publication.finish(Self::build_range(baseline_artifact,spec,limits,&scoped))"
    ):
        return "computed"
    if source == _INTERVAL and name == "joint_mechanism_sensitivity_interval" and body.startswith(
        "let(scoped,publication)=enter_joint_sensitivity(JointSensitivitySource::Retained(self),spec,"
        "JointSensitivityOperation::Interval{seed:ctx.rng.master_seed(),replicates,level},ctx)?;"
        "publication.finish(matchjoint_sensitivity_bootstrap_interval_internal("
        "self.diagram(),self.functional(),self.data(),spec,replicates,level,&scoped){"
    ) and "Ok(Ok(interval))=>Ok(interval)" in body and body.endswith("})"):
        return "computed"
    if source == _ARCHIVE and name == "checked" and _ordered(
        body,
        "letlimits=JointSensitivityConsumeLimits::default();",
        "let(mutscoped,publication)=enter_joint_sensitivity(JointSensitivitySource::Artifact(&baseline,limits.baseline),"
        "spec,JointSensitivityOperation::Interval{seed,replicates,level},ctx)?;",
        "letrange=JointSensitivityArtifactWire::build_range(baseline,spec,limits.baseline,&scoped)?;",
        "scoped.rng=RngFactory::from_seed(seed);",
        "letinterval=compute_interval(&range,replicates,level,limits,&scoped)?;",
        "numerical:JointIntervalNumerics::from(&interval)",
        "artifact.digest=artifact.computed_digest()?;publication.finish(Ok(artifact))",
    ) and body.endswith("publication.finish(Ok(artifact))"):
        return "computed"
    return None



def _joint_consumer(source: str, body: str) -> bool:
    if source == _JOINT:
        return body.endswith("Ok(wire)") and _ordered(
            body,
            "letwire:Self=decode_with_version(bytes,|version:u32|{ifversion==JOINT_SENSITIVITY_ARTIFACT_VERSION",
            "ifdeclared.operations>limits.max_operations||declared.depth>limits.max_depth"
            "||declared.memory_bytes>memory_cap||effective>declared.memory_bytes||effective>memory_cap||!affordable{returnErr(",
            "ifwire.computed_premises_digest()?!=wire.premises_digest{returnErr(",
            "ifwire.computed_data_digest()?!=wire.data_digest{returnErr(",
            "ifwire.body.sampling.interval.is_some(){returnErr(",
            "ifwire.body.inference_claim!=antecedent_validate::joint_mechanism_sensitivity::ASSUMPTION_RANGE_CLAIM{returnErr(",
            "letspec=wire.replay_spec()?;",
            "letrecomputed=Self::build_range(wire.baseline_artifact.clone(),&spec,limits.baseline,ctx)?;",
            "letmutexpected=recomputed.body;",
            "expected.perturbation.memory_bytes=wire.body.perturbation.memory_bytes;",
            "ifto_cbor(&expected)?!=to_cbor(&wire.body)?{returnErr(",
            "Ok(wire)",
        )
    if source == _ARCHIVE:
        result = "Ok(JointIntervalConsumption{artifact,calibration:interval.calibration,_retention:Arc::new(retention)})"
        return body.endswith(result) and _ordered(
            body,
            "ifbytes.len()>limits.max_bytes{returnErr(",
            "letretention=ctx.acquire_admission_product(0,bytes.len()asu64,3).map_err(admission_error)?;",
            "letbody=bytes.strip_prefix(MAGIC).ok_or_else(",
            "letartifact:Self=decode_with_version(body,|version|{ifversion==JOINT_INTERVAL_ARTIFACT_VERSION",
            "ifartifact.procedure!=PROCEDURE||artifact.rng!=RNG{returnErr(",
            "ifartifact.numerical.counts[0]>limits.max_replicates||artifact.numerical.counts[0]>2000{returnErr(",
            "ifartifact.computed_digest()?!=artifact.digest{returnErr(",
            "seeded.rng=RngFactory::from_seed(artifact.seed);",
            "seeded.kernel_policy.allow_portable_optimized=artifact.kernels[0];",
            "seeded.kernel_policy.allow_arch_simd=artifact.kernels[1];",
            "seeded.kernel_policy.force_scalar=artifact.kernels[2];",
            "letrange=JointSensitivityArtifactWire::consume_with_limits(&artifact.range.export()?,limits.range,&seeded)?;",
            "letinterval=compute_interval(&range,artifact.numerical.counts[0],artifact.numerical.level,limits.range,&seeded)?;",
            "ifto_cbor(&JointIntervalNumerics::from(&interval))?!=to_cbor(&artifact.numerical)?{returnErr(",
            result,
        )
    return False

def classify_declared_query(root, index, fn, definition, body: str) -> dict | None:
    source = definition.source
    if source not in {_OBSERVATION, _POSTERIOR, _EVIDENCE, _JOINT, _INTERVAL, _ARCHIVE, _ADAPTER}:
        return None
    if re.search(r"\breturn\b(?!\s+Err\s*\()", body):
        return None
    compact = _norm(body)
    if source in {_OBSERVATION, _POSTERIOR, _EVIDENCE} and _observation_entry(root, source, fn, compact):
        return dict(disposition="computed", source=source,
                    witness="Lowers the exact declared observation and returns its gated result")
    if fn.name == "consume_with_limits" and _joint_consumer(source, compact):
        return dict(disposition="consumer", source=source,
                    witness="Checks bounds and identity before comparing the complete recomputation without publishing a new result")
    if _joint_entry(root, source, fn.name, compact):
        return dict(disposition="computed", source=source,
                    witness="Binds the declared joint sensitivity input and publishes the completed range or bootstrap result")
    if source == _ADAPTER and fn.name == "sensitivity_artifact" and compact == (
        "letresult=self.joint_mechanism_sensitivity(spec,ctx)?;SensitivityArtifact::from_joint_result("
        "&result,effect,grid_points,actions,causal_contract_id)"
    ):
        target = "antecedent::PreparedZTransport::joint_mechanism_sensitivity"
        exact = _definition_body(root, index, target, _JOINT)
        if _joint_entry(root, _JOINT, "joint_mechanism_sensitivity", _norm(exact)):
            return dict(disposition="forwarded", source=source,
                        witness="Adapts the admitted joint sensitivity result without a second analysis")
    return None
