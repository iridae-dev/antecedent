"""Check exact assessment and decision-stage compiler and replay boundaries."""


import re

import _paths  # noqa: F401
from _rust_digest import pin
from rust_execution_shared_publishers import _digest, _item_contents
from rust_execution_transport_preparations import _entry, _local, _normalize, _ordered

_ANALYSIS = "crates/antecedent/src/analysis/"
_ASSESSMENT = _ANALYSIS + "bridge_transport_premise_assessment.rs"
_CHAIN = _ANALYSIS + "propagation_chain.rs"
_LOWER = _ANALYSIS + "lowering/chain.rs"
_DECISION = _ANALYSIS + "propagation_chain_decision.rs"
_ROBUST = _ANALYSIS + "propagation_chain_robust_decision.rs"
_ASSESSMENT_OWNER = (
    "antecedent::analysis::bridge_transport_premise_assessment::"
    "CompiledBridgeTransportPremiseAssessment"
)


def _assessment_numbers(root) -> bool:
    evaluate = _local(root, _ASSESSMENT, "evaluate_within_program")
    return _entry(evaluate, (
        'ifctx.cancellation.is_cancelled(){returnErr(invalid(""));}',
        "letsource_fit=fit_trial_level_linear(&self.request.source).map_err(|refusal|fit_refused(&refusal))?;",
        "lettarget_fit=fit_trial_level_linear(&self.request.target).map_err(|refusal|fit_refused(&refusal))?;",
        "for&xin&self.request.surrogate_grid{",
        "letvariance=predicted_variance(&self.request.source,source_fit,x)?"
        "+predicted_variance(&self.request.target,target_fit,x)?;",
        "letequivalence_screen_passed=grid.iter().all(",
        "Ok(BridgeTransportPremiseAssessmentResult{source_fit,target_fit,grid,equivalence_screen_passed,"
        "calibration:LEGACY_WIRE_STATUS,lowered_program_identity:self.lowered.identity()})",
    ), """
        .all .map_err Err Ok Vec::with_capacity ctx.cancellation.is_cancelled fit_refused
        fit_trial_level_linear grid.iter grid.push invalid lower.is_finite norm_inv predicted_variance
        self.lowered.identity self.request.surrogate_grid.len upper.is_finite variance.sqrt
    """)


def _assessment_fingerprint(root) -> bool:
    body = _local(root, _ASSESSMENT, "fingerprint")
    return _entry(body, (
        "writer.word(result.source_fit.intercept.to_bits()).word(result.source_fit.slope.to_bits())"
        ".word(result.target_fit.intercept.to_bits()).word(result.target_fit.slope.to_bits())"
        ".word(u64::from(result.equivalence_screen_passed)).text(calibration)"
        ".bytes(result.lowered_program_identity.as_bytes());",
        "writer.ordered_items_uncounted(&result.grid,|writer,point|{writer.word(point.surrogate_effect.to_bits())"
        ".word(point.difference.to_bits()).word(point.standard_error.to_bits()).word(point.lower.to_bits())"
        ".word(point.upper.to_bits());});",
        "writer.finish()",
    ), """
        .bytes .text .word CanonicalWriter::new point.difference.to_bits point.lower.to_bits
        point.standard_error.to_bits point.surrogate_effect.to_bits point.upper.to_bits
        result.lowered_program_identity.as_bytes result.source_fit.intercept.to_bits result.source_fit.slope.to_bits
        result.target_fit.intercept.to_bits result.target_fit.slope.to_bits u64::from writer.finish writer.ordered_items_uncounted writer.word
    """)


def _assessment_candidate(root, body: str) -> bool:
    execute = _normalize(_local(root, _ASSESSMENT, "execute"))
    return (
        execute ==
        "letscoped=ctx.enter_lowered_dispatch(self.lowered.identity());"
        "letpublication=gate_program(&scoped,self).map_err(|refusal|{"
        "BridgeTransportPremiseAssessmentError::Invalid(refusal.to_string())})?;"
        "publication.finish(self.evaluate_within_program(&scoped).map(|mutresult|{"
        "result.calibration=self.unit_calibration();result}))"
        and _entry(body, (
            "letresult=self.execute(ctx)?;letrequest=&self.request;",
            "self.calibration_construction().to_hex()",
            "letbasis=CalibrationBasis::new(",
            "(request.source.trials.len()+request.target.trials.len())asu64",
            "Ok(BridgeTransportPremiseCalibrationCandidate{result,basis})",
        ), """
            .map .to_hex .with_validation Arc::from CalibrationBasis::new Ok functional.as_str
            request.source.trials.len request.target.trials.len self.calibration_construction self.execute
        """, {"format"})
    )


def _assessment_export(root, body: str) -> bool:
    seal = _local(root, _ASSESSMENT, "seal_replayed_assessment")
    return (
        _normalize(body) ==
        'letcalibration=self.unit_calibration();ifresult.calibration!=calibration{returnErr(invalid(""));}'
        "self.seal_replayed_assessment(result,calibration,ctx)"
        and _assessment_fingerprint(root)
        and _entry(seal, (
            "letreplay=self.evaluate_within_program(ctx)?;",
            "letresult_fingerprint=fingerprint(&replay,calibration);",
            "iffingerprint(result,calibration)!=result_fingerprint||result.source_fit!=replay.source_fit"
            '||result.target_fit!=replay.target_fit{returnErr(invalid(""));}',
            "antecedent_io::to_cbor(&AssessmentArtifactWire{version:1,required_feature:FEATURE.into(),"
            "input:self.input.clone(),program_identity:*self.lowered.identity().as_bytes(),result_fingerprint})?",
            'ifbytes.len()>antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx){returnErr(invalid(""));}Ok(bytes)',
        ), """
            .as_bytes Err FEATURE.into Ok antecedent_io::to_cbor bytes.len fingerprint invalid
            antecedent_io_core::artifact_admission::artifact_byte_ceiling
            self.evaluate_within_program self.input.clone self.lowered.identity
        """)
    )


def _assessment_consume(root, body: str) -> bool:
    recompile = _local(root, _ASSESSMENT, "recompile_bridge_transport_premise_assessment")
    return (
        _normalize(body) == "Ok(recompile_bridge_transport_premise_assessment(bytes,expected_program,ctx)?.1)"
        and _assessment_fingerprint(root)
        and _entry(recompile, (
            'ifbytes.len()>antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx){returnErr(invalid(""));}',
            "letwire:AssessmentArtifactWire=antecedent_io::from_cbor(bytes)?;",
            "ifwire.version!=1||wire.required_feature!=FEATURE"
            "||wire.program_identity!=*expected_program.as_bytes()",
            "letplan=CompiledBridgeTransportPremiseAssessment::compile(wire.input.to_domain())?;",
            'ifplan.lowered.identity()!=expected_program{returnErr(invalid(""));}',
            "letreplay=plan.evaluate_within_program(ctx)?;",
            'letvalid=[LEGACY_WIRE_STATUS,""].into_iter().any(|status|'
            "fingerprint(&replay,status)==wire.result_fingerprint);",
            'if!valid{returnErr(invalid(""));}Ok((plan,replay))',
        ), """
            .any .into_iter Err Ok antecedent_io::from_cbor bytes.len CompiledBridgeTransportPremiseAssessment::compile
            antecedent_io_core::artifact_admission::artifact_byte_ceiling
            expected_program.as_bytes fingerprint invalid plan.evaluate_within_program plan.lowered.identity
            wire.input.to_domain
        """)
    )


def _chain_lowering(root) -> bool:
    compile = _local(root, _CHAIN, "compile_chain")
    lower = _normalize(_local(root, _LOWER, "lower_chain_with_decision"))
    return (
        _normalize(_local(root, _CHAIN, "compile_propagation_chain")) ==
        "require_bound_chain(&draft)?;reject_chain_builder_reentry(ctx)?;compile_chain(draft,None,ctx)"
        and _entry(compile, (
            "ifctx.cancellation.is_cancelled(){returnErr(",
            "draft.results.clear();",
            "draft.identity.clear();",
            "letprepared=Arc::new(PreparedChainRecord::compile(draft).map_err(|e|refusal(&e))?);",
            "letlowered=lower_chain(draft,deferred,plan)?;",
            "Ok(PropagationChainPlan{lowered:Arc::new(lowered),program,prepared})",
        ), """
            .clone .cloned .map_err .ok_or_else Arc::clone Arc::new ChainRefusal::new Err Ok
            PROPAGATION_CHAIN_DEFERRED_FEATURE.to_owned Some ctx.cancellation.is_cancelled
            deferred.is_some draft.identity.clear draft.joint_outputs.is_empty draft.label.clear draft.plan
            draft.reading.as_str draft.required_features.push draft.results.clear feature.to_owned lower_chain
            lowered.propagation_chain prepared.draft prepared.plan PreparedChainRecord::compile refusal wire.plan
        """, {"antecedent_core::reason_code", "matches", "vec"})
        and _ordered(lower,
                     "letidentity=declaration_identity(&draft,deferred.as_ref(),&plan)?;",
                     "ifletSome(decision)=&declared_decision{",
                     "if!supported{returnErr(",
                     "letdecision=ifletSome(declared)=declared_decision{Some(declared)}",
                     "decision,planning:None,chain:Some(ChainProgram::new(draft,deferred,plan,identity))",
                     "Ok(ChainLoweredParts{reading,scientific,identification,statistical,evidence,physical,claim}.finish())")
    )


_CHAIN_DECISION_CALLS = """
    .any .as_str .clone .cloned .fold .is_err .is_ok .is_some_and .joint_outputs.is_empty
    .joint_outputs.iter .map .map_err .ok_or .output_quantity.clone .propagation_chain .to_owned .try_into
    Arc::clone Arc::from Arc::new ChainDecisionError::Coordinate DecisionProgram::utility_form Err Ok Some
    action.inputs.iter action_worlds.then chain.lowered chain.plan chain.within_lowered contract.actions.len
    contract.constraints.iter contract.constraints.len contract.identity contract.source_requirement
    contract.utility_units.as_str contract.validate contract_identity.as_str coordinates.iter
    check_decision_inputs antecedent_design::law_demand::outcome_coordinates_match antecedent_design::law_demand::admit_action_outcome
    antecedent_design::law_demand::stored_chain_answers_outcome antecedent_design::law_demand::OutcomeWorld::Interventional .reading.as_str lower_chain_with_decision output.quantity.clone quantity.try_into
    required.is_identified_set retained.declaration_identity retained.deferred retained.draft
"""


def _prepare_chain(root, robust: bool) -> bool:
    source, name = (
        (_ROBUST, "prepare_robust_decision") if robust else (_DECISION, "prepare_chain_decision")
    )
    prepare = _local(root, source, name)
    if robust:
        parts = (
            "contract.validate()?;",
            "ifchain.plan().reading!=ChainReading::AssumptionEnvelope"
            "||!matches!(contract.criterion,DecisionCriterion::MaximinOverStructures)",
            "!antecedent_design::law_demand::outcome_coordinates_match(&quantity,input)",
            "letdecision=DecisionProgram{carrier:CarrierDemand::IdentifiedSet,",
            "letlowered=Arc::new(lower_chain_with_decision(retained.draft().clone(),"
            "retained.deferred().cloned(),chain.plan().clone(),Some(decision))?);",
            "letchain=chain.within_lowered(Arc::clone(&lowered))?;Ok(ChainRobustDecisionPlan{chain,contract,lowered})",
        )
    else:
        parts = (
            "contract.validate()?;",
            "if!matches!(chain.plan().reading,ChainReading::Posterior|ChainReading::Predictive)",
            "check_decision_inputs(chain,&contract,&coordinates)?;",
            "letcontract_identity=contract.identity()?;",
            "letlowered=lower_chain_with_decision(retained.draft().clone(),retained.deferred().cloned(),"
            "chain.plan().clone(),Some(program))?;",
            "letchain=chain.within_lowered(Arc::clone(&lowered))?;"
            "Ok(ChainDecisionPlan{chain,decision:ChainDecisionNode{contract,coordinates},"
            "lowered,action_worlds,input_methods:None})",
        )
        if _normalize(_local(root, _DECISION, "compile_chain_decision_with_worlds")) != (
            "prepare_chain_decision(&compile_propagation_chain(draft,ctx)?,contract,action_worlds)"
        ):
            return False
    inputs = _local(root, source, "check_decision_inputs") if not robust else ""
    literal = robust or re.search(r'input\.functional_id\s*==\s*"outcome"',
                                  _item_contents(root, source, None, "check_decision_inputs")) is not None
    checked_inputs = robust or _entry(inputs, (
        "antecedent_design::law_demand::outcome_coordinates_match(coordinate,input)",
        'ifinput.functional_id==""&&antecedent_design::law_demand::admit_action_outcome('
        'antecedent_design::law_demand::ActionPort{evidence:'
        'antecedent_design::law_demand::OutcomeEvidence::StoredChain{predictive_carrier:'
        'antecedent_design::law_demand::stored_chain_answers_outcome(chain.plan().reading.as_str())},'
        'world:antecedent_design::law_demand::OutcomeWorld::Interventional(None),column:None,'
        'wanted:None,held:None,target_population:None,prior_coupling:None}).is_err(){returnErr(',
        "Ok(())",
    ), _CHAIN_DECISION_CALLS)
    return literal and checked_inputs and _entry(prepare, parts, _CHAIN_DECISION_CALLS, {"matches", "vec"}) and _chain_lowering(root)


def _action_worlds(body: str) -> bool:
    return _entry(body, (
        'ifdraft.construction!=""||draft.joint_outputs.len()<2||draft.sources.len()<2',
        "!source.complete_disclosure",
        "source.alignment.is_none()",
        "letalignment=draft.sources[0].alignment.as_ref();",
        "source.alignment.as_ref()!=alignment",
        "if!common{",
        "if!regimes.insert(regime.as_str())||action.inputs.iter().any(|input|input.regime_id!=regime.as_str())",
        "output.quantity.regime_id==regime.as_str()",
        "ifregimes.len()<2{",
        "Ok(())",
    ), """
        .alignment.as_ref .all .any .factors.iter .iter ChainDecisionError::Coordinate Err
        Ok SharedFactorKind::from_name Some action.inputs.is_empty action.inputs.iter
        draft.joint_outputs.iter draft.joint_outputs.len draft.sources.iter draft.sources.len regime.as_str
        regimes.insert regimes.len source.alignment.as_ref source.alignment.is_none source.factors.contains
        std::collections::BTreeSet::new
    """, {"matches"})


def _transported_law(body: str) -> bool:
    return _entry(body, (
        "letsupport=response.receipt().support_status().ok_or(",
        "ifsupport.severity()>policy.weakest_support.severity()",
        "ifcontract.target_population!=response.receipt().target_population",
        "letTransportedValue::Law(law)=response.value()else",
        "letalignment=law.alignment_identity()?;",
        "let(reading,meaning)=matchlaw.semantic(){",
        "ifretained_rows.len()<2{",
        "letmutdraft=PropagationChainRecordWire::draft(TableConstruction::JointDraws,reading,",
        "Ok((draft,law.method_provenance().cloned()))",
    ), """
        .any .answers_interventional_outcome_threshold .canonical_identity .clone .cloned .collect .enumerate
        .filter .is_some_and .law.n_draws .ln .map
        .ok_or .support_status .supported.as_ref .to_hex .weights.is_some .weights.len .with_factor
        .with_output_quantity .word_set CanonicalWriter::new ChainChangeWire::reweight ChainCoefficientWire::fixed
        ChainCoefficientWire::input ChainDecisionError::Coordinate ChainOpWire::affine ChainSourceWire::draws
        ChainStageWire::new DistributionMeaning::from Err Ok PropagationChainRecordWire::draft
        SemanticDigest::from_bytes Some
        TransportedValue::Law Vec::with_capacity contract.actions.iter action.inputs.iter
        draft.changes.push draft.with_joint_outputs
        law.alignment_identity law.draws law.metadata law.method_provenance law.n_draws law.quantities law.semantic
        mask.iter outputs.len outputs.push policy.weakest_support.severity quantities.is_empty quantities.iter
        quantities.len quantity.clone response.receipt response.value retained_rows.iter retained_rows.len
        source_id.as_str sources.push stages.push support.severity usize::from weight.is_finite weights.iter
        weights.len writer.finish writer.text
    """, {"format", "vec"})


def _replay_numeric_stage(root, source: str) -> bool:
    if source == _DECISION:
        name = "finish_decision"
        scoring = _entry(_local(root, source, "evaluate"), (
            "letmutsource=ChainLawDemand::new(chain,self.coordinates.clone())?;",
            "retention:OutputRetention::SummaryOnly",
            "Ok(execute_demand_admitted(&self.contract,&mutsource,budget,scoped)?.decision)",
        ), """
            .clamp .max .saturating_mul ChainLawDemand::new Ok execute_demand_admitted
            row_bytes.saturating_mul self.contract.actions.len self.coordinates.clone self.coordinates.len source.draw_count
        """) and _entry(_local(root, source, name), (
            "letmutdecision=self.decision.evaluate(&chain,scoped)?;",
            "self.stamp_decision_unit(&mutdecision);",
            "Ok(ChainDecisionResult{chain,decision,lowered_program_identity:self.lowered.identity()})",
        ), """
            .into .is_some Ok decision.assumptions.push decision.set_method_provenance declared_transport_receipt
            methods.note_unlinked_source self.decision.evaluate self.input_methods.as_ref self.input_methods.is_none
            self.lowered.identity self.result_method_provenance self.stamp_decision_unit
        """)
    else:
        name = "score_chain"
        scoring = _entry(_local(root, source, name), (
            "chain.output_envelope().ok_or(",
            "scoped.cancellation.is_cancelled()",
            "Range::eval(",
            "Ok(ChainRobustDecisionResult{chain,contract_identity:self.contract.identity()?,"
            "actions,dominant_action,lowered_program_identity:self.lowered.identity()})",
        ), """
            .all .any .collect .enumerate .filter .find .lower.len .map .ok_or .zip
            ChainDecisionError::Coordinate Err Ok Range::eval Range::new Some Vec::with_capacity
            action.id.clone action.inputs.len actions.iter actions.push applicable.iter applicable.len
            bits.iter bits.len candidate.id.clone chain.output_envelope constraint.applies_to.contains
            constraint.applies_to.is_empty constraint.id.clone constraints.iter
            bound.required.to_bits f64::from_bits inputs.fill lower.is_empty lower.len scoped.cancellation.is_cancelled
            self.contract.actions.len self.contract.constraints.iter self.contract.identity self.lowered.identity
            stored_weights.map_or to_bits total_weight.is_finite upper.len weight.is_finite
        """, {"vec"})
    return (
        scoring
        and _normalize(_local(root, source, "execute_within_program")) ==
        f"self.chain.execute_terminal(ctx,|chain,scoped|self.{name}(chain,scoped))"
        and _normalize(_local(root, _CHAIN, "execute_terminal")) ==
        "letscoped=ctx.enter_lowered_dispatch(self.identity());terminal(self.execute_graph(&scoped)?,&scoped)"
        and _entry(_local(root, _CHAIN, "execute_graph"), (
            "letSome(prepared)=&self.preparedelse{returnErr(",
            "letrecord=prepared.seal(scoped).map_err(",
            "ifrecord.identity!=self.program.declaration_identity(){returnErr(",
            "Ok(PropagationChain{record,program_identity:self.identity()})",
        ), """
            .map_err ChainRefusal::new Err Ok Some prepared.seal refusal self.identity self.program.declaration_identity
        """, {"antecedent_core::reason_code"})
    )

def _action_world_compiler(root) -> bool:
    return (
        _normalize(_item_contents(root, _DECISION, "ChainDecisionPlan", "compile_action_worlds")) ==
        "check_action_worlds(&draft,&contract)?;compile_chain_decision_with_worlds(draft,contract,ctx,true)"
        and _action_worlds(_local(root, _DECISION, "check_action_worlds"))
    )


def _transported_law_compiler(root) -> bool:
    return (
        _normalize(_item_contents(root, _DECISION, "ChainDecisionPlan", "compile_transported_law")) ==
        "let(draft,input_methods)=transported_law_input(response,&contract,*policy)?;"
        "letmutplan=compile_chain_decision_with_worlds(draft,contract,ctx,false)?;"
        "plan.input_methods=input_methods;Ok(plan)"
        and _transported_law(_local(root, _DECISION, "transported_law_input"))
    )


def _reject_unbound_action_outcome(root) -> bool:
    body = _local(root, _DECISION, "require_bound_action_outcomes")
    exact = (
        'foractionin&contract.actions{if!matches!(action.kind,ActionKind::Intervention|'
        'ActionKind::Regime|ActionKind::Policy){continue;}'
        'forinputin&action.inputs{ifinput.functional_id!=""{continue;}'
        'letbound=antecedent_design::law_demand::admit_action_outcome('
        'antecedent_design::law_demand::ActionPort{evidence:'
        'antecedent_design::law_demand::OutcomeEvidence::StoredChain{predictive_carrier:true},'
        'world:antecedent_design::law_demand::OutcomeWorld::Interventional(Some('
        'antecedent_design::law_vocabulary::regime_of(&input.regime_id))),'
        'column:None,wanted:Some(input),held:Some(input),target_population:None,prior_coupling:None});'
        'ifbound.is_err(){returnErr(ChainDecisionError::Coordinate(""));}}}Ok(())'
    )
    raw = _item_contents(root, _DECISION, None, "require_bound_action_outcomes")
    return (_normalize(body) == exact and
            re.search(r'input\.functional_id\s*!=\s*"outcome"', raw) is not None)


def _chain_replay(root, body: str, robust: bool) -> bool:
    source = _ROBUST if robust else _DECISION
    name = "replay_chain_robust_decision" if robust else "replay_chain_decision"
    compact = _normalize(body)
    admission = (
        'require_program(ctx,&SupportKey::Unit(UnitId::new("")),"")'
        '.map_err(|error|super::propagation_chain::unsupported(&error))?;'
        'admit_chain_dependency(ctx)?;'
    )
    checked_reader = "consume_chain_robust_decision" if robust else "consume_chain_decision"
    checked_body = (
        pin("bridge_children.1")
        if robust else pin("bridge_children.2")
    )
    if robust:
        wrapper = "replay_chain_robust_decision(bytes,expected_program,ctx,compile_retained_robust_decision)"
        parts = (
            "ifbytes.len()>antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx){returnErr(",
            "letwire:RobustArtifactWire=antecedent_io::from_cbor(bytes)?;",
            "ifwire.version!=1||wire.required_feature!=ARTIFACT_FEATURE{returnErr(",
            "letrecorded=PropagationChainRecordWire::decode_in(&wire.chain_record,ctx)",
            "recorded.consume(Some(&wire.chain_identity),ctx)",
            "letcontract=DecisionContractArtifact::from_bytes(&wire.contract,&wire.contract_identity)?;",
            "letplan=compile(recorded,contract.contract().clone(),ctx)?;",
            "ifwire.lowered_program_identity!=*plan.lowered().identity().as_bytes()"
            "||expected_program.is_some_and(|expected|expected!=plan.lowered().identity()){returnErr(",
            "letresult=plan.execute_within_program(ctx)?;",
            "ifresult.chain.identity()!=wire.chain_identity"
            "||result_fingerprint(&result)!=wire.result_fingerprint{returnErr(",
            "Ok(result)",
        )
    else:
        wrapper = (
            "replay_chain_decision(bytes,expected_program,ctx,|recorded,contract,action_worlds,ctx|{"
            "ifaction_worlds{ChainDecisionPlan::compile_action_worlds(recorded,contract,ctx)}"
            "else{compile_chain_decision_with_worlds(recorded,contract,ctx,false)}})"
        )
        parts = (
            "ifbytes.len()>antecedent_io_core::artifact_admission::artifact_byte_ceiling(ctx){returnErr(",
            "letwire:ChainDecisionArtifactWire=antecedent_io::from_cbor(bytes)?;",
            "ifwire.version!=1||!matches!(wire.required_feature.as_str(),"
            "CHAIN_DECISION_FEATURE|ACTION_WORLD_DECISION_FEATURE){returnErr(",
            "letrecorded=PropagationChainRecordWire::decode_in(&wire.chain_record,ctx)",
            "recorded.consume(Some(&wire.chain_identity),ctx)",
            "letcontract=DecisionContractArtifact::from_bytes(&wire.contract,&wire.contract_identity)?;",
            "letplan=compile(recorded,contract.contract().clone(),"
            "wire.required_feature==ACTION_WORLD_DECISION_FEATURE,ctx)?;",
            "letidentity=plan.lowered().identity();ifwire.lowered_program_identity!=*identity.as_bytes()"
            "||expected_program.is_some_and(|expected|expected!=identity){returnErr(",
            "letmutresult=plan.execute_within_program(ctx)?;",
            "ifresult.chain.identity()!=wire.chain_identity"
            "||decision_result_fingerprint(&result.decision,result.chain.identity())?"
            "!=wire.decision_fingerprint{returnErr(",
            "Ok(result)",
        )
    return (
        compact == admission + wrapper
        and _digest(_item_contents(root, source, None, checked_reader)) == checked_body
        and _digest(_item_contents(root, _DECISION, None, "admit_chain_dependency"))
        == pin("bridge_children.3")
        and _prepare_chain(root, robust) and _replay_numeric_stage(root, source)
        and (_robust_compile_helper(root) if robust else _action_world_compiler(root))
        and _entry(_local(root, source, name), parts, """
            .as_bytes .clone .identity .map_err ChainDecisionError::Chain ChainDecisionError::Coordinate
            DecisionContractArtifact::from_bytes Err Ok PropagationChainRecordWire::decode_in Some
            antecedent_io_core::artifact_admission::artifact_byte_ceiling
            antecedent_io::from_cbor bytes.len compile contract.contract decision_result_fingerprint error.to_refusal
            expected_program.is_some_and identity.as_bytes plan.execute_within_program plan.lowered recorded.consume
            result.chain.identity result.decision.set_method_provenance result_fingerprint wire.required_feature.as_str
        """, {"matches"})
    )


def _robust_compile_helper(root) -> bool:
    return _normalize(_local(root, _ROBUST, "compile_retained_robust_decision")) == (
        "prepare_robust_decision(&compile_propagation_chain(draft,ctx)?,contract)"
    )


def classify_bridge_children(root, fn, definition, body):
    """Verify one compiler-located assessment or chain decision boundary."""
    source, name, owner = definition.source, fn.name, fn.impl_owner
    if source == _ASSESSMENT:
        if owner == _ASSESSMENT_OWNER and name == "calibration_candidate":
            if _assessment_numbers(root) and _assessment_candidate(root, body):
                return dict(disposition="forwarded", source=source,
                            witness="Attaches a prospective calibration basis to the gated assessment result")
        elif ((owner, name) == (_ASSESSMENT_OWNER, "export") and _assessment_numbers(root)
              and _assessment_export(root, body)):
            return dict(disposition="consumer", source=source,
                        witness="Verifies the retained assessment before encoding its v1 result digest")
        elif (owner is None and name == "consume_bridge_transport_premise_assessment"
              and _assessment_numbers(root) and _assessment_consume(root, body)):
            return dict(disposition="consumer", source=source,
                        witness="Replays the externally identified assessment and checks its v1 fingerprint")
        return None

    if source == _DECISION and owner == "antecedent::analysis::ChainDecisionPlan":
        checked = {"compile_action_worlds": _action_world_compiler,
                   "compile_transported_law": _transported_law_compiler}.get(name)
        if checked and checked(root) and _prepare_chain(root, robust=False):
            return dict(disposition="prepared", source=source,
                        witness="Checks the law input before lowering a retained decision terminal")
        return None
    if owner is not None:
        return None
    if source == _ROBUST and name == "compile_chain_robust_decision":
        prepared = (
            _normalize(body) == "require_bound_action_outcomes(&contract)?;"
            "compile_retained_robust_decision(draft,contract,ctx)"
            and _reject_unbound_action_outcome(root) and _robust_compile_helper(root)
            and _prepare_chain(root, robust=True)
        )
    elif source == _DECISION and name in {
        "compile_chain_decision", "compile_action_world_chain_decision", "compile_transported_law_chain_decision",
    }:
        if name == "compile_chain_decision":
            declaration = (
                _normalize(body) == "require_bound_action_outcomes(&contract)?;"
                "compile_chain_decision_with_worlds(draft,contract,ctx,false)"
                and _reject_unbound_action_outcome(root)
            )
        elif name == "compile_action_world_chain_decision":
            declaration = (_normalize(body) == "ChainDecisionPlan::compile_action_worlds(draft,contract,ctx)"
                           and _action_world_compiler(root))
        else:
            declaration = (_normalize(body) == "ChainDecisionPlan::compile_transported_law(response,contract,policy,ctx)"
                           and _transported_law_compiler(root))
        prepared = declaration and _prepare_chain(root, robust=False)
    elif (source, name) in {
        (_DECISION, "consume_chain_decision"), (_ROBUST, "consume_chain_robust_decision"),
    }:
        if _chain_replay(root, body, robust=source == _ROBUST):
            return dict(disposition="consumer", source=source,
                        witness="Checks the embedded chain, contract and program identity before private score replay")
        return None
    else:
        return None
    if prepared:
        return dict(disposition="prepared", source=source,
                    witness="Lowers the bound chain and decision contract without evaluating the chain")
    return None
