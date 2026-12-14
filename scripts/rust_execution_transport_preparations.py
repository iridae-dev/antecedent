"""Prove checked transport preparations and independent retained-grid replay."""

from __future__ import annotations

import re

from _rust_source import lex
from rust_execution_kernel_artifacts import _compact, _definition_body
from rust_execution_kernel_preparation import _calls, _macros_allowed
from test_evidence import rust_items

_ANALYSIS = "crates/antecedent/src/analysis/"
_GRID = _ANALYSIS + "transport_grid.rs"
_DEFERRED = _ANALYSIS + "transport_grid/deferred.rs"
_SCENARIOS = _ANALYSIS + "transport_scenarios.rs"
_COMPILED = _ANALYSIS + "compiled_transport_scenarios.rs"
_ESTIMATE = "crates/antecedent-estimate/src/transport_scenarios.rs"
_GRID_OWNER = "antecedent::PreparedStudy<antecedent::analysis::TransportGridState>"
_DEFERRED_OWNER = "antecedent::analysis::DeferredTransportGrid"
_SCENARIO_OWNER = "antecedent::PreparedTransportScenarios"
_COMPILED_OWNER = "antecedent::analysis::compiled_transport_scenarios::CompiledTransportScenarios"
_BUILDER = "antecedent::StudyBuilder"


def _normalize(body: str) -> str:
    return _compact(body).replace(",)", ")").replace(",}", "}")


def _local(root, source: str, name: str) -> str:
    rust, items = rust_items(root / source)
    bodies = [rust.skeleton[item.body[0] + 1:item.body[1] - 1]
              for item in items if item.kind == "fn" and item.name == name]
    return bodies[0] if len(bodies) == 1 else ""


def _ordered(body: str, *parts: str) -> bool:
    body = _normalize(body)
    for part in parts:
        where = body.find(part)
        if where < 0:
            return False
        body = body[where + len(part):]
    return True


def _safe(body: str, allowed: str, macros: set[str] | None = None) -> bool:
    return (
        bool(body)
        and not re.search(r"\b(?:fn|unsafe|break|continue)\b", lex(body).skeleton)
        and _macros_allowed(body, macros or set())
        and _calls(body) <= set(allowed.split())
    )


def _grid_builder(root) -> bool:
    compile_points = _normalize(_local(root, _GRID, "compile_grid"))
    build = _local(root, _GRID, "build_grid")
    provider = _local(root, _GRID, "grid_provider_data")
    return (
        compile_points ==
        "letlimits=ExactEvaluationLimits{operations:query.limits.operations/query.at.len()/8,"
        "depth:query.limits.depth};query.at.iter().map(|at|{matchantecedent_estimate::"
        "prepare_exact_transport(&query.functional,data.clone(),at.clone(),limits,ctx){"
        "Ok(plan)=>Ok(Ok(Arc::new(plan))),Err(error)=>local_failure(error,&query.functional)"
        ".map(Err)}}).collect()"
        and _safe(build, """
            .and_then .checked_add .checked_mul .collect .into .is_none .is_some_and .iter .len
            .map .map_or .ok_or_else .try_fold Err EvidenceCatalogWire::from_catalog NodeRef::Static
            Ok RetainedGridData::Statistical SharedProof::of Some TransportProofWire::from_checked
            Vec::new antecedent_io::admg_to_wire bytes.checked_add bytes.checked_mul compile_grid
            ctx.cache_policy.max_bytes.is_none ctx.memory_limit_bytes ctx.rng.master_seed data.laws
            data.with_shared_factor_cache err graph.nodes grid_reasoning input.as_ref law.probabilities
            query.at.iter query.at.len query.diagram.causal_graph query.diagram.selection_targets
            query.functional.catalog query.functional.derivation u64::try_from v.raw
        """, {"matches", "vec"})
        and _normalize(build).endswith(
            "Ok(PreparedStudy{state:TransportGridState{query,proof,input:Some(input),data,"
            "seed:ctx.rng.master_seed(),template,plans,retention:Vec::new()}})"
        )
        and "letplans=compile_grid(&query,&data,ctx)?;" in _normalize(build)
        and _safe(provider, """
            .any .iter .map .map_err Err Ok RetainedGridData::Exact RetainedGridData::Statistical
            Some StatisticalOptionsWire::from_options antecedent_estimate::empirical_table::assemble_grid_point_laws
            antecedent_estimate::statistical_transport::check_statistical_resources data.clone data.laws
            err input.samples.iter l.origin
        """, {"vec"})
        and _ordered(provider,
                     "antecedent_estimate::statistical_transport::check_statistical_resources(",
                     "antecedent_estimate::empirical_table::assemble_grid_point_laws(input,&query.functional,options,ctx)")
    )


def _deferred_builder(root) -> bool:
    body = _local(root, _DEFERRED, "compile_retained")
    return (
        _safe(body, """
            .any .iter .map_err .query Arc::default Arc::new Err Ok RetainedGridData::Exact
            RetainedGridData::Statistical SampleSummary::from_sample Some
            antecedent_estimate::statistical_transport::check_statistical_resources
            antecedent_identify::verify_classical_transport ctx.acquire_admission ctx.rng.master_seed
            data.laws err input.as_ref law.origin query.functional.derivation
            super::super::statistical::check_deferred_cancel super::super::statistical::retained_input_bytes
            super::super::statistical::retained_law_bytes validate_grid
        """)
        and _ordered(body,
                     "check_deferred_cancel(ctx)?;",
                     "antecedent_identify::verify_classical_transport(&query.diagram,",
                     "validate_grid(&query.functional,&query.at,query.limits,ctx)?;",
                     "ctx.acquire_admission(0,bytes)",
                     "check_deferred_cancel(ctx)?;",
                     "Ok(Self{query,input,seed:ctx.rng.master_seed(),retention,cache:Arc::default()})")
    )


_GRID_ENTRY = {
    "transport_grid": (
        "antecedent_identify::verify_classical_transport(",
        "validate_grid(&query.functional,&query.at,query.limits,ctx)?;",
        "letinput=retain_grid_input(input)?;",
        "let(data,samples,options)=grid_provider_data(&input,&query,ctx)?;",
        "build_grid(query,input,data,samples,options,ctx)",
    ),
    "defer_execution": (
        "self.state.input.as_ref().ok_or_else(",
        "frozen.rng=antecedent_core::RngFactory::from_seed(seed);",
        "DeferredTransportGrid::compile_retained(self.state.query.clone(),Arc::clone(input),"
        "self.state.retention.first().cloned(),&frozen)",
    ),
    "deferred_snapshot": (
        "letcatalog=rebind_snapshots(query.functional.catalog(),",
        ".bind_catalog_with_context_kernel(&catalog,",
        "ifshape!=super::statistical::statistical_shape_wires(self.state.template.laws.clone())?",
        "frozen.rng=antecedent_core::RngFactory::from_seed(self.state.seed);",
        "DeferredTransportGrid::compile(query,input,&frozen)",
    ),
    "rebind_assignments": (
        "query.at=at;", "validate_grid(&query.functional,&query.at,query.limits,ctx)?;",
        "frozen.rng=antecedent_core::RngFactory::from_seed(self.state.seed);",
        "letmutbranch=build_grid(query,Arc::clone(input),self.state.data.clone(),"
        "self.state.template.samples.clone(),self.state.template.options.clone(),&frozen)?;",
        "branch.state.retention.extend(self.state.retention.clone());Ok(branch)",
    ),
    "replace_snapshot": ("letcandidate=self.replacement(input,ctx)?;*self=candidate;Ok(())",),
}
_GRID_CALLS = """
    .bind_catalog_with_context_kernel .chain .cloned .collect .filter .iter .map .map_err .ok_or_else
    Arc::clone DeferredTransportGrid::compile DeferredTransportGrid::compile_retained Err Ok Some .query
    StatisticalOptionsWire::from_options TransportGridData::Exact TransportGridData::Statistical
    antecedent_core::RngFactory::from_seed antecedent_identify::verify_classical_transport
    branch.state.retention.extend build_grid ctx.clone data.laws err grid_provider_data law.regime
    query.functional.catalog query.functional.derivation raw.samples.iter raw.supplied.iter rebind_snapshots
    retain_grid_input sample.snapshot_identity.as_ref self.replacement self.state.data.clone
    self.state.input.as_ref self.state.query.clone self.state.retention.clone self.state.retention.first
    self.state.template.laws.clone self.state.template.options.clone self.state.template.samples.clone
    super::statistical::declared_statistical_shape super::statistical::statistical_shape_wires validate_grid
"""

_DEFERRED_ENTRY = {
    "compile": ("Self::compile_retained(query,retain_grid_input(input)?,None,ctx)",),
    "rebind": (
        "check_deferred_cancel(ctx)?;",
        "validate_grid(&self.query.functional,&at,self.query.limits,ctx)?;",
        "letmutbranch=self.clone();branch.query.at=at;Ok(branch)",
    ),
    "bind_snapshot": (
        "letinput=retain_grid_input(input)?;",
        "ifshape(&input)?!=shape(&self.input)?",
        "ifold==new",
        "letcatalog=rebind_snapshots(query.functional.catalog(),",
        ".bind_catalog_with_context_kernel(&catalog,",
        "frozen.rng=antecedent_core::RngFactory::from_seed(self.seed);",
        "Self::compile_retained(query,input,None,&frozen)",
    ),
    "with_seed": (
        "frozen.rng=antecedent_core::RngFactory::from_seed(seed);",
        "letmutbranch=Self::compile_retained(self.query.clone(),Arc::clone(&self.input),"
        "Some(Arc::clone(&self.retention)),&frozen)?;",
        "ifseed==self.seed{branch.cache=Arc::clone(&self.cache);}Ok(branch)",
    ),
    "materialize": (
        "check_deferred_cancel(ctx)?;", "self.retention.observe_current();",
        "frozen.rng=antecedent_core::RngFactory::from_seed(self.seed);",
        "letprovider=self.cache.materialize(ctx,||{",
        "ctx.acquire_admission(0,bytes)",
        "let(data,samples,options)=grid_provider_data(&self.input,&self.query,&frozen)?;",
        "retained_law_bytes(&data)?>bytes",
        "letmutprepared=build_grid(self.query.clone(),Arc::clone(&self.input),provider.data,"
        "provider.samples,provider.options,&frozen)?;",
        "prepared.state.retention=vec![Arc::clone(&self.retention),provider.retention];",
        "check_deferred_cancel(ctx)?;Ok(prepared)",
    ),
}
_DEFERRED_CALLS = """
    .bind_catalog_with_context_kernel .chain .collect .filter .iter .map .map_err Arc::clone Arc::new Err Ok
    RetainedGridData::Exact RetainedGridData::Statistical Self::compile_retained Some
    antecedent_core::RngFactory::from_seed build_grid ctx.acquire_admission ctx.clone data.laws err
    grid_provider_data input.as_ref law.regime query.functional.catalog query.functional.derivation
    raw.samples.iter raw.supplied.iter rebind_snapshots retain_grid_input sample.snapshot_identity.as_ref
    self.cache.materialize self.clone self.input.as_ref self.query.clone self.retention.observe_current shape
    super::super::statistical::check_deferred_cancel super::super::statistical::declared_provider_bytes
    super::super::statistical::declared_statistical_shape super::super::statistical::retained_law_bytes
    super::super::statistical::statistical_shape_wires validate_grid
"""


def _replacement(root) -> bool:
    body = _local(root, _GRID, "replacement")
    return (
        _safe(body, """
            .bind_catalog .chain .collect .filter .iter .map .map_err Err Ok StudyBuilder::transport_grid
            TransportGridData::Exact TransportGridData::Statistical antecedent_core::RngFactory::from_seed
            antecedent_io::to_cbor axes.sort_by_key ctx.clone data.laws data.samples.iter data.supplied.iter
            err interventions.sort_by_key l.regime law.axes.clone law.interventions.clone law.origin.as_str
            law.population.as_str laws.iter query.functional.catalog query.functional.derivation
            rebind_snapshots rows.sort s.snapshot_identity.as_ref self.state.query.clone shape
        """, {"format"})
        and _ordered(body,
                     "letcatalog=rebind_snapshots(query.functional.catalog(),",
                     "frozen.rng=antecedent_core::RngFactory::from_seed(self.state.seed);",
                     "letcandidate=StudyBuilder::transport_grid(query,input,&frozen)?;",
                     "ifshape(&candidate.state.template.laws)?!=shape(&self.state.template.laws)?",
                     "ifcandidate.state.template.options!=self.state.template.options",
                     "Ok(candidate)")
    )


def _grid_replay(root, index, body: str) -> bool:
    read = _local(root, _GRID, "read_grid_wire")
    premises = _local(root, _GRID, "rebuild_grid_premises")
    verify = _local(root, _GRID, "verify_grid_points")
    return (
        _grid_builder(root)
        and _safe(body, """
            .any .collect .len .map .zip Arc::new Err GridPointWire::Exact GridPointWire::Statistical
            GridPointWire::Unavailable Ok RetainedGridData::Exact SharedProof::of Some Vec::new
            a.entries at.iter b.len bytes.clear compile_grid data.clone err points.iter read_grid_wire
            rebuild_grid_premises request std::mem::take verify_grid_points wire.at.iter wire.clone
        """)
        and _ordered(body,
                     "let(wire,artifact_id)=read_grid_wire(bytes,limits,ctx)?;",
                     "let(diagram,functional,data)=rebuild_grid_premises(&wire,limits,ctx)?;",
                     "letpoints=verify_grid_points(&wire,&at,&functional,&data,ctx)?;",
                     "ifwire.version==2&&points.iter().map(point_evidence).collect::<Result<Vec<_>,_>>()?!=wire.point_evidence"
                     '{returnErr(err(""));}',
                     "letplans=compile_grid(&query,&data,ctx)?;",
                     "Ok((PreparedStudy{state},TransportGridResult{points,identity:artifact_id,wire,retention:Vec::new()}))")
        and _safe(read, """
            .into .is_some_and Err Ok antecedent_io::from_cbor
            antecedent_io::transport_certificate::read_bounded_transport_artifact
            antecedent_io::transport_grid_wire::grid_identity antecedent_io::wire::ArtifactKind::Other
            artifact.sections.len bytes.len check_grid_variable_names ctx.cancellation.is_cancelled
            ctx.memory_limit_bytes err grid_reasoning wire.at.is_empty wire.at.len wire.nodes.len
            wire.point_evidence.is_empty wire.point_evidence.len wire.points.len
        """, {"matches"})
        and _ordered(read,
                     "read_bounded_transport_artifact(bytes,ctx)?;",
                     "if!matches!(wire.version,1|2)",
                     "||wire.operations>limits.operations||wire.depth>limits.depth",
                     "check_grid_variable_names(&wire.variable_names,wire.nodes.len())?;",
                     'ifantecedent_io::transport_grid_wire::grid_identity(&wire)?!=artifact.manifest.artifact_id{returnErr(err(""));}',
                     "Ok((wire,artifact.manifest.artifact_id))")
        and _safe(premises, """
            .any .entries .iter .len .map .map_err Err ExactTransportData::try_new Ok Some a.len
            antecedent_estimate::empirical_table::validate_options data.laws err law.origin
            options.to_options proof.bind_catalog_with_context_kernel rebuild_checked_proof request
            super::statistical::validate_sample_summaries validate_grid wire.at.iter wire.catalog.to_catalog
            wire.laws.iter wire.options.is_some wire.samples.is_empty
        """)
        and _ordered(premises,
                     "let(diagram,proof)=rebuild_checked_proof(",
                     "letcatalog=wire.catalog.to_catalog()?;",
                     "letfunctional=proof.bind_catalog_with_context_kernel(&catalog,",
                     "validate_grid(&functional,",
                     "letdata=ExactTransportData::try_new(",
                     "validate_sample_summaries(&wire.samples,&data,&catalog)?;",
                     "ifwire.statistical!=wire.options.is_some()",
                     "Ok((diagram,functional,data))")
        and _safe(verify, """
            .and_then .collect .filter .map .ok_or_else .zip Box::new Err GridPointWire::Exact
            GridPointWire::Statistical GridPointWire::Unavailable Ok TransportGridPoint::Exact
            TransportGridPoint::Statistical TransportGridPoint::Unavailable Vec::new a.clone
            antecedent_estimate::prepare_exact_transport antecedent_io::from_cbor antecedent_io::to_cbor
            at.clone at.iter consume data.clone err evaluated.err expected.to_failure law_set
            local_failure plan.evaluate points.push wire.at.iter wire.at.len
        """, {"matches"})
        and _ordered(verify,
                     ".and_then(|plan|plan.evaluate(ctx));",
                     'ifactual!=expected.to_failure(){returnErr(err(""));}',
                     "ifantecedent_io::to_cbor(&binding.proof)?!=antecedent_io::to_cbor(&wire.proof)?"
                     "||binding.catalog!=wire.catalog||law_set(&binding.laws)?!=law_set(&wire.laws)?"
                     '||&binding.request!=values{returnErr(err(""));}',
                     "GridPointWire::Exact(_)if!wire.statistical=>{let(study,result)="
                     "PreparedStudy::<ExactPreparedState>::consume(bytes,point_limits,ctx)?;",
                     "GridPointWire::Statistical(_)ifwire.statistical=>{ifbinding.grid!=executable"
                     "||binding.samples!=wire.samples||binding.options!=wire.options||binding.seed!=wire.seed"
                     '{returnErr(err(""));}',
                     "let(study,result)=PreparedStudy::<StatisticalPreparedState>::consume(bytes,point_limits,ctx)?;",
                     '_=>returnErr(err(""))',
                     "Ok(points)")
        and _point_consumers(root, index)
    )


def _point_consumers(root, index) -> bool:
    for mode in ("Exact", "Statistical"):
        owner = f"antecedent::PreparedStudy<antecedent::{mode}PreparedState>"
        source = _ANALYSIS + mode.lower() + ".rs"
        wrapper = _definition_body(root, index, owner + "::consume", source)
        if _normalize(wrapper) != (
            "Self::consume_named(bytes,limits,ctx).map(|(prepared,result,_)|(prepared,result))"
        ):
            return False
        consume = _definition_body(root, index, owner + "::consume_named", source)
        if re.search(r"\b(?:gate_program|require_decided|begin_publication|estimate|estimate_retained|execute)"
                     r"\s*\(", consume):
            return False
        if mode == "Exact":
            if not _ordered(consume,
                            "ifprepared.state.identities!=wire.identities",
                            "letresult=prepared.evaluate_retained(ctx)?;",
                            "ifsupport_wire(&result)!=wire.support",
                            "||atoms!=wire.atoms||result.distribution.probabilities.as_ref()!=wire.probabilities",
                            "Ok((prepared,result,wire.variable_names))"):
                return False
        elif not _ordered(consume,
                          "ifprepared.state.identities!=wire.identities",
                          "letpoint=antecedent_estimate::evaluate_exact_transport(",
                          "ifatoms!=wire.atoms||point.probabilities.as_ref()!=wire.probabilities.as_slice()",
                          "letestimate=validate_uncertainty(&wire,point.clone(),&prepared)?;",
                          "letbayesian_estimate=validate_bayesian_posterior(",
                          "Ok((prepared,result,wire.variable_names))"):
            return False
    return True


_SCENARIO_BUILD = (
    "letEvidenceSearch{catalog,budget}=search;"
    "letdecision=decide(set,&query.into(),&catalog,budget,ctx)?;"
    "letinner=prepare_transport_scenarios(decision,data,request,limits,ctx).map_err(estimate_err)?;"
    "Ok(PreparedTransportScenarios{inner,catalog})"
)
_SCENARIO_ENTRY = {
    "transport_scenarios": _SCENARIO_BUILD,
    "conditional_transport_scenarios": _SCENARIO_BUILD,
    "transport_scenarios_empirical": (
        "letEvidenceSearch{catalog,budget}=search;letEmpiricalScenarioInput{input,max_joint_cells}=empirical;"
        "letmutinput=input;super::statistical::canonicalize_input(&mutinput)?;"
        "letdecision=decide(set,&query.into(),&catalog,budget,ctx)?;"
        "letinner=prepare_empirical_transport_scenarios(decision,input,max_joint_cells,request,limits,ctx)"
        ".map_err(estimate_err)?;Ok(PreparedTransportScenarios{inner,catalog})"
    ),
    "refresh": "Ok(Self{inner:self.inner.refresh(data,ctx).map_err(estimate_err)?,..self.clone()})",
    "refresh_empirical": (
        "letmutinput=input;super::statistical::canonicalize_input(&mutinput)?;"
        "letinner=self.inner.refresh_empirical(input,max_joint_cells,ctx).map_err(estimate_err)?;"
        "Ok(Self{inner,..self.clone()})"
    ),
}
_COMPILED_ENTRY = {
    "refresh": ("crate::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile("
                "self.prepared.refresh(data,ctx)?)"),
    "refresh_empirical": (
        "crate::analysis::compiled_transport_scenarios::CompiledTransportScenarios::compile("
        "self.prepared.refresh_empirical(input,max_joint_cells,ctx)?)"
    ),
}


def _scenario_builder(root) -> bool:
    decide = _local(root, _SCENARIOS, "decide")
    prepare = _local(root, _ESTIMATE, "prepare_transport_scenarios")
    empirical = _local(root, _ESTIMATE, "prepare_empirical_transport_scenarios")
    return (
        _safe(decide, """
            .map_err antecedent_io::admg_conditional_transport_artifact::admg_conditional_identification_error
            decide_scenario_question error.into question.is_conditional set.check_catalog set.check_question
        """)
        and _ordered(decide,
                     "set.check_catalog(catalog).map_err(scenario_refusal)?;",
                     "set.check_question(question).map_err(scenario_refusal)?;",
                     "decide_scenario_question(set,question,catalog,budget,ctx).map_err(")
        and _normalize(prepare) ==
        "check_schema(&decision,&data,&request)?;"
        "ifdecision.question.is_conditional()&&data.laws().iter().any(|law|law.empirical_counts().is_some()){"
        "require_conditional_counts_supported(ctx)?;}"
        "letplans=compile_all(&decision,&data,&request,limits,ctx)?;"
        "Ok(PreparedScenarioSet{decision,data,empirical:None,request,limits,plans})"
        and _normalize(_local(root, _ESTIMATE, "compile_all")) ==
        "decision.decisions.iter().map(|d|match&d.outcome{"
        "ScenarioOutcome::Identified(functional)=>{compile_scenario(functional,data,request,limits,ctx)}"
        "ScenarioOutcome::ConditionalIdentified(functional)=>{compile_conditional(functional,data,request,limits,ctx)}"
        "_=>Ok(ScenarioPlan::NotIdentified)}).collect()"
        and _safe(empirical, """
            .clone Ok ScenarioOutcome::Identified antecedent_expr::ExactTransportData::try_new
            check_samples .crate::EmpiricalTableOptions::default crate::empirical_table::assemble_grid_point_laws
            decision.decisions.iter decision.question.is_conditional input.supplied.clone max_joint_cells.max
            prepare_transport_scenarios require_conditional_counts_supported Some Arc::new .find_map
        """)
        and _ordered(empirical,
                     "check_samples(&decision,&input)?;",
                     "bootstrap_replicates:0,",
                     "crate::empirical_table::assemble_grid_point_laws(&input,functional,&options,ctx)?",
                     "letmutprepared=prepare_transport_scenarios(decision,data,request,limits,ctx)?;",
                     "prepared.empirical=Some(Arc::new(input));Ok(prepared)")
    )


def _scenario_refresh(root, name: str) -> bool:
    args = "data" if name == "refresh" else "input,max_joint_cells"
    preparation = "prepare_transport_scenarios" if name == "refresh" else "prepare_empirical_transport_scenarios"
    return _normalize(_local(root, _ESTIMATE, name)) == (
        f"{preparation}(self.decision.clone(),{args},self.request.clone(),self.limits,ctx)"
    )


def _scenario_lowering(root) -> bool:
    from rust_execution_shared_publishers import _item_contents

    lower = _local(root, _COMPILED, "lower")
    return (
        _normalize(_item_contents(root, _COMPILED, "CompiledTransportScenarios", "compile")) ==
        "letlowered=lower(&prepared)?;Ok(CompiledTransportScenarios{prepared,lowered})"
        and _safe(lower, """
            .len .lower .saturating_mul Arc::from Vec::new data.laws encoded prepared.prepared
            question_digest set.data set.decision set.empirical_input set.limits set.plan_summary
            set.provider set.request source_digest
        """)
        and _ordered(lower,
                     "letquestion=encoded(PLAN_ID,",
                     "letsource=source_digest(data,set.empirical_input());",
                     "PointProgram{cell:ProgramCell::TransportScenarioSet,",
                     "question,source,source_role:EvidenceRole::JointScenarios,",
                     "claim:antecedent_contract::ClaimKind::Mixture}.lower()")
    )


def _entry(body, fragments, calls, macros=None):
    return (
        _safe(body, calls, macros)
        and _ordered(body, *fragments)
        and _normalize(body).endswith(fragments[-1])
    )


def classify_transport_preparation(root, index, fn, definition, body: str) -> dict | None:
    """Recognize only checked states and the independent grid consumer."""
    source, owner, name = definition.source, fn.impl_owner, fn.name
    if (source, owner, name) == (_GRID, _GRID_OWNER, "consume"):
        if _grid_replay(root, index, body):
            return dict(disposition="consumer", source=source,
                        witness="Rebuilds grid proof and retained point reports and verifies their bound evidence")
        return None

    if source == _GRID and (owner == (_BUILDER if name == "transport_grid" else _GRID_OWNER)):
        parts = _GRID_ENTRY.get(name)
        proven = (parts and _entry(body, parts, _GRID_CALLS, {"format"}) and _grid_builder(root)
                  and (name not in {"defer_execution", "deferred_snapshot"} or _deferred_builder(root))
                  and (name != "replace_snapshot" or _replacement(root)))
    elif source == _DEFERRED and owner == _DEFERRED_OWNER:
        parts = _DEFERRED_ENTRY.get(name)
        proven = (parts and _entry(body, parts, _DEFERRED_CALLS, {"format", "vec"}) and _deferred_builder(root)
                  and (name != "materialize" or _grid_builder(root)))
    elif source == _SCENARIOS and owner == (_SCENARIO_OWNER if name.startswith("refresh") else _BUILDER):
        proven = (_normalize(body) == _SCENARIO_ENTRY.get(name)
                  and _scenario_builder(root)
                  and (not name.startswith("refresh") or _scenario_refresh(root, name)))
    elif source == _COMPILED and owner == _COMPILED_OWNER:
        proven = (_normalize(body) == _COMPILED_ENTRY.get(name)
                  and _normalize(_local(root, _SCENARIOS, name)) == _SCENARIO_ENTRY.get(name)
                  and _scenario_builder(root) and _scenario_refresh(root, name) and _scenario_lowering(root))
    else:
        proven = False
    if proven:
        return dict(disposition="prepared", source=source,
                    witness="Validates and retains checked transport declarations or compiled point plans")
    return None
