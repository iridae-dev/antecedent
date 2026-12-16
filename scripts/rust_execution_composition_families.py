"""Verify exact publication boundaries of shared Rust decision and composition families."""

from __future__ import annotations

from _rust_digest import pin
from rust_execution_shared_publishers import _digest, _entry_contents, _item_contents


def classify_composition_families(root, fn, definition, body):
    """Resolve only the reviewed concrete entry and its exact shared helpers."""
    if not body:
        return None
    evidence = _ENTRIES.get((definition.source, fn.impl_owner, fn.name))
    if evidence is None:
        return None
    fingerprint, dependencies, disposition, witness = evidence
    try:
        if _digest(_entry_contents(definition, root)) != fingerprint:
            return None
        for key in dependencies:
            source, owner, method, expected = _HELPERS[key]
            if _digest(_item_contents(root, source, owner, method)) != expected:
                return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)






_ANALYSIS = "crates/antecedent/src/analysis/"

_HELPERS = {
    'ProgramPublication.family_step': (
        'crates/antecedent/src/analysis/program_handle.rs', 'ProgramPublication', 'family_step',
        pin("composition_families.program_handle.ProgramPublication.family_step"),
    ),
    'ProgramPublication.finish': (
        'crates/antecedent/src/analysis/program_handle.rs', 'ProgramPublication', 'finish',
        pin("composition_families.program_handle.ProgramPublication.finish"),
    ),
    'ProgramPublication.finish_with': (
        'crates/antecedent/src/analysis/program_handle.rs', 'ProgramPublication', 'finish_with',
        pin("composition_families.program_handle.ProgramPublication.finish_with"),
    ),
    'ProgramPublication.finish_without_interval': (
        'crates/antecedent/src/analysis/program_handle.rs', 'ProgramPublication', 'finish_without_interval',
        pin("composition_families.program_handle.ProgramPublication.finish_without_interval"),
    ),
    'enter_lowered_program': (
        _ANALYSIS + 'supplied_terminal.rs', None, 'enter_lowered_program',
        pin("composition_families.supplied_terminal.enter_lowered_program"),
    ),
    'enter_lowered': (
        _ANALYSIS + 'supplied_terminal.rs', None, 'enter_lowered',
        pin("composition_families.supplied_terminal.enter_lowered"),
    ),
    'PreparedFamily.new': (
        _ANALYSIS + 'supplied_terminal.rs', 'PreparedFamily', 'new',
        pin("composition_families.supplied_terminal.PreparedFamily.new"),
    ),
    'PreparedFamily.enter': (
        _ANALYSIS + 'supplied_terminal.rs', 'PreparedFamily', 'enter',
        pin("composition_families.supplied_terminal.PreparedFamily.enter"),
    ),
    'FamilyPublication.finish_without_interval': (
        _ANALYSIS + 'supplied_terminal.rs', 'FamilyPublication', 'finish_without_interval',
        pin("composition_families.supplied_terminal.FamilyPublication.finish_without_interval"),
    ),
    'FamilyPublication.returned': (
        _ANALYSIS + 'supplied_terminal.rs', 'FamilyPublication', 'returned',
        pin("composition_families.supplied_terminal.FamilyPublication.returned"),
    ),
    'gate_with_decision': (
        _ANALYSIS + 'program_handle.rs', None, 'gate_with_decision',
        pin("composition_families.program_handle.gate_with_decision"),
    ),
    'execute_routes': (
        _ANALYSIS + 'evidence_plan.rs', None, 'execute_routes',
        pin("composition_families.evidence_plan.execute_routes"),
    ),
    'route_question': (
        _ANALYSIS + 'evidence_plan.rs', None, 'route_question',
        pin("composition_families.evidence_plan.route_question"),
    ),
    'prepare_over_routes': (
        _ANALYSIS + 'evidence_plan.rs', None, 'prepare_over_routes',
        pin("composition_families.evidence_plan.prepare_over_routes"),
    ),
    'run_ranking': (
        _ANALYSIS + 'design_ranking.rs', None, 'run_ranking',
        pin("composition_families.design_ranking.run_ranking"),
    ),
    'run_study_evaluation': (
        _ANALYSIS + 'design_ranking.rs', None, 'run_study_evaluation',
        pin("composition_families.design_ranking.run_study_evaluation"),
    ),
    'Prepared.enter_valuations': (
        _ANALYSIS + 'design_ranking.rs', 'Prepared', 'enter_valuations',
        pin("composition_families.design_ranking.Prepared.enter_valuations"),
    ),
    'publish_valuations': (
        _ANALYSIS + 'design_ranking.rs', None, 'publish_valuations',
        pin("composition_families.design_ranking.publish_valuations"),
    ),
    'prepare': (
        _ANALYSIS + 'design_ranking.rs', None, 'prepare',
        pin("composition_families.design_ranking.prepare"),
    ),
    'prepare_for_study': (
        _ANALYSIS + 'design_ranking.rs', None, 'prepare_for_study',
        pin("composition_families.design_ranking.prepare_for_study"),
    ),
    'split_question': (
        _ANALYSIS + 'sample_split_analysis.rs', None, 'split_question',
        pin("composition_families.sample_split_analysis.split_question"),
    ),
    'discover_part': (
        _ANALYSIS + 'sample_split_analysis.rs', None, 'discover_part',
        pin("composition_families.sample_split_analysis.discover_part"),
    ),
    'PreparedSplitDiscovery.new': (
        _ANALYSIS + 'sample_split_analysis.rs', 'PreparedSplitDiscovery', 'new',
        pin("composition_families.sample_split_analysis.PreparedSplitDiscovery.new"),
    ),
    'enter_family': (
        'crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family',
        pin("composition_families.supplied_terminal.rs.enter_family"),
    ),
    'FamilyPublication.finish': (
        'crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish',
        pin("composition_families.supplied_terminal.rs.FamilyPublication.finish"),
    ),
    'begin_publication': (
        'crates/antecedent/src/support/unit.rs', None, 'begin_publication',
        pin("composition_families.unit.rs.begin_publication"),
    ),
    'nested_family': (
        _ANALYSIS + 'supplied_terminal.rs', None, 'nested_family',
        pin("composition_families.supplied_terminal.rs.nested_family"),
    ),
    'chain.execute_terminal': (
        _ANALYSIS + 'propagation_chain.rs', 'PropagationChainPlan', 'execute_terminal',
        pin("composition_families.PropagationChainPlan.execute_terminal"),
    ),
    'chain.execute_graph': (
        _ANALYSIS + 'propagation_chain.rs', 'PropagationChainPlan', 'execute_graph',
        pin("composition_families.PropagationChainPlan.execute_graph"),
    ),
    'finish': (
        'crates/antecedent/src/support/unit.rs', 'UnitPublication', 'finish',
        pin("composition_families.unit.rs.UnitPublication.finish"),
    ),
    'choice_operating_characteristics': (
        'crates/antecedent-estimate/src/choice_inference.rs', None, 'choice_operating_characteristics',
        pin("composition_families.choice_inference.rs.choice_operating_characteristics"),
    ),
    'rank_studies_with_context': (
        'crates/antecedent-design/src/choice_evsi.rs', None, 'rank_studies_with_context',
        pin("composition_families.choice_evsi.rs.rank_studies_with_context"),
    ),
    'rank_hierarchical_studies': (
        'crates/antecedent-design/src/choice_evsi.rs', None, 'rank_hierarchical_studies',
        pin("composition_families.choice_evsi.rs.rank_hierarchical_studies"),
    ),
    'combine_numeric': (
        _ANALYSIS + 'evidence_ledger.rs', 'EvidenceLedgerSession', 'combine_numeric',
        pin("composition_families.EvidenceLedgerSession.combine_numeric"),
    ),
    'admit_chain_dependency': (
        _ANALYSIS + 'propagation_chain_decision.rs', None, 'admit_chain_dependency',
        pin("composition_families.admit_chain_dependency"),
    ),
    'ChainDecisionPlan.execute_within_program': (
        _ANALYSIS + 'propagation_chain_decision.rs', 'ChainDecisionPlan', 'execute_within_program',
        pin("composition_families.ChainDecisionPlan.execute_within_program"),
    ),
    'ChainDecisionPlan.finish_decision': (
        _ANALYSIS + 'propagation_chain_decision.rs', 'ChainDecisionPlan', 'finish_decision',
        pin("composition_families.ChainDecisionPlan.finish_decision"),
    ),
    'ChainDecisionNode.evaluate': (
        _ANALYSIS + 'propagation_chain_decision.rs', 'ChainDecisionNode', 'evaluate',
        pin("composition_families.ChainDecisionNode.evaluate"),
    ),
    'ChainRobustDecisionPlan.execute_within_program': (
        _ANALYSIS + 'propagation_chain_robust_decision.rs', 'ChainRobustDecisionPlan', 'execute_within_program',
        pin("composition_families.ChainRobustDecisionPlan.execute_within_program"),
    ),
    'ChainRobustDecisionPlan.score_chain': (
        _ANALYSIS + 'propagation_chain_robust_decision.rs', 'ChainRobustDecisionPlan', 'score_chain',
        pin("composition_families.ChainRobustDecisionPlan.score_chain"),
    ),
    'evaluate_for_evidence_plan': (
        _ANALYSIS + 'design_ranking.rs', None, 'evaluate_for_evidence_plan',
        pin("composition_families.evaluate_for_evidence_plan"),
    ),
    'plan_over_routes': (
        _ANALYSIS + 'evidence_plan.rs', None, 'plan_over_routes',
        pin("composition_families.plan_over_routes"),
    ),
    'failure': (
        _ANALYSIS + 'evidence_plan.rs', 'PreparedStudy', 'failure',
        pin("composition_families.PreparedStudy.failure"),
    ),
    'retained_failure': (
        _ANALYSIS + 'evidence_plan.rs', 'Study', 'retained_failure',
        pin("composition_families.Study.retained_failure"),
    ),
    'evaluate_prepared': (
        _ANALYSIS + 'design_ranking.rs', None, 'evaluate_prepared',
        pin("composition_families.evaluate_prepared"),
    ),
    'seal_prepared': (
        _ANALYSIS + 'design_ranking.rs', None, 'seal_prepared',
        pin("composition_families.seal_prepared"),
    ),
    'capture': (
        'crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture',
        pin("composition_families.trace.rs.DeferredPublications.capture"),
    ),
    'CompiledEvsiProgram.execute': (
        _ANALYSIS + 'execute/compile_decision_program.rs', 'CompiledEvsiProgram', 'execute',
        pin("composition_families.CompiledEvsiProgram.execute"),
    ),
    'rank_designs': (
        'crates/antecedent/src/design.rs', None, 'rank_designs',
        pin("composition_families.design.rs.rank_designs"),
    ),
    'preview_design_rank': (
        'crates/antecedent/src/design.rs', None, 'preview_design_rank',
        pin("composition_families.design.rs.preview_design_rank"),
    ),
    'remap_ranking': (
        'crates/antecedent/src/design.rs', None, 'remap_ranking',
        pin("composition_families.design.rs.remap_ranking"),
    ),
    'require_rankable_contract': (
        'crates/antecedent/src/design.rs', None, 'require_rankable_contract',
        pin("composition_families.design.rs.require_rankable_contract"),
    ),
    'rank_designs_bound': (
        'crates/antecedent/src/design.rs', None, 'rank_designs_bound',
        pin("composition_families.design.rs.rank_designs_bound"),
    ),
    'verified_unlocks': (
        'crates/antecedent-design/src/candidate_generation.rs', None, 'verified_unlocks',
        pin("composition_families.candidate_generation.rs.verified_unlocks"),
    ),
    'remap_ranked': (
        'crates/antecedent/src/design.rs', None, 'remap_ranked',
        pin("composition_families.design.rs.remap_ranked"),
    ),
    'estimate': (
        _ANALYSIS + 'prepared/estimate.rs', 'PreparedStudy', 'estimate',
        pin("composition_families.PreparedStudy.estimate"),
    ),
    'admit_mechanism_selection': (
        'crates/antecedent/src/gcm.rs', None, 'admit_mechanism_selection',
        pin("composition_families.gcm.rs.admit_mechanism_selection"),
    ),
    'fit_gcm_internal': (
        'crates/antecedent/src/gcm.rs', None, 'fit_gcm_internal',
        pin("composition_families.gcm.rs.fit_gcm_internal"),
    ),
    'fit_with_registry': (
        'crates/antecedent/src/gcm.rs', None, 'fit_with_registry',
        pin("composition_families.gcm.rs.fit_with_registry"),
    ),
    'fit_gcm_counterfactual_internal': (
        'crates/antecedent/src/gcm.rs', None, 'fit_gcm_counterfactual_internal',
        pin("composition_families.gcm.rs.fit_gcm_counterfactual_internal"),
    ),
    'fit_gcm_with_internal': (
        'crates/antecedent/src/gcm.rs', None, 'fit_gcm_with_internal',
        pin("composition_families.gcm.rs.fit_gcm_with_internal"),
    ),
    'admit_callback_publication': (
        _ANALYSIS + 'provider_callbacks.rs', None, 'admit_callback_publication',
        pin("composition_families.admit_callback_publication"),
    ),
    'plan_execution': (
        _ANALYSIS + 'provider_callbacks.rs', 'CallbackSession', 'plan_execution',
        pin("composition_families.CallbackSession.plan_execution"),
    ),
    'invoke_and_accept': (
        _ANALYSIS + 'provider_callbacks.rs', 'CallbackSession', 'invoke_and_accept',
        pin("composition_families.CallbackSession.invoke_and_accept"),
    ),
    'CallbackSession.execute': (
        _ANALYSIS + 'provider_callbacks.rs', 'CallbackSession', 'execute',
        pin("composition_families.CallbackSession.execute"),
    ),
    'check_callback_connection': (
        _ANALYSIS + 'provider_callbacks.rs', None, 'check_callback_connection',
        pin("composition_families.check_callback_connection"),
    ),
    'estimate_analysis_effect_with_kind': (
        _ANALYSIS + 'sample_split_analysis.rs', 'SplitDiscovery', 'estimate_analysis_effect_with_kind',
        pin("composition_families.SplitDiscovery.estimate_analysis_effect_with_kind"),
    ),
    'se_kind': (
        _ANALYSIS + 'sample_split_analysis.rs', 'SplitSandwich', 'se_kind',
        pin("composition_families.SplitSandwich.se_kind"),
    ),
    'check_analysis_table': (
        _ANALYSIS + 'sample_split_analysis.rs', 'SplitDiscovery', 'check_analysis_table',
        pin("composition_families.SplitDiscovery.check_analysis_table"),
    ),
    'contract_on_part': (
        _ANALYSIS + 'sample_split_analysis.rs', None, 'contract_on_part',
        pin("composition_families.contract_on_part"),
    ),
    'table_roles': (
        _ANALYSIS + 'sample_split_effect.rs', None, 'table_roles',
        pin("composition_families.table_roles"),
    ),
    'split_effect.run': (
        'crates/antecedent-io/src/measured_inference/split_effect.rs', None, 'run',
        pin("composition_families.split_effect.rs.run"),
    ),
    'split_parent_set_effect.run': (
        'crates/antecedent-io/src/measured_inference/split_parent_set_effect.rs', None, 'run',
        pin("composition_families.split_parent_set_effect.rs.run"),
    ),
    'estimate_parent_set_effect_with_knowledge': (
        _ANALYSIS + 'sample_split_parent_set_effect.rs', None, 'estimate_parent_set_effect_with_knowledge',
        pin("composition_families.estimate_parent_set_effect_with_knowledge"),
    ),
}

_PROGRAM = (
    'nested_family', 'begin_publication', 'gate_with_decision', 'ProgramPublication.family_step',
    'ProgramPublication.finish', 'ProgramPublication.finish_with',
)
_FRESH = _PROGRAM + ('enter_family',)
_RETAINED = _PROGRAM + ('enter_lowered_program', 'enter_lowered')
_VALUATIONS = ('Prepared.enter_valuations', 'publish_valuations', 'FamilyPublication.returned',
               'FamilyPublication.finish', 'seal_prepared')
_RANKING = _VALUATIONS + ('run_ranking', 'evaluate_prepared')
_STUDY_RANKING = _VALUATIONS + ('run_study_evaluation', 'capture', 'CompiledEvsiProgram.execute')
_EVIDENCE = _VALUATIONS + ('execute_routes', 'route_question', 'evaluate_for_evidence_plan',
                            'evaluate_prepared')
_SPLIT = (
    'split_question', 'contract_on_part', 'discover_part',
    'FamilyPublication.finish_without_interval', 'ProgramPublication.finish_without_interval',
)

_ENTRIES = {
    (_ANALYSIS + 'evidence_plan.rs', 'antecedent::analysis::evidence_plan::PreparedEvidencePlan', 'run'): (
        pin("composition_families.PreparedEvidencePlan.run"),
        _RETAINED + _EVIDENCE + ('prepare_over_routes',),
        'computed',
        ('The retained program verifies repairs and evaluates any requested ranking before '
        'publishing the plan. The internal ranking cannot issue a sibling receipt.'),
    ),
    (_ANALYSIS + 'design_ranking.rs', 'antecedent::analysis::design_ranking::PreparedDesignRanking', 'run'): (
        pin("composition_families.PreparedDesignRanking.run"),
        _RETAINED + _RANKING + ('prepare',),
        'computed',
        ('The retained ranking evaluates its bound candidates and publishes valuations only '
        'after the artifact is sealed.'),
    ),
    (_ANALYSIS + 'design_ranking.rs', 'antecedent::analysis::design_ranking::PreparedStudyEvaluation', 'run'): (
        pin("composition_families.PreparedStudyEvaluation.run"),
        _RETAINED + _STUDY_RANKING + ('prepare_for_study',),
        'computed',
        ('The retained study ranking checks the current budget and cancellation, verifies '
        'the compiled EVSI identity and suppresses the private EVSI receipt.'),
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', 'antecedent::analysis::sample_split_analysis::PreparedSplitDiscovery', 'run'): (
        pin("composition_families.PreparedSplitDiscovery.run"),
        _RETAINED + _SPLIT + ('PreparedSplitDiscovery.new', 'PreparedFamily.new', 'PreparedFamily.enter'),
        'computed',
        ('The split program fits only the fixed discovery partition and publishes its retained '
        'result without an interval.'),
    ),
    (_ANALYSIS + 'choice_inference.rs', 'antecedent::ChoiceInferenceSession', 'operating_characteristics'): (
        pin("composition_families.48"),
        ('enter_family', 'FamilyPublication.finish', 'choice_operating_characteristics'),
        'computed',
        ('The checked choice contract supplies this exact procedure or ranking. Its distinct Rust '
        'unit admits and returns its own successful computation.'),
    ),
    (_ANALYSIS + 'choice_inference.rs', 'antecedent::ChoiceInferenceSession', 'rank_studies'): (
        pin("composition_families.49"),
        ('enter_family', 'FamilyPublication.finish', 'rank_studies_with_context'),
        'computed',
        ('The checked choice contract supplies this exact procedure or ranking. Its distinct Rust '
        'unit admits and returns its own successful computation.'),
    ),
    (_ANALYSIS + 'choice_inference.rs', 'antecedent::ChoiceInferenceSession', 'rank_hierarchical_studies'): (
        pin("composition_families.50"),
        ('enter_family', 'FamilyPublication.finish', 'rank_hierarchical_studies'),
        'computed',
        ('The checked choice contract supplies this exact procedure or ranking. Its distinct Rust '
        'unit admits and returns its own successful computation.'),
    ),
    (_ANALYSIS + 'evidence_ledger.rs', 'antecedent::EvidenceLedgerSession', 'pool_gaussian_studies'): (
        pin("composition_families.51"),
        ('enter_family', 'FamilyPublication.finish', 'combine_numeric'),
        'computed',
        'Equal-study Gaussian point pooling uses its own Rust owner; only the admitted and '
        'committed numeric combination returns.',
    ),
    (_ANALYSIS + 'propagation_chain_decision.rs', 'antecedent::analysis::ChainDecisionPlan', 'execute'): (
        pin("composition_families.52"),
        ('nested_family', 'begin_publication', 'FamilyPublication.finish', 'admit_chain_dependency',
         'ChainDecisionPlan.execute_within_program', 'chain.execute_terminal', 'chain.execute_graph',
         'ChainDecisionPlan.finish_decision', 'ChainDecisionNode.evaluate'),
        'computed',
        'The retained chain is an admitted prerequisite and publishes no child receipt. The '
        'distinct decision publisher returns only after its own scoring succeeds.',
    ),
    (_ANALYSIS + 'propagation_chain_robust_decision.rs', 'antecedent::analysis::ChainRobustDecisionPlan', 'execute'): (
        pin("composition_families.53"),
        ('enter_family', 'begin_publication', 'FamilyPublication.finish', 'admit_chain_dependency',
         'ChainRobustDecisionPlan.execute_within_program', 'chain.execute_terminal', 'chain.execute_graph',
         'ChainRobustDecisionPlan.score_chain'),
        'computed',
        'The retained chain is an admitted prerequisite and publishes no child receipt. The '
        'distinct decision publisher returns only after its own scoring succeeds.',
    ),
    (_ANALYSIS + 'evidence_plan.rs', None, 'plan_over_routes'): (
        pin("composition_families.54"),
        _FRESH + _EVIDENCE,
        'computed',
        'The admitted plan owns fresh theorem-checked structure repairs and optionally ranks '
        'their value. Ranking is internal and emits no unreturned sibling receipt.',
    ),
    (_ANALYSIS + 'evidence_plan.rs', 'antecedent::PreparedStudy', 'evidence_plan'): (
        pin("composition_families.55"),
        _FRESH + _EVIDENCE + ('plan_over_routes', 'failure'),
        'computed',
        'Reads the prepared identification failure and forwards the completed plan unchanged from '
        'its admitted plan publisher.',
    ),
    (_ANALYSIS + 'evidence_plan.rs', 'antecedent::Study', 'evidence_plan'): (
        pin("composition_families.56"),
        _FRESH + _EVIDENCE + ('plan_over_routes', 'retained_failure'),
        'computed',
        'Reads the lowered identification failure and forwards the completed plan unchanged from '
        'its admitted plan publisher.',
    ),
    (_ANALYSIS + 'design_ranking.rs', None, 'evaluate'): (
        pin("composition_families.57"),
        _FRESH + _RANKING,
        'computed',
        'The ranking artifact owner gates the Rust evaluator and records a return only after '
        'sealing succeeds.',
    ),
    (_ANALYSIS + 'design_ranking.rs', None, 'evaluate_for_study'): (
        pin("composition_families.58"),
        _FRESH + _STUDY_RANKING,
        'computed',
        'The ranking artifact owner gates the ranking and verifies the compiled EVSI identity. '
        'Its nested EVSI receipt is discarded; only the sealed artifact earns.',
    ),
    ('crates/antecedent/src/design.rs', None, 'rank_designs_bound'): (
        pin("composition_families.59"),
        ('enter_family', 'rank_designs', 'preview_design_rank', 'remap_ranking',
         'require_rankable_contract'),
        'computed',
        'The admitted contract-bound design ranking evaluates only eligible candidates, restores '
        'the declared order indices, and emits no receipt for an empty ranking.',
    ),
    (_ANALYSIS + 'contract.rs', 'antecedent::PreparedStudy', 'rank_designs_bound'): (
        pin("composition_families.60"),
        ('rank_designs_bound', 'rank_designs', 'preview_design_rank', 'enter_family',
         'require_rankable_contract'),
        'computed',
        'Forwards the Rust contract-bound ranker result with the prepared contract without '
        'changing scores or their ownership.',
    ),
    ('crates/antecedent/src/design.rs', None, 'rank_studies_bound'): (
        pin("composition_families.61"),
        ('enter_family', 'rank_designs', 'preview_design_rank', 'verified_unlocks',
         'remap_ranked', 'require_rankable_contract'),
        'computed',
        'The admitted repair-bound ranking derives unlocks from verified studies and emits only a '
        'nonempty result with original candidate indices.',
    ),
    (_ANALYSIS + 'source_evidence.rs', 'antecedent::analysis::source_evidence::SourceResolution', 'execute'): (
        pin("composition_families.62"),
        ('enter_family', 'FamilyPublication.finish', 'capture', 'estimate'),
        'consumer',
        'Historical preparation still runs its admissible check, but its publication is '
        'discarded. The read-only verification receipt records only an exact full-artifact source '
        'comparison.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm'): (
        pin("composition_families.63"),
        ('admit_mechanism_selection', 'begin_publication', 'finish', 'fit_gcm_internal',
         'fit_with_registry'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'standard registry. Internal fits call neutral computation.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm_counterfactual'): (
        pin("composition_families.64"),
        ('admit_mechanism_selection', 'begin_publication', 'finish',
         'fit_gcm_counterfactual_internal', 'fit_with_registry'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'heterogeneity-capable registry. Internal fits call neutral computation.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm_with'): (
        pin("composition_families.65"),
        ('admit_mechanism_selection', 'begin_publication', 'finish', 'fit_gcm_with_internal'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'declared registry and validation split. Internal fits call neutral computation.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm_polled'): (
        pin("composition_families.66"),
        ('admit_mechanism_selection', 'begin_publication', 'finish'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'declared or default registry with cancellation. Internal fits call neutral computation.',
    ),
    (_ANALYSIS + 'provider_callbacks.rs', 'antecedent::analysis::CallbackSession', 'execute'): (
        pin("composition_families.67"),
        ('begin_publication', 'admit_callback_publication', 'plan_execution', 'invoke_and_accept'),
        'computed',
        'Only the checked native callback protocol or exact identity-bound reuse policy can earn '
        "a receipt. The provider's returned quantities retain external standing.",
    ),
    (_ANALYSIS + 'provider_callbacks.rs', 'antecedent::analysis::CallbackSession', 'execute_for_consumer'): (
        pin("composition_families.68"),
        ('begin_publication', 'capture', 'admit_callback_publication', 'CallbackSession.execute',
         'check_callback_connection'),
        'computed',
        'Checks the output-to-consumer contract before invocation and returns exactly the checked '
        'connection and accepted external result.',
    ),
    (_ANALYSIS + 'provider_callbacks.rs', 'antecedent::analysis::CallbackSession', 'resume'): (
        pin("composition_families.69"),
        ('begin_publication', 'capture', 'admit_callback_publication', 'CallbackSession.execute'),
        'consumer',
        'The checked portable protocol validates the entire artifact and requires the actual '
        'compatible provider for a current answer. Historical unavailability sends no successful '
        'receipt.',
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', 'antecedent::analysis::sample_split_analysis::SplitDiscovery', 'estimate_analysis_effect'): (
        pin("composition_families.70"),
        ('enter_family', 'FamilyPublication.finish', 'estimate_analysis_effect_with_kind',
         'se_kind', 'check_analysis_table'),
        'computed',
        'The retained split supplies its own verified analysis rows. The shared fit admits the '
        'HC3 sandwich or the same cluster unit when labels are declared.',
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', 'antecedent::analysis::sample_split_analysis::SplitDiscovery', 'estimate_analysis_effect_hc1'): (
        pin("composition_families.71"),
        ('enter_family', 'FamilyPublication.finish', 'estimate_analysis_effect_with_kind',
         'se_kind', 'check_analysis_table'),
        'computed',
        'The retained split supplies its own verified analysis rows. The shared fit admits the '
        'historical HC1 sandwich or the same cluster unit when labels are declared.',
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', None, 'discover_on_split'): (
        pin("composition_families.72"),
        _FRESH + _SPLIT,
        'computed',
        'The exact split-discovery owner fits only the discovery partition and returns after its '
        'retained outcome is verified.',
    ),
    (_ANALYSIS + 'sample_split_effect.rs', None, 'estimate_effect_on_split'): (
        pin("composition_families.73"),
        ('enter_family', 'FamilyPublication.finish', 'table_roles', 'split_effect.run'),
        'computed',
        'The resolved split-effect fit and source bytes are returned only by their exact admitted '
        'Rust unit.',
    ),
    (_ANALYSIS + 'sample_split_parent_set_effect.rs', None, 'estimate_parent_set_effect_with_knowledge'): (
        pin("composition_families.74"),
        ('enter_family', 'FamilyPublication.finish', 'table_roles', 'split_parent_set_effect.run'),
        'computed',
        'The admitted parent-set effect returns only after its exact kernel and knowledge-bound '
        'source both succeed.',
    ),
    (_ANALYSIS + 'sample_split_parent_set_effect.rs', None, 'estimate_parent_set_effect'): (
        pin("composition_families.75"),
        ('begin_publication', 'finish', 'estimate_parent_set_effect_with_knowledge',
         'split_parent_set_effect.run'),
        'computed',
        'Forwards the exact admitted parent-set kernel output and its source unchanged with no '
        'background knowledge.',
    ),
}
