"""Verify exact publication boundaries of shared Rust decision and composition families."""

from __future__ import annotations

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
    'enter_family': (
        'crates/antecedent/src/analysis/supplied_terminal.rs', None, 'enter_family',
        '3c432efce733a27a08609bb3139e54f8de7c8a8f35726692047a851cbf9b1b20',
    ),
    'FamilyPublication.finish': (
        'crates/antecedent/src/analysis/supplied_terminal.rs', 'FamilyPublication', 'finish',
        '072cc1f4b83421a5fa07277dc65d232c66de3ce19e3906d5bf7dae4c2d095ea7',
    ),
    'begin_publication': (
        'crates/antecedent/src/support/unit.rs', None, 'begin_publication',
        'ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384',
    ),
    'finish': (
        'crates/antecedent/src/support/unit.rs', 'UnitPublication', 'finish',
        '3db7cc895e11e14cc75bebb51143c285d2e2b311786611a4d4cb38f8589346f8',
    ),
    'choice_operating_characteristics': (
        'crates/antecedent-estimate/src/choice_inference.rs', None, 'choice_operating_characteristics',
        '729bc6387eb2327d3da24a12fcdb9e7eec929ae1b6f3c2920b4d18988150a467',
    ),
    'rank_studies_with_context': (
        'crates/antecedent-design/src/choice_evsi.rs', None, 'rank_studies_with_context',
        'acc9ddd18dc5d20af14e9a61070de86452ab0b9a5257fc7b97a51676787c25a9',
    ),
    'rank_hierarchical_studies': (
        'crates/antecedent-design/src/choice_evsi.rs', None, 'rank_hierarchical_studies',
        '934bd7eb1a6cec6c88b493ea204c2f549a11b739df7c79787aecb493ea940e8c',
    ),
    'combine_numeric': (
        _ANALYSIS + 'evidence_ledger.rs', 'EvidenceLedgerSession', 'combine_numeric',
        '02790799dde20889203ba3f7ad151f2b44ed4ce227a12436471622f0c0ac4f23',
    ),
    'admit_chain_dependency': (
        _ANALYSIS + 'propagation_chain_decision.rs', None, 'admit_chain_dependency',
        '29655e5c75a357c99bc42dbfebf90924a0ec74b990b1dc2dbb5e17d297d7deb1',
    ),
    'ChainDecisionPlan.execute_within_program': (
        _ANALYSIS + 'propagation_chain_decision.rs', 'ChainDecisionPlan', 'execute_within_program',
        '1c4e9a4b8fb813df959b152b8d22c00dcf0e0ba8b05f04cfb413152b4d0825dc',
    ),
    'ChainDecisionPlan.score_chain': (
        _ANALYSIS + 'propagation_chain_decision.rs', 'ChainDecisionPlan', 'score_chain',
        '8050f495ab4caaa155b0f5cf374fb866813b877a78e64776ceaa9720bcc8671a',
    ),
    'ChainRobustDecisionPlan.execute_within_program': (
        _ANALYSIS + 'propagation_chain_robust_decision.rs', 'ChainRobustDecisionPlan', 'execute_within_program',
        '1c4e9a4b8fb813df959b152b8d22c00dcf0e0ba8b05f04cfb413152b4d0825dc',
    ),
    'ChainRobustDecisionPlan.score_chain': (
        _ANALYSIS + 'propagation_chain_robust_decision.rs', 'ChainRobustDecisionPlan', 'score_chain',
        'faa2434c8ac320f097e0d75d26d9b2e2b76ddbfe382fe2c7e2a93dd69a5958df',
    ),
    'evaluate_for_evidence_plan': (
        _ANALYSIS + 'design_ranking.rs', None, 'evaluate_for_evidence_plan',
        '3d00e9ec4e3fda90e5fe6add4d6842f6a953716e2e2a99625fe97a636c8d69e0',
    ),
    'plan_over_routes': (
        _ANALYSIS + 'evidence_plan.rs', None, 'plan_over_routes',
        '810320e84043c0a0bc6a6e4856db713a29b6f33d9c8fc8033812883ac8063779',
    ),
    'failure': (
        _ANALYSIS + 'evidence_plan.rs', 'PreparedStudy', 'failure',
        '3d603f7f815fe4838657533b7adc0fd79e2e2d346dbf026b6de2ad509cae27ec',
    ),
    'retained_failure': (
        _ANALYSIS + 'evidence_plan.rs', 'Study', 'retained_failure',
        'adf14d6be6e238803d5d18c698ada9430c7ddd3b7f7717ac6b8200058b73510e',
    ),
    'evaluate_prepared': (
        _ANALYSIS + 'design_ranking.rs', None, 'evaluate_prepared',
        'f3932ae9968dd67470eec19c84d7bce2a85fb9829356c32e569efef6415ad5be',
    ),
    'seal_prepared': (
        _ANALYSIS + 'design_ranking.rs', None, 'seal_prepared',
        'b3f631f73bc5bc8318abe27c5fb70762c7e5c55eb54e9970990dc5e81b335975',
    ),
    'capture': (
        'crates/antecedent/src/support/trace.rs', 'DeferredPublications', 'capture',
        'eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951',
    ),
    'CompiledEvsiProgram.execute': (
        _ANALYSIS + 'execute/compile_decision_program.rs', 'CompiledEvsiProgram', 'execute',
        'cd2baf96f1b57759a68cae58d0ba0e008c5ffa3d422b05429e4d339d72d4f4b9',
    ),
    'rank_designs': (
        'crates/antecedent/src/design.rs', None, 'rank_designs',
        '280198ae9c1c4469c99e3da8f0bc1451a72ba942ae74d88328d783e9f408c792',
    ),
    'preview_design_rank': (
        'crates/antecedent/src/design.rs', None, 'preview_design_rank',
        '126118ec5648ff4ad97aea56c970e96b99f08a7707ead76a09f0c09d4c0c8c23',
    ),
    'remap_ranking': (
        'crates/antecedent/src/design.rs', None, 'remap_ranking',
        '16a028306f3ff495469c40e79236c8057e3c137f8d66b9686d586b4f5b7cfebd',
    ),
    'require_rankable_contract': (
        'crates/antecedent/src/design.rs', None, 'require_rankable_contract',
        'bea4d3f92b9ab41a9cf23fa3e0324a69cf361102c9b817eca4c8c100b0fbca27',
    ),
    'rank_designs_bound': (
        'crates/antecedent/src/design.rs', None, 'rank_designs_bound',
        '52bcfec1ff87def56d3870640f28741feadcae21694b9f3df63505aacf28de0c',
    ),
    'verified_unlocks': (
        'crates/antecedent-design/src/candidate_generation.rs', None, 'verified_unlocks',
        '21f94e50c2fed55d300687c7ca087efbb49a226e7a9c57a5ac5a5feb9525f43d',
    ),
    'remap_ranked': (
        'crates/antecedent/src/design.rs', None, 'remap_ranked',
        'a26bdc08480b684dad0cf0647c112d437d7cbdabf8e7f371ba5f256583558f4a',
    ),
    'estimate': (
        _ANALYSIS + 'prepared/estimate.rs', 'PreparedStudy', 'estimate',
        '5c4985aacde8bf3321f0f980a9cc472b6878ed22d07c712376232560b695e148',
    ),
    'admit_mechanism_selection': (
        'crates/antecedent/src/gcm.rs', None, 'admit_mechanism_selection',
        'ca8d29582ce7c54f19238a8980631c41e903ec17ea0dc0bfd36c3ee8ec50d0c9',
    ),
    'fit_gcm_internal': (
        'crates/antecedent/src/gcm.rs', None, 'fit_gcm_internal',
        '8cfa5cbe729d4aaab2449f5222c128ee1676743a1caff80e06ea5ca85de74f7c',
    ),
    'fit_with_registry': (
        'crates/antecedent/src/gcm.rs', None, 'fit_with_registry',
        'd19093034b14d0ada14ff4426c6bd5ddb0179610f6da46a1a623fc6fd4a7cf4c',
    ),
    'fit_gcm_counterfactual_internal': (
        'crates/antecedent/src/gcm.rs', None, 'fit_gcm_counterfactual_internal',
        '5341680c8494f9cb3763c93edec410885ae1bf936eb2f9262a2e861367d22f30',
    ),
    'fit_gcm_with_internal': (
        'crates/antecedent/src/gcm.rs', None, 'fit_gcm_with_internal',
        '9a1a724a4a54f6efabd1d3196fa66d37c09def463127779873a70c5eeacfd7de',
    ),
    'admit_callback_publication': (
        _ANALYSIS + 'provider_callbacks.rs', None, 'admit_callback_publication',
        '8892b10bea618f840e122cdf7602e5c4bb2fb70997b6849c9a0464051b6dcff4',
    ),
    'plan_execution': (
        _ANALYSIS + 'provider_callbacks.rs', 'CallbackSession', 'plan_execution',
        '68ca25dfc413bf0c80ac37d9a3fc5ab4473926b58ce9bc1124cadbd5b1bd7bf6',
    ),
    'invoke_and_accept': (
        _ANALYSIS + 'provider_callbacks.rs', 'CallbackSession', 'invoke_and_accept',
        '399a007d0f43f5e01ceee21a688e9196aa80dec3c9814b374ca75021ccf445e0',
    ),
    'CallbackSession.execute': (
        _ANALYSIS + 'provider_callbacks.rs', 'CallbackSession', 'execute',
        'e59e10fd70bf16b705f6f9cc31f78041d50d3fa983ed6c4edb67b22612cafc98',
    ),
    'check_callback_connection': (
        _ANALYSIS + 'provider_callbacks.rs', None, 'check_callback_connection',
        'da0a9c609cb5be3f990095f892bea98744890353b0821cc8a5fd119648616b8f',
    ),
    'estimate_analysis_effect_with_kind': (
        _ANALYSIS + 'sample_split_analysis.rs', 'SplitDiscovery', 'estimate_analysis_effect_with_kind',
        '2eec951b1eaa937ccbb7822f6ae365a6632a798fc7d74e3c4d6d73333e496544',
    ),
    'se_kind': (
        _ANALYSIS + 'sample_split_analysis.rs', 'SplitSandwich', 'se_kind',
        '5036b193f734128cd3a40b129c076fc1ffc3efeaf69b8056fb3cb30ea17a4df5',
    ),
    'check_analysis_table': (
        _ANALYSIS + 'sample_split_analysis.rs', 'SplitDiscovery', 'check_analysis_table',
        'ad5496140d33a45f0cef694978afc945a15300a698d547163a9128ca04bfbde7',
    ),
    'contract_on_part': (
        _ANALYSIS + 'sample_split_analysis.rs', None, 'contract_on_part',
        'a7169caa6b5a44aee3bed11112f42decd2dcf8d7fe01b6ba7058fe160a500252',
    ),
    'table_roles': (
        _ANALYSIS + 'sample_split_effect.rs', None, 'table_roles',
        '085a9ef98fff90dd8c939b1bd49a483eb74fbadb464dcd3ed59f9e0755c51b5e',
    ),
    'split_effect.run': (
        'crates/antecedent-io/src/measured_inference/split_effect.rs', None, 'run',
        'b152658e1639912e6351938438d5045e0410cb06c06e3994c6a12b25c5f1fa03',
    ),
    'split_parent_set_effect.run': (
        'crates/antecedent-io/src/measured_inference/split_parent_set_effect.rs', None, 'run',
        '1548530b72daa9c29e130140232da00c4d8823a0a2de27483490127b178d6c0c',
    ),
    'estimate_parent_set_effect_with_knowledge': (
        _ANALYSIS + 'sample_split_parent_set_effect.rs', None, 'estimate_parent_set_effect_with_knowledge',
        '45929b76c2fea9fb3123b8a3e813a10395efeb5ab7e2290e4730319068e546d9',
    ),
}

_ENTRIES = {
    (_ANALYSIS + 'choice_inference.rs', 'antecedent::ChoiceInferenceSession', 'operating_characteristics'): (
        '3d26d02788545be5a16ae4c3be50d166d3e563196b8d64a04e7479ef04648e21',
        ('enter_family', 'FamilyPublication.finish', 'choice_operating_characteristics'),
        'computed',
        'The checked choice contract supplies this exact procedure or ranking. Its distinct Rust '
        'unit admits and returns its own successful computation.',
    ),
    (_ANALYSIS + 'choice_inference.rs', 'antecedent::ChoiceInferenceSession', 'rank_studies'): (
        '0cc2a04213c7c644bee7c8158eabefa1544c0452de3ccbc5cb618520baa6973c',
        ('enter_family', 'FamilyPublication.finish', 'rank_studies_with_context'),
        'computed',
        'The checked choice contract supplies this exact procedure or ranking. Its distinct Rust '
        'unit admits and returns its own successful computation.',
    ),
    (_ANALYSIS + 'choice_inference.rs', 'antecedent::ChoiceInferenceSession', 'rank_hierarchical_studies'): (
        'dd6d014573cb791e8ae2c3fb67f713be6855ef0e4f713f416b7aae94fb82b390',
        ('enter_family', 'FamilyPublication.finish', 'rank_hierarchical_studies'),
        'computed',
        'The checked choice contract supplies this exact procedure or ranking. Its distinct Rust '
        'unit admits and returns its own successful computation.',
    ),
    (_ANALYSIS + 'evidence_ledger.rs', 'antecedent::EvidenceLedgerSession', 'pool_gaussian_studies'): (
        'de4c5f2f6913e001474a9d3165b0eb02c324748662712b00893282bbff4e9380',
        ('begin_publication', 'finish', 'combine_numeric'),
        'computed',
        'Equal-study Gaussian point pooling uses its own Rust owner; only the admitted and '
        'committed numeric combination returns.',
    ),
    (_ANALYSIS + 'propagation_chain_decision.rs', 'antecedent::analysis::ChainDecisionPlan', 'execute'): (
        '1644c604866a72bd07c3b3aa8e71b43eac4b34ff4aa2fed10360bf67f385901a',
        ('begin_publication', 'finish', 'admit_chain_dependency',
         'ChainDecisionPlan.execute_within_program', 'ChainDecisionPlan.score_chain'),
        'computed',
        'The retained chain is an admitted prerequisite and publishes no child receipt. The '
        'distinct decision publisher returns only after its own scoring succeeds.',
    ),
    (_ANALYSIS + 'propagation_chain_robust_decision.rs', 'antecedent::analysis::ChainRobustDecisionPlan', 'execute'): (
        '6c5cce67ebecc79795e14636a949f494dfc8e3f8f9a5e9573315612b7f99247a',
        ('begin_publication', 'finish', 'admit_chain_dependency',
         'ChainRobustDecisionPlan.execute_within_program', 'ChainRobustDecisionPlan.score_chain'),
        'computed',
        'The retained chain is an admitted prerequisite and publishes no child receipt. The '
        'distinct decision publisher returns only after its own scoring succeeds.',
    ),
    (_ANALYSIS + 'evidence_plan.rs', None, 'plan_over_routes'): (
        '810320e84043c0a0bc6a6e4856db713a29b6f33d9c8fc8033812883ac8063779',
        ('enter_family', 'FamilyPublication.finish', 'evaluate_for_evidence_plan'),
        'computed',
        'The admitted plan owns fresh theorem-checked structure repairs and optionally ranks '
        'their value. Ranking is internal and emits no unreturned sibling receipt.',
    ),
    (_ANALYSIS + 'evidence_plan.rs', 'antecedent::PreparedStudy', 'evidence_plan'): (
        'fb789b4caac047fcce6da50e4aa72f52a9680501dd81f1285439fd48ffe2b5ee',
        ('plan_over_routes', 'evaluate_for_evidence_plan', 'enter_family', 'FamilyPublication.finish', 'failure'),
        'computed',
        'Reads the prepared identification failure and forwards the completed plan unchanged from '
        'its admitted plan publisher.',
    ),
    (_ANALYSIS + 'evidence_plan.rs', 'antecedent::Study', 'evidence_plan'): (
        '9bd0bf4794abdc529be3d6782dbc1f21d23758d9f963cd023b53b97f4fdc988b',
        ('plan_over_routes', 'evaluate_for_evidence_plan', 'enter_family', 'FamilyPublication.finish',
         'retained_failure'),
        'computed',
        'Reads the lowered identification failure and forwards the completed plan unchanged from '
        'its admitted plan publisher.',
    ),
    (_ANALYSIS + 'design_ranking.rs', None, 'evaluate'): (
        '32bb525016fd4ba0b1bcea71de84be9b993cb3fc60408e8c6d81a7cb22d8aef4',
        ('enter_family', 'FamilyPublication.finish', 'evaluate_prepared', 'seal_prepared'),
        'computed',
        'The ranking artifact owner gates the Rust evaluator and records a return only after '
        'sealing succeeds.',
    ),
    (_ANALYSIS + 'design_ranking.rs', None, 'evaluate_for_study'): (
        '215dedea793e37788080be67f9503e1cb91970cf71dedff8ea050426c724c824',
        ('begin_publication', 'finish', 'capture', 'seal_prepared', 'CompiledEvsiProgram.execute'),
        'computed',
        'The ranking artifact owner gates the ranking and verifies the compiled EVSI identity. '
        'Its nested EVSI receipt is discarded; only the sealed artifact earns.',
    ),
    ('crates/antecedent/src/design.rs', None, 'rank_designs_bound'): (
        '52bcfec1ff87def56d3870640f28741feadcae21694b9f3df63505aacf28de0c',
        ('enter_family', 'rank_designs', 'preview_design_rank', 'remap_ranking',
         'require_rankable_contract'),
        'computed',
        'The admitted contract-bound design ranking evaluates only eligible candidates, restores '
        'the declared order indices, and emits no receipt for an empty ranking.',
    ),
    (_ANALYSIS + 'contract.rs', 'antecedent::PreparedStudy', 'rank_designs_bound'): (
        'ff9ee64c346e833ec6875044775d6bcc97cef940af0360c4280f17cfbac5617e',
        ('rank_designs_bound', 'rank_designs', 'preview_design_rank', 'enter_family',
         'require_rankable_contract'),
        'computed',
        'Forwards the Rust contract-bound ranker result with the prepared contract without '
        'changing scores or their ownership.',
    ),
    ('crates/antecedent/src/design.rs', None, 'rank_studies_bound'): (
        'acea1fb52ca39a56d105c1f282e154d76f1c268b1193b8491e5cda110e198310',
        ('enter_family', 'rank_designs', 'preview_design_rank', 'verified_unlocks',
         'remap_ranked', 'require_rankable_contract'),
        'computed',
        'The admitted repair-bound ranking derives unlocks from verified studies and emits only a '
        'nonempty result with original candidate indices.',
    ),
    (_ANALYSIS + 'source_evidence.rs', 'antecedent::analysis::source_evidence::SourceResolution', 'execute'): (
        '62cce6a33a6ec6acf5d04f67066705eb206c7f6b226887504eb0a04771839adc',
        ('enter_family', 'FamilyPublication.finish', 'capture', 'estimate'),
        'consumer',
        'Historical preparation still runs its admissible check, but its publication is '
        'discarded. The read-only verification receipt records only an exact full-artifact source '
        'comparison.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm'): (
        '09de055dd84dcc6669cf40397d9a6f1eb65166e1871a445695ea185aea624554',
        ('admit_mechanism_selection', 'begin_publication', 'finish', 'fit_gcm_internal',
         'fit_with_registry'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'standard registry. Internal fits call neutral computation.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm_counterfactual'): (
        '94b960d2713088eab0832444f2786b364aee4ff30b670ea237954ca6f0a63086',
        ('admit_mechanism_selection', 'begin_publication', 'finish',
         'fit_gcm_counterfactual_internal', 'fit_with_registry'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'heterogeneity-capable registry. Internal fits call neutral computation.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm_with'): (
        'dc81f8e9ef30ae2d71369675c35a65827a76cc391bd1db552de4f8cd07f56969',
        ('admit_mechanism_selection', 'begin_publication', 'finish', 'fit_gcm_with_internal'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'declared registry and validation split. Internal fits call neutral computation.',
    ),
    ('crates/antecedent/src/gcm.rs', None, 'fit_gcm_polled'): (
        'f9faeaa5c329391e86333a5d3e564b49eb3940aafc83705679304ae9ac467db0',
        ('admit_mechanism_selection', 'begin_publication', 'finish'),
        'computed',
        'The public fit publishes its own selected mechanism record after all nodes fit using the '
        'declared or default registry with cancellation. Internal fits call neutral computation.',
    ),
    (_ANALYSIS + 'provider_callbacks.rs', 'antecedent::analysis::CallbackSession', 'execute'): (
        'e59e10fd70bf16b705f6f9cc31f78041d50d3fa983ed6c4edb67b22612cafc98',
        ('begin_publication', 'admit_callback_publication', 'plan_execution', 'invoke_and_accept'),
        'computed',
        'Only the checked native callback protocol or exact identity-bound reuse policy can earn '
        "a receipt. The provider's returned quantities retain external standing.",
    ),
    (_ANALYSIS + 'provider_callbacks.rs', 'antecedent::analysis::CallbackSession', 'execute_for_consumer'): (
        '5cd0b6601e2d14d326fed52bd3be3ac58a4673367598a2d00ba1995f7da4f7a8',
        ('begin_publication', 'capture', 'admit_callback_publication', 'CallbackSession.execute',
         'check_callback_connection'),
        'computed',
        'Checks the output-to-consumer contract before invocation and returns exactly the checked '
        'connection and accepted external result.',
    ),
    (_ANALYSIS + 'provider_callbacks.rs', 'antecedent::analysis::CallbackSession', 'resume'): (
        'c7d91e8d8d5cd6491de82e18a3402f2089a05f6f9efce2b6d02ceb25d10f6c79',
        ('begin_publication', 'capture', 'admit_callback_publication', 'CallbackSession.execute'),
        'consumer',
        'The checked portable protocol validates the entire artifact and requires the actual '
        'compatible provider for a current answer. Historical unavailability sends no successful '
        'receipt.',
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', 'antecedent::analysis::sample_split_analysis::SplitDiscovery', 'estimate_analysis_effect'): (
        '9f04a2bb4b4ee389f7c9b878a7b9e4830dba2056dab48a54bda953fb8833f784',
        ('enter_family', 'FamilyPublication.finish', 'estimate_analysis_effect_with_kind',
         'se_kind', 'check_analysis_table'),
        'computed',
        'The retained split supplies its own verified analysis rows. The shared fit admits the '
        'HC3 sandwich or the same cluster unit when labels are declared.',
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', 'antecedent::analysis::sample_split_analysis::SplitDiscovery', 'estimate_analysis_effect_hc1'): (
        '2256c3bfbb8854f728b628effd7b9460d57b3345da1d5c3a4a75217b1a2bf3d1',
        ('enter_family', 'FamilyPublication.finish', 'estimate_analysis_effect_with_kind',
         'se_kind', 'check_analysis_table'),
        'computed',
        'The retained split supplies its own verified analysis rows. The shared fit admits the '
        'historical HC1 sandwich or the same cluster unit when labels are declared.',
    ),
    (_ANALYSIS + 'sample_split_analysis.rs', None, 'discover_on_split'): (
        '247fb99191b0f8fd6a8fd48140a06a85bb25cfe866c4f5a6696850ec8d6e63c8',
        ('enter_family', 'FamilyPublication.finish', 'contract_on_part'),
        'computed',
        'The exact split-discovery owner fits only the discovery partition and returns after its '
        'retained outcome is verified.',
    ),
    (_ANALYSIS + 'sample_split_effect.rs', None, 'estimate_effect_on_split'): (
        '541ca0ce1641afb14debffce07da2f9e8d961d8b6611f11f71a6cad9b03ab437',
        ('begin_publication', 'finish', 'table_roles', 'split_effect.run'),
        'computed',
        'The resolved split-effect fit and source bytes are returned only by their exact admitted '
        'Rust unit.',
    ),
    (_ANALYSIS + 'sample_split_parent_set_effect.rs', None, 'estimate_parent_set_effect_with_knowledge'): (
        '45929b76c2fea9fb3123b8a3e813a10395efeb5ab7e2290e4730319068e546d9',
        ('enter_family', 'FamilyPublication.finish', 'table_roles', 'split_parent_set_effect.run'),
        'computed',
        'The admitted parent-set effect returns only after its exact kernel and knowledge-bound '
        'source both succeed.',
    ),
    (_ANALYSIS + 'sample_split_parent_set_effect.rs', None, 'estimate_parent_set_effect'): (
        'f5ee91f2cfe2dafc0acd5eca5eae08ed8201edb1f4f0295bcfe71ee4421959f8',
        ('begin_publication', 'finish', 'estimate_parent_set_effect_with_knowledge',
         'split_parent_set_effect.run'),
        'computed',
        'Forwards the exact admitted parent-set kernel output and its source unchanged with no '
        'background knowledge.',
    ),
}
