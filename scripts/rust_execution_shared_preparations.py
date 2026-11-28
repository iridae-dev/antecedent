"""Verify exact Rust preparations and the shared lowering they reach.

A preparation may check identification or provider support, but it stops at a
handle. A method that estimates a new output is never discharged as preparation.
"""

from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
import re

from _rust_source import lex
from test_evidence import rust_items

_ANALYSIS = "crates/antecedent/src/analysis/"
_ESTIMATE = "crates/antecedent-estimate/src/"


def _source(path):
    if path.startswith("@"):
        return _ESTIMATE + path[1:]
    return path if path.startswith("crates/") else _ANALYSIS + path


def _fingerprint(text):
    # Include literal contents. In particular, a dispatch identity or named
    # verifier changing inside a string is not just a formatting change.
    return sha256(lex(text).kept.encode()).hexdigest()


@lru_cache(maxsize=256)
def _matching_items(path, data, owner, name):
    from rust_execution_audit import _top_level_semicolons

    masked, items = rust_items(path)
    source = masked.skeleton
    found = []
    for item in items:
        if item.kind != "fn" or item.name != name:
            continue
        prefix = source[:item.start]
        if owner is None:
            matches = _top_level_semicolons(prefix) is not None
        else:
            matches = any(
                re.sub(r"\s+", "", scope[1]) == owner
                and _top_level_semicolons(prefix[:scope.start()]) is not None
                and _top_level_semicolons(prefix[scope.end():]) is not None
                for scope in re.finditer(r"\bimpl\s+([^{}]+)\{", prefix)
            )
        if matches:
            found.append(data[item.start:item.body[1]])
    return found


def _helper(root, source, owner, name):
    path = root / _source(source)
    try:
        data = path.read_text(encoding="utf-8")
        items = _matching_items(path, data, owner, name)
    except (OSError, ValueError):
        return ""
    return items[0] if len(items) == 1 else ""


def _verify_helpers(root, helpers):
    return all(
        (item := _helper(root, path, owner, name)) and _fingerprint(item) == expected
        for path, owner, name, expected in helpers
    )


# Each entry is tied to a concrete compiler-selected definition. Shared private
# lowerers are checked once per family, independently of which wrapper called.


_FAMILIES = (
    (
        'Compiles the routed study, and returns its physical plan before running it', 'prepared',
        (
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::Study::compile': ('execute/compile.rs', 'bad3c81a5dd65c4e7fc6059aceb10f7dd3ab244b7f0dba0fd1f2fe81e7017858'),
        },
    ),
    (
        'Lowers the checked route input and returns only the unexecuted logical plan', 'prepared',
        (
            ('execute/compile.rs', 'super::Study', 'compile_logical_from', 'db06b04053d10b38b22d4a1ee7fec45d7a236decfb87e00826af050fe1cb7f30'),
        ),
        {
            'antecedent::Study::compile_logical_within': ('execute/compile.rs', '740df58bf6718e34924556c25973020be0b2e7df930ca9abb8f1bd533b35cb89'),
        },
    ),
    (
        'Checks the feature carrier and study contracts, then constructs a lowered decision without evaluating its outcomes', 'prepared',
        (
            ('execute/compile_preference/outcomes.rs', None, 'compile_prepared', 'bd3e749922ef5f4fccabe0df34bc0dde86358a87717a3884860b14d47da40f2b'),
            ('execute/compile_preference.rs', None, 'compile_entries', '0e2b6146e56e7aae83f2b4737f29f3dac6e26686bac5ab3a6d2b28bba2df5f2c'),
            ('execute/compile_preference/structures.rs', None, 'compile_structure', '99cf6f8ee843e29992d471f94e204f748a01d8c4db344a8387b4fe55cbe92501'),
            ('execute/compile_preference/atoms.rs', None, 'compile_posterior', '6c4473097236b39d029a83564ab685deefc2d03e3483fdfc289a7370daa79bfb'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::PreparedStudy::compile_for_contract_decision': ('execute/compile_preference.rs', '0e40e418ea4c974c8bf0e66d9945195933e7d34c8d01a4fa694bbc83a22e7b0c'),
            'antecedent::PreparedStudy::compile_for_preference_decision': ('execute/compile_preference.rs', 'aa97cca4c0138dd9ff238708cb50a952eb09463e02fce35ed1421fd857d59db1'),
            'antecedent::Study::compile_for_contract_decision': ('execute/compile_preference.rs', 'f5f98436a5efd56ccd7a2fb15071f0132c67122dfacfb0feff6a2d0b1974868c'),
            'antecedent::Study::compile_for_preference_decision': ('execute/compile_preference.rs', '4ce82049eb2450bf8a740fc83e2b973e19b5dca96bdb1cc06993b34d324c18c3'),
            'antecedent::analysis::preference_decision::compile_contract_decision_across_prepared_studies': ('execute/compile_preference/outcomes.rs', '7ad01b09eceb2fa5300eec575a8e68d1137e692833423c850e0e4bc1ff1773cd'),
            'antecedent::analysis::preference_decision::compile_contract_decision_across_studies': ('execute/compile_preference/outcomes.rs', '46a7083a0dc119c94ef0fa6f534cc769a0549bca781642d5e32a467fcd56948f'),
            'antecedent::analysis::preference_decision::compile_preference_decision_across_prepared_studies': ('execute/compile_preference/outcomes.rs', '8d11f77366460e0fc9e5886dff675d4d5c29e8a82faf21681930ebf448542ff5'),
            'antecedent::analysis::preference_decision::compile_preference_decision_across_studies': ('execute/compile_preference/outcomes.rs', '6a4121a73898fe6909e5580e2aa34e88ca9c9f3bbb5e819e4ee8d84c0f29cb79'),
            'antecedent::analysis::preference_decision::compile_preference_decision_with_shared_evidence': ('execute/compile_preference/outcomes.rs', '19670d9f27fdfdd423e24d0af902e245e901367b5dca00097b29907ec31ec600'),
        },
    ),
    (
        'Binds the exact joint scenario and decision contracts to the anchor and lowers their execution', 'prepared',
        (
            ('execute/compile_robust.rs', None, 'compile', 'e6d3dfa906dd41959415d27668809ef1f0ce6a36406f0205b63b2113b91a26ea'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::PreparedStudy::compile_for_robust_decision': ('execute/compile_robust.rs', 'e3e2b1c33f5ba1b782289cdbbe1917bc614c27c0ec1fa7caa2db670280e8fe22'),
            'antecedent::Study::compile_for_robust_decision': ('execute/compile_robust.rs', 'c4790a5ac38517c5a785e37bbea3750781f15f97b1f290d51ec32ec7215f86ac'),
        },
    ),
    (
        'Binds the requested decision and its carrier into a parent over the compiled causal plan', 'prepared',
        (
            ('execute/compile_decision_program.rs', None, 'parent_over', '278ed6b91253335be2668a2d395d0f30c4ceafa1b7059464fa1255bded391d9f'),
            ('execute/compile_decision.rs', 'Study', 'decision_plan', '35ea77a3b90f511affa36e5a774649be661bdadb101029a7a27f5b22849aaefb'),
            ('execute/compile_decision.rs', 'Study', 'evsi_plan', '0fe996be22329d8a41ab12310d669f8f46965b631b64074934adf4772842ef05'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::Study::compile_decision_program': ('execute/compile_decision_program.rs', '55023ddef2c537b84f512c3a257976c9c7bee139148b2b162b3aa9443cf366d8'),
            'antecedent::Study::compile_evsi_program': ('execute/compile_decision_program.rs', '2e25ba3e758bc5d7f9a3aa35283e82d2aea5c7201ae59346cc562bd4bf3364b9'),
            'antecedent::analysis::design_ranking::compile_for_study': ('design_ranking.rs', 'dce15233afae873e8d744c070c93696c621a3aa567a17add30386d4367e6d63f'),
        },
    ),
    (
        'Checks the planning input and lowers a standalone or study-bound decision about a future trial', 'prepared',
        (
            ('execute/compile_planning.rs', None, 'compile_planning', 'fb5422f186fe05b84f6960c96ebdcd15f1216a45d7fa922bd8f34571a74b4118'),
            ('execute/compile_planning.rs', None, 'planning_program', '8040bcc2448887558f4e3c4103cd01484c2b80674e1c5d1164dbac422b0ff8ed'),
            ('execute/compile_planning.rs', None, 'lower_planning', '7c0b8c623f4e324812cdf2c7738c331d3266a6c8149d9d13ff6768a284cc1280'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::Study::compile_for_planning': ('execute/compile_planning.rs', '26e24fc50517d6838e4b34eb83ea2e1af811e72c1d69002f04a1f2b346cf6a9a'),
            'antecedent::analysis::planning::compile_planning': ('planning.rs', '8d604889d6d7d0303f3b123795bddac8faa4ddf340de2f428c74d7be1678358c'),
        },
    ),
    (
        'Checks the declared preference model and records and retains the exact terminal without fitting the model', 'prepared',
        (
            ('preference_learning_programs.rs', None, 'declare_inputs', '7dbd3da70e8867e9468267945774c50dc75b11d71eb34412e9b621a414dd2b48'),
            ('preference_learning_programs.rs', None, 'compile_model', '919de1aec53833db389b981b41b6338b70650d6e6523533e78141e037a447267'),
            ('preference_learning_programs.rs', None, 'compile_set', '2d72cf9b7d266ccef2fe99dfeb3b351dcc435889f39a137f928c25eb33ce9e64'),
        ),
        {
            'antecedent::analysis::preference_learning_programs::compile_choice_model': ('preference_learning_programs.rs', 'c17ae74adb057bcecca342b56901b6f366ec162781e5cd2f4b2630292438e2bb'),
            'antecedent::analysis::preference_learning_programs::compile_choice_model_relearn': ('preference_learning_programs.rs', '843cd674b3c84886077b5c652ab8ef4d6f11299c276229af23f7992432eb2226'),
            'antecedent::analysis::preference_learning_programs::compile_compatible_set': ('preference_learning_programs.rs', 'b6004c1a90e6bd1c5da27af56f9cebdcac53affd128da75826f6c3e83a9f5a3a'),
            'antecedent::analysis::preference_learning_programs::compile_compatible_set_relearn': ('preference_learning_programs.rs', '662481fdf36b39e84f3779da4153e6ac22b6542ddfe9da5f255b823f48b7cdfe'),
        },
    ),
    (
        'Binds the primary search and transport stage without running either', 'prepared',
        (
            ('compiled_discovered_transport.rs', None, 'lower', '388d511e6805cbad766f27ed69278d199ca6a1281fd7aa29595d00e5e896d88c'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::Study::compile_discovered_class_transport': ('compiled_discovered_transport.rs', 'f127ebbd7bb4c2b1cad74c2efd4e65b340fa750625eed44c2b23fd1399681a63'),
        },
    ),
    (
        'Builds a per-population search declaration without running the search', 'prepared',
        (
            ('compiled_per_population_discovery.rs', None, 'lower', 'ad5d323a1a43e68f2f08850faa99de75553399cff2a0a359ed0e37141202d888'),
        ),
        {
            'antecedent::Study::compile_per_population_discovery': ('compiled_per_population_discovery.rs', '9a5c2ec0636388d1ba7ab27dc02ce74cade9bedbc3f8163e124d1828ea862064'),
        },
    ),
    (
        'Retains the declared descriptive request under the lowered program identity', 'prepared',
        (
            ('descriptive_programs.rs', None, 'lower', '491eaccd1f1f965c4d03d46a744b5ff30203a0ec492d3c687faece2d1861e37e'),
        ),
        {
            'antecedent::analysis::descriptive_programs::compile_descriptive': ('descriptive_programs.rs', '6fbde0e24822e8c958cc9bb2b0386d02786d9abe44fe2c5802f6f8c8f39e04bb'),
        },
    ),
    (
        'Retains the exact prediction and data request for deferred execution', 'prepared',
        (
            ('temporal_linear_prediction.rs', None, 'lower', 'fae288555717c9d05e60363968f75c6a0113c99ed131cae292216518799317cf'),
        ),
        {
            'antecedent::analysis::temporal_linear_prediction::compile_temporal_prediction': ('temporal_linear_prediction.rs', '75f8daacad0232a6c2c63dcfe82c8d6a29f0c54ef8d669c9603e63187e5e4773'),
        },
    ),
    (
        'Retains the declared source and target identification premises for deferred execution', 'prepared',
        (
            ('transport_identification.rs', None, 'lower', 'e99ed503290f78820545caeb2af3450532bed9fa26a8e0c2198d6c6415af10cb'),
        ),
        {
            'antecedent::analysis::transport_identification::compile_transport_identification': ('transport_identification.rs', '5520fa69929eacc40ea5b53e1d8bca5984d1c2318cae87455335eaf52b7cf43c'),
        },
    ),
    (
        'Retains the declared PAG graph and identification premise without identifying it', 'prepared',
        (
            ('pag_identification.rs', None, 'lower_pag', '432edc1905a87e83209f8260b34166f284ba81277c8c5f37add1ae0ee71d6286'),
        ),
        {
            'antecedent::analysis::pag_identification::compile_pag_identification': ('pag_identification.rs', 'ddcb04127e3a95c8129dc315b4703989fcc735ee610c485b5b2ae9de2bebcd39'),
        },
    ),
    (
        'Lowers the graph or structure-sampling declaration and retains the checked intervention request', 'prepared',
        (
            ('design_planning_programs.rs', None, 'structure_spec', '35df7f453addd7d443d5bba3d980cc3485dcc12ffce5762dab34fac7e7535340'),
        ),
        {
            'antecedent::analysis::design_planning_programs::compile_graph_identification': ('design_planning_programs.rs', '23b7220d9a8cdceeb562ee3483d64a7ed3d9974fe05628a88ca728d38c54e051'),
            'antecedent::analysis::design_planning_programs::compile_structure_identification': ('design_planning_programs.rs', '24e3cf8df87c28ac35b8e605be98faf7c34157a6d6b51fb0b2319119e2817ba1'),
        },
    ),
    (
        'Validates source dimensions and retains the prespecified joint sensitivity program and replicate request', 'prepared',
        (
            ('longitudinal_joint_sensitivity.rs', None, 'lower', 'e750befad28ffefa2b6cfa918c3a91e9496e9280cd89dc0109c5d0d804eef62b'),
        ),
        {
            'antecedent::analysis::longitudinal_joint_sensitivity::compile_longitudinal_joint_sensitivity': ('longitudinal_joint_sensitivity.rs', 'f409e12347974087d87ff10e2167bba5d2fb81b6169be33539404d892a04f48f'),
        },
    ),
    (
        'Retains the sequential search or finite-action terminal with its declarations and source inputs', 'prepared',
        (
        ),
        {
            'antecedent::analysis::input_decision_programs::compile_adaptive_policy_search': ('input_decision_programs.rs', 'ef23e0b61ae7a2ba255331b23dd840c8d81199e108295e99a2fd0e65f5c1b9ac'),
            'antecedent::analysis::input_decision_programs::compile_finite_action_decision': ('input_decision_programs.rs', 'b11cacd490c2d88b71623a3899d0b2fb424339d2ac7a1eb721d6dcb3a8dcf489'),
        },
    ),
    (
        'Verifies the sealed compact model and exact native training rows, then lowers the refit without fitting', 'prepared',
        (
            ('composition_compact_refit.rs', None, 'compile_refit', '728ff3fb68b915f870d3c1c613eb7a1d0817a7e277d8b8760d4f796875c8ae1f'),
            ('compiled_native_cohort_fit.rs', None, 'lower_fit', '6f0d6473022d0d625fc30676f5ecb8eeede17bfdf853b5ed6d3e1da0f3d7e132'),
        ),
        {
            'antecedent::Study::compile_compact_bundle_refit': ('composition_compact_refit.rs', 'ee0493ca947ebf3d0349bda9035364178f8aea2384fd698f715b83f24f6c0e06'),
            'antecedent::Study::compile_compact_model_refit': ('composition_compact_refit.rs', 'ab806aa0ae4d19665a8a95c45d48e317c57b32f8eff0345846c49a9118c076d7'),
        },
    ),
    (
        "Checks the trial query and input against the retained transport derivation without invoking the caller's learner", 'prepared',
        (
            ('compiled_trial_aipw_learners.rs', None, 'lower', 'd1438dfc37ec114b5612f977de4856756a9c343a3e118c2e6d5aa44c6377493a'),
        ),
        {
            'antecedent::Study::compile_trial_aipw_learners': ('compiled_trial_aipw_learners.rs', 'ee0033a0db7fc7077433a68c9d92692d573ec5193c22abc371408ef872ca8988'),
        },
    ),
    (
        'Recompiles exact mixed-source plans against replacement laws without evaluating them', 'prepared',
        (
            ('mixed_source.rs', None, 'compile', 'aad72914e995f38193555836ba63ac02d2fb7fc501e5eb82bdfaddf754ba66ab'),
            ('transport_common.rs', None, 'compile_plans', '9012bf9d6491c2d41c03a1e40f9b545a4c27f3e61d8f8465e364eb25a9cc11b0'),
            ('@mixed_source.rs', None, 'prepare_exact_mixed_source', '9f2a5e32d4731310d84ba490635a6bc521f3930d2aab4cd0bd148e768721d429'),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', 'f06bae0b765911f2b322b67dc9bf28a9fbd4d7057b18fb4b74cd5559e8c0fbb6'),
        ),
        {
            'antecedent::PreparedMixedSource::refresh': ('mixed_source.rs', '0530fb8d6a55c91fc977d4bb4b57564e826de66a2172e961b89da30b261eeeaf'),
        },
    ),
    (
        'Checks the retained program against the newly bound exact z-transport plan', 'prepared',
        (
            ('z_transport.rs', None, 'require_empirical_counts', '95a69c59b10cdc7f5a5de1a47ccc449a0d33cb3c0a08185dd70e9a77b8108f62'),
            ('z_transport.rs', None, 'verify_plan_program', 'b8c141d2f36be44bdc7b1285c5050cbf92d81c5db27d34c1af9f410dac5fcf5e'),
            ('@transport_exact.rs', None, 'prepare_exact_z_transport', '7cd861d0278e9da6a6f94e603f0c27e0bc0c7863d76d38a444db5c227d133d0e'),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', 'f06bae0b765911f2b322b67dc9bf28a9fbd4d7057b18fb4b74cd5559e8c0fbb6'),
        ),
        {
            'antecedent::PreparedZTransport::refresh': ('z_transport.rs', '9ef1f292f397fa80b185c3c29063b565a215f373eab38ddfc28539aaab333c00'),
        },
    ),
    (
        'Checks the unchanged measurement window and initial law before retaining a fresh deferred sequence plan', 'prepared',
        (
            ('@temporal_transport.rs', 'PreparedTemporalSequence', 'refresh', '4406199c4d1ee17bf51847532185a3168f5c0f4d97f141d9f04ac64dcca6b2f1'),
            ('@temporal_transport.rs', None, 'prepare_temporal_sequence', 'bfbdccac72760d068adef321023e32d35310662ca57027559dd157042476f71d'),
        ),
        {
            'antecedent::PreparedTemporalTransport::refresh': ('temporal_transport.rs', 'e1d79ae7d62d7516da1615dc1a7c0a146ab05c659a98c4a5f150a2b0f424f10d'),
        },
    ),
    (
        'Checks the supplied samples and binds their identities to the retained latent-soft-intervention program', 'prepared',
        (
            ('latent_soft_intervention.rs', 'LatentSoftInterventionRequest', 'validate', '5aaee9067b3b4b18d053e3d569d4d1fe85f73e98c5a2ab412423c2d0df65cc10'),
            ('latent_soft_intervention.rs', 'LatentSoftInterventionRequest', 'source_digest', '5e9e3f6336652476dad884982b4d26b696242ac756e7c26ed3381c6cbaaeb13f'),
            ('lowering/latent_soft_intervention.rs', None, 'lower', '3167e84eb59f2a0cb3dcfe5e95330ae882a66c5869b2fa4a7e40e00537be33a9'),
        ),
        {
            'antecedent::Study::prepare_latent_soft_intervention': ('latent_soft_intervention.rs', 'ab247acb228375152d1a17e96f8c1cd96eda8446b7071d3d7486983efe69803b'),
        },
    ),
    (
        'Checks the row contract and lowered identity before returning the admitted fixed-shift handle', 'prepared',
        (
            ('lowering/mnar_fixed_shift.rs', None, 'lower', 'daf1a342cb83e427e6059a9c6e08e9432acde98497e0660b2729656fe59f1fa5'),
        ),
        {
            'antecedent::Study::prepare_mnar_fixed_shift': ('mnar_fixed_shift.rs', 'c9769c516695fc6aad4b8a1d60622020e0edfebbcebf94553f323efcfc6fb814'),
        },
    ),
    (
        'Binds the admitted categorical source and verifies its retained posterior program identity', 'prepared',
        (
            ('lowering/categorical_posterior_candidate.rs', None, 'lower', '587ad4646f9c6043c0df1843e3995105bfb45c2c45d620183df5cacff4a8b97c'),
        ),
        {
            'antecedent::analysis::categorical_posterior_candidate::prepare': ('categorical_posterior_candidate.rs', 'd1450884f3b3bb5152799f026659a5ff59df694c7fbb5db1abf8f7fbe18562bc'),
        },
    ),
    (
        'Binds treatment and response grid inputs to the verified transport identification, deferring evaluation', 'prepared',
        (
            ('transport_response_grid.rs', None, 'lower', '370dbf00cae7f42f27428c6086150a7f6bbfef9b7d134bea9bf389c11aa0491f'),
        ),
        {
            'antecedent::Study::compile_transport_response_grid': ('transport_response_grid.rs', '92ef1b8221f9287fce96af612315de237f040bcc374206b297c953c98d728724'),
        },
    ),
    (
        "Retains the caller's prefitted model and binds the original rows and optional wrapped names", 'prepared',
        (
        ),
        {
            'antecedent::MechanismProgram::with_prefit': ('structure_route.rs', 'e9f7e0d673bef673cc5f30f11de9cf6ace6c33362b8464e26ad78f5c273f8157'),
            'antecedent::MechanismProgram::with_wrapped_prefit': ('structure_route.rs', 'f6e44833df8092e23fba86ea55d702ca7c4abebad83e833b5946607236e8692b'),
        },
    ),
    (
        'Stores the discovered-edge request or supplies defaults from the existing transport evidence constructor', 'prepared',
        (
        ),
        {
            'antecedent::analysis::compiled_discovered_transport::DiscoveredClassEvidence::new': ('compiled_discovered_transport.rs', '755ab703446d6a1bfeab706adbe63143cecb03da712e28a32768570fce8c1aeb'),
            'antecedent::analysis::compiled_discovered_transport::DiscoveredClassTransportRequest::new': ('compiled_discovered_transport.rs', 'af1c326d8c669275174eb0452723da04d413758aeb37f3c5f1a10ff0b45df7da'),
        },
    ),
    (
        'Transfers the supplied retention lease to the tabular rows without fitting', 'prepared',
        (
        ),
        {
            'antecedent::data::with_retention': ('crates/antecedent/src/data.rs', 'de0b61f45e3127091dcc13b16a602d404dbee8a4723d39059535243e921d908c'),
        },
    ),
    (
        'Validates the logical plan and compiles its physical routes across all declared graph candidates', 'prepared',
        (
        ),
        {
            'antecedent::planner::LogicalAnalysisPlan::compile_physical_with_all_graphs': ('crates/antecedent/src/planner/plan.rs', '995717acb8c07c12524d68be4a5109af7496359d5dc4058a8eb577878839bf21'),
        },
    ),
    (
        'Checks the supplied derivation and observed support, and retains the checked handle; preflight does not return the recovered law', 'prepared',
        (
            ('@recovery/observed.rs', None, 'evaluate_exact_recovery', '119b0c3914d39e5e78000e36c7f642a519bbe7f48fcfdc6e2a114978a11e6a2f'),
        ),
        {
            'antecedent::PreparedObservationRecovery::from_derivation': ('recovery.rs', '746407cb0f0b55ab57af85f4119cea2487faf52d32fbfe25e10c70ffd91dff73'),
            'antecedent::PreparedObservationRecovery::refresh': ('recovery.rs', '14555f7cce792a9500bcb1779b01e6df2842735dcc39ba0af7bfc8556c9d5eba'),
        },
    ),
    (
        'Binds a retained bridge stage and its source draws to a deferred propagation-chain plan', 'prepared',
        (
            ('scientific_bridge.rs', 'ScientificBridgeDistributionResult', 'chain_stage', '33e81362c1878c12833403ff43eb79880848fed326b37a3bea8d02deb572c253'),
            ('scientific_bridge.rs', None, 'compile_bridge_chain_stage', 'abb7290abfe40ae0a092ac8bcf80ac25d04063257b6144ace2056c3a265acad4'),
            ('propagation_chain.rs', None, 'compile_propagation_chain', '4c8835204b5f8b2846a2c794f5f553604990e722fb6b4db97ffed64ec5de60fc'),
            ('propagation_chain.rs', None, 'compile_chain', 'bc31a275adb9770d4a2ef834591a203e02f8d41f0a094de7db336cf1a8b00735'),
        ),
        {
            'antecedent::ScientificBridgeDistributionResult::compile_chain_stage': ('scientific_bridge.rs', '8547ff1b8c82920699ab22aea2ac11b6a833c39a96f6e79060d7682024d69c48'),
        },
    ),
    (
        'Checks explicit graph and support levels and retains the bounded identification for deferred evaluation', 'prepared',
        (
        ),
        {
            'antecedent::counterfactual_id::prepare_counterfactual_id': ('crates/antecedent/src/counterfactual_id/mod.rs', '2e9b23eaceaa992a01a65eba30a99295b05fc79607d3e69b905eeacee979ec33'),
        },
    ),
    (
        'Stores source and target references with the declared transport defaults and no model evaluation', 'prepared',
        (
        ),
        {
            "antecedent::analysis::discovered_transport_estimate::TransportEvidence<'a>::new": ('discovered_transport_estimate.rs', '32971beaa3858bac54137059713857ec788bc69e2443234dcd1d9cddf88b5441'),
        },
    ),
    (
        'Admits the transported path-specific program before computing and publishes its result only after successful lowering', 'computed',
        (
            ('program_handle.rs', None, 'gate_named_program', 'a6db4ae418bab1005fb8cbe1d043d2a020ef494a127bd6d52da2a0edac67516e'),
            ('program_handle.rs', None, 'gate_with_decision', '855cc263f25f94062560a304a5d6af31e2d8d23bd0860ed2d8789d6105da1674'),
            ('program_handle.rs', 'ProgramPublication', 'finish', 'cf40d628bbe58fd8996f35bf2c10a0506dc12f570fce77a1168a02dd5e534cfe'),
            ('program_handle.rs', 'ProgramPublication', 'finish_with', 'c064f092c2d3c1ef4bb405818ae9e52657e6cd485da1ecb48ce5d5145bc6bf4d'),
            ('transported_counterfactual.rs', 'TransportedCounterfactual', 'evaluate', '6094a712249fdef2da7f16e053d3c62d6f949b6b2b64b9664210341e1aa05acf'),
            ('lowering/transported_path_specific.rs', None, 'lower', '7f9194af5132c43870657c62b5a424453a3fb092ef392c0ec9cb9dee040a365b'),
        ),
        {
            'antecedent::analysis::transported_counterfactual::TransportedCounterfactual::compile': ('compiled_transported_counterfactual.rs', '35c59ada6725a3a11f48286c1de37e4f2bb8b3282d1d8c13b542837d6482dd17'),
        },
    ),
    (
        'Compiles the physical plan and exposes the compiler view without evaluating the study', 'prepared',
        (
            ('execute/compile.rs', 'super::Study', 'compile', 'c8d90a0b5c774f62f9bde60d3d117085c345b0a2e0b34d8e791a5be58708df68'),
            ('crates/antecedent/src/planner/plan_view.rs', 'PlanView', 'of_plan', '9dafe3984d79816a879f51adba79d45f584839cd34490af2c982a7475917c060'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::Study::plan': ('execute/dispatch.rs', 'f9fab8922bcb7422e01fbcec4a7f8759d1d60f8961a364719561ccd013924c55'),
            'antecedent::Study::plan_view': ('crates/antecedent/src/planner/plan_view.rs', '6f142355ae0895269424b4f1cee7b489ae90c06946292cc34bf5988eb20da7a6'),
        },
    ),
    (
        'Checks source compatibility, provider trust and the exact operation before storing the measurement request', 'prepared',
        (
            ('measurement_model.rs', None, 'check_request', 'ffba77a8d307116d526822afe5c21b69a6a8f1da462096b822e3c4440e3ecc19'),
            ('measurement_model.rs', None, 'check_provider', 'dc9d4a6096c1f62d5a07f3b642be4260b9352094afd869437b087ea77dac8716'),
        ),
        {
            'antecedent::StudyBuilder::measurement_model': ('measurement_model.rs', '6bc56402287a121fb9ad28aa0e275280b278db0572a3797f94ede2ccb2d476cf'),
        },
    ),
    (
        'Checks the scenario premises and retains one deferred exact plan per compatible completion', 'prepared',
        (
            ('crates/antecedent-io/src/cpdag_completion_artifact.rs', 'CpdagScenarioPremises', 'prepare', '783d46c6d6c8df0f273b333d51b68af7e4a655af7b3ad790ff8856561f4d1048'),
            ('@cpdag_scenarios.rs', None, 'prepare_cpdag_scenarios', 'ff8b1d6883e082e91d05b34d1fcd210f3a7c9aaacfba5810f15baee443306bba'),
            ('@transport_scenarios.rs', None, 'prepare_transport_scenarios', '6b67c6ecc345cbc286482b96ad0da325e087939cb2a55b202fd127e9f5182970'),
        ),
        {
            'antecedent::StudyBuilder::cpdag_completion_scenarios': ('cpdag_scenarios.rs', '9f69576ff85c058ca5d0b5699f0baa0308513ed65edffb6e5ec5c37e1993996c'),
        },
    ),
    (
        'Checks graph and catalog proof binding and retains the requested mixed-source exact plans', 'prepared',
        (
            ('mixed_source.rs', None, 'compile', 'aad72914e995f38193555836ba63ac02d2fb7fc501e5eb82bdfaddf754ba66ab'),
            ('transport_common.rs', None, 'compile_plans', '9012bf9d6491c2d41c03a1e40f9b545a4c27f3e61d8f8465e364eb25a9cc11b0'),
            ('@mixed_source.rs', None, 'prepare_exact_mixed_source', '9f2a5e32d4731310d84ba490635a6bc521f3930d2aab4cd0bd148e768721d429'),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', 'f06bae0b765911f2b322b67dc9bf28a9fbd4d7057b18fb4b74cd5559e8c0fbb6'),
        ),
        {
            'antecedent::StudyBuilder::mixed_source': ('mixed_source.rs', 'd09f883e4d37781d07823bb542d904b31434d7ec15aaccf5816b8a8e84c4c40a'),
        },
    ),
    (
        'Decides the graph and verifies supplied observation support before retaining the recovery request', 'prepared',
        (
            ('recovery.rs', 'PreparedObservationRecovery', 'from_derivation', 'cfff32d853f3e38502ecec88b2122940542e913757843cd42eb0d9157c1fbd1f'),
            ('@recovery/observed.rs', None, 'evaluate_exact_recovery', '119b0c3914d39e5e78000e36c7f642a519bbe7f48fcfdc6e2a114978a11e6a2f'),
        ),
        {
            'antecedent::StudyBuilder::observation_recovery': ('recovery.rs', 'c2991b2831b4e77285d4c05baccff410e2107384900e144f345a53cca1ebcf35'),
        },
    ),
    (
        'Checks the temporal decision and target law before retaining the deferred sequence plan', 'prepared',
        (
            ('temporal_transport.rs', 'StudyBuilder', 'temporal_transport_sequence', '4739a6da4225311b32d3c9c8c184aa89956a11f38710cf84d22a26e83ce20de1'),
            ('temporal_transport.rs', 'StudyBuilder', 'history_indexed_target_law', '55f0c47a8bbd07d3d846597d0705d11fa5fb9fdba47317a7191685e21611e60a'),
            ('@temporal_transport.rs', None, 'prepare_temporal_sequence', 'bfbdccac72760d068adef321023e32d35310662ca57027559dd157042476f71d'),
        ),
        {
            'antecedent::StudyBuilder::temporal_transport_sequence': ('temporal_transport.rs', '948f95d4b55844894d46f4f4629d86db13a591afce9fb6ce8c9b9947b2521393'),
            'antecedent::StudyBuilder::temporal_transport_sequence_for_target': ('temporal_transport.rs', 'eadb6555de7fccc08a40aea370634752d2df0ec340a762169b62403e7534a4f4'),
        },
    ),
    (
        'Checks the z-transport proof and empirical counts where requested, and binds the exact plan without running it', 'prepared',
        (
            ('z_transport.rs', 'StudyBuilder', 'z_transport', '9fb33516b60ddd2f3e539e186e5d683cd3e99dd6c3937fa1a19db602823519ad'),
            ('z_transport.rs', None, 'checked_program', 'fe204e5728ec1c74afb4edb2e5a6aaeafe9a7e163ecfc4906dda538c59d77fdd'),
            ('z_transport.rs', None, 'require_empirical_counts', '95a69c59b10cdc7f5a5de1a47ccc449a0d33cb3c0a08185dd70e9a77b8108f62'),
            ('@transport_exact.rs', None, 'prepare_exact_z_transport', '7cd861d0278e9da6a6f94e603f0c27e0bc0c7863d76d38a444db5c227d133d0e'),
            ('@transport_exact.rs', None, 'compile_exact_z_transport', 'f06bae0b765911f2b322b67dc9bf28a9fbd4d7057b18fb4b74cd5559e8c0fbb6'),
        ),
        {
            'antecedent::StudyBuilder::z_transport': ('z_transport.rs', 'e071dae546152f5246465501c65e270b476c4b58322c3ac3b68559e73c1b2a3b'),
            'antecedent::StudyBuilder::z_transport_empirical': ('z_transport.rs', 'd9e00e2d93bc07c861572ed713965e1f4d2d00782b4a878a49e4f0550fe2f472'),
        },
    ),
    (
        'Checks that the supported estimator swap preserves the existing identification and binds a new prepared program', 'prepared',
        (
            ('estimator_swap.rs', None, 'require_compatible_proof', '2363b24bdb2503d6b641f8bdc21d6a62ffc9ee32ba2e132eb29b004e2be9314a'),
            ('prepared/prepare.rs', 'Study', 'prepare_with_swapped_estimator', '59afe8a72d8e124d5401d042274287e8266250a406733109b28fe22dfa4807a1'),
        ),
        {
            'antecedent::PreparedStudy::swap_estimator': ('estimator_swap.rs', 'fce96fd40b0cdb3c2b9cd7cb1485a94cfe4c3d7538b2ead7275b8a42e07006ec'),
        },
    ),
    (
        'Checks and seals the declared adaptive procedure without analysing outcomes or sampling its law', 'prepared',
        (
            ('adaptive_procedure_declaration.rs', 'AdaptiveProcedure', 'from_contract', 'eef2e8ee3d9f4fb570ea794d152f2f8859a896e3441ecc741ab6ff4eb6289b1f'),
            ('adaptive_procedure_declaration.rs', 'AdaptiveProcedure', 'contract_agreement', 'cc45d7fee18d3d54509e6b8692a077016f74eea36c90718554fb524d4319876f'),
            ('adaptive_procedure_declaration.rs', 'AdaptiveProcedure', 'sealed', '43ff0afc719faea58440695c1867840d821db4ee48ce410cf6244ff774a729fd'),
        ),
        {
            'antecedent::analysis::AdaptiveProcedure::from_contract': ('adaptive_procedure_declaration.rs', '3ae9f1cb09c7bcca24f3f43a9649f442f0091e110d9ca60c52fd38fbfb9ee721'),
            'antecedent::AdaptiveInferenceSession::procedure': ('adaptive_inference.rs', 'cd005abd3d9a37e9f4dd410ab2eec93b40e067921bfdab17f45c1b00382a5866'),
        },
    ),
    (
        'Verifies the table and positional schema and binds the supplied graph posterior unchanged', 'prepared',
        (
        ),
        {
            'antecedent::AcceptedPosterior::pooled': ('structure_route/acceptance.rs', '74b0e72cd48cd00789f51a6f863924e107eed275ec580837cad8db57b87dba5c'),
        },
    ),
    (
        'Projects evidence needs and next actions from the compiled identification refusal without estimating or ranking', 'prepared',
        (
            ('evidence_plan.rs', 'Study', 'retained_failure', 'a9143f3dffb3db6dec648c024bf98fdbabcc936de738b2a84112ccc56031ded1'),
            ('contract.rs', None, 'failure_evidence_needs', 'ee5299fc3af44cf3d5855cc5cdc1cee72f0b3658dd7387e42a05f1501f26af03'),
            ('contract/evidence_needs.rs', None, 'derive', '912cc11c8ddf8895088323db96d092dab7d3e0c75911efe5f39dc829fca8c327'),
            ('contract/failure_inputs.rs', None, 'failure_inputs_of', 'ef9761dd6f23bd271d1215dd5ccd49c8dd67ed1de01b091b9b08dc9de5e6be5d'),
            ('fallback.rs', None, 'failure_capability', '9c00c18e103957ae69981d26bb4cd55ef13ddd380b5647919e2ffc67765862d1'),
            ('fallback.rs', None, 'failure_capability_parts', '07f65371677f55b15bd051439818a95343f5982b4df1f85844083b2c66a4c5e9'),
            ('crates/antecedent-design/src/failure_routes.rs', None, 'failure_routes', 'd82dce1a9238b8bc1f01262f73524ab7a19b6763533496d7c64e7e921e60e798'),
            ('crates/antecedent-design/src/candidate_generation.rs', None, 'generate_candidates', '5678541a7cdb96c91c037d7bd42cf5f592c699602660e214fb19063ca6c5f9c5'),
            ('execute/compile.rs', 'super::Study', 'compile_for_goal', '75749b25479e52609edd1b262d2eafad6ed99d608972819634b76a1fe445e428'),
            ('execute/compile.rs', 'super::Study', 'compile_with_retained_identification', 'c20018c292b39d100dd73f3d2e9c5ae71ce9a5b36d04456547c16cd398a8dc74'),
            ('execute/compile.rs', 'super::Study', 'compile_with_route', '4418a3e5a1916fbe78d08cb5970ae5c55c6ea984132ffb22acf03fb29cc55711'),
        ),
        {
            'antecedent::Study::candidate_templates': ('evidence_plan.rs', 'b8a1b8c146172c23ed4a079541c631e7c3a484b985091cbf2c29634f98d77023'),
            'antecedent::Study::evidence_obligations': ('evidence_plan.rs', 'a64bdb67a3b96755c57d388ac5c11944f4ccf3e127ae172fc31daeb3d876b52e'),
            'antecedent::Study::failure_capability': ('evidence_plan.rs', '2a0b1b055dadc1d16d2fe4d7372a2fa17c4b1e20fa3889c106ce122adc0617b1'),
        },
    ),
    (
        'Rechecks the analysis rows against the retained split and binds them without refitting discovery', 'consumer',
        (
            ('crates/antecedent-discovery/src/selective/reuse.rs', 'SampleSplitReceipt', 'verify_against_source', 'ae4bbda828f6c738e540fdf67d6710b91d21ad9ce0011923985253ea0c0602d8'),
            ('crates/antecedent-discovery/src/selective/reuse.rs', 'SampleSplitReceipt', 'check_analysis_table', 'f497b5153824617e308d156fafa4cc81302ae77b77eb728193ab9052c98b22dd'),
        ),
        {
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::check_analysis_table': ('sample_split_analysis.rs', 'd47f0399ff06e0ed929b88221bb1ec954c2af2cd611db28af21536d0cb28f55c'),
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::verify_against_source': ('sample_split_analysis.rs', '548a2228288315eb972fce89ce93abf728778cd1f7d70a85890934e6a4df0b69'),
        },
    ),
)


_BY_PATH = {
    signature: (source, expected, helpers, disposition, witness)
    for witness, disposition, helpers, entries in _FAMILIES
    for signature, (source, expected) in entries.items()
}


def classify_shared_preparations(root, fn, definition, body):
    """Use the exact source span and independently check the shared lowerer."""
    from rust_execution_audit import _method_body

    entry = _BY_PATH.get(fn.audit_key)
    if entry is None or definition.name != fn.name or definition.impl_owner != fn.impl_owner:
        return None
    source, expected, helpers, disposition, witness = entry
    if definition.source != _source(source):
        return None
    try:
        text = definition.text(root)
    except (ValueError, OSError):
        return None
    if (_method_body(text, fn.name) != body or _fingerprint(text) != expected
            or not _verify_helpers(root, helpers)):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)
