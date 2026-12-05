"""Bind checked reader, replay and storage paths to their Rust implementations.

A reviewed entry names the exact facade signature and the source that implements
its retained reader. A changed dependency leaves the signature open for review.
Several facade entry points can reuse a single checked reader.
"""
from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


from dataclasses import dataclass
from hashlib import sha256
import re

from _rust_source import lex


def _digest(data: bytes) -> str:
    return sha256(data).hexdigest()


def _bindings(source: str) -> str:
    """Bind type aliases and imports that give checked calls their Rust meaning."""
    code = lex(source).kept_skeleton
    bindings = re.findall(r"(?m)^[ \t]*(?:pub(?:\([^\n]+?\))?\s+)?(?:use|type)\s+[^;]+;", code)
    return _digest("\n".join(bindings).encode())


@dataclass(frozen=True)
class _Review:
    witness: str
    entries: dict[str, tuple[str, str, str]]
    dependencies: dict[str, str]
    disposition: str = "consumer"


def _review(
    source: str,
    witness: str,
    bindings: str,
    entries: dict[str, str],
    dependencies: dict[str, str],
    disposition: str = "consumer",
) -> _Review:
    """A reviewed reader. A reader that also opens a unit publication is `computed`."""
    return _Review(
        witness,
        {path: (source, item, bindings) for path, item in entries.items()},
        dependencies,
        disposition,
    )


_REVIEWS = (
    _review(
        'crates/antecedent/src/analysis/temporal_transport.rs',
        'Checks retained identities and compares the recomputed temporal report.',
        '56f63d95d4adab3e78a5ca3423b7b0f508a93c4472b47c6ccc47e7d66e6e31b0',
        {
            'antecedent::analysis::api::consume_temporal_transport_artifact':
                '9def25420b77033aab58fe3f4478da0629516b9690e6d44a576c00532d1d88ab',
        },
        {
            'crates/antecedent-io/src/temporal_transport_artifact.rs':
                '2e8e94acfb65227d84cb43f063bc65a94175ed72e971d619f53af39356c446b2',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/transport_scenarios.rs',
        'Checks archived scenarios and source bindings and compares the recomputed report.',
        '23390dac0256c23c5e6453949341e80f9fe83d90da406780ce28523099099b9d',
        {
            'antecedent::analysis::api::consume_transport_scenarios_artifact':
                '095da430671f3ddbe4b9b9f1896f30c9cfe1bbf02b30a1e7c7ce98542ed52f3b',
        },
        {
            'crates/antecedent-io/src/transport_scenario_artifact.rs':
                '27d08a24583ad99adbdbc0f079dce90a924e7503b0e41f9bf0ffc1b6656f92a6',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/mixed_source.rs',
        'Checks archived proof and provider identities and returns only replayed distributions.',
        '657a812d279142947ef2c15a36e22e7c5ce285eb880d2a189e140e3836cb6031',
        {
            'antecedent::analysis::api::consume_mixed_source_artifact':
                'b11b2a3257b999c7c71e466928b5eb143eeb388a56568774622628e45ef91008',
        },
        {
            'crates/antecedent-io/src/mixed_source_artifact.rs':
                '8c933f93e51d3e2f92ed0b22e0acb41260755efc883359527567c10c023cdb13',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/recovery.rs',
        'Verifies archived recovery proof and law bindings, then returns only independently replayed results.',
        'f78c58b5a339f009826843fb2d70ed24e3bdaed514bcecc3e0c25642eb196b43',
        {
            'antecedent::analysis::api::consume_observation_recovery_artifact':
                '2030e390ae0f10e28ab0ffb847df4bd54b49d2c1b0e9878e39dd4122309525eb',
        },
        {
            'crates/antecedent-io/src/recovery_artifact.rs':
                'd0e78ca4a25ae128d40778427ce7ee6bc424492c2c2a860bd7c581b12a04c6c8',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/predictive_assessment.rs',
        "Replays the retained candidate and validation information under the caller's limits and verifies its expected identity.",
        'f33246d452eec05db2c12f5b878a11b65c0f4ce8e9b17665e0300e34829f4b65',
        {
            'antecedent::analysis::api::consume_predictive_assessment_artifact':
                '727ad9e58050d8119e5ed0ba0fd472f124df361fc0136b292f90d3dc880731f2',
        },
        {
            'crates/antecedent-io/src/predictive_assessment_artifact.rs':
                '6c9b3bb3a1c1c006167b80596ebbcca602412129aaf4fbd990d951e4490531a3',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/adaptive_inference.rs',
        'Reads the retained adaptive result after verifying the monitoring contract and numerical replay.',
        '827da34c8290f4c9930cdbf5c371ba3745474dc7fc95cf5bba096e1e20d99bae',
        {
            'antecedent::analysis::adaptive_inference::consume_adaptive_inference_result_artifact':
                '8f5f1436800fa0991ff4efb65f2ef05452bb5d3e01adf819dbd5bb2994b42ba4',
        },
        {
            'crates/antecedent-io/src/adaptive_inference_result_artifact.rs':
                'dc4a01eea278f60206bb91da7f065c12e6827c5c2861d92f23ecaec511af28bd',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/categorical_treatment.rs',
        'Delegates to the checked retained categorical replay and wraps the resulting artifact.',
        'a21e00416518cddb5ce28d5b881c6567635b1b7c780eb434213f8ba0dfb73dab',
        {
            'antecedent::analysis::categorical_treatment::CategoricalTreatment::consume_with':
                'e9d770e3835b68a264063259d844623e9d2b575ee2cd04a501c195b9ddfd744c',
        },
        {
            'crates/antecedent-io/src/categorical_treatment_artifact.rs':
                '508ca289b1bd00abad06ce9b6ca514e1ca0cec00e30977c346aa15ac936cf7d0',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/vector_treatment.rs',
        'Checks the retained joint fit, scores and expected identity.',
        '8c51b14e1f911f365fcd2c0252183f41bfb8e5fdb1bde3eb9a16226112f1fff0',
        {
            'antecedent::analysis::vector_treatment::VectorTreatment::consume_with':
                '5ee91595b02f5cbb3b87b1be59977fcbe97fb96842829894a61ed5bc87c708fd',
        },
        {
            'crates/antecedent-io/src/vector_treatment_artifact.rs':
                '859083f7eaf9d1e95a22c2f5f865e8d95d970cb67394c187ee41f9cf413c84a6',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/latent_class_effects.rs',
        'Replays the retained latent-class fit with the required data and validates the reported result.',
        'e408361002525b9c364a20ef051f0aea3d6ecf0bf96f17cef0e0121a1de0eb52',
        {
            'antecedent::analysis::latent_class_effects::LatentClassEffects::consume_with':
                'e1df2f53c5f7f00d3eb6efc418e96b396aa7a73fa7973f164b196a66a9eeb43b',
        },
        {
            'crates/antecedent-io/src/latent_class_artifact.rs':
                '433e883832a440e17488a03344f9e94b308acac8e7c6e0eb6c1425d65f34e50d',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/nonlinear_mediation.rs',
        'Replays the retained mediation fit with the required data and validates the reported result.',
        '4e75359ed58896e46787ac874b15b004b943cd020623d6096e089bada39618e2',
        {
            'antecedent::analysis::nonlinear_mediation::NonlinearMediation::consume_with':
                '83cf47b1c87530f6fd1648d054593225e78009babb6d3bca9069be166a84f287',
        },
        {
            'crates/antecedent-io/src/nonlinear_mediation_artifact.rs':
                '7d6d01cd6c251c6420888b0f97e7cb90408e8336712e456303edb5733101fd60',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/dose_grid_functional.rs',
        'Checks the bounded dose-grid replay against its archived premises, data and result.',
        '7f52b58e87f5d88bf0c53a7bb92e35008681ac0638d886bf5f0ae8f39704bff4',
        {
            'antecedent::analysis::dose_grid_functional::DoseGridFunctional::consume_with_context':
                '80650cc0a2c4d6c75227dc66a79171ed9944d65b2e000b3f20a50d517bb9c312',
        },
        {
            'crates/antecedent-io/src/dose_grid_functional_artifact.rs':
                '028e7f153ebe7ce2fe087c0c0dd33e723dca5a9e0ee60383831aecd219c5b39d',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/temporal_counterfactual.rs',
        'Verifies the retained temporal counterfactual against its reconstructed result.',
        '54ec09df1988f75259862bc82139940088f97d77c031574cd169e59c2cb92a50',
        {
            'antecedent::analysis::temporal_counterfactual::TemporalCounterfactual::consume':
                'fb8c7d9faa857e154e812973e00017385ba63f317dc482a8cf752329d6912b36',
        },
        {
            'crates/antecedent-io-core/src/temporal_counterfactual_artifact.rs':
                '559d5964b002cb55de50a8aff612331bdc8a26d9f69cd8c38d74b4b99bec3f1d',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/temporal_counterfactual.rs',
        'Verifies the retained multi-action counterfactual against its reconstructed result.',
        '54ec09df1988f75259862bc82139940088f97d77c031574cd169e59c2cb92a50',
        {
            'antecedent::analysis::temporal_counterfactual::GeneralTemporalCounterfactual::consume':
                '60cd24503abc4f455caec811e6cf1fe2e17f49240728905771e5ec680e32c66f',
        },
        {
            'crates/antecedent-io-core/src/temporal_counterfactual_general_artifact.rs':
                '8f396d0edc4852aedb5213f69377c67dfb2bf8909267873c94a314d813abb856',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/cross_world_execution.rs',
        'Checks the retained cross-world execution identities and replay.',
        '2bab730f3991fe2c55b81e62ec480010da37bfa6c0b12ccef01b3f7c0eec76c2',
        {
            'antecedent::analysis::cross_world_execution::CrossWorldExecution::consume':
                '4d693ddb70ece9c09710154ae3d5c18a456792fffef9dda2dc9d98a5b95b681c',
        },
        {
            'crates/antecedent-io-core/src/cross_world_execution_artifact.rs':
                '9f6e3e4860244c1e9ce68d518145f3441f3617a5bd715d2cfc9e8266e70ff301',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/bayesian_posterior_row.rs',
        'Checks the retained posterior row and carries its replay context and observed facts.',
        '1bfc331c14fbe363fa571d9b22c89e585ff057ddef9ac1c79fcb0d8a5e536d0e',
        {
            'antecedent::analysis::bayesian_posterior_row::BayesianPosteriorRow::consume_with_context':
                'cec4b49e63e4701450c22a5a3a54423f94f6a1a5ff686fce235306942ef8c6a0',
            'antecedent::analysis::bayesian_posterior_row::BayesianPosteriorRow::consume_observed':
                '907f8721cbd7434f51b91e8f0932805c86e7144fa91796736448d191946de95a',
        },
        {
            'crates/antecedent-io/src/bayesian_posterior_row_artifact.rs':
                'b95bde1ae62d6ee3b01cbc327ae197b0fdae4386606caae43ff5de7cd42bfed9',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/recovery_chain.rs',
        'Reconstructs the carrier from verified premises and replayed recovery results.',
        '76bdba8aae4e4d5ec65dd4bbf6eeaa7d8c130de4528f406fb8bb2d0d3b94421f',
        {
            'antecedent::analysis::recovery_chain::RecoveryChain::consume':
                '9ff8db0ec5882884397366ab37fe3559ac41e8ae337db8e3771b01f805cb6cf1',
        },
        {
            'crates/antecedent-io/src/recovery_chain_artifact.rs':
                'f3123a86d7134118dc2a75f3892616dee191d8e5db91a818c0537df8ff6f8bf1',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/discretized_composition.rs',
        'Checks the retained discretized composition against the expected identity.',
        '53ec53ca8329cf7a6575a04bba02f46d941270d19ce8a7fa5f7455178ad4f1a5',
        {
            'antecedent::analysis::discretized_composition::consume_discretized_composition':
                '260411262aee49588660a3556eb3fa0fb7cff72dd78b2fbf44ec42cf9e077c29',
        },
        {
            'crates/antecedent-model/src/discretized_scm_artifact.rs':
                '20b822bb864e2c0b78aac1711bc1952f751c17f726d53e291ad732c7e7b8ecc2',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sequential_evaluation.rs',
        'Checks the retained sequential evaluation against its expected identity and recomputed values.',
        '3ddef6866e303fe4a9cb3cf84d2009f0e9bf2f3e92854d06ba3a0f343476182b',
        {
            'antecedent::analysis::sequential_evaluation::consume':
                '34038ae4824029c44487643797f1ae3e26d0b76b67fb8c3484ec15f6d1770636',
        },
        {
            'crates/antecedent-design/src/sequential_evaluation_artifact.rs':
                '6611b3651f99cc57bbbd1869bceadf47011a75914310ffd4f0527cf5071ee27a',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/repair.rs',
        'Admits the repair-search receipt unit, then publishes the retained repair report only '
        'after recomputing it within the supplied limits.',
        '4eb6dbc2da4e7d6085d9ae68072723df84fb2a02e1b336bd8d75c96ef83a74cf',
        {
            'antecedent::analysis::repair::consume_repair_artifact':
                '248f66fce753ca0d6d07c3dc86c408016ce70e55c2ee70b537967a2d073e19f3',
        },
        {
            'crates/antecedent-design/src/repair_artifact.rs':
                'f30e2f3b74a0af209d721b6373bcef5a1c3f23462043d1557aad1ff6219fcfe8',
        },
        # The reader opens the `design_based.repair_search_receipt` publication around the replay,
        # so it publishes that unit rather than only consuming a retained result.
        disposition="computed",
    ),
    _review(
        'crates/antecedent/src/counterfactual_id/artifact.rs',
        'Shares the counterfactual ID replay that verifies archived digests and checks point values by two implementations.',
        'e4ceee379e727863f2824dcf2fc759fbe55144cf83fb4e089aade72d89b0587f',
        {
            'antecedent::counterfactual_id::consume_counterfactual_id_artifact':
                'ca1766c54dfb9cf8a5326cc6a4670e3edebd701e44caf0264281639bc7c41a03',
            'antecedent::counterfactual_id::consume_counterfactual_id_artifact_for_data':
                'd642272528ca906ca72989dfb74e88c508657dfa90b28748563dbbe5078b53f8',
        },
        {
            'crates/antecedent/src/counterfactual_id/artifact.rs':
                '445b0c8daeeb020d736e7aa6bb9d6f663991b1780aff8dbd670aad7823df86ef',
            'crates/antecedent/src/counterfactual_id/mod.rs':
                '1b00fff13c77af941ac032c31c477a471e46489e66b78a08a56ee463cd08e0ab',
        },
    ),
    _review(
        'crates/antecedent/src/cross_world/artifact.rs',
        'Shares the cross-world replay that binds the graph, witness and data and compares the recomputed point.',
        '5347688aff0c1827fa69230253b4f4325c7f7437a4d53662989770bb924c8201',
        {
            'antecedent::cross_world::consume_cross_world_artifact':
                '8733e737230c3e5d07f9e6e160f9589968c1a067492417c14e3b07fa40b60646',
            'antecedent::cross_world::consume_cross_world_artifact_for_data':
                'fe899a72407f08add4465e51b9a3c324be757a12bef04946cac5b325380dab58',
        },
        {
            'crates/antecedent/src/cross_world/artifact.rs':
                'ad12deb5e513e4bbe99591f63c4dfeb16402922ce7a8da8a3c07dfa60c9077a3',
            'crates/antecedent/src/cross_world/mod.rs':
                '277263d487c833f2aa408f9bb0a27095c9eb37aa99331cbc31a0a633491a8ce1',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/rpcmci_portable.rs',
        'Replays the retained RPCMCI artifact against the independently supplied identity.',
        'acd2079f7672c10f18b7f72fe8763052b33defeaef01724b4721b8a3539339c5',
        {
            'antecedent::analysis::rpcmci_portable::consume_learned_rpcmci':
                'ce603826d6e862b5d93344c672d3e1e7d69ebc17ca0e2679ecbb615d531d3a01',
        },
        {
            'crates/antecedent/src/analysis/rpcmci_portable.rs':
                '99ed4cce92a595ae514d5f49c76be26dffe64b6f9b30d0941cc18d1ea7a725d1',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/discovered_transport_estimate/verify.rs',
        'Replays and compares the discovery and transport estimate under the supplied limits.',
        '16e1e498b56324fbe8183be0b1be4efd20e8d100c73b4cf2455bdbdb5e9f0b59',
        {
            'antecedent::analysis::discovered_transport_estimate::verify_discovered_transport_estimate':
                '4021568cdfb2166fc0816f3c2100c8abeaf5e27a2200089fed66d091b87da302',
        },
        {
            'crates/antecedent/src/analysis/discovered_transport_estimate/verify.rs':
                'e555eea22f9b02d35fac04cc257e8853c467ae7ff0e7858ec3705e100ba8f7f2',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/decision_reliability.rs',
        'Serializes the retained decision-reliability artifact without executing a live route.',
        'b5eef7be8686a16ba82045a2473d86dab3dac03e0642ce7e231623d26824f967',
        {
            'antecedent::analysis::PreparedDecisionReliability::export':
                '2576cb7c330a585158aa5bfd27f4604ecd78d1dffc0848d6a1b81b707ab4dc64',
        },
        {
            'crates/antecedent-design/src/decision_reliability/artifact.rs':
                '8122aaf73d27ee58851be76a75b5f64052244bfb2c77592b2e12a051db9bac87',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/decision_reliability.rs',
        'Verifies retained decision reliability after ruling out a different artifact type.',
        'b5eef7be8686a16ba82045a2473d86dab3dac03e0642ce7e231623d26824f967',
        {
            'antecedent::analysis::consume_decision_reliability_artifact':
                'bb03bce7ab85a06ea3d3373cd5940bfd4cbd6259f468a9a56e5eca1bab470b73',
        },
        {
            'crates/antecedent-design/src/decision_reliability/artifact.rs':
                '8122aaf73d27ee58851be76a75b5f64052244bfb2c77592b2e12a051db9bac87',
        },
    ),
    _review(
        'crates/antecedent/src/retained_refresh.rs',
        'Moves retained refresh state through budgeted storage without fitting or publishing a result.',
        '668f94a33a39dd7f5b2893baeb2cd198d1956bb7871af6630fc9e3665fb82c4e',
        {
            'antecedent::retained_refresh::RetainedRefresh::spill':
                '10a19577f95cf8f494b96253abac0bb41206202c22599b918479128d6c667575',
            'antecedent::retained_refresh::SpilledRefresh::reload':
                'f90d917c348fa84a15014020431fd86121b85c5d7986db6c22ce97ea288e1d9c',
            'antecedent::retained_refresh::spill_registry_within_admission':
                '4c0b38773f18be7666a17eec5b6ec02a5a1fc0f4aa49c660909dd392a0d4f5f4',
        },
        {
            'crates/antecedent/src/retained_refresh.rs':
                'f431fbc1b93001bd2440b55564c2c340c88565c176ecb016e4baa82f6d351b67',
            'crates/antecedent-state/src/disk_retention.rs':
                '9bb5f85715cfed267ce1f262aa3d41eefc26d58665784566f54ff0d3b3baf40a',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/array_fits.rs',
        'Returns cached bytes or budgeted serialization of the retained fit without fitting.',
        '9b94a5b212bf3026f82cde14aa0b0b6da2ff72a32b5130fe4d78588bf7fb1d54',
        {
            'antecedent::analysis::array_fits::ArrayFit::encoded_with_context':
                'f04bd60dece289e2d8105e566f692c3c3bdff5650d683bb837d36273c9ef8293',
        },
        {
            'crates/antecedent/src/analysis/array_fits.rs':
                'c27dff4772f97b0a2882519ad306bd36d20f8c8288553f5d18405b32417619cd',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/contract.rs',
        'Reuses the execution-stamped claim checks to seal the existing result under its exact contract and source.',
        '6a1b9e501be571f2c014c78f73a3fa72b33b917bb068954f2467046335aef61d',
        {
            'antecedent::PreparedStudy::execution_contract_with_quantity_labels':
                '7274706fd35e99eeb388c408ebb48f43c98b008692071cd159bffafcbbfac743',
            'antecedent::PreparedStudy::execution_record_with_quantity_labels':
                '430e21b79aed37d1b480dffdbf7791b232c4605e9f5f1885aa12e93ea1113772',
            'antecedent::PreparedStudy::encode_contracted_result_with_quantity_labels':
                '73e94a3c6996cacda0026015d642231dd3256cd9c29917bdb5c49c25ab83e947',
            'antecedent::PreparedStudy::encode_contracted_result_with_source':
                'a6da8c67c3203a56608ca751ecca3e50535848ce728b3ac89b14d73f706d0832',
        },
        {
            'crates/antecedent/src/analysis/contract.rs':
                'bfbdc3a5a6dca63c8dea54672c9699dca0ad8e39f7cda079f87cbab0abf81632',
            'crates/antecedent/src/analysis/contract/claim.rs':
                'e2e6a73a31c392ce96fa513f28c46d61b71d8640dda5fce7808753736fc1cf88',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/contract/claim.rs',
        'Seals the already executed result under its matching contract and preserves its scientific value.',
        '1c88fcd2e7275e8d25dadd9efcd92e47ebd82565940e93b1504410b5a69ff991',
        {
            'antecedent::StudyResult::claim':
                '543158b6e00ff161ae057229987cd43dd916d51624cd0283ec6a2f0597372b70',
        },
        {
            'crates/antecedent/src/analysis/contract/claim.rs':
                'e2e6a73a31c392ce96fa513f28c46d61b71d8640dda5fce7808753736fc1cf88',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/compiled_study.rs',
        'Checks that the retained inputs reconstruct the executed contract, then archives the existing result.',
        'f9d316ee1294d2ec67e02b2a7b365edeb8df7cb72f1da354c51becdf5d3c4f9c',
        {
            'antecedent::PreparedStudy::save_compiled_study':
                '44355af6c3c3cdbd65596016822e2fb7872343e1e1cfc56f2ec0c35c0d3c5c7f',
        },
        {
            'crates/antecedent/src/analysis/compiled_study.rs':
                'f4f1706e37e1140df79718afd2e06b81dcb33d1250dd6c3a67da8e0ae8ef12f5',
            'crates/antecedent/src/analysis/contract.rs':
                'bfbdc3a5a6dca63c8dea54672c9699dca0ad8e39f7cda079f87cbab0abf81632',
            'crates/antecedent/src/analysis/contract/claim.rs':
                'e2e6a73a31c392ce96fa513f28c46d61b71d8640dda5fce7808753736fc1cf88',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/recalc_bayesian.rs',
        'Serializes the existing Bayesian result through its retained prepared handle.',
        'c6c2af96a522d2a5de388c29bf4b798bfdcadfa87319103f73bdcfab7239b13f',
        {
            'antecedent::analysis::recalc_bayesian::BayesianSession::export_result':
                'b783b3b6ef234a5e82d4c05a9bec219bf86d58d06aeb9eb4674a2701f4f6080f',
        },
        {
            'crates/antecedent/src/analysis/contract.rs':
                'bfbdc3a5a6dca63c8dea54672c9699dca0ad8e39f7cda079f87cbab0abf81632',
            'crates/antecedent/src/analysis/contract/claim.rs':
                'e2e6a73a31c392ce96fa513f28c46d61b71d8640dda5fce7808753736fc1cf88',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sample_split_analysis.rs',
        'Checks the retained split against its source mask, weights and reconstructed receipt.',
        '1f9b448d5fb8554da5a7b8be2071af8f5e366d459b9b04ee4a10886be686a078',
        {
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::verify_against_source':
                '548a2228288315eb972fce89ce93abf728778cd1f7d70a85890934e6a4df0b69',
        },
        {
            'crates/antecedent-discovery/src/selective/reuse.rs':
                'b2560efa6390e2f7176a6cffa30cb53373269d560345fe85d8f28199a3d7fd81',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/decision_reliability.rs',
        'Compares the supplied uncertainty with the existing artifact draws, request and validation.',
        'b5eef7be8686a16ba82045a2473d86dab3dac03e0642ce7e231623d26824f967',
        {
            'antecedent::analysis::PreparedDecisionReliability::verify_derived':
                '9542770f7c422376cf313997210765c6a98bdfd374f69d6e947bcf45bd229f13',
        },
        {
            'crates/antecedent-design/src/decision_reliability/interval.rs':
                'db3798ab7ec2be0edd42b30a268b2473d0a6748d2f3eeb6713c01e4d68acb3a7',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/flagship_mixed.rs',
        'Requires caller-held current source authority before independently replaying the retained decision.',
        '4fc99206a32f859579c073e38cf288f926f48dbb4bd40cd44ef1be430d27612e',
        {
            'antecedent::analysis::composition_verification::load_decision':
                '64f31a61edcf1d1356b9f969b5bddad44ba61fa0765abc15b373cd78fb1f323d',
        },
        {
            'crates/antecedent/src/analysis/flagship_mixed.rs':
                'ef014d46a74a20970f2d64d84ea4cbe8df82ce48dcae5751a79f4323868bac19',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sensitivity_source.rs',
        'Replays the retained sensitivity inputs and independently compares the derived surface.',
        '3c8c0ec21e55066ad821ad09018f9e3a9f7f6a374dde0c036c26aee58a60dbd9',
        {
            'antecedent::analysis::sensitivity_source::SourceBackedSensitivity::consume_with_limits':
                'd5bf91af67774daad27156b6594242b93285dcc407f65aad06f7f0d43fe7ed08',
        },
        {
            'crates/antecedent/src/analysis/sensitivity_source.rs':
                '08aaacc1e55cd637f64055d2c1c0e5af711fe08184e0ba810e1cdc7d7ba92b58',
            'crates/antecedent/src/analysis/joint_sensitivity.rs':
                '9a15aa44ef861c7953c5137cbbdcf0aef5daf5c0267b4c12cf18c76fa42e9c62',
        },
    ),
    _review(
        'crates/antecedent/src/report.rs',
        'Renders a retained plan or execution-stamped claim without executing an estimator.',
        '4595a281404ee3b2d652d3e8ac8d2b2e8490c140c70b6c36591e2085a64b3038',
        {
            'antecedent::PreparedStudy::report':
                'cecf35e386f9697392db79b3ea474871b547845b3462e9268625a30336cab414',
        },
        {
            'crates/antecedent/src/report.rs':
                '2f8b9dccb648e9304ed7cec4747466594fe4328af39e6a93afe1fd6ecdf06356',
            'crates/antecedent/src/analysis/contract.rs':
                'bfbdc3a5a6dca63c8dea54672c9699dca0ad8e39f7cda079f87cbab0abf81632',
            'crates/antecedent/src/analysis/contract/claim.rs':
                'e2e6a73a31c392ce96fa513f28c46d61b71d8640dda5fce7808753736fc1cf88',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sample_split_analysis.rs',
        'Checks the analysis table against the retained split receipt and returns only success or refusal.',
        '1f9b448d5fb8554da5a7b8be2071af8f5e366d459b9b04ee4a10886be686a078',
        {
            'antecedent::analysis::sample_split_analysis::SplitDiscovery::check_analysis_table':
                'd47f0399ff06e0ed929b88221bb1ec954c2af2cd611db28af21536d0cb28f55c',
        },
        {
            'crates/antecedent-discovery/src/selective/reuse.rs':
                'b2560efa6390e2f7176a6cffa30cb53373269d560345fe85d8f28199a3d7fd81',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/proposal_arrival.rs',
        'Checks retained proposal ownership and compares the result with a bounded recomputation.',
        '9f69fb1b20c554291825a14f7c94dd06cbdc195fff6c68d4ed9f36528537fc3b',
        {
            'antecedent::analysis::proposal_arrival::ArrivalArtifact::consume_with_limits':
                '82b0df5a94481583807ea75046aa1b4245da27971b990821a68039d305a12a5b',
        },
        {
            'crates/antecedent/src/analysis/proposal_arrival.rs':
                '562043e2e59d38724dc679716268984d5495c637c49e5332a29e97140960334e',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/pag_identification.rs',
        'Checks the archived PAG result and reconstructed program against separately retained identities.',
        '8aeff96cec54ebe2420c4dcaefdb96d81c59b5dabedf92c5d261f52ffb0a2055',
        {
            'antecedent::analysis::pag_identification::consume_pag_identification':
                '5d9f61cfcff1e347ca8ad98922ebc629a93246f9458dd968460a8e866c80babb',
        },
        {
            'crates/antecedent/src/analysis/pag_identification.rs':
                '0740344a4af2cd093d52a7ea7e95abddecf76811a91a50e4b5717f4a9ce25425',
            'crates/antecedent-io-core/src/pag_identification.rs':
                'de481a3affffbcc4d4f7714c26e5576643ba3a8cc6cc4315c284f525bc0f5a91',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/transported_mechanism.rs',
        "Re-derives the declared mechanism transport and requires the caller's retained identity.",
        'a9bcdb1854bac33a1215eb0b91f7bb43aee8ce7f005c102b671c70940184c644',
        {
            'antecedent::analysis::transported_mechanism::verify_mechanism_transport':
                '3e42e262bef75e43f98bf876526fcce7c2dfdf0ae84cdafc42bbdd52a8192acb',
        },
        {
            'crates/antecedent/src/analysis/transported_mechanism.rs':
                'd58ff927b6324293605b5e3c48c68d2880dff85aa854a7db65cfbb7614edce48',
            'crates/antecedent-model/src/mechanism_transport.rs':
                '6f6ddcd7a9df6f1ec70ace14571fdc9199953279932dbbc91ed99985830edd78',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/transported_cohort.rs',
        "Recomputes the declared extrapolative cohort transport and requires the caller's retained identity.",
        'fef462fb87de0b151da122a79b38204eeef845cdc1a090681670569ad3b86cc5',
        {
            'antecedent::analysis::transported_cohort::verify_cohort_transport':
                '7af68857eeec9d1c44dfd989960501529b8fa37ea80f466e4e447d080904a678',
        },
        {
            'crates/antecedent/src/analysis/transported_cohort.rs':
                '2b491c8724d05e85935189cb47b6b4be8ca3e063f50fe9a9935ebc93726f6af6',
            'crates/antecedent-learn/src/transported_effect.rs':
                '53d41d5a9a77fd6c17d2b4ed16ac04278bb754f89ba4f837f11020a2ea300618',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/cross_world_execution.rs',
        'Re-derives the uncertainty from the retained execution and compares the complete supplied account.',
        '2bab730f3991fe2c55b81e62ec480010da37bfa6c0b12ccef01b3f7c0eec76c2',
        {
            'antecedent::analysis::cross_world_execution::WholePathAccount::verify_against':
                'e5491583a3c31a0efe89f79b814412993beb6a8e990e69c6bddd9b994dde931e',
        },
        {
            'crates/antecedent/src/analysis/cross_world_execution.rs':
                '08c6f86774f077bc729fe39c8a986afbe6bc4af0e4d04cfc01d29b0c95cb6e40',
            'crates/antecedent-io-core/src/cross_world_execution_artifact.rs':
                '9f6e3e4860244c1e9ce68d518145f3441f3617a5bd715d2cfc9e8266e70ff301',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/sensitivity_source.rs',
        'Replays the source data and checks that it reproduces the supplied sensitivity surface.',
        '3c8c0ec21e55066ad821ad09018f9e3a9f7f6a374dde0c036c26aee58a60dbd9',
        {
            'antecedent::analysis::sensitivity_source::SourceBackedSensitivity::checked_with_limits':
                'cf0ba52843c9a623625809aabc63e9fa88eb1507d0cd2ab778cefba52b208118',
        },
        {
            'crates/antecedent/src/analysis/sensitivity_source.rs':
                '08aaacc1e55cd637f64055d2c1c0e5af711fe08184e0ba810e1cdc7d7ba92b58',
            'crates/antecedent/src/analysis/joint_sensitivity.rs':
                '9a15aa44ef861c7953c5137cbbdcf0aef5daf5c0267b4c12cf18c76fa42e9c62',
        },
    ),
    _review(
        'crates/antecedent/src/bootstrap_retention.rs',
        'Uses the shared admitted storage path for retained bootstrap draws and failure count.',
        '171b79b5e362ea3fa18c2d56f53310a529deb033a23b4f3c3529d1b2455ce528',
        {
            'antecedent::bootstrap_retention::RetainedBootstrap::spill':
                '93bec83efb069e4e5cdfb4365d9849a5ac1b42d808a8f7beba4f5aa17dc99c17',
            'antecedent::bootstrap_retention::SpilledBootstrap::reload':
                'edceec4b34d8fab2c28ecbccc2da9df643927422befa2e788e717fed5e96f8d5',
        },
        {
            'crates/antecedent/src/bootstrap_retention.rs':
                '44a98fa9b40106e58e95edf7d5f7f0cfcb640fb3cb473562fd6df1c82733ee29',
            'crates/antecedent/src/retained_refresh.rs':
                'f431fbc1b93001bd2440b55564c2c340c88565c176ecb016e4baa82f6d351b67',
            'crates/antecedent-state/src/disk_retention.rs':
                '9bb5f85715cfed267ce1f262aa3d41eefc26d58665784566f54ff0d3b3baf40a',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/joint_law_propagation.rs',
        'Reconstructs the claim only after independent numerical and identity verification of the retained artifact.',
        '43712b4ccf6ef56b9a86aed8ff34e21ca8f5e313868868e27ab6497e32f70061',
        {
            'antecedent::analysis::claim_from_artifact':
                '583311deb8c7f4e0e3f1b4b3b1001850f1ad2474eb464a1085edc9ec4b44922a',
        },
        {
            'crates/antecedent-io-core/src/joint_law_propagation_artifact.rs':
                '5e2ad73d49313f60dd7060409af94b1b0083871d24a553b2fe50c6b055bbc5dd',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/execute/compile_preference.rs',
        'Reads a selected retained response context with its existing program and data identity.',
        'b13335dffba202086e5d93e6c834f63d9c2d5702a3f35490fa1dbcfc3193b1df',
        {
            'antecedent::analysis::preference_decision::CompiledPreferenceDecision::response_context':
                'f783226132dea97a0884bb92db3714d19a024fc629b7824092a4d7fa78a99186',
        },
        {
            'crates/antecedent/src/analysis/execute/compile_preference/bind.rs':
                '119642e3c17987f921191a43708ad52363683953d0a0c7bef5c6c70610266ffd',
        },
    ),
    _review(
        'crates/antecedent/src/analysis/execute/compile_preference/evidence.rs',
        'Binds content identity and composes existing row indices while copying the requested rows.',
        '6644111f2508a9d935b5f419e51603d3ec12146fad176b6cdc8ed0052a909bc9',
        {
            'antecedent::analysis::preference_decision::RowProvenance::of_table':
                '8d45320332f1356a506079d0c4bbe5fc003936b89c7d688972b68bee72a502a8',
            'antecedent::analysis::preference_decision::RowProvenance::select_rows':
                'a0b35bd4f75a4fbefcec37d34a8ed55a906e4f1f454f638fc139631ccf84a09e',
        },
        {
            'crates/antecedent/src/analysis/execute/compile_preference/evidence.rs':
                '2d4ba8e46ba8eb1cfa32301494f92c4f345327099e4a978a456d70f6279a880e',
        },
    ),
)

_BY_SIGNATURE = {signature: review for review in _REVIEWS for signature in review.entries}


_CHAIN_DECISION_ROUTES = {
    'crates/antecedent/src/analysis/trial_ipw_transport_decision.rs': (
        'trial_ipw', 'TrialIpw', 'transport',
        '6e64939212553db41daf5eac788be951b065bc0aad53e6256877f6b70637e1a1',
    ),
    'crates/antecedent/src/analysis/trial_ipw_predictive_decision.rs': (
        'trial_ipw', 'TrialIpw', 'predictive',
        '6f1029e503b6ee6e85b9c1b6304b02057d50202501de5bfecb326620ab34dd81',
    ),
    'crates/antecedent/src/analysis/joint_transport_effect_decision.rs': (
        'joint_transport', 'JointTransport', 'effect',
        '6953143094fe21d4fc89977e90f8ad18a3a0f6c7994a8bdab8797c6385019d76',
    ),
    'crates/antecedent/src/analysis/joint_transport_predictive_decision.rs': (
        'joint_transport', 'JointTransport', 'predictive',
        '74c5ab08a21d081f0e02df4b64c47908cbd1e7172c7971e3f6e0d1e84e87ea6e',
    ),
}
_CHAIN_DECISION_DEPENDENCIES = {
    'crates/antecedent/src/analysis/propagation_chain.rs':
        '47bccbcf18401c80dc874b57a3ef4d9a80f0d089698b5f2b8ca2383192c36d1f',
    'crates/antecedent/src/analysis/propagation_chain_decision.rs':
        '5e7faabc66b6ae0182e928a95e313a2c69734a3da9fe2cfde7178c0eef0b0530',
    'crates/antecedent/src/analysis/program_handle.rs':
        '45075ca3dd705643c382a2419df6a40d1b6a468735a0ce982772dd7e813f0219',
}

_CHAIN_DECISION_PRODUCTS = {
    "execute": "Admits the exact decision route and publishes only its completed decision",
    "calibration_candidate": "Publishes only after the decision and its calibration coordinates are complete",
}
_CHAIN_DECISION_ARCHIVES = {
    "export": "Verifies the supplied result against a neutral refit before encoding its artifact",
    "consume": "Verifies the retained program, draws and decision by a neutral refit",
}


def _classify_chain_decision(root, fn, source: str) -> dict | None:
    entry = _CHAIN_DECISION_ROUTES.get(source)
    if entry is None:
        return None
    family, owner_family, variant, expected = entry
    module = f"antecedent::analysis::{family}_{variant}_decision"
    owner = f"{module}::Compiled{owner_family}{variant.title()}Decision"
    if fn.audit_key == f"{module}::consume_{family}_{variant}_decision":
        witness = _CHAIN_DECISION_ARCHIVES["consume"]
        disposition = "consumer"
    elif fn.audit_key == f"{owner}::{fn.name}" and fn.name in _CHAIN_DECISION_PRODUCTS:
        witness = _CHAIN_DECISION_PRODUCTS[fn.name]
        disposition = "computed"
    elif fn.audit_key == f"{owner}::export":
        witness = _CHAIN_DECISION_ARCHIVES["export"]
        disposition = "consumer"
    else:
        return None
    # The enclosing routes share the private chain admission/replay helper.
    # Check both sides of that boundary and the public publication helper.
    try:
        if _digest((root / source).read_bytes()) != expected or any(
            _digest((root / dependency).read_bytes()) != digest
            for dependency, digest in _CHAIN_DECISION_DEPENDENCIES.items()
        ):
            return None
    except OSError:
        return None
    return dict(disposition=disposition, source=source, witness=witness)


def classify_shared_reader(root, fn, definition, body: str) -> dict | None:
    """Explain a compiler-resolved reader without crediting a live publisher."""
    review = _BY_SIGNATURE.get(fn.audit_key)
    if review is None:
        return _classify_chain_decision(root, fn, definition.source) if body else None
    source, expected_item, expected_bindings = review.entries[fn.audit_key]
    if definition.source != source or not body:
        return None
    try:
        if _digest(definition.text(root).encode()) != expected_item:
            return None
        if _bindings((root / source).read_text(encoding="utf-8")) != expected_bindings:
            return None
        if any(_digest((root / dep).read_bytes()) != digest
               for dep, digest in review.dependencies.items()):
            return None
    except (OSError, ValueError):
        return None
    return dict(disposition=review.disposition, source=source, witness=review.witness)
