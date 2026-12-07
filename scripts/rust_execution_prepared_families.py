"""Verify concrete batch, preflight, and prepared-handle boundaries."""

from __future__ import annotations

import re
from hashlib import sha256

from _rust_source import lex

_ANALYSIS = "crates/antecedent/src/analysis/"
_BAYESIAN_ROW = "bayesian_posterior_row.rs"
_POLICY = "observational_policy.rs"
_POSTERIOR_ROW_IO = "../../../antecedent-io/src/bayesian_posterior_row_artifact.rs"
_POSTERIOR_ROW_ESTIMATOR = "../../../antecedent-estimate/src/dose_grid_posterior.rs"
_LEARNED_TRIAL = "learned_trial.rs"
_TRIAL_ESTIMATOR = "../../../antecedent-estimate/src/learned_trial.rs"
_TRANSPORT_IDENTIFIER = "../../../antecedent-identify/src/transport.rs"
_LEARNED_CONTINUOUS = "learned_continuous.rs"
_ADMG_CONDITIONAL = "admg_conditional_transport.rs"
_CONTINUOUS_ESTIMATOR = "../../../antecedent-estimate/src/learned_continuous.rs"
_CONDITIONAL_ESTIMATOR = "../../../antecedent-estimate/src/admg_conditional_transport.rs"
_EXACT_ESTIMATOR = "../../../antecedent-estimate/src/transport_exact.rs"
_TRANSPORT_ESTIMATOR = "../../../antecedent-estimate/src/transport.rs"
_CONDITIONAL_IO = "../../../antecedent-io/src/admg_conditional_transport_artifact.rs"
_CONDITIONAL_IDENTIFIER = "../../../antecedent-identify/src/sid/conditional.rs"
_CONDITIONAL_WITNESS = "../../../antecedent-identify/src/sid/conditional_witness.rs"
_TRANSPORT_COMMON = "transport_common.rs"
_EXECUTION = "crates/antecedent/src/execution.rs"

# Source, concrete compiler impl owner, and entry point all select the
# disposition. Complete body digests ensure added execution or alternate
# success reopens the review.
_REVIEWED = {
    (_LEARNED_CONTINUOUS, "StudyBuilder", "learned_continuous_transport"): (
        "c5d8d213433db67dcb6952aeb4e3cefa648169fa909d7a84a019dbea56c31ec8", "prepared",
        "Checks the trial query, coordinate names, structural certificate and data contract before deferring estimation",
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "refresh"): (
        "1ecc4e0b62ca983d8314af868b1faa69e60e6f794b9590f76ee9cd2d4d21c376", "prepared",
        "Checks compatible replacement rows and retains the existing certificate, options and seed",
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "with_seed"): (
        "b0ed33d3e217cc3b3ef98f34b851a89f5a1230c901eaf119a7daa24d2a443810", "prepared",
        "Checks execution workspace and retains the same source and certificate under the requested seed",
    ),
    (_ADMG_CONDITIONAL, "StudyBuilder", "admg_conditional_transport"): (
        "e748815e06c28046a0e443c277cac829b87e25bf80a4743d3889d5f4d2758091", "prepared",
        "Rechecks the bound conditional derivation and compiles one deferred plan per requested assignment",
    ),
    (_ADMG_CONDITIONAL, "PreparedAdmgConditionalTransport", "refresh"): (
        "b32f54b3075f03c497b64cb76e21ba3e7101fd8b2fe2ade02181f798d5a2680d", "prepared",
        "Recompiles the existing conditional requests with replacement laws while retaining the proof and catalog",
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_transport_artifact"): (
        "a4edd054bb68c0cb93c1c24844dcef6cde91d7e6ad00a76b94acb1ebaefb0f43", "consumer",
        "Checks and replays the conditional decision, bound laws and every point before returning fresh distributions",
    ),
    (_ADMG_CONDITIONAL, "", "export_admg_conditional_obstruction"): (
        "aa0c933f9d6016dc341bfc2099f7f5154c32845d63eaa5a9072d3147f2184e26", "consumer",
        "Rechecks the supplied witness and proof against the graph before binding them into a versioned artifact",
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_obstruction_artifact"): (
        "6e24d5497d9068ef713c81c942568c9368728d507ba133205cd185bd7515d3e9", "consumer",
        "Checks artifact version, bounds and premises, and re-verifies the reduced proof and witness before returning it",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "bind_snapshot"): (
        "82569154fa0f11762749d5d11ddb7fbc2f9d51d5a331a84a9f1d25ea5214f37d", "prepared",
        "Clones the retained trial handle and binds replacement rows only after schema and sampling validation",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "reconfigure"): (
        "1d574a5152991bc30e88cdebc1ba5d31d2ea78b85e57ce3db89b8a0cb45393dd", "prepared",
        "Reidentifies the declared trial target and checks options against the same retained rows",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"): (
        "7c1c6dc0e41981cb4702a6efacec1bba45782df18555b82807443f10e88ecf63", "prepared",
        "Checks existing feature and sampling contracts before replacing the retained input",
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "with_seed"): (
        "343b9114e361f58d39629801fa7b17328bd50e9fbe5ac6e45d91f69e02f4b59b", "prepared",
        "Checks the caller workspace and branches with the requested seed and retained rows",
    ),
    (_LEARNED_TRIAL, "StudyBuilder", "learned_trial_transport"): (
        "638c27aecddaeece73287d5717f8c571641257ab056d552c45e088467db2e613", "prepared",
        "Checks the trial query, structural certificate, inputs and options before retaining the prepared handle",
    ),
    (_BAYESIAN_ROW, "BayesianPosteriorRow", "export_with_context"): (
        "0e76c3c7b1db2fa67c9ca8c650c7b10364e10397685429134912689e149042ff", "consumer",
        "Encodes the retained unsupported posterior artifact under the caller's cancellation and resource policy",
    ),
    (_BAYESIAN_ROW, "PreparedStudy<PosteriorRowPreparedState>", "retarget"): (
        "c190463c1339bbfe2cad2d7380e9b89f92e564cdfb5a4484396b2d18d9adc11d", "prepared",
        "Validates new evaluation coordinates and retains the existing data, prior and posterior basis for deferred evaluation",
    ),
    (_BAYESIAN_ROW, "Study", "prepare_posterior_row"): (
        "de100d0d32c1d63b7eaf644c9c5e082e8442cdf0e0731d704592133fa6c8c8c4", "prepared",
        "Validates and retains the frozen randomized-dose request and its identities for deferred posterior evaluation",
    ),
    (_POLICY, "", "compile_observational_policy"): (
        "3a18b20db0056c23dbe31610c4643b0e164474f94dc06ac11fba800472c3a531", "prepared",
        "Checks and lowers the declared policy request, graph when present and fold schedule without fitting",
    ),
    (_POLICY, "", "compile_policy_subsampling"): (
        "6c1e9b9be4dbc6be10680ee968602fa941e42ba24b040bb5986e967b8d4f699e", "prepared",
        "Checks and retains the graph-bound subsampling schedule before drawing rows or fitting",
    ),
    ('batch.rs', 'BatchStudy', 'new'): (
        "433cb07c09121b548f764fd8197b935b6e732b57c333c30083f0dc882b7ccba1", "prepared",
        "Binds the supplied table and explicit DAG as a batch declaration",
    ),
    ('batch.rs', 'BatchStudy', 'prepare'): (
        "928026fa2e749fa3b92182b21fbd3e371b6f5d0e61187c2179634d1665806e7f", "prepared",
        "Prepares each declared average-effect query and retains any shared fold design",
    ),
    ('batch.rs', 'BatchStudy', 'prepare_cells'): (
        "eb3ae64849e71d37a84fd4ff8f9a7100e23da73de16e3c8c8a3301c6f2738cec", "prepared",
        "Prepares each declared discrete response cell and its shared design",
    ),
    ('batch.rs', 'BatchStudy', 'prepare_cells_deferred'): (
        "3393e5f23596b13d0d65147ba2f2df1032546806f1b51c78c4c2eedbf7a4ca09", "prepared",
        "Retains the identified response-cell programs for deferred numerical work",
    ),
    ('batch.rs', 'BatchStudy', 'prepare_deferred'): (
        "10f23993845638a78abf3bf4e7f0b0ed13e39ac1bbd7648ba1a69ff6242af956", "prepared",
        "Retains the identified effect programs for deferred numerical work",
    ),
    ('batch.rs', 'BatchStudy', 'tiered'): (
        "ba6cc13a5091017b615eddf0fa38eee73e67259e82e593b23ec483516ebab8a4", "prepared",
        "Binds the supplied table and tiered graph background as a batch declaration",
    ),
    ('prepared/joint_response.rs', 'JointResponseResult', 'export'): (
        "04dcf7708b45d3af35a1e252be1720d52a9d9d1bee292bc28a36106a2491e741", "consumer",
        "Encodes the retained joint response program and its existing evaluation",
    ),
    ('prepared/joint_response.rs', 'JointResponseResult', 'joint_law'): (
        "c81295d2e6312368fe75e990f67573804ee716f2c747ab4f8c782285c27b77ef", "consumer",
        "Binds the retained posterior draw law to its target and identification",
    ),
    ('prepared/joint_response.rs', 'JointResponseResult', 'numerical_joint_law'): (
        "6de1a390ec3f57f91c134c573641269997989e71d8d1e7996823b829a8e7084e", "consumer",
        "Transposes complete retained draws into a jointly aligned posterior artifact without refitting",
    ),
    ('preflight.rs', "PreflightInput<'a>", 'binary_effect'): (
        "3e71053b057a37a980f666e81f7ba338af5423304fae09a126a7eea36a03fc2d", "prepared",
        "Declares the binary treatment and outcome roles for subsequent design diagnosis",
    ),
    ('preflight.rs', "PreflightInput<'a>", 'joint_cell'): (
        "92120f61d5d7a418e5a6cefe28c102222379aea9676aa41cf46eded1bec0270e", "prepared",
        "Declares the joint treatment cell and its input roles for subsequent design diagnosis",
    ),
    ('preflight.rs', 'PreparedBatch', 'diagnose'): (
        "1a7a0b221aefadd906ddacb761911fa16856086f4220a96f2b940b4f75189ba0", "forwarded",
        "Collects each checked member diagnostic and reports whether the retained covariate design is shared",
    ),
    ('preflight.rs', 'PreparedBatch', 'diagnose_fit'): (
        "a3be8b30cda7f3e53bcb625f42a86f382d8fd86790d14351e900fb31847aee56", "forwarded",
        "Returns the checked fit diagnostic of every retained member",
    ),
    ('preflight.rs', 'PreparedBatch', 'plan_rank_drop'): (
        "ae9945a770901aa04556bc696fff5da564ea9d98c79a0af517c5e0e873ebc75c", "forwarded",
        "Returns each member's rank-drop plan under the same policy and context",
    ),
    ('batch.rs', 'PreparedBatch', 'execute_retained'): (
        "903dfaac7a55d53d883f48e65ba485353daeec9abb94d3871b33e1e4562edc2f", "computed",
        "Executes each retained member and returns its exact result atomically with the completed batch",
    ),
    ('batch.rs', 'PreparedBatch', 'rebind_data'): (
        "906f970f40a539af7ee8dcb9435147515b69515b67c547512bee0ed4c3a9670e", "prepared",
        "Binds the replacement table after reapplying the retained screen and preparing compatible member plans",
    ),
    ('batch.rs', 'PreparedBatch', 'reconfigure_execution'): (
        "979700ec1e7da7a389a57c074eaf5436fc5f198d64355f0677fe0dca62b0336c", "prepared",
        "Rebinds on changed execution ownership or requotes the retained members in the caller's context",
    ),
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'consume_current'): (
        "fa7311ed2ab452291899b2078495d17a0ff3f4ec5e5375976e163e9055584038", "consumer",
        "Verifies the archived joint response against the live identification and exact retained program identity",
    ),
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'retarget'): (
        "c1bef23d570e5ebd8b5ff85360012603cbfe9a16f7c15e3c63c5c10c91089255", "prepared",
        "Lowers replacement worlds and obligations over the same prepared response source",
    ),
    ('prepared/period_refresh_entry.rs', 'PreparedStudy', 'apply_period_refresh'): (
        "4a18e4574f1354d7849e6c82f8989852f006da21852e4d19573c83b1302a5bcb", "forwarded",
        "Projects the checked temporal column and applies the retained refresh operation with the declared window",
    ),
    ('prepared/joint_response.rs', 'PreparedStudy', 'compile_joint_response'): (
        "d95b78e476c0536f416b902db25394f0ed1eaec6c680e025f358a638c0a93c7f", "prepared",
        "Retains the checked response design, identification and world projections for later evaluation",
    ),
    ('preflight.rs', 'PreparedStudy', 'diagnose'): (
        "9c383e4b07fcc58763091b21ab53c4c7e3eb1e1cb183873813e4954620ea3b27", "forwarded",
        "Diagnoses the declared design bound to this prepared study",
    ),
    ('preflight.rs', 'PreparedStudy', 'diagnose_fit'): (
        "e453c0f3e662c13c5be9b2751ca6e0389c3247faa7ec876b4c4789792e635700", "forwarded",
        "Computes fit diagnostics for the declared design bound to this study",
    ),
    ('prepared/prepare.rs', 'PreparedStudy', 'materialize'): (
        "60e20569625934e454726ef2ac2d6b237fe22aaf36a50c1b2a78314d64577935", "prepared",
        "Materializes the same prepared execution and its declared frozen scores",
    ),
    ('preflight.rs', 'PreparedStudy', 'plan_rank_drop'): (
        "34d9824406f689585aef61b45e728c41018fa1d90419b79ab865e6faf1d5c94e", "forwarded",
        "Plans a restricted design for the study and caller's priority policy",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_data'): (
        "7a8db0a72c716ac8b3fbfc1928fd9a9c0402f4f9c33ac8b5fbfa0c7ce192a4f6", "prepared",
        "Checks replacement row schema and rebinds the retained plan and shared design",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_multi_env'): (
        "e736e011d13100bce68dad881440f2fce47629abac5c7639f064701224a49713", "prepared",
        "Checks replacement environment identities before rebinding the retained plan",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_panel'): (
        "12b9c6aa9b147143ba3b32b64b8b3f10312b684c9ee8d8c121658912c7da9b6a", "prepared",
        "Checks compatible panel data before rebinding the retained plan",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_series'): (
        "8c25b6853ed18641db625bbc7c8cba17c5736d7a395fea9138bb281c12e2d2ac", "prepared",
        "Checks compatible series data and preserves its modality when rebinding the plan",
    ),
    ('prepared/lifecycle.rs', 'PreparedStudy', 'reconfigure_execution'): (
        "7ddd912bd9fa1e7901cf0b4e29ee899554c9df912fa3b547c7157ecbd8d13924", "prepared",
        "Reprepares deferred state under the caller's context with the retained plan",
    ),
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'reload_retained_refresh'): (
        "c93e7cfd2d29ca534fba316f93fad6345664a39daeb0a0cd4f8ca3f862f517c1", "consumer",
        "Checks retained refresh family and handle binding before consuming the spill",
    ),
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'spill_retained_refresh'): (
        "3c64faaec17d8da7a4d3bfe89778be9258a5122ab560d08a2657e75f07b58105", "consumer",
        "Checks retained refresh family and handle binding before storing the retained state",
    ),
    ('prepared/period_refresh_entry.rs', 'PreparedStudy', 'start_period_refresh'): (
        "df2afbef2f1ced5463b24d4680508af91c7ac14c47e0c2bb7a2ed3d9a6714000", "forwarded",
        "Projects the checked temporal column into the period refresh constructor",
    ),
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'temporal_treatment_score_owned_with_context'): (
        "4aa11b5e19363781fbae56c00004222a075c799e0ed5b0040afb528cb994994a", "forwarded",
        "Fits the declared treatment model on independent panel subjects and their identified adjustment lags",
    ),
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'treatment_score_posterior'): (
        "cadc47ed25d381a513737d3b85cd5ec5a940cdc0ad3f1eb333a8c584534ee396", "forwarded",
        "Delegates fitted treatment-score generation on declared data and covariate rows",
    ),
    ('batch.rs', 'SharedBatchDesign', 'compile'): (
        "ac789e92aab0322b2201fffa4d338d0135c9e6172753a7e7243c91cb7c29a4d6", "prepared",
        "Builds a seeded fold assignment and common covariate view without fitting a query",
    ),
    ('prepared/prepare.rs', 'Study', 'prepare'): (
        "d8d938934234849f112ce714d885f105dd2a7fea22114b317988dbd17196675f", "prepared",
        "Checks declared capabilities and retains an identified plan and any materialized scores within its preparation budget",
    ),
    ('prepared/prepare.rs', 'Study', 'prepare_deferred'): (
        "82291c7b2d82355f1e999363e1f7df9c4eb95d4cd0d30884fb7961d032ded03d", "prepared",
        "Retains an identified plan within its preparation budget and defers score execution",
    ),
    ('prepared/identification_view/admitted_materialization.rs', "PreparedIdentificationView<'_>", 'materialize_admitted'): (
        "37d39c2ee20d35845e1320a749284446ed8a9bd49f04fcab539e3dc59adeafd6", "consumer",
        "Serializes the retained identification and query wire under caller resource limits",
    ),
    ('prepared/identification_view.rs', "PreparedIdentificationView<'a>", 'materialize_with_context'): (
        "170e46f1b5f02c0a8fa33d34a875c77a1eca06a352d678026bd7d2119cbb0a40", "consumer",
        "Materializes the retained identification view under the caller's resource and cancellation context",
    ),
    ('preflight.rs', '', 'fit_diagnostics_design'): (
        "21c513fe87dd25fb1694e00e362ebae1db545d32af80070f56de5728e64323c2", "computed",
        "Runs bounded nuisance diagnostics on the design without returning a causal estimate",
    ),
    ('preflight.rs', '', 'plan_rank_drop'): (
        "1fa7362a7204f4e5b33947041f388f444767237c22e3b62ad14d806225cba1b9", "prepared",
        "Checks protected design columns and returns the explicitly declared rank-drop proposal",
    ),
    ('preflight.rs', '', 'preflight_design'): (
        "f11629083b33b72cea1a1056b4eceacf2402395b7c257d949fd3355d807bb960", "computed",
        "Checks design support, duplicate columns and rank without fitting a causal estimate",
    ),
    ('batch_retarget.rs', '', 'max_t_critical_value'): (
        "8c1d0b524e6daa472500c739292fc4bd7365cadd02f3fab211c4a6f068b244ad", "forwarded",
        "Delegates the numerical critical value from supplied correlation and randomization inputs",
    ),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume'): (
        "22d7e3754d2e82e84b25a24043a54bc89bd5d44159162e5b879ed17060eef759", "consumer",
        "Returns the result of checked historical consumption without the archived labels",
    ),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'): (
        "386d9f752675165dfbcc12372f4a0d72deef99ec32fb071ef10de9b02bb216e1", "consumer",
        "Replays the archived point against the checked proof and validates retained inputs, identities and report geometry",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_execution'): (
        "cf58adbc5c804fa75a0429942affb6773f9821862e9cc8ca2e875832dce5c728", "prepared",
        "Requotes retained raw inputs under the caller's resources and replacement seed without fitting them",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_snapshot'): (
        "9fdd99b7d9f33c37b86b642baf24b77b64cbd9fbda474c29b2a2438ab6136274", "prepared",
        "Checks the replacement snapshot's declaration and binds compatible raw evidence without fitting it",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'rebind_assignment'): (
        "51ecec316a0553bc402789cdde92df2153fa538670cacf8717943e51739ee7c5", "prepared",
        "Rebuilds the target binding over the same retained providers and preserves historical-only restrictions",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replace_snapshot'): (
        "45dc3ecb1e98f33a097b002dc9cd223e147ddd46070d8194682c5f24a0e60f5a", "prepared",
        "Replaces the handle only after compatible provider preparation succeeds and retains no executed result",
    ),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'requote_execution'): (
        "f17229c4c3a508356779f844e400eed56c501d58f03fce4f88f4ed5626e9ecae", "prepared",
        "Rechecks declared resources and returns the retained fitted handle without evaluation",
    ),
    ('statistical.rs', 'StudyBuilder', 'statistical_transport'): (
        "4c95c685905d6a65aed3a8b0417fd5e073508aa4879e65a9e98ddc2bd33e7e02", "prepared",
        "Verifies the classical transport proof and prepares the declared empirical or supplied providers",
    ),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'bind_snapshot'): (
        "c3eed279300f095c9317ae012b4bb6cf43cbd2c5e776d4520cda046ea41a3268", "prepared",
        "Checks raw input shape and remaps the verified provider catalog without fitting",
    ),
    ('statistical.rs', 'DeferredStatisticalTransport', 'compile'): (
        "c330f37820019414287f65f01fb19167f45a5d3428ec0a7db9937253e6dffc41", "prepared",
        "Verifies and retains canonical declared raw evidence and its program identity",
    ),
    ('statistical.rs', 'DeferredStatisticalTransport', 'materialize'): (
        "4e4784db6c7908d9ffa4bd87e3d733a23e77f66944ad6f0e55100016650af1c7", "prepared",
        "Materializes retained provider laws under the caller's budget and preserves their exact admission ownership",
    ),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'rebind'): (
        "3786b8e2fc9bc621b346cd655fdbe717194099e118db6dcbd212490d0ef50167", "prepared",
        "Checks target and provider options and reuses the immutable cache only with unchanged point options",
    ),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'with_seed'): (
        "f83d99ad9444d9c063cab4eb28876b38dfb7d5bd586ab7b4070e32a88afa9fed", "prepared",
        "Recompiles retained declarations on the chosen seed and preserves the cache only for that same seed",
    ),
    ('execution.rs', 'FixedBudget', 'apply'): (
        "71f2e31852004ee57b2d48c55134aa57f4fcfb6276bac0c47376e37ff89610bb", "prepared",
        "Binds the caller's execution context to this shared resource budget",
    ),
    ('execution.rs', '', 'observe'): (
        "37c87cf55c6ecc8d4fcc44f7942aae25cae8d2d330174a9c0efb01013e8739d8", "forwarded",
        "Observes the caller's execution attempt and preserves its exact success or refusal",
    ),
    ('execution.rs', '', 'retain'): (
        "411d58a946c90ad33f5e2be78ec73e3ce91e80d94d5bc76e9da31ed010259fe7", "prepared",
        "Acquires and retains the caller-requested byte admission until the handle is dropped",
    ),
    ('execution.rs', '', 'retain_bounded'): (
        "bbedde4094497a7710eb548a8cac9449d823a4f186e6f4ccf106afabe922d2e3", "prepared",
        "Retains bytes under the same admission policy with the caller's bounded wait",
    ),
    ('execution.rs', '', 'retain_product'): (
        "a625d042bddd6daaa8e7c0c17f88c1beb6805f777b56f48245a10847862576e6", "prepared",
        "Retains memory only after the execution context checks the requested byte product",
    ),
    ('execution.rs', '', 'run_admitted'): (
        "984c14f114c5e2d9950fcf2773de75e3a02ae3ca4bd468f8a6eff1aaf53828f4", "forwarded",
        "Returns the caller's exact value from its closure under the supplied numerical admission context",
    ),
    ('execution.rs', '', 'run_admitted_recording_refusal'): (
        "58217d0aa4ba6baca876742a3c9c23502fff500b2f66a2ba7b87e28da5ca5eb9", "forwarded",
        "Returns the caller's exact value and the first typed kernel admission refusal observed by the supplied context",
    ),
}


def _checked_body(definition, root) -> str:
    measured = lex(definition.text(root))
    syntax = measured.kept_skeleton
    start, end = syntax.find("{"), syntax.rfind("}")
    if not 0 <= start < end or syntax[end + 1:].strip():
        return ""
    return measured.kept[start + 1:end]


def classify_prepared_families(root, fn, definition, body: str) -> dict | None:
    relative = (
        "execution.rs" if definition.source == _EXECUTION
        else definition.source.removeprefix(_ANALYSIS)
    )
    if relative == definition.source or not body:
        return None
    owner = re.sub(r"(?:\w+::)+", "", fn.impl_owner or "")
    reviewed = _REVIEWED.get((relative, owner, fn.name))
    if not reviewed:
        return None
    expected, disposition, witness = reviewed
    try:
        if sha256(_checked_body(definition, root).encode()).hexdigest() != expected:
            return None
        if not _helpers_checked(root, relative, owner, fn.name):
            return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition=disposition, witness=witness)


def _helper_body(root, source: str, owner: str, name: str) -> str:
    from rust_execution_audit import _top_level_semicolons
    from rust_execution_joint_panel import _free_item, _typed_item
    from test_evidence import rust_items

    path = _ANALYSIS + source
    if "<'" not in owner:
        return _typed_item(root, path, name, owner) if owner else _free_item(root, path, name)

    # Inherent impls with a declared lifetime need a concrete owner match too.
    masked, items = rust_items(root / path)
    code = masked.skeleton
    enclosing = re.compile(r"\bimpl<'a>\s+" + re.escape(owner) + r"\s*\{")
    matching = [
        code[item.body[0] + 1:item.body[1] - 1]
        for item in items if item.kind == "fn" and item.name == name
        for impl in enclosing.finditer(code[:item.start])
        if _top_level_semicolons(code[:impl.start()]) is not None
        and _top_level_semicolons(code[impl.end():item.start]) is not None
    ]
    return matching[0] if len(matching) == 1 else ""


_BATCH = "batch.rs"
_PREPARE = "prepared/prepare.rs"
_LIFECYCLE = "prepared/lifecycle.rs"
_RESPONSE = "prepared/joint_response.rs"
_REFRESH = "prepared/retained_refresh_entry.rs"
_PERIOD = "prepared/period_refresh_entry.rs"
_VIEW = "prepared/identification_view.rs"
_TRACE = "../support/trace.rs"

# Recheck the private delegates that decide preparation, resource ownership,
# archived-state binding, and access to retained numerical work.
_HELPERS = {
    (_LEARNED_CONTINUOUS, "StudyBuilder", "learned_continuous_transport"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_CONTINUOUS_ESTIMATOR, "", "validate_learned_continuous"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_query"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"),
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "refresh"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_CONTINUOUS_ESTIMATOR, "", "validate_learned_continuous"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"),
    ),
    (_LEARNED_CONTINUOUS, "PreparedLearnedContinuous", "with_seed"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"),
        (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"),
        (_TRIAL_ESTIMATOR, "", "cancelled"),
    ),
    (_ADMG_CONDITIONAL, "StudyBuilder", "admg_conditional_transport"): (
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "recheck"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_ADMG_CONDITIONAL, "", "compile"),
        (_TRANSPORT_COMMON, "", "compile_plans"),
        (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"),
        (_CONDITIONAL_ESTIMATOR, "", "split_request"),
        (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"),
        (_EXACT_ESTIMATOR, "", "prepare_exact_transport"),
    ),
    (_ADMG_CONDITIONAL, "PreparedAdmgConditionalTransport", "refresh"): (
        (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"),
        (_ADMG_CONDITIONAL, "", "compile"),
        (_TRANSPORT_COMMON, "", "compile_plans"),
        (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"),
        (_CONDITIONAL_ESTIMATOR, "", "split_request"),
        (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"),
        (_EXACT_ESTIMATOR, "", "prepare_exact_transport"),
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_transport_artifact"): (
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "consume_with_limits"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "decode"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "validate_shape"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "check_limits"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_premises_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_evidence_digest"),
        (_CONDITIONAL_IO, "", "data_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalPointWire", "replays"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "bind_catalog"),
        (_CONDITIONAL_IDENTIFIER, "", "decide_admg_conditional_transport"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"),
        (_CONDITIONAL_ESTIMATOR, "", "split_request"),
        (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"),
        (_EXACT_ESTIMATOR, "", "prepare_exact_transport"),
        (_CONDITIONAL_ESTIMATOR, "AdmgConditionalExactPlan", "evaluate"),
        (_CONDITIONAL_ESTIMATOR, "", "condition"),
    ),
    (_ADMG_CONDITIONAL, "", "export_admg_conditional_obstruction"): (
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "checked"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "export"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "expected_premises_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "validate_shape"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "recheck"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalObstructionCandidate", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness_within"),
    ),
    (_ADMG_CONDITIONAL, "", "consume_admg_conditional_obstruction_artifact"): (
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume_within"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "decode"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "check_bounds"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "expected_premises_digest"),
        (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "validate_shape"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "ConditionalObstructionCandidate", "from_record_checked"),
        (_CONDITIONAL_IDENTIFIER, "", "check_reduction"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness"),
        (_CONDITIONAL_WITNESS, "", "verify_conditional_witness_within"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "bind_snapshot"): (
        (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "reconfigure"): (
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_query"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"),
        (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"),
        (_TRIAL_ESTIMATOR, "", "cancelled"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"): (
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
    ),
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "with_seed"): (
        (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"),
        (_TRIAL_ESTIMATOR, "", "cancelled"),
    ),
    (_LEARNED_TRIAL, "StudyBuilder", "learned_trial_transport"): (
        (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"),
        (_TRIAL_ESTIMATOR, "", "strata"),
        (_TRIAL_ESTIMATOR, "", "validate_trial_query"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"),
        (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"),
    ),
    (_BAYESIAN_ROW, "BayesianPosteriorRow", "export_with_context"): (
        (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export_with_context"),
        (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export"),
    ),
    (_BAYESIAN_ROW, "PreparedStudy<PosteriorRowPreparedState>", "retarget"): (
        (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "retarget"),
        (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "retarget"),
        (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "request"),
        (_POSTERIOR_ROW_IO, "", "checked_dose_request"),
        (_POSTERIOR_ROW_IO, "", "dose_functional"),
        (_POSTERIOR_ROW_IO, "", "retain_dose_request"),
        (_POSTERIOR_ROW_ESTIMATOR, "", "validate"),
    ),
    (_BAYESIAN_ROW, "Study", "prepare_posterior_row"): (
        (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "compile"),
        (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "compile"),
        (_POSTERIOR_ROW_IO, "", "checked_dose_request"),
        (_POSTERIOR_ROW_IO, "", "dose_functional"),
        (_POSTERIOR_ROW_IO, "", "retain_dose_request"),
        (_POSTERIOR_ROW_ESTIMATOR, "", "validate"),
    ),
    (_POLICY, "", "compile_observational_policy"): (
        (_POLICY, "", "compile_observational_policy_as"),
        (_POLICY, "ObservationalPolicyValue", "policy_declarations"),
        (_POLICY, "", "check_policy_graph"),
        (_POLICY, "", "policy_request_digest_as"),
    ),
    (_POLICY, "", "compile_policy_subsampling"): (
        (_POLICY, "", "compile_policy_subsampling_as"),
        (_POLICY, "", "policy_feature_indices"),
        (_POLICY, "PolicyRequestWire", "from_request"),
        (_POLICY, "", "compile_observational_policy_as"),
        (_POLICY, "ObservationalPolicyValue", "policy_declarations"),
        (_POLICY, "", "check_policy_graph"),
        (_POLICY, "", "policy_request_digest_as"),
    ),
    (_BATCH, "BatchStudy", "new"): ((_BATCH, "BatchStudy", "with_graph"),),
    (_BATCH, "BatchStudy", "tiered"): ((_BATCH, "BatchStudy", "with_graph"),),
    (_BATCH, "BatchStudy", "prepare"): ((_BATCH, "BatchStudy", "prepare_mode"),),
    (_BATCH, "BatchStudy", "prepare_deferred"): ((_BATCH, "BatchStudy", "prepare_mode"),),
    (_BATCH, "BatchStudy", "prepare_cells"): ((_BATCH, "BatchStudy", "prepare_cells_mode"),),
    (_BATCH, "BatchStudy", "prepare_cells_deferred"): ((_BATCH, "BatchStudy", "prepare_cells_mode"),),
    (_BATCH, "PreparedBatch", "execute_retained"): (
        (_TRACE, "DeferredPublications", "capture"),
        (_TRACE, "DeferredPublications", "publish"),
        (_TRACE, "PublicationScope", "take"),
        (_TRACE, "", "write_publication_line"),
        (_TRACE, "", "write_unique_publication"),
    ),
    (_BATCH, "PreparedBatch", "rebind_data"): ((_BATCH, "PreparedBatch", "branch_bound"),),
    (_BATCH, "PreparedBatch", "reconfigure_execution"): (
        (_BATCH, "PreparedBatch", "branch_bound"),
        (_LIFECYCLE, "PreparedStudy", "requote_batch_execution"),
    ),
    (_PREPARE, "Study", "prepare"): ((_PREPARE, "Study", "prepare_metered"),),
    (_PREPARE, "Study", "prepare_deferred"): ((_PREPARE, "Study", "prepare_metered"),),
    (_PREPARE, "PreparedStudy", "materialize"): ((_PREPARE, "PreparedStudy", "materialize_scored"),),
    (_LIFECYCLE, "PreparedStudy", "rebind_data"): (
        (_LIFECYCLE, "PreparedStudy", "rebind_input"),
        (_LIFECYCLE, "PreparedStudy", "rebind_batch_data"),
    ),
    (_LIFECYCLE, "PreparedStudy", "rebind_multi_env"): ((_LIFECYCLE, "PreparedStudy", "rebind_input"),),
    (_LIFECYCLE, "PreparedStudy", "rebind_panel"): ((_LIFECYCLE, "PreparedStudy", "rebind_input"),),
    (_LIFECYCLE, "PreparedStudy", "rebind_series"): ((_LIFECYCLE, "PreparedStudy", "rebind_input"),),
    (_LIFECYCLE, "PreparedStudy", "reconfigure_execution"): (
        (_PREPARE, "Study", "prepare_deferred_retaining"),
    ),
    (_RESPONSE, "PreparedStudy", "compile_joint_response"): ((_RESPONSE, "PreparedJointResponse", "lower"),),
    (_RESPONSE, "PreparedJointResponse", "retarget"): ((_RESPONSE, "PreparedJointResponse", "lower"),),
    (_RESPONSE, "PreparedJointResponse", "consume_current"): ((_RESPONSE, "PreparedJointResponse", "artifact_source"),),
    (_RESPONSE, "JointResponseResult", "joint_law"): ((_RESPONSE, "JointResponseResult", "scientific_source"),),
    (_RESPONSE, "JointResponseResult", "export"): ((_RESPONSE, "PreparedJointResponse", "artifact_source"),),
    (_REFRESH, "PreparedStudy", "reload_retained_refresh"): ((_REFRESH, "PreparedStudy", "check_handle"),),
    (_REFRESH, "PreparedStudy", "spill_retained_refresh"): ((_REFRESH, "PreparedStudy", "check_handle"),),
    (_PERIOD, "PreparedStudy", "start_period_refresh"): ((_PERIOD, "PreparedStudy", "period_values"),),
    (_PERIOD, "PreparedStudy", "apply_period_refresh"): ((_PERIOD, "PreparedStudy", "period_values"),),
    ("prepared/propensity_nuisance_entry.rs", "PreparedStudy", "treatment_score_posterior"): (
        ("prepared/propensity_nuisance_entry.rs", "PreparedStudy", "treatment_score_on"),
    ),
    (_VIEW, "PreparedIdentificationView<'a>", "materialize_with_context"): (
        (_VIEW, "PreparedIdentificationView<'a>", "materialize_inner"),
    ),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted')),
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_execution'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'defer_snapshot'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'rebind_assignment'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'),),
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replace_snapshot'): (('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replacement'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted')),
    ('statistical.rs', 'StudyBuilder', 'statistical_transport'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build'), ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted')),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'bind_snapshot'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical.rs', 'DeferredStatisticalTransport', 'compile'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical.rs', 'DeferredStatisticalTransport', 'materialize'): (('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'),),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'rebind'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
    ('statistical/deferred_retarget.rs', 'DeferredStatisticalTransport', 'with_seed'): (('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'),),
}

_HELPER_DIGESTS = {
    (_TRANSPORT_ESTIMATOR, "", "refuse_cancelled"):
        "0ef51064f963d0f2fb4348ed94affc0fe11cf4ff64c6f96279738ed7a60c8379",
    (_CONTINUOUS_ESTIMATOR, "", "validate_learned_continuous"):
        "5a905ac0e5c6975f97e5bf3d8e392a863794e0c9115103b9e6e81e16fea57d1f",
    (_CONTINUOUS_ESTIMATOR, "LearnedContinuousOptions", "trial_options"):
        "8e8b9ce5c896db4684b56122d36b7bdd37a8408cbf7dd5e7264d206a11416874",
    (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "recheck"):
        "40b6dc5be25fc64a9b80f93b56bf949b719e3c6cdd81cfc44c0fab0d3f8bf703",
    (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "from_record_checked"):
        "d0250096aac052e1f2fb582ed43341e4ff3841edb1e1f56d1e01990f0bd41692",
    (_CONDITIONAL_IDENTIFIER, "", "check_reduction"):
        "7c4c877d306e79dc9b0b7b8f30af40521234b57c96f40ebd000dc4f456e3322b",
    (_ADMG_CONDITIONAL, "", "compile"):
        "072342f143f6f4447cfba6ea0b6291f405d1e634252c1774fd58468c9e574b5e",
    (_TRANSPORT_COMMON, "", "compile_plans"):
        "758e40229be7b4b7ed49ace6e5d2bee856a64a59c669d0e36511cf3ef0abf3bd",
    (_CONDITIONAL_ESTIMATOR, "", "prepare_exact_admg_conditional_transport"):
        "970b304312eea0d96a17bde8c60c36d5898a9f3f61ed4e56bc85cb0bf4db258b",
    (_CONDITIONAL_ESTIMATOR, "", "split_request"):
        "fa9e33fa6113265a7aa64be18285e74059a2e11ebe8f01c79a62620885381649",
    (_CONDITIONAL_ESTIMATOR, "", "assemble_plan"):
        "e4f1b6b2b1e247629f659322068a094ff91aceb889325b12743be8f0fa9aad84",
    (_EXACT_ESTIMATOR, "", "prepare_exact_transport"):
        "cf6a6ec69714eee533cf17c51368cfa5149c8260538fb41eb160f01fb81a53b2",
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "consume_with_limits"):
        "7d3463e29d39d0bd4cf6c25c16352d2df6b44e82b916cc811b65b6ba3de5344f",
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "decode"):
        "ff75d60db67057c3eff59170a97511a96f083ddd1a37c94d14120e828e30472b",
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "validate_shape"):
        "62e9e91bab15789db15199460413c4f9bebe025cf5454242fa27cfb676a2abdc",
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "check_limits"):
        "1372d1c235fdb4d016c1f52a8bdc949b4776499ae7358918ab565f55489d8790",
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_premises_digest"):
        "770d2aa2bbce36c10850853220b62e0d085da4d8163197faac269ad698bb9afd",
    (_CONDITIONAL_IO, "AdmgConditionalArtifactWire", "expected_evidence_digest"):
        "afca90898f76271664065e8c96e7884dbfffa166c357338542eb1208366b9c43",
    (_CONDITIONAL_IO, "", "data_digest"):
        "9514a1a3d0dabea1d20565abf74e36e40e1d8745bfd03d195d64102bb664b5d4",
    (_CONDITIONAL_IO, "AdmgConditionalPointWire", "replays"):
        "8e3e26efc66ddeb66e2d5e7ea154f22499c187e860cfb803a3c19339607a62e4",
    (_CONDITIONAL_IDENTIFIER, "ConditionalTransportDerivation", "bind_catalog"):
        "081fa601bafef47089e539551255ecdfd1dc38b65b48cfcf4d63f45610e3bef6",
    (_CONDITIONAL_IDENTIFIER, "", "decide_admg_conditional_transport"):
        "18c818142f5b13f8eb28dbe9c3e8c24a59ba2fa6b16c30ebd463f74e3fa16d9f",
    (_CONDITIONAL_ESTIMATOR, "AdmgConditionalExactPlan", "evaluate"):
        "9f1791cbd1648ba221ffccb9907275c7d60867c2141cfcafddb7d6d2009db911",
    (_CONDITIONAL_ESTIMATOR, "", "condition"):
        "a34c77d51a78e7a6f53f48ae5df5a4a94feff1e45d3eedb2f97a6a50b733dff7",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "checked"):
        "0e59b5e9086f24b3432b9ae2bdfd8d00c11080ec1cdb601ff084e5749a092ef8",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "export"):
        "d2942162f0b7dd710f5e9f9cd2cba2eafbc647274716a6560040513d37986c27",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "expected_premises_digest"):
        "8e272bd32a6d333200ce6b324f0b2d0105be84662c4773dd2f4d8bb1b9153fa3",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "validate_shape"):
        "11fa910e5add73a9697cbc4cb733639fc818bb5d2da299f728eae0d528da01a3",
    (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "recheck"):
        "8e36ebcacbd1c6515f784b5b567df8ce28a952f0c6e7062ca59e282efef3f4f4",
    (_CONDITIONAL_IDENTIFIER, "ConditionalNonTransportabilityProof", "from_record_checked"):
        "bc2bf545908a037d35e8bc581073385145c47fb034022c015209c16f62d7eb58",
    (_CONDITIONAL_IDENTIFIER, "ConditionalObstructionCandidate", "from_record_checked"):
        "a3adc1b5b8a4e8f1526b3665103aaf01df22473c79a3025e754274c0a92efda7",
    (_CONDITIONAL_WITNESS, "", "verify_conditional_witness"):
        "b70bc47d8669cc721c815e8d4f30354b6fcf89bdc3e076a595c9570b5873bfe8",
    (_CONDITIONAL_WITNESS, "", "verify_conditional_witness_within"):
        "0459ee65127bc5241c007808011585d8f4186b6fd13ad6d0d4e509ab9f376d47",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume"):
        "c5ad774ac1bc76ee9f039f5aa0a8769dac4db63a5d739b1e03d1ef453fb8299b",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "consume_within"):
        "a09e6b93c549db2d1742f9f1b71b902f5cff044712a2a862a72020d8645e194f",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "decode"):
        "837b70b3ec46429563671dc5f87a20358b22069bbce3b5130760bfafc6808a61",
    (_CONDITIONAL_IO, "AdmgConditionalObstructionWire", "check_bounds"):
        "f4ef9809ad7fb37678e3a23ccf5642deba1f4a8e0ae1a6a66f332e1b1a0f85cd",
    (_LEARNED_TRIAL, "PreparedStudy<LearnedTrialState>", "replace_snapshot"):
        "b75dbd3d63baedca55309408553993ba08d2ced1d9ecedc2932501a049b81f83",
    (_TRIAL_ESTIMATOR, "", "validate_trial_aipw"):
        "b6064283bae73506b32d93912c3a833ca641c1b84f79c5ca7287cb6c51c90553",
    (_TRIAL_ESTIMATOR, "", "strata"):
        "571e15e17283511a2c4e0f7bfb6cc7332d53126a79519b64049f857d9590817c",
    (_TRIAL_ESTIMATOR, "", "validate_trial_query"):
        "9c9d422c4c530f96aada394b1ba0370d91a2048553937bcaaafb01c3f8fb2545",
    (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_with_context"):
        "af99609f80dc6ab3958cfc78240389e65093231afd9fa7895ec1d299d7469fdf",
    (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_in_context"):
        "98535ce98f502bdf6c1b992918a338c57538a385195ed211513ffd6226fa9902",
    (_TRANSPORT_IDENTIFIER, "TransportIdentifier", "identify_structural_within"):
        "f11908e73836933d22a67c93fb2bedc501f9e1a1820c919486ea5479c1f8f777",
    (_TRIAL_ESTIMATOR, "", "check_trial_aipw_resources"):
        "5122c885c9e90b09c23038b60f8ecab07d4041f9aa73e288b144c43b104f03f4",
    (_TRIAL_ESTIMATOR, "", "cancelled"):
        "b9486ded32ed507b3fd8b4f1aaf5eda2544c5a79c6e2cc185e9c12f8c496ea0a",
    (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "compile"):
        "c6db1ddd1d67f5331ae962c6cad7ae2b6ff4676da014e6eec64740ebff30ae53",
    (_POSTERIOR_ROW_IO, "CompiledPosteriorRow", "retarget"):
        "f210018da536b9bcca6686d8d466ca034c583057bac2c882fb530b94c6810044",
    (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export_with_context"):
        "ac10fcdc91921d9241c8a3465dba3cec9c9dea276cd77bd690f1878eb3ca7a3c",
    (_POSTERIOR_ROW_IO, "PosteriorRowArtifactWire", "export"):
        "d2942162f0b7dd710f5e9f9cd2cba2eafbc647274716a6560040513d37986c27",
    (_POSTERIOR_ROW_IO, "", "checked_dose_request"):
        "4269a7e1baf58202d08daae0e7587c1a9f1054c14e5d791f4097e65668944dda",
    (_POSTERIOR_ROW_IO, "", "dose_functional"):
        "695e2cb04d26173d212603cca3f6d328b0423f0fb1fc505d489710f80b17034a",
    (_POSTERIOR_ROW_IO, "", "retain_dose_request"):
        "57eccfeb75f9cf52cde0c9bcd2d9a3b73b996611018c73b89bd93bbdb0235b0b",
    (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "compile"):
        "5ba689ea46f0a0815e4e31ef9c2144c2b1b720aba205b14167930940c40d347a",
    (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "retarget"):
        "3096ecc199d28559a9cefe79d48c51aff01f62862aba91ee8bb88cae7d82c1b5",
    (_POSTERIOR_ROW_ESTIMATOR, "CompiledDoseGridPosterior", "request"):
        "8e6aef9f0da3f4d81d33949a09a1c983e7aed2482dca004bfcf2ed973dcafd10",
    (_POSTERIOR_ROW_ESTIMATOR, "", "validate"):
        "a9949f5cb0b522d7a1b2464ab1d367db9e3f418069cadb86b022a549b705f13c",
    (_POLICY, "", "compile_observational_policy_as"):
        "1ca115932a66cf564f5efb117fb4d22ea99278a47dd1c9b34e428365864e3af8",
    (_POLICY, "", "compile_policy_subsampling_as"):
        "fd6124378597c506cf5a82d2e7a265e3eeda2bf9b5c52d8714e91dc0b2ac1d4a",
    (_POLICY, "ObservationalPolicyValue", "policy_declarations"):
        "8190d58015cade6437ca91ecc2f4d42301a47c17f32222a46768852a15d4383e",
    (_POLICY, "", "check_policy_graph"):
        "700dc02ba2cb41bc496640b06f48eefeaaf143b9009476294e9e06cdbfb3ed21",
    (_POLICY, "", "policy_request_digest_as"):
        "f63642b95bd439e7fc442ef469b0e4eb5745e7da164990c3416351c89973a685",
    (_POLICY, "", "policy_feature_indices"):
        "79022fa223516bd706827c8afcd90c362644dad5b4adc4613e05f98335f4546b",
    (_POLICY, "PolicyRequestWire", "from_request"):
        "aaafd60b6788918cc3695d9ece377fe29c29e54efc532584417d873956a906c8",
    ('../support/trace.rs', '', 'write_publication_line'):
        "2d19ab528b3f66dd1952e138571f40c2fd0e00c8ad447452ef03961680e0aec2",
    ('../support/trace.rs', '', 'write_unique_publication'):
        "dc01182e4a85b7a203084dc84dbc8c50b6fba5317fe9bbbc60a0733ad8103db2",
    ('../support/trace.rs', 'PublicationScope', 'take'):
        "2106c49d7df492db2ae5c58220cf66e525e3acf6c0cafb4ef68263b10eab16c5",
    ('../support/trace.rs', 'DeferredPublications', 'capture'):
        "88f6d0adc72bd01bb634eea3566a0549d96db8f74ca2000247fd32cd16796583",
    ('../support/trace.rs', 'DeferredPublications', 'publish'):
        "08568d8b46f597e1f7c2e093d83f3a0efff36d280269b9d1c9ca2a36d385c220",
    ('batch.rs', 'BatchStudy', 'prepare_cells_mode'):
        "5b7fb8f7fcf487f06dc43c5729f111e147b4aa7205879148531f71d9d41bfb00",
    ('batch.rs', 'BatchStudy', 'prepare_mode'):
        "495cfec2bd4dee2264c51092f1457641881e95709add62eedbbd63459fa795c6",
    ('batch.rs', 'BatchStudy', 'with_graph'):
        "84d206f9664b83fe7997b2f0e1980f7d5326bfbcc34d7c26f67f7e5b97ecc08b",
    ('batch.rs', 'PreparedBatch', 'branch_bound'):
        "c35678b1d1cd9266a4d20f84a5a922cf7f204f8ea0e56fa6ec4582d4e0b8c635",
    ('prepared/identification_view.rs', "PreparedIdentificationView<'a>", 'materialize_inner'):
        "2c10421016bc2f85cea3901ae46456568cf4905e755ba16ea36261b10b8d11b0",
    ('prepared/joint_response.rs', 'JointResponseResult', 'scientific_source'):
        "4e0058d6f91df6da714c10330eefb583ddf481519c20e2ef383ae7dd1805214a",
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'artifact_source'):
        "992b7ec8e0482dcfa5da7730dddcfa6ed3d5258d0b5c190cae8bceec80e1ad10",
    ('prepared/joint_response.rs', 'PreparedJointResponse', 'lower'):
        "317b0253e84a7d26d9a8f5943f0c337e1b512189b2a1e8be00a2864552bbbe49",
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_batch_data'):
        "21341559f8bc3539ba2ea868b6c0decc37ef5b9d7c9a9307aaec94b8a21f8ff7",
    ('prepared/lifecycle.rs', 'PreparedStudy', 'rebind_input'):
        "b27af9c70e440c6d4c2cd75e25147613c09cf72c33c68efd9cbb5c5cb0c7016b",
    ('prepared/lifecycle.rs', 'PreparedStudy', 'requote_batch_execution'):
        "f8f0ccd7850c682526fadb0d17934a04c264773a37190b94f248fd4d030b09ba",
    ('prepared/period_refresh_entry.rs', 'PreparedStudy', 'period_values'):
        "b12b0ae8c0610769f736cb28a63e7bd57bb72427b9c03287193a44343602fd61",
    ('prepared/prepare.rs', 'PreparedStudy', 'materialize_scored'):
        "19c05210edccf0465d914f67063cdfaf196bc64554a64c807c597d56e8dbd1ce",
    ('prepared/prepare.rs', 'Study', 'prepare_deferred_retaining'):
        "67792551a40688f25c57b3e38a4cb4558eea7b3739148857cbc3abedc9b58811",
    ('prepared/prepare.rs', 'Study', 'prepare_metered'):
        "1c48972a06c45dd570f2c5de55881de6f4f411c112471d9399ca89d5577cce5c",
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'treatment_score_on'):
        "e062ff4814d8739dd0939e5bd231b1f4a52562824044f60a7d6d14e97eda0ee9",
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'check_handle'):
        "86bf5007208d1debb1295a3f4d1d7d5ce01c9ecb4e518fcaee93f2781d54f7da",
    ('statistical.rs', 'DeferredStatisticalTransport', 'compile_retained'):
        "4143bc18ce019730028bf18d5abc92435b5fc4350873feb114c726d24806c511",
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build'):
        "38e83fff1e3589119a13113d1b6b9372cc6bf649ad0569f129de930de3e850de",
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'build_fitted'):
        "fd9842e1eb03e86bd13dcd3739eee30d5107cf1b022aca4ec311794584a9d9f7",
    ('statistical.rs', 'PreparedStudy<StatisticalPreparedState>', 'consume_named'):
        "f7a1b9b37e061616c16a4dc5b0902f0fe15f97cf4b3af2edec3c3e4a2ed5cf8a",
    ('statistical/retarget.rs', 'PreparedStudy<StatisticalPreparedState>', 'replacement'):
        "5fd69f637aad60cddbc241e29179ccc5cef23059df120c02947a8a9d37ea2894",
}


def _helpers_checked(root, source: str, owner: str, name: str) -> bool:
    for helper in _HELPERS.get((source, owner, name), ()):
        compact = re.sub(r"\s+", "", _helper_body(root, *helper))
        if sha256(compact.encode()).hexdigest() != _HELPER_DIGESTS[helper]:
            return False
    return True
