"""Verify concrete batch, preflight, and prepared-handle boundaries."""

from __future__ import annotations

from hashlib import sha256
import re

from _rust_source import lex


_ANALYSIS = "crates/antecedent/src/analysis/"

# Source, concrete compiler impl owner, and entry point all select the
# disposition. Complete body digests ensure added execution or alternate
# success reopens the review.
_REVIEWED = {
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
}


def _checked_body(definition, root) -> str:
    measured = lex(definition.text(root))
    syntax = measured.kept_skeleton
    start, end = syntax.find("{"), syntax.rfind("}")
    if not 0 <= start < end or syntax[end + 1:].strip():
        return ""
    return measured.kept[start + 1:end]


def classify_prepared_families(root, fn, definition, body: str) -> dict | None:
    relative = definition.source.removeprefix(_ANALYSIS)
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
}

_HELPER_DIGESTS = {
    ('../support/trace.rs', '', 'write_publication_line'):
        "6fae6dec1a8cd00149db171eab41054df3acdb8de595613290c7e1af2e3cb975",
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
        "2824fe4251cf5628457ef26f583f8cfec48a1328f5fef03f55b4a040f52b6fcc",
    ('prepared/propensity_nuisance_entry.rs', 'PreparedStudy', 'treatment_score_on'):
        "e062ff4814d8739dd0939e5bd231b1f4a52562824044f60a7d6d14e97eda0ee9",
    ('prepared/retained_refresh_entry.rs', 'PreparedStudy', 'check_handle'):
        "86bf5007208d1debb1295a3f4d1d7d5ce01c9ecb4e518fcaee93f2781d54f7da",
}


def _helpers_checked(root, source: str, owner: str, name: str) -> bool:
    for helper in _HELPERS.get((source, owner, name), ()):
        compact = re.sub(r"\s+", "", _helper_body(root, *helper))
        if sha256(compact.encode()).hexdigest() != _HELPER_DIGESTS[helper]:
            return False
    return True
