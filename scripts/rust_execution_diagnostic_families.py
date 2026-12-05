"""Verify publication boundaries for shared diagnostics, drift and target refits."""

from __future__ import annotations

from rust_execution_shared_publishers import _digest, _entry_contents, _item_contents

_DATA = "crates/antecedent/src/analysis/data_diagnostics.rs"
_STALENESS = "crates/antecedent/src/analysis/staleness.rs"
_UNIT = "crates/antecedent/src/support/unit.rs"
_DATA_KERNEL = "crates/antecedent-validate/src/data_diagnostics.rs"
_STALENESS_KERNEL = "crates/antecedent-validate/src/staleness/mod.rs"
_ASSESS_KERNEL = "crates/antecedent-validate/src/staleness/assess.rs"
_ARTIFACT = "crates/antecedent-io-core/src/staleness_artifact/admitted.rs"


_TARGET = "crates/antecedent/src/analysis/target_validation.rs"
_FUNCTIONAL = "crates/antecedent/src/analysis/functional_validation.rs"
_TRACE = "crates/antecedent/src/support/trace.rs"
_TARGET_INPUT = "crates/antecedent/src/analysis/target_validation/input.rs"
_TARGET_RUN = "crates/antecedent-validate/src/target_native/engine.rs"
_TARGET_CERTIFY = "crates/antecedent-validate/src/target_native/mod.rs"


def classify_diagnostic_families(root, fn, definition, body):
    """Resolve the exact public source span and every reviewed shared boundary."""
    entry = _ENTRIES.get((definition.source, fn.impl_owner, fn.name))
    if entry is None or not body:
        return None
    fingerprint, helpers, witness = entry
    try:
        if _digest(_entry_contents(definition, root)) != fingerprint:
            return None
        for helper in helpers:
            source, owner, method, expected = _HELPERS[helper]
            if _digest(_item_contents(root, source, owner, method)) != expected:
                return None
    except (OSError, ValueError):
        return None
    return dict(source=definition.source, disposition="computed", witness=witness)


_HELPERS = {
    'target_evaluation': (_TARGET, None, 'evaluate_prepared_target',
        '2baeffa91c414bf4e2115180ca92a09f3368160e29e8109d1ecc21f32cbcf3b5'),
    'automatic_target': (_FUNCTIONAL, None, 'validate',
        'c2a3f5f06ed4b4759f95a40876ca0107a0730501ab0f44bf9482a679364d748a'),
    'capture_refits': (_TRACE, 'DeferredPublications', 'capture',
        'eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951'),
    'target_input': (_TARGET_INPUT, None, 'checked_refutation_input',
        '82ec6f40f5698f94ece61810fbc5e21d70c5a019f6a0de9425cf6dd52eab1567'),
    'target_run': (_TARGET_RUN, None, 'run_target_plan',
        '558625609f0494e1c18992556e1194d4b41dd5561b178f46f5f5927fe45c9e1f'),
    'target_certify': (_TARGET_CERTIFY, None, 'certify_target_refutations',
        '1bcb2574ae54b7a44215fff84daf61117bae2bc7ab816944e008080232a28649'),
    'begin': (_UNIT, None, 'begin_publication',
        'ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384'),
    'finish': (_UNIT, 'UnitPublication', 'finish',
        '3db7cc895e11e14cc75bebb51143c285d2e2b311786611a4d4cb38f8589346f8'),
    'returned': (_UNIT, 'UnitPublication', 'returned',
        '2e87295e29434cd0074ffbbde7eaf65ad66aee01e7120f2725ceff5cb5a5ce21'),
    'data_profile': (_DATA_KERNEL, None, 'diagnose_data',
        '04a571b26553a7bb72e62a8e565ed628ba8670e9de67f149ad2ff29f81256e8b'),
    'data_profile_unsealed': (_DATA_KERNEL, None, 'diagnose_data_unsealed',
        'a458139fc20b5559ea21c5564693aa66d98aa25a7ef563bb782ebda4762b8d53'),
    'data_context': (_DATA_KERNEL, None, 'bind_context',
        '3c03b77def1dbf95715eed0ccf02f02272b99ced9200c28fd5eb82045316fc71'),
    'data_context_unsealed': (_DATA_KERNEL, None, 'bind_context_unsealed',
        '8cb0f94d0015eee91878b0892f223c85ecf5776208fab8bfe53c5e2c576a06b9'),
    'prepared_profiles': (_DATA, None, 'evaluate',
        '75fb4fd013f07bbebe489a4bef8854dcf716b695fbc7500112d324689743f5d9'),
    'batch_profiles': (_DATA, None, 'batch_profiles',
        '9addfe7a5475a04b4ee891e2e68971eba67b48ed93b38039e24711d1e3ea8e72'),
    'baseline_preparation': (_STALENESS, 'PreparedStudy', 'build_staleness_baseline',
        '3097260e9b8abc7b9f131605b7ad96752031f279f285972d7668a03d2c5d79bf'),
    'baseline_kernel': (_STALENESS_KERNEL, 'StalenessBaseline', 'build',
        '84aec3b3d438b831d777311e82e9ea6a8a11ab63023d7181979bc4280dca2b1a'),
    'prepared_assessment': (_STALENESS_KERNEL, 'StalenessBaseline', 'assess',
        '9b72ff7404eebabbf7e87048ad7779aaf5acdef8bdb3b834b93a8b69a3ca777f'),
    'artifact_assessment': (_STALENESS_KERNEL, None, 'assess_exported_baseline',
        '1ac3e8258df87992deb4a9bc2048ffb322f84c74f79332ad4d17034f00fe7c98'),
    'verify_artifact': (_ARTIFACT, 'StalenessBaselineWire', 'consume_admitted',
        'db46008897a57de66bc4a8d35419d8e094e2b32a440830fc4fcc949b296e6154'),
    'assessment': (_STALENESS_KERNEL, None, 'assess_wire',
        'f0ef829c35a084cc9066ea63fe4509cb5701d5fb94e8a8f60903f0842e4d9eaa'),
    'assessment_kernel': (_ASSESS_KERNEL, None, 'assess',
        'b24b157888273801d3482234fc4bc6694682572993a7295a1cb30565c869c90a'),
}

_ENTRIES = {
    (_TARGET, None, 'refute_prepared_target'): (
        '521c2cc1c03f5770e9c63572c2b4214a6aa67d54811549e222b45b0d9ca4ce6b',
        ('begin', 'returned', 'target_evaluation', 'automatic_target', 'capture_refits', 'target_input', 'target_run', 'target_certify'),
        'The explicit supplied-data refuter checks the exact producing rows and target, suppresses private refit publications and publishes only if at least one native report completed.',
    ),
    (_TARGET, 'antecedent::PreparedStudy', 'refute_retained_target'): (
        '702dca7a5b6f4ad5200f4204eb936b612d37e8c433da5e38e74dcd47465884dd',
        ('begin', 'returned', 'target_evaluation', 'automatic_target', 'capture_refits', 'target_input', 'target_run', 'target_certify'),
        'The retained-data refuter selects the exact modality from the prepared study and shares the checked refits without publishing the supplied-data unit.',
    ),
    (_DATA, None, 'diagnose_data'): (
        'a95b9b5414eb160f33ee13d46e6bcfd54f47eb02278c324d98f07f721b94d991',
        ('begin', 'finish', 'data_profile', 'data_profile_unsealed'),
        'The explicit table publisher admits the standalone unit and returns the diagnostic profile only after the Rust kernel succeeds.',
    ),
    (_DATA, 'antecedent::PreparedStudy', 'diagnose_data'): (
        '9b46950757e30b5dc0e4bf5a95dcb3e53a94b81de81ed2a08a365e3522e881fc',
        ('begin', 'returned', 'prepared_profiles', 'data_profile', 'data_profile_unsealed', 'data_context', 'data_context_unsealed'),
        'The prepared publisher binds query roles through neutral shared profiling and claims only a completed table-backed diagnostic.',
    ),
    (_DATA, 'antecedent::PreparedBatch', 'diagnose_data'): (
        'cbafbbb5266244bb547670d12d630ce96f6a991c5664a9be14c850a72a5fb725',
        ('begin', 'returned', 'batch_profiles', 'prepared_profiles', 'data_profile', 'data_profile_unsealed', 'data_context', 'data_context_unsealed'),
        'The batch publisher shares only compatible profiles and claims a completed ordered batch of table-backed reports without publishing member units.',
    ),
    (_STALENESS, 'antecedent::PreparedStudy', 'staleness_baseline'): (
        'e6325d8d8aa5d59334c2ba604313ab60deecfc2ceda1f2e3ec63e8d67f08829a',
        ('begin', 'finish', 'baseline_preparation', 'baseline_kernel'),
        'The explicit baseline publisher claims only a sealed summary built from the exact retained table and policy.',
    ),
    (_STALENESS, 'antecedent::PreparedStudy', 'staleness'): (
        '3291d9a135494679815e158ee3f8f445408c8ad61f4133277844439fd0b4f506',
        ('begin', 'finish', 'baseline_preparation', 'baseline_kernel', 'prepared_assessment', 'assessment', 'assessment_kernel'),
        'The prepared publisher compares new data against a neutral retained-table baseline and claims only the resulting assessment.',
    ),
    (_STALENESS, None, 'assess_artifact_staleness'): (
        '0366883cc79c2b8219800809fe7612a14c7defe93fed50e0ac4282e1bee6ed55',
        ('begin', 'finish', 'artifact_assessment', 'verify_artifact', 'assessment', 'assessment_kernel'),
        'The artifact publisher verifies the sealed baseline with admission held through the assessment, and claims only the completed comparison.',
    ),
}
