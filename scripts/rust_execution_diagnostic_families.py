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
        '7a1aa7a4ea99c2d6b1c4d535449e2ebb4447895dc5a20da599fa28b2d3bf55c8'),
    'automatic_target': (_FUNCTIONAL, None, 'validate',
        'ef584520db230912d1f6ec473728acb9740b28480849fc8dd8c91b79f2e5ca20'),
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
        '7c7123556a87334596252acdd29c6b3ed16d8f50393430fd96f910747b1a9e02'),
    'data_context': (_DATA_KERNEL, None, 'bind_context',
        '2781be613184f537d023af6dbd1d138212cfd1f7bbf3e720d34d442665ac734b'),
    'prepared_profiles': (_DATA, None, 'evaluate',
        'b2ab670a0b712e0f118deabe3b89ce644a307fdd1c7b33e2e1def8620ee3cfa6'),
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
        '967e940dad165449f0b0eae22901c0b93b403e8d6dbbf0a84639cbf24a8656de',
        ('begin', 'finish', 'data_profile'),
        'The explicit table publisher admits the standalone unit and returns the diagnostic profile only after the Rust kernel succeeds.',
    ),
    (_DATA, 'antecedent::PreparedStudy', 'diagnose_data'): (
        'd5a8dd45ac7540095b9bb93c4e9979ecdafdd9bbda35816d7a0eb8fd95e5afb0',
        ('begin', 'returned', 'prepared_profiles', 'data_profile', 'data_context'),
        'The prepared publisher binds query roles through neutral shared profiling and claims only a completed table-backed diagnostic.',
    ),
    (_DATA, 'antecedent::PreparedBatch', 'diagnose_data'): (
        'bb2b1b7050e5bc8b4ee8b9327dec4dad526845d8c982e7d3c07ec2e516a7f1a6',
        ('begin', 'returned', 'batch_profiles', 'prepared_profiles', 'data_profile', 'data_context'),
        'The batch publisher shares only compatible profiles and claims a completed ordered batch of table-backed reports without publishing member units.',
    ),
    (_STALENESS, 'antecedent::PreparedStudy', 'staleness_baseline'): (
        '3aef6de538fc597a6e4a124ce37f5d10a7d63207549f912d74948216eea6bb79',
        ('begin', 'finish', 'baseline_preparation', 'baseline_kernel'),
        'The explicit baseline publisher claims only a sealed summary built from the exact retained table and policy.',
    ),
    (_STALENESS, 'antecedent::PreparedStudy', 'staleness'): (
        '219e69d7456c3d1c5c4e49794c2ee42162eb0fda6528e72db097a1fb921ee994',
        ('begin', 'finish', 'baseline_preparation', 'baseline_kernel', 'prepared_assessment', 'assessment', 'assessment_kernel'),
        'The prepared publisher compares new data against a neutral retained-table baseline and claims only the resulting assessment.',
    ),
    (_STALENESS, None, 'assess_artifact_staleness'): (
        '6ca1e0950453417ecea38e5362af4e435f94c85758e67c51f3a729b7af456235',
        ('begin', 'finish', 'artifact_assessment', 'verify_artifact', 'assessment', 'assessment_kernel'),
        'The artifact publisher verifies the sealed baseline with admission held through the assessment, and claims only the completed comparison.',
    ),
}
