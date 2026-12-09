"""Verify publication boundaries for shared diagnostics, drift and target refits."""

from __future__ import annotations

from _rust_digest import pin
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
        pin("diagnostic_families.target.evaluate_prepared_target")),
    'automatic_target': (_FUNCTIONAL, None, 'validate',
        pin("diagnostic_families.functional.validate")),
    'capture_refits': (_TRACE, 'DeferredPublications', 'capture',
        pin("diagnostic_families.trace.DeferredPublications.capture")),
    'target_input': (_TARGET_INPUT, None, 'checked_refutation_input',
        pin("diagnostic_families.target_input.checked_refutation_input")),
    'target_run': (_TARGET_RUN, None, 'run_target_plan',
        pin("diagnostic_families.target_run.run_target_plan")),
    'target_certify': (_TARGET_CERTIFY, None, 'certify_target_refutations',
        pin("diagnostic_families.target_certify.certify_target_refutations")),
    'begin': (_UNIT, None, 'begin_publication',
        pin("diagnostic_families.unit.begin_publication")),
    'finish': (_UNIT, 'UnitPublication', 'finish',
        pin("diagnostic_families.unit.UnitPublication.finish")),
    'returned': (_UNIT, 'UnitPublication', 'returned',
        pin("diagnostic_families.unit.UnitPublication.returned")),
    'data_profile': (_DATA_KERNEL, None, 'diagnose_data',
        pin("diagnostic_families.data_kernel.diagnose_data")),
    'data_profile_unsealed': (_DATA_KERNEL, None, 'diagnose_data_unsealed',
        pin("diagnostic_families.data_kernel.diagnose_data_unsealed")),
    'data_context': (_DATA_KERNEL, None, 'bind_context',
        pin("diagnostic_families.data_kernel.bind_context")),
    'data_context_unsealed': (_DATA_KERNEL, None, 'bind_context_unsealed',
        pin("diagnostic_families.data_kernel.bind_context_unsealed")),
    'prepared_profiles': (_DATA, None, 'evaluate',
        pin("diagnostic_families.data.evaluate")),
    'batch_profiles': (_DATA, None, 'batch_profiles',
        pin("diagnostic_families.data.batch_profiles")),
    'baseline_preparation': (_STALENESS, 'PreparedStudy', 'build_staleness_baseline',
        pin("diagnostic_families.staleness.PreparedStudy.build_staleness_baseline")),
    'baseline_kernel': (_STALENESS_KERNEL, 'StalenessBaseline', 'build',
        pin("diagnostic_families.staleness_kernel.StalenessBaseline.build")),
    'prepared_assessment': (_STALENESS_KERNEL, 'StalenessBaseline', 'assess',
        pin("diagnostic_families.staleness_kernel.StalenessBaseline.assess")),
    'artifact_assessment': (_STALENESS_KERNEL, None, 'assess_exported_baseline',
        pin("diagnostic_families.staleness_kernel.assess_exported_baseline")),
    'verify_artifact': (_ARTIFACT, 'StalenessBaselineWire', 'consume_admitted',
        pin("diagnostic_families.artifact.StalenessBaselineWire.consume_admitted")),
    'assessment': (_STALENESS_KERNEL, None, 'assess_wire',
        pin("diagnostic_families.staleness_kernel.assess_wire")),
    'assessment_kernel': (_ASSESS_KERNEL, None, 'assess',
        pin("diagnostic_families.assess_kernel.assess")),
}

_ENTRIES = {
    (_TARGET, None, 'refute_prepared_target'): (
        pin("diagnostic_families.23"),
        ('begin', 'returned', 'target_evaluation', 'automatic_target', 'capture_refits', 'target_input', 'target_run', 'target_certify'),
        'The explicit supplied-data refuter checks the exact producing rows and target, suppresses private refit publications and publishes only if at least one native report completed.',
    ),
    (_TARGET, 'antecedent::PreparedStudy', 'refute_retained_target'): (
        pin("diagnostic_families.24"),
        ('begin', 'returned', 'target_evaluation', 'automatic_target', 'capture_refits', 'target_input', 'target_run', 'target_certify'),
        'The retained-data refuter selects the exact modality from the prepared study and shares the checked refits without publishing the supplied-data unit.',
    ),
    (_DATA, None, 'diagnose_data'): (
        pin("diagnostic_families.25"),
        ('begin', 'finish', 'data_profile', 'data_profile_unsealed'),
        'The explicit table publisher admits the standalone unit and returns the diagnostic profile only after the Rust kernel succeeds.',
    ),
    (_DATA, 'antecedent::PreparedStudy', 'diagnose_data'): (
        pin("diagnostic_families.26"),
        ('begin', 'returned', 'prepared_profiles', 'data_profile', 'data_profile_unsealed', 'data_context', 'data_context_unsealed'),
        'The prepared publisher binds query roles through neutral shared profiling and claims only a completed table-backed diagnostic.',
    ),
    (_DATA, 'antecedent::PreparedBatch', 'diagnose_data'): (
        pin("diagnostic_families.27"),
        ('begin', 'returned', 'batch_profiles', 'prepared_profiles', 'data_profile', 'data_profile_unsealed', 'data_context', 'data_context_unsealed'),
        'The batch publisher shares only compatible profiles and claims a completed ordered batch of table-backed reports without publishing member units.',
    ),
    (_STALENESS, 'antecedent::PreparedStudy', 'staleness_baseline'): (
        pin("diagnostic_families.28"),
        ('begin', 'finish', 'baseline_preparation', 'baseline_kernel'),
        'The explicit baseline publisher claims only a sealed summary built from the exact retained table and policy.',
    ),
    (_STALENESS, 'antecedent::PreparedStudy', 'staleness'): (
        pin("diagnostic_families.29"),
        ('begin', 'finish', 'baseline_preparation', 'baseline_kernel', 'prepared_assessment', 'assessment', 'assessment_kernel'),
        'The prepared publisher compares new data against a neutral retained-table baseline and claims only the resulting assessment.',
    ),
    (_STALENESS, None, 'assess_artifact_staleness'): (
        pin("diagnostic_families.30"),
        ('begin', 'finish', 'artifact_assessment', 'verify_artifact', 'assessment', 'assessment_kernel'),
        'The artifact publisher verifies the sealed baseline with admission held through the assessment, and claims only the completed comparison.',
    ),
}
