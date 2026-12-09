"""Verify source-only construction and context boundaries.

These callers form declarations or carry previously owned data. Producer
admission and scientific truth stay with the independently audited execution.
"""


from _rust_digest import digest as _digest
from _rust_digest import pin, sha_hex
from _rust_source import lex
from rust_execution_joint_panel import _compact, _free_item, _typed_item

_FACADE = "crates/antecedent/src/"

_GROUPS = (
    (
        (
            ('crates/antecedent/src/analysis/builder.rs', 'StudyBuilder', 'from_data', pin("shared_declarations.builder.rs.StudyBuilder.from_data")),
        ),
        (
            ('analysis/builder.rs', 'antecedent::Study', 'panel',
             pin("shared_declarations.builder.rs.antecedent::Study.panel"), "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
            ('analysis/builder.rs', 'antecedent::Study', 'series',
             pin("shared_declarations.builder.rs.antecedent::Study.series"), "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
            ('analysis/builder.rs', 'antecedent::Study', 'series_multi',
             pin("shared_declarations.builder.rs.antecedent::Study.series_multi"), "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
            ('analysis/builder.rs', 'antecedent::Study', 'tabular',
             pin("shared_declarations.builder.rs.antecedent::Study.tabular"), "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/analysis/builder.rs', 'StudyBuilder', 'from_data', pin("shared_declarations.builder.rs.StudyBuilder.from_data#2")),
            ('crates/antecedent-data/src/event.rs', 'EventData', 'align_to_grid_in', pin("shared_declarations.event.rs.EventData.align_to_grid_in")),
        ),
        (
            ('analysis/builder.rs', 'antecedent::Study', 'events_in',
             pin("shared_declarations.builder.rs.antecedent::Study.events_in"), "prepared",
             "Admits and time-aligns input rows before storing them in the same builder"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/analysis/builder.rs', 'StudyBuilder', 'graph', pin("shared_declarations.builder.rs.StudyBuilder.graph")),
            ('crates/antecedent/src/analysis/structure_route/discovery_admission.rs', '', 'admit_finished_discovery', pin("shared_declarations.discovery_admission.rs.admit_finished_discovery")),
            ('crates/antecedent/src/analysis/structure_route/discovery_admission.rs', '', 'admit_discovered_result', pin("shared_declarations.discovery_admission.rs.admit_discovered_result")),
        ),
        (
            ('analysis/builder.rs', 'antecedent::StudyBuilder', 'admit_finished_discovery',
             pin("shared_declarations.builder.rs.antecedent::StudyBuilder.admit_finished_discovery"), "prepared",
             "Attaches an accepted result after checking the caller and producing snapshot"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/execution.rs', 'Retention', 'shared_lease', pin("shared_declarations.execution.rs.Retention.shared_lease")),
            ('crates/antecedent-data/src/dataset.rs', 'TabularData', 'with_retention', pin("shared_declarations.dataset.rs.TabularData.with_retention")),
            ('crates/antecedent-data/src/storage.rs', 'OwnedColumnarStorage', 'with_retention', pin("shared_declarations.storage.rs.OwnedColumnarStorage.with_retention")),
        ),
        (
            ('data.rs', None, 'with_retention',
             pin("shared_declarations.data.rs.with_retention"), "forwarded",
             "Attaches a lease to the same retained row storage without changing any values"),
        ),
    ),
    (
        (
            ('crates/antecedent-estimate/src/transport.rs', '', 'refuse_cancelled', pin("shared_declarations.transport.rs.refuse_cancelled")),
        ),
        (
            ('refusal.rs', None, 'ensure_not_cancelled',
             pin("shared_declarations.refusal.rs.ensure_not_cancelled"), "prepared",
             "Checks the cancellation token and may return its registered refusal"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/support/matrix.rs', '', 'refuse_cell', pin("shared_declarations.matrix.rs.refuse_cell")),
        ),
        (
            ('support/matrix.rs', None, 'refuse_if_not_applicable_in',
             pin("shared_declarations.matrix.rs.refuse_if_not_applicable_in"), "prepared",
             "Reads the matrix decision and checks the context gate without computing any result"),
        ),
    ),
    (
        (
        ),
        (
            ('analysis/temporal_linear_prediction.rs', 'antecedent::analysis::temporal_linear_prediction::TemporalPredictionRequest', 'fit',
             pin("shared_declarations.temporal_linear_prediction.rs.antecedent::analysis::temporal_linear_prediction::TemporalPredictionRequest.fit"), "prepared",
             "Constructs the declared request without fitting or predicting"),
            ('analysis/temporal_linear_prediction.rs', 'antecedent::analysis::temporal_linear_prediction::TemporalPredictionRequest', 'predict_conditional',
             pin("shared_declarations.temporal_linear_prediction.rs.antecedent::analysis::temporal_linear_prediction::TemporalPredictionRequest.predict_conditional"), "prepared",
             "Constructs the declared request without fitting or predicting"),
            ('analysis/discovered_transport_estimate.rs', "antecedent::analysis::discovered_transport_estimate::TransportEvidence<'a>", 'new',
             pin("shared_declarations.discovered_transport_estimate.rs.antecedent::analysis::discovered_transport_estimate::TransportEvidence<'a>.new"), "prepared",
             "Retains input rows with default limits and no fitted result"),
            ('analysis/structure_route.rs', 'antecedent::MechanismProgram', 'with_prefit',
             pin("shared_declarations.structure_route.rs.antecedent::MechanismProgram.with_prefit"), "prepared",
             "Binds an existing fit to its input digest without refitting"),
            ('analysis/structure_route.rs', 'antecedent::MechanismProgram', 'with_wrapped_prefit',
             pin("shared_declarations.structure_route.rs.antecedent::MechanismProgram.with_wrapped_prefit"), "prepared",
             "Binds an existing fit and canonicalizes its declared variable set without refitting"),
        ),
    ),
)
_ENTRIES = {
    (source, owner, name): (digest, kind, witness, dependencies)
    for dependencies, items in _GROUPS
    for source, owner, name, digest, kind, witness in items
}


def classify_shared_declaration(root, fn, definition, body):
    source = definition.source
    relative = source.removeprefix(_FACADE)
    if relative == source or not body:
        return None
    entry = _ENTRIES.get((relative, fn.impl_owner, fn.name))
    if entry is None:
        return None
    expected, disposition, witness, dependencies = entry
    parsed = lex(definition.text(root))
    syntax = parsed.kept_skeleton
    actual = parsed.kept[syntax.find("{") + 1:syntax.rfind("}")]
    if sha_hex(actual) != expected:
        return None
    for path, owner, name, digest in dependencies:
        helper = _typed_item(root, path, name, owner) if owner else _free_item(root, path, name)
        if _digest(helper) != digest:
            return None
    return dict(source=source, disposition=disposition, witness=witness)
