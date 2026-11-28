"""Verify source-only construction and context boundaries.

These callers form declarations or carry previously owned data. Producer
admission and scientific truth stay with the independently audited execution.
"""

from hashlib import sha256

from _rust_source import lex
from rust_execution_joint_panel import _compact, _free_item, _typed_item


_FACADE = "crates/antecedent/src/"

_GROUPS = (
    (
        (
            ('crates/antecedent/src/analysis/builder.rs', 'StudyBuilder', 'from_data', '41ae0388ba74bf87d4d6be0cee9f894772152be5397d4e130486b69d861a45fc'),
        ),
        (
            ('analysis/builder.rs', 'antecedent::Study', 'panel',
             "0f14681bf28afb9738579ed9988515131c1a838998df2b06cb964559017cd94f", "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
            ('analysis/builder.rs', 'antecedent::Study', 'series',
             "46a2cc80ed733995a2ee73778ae9b1ffe8af799289ab0a794adf4b35f82cbecd", "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
            ('analysis/builder.rs', 'antecedent::Study', 'series_multi',
             "ada7c1e5027af83cc97985d8afd23e13f4f8afa2dbeb7f0c1139a0f8dbf2ef5e", "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
            ('analysis/builder.rs', 'antecedent::Study', 'tabular',
             "6ae7828ed5a6e1f6dc1d76e89cae42ac293b81c7c0172175dff6c337560ae23e", "prepared",
             "Stores the typed input in the common study builder without compiling or running a study"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/analysis/builder.rs', 'StudyBuilder', 'from_data', '41ae0388ba74bf87d4d6be0cee9f894772152be5397d4e130486b69d861a45fc'),
            ('crates/antecedent-data/src/event.rs', 'EventData', 'align_to_grid_in', '1da8c3d22d3fb422b967977c4ddb53e193f1a6ef8b611db4219ec430a7555f5a'),
        ),
        (
            ('analysis/builder.rs', 'antecedent::Study', 'events_in',
             "3828532df77a3fa028ef1836c1297e1b6f6bdb8f42edab23b3a62e2585ae8bf6", "prepared",
             "Admits and time-aligns input rows before storing them in the same builder"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/analysis/builder.rs', 'StudyBuilder', 'graph', '988ed36ea548a97aee2a69653956b7cea676047105edb98545e7db57667870df'),
            ('crates/antecedent/src/analysis/structure_route/discovery_admission.rs', '', 'admit_finished_discovery', '789c3a935b26fcc76163039b923384d6d174a3384390f7cada9984a05c9b1cfb'),
            ('crates/antecedent/src/analysis/structure_route/discovery_admission.rs', '', 'admit_discovered_result', '753d5fdfb2f14b512a6aa48d672c458d28e988be17106e31a7610ebace7d2536'),
        ),
        (
            ('analysis/builder.rs', 'antecedent::StudyBuilder', 'admit_finished_discovery',
             "0a343f35c84c6618545d62d14930fcdf2f1096e7325a3a33ce87fc723154a569", "prepared",
             "Attaches an accepted result after checking the caller and producing snapshot"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/execution.rs', 'Retention', 'shared_lease', '54abc899e6d8cf598cd7be7637af4cf7ca2a7b6a5f4f1b7764e33336b3fd7f36'),
            ('crates/antecedent-data/src/dataset.rs', 'TabularData', 'with_retention', 'bb1165b458d13ff88dc1645d3ec31a8441e5e5d5ced6fd4b228d164705440d5e'),
            ('crates/antecedent-data/src/storage.rs', 'OwnedColumnarStorage', 'with_retention', 'e8af31a8d7428b32b8018fb6ab3cf183cf6c11e3ce4b70a14f2fa440c4068116'),
        ),
        (
            ('data.rs', None, 'with_retention',
             "2ae639da2301d4afb689b505fa4180c8239c27f88608cce021987ba819a5141b", "forwarded",
             "Attaches a lease to the same retained row storage without changing any values"),
        ),
    ),
    (
        (
            ('crates/antecedent-estimate/src/transport.rs', '', 'refuse_cancelled', '0ef51064f963d0f2fb4348ed94affc0fe11cf4ff64c6f96279738ed7a60c8379'),
        ),
        (
            ('refusal.rs', None, 'ensure_not_cancelled',
             "60bea3be032497a5eb5c665d2cb1f8a7b36b3c9c76790c3e471677b7158e055d", "prepared",
             "Checks the cancellation token and may return its registered refusal"),
        ),
    ),
    (
        (
            ('crates/antecedent/src/support/matrix.rs', '', 'refuse_cell', '301765e69675615ac1145eb4b3535eb31817c5a24f05589d5d8de00a5d27cbae'),
        ),
        (
            ('support/matrix.rs', None, 'refuse_if_not_applicable_in',
             "b2996a45da1b95be3a58a227e6a964b3e2f41973c312d16c1887429ce1d339a1", "prepared",
             "Reads the matrix decision and checks the context gate without computing any result"),
        ),
    ),
    (
        (
        ),
        (
            ('analysis/temporal_linear_prediction.rs', 'antecedent::analysis::temporal_linear_prediction::TemporalPredictionRequest', 'fit',
             "73da53e46a6939435a07d6f5c371b8c587e0e596d2fe2b9987912c50194a7820", "prepared",
             "Constructs the declared request without fitting or predicting"),
            ('analysis/temporal_linear_prediction.rs', 'antecedent::analysis::temporal_linear_prediction::TemporalPredictionRequest', 'predict_conditional',
             "0b0dc17e575767c41c519eff80e2672b7e24dfdc3fcb0c1dacf445fc97edc94d", "prepared",
             "Constructs the declared request without fitting or predicting"),
            ('analysis/discovered_transport_estimate.rs', "antecedent::analysis::discovered_transport_estimate::TransportEvidence<'a>", 'new',
             "83a6def104787ce0dbd69561b54e2789f9067359faa09cf8187f3d0aef762ffc", "prepared",
             "Retains input rows with default limits and no fitted result"),
            ('analysis/structure_route.rs', 'antecedent::MechanismProgram', 'with_prefit',
             "481b00d230a6a47ea35c50c88aafd5d448e59b84483103ba46c0d5ef4e6a5c3a", "prepared",
             "Binds an existing fit to its input digest without refitting"),
            ('analysis/structure_route.rs', 'antecedent::MechanismProgram', 'with_wrapped_prefit',
             "5f5908429ed1840c8c97cfe26b303c4f417b93551b46595a0e60068850113d91", "prepared",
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
    if sha256(actual.encode()).hexdigest() != expected:
        return None
    for path, owner, name, digest in dependencies:
        helper = _typed_item(root, path, name, owner) if owner else _free_item(root, path, name)
        if sha256(_compact(helper).encode()).hexdigest() != digest:
            return None
    return dict(source=source, disposition=disposition, witness=witness)
