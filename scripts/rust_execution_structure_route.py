"""Verify compiled structure handoffs and checked panel intake."""


from _rust_digest import digest as _digest
from _rust_digest import pin
from rust_execution_joint_panel import _free_item, _typed_item

_ANALYSIS = "crates/antecedent/src/analysis/"
_ROUTE = _ANALYSIS + "structure_route.rs"
_ACCEPTANCE = _ANALYSIS + "structure_route/acceptance.rs"
_DISCOVERY = _ANALYSIS + "structure_route/discovery_route.rs"
_CONTRACT = _ANALYSIS + "contract.rs"
_EXECUTION = "antecedent::CompiledExecution"

# These bodies are reviewed together because the outer wrapper only binds
# arguments. Changes in a downstream seal or review require fresh inspection.
_CONTRACT_READ = (
    (_CONTRACT, "PreparedStudy", "execution_contract",
     pin("structure_route.contract.PreparedStudy.execution_contract")),
    (_CONTRACT, "PreparedStudy", "execution_contract_with_quantity_labels",
     pin("structure_route.contract.PreparedStudy.execution_contract_with_quantity_labels")),
    (_CONTRACT, "PreparedStudy", "execution_record_parts",
     pin("structure_route.contract.PreparedStudy.execution_record_parts")),
    (_CONTRACT, "PreparedStudy", "contract_and_payloads_for_result",
     pin("structure_route.contract.PreparedStudy.contract_and_payloads_for_result")),
    (_ANALYSIS + "contract/claim.rs", "StudyResult", "claim_with_body",
     pin("structure_route.StudyResult.claim_with_body")),
)
_RETAINED = (
    (_ANALYSIS + "prepared/lifecycle.rs", "PreparedStudy", "estimate_retained",
     pin("structure_route.PreparedStudy.estimate_retained")),
)
_RUN = (
    (_ROUTE, "CompiledExecution", "run_prepared",
     pin("structure_route.route.CompiledExecution.run_prepared")),
    (_ANALYSIS + "prepared/prepare.rs", "Study", "prepare_with_diagnostics",
     pin("structure_route.Study.prepare_with_diagnostics")),
    (_ANALYSIS + "prepared/prepare.rs", "Study", "prepare",
     pin("structure_route.Study.prepare")),
    *_RETAINED,
)
_QUERY_BOUND = (
    (_ACCEPTANCE, None, "query_digest",
     pin("structure_route.acceptance.query_digest")),
)
_GRAPH_ACCEPTANCE = (
    (_ACCEPTANCE, None, "accept_discovered",
     pin("structure_route.acceptance.accept_discovered")),
    (_ROUTE, "DiscoveredStructure", "accept",
     pin("structure_route.route.DiscoveredStructure.accept")),
    *_QUERY_BOUND,
)
_POSTERIOR_ACCEPTANCE = (
    (_ACCEPTANCE, None, "accept_discovered_posterior",
     pin("structure_route.acceptance.accept_discovered_posterior")),
    *_QUERY_BOUND,
)
_PANEL = (
    (_ROUTE, None, "saturating_u32",
     pin("structure_route.route.saturating_u32")),
    ("crates/antecedent-data/src/panel.rs", "PanelData", "try_new",
     pin("structure_route.panel.rs.PanelData.try_new")),
)
_CONTRACT_WRAPPER = (
    _ROUTE, "CompiledExecution", "contract_and_claim",
    pin("structure_route.route.CompiledExecution.contract_and_claim"),
)
_GRAPH_WRAPPER = (
    _ROUTE, "CompiledExecution", "accept",
    pin("structure_route.route.CompiledExecution.accept"),
)


def _helpers_match(root, helpers) -> bool:
    return all(
        _digest(_typed_item(root, source, name, owner) if owner else _free_item(root, source, name))
        == expected
        for source, owner, name, expected in helpers
    )


_READS = {
    "run": (
        pin("structure_route.16"), _RUN,
        "forwarded", "Returns the exact prepared handle and the single result it executed",
    ),
    "run_prepared": (
        _RUN[0][-1], _RETAINED,
        "forwarded", "Executes the retained study and returns its exact result with that study",
    ),
    "contract_and_claim": (
        _CONTRACT_WRAPPER[-1], _CONTRACT_READ,
        "consumer", "Seals the retained result under its verified executed contract and identities",
    ),
    "accept": (
        _GRAPH_WRAPPER[-1], (_CONTRACT_WRAPPER, *_CONTRACT_READ, *_GRAPH_ACCEPTANCE),
        "consumer", "Reviews the retained graph and binds the verified execution provenance",
    ),
    "accept_posterior": (
        pin("structure_route.17"),
        (_CONTRACT_WRAPPER, *_CONTRACT_READ, *_POSTERIOR_ACCEPTANCE),
        "consumer", "Accepts the exact posterior atoms and provenance from the sealed execution",
    ),
    "accept_dag": (
        pin("structure_route.18"),
        (_GRAPH_WRAPPER, _CONTRACT_WRAPPER, *_CONTRACT_READ, *_GRAPH_ACCEPTANCE),
        "consumer", "Projects only an already oriented accepted graph and preserves its provenance",
    ),
}


def classify_structure_route(root, fn, definition, body):
    source, name, owner = definition.source, fn.name, fn.impl_owner
    if (source, owner, name) == (_DISCOVERY, None, "panel_of_units"):
        if (_digest(body) == pin("structure_route.19")
                and _helpers_match(root, _PANEL)):
            return dict(disposition="prepared", source=source,
                        witness="Retains labeled units only after checking distinct ids and a common schema")
        return None
    if (source, owner) != (_ROUTE, _EXECUTION) or name not in _READS:
        return None
    digest, helpers, disposition, witness = _READS[name]
    if _digest(body) == digest and _helpers_match(root, helpers):
        return dict(disposition=disposition, source=source, witness=witness)
    return None
