"""Verify compiled structure handoffs and checked panel intake."""

from hashlib import sha256

from rust_execution_joint_panel import _compact, _free_item, _typed_item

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
     "548d34a02d2aac758b7766c78128d128c9276944a475916eeaeff357a7c45f02"),
    (_CONTRACT, "PreparedStudy", "execution_contract_with_quantity_labels",
     "de406dd4846e6577bf3384af8969400e7ce11c736103c5b2372e8263bfb58f40"),
    (_CONTRACT, "PreparedStudy", "execution_record_parts",
     "d8813088f2bc67da6913c848c76651ef6cdeb80e183b2c9efb54334dcd48ce83"),
    (_CONTRACT, "PreparedStudy", "contract_and_payloads_for_result",
     "2f187dc4f0484c103a32a4f427a956b0fac037f9e70c22e6e6d9671b84ee1566"),
    (_ANALYSIS + "contract/claim.rs", "StudyResult", "claim_with_body",
     "1917a0848688515294760c20774b1ce22bc23d316e7b81bccf74114db8a4a854"),
)
_RUN = (
    (_ANALYSIS + "prepared/prepare.rs", "Study", "prepare",
     "35a99ee2a97fbe54f3ad538627268dacb9bcb9d6ddf616f5c29a29bedac535d5"),
    (_ANALYSIS + "prepared/lifecycle.rs", "PreparedStudy", "estimate_retained",
     "06846e8eb6e30d9504b7f8f753f4bae53d60e5f199342e158fc5225ffd869ec1"),
)
_QUERY_BOUND = (
    (_ACCEPTANCE, None, "query_digest",
     "e81c6c96c122dd5ca664100ac47e1735b499094c1f21c2cbbe54b7fccf26ae65"),
)
_GRAPH_ACCEPTANCE = (
    (_ACCEPTANCE, None, "accept_discovered",
     "9e422e4a5826dc2395ff9ca8e0fdab1847e5b54b202f4eaa8961dfe046551191"),
    (_ROUTE, "DiscoveredStructure", "accept",
     "d4df57a31aacb69b96f9789870c855d3c5cc4a7ca06dc64087dd3fba72d0656f"),
    *_QUERY_BOUND,
)
_POSTERIOR_ACCEPTANCE = (
    (_ACCEPTANCE, None, "accept_discovered_posterior",
     "84a5ef8ecca89c56038e2e6ce9d5ea2ecb9faa502d8df4810c3346c3082f24b0"),
    *_QUERY_BOUND,
)
_PANEL = (
    (_ROUTE, None, "saturating_u32",
     "fd29e128792db2c4b9ac11bede7d52f714cb2fe95ded9439f73e94310825b105"),
    ("crates/antecedent-data/src/panel.rs", "PanelData", "try_new",
     "fcb6721a24f936735e80a0766ef87d34026e2229ffe9e92688be1f361720c333"),
)
_CONTRACT_WRAPPER = (
    _ROUTE, "CompiledExecution", "contract_and_claim",
    "29c620fb4a1bd5ea19c51f0ae2777b8a765ccb5d06b93a4861887487984e2f98",
)
_GRAPH_WRAPPER = (
    _ROUTE, "CompiledExecution", "accept",
    "bf54c92fca1a121db2afa20c8a79fea2d86e42b644199a8a2a7d8d98a270b6a4",
)


def _digest(body: str) -> str:
    return sha256(_compact(body).encode()).hexdigest()


def _helpers_match(root, helpers) -> bool:
    return all(
        _digest(_typed_item(root, source, name, owner) if owner else _free_item(root, source, name))
        == expected
        for source, owner, name, expected in helpers
    )


_READS = {
    "run": (
        "692b37ecb0222478046313d9cf1318d274fae35eeedd04caa3cde793effd8cc0", _RUN,
        "forwarded", "Returns the exact prepared handle and the single result it executed",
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
        "eb20ea34accde324f377f5d625074125bf22f6abd96625e952ef7b7602ce31fe",
        (_CONTRACT_WRAPPER, *_CONTRACT_READ, *_POSTERIOR_ACCEPTANCE),
        "consumer", "Accepts the exact posterior atoms and provenance from the sealed execution",
    ),
    "accept_dag": (
        "18bbf30dbc1553c7fad6abe84dc123e56a95039d7c1e5f1ecdf917d73bd086fb",
        (_GRAPH_WRAPPER, _CONTRACT_WRAPPER, *_CONTRACT_READ, *_GRAPH_ACCEPTANCE),
        "consumer", "Projects only an already oriented accepted graph and preserves its provenance",
    ),
}


def classify_structure_route(root, fn, definition, body):
    source, name, owner = definition.source, fn.name, fn.impl_owner
    if (source, owner, name) == (_DISCOVERY, None, "panel_of_units"):
        if (_digest(body) == "ad8d4352873ef3f5ad122cb3bf7c5db8d9a6c41805834aada67d7b74c1e4b2f6"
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
