"""Verify the exact flagship decision and recalculation publication boundaries."""

from rust_execution_shared_publishers import _digest, _entry_contents, _item_contents
from rust_execution_shared_readers import _bindings

_SOURCE = "crates/antecedent/src/analysis/flagship_mixed.rs"
_AUTHORITY = "crates/antecedent/src/analysis/flagship_authority.rs"
_UNIT = "crates/antecedent/src/support/unit.rs"
_TRACE = "crates/antecedent/src/support/trace.rs"
_OWNER = "antecedent::analysis::FlagshipWorkflow"
_BINDINGS = "3b31aa158a6a6e33918283727f0036605e58b50f6432741327686bf024a9a97e"

# Each entry checks the specific result after the nested prerequisites complete.
_COMMON = (
    (_UNIT, None, "begin_publication",
     "ffbd212dbb707e6d28194ef3e79d7574fe0da3998e53a66646eb7b25b7ecb384"),
    (_UNIT, "UnitPublication", "finish",
     "3db7cc895e11e14cc75bebb51143c285d2e2b311786611a4d4cb38f8589346f8"),
    (_TRACE, "DeferredPublications", "capture",
     "eb50c7f120ef1c968b374724d1ddd2802e3624ecf5366d5c0d265cb86933a951"),
    (_SOURCE, None, "compose",
     "8bf4db4b5df8072daf71a759fbd9d373eb8076ceceb17818d388e728ee8f7e58"),
    (_SOURCE, None, "source_keys",
     "c0e3990e1da035d04cd57f542e3f3df1d106e5f0f521ba46c6018123bc30ed23"),
    (_SOURCE, "FlagshipDependence", "covariance",
     "37240335fceea51190638ed690eafc892682d51416edaf07cee50cc55e2babdc"),
)
_TEMPORAL_VARIANCE = (
    _SOURCE, None, "published_temporal_variance",
    "14419cf4fc938a529e03e662d4f844b9545d4d03ebfc766aa6c661e190526056",
)
_INSTALL = (
    (_SOURCE, "FlagshipWorkflow", "install",
     "7115dc856a8316a7fdce9e00eb35ab63e5252e01e68330af8e189c017cb2b9f9"),
    (_AUTHORITY, "DecisionAuthority", "require_valid",
     "cf9972658b4f68a2d9bf18bdda2de43fd483efde9d11e002c87babd356bca1ab"),
    (_AUTHORITY, "DecisionAuthority", "rebind",
     "1074f47a96e3f6d8b8a1b256636d198f602906990fe4e67ef5cccaeaf8e49615"),
)
_ENTRIES = {
    "execute_with_policy": (
        "0830996cdfa24c3e6aa1b3273ae3725b5f728de145acc7edbcb02f9eafb4fdca",
        (
            (_SOURCE, "FlagshipDependence", "under",
             "86c8b1c89e33d173d6963fc610265a2078cc0de8034e1183433bbdf0c4841311"),
            (_SOURCE, None, "on_route_stack",
             "9d4b48f7b289a051b798637a9cd261d8f50a0c2b1a209948e77754859bf4961c"),
            (_SOURCE, "FlagshipWorkflow", "fit",
             "232fa2fc3f97b477aafca4ef3a2fa86562486fa84b6bf430292700620071151a"),
            _TEMPORAL_VARIANCE,
        ),
        "Publishes the composed decision after all fitted inputs and source authority exist",
    ),
    "utility_only": (
        "83a597fa7e8fc8c19de3659a32d8d9f82ab95888d8540ea8932fc4f4e8d4a401",
        (*_INSTALL, (_SOURCE, "FlagshipWorkflow", "replay_utility",
                     "8c6dc628bc2de9d3c870d56d98138119c79c036ebd8cd8164c444a0d688a8531")),
        "Publishes the completed utility replay and its measured reuse",
    ),
    "prior_change": (
        "06e66a47064655733da4b497a183a8c79a2a5def9fd93599601ba706328209a0",
        (*_INSTALL, (_SOURCE, "FlagshipWorkflow", "replay_prior",
                     "614488fed89f88fc2f631e9a45bcbffd98af4f2494df12439b158f89750c7a06")),
        "Publishes the completed prior replay after rebinding cost and decision authority",
    ),
    "period_change": (
        "ae311ef7333da1d2652fe39844263bc5fc2f1d16b939a3a8c3d22cb0487dd073",
        (*_INSTALL, _TEMPORAL_VARIANCE, (_SOURCE, "FlagshipWorkflow", "replay_period",
                                       "51bc9584d74fad27b7be5b90e2a7e1ece8c6de81103bc70486eb2f0c811a8a62")),
        "Publishes the completed period replay after rebinding temporal and decision authority",
    ),
}


def classify_flagship(root, fn, definition, body):
    """Recognize only the compiler-resolved flagship publisher and reviewed dependencies."""
    entry = _ENTRIES.get(fn.name)
    if definition.source != _SOURCE or fn.audit_key != f"{_OWNER}::{fn.name}" or not body or not entry:
        return None
    expected, helpers, witness = entry
    try:
        if _digest(_entry_contents(definition, root)) != expected:
            return None
        if _bindings((root / _SOURCE).read_text(encoding="utf-8")) != _BINDINGS:
            return None
        if any(_digest(_item_contents(root, source, owner, name)) != digest
               for source, owner, name, digest in (*_COMMON, *helpers)):
            return None
    except (OSError, ValueError):
        return None
    return dict(disposition="computed", source=_SOURCE, witness=witness)
