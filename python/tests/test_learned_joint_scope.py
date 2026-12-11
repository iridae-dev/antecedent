"""Learned joint source-target transport: the scope preflight (Python surface).

The Rust core fits the outcome mechanism through ``antecedent-learn`` and replays through an
independent io artifact; its interval is reported with its calibration status. The public
producer validates its request against the row's scope through the Rust core, raises the row's
own scope refusal for a request outside it, and for a request inside it that names no
identification raises ``transport_missing_evidence`` /
``learned_joint_transport.identification_required``.
"""

import pytest
from antecedent import Admg
from antecedent import _reason_details as reason_details
from antecedent.errors import CausalTypeError, CausalUnsupportedError, CausalValueError
from antecedent.execution import Execution
from antecedent.transport import advanced as transport


def refusal_of(call, error=CausalUnsupportedError):
    with pytest.raises(error) as caught:
        call()
    return caught.value


def assert_refused(error, code, detail):
    assert error.reason_code == code
    assert detail in str(error)


def learned_kwargs(**overrides):
    kwargs = {
        "sources": [{"id": "s1"}, {"id": "s2"}],
        "target": {"x": [0.1, 0.2, 0.3]},
        "features": ["x"],
        "basis_degree": 2,
        "draws": 1000,
        "execution": Execution(seed=7),
    }
    kwargs.update(overrides)
    return kwargs


_IDENTIFICATION = (
    "transport_missing_evidence",
    reason_details.learned_joint_transport.IDENTIFICATION_REQUIRED,
)
_UNSUPPORTED_GRAPH = (
    "route_not_supported",
    reason_details.learned_joint_transport.UNSUPPORTED_GRAPH,
)
_INVALID_BASIS = ("invalid_argument", reason_details.learned_joint_transport.INVALID_BASIS)
_INVALID_DRAWS = ("invalid_argument", reason_details.learned_joint_transport.INVALID_INPUT)
_SOURCE_DEPENDENCE = (
    "sampling_dependence_unknown",
    reason_details.learned_joint_transport.SOURCE_DEPENDENCE,
)
_MISSING_SOURCE = (
    "transport_missing_evidence",
    reason_details.learned_joint_transport.MISSING_SOURCE,
)
_MISSING_LAW = ("joint_law_required", reason_details.learned_joint_transport.MISSING_LAW)


def _adjacent_graph():
    return Admg.from_edges(["x", "a", "y"], [("x", "a"), ("a", "y")], [("x", "y")])


def _fixed_dag():
    return Admg.from_edges(["x", "a", "y"], [("x", "a"), ("a", "y")])


@pytest.mark.parametrize(
    ("overrides", "error_type", "expected"),
    [
        pytest.param(lambda: {}, CausalUnsupportedError, _IDENTIFICATION, id="in-scope-request"),
        pytest.param(
            lambda: {"graph": _adjacent_graph()},
            CausalUnsupportedError,
            _UNSUPPORTED_GRAPH,
            id="adjacent-graph",
        ),
        pytest.param(
            lambda: {"graph_class": "graph_posterior"},
            CausalUnsupportedError,
            _UNSUPPORTED_GRAPH,
            id="graph-posterior-class",
        ),
        # A graph without a bidirected edge stays a fixed DAG: in scope, so it asks for
        # identification.
        pytest.param(
            lambda: {"graph": _fixed_dag()},
            CausalUnsupportedError,
            _IDENTIFICATION,
            id="fixed-dag-is-in-scope",
        ),
        *[
            pytest.param(
                lambda degree=degree: {"basis_degree": degree},
                CausalValueError,
                _INVALID_BASIS,
                id=f"basis-degree-{degree}",
            )
            for degree in (0, 7, 100)
        ],
        # The basis refusal precedes the draw-count refusal; the graph refusal precedes the basis.
        pytest.param(
            lambda: {"basis_degree": 0, "draws": 0},
            CausalValueError,
            _INVALID_BASIS,
            id="basis-before-draws",
        ),
        pytest.param(
            lambda: {"basis_degree": 0, "graph_class": "admg"},
            CausalUnsupportedError,
            _UNSUPPORTED_GRAPH,
            id="graph-before-basis",
        ),
        # Every supported degree reaches the producer.
        *[
            pytest.param(
                lambda degree=degree: {"basis_degree": degree},
                CausalUnsupportedError,
                _IDENTIFICATION,
                id=f"supported-basis-degree-{degree}",
            )
            for degree in range(1, 7)
        ],
        *[
            pytest.param(
                lambda draws=draws: {"draws": draws},
                CausalValueError,
                _INVALID_DRAWS,
                id=f"draws-{draws}",
            )
            for draws in (0,)
        ],
        # Sizes beyond the former fixed maxima are decided by the execution context at the fit,
        # not refused by the scope check.
        pytest.param(
            lambda: {"draws": 100_001},
            CausalUnsupportedError,
            _IDENTIFICATION,
            id="draws-above-the-former-maximum",
        ),
        *[
            pytest.param(
                lambda dependence=dependence: {"dependence": dependence},
                CausalUnsupportedError,
                _SOURCE_DEPENDENCE,
                id=f"dependence-{dependence}",
            )
            for dependence in ("overlapping_units", "unknown")
        ],
        pytest.param(
            lambda: {"sources": []}, CausalUnsupportedError, _MISSING_SOURCE, id="no-sources"
        ),
        pytest.param(
            lambda: {"target": None}, CausalUnsupportedError, _MISSING_LAW, id="no-target-law"
        ),
        pytest.param(
            lambda: {"target": {}}, CausalUnsupportedError, _MISSING_LAW, id="empty-target-law"
        ),
        pytest.param(
            lambda: {"features": [f"x{index}" for index in range(300)]},
            CausalUnsupportedError,
            _IDENTIFICATION,
            id="parameters-above-the-former-maximum",
        ),
    ],
)
def test_learned_scope_preflight_refuses_with_its_own_code_and_detail(
    overrides, error_type, expected
):
    error = refusal_of(
        lambda: transport.learned_joint_transport(**learned_kwargs(**overrides())), error_type
    )
    assert_refused(error, *expected)


def test_learned_validates_its_arguments_as_typed_errors():
    with pytest.raises(CausalTypeError, match="sources must be a sequence"):
        transport.learned_joint_transport(**learned_kwargs(sources="s1"))
    with pytest.raises(CausalTypeError, match="graph must be an Admg"):
        transport.learned_joint_transport(**learned_kwargs(graph="not a graph"))
    with pytest.raises(CausalTypeError, match="basis_degree must be an integer"):
        transport.learned_joint_transport(**learned_kwargs(basis_degree=1.5))
    with pytest.raises(CausalValueError, match="graph_class must be one of"):
        transport.learned_joint_transport(**learned_kwargs(graph_class="cyclic"))
    with pytest.raises(CausalValueError, match="features must not repeat"):
        transport.learned_joint_transport(**learned_kwargs(features=["x", "x"]))
    with pytest.raises(CausalValueError, match="draws must be a non-negative integer"):
        transport.learned_joint_transport(**learned_kwargs(draws=-1))
    with pytest.raises(CausalValueError, match="basis_degree must be a non-negative integer"):
        transport.learned_joint_transport(**learned_kwargs(basis_degree=-1))
