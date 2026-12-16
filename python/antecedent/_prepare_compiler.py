"""Common preparation contract for families with existing checked compilers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ParamSpec, TypeVar, overload

from .errors import CausalTypeError
from .outcomes import Outcome, require_success

_P = ParamSpec("_P")
_T = TypeVar("_T")


class FamilyPreparation:
    """Bind a supported compiler with its usual arguments and raise any refusal.

    The returned native-backed plan retains its inspection methods. Its run
    method has exactly the same controls and result type as execute.
    """

    def __init__(self, *compilers: Callable[..., Any]) -> None:
        self._compilers = compilers

    @overload
    def __call__(
        self, operation: Callable[_P, Outcome[_T]], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T: ...

    @overload
    def __call__(
        self, operation: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs
    ) -> _T: ...

    def __call__(self, operation: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
        if not any(operation is compiler for compiler in self._compilers):
            names = ", ".join(compiler.__name__ for compiler in self._compilers)
            raise CausalTypeError(f"prepare expects one of {names}")
        return require_success(operation(*args, **kwargs))
