"""Every exception reads ``detail``: a registered id when the refusal names one, else ``None``."""

from __future__ import annotations

from antecedent.errors import CausalError, CausalUnsupportedError


def test_detail_defaults_to_none_on_every_error():
    assert CausalError.detail is None
    assert CausalUnsupportedError("plain").detail is None
