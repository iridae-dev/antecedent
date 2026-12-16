"""Record which public study lifecycles a focused Python test run exercises.

Run with the same interpreter and package as pytest. Pass the JSON destination
first, then pytest's arguments. This is coverage instrumentation, not a timer.
No declarations, data, fitted results or refusal payloads are written.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def main(destination: Path, args: list[str]) -> int:
    import pytest
    from antecedent import prepared

    if sys.getprofile() is not None:
        raise RuntimeError("an existing profiler is active")
    counts: Counter[tuple[str, str, str, str]] = Counter()
    operations = {
        prepared.prepare.__code__: "prepare",
        prepared.estimate.__code__: "estimate",
    }

    def observe(frame, event, result):
        if event != "return":
            return
        operation = operations.get(frame.f_code)
        if operation is None:
            return
        study = result if operation == "prepare" else frame.f_locals.get("study")
        if not isinstance(study, prepared.PreparedAnalysis):
            return
        if result is None:
            status = "raised"
        elif operation == "prepare":
            status = "refused" if study._refused is not None else "prepared"
        else:
            status = "refused" if result.refusal is not None else "executed"
        query = study._declarations.get("query")
        counts[
            operation, type(query).__name__, type(study._engine).__name__, status
        ] += 1

    sys.setprofile(observe)
    try:
        code = pytest.main(args)
    finally:
        sys.setprofile(None)
    rows = [
        dict(
            zip(("operation", "query", "engine", "status"), key, strict=True),
            calls=count,
        )
        for key, count in sorted(counts.items())
    ]
    destination.write_text(
        json.dumps({"pytest_exit": int(code), "calls": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), sys.argv[2:]))
