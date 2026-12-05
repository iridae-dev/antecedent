"""Structural evidence for Rust signatures that do not publish a new computation."""

from __future__ import annotations

import re

_NAME = r"[A-Za-z_][A-Za-z_0-9]*"
_FIELD = rf"(?:{_NAME}|[0-9]+)"
_PROJECTION = re.compile(rf"(?P<borrow>&)?(?P<root>{_NAME})(?:\.{_FIELD})*")
_BINDING = re.compile(rf"let\s+(?P<name>{_NAME})\s*=\s*(?P<value>.+)", re.S)
_PARAMETER = re.compile(rf"(?:mut\s+)?(?P<name>{_NAME})\s*:\s*(?P<type>.+)", re.S)
_SELF = re.compile(r"(?:&\s*(?:'[A-Za-z_][A-Za-z_0-9]*\s*)?)?(?:mut\s+)?self(?:\s*:\s*.+)?")
_TUPLE_CALL = re.compile(
    r"(?P<kind>Ok|Err|Some|(?:std::boxed::|alloc::boxed::)Box::new|(?:std::sync::|alloc::sync::)Arc::clone)"
    r"\s*\((?P<value>.*)\)",
    re.S,
)
_STORED_STRUCT = re.compile(r"Self\s*\{(?P<fields>.*)\}", re.S)
_FILE_READ = re.compile(rf"std::fs::(?P<op>read|read_to_string)\((?P<path>{_NAME}),?\)")
_ARCHIVE_CODEC = re.compile(
    rf"(?:antecedent_io_core|antecedent_io)::"
    rf"(?P<op>artifact_identity|to_cbor)\((?P<value>&?{_NAME}(?:\.{_FIELD})*),?\)"
)
_RETAINED_READ = re.compile(
    rf"(?:antecedent_io_core|antecedent_io)::load_expecting\("
    rf"(?P<bytes>{_NAME}),(?P<binding>{_NAME}),\|(?P<bound>{_NAME})\|"
    rf"(?P<reader>(?:Self|(?:{_NAME}::)*{_NAME})::(?:from_bytes|consume|decode))"
    rf"\((?P<arguments>{_NAME}(?:,{_NAME})*),?\),?\)"
)
_RETAINED_TYPES = {
    "RetainedArtifactIdentity",
    "antecedent_core::RetainedArtifactIdentity",
    "antecedent_io::RetainedArtifactIdentity",
    "antecedent_io_core::RetainedArtifactIdentity",
    "antecedent_io_core::retained_artifact::RetainedArtifactIdentity",
}
_CONTEXT_TYPES = {
    "ExecutionContext",
    "antecedent_core::ExecutionContext",
    "antecedent_core::execution::ExecutionContext",
    "antecedent_core::execution::context::ExecutionContext",
}


def _parts(text: str, *, types: bool = False) -> list[str] | None:
    """Split a restricted Rust fragment on its top-level commas."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    if types:
        pairs[">"] = "<"
    start = 0
    parts: list[str] = []
    for index, token in enumerate(text):
        if token in pairs.values():
            stack.append(token)
        elif token in pairs:
            if token == ">" and index > 0 and text[index - 1] == "-":
                continue
            if not stack or stack.pop() != pairs[token]:
                return None
        elif token == "," and not stack:
            parts.append(text[start:index].strip())
            start = index + 1
    if stack:
        return None
    if tail := text[start:].strip():
        parts.append(tail)
    return parts


def _parameters(params: str) -> dict[str, str]:
    result = {}
    for part in _parts(params, types=True) or []:
        if _SELF.fullmatch(part):
            result["self"] = "self"
        elif match := _PARAMETER.fullmatch(part):
            result[match["name"]] = re.sub(r"\s+", "", match["type"])
    return result


def _projected(expression: str, roots: set[str]) -> bool:
    """A stored value or tuple of stored values, without a computation."""
    expression = expression.strip()
    simple = re.sub(r"\s*(\.|&)\s*", r"\1", expression)
    if match := _PROJECTION.fullmatch(simple):
        return match["root"] in roots
    if match := _TUPLE_CALL.fullmatch(expression):
        return _projected(match["value"].removesuffix(","), roots)
    if expression.startswith("(") and expression.endswith(")"):
        values = _parts(expression[1:-1])
        return bool(values) and all(_projected(value, roots) for value in values)
    return False


def _stored_fields(expression: str, roots: set[str]) -> bool:
    if call := _TUPLE_CALL.fullmatch(expression):
        if call["kind"] not in ("Ok", "Some"):
            return False
        expression = call["value"].strip()
    match = _STORED_STRUCT.fullmatch(expression)
    if match is None:
        return False
    fields = _parts(match["fields"])
    if not fields:
        return False
    for field in fields:
        if field.startswith(".."):
            if not _projected(field[2:], roots):
                return False
            continue
        name, colon, value = field.partition(":")
        if not re.fullmatch(_NAME, name.strip()):
            return False
        value = value if colon else name
        if value.strip() not in {"None", "Option::None"} and not _projected(value, roots):
            return False
    return True


def _archive_operation(expression: str, params: dict[str, str], ret: str) -> str | None:
    flat = re.sub(r"\s+", "", expression)
    bytes_result = re.fullmatch(r"(?:core::result::|std::result::)?Result<(?:alloc::vec::)?Vec<u8>,.+>", ret)
    if match := _FILE_READ.fullmatch(flat):
        path = params.get(match["path"], "")
        if path not in {"&Path", "&std::path::Path", "PathBuf", "std::path::PathBuf"}:
            return None
        if match["op"] == "read" and bytes_result:
            return "reads raw bytes from a filesystem path"
        text_result = re.fullmatch(
            r"(?:core::result::|std::result::)?Result<(?:alloc::string::)?String,.+>", ret,
        )
        if match["op"] == "read_to_string" and text_result:
            return "reads UTF-8 text from a filesystem path"
        return None
    if codec := _ARCHIVE_CODEC.fullmatch(flat):
        if codec["op"] == "artifact_identity" and params.get(codec["value"]) == "&[u8]":
            return "hashes supplied archive bytes for their retained identity"
        if codec["op"] == "to_cbor" and bytes_result and _projected(codec["value"], set(params)):
            return "serializes a stored or supplied value to archive bytes"
        return None
    read = _RETAINED_READ.fullmatch(flat)
    if read is None:
        return None
    binding = params.get(read["binding"], "").lstrip("&")
    if binding not in _RETAINED_TYPES:
        return None
    if params.get(read["bytes"]) not in {"&[u8]", "Vec<u8>", "alloc::vec::Vec<u8>"}:
        return None
    arguments = read["arguments"].split(",")
    # The verified byte argument is the only payload. Other arguments may only
    # constrain replay or provide its separate expected identity.
    if arguments[0] != read["bound"] or read["bound"] in params:
        return None
    roles = _CONTEXT_TYPES | _RETAINED_TYPES
    if all(params.get(argument, "").lstrip("&") in roles for argument in arguments[1:]):
        return "delegates replay through a retained-identity-bound artifact read"
    return None


def classify_consumer(body: str, params: str, ret: str) -> str | None:
    """Explain an exact stored-value projection or confined artifact reader."""
    body = body.strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1].strip()
    statements = body.removesuffix(";").split(";")
    arguments = _parameters(params)
    if not arguments:
        return None
    roots = set(arguments)
    for statement in statements[:-1]:
        match = _BINDING.fullmatch(statement.strip())
        if match is None or not _projected(match["value"], roots):
            return None
        roots.add(match["name"])
    result = statements[-1].strip().removeprefix("return ").strip()
    if _projected(result, roots):
        return "returns stored values or arguments through a direct projection"
    result_type = re.sub(r"\s+", "", ret)
    if (result_type == "Self" or re.search(r"(?:Result|Option)<Self(?:,|>)", result_type)) and (
        _stored_fields(result, roots)
    ):
        return "constructs a carrier using only stored values or arguments"
    if len(statements) == 1:
        return _archive_operation(result, arguments, result_type)
    return None
