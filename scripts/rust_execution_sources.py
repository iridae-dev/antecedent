"""Resolve a public Rust execution entry to its exact rustdoc definition span.

Regenerate the scoped Rustdoc JSON with gate_public_api.py before generating
the index. An index only verifies source bodies from the generation tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from gate_public_api import Lister

INDEX = Path("engineering/rust_execution_sources.json")


@dataclass(frozen=True)
class Definition:
    """Compiler location for an executable declaration. Item IDs are document-local."""

    crate: str
    item_id: str
    name: str
    canonical_path: str
    impl_owner: str | None
    impl_id: str | None
    source: str
    begin: tuple[int, int]
    end: tuple[int, int]
    item_sha256: str | None = None
    source_sha256: str | None = None

    @property
    def start_line(self) -> int:
        return self.begin[0]

    @property
    def end_line(self) -> int:
        return self.end[0]

    def text(self, root: Path) -> str:
        data = self._read_source(root)
        if self.source_sha256 is not None and _text_digest(data) != self.source_sha256:
            raise ValueError(f"stale Rust source {self.source}: regenerate its source index")
        return self._extract(data)

    def _read_source(self, root: Path) -> str:
        root = root.resolve()
        path = (root / self.source).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Rust definition outside source tree: {self.source}")
        return path.read_text(encoding="utf-8")

    def _extract(self, data: str) -> str:
        lines = data.splitlines(keepends=True)
        start, start_col = self.begin
        end, end_col = self.end
        if not (1 <= start <= end <= len(lines) and 1 <= start_col <= len(lines[start - 1])
                and 1 <= end_col <= len(lines[end - 1]) + 1
                and self.begin < self.end):
            raise ValueError(f"invalid or stale Rust definition span: {self.source}:{start}")
        if start == end:
            text = lines[start - 1][start_col - 1:end_col - 1]
        else:
            text = "".join([lines[start - 1][start_col - 1:], *lines[start:end - 1],
                            lines[end - 1][:end_col - 1]])
        if self.item_sha256 is not None and _text_digest(text) != self.item_sha256:
            raise ValueError(f"stale Rust definition {self.canonical_path}: regenerate its source index")
        return text


def _position(value: object) -> bool:
    return (isinstance(value, list) and len(value) == 2
            and all(type(part) is int and part > 0 for part in value))


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class RustExecutionSources:
    """Full public paths, canonical Rust paths, and unambiguous re-export names.

    Lookup reports all matching definitions. A leaf name by itself is never a key,
    and distinct item IDs with identical names stay distinct, even in the same file.
    """

    def __init__(self) -> None:
        self._definitions: dict[str, set[Definition]] = defaultdict(set)

    @classmethod
    def from_checkout(cls, root: Path) -> RustExecutionSources:
        """Use the generated snapshot; a fixture without a snapshot has no claims."""
        path = root / INDEX
        return cls.read(path) if path.is_file() else cls()

    @classmethod
    def from_directory(cls, directory: Path, crates: tuple[str, ...] = ()) -> RustExecutionSources:
        answer = cls()
        files = ([directory / f"{crate.replace('-', '_')}.json" for crate in crates]
                 if crates else sorted(directory.glob("antecedent*.json")))
        for path in files:
            index = cls.from_rustdoc(path.stem, json.loads(path.read_text(encoding="utf-8")))
            for name, definitions in index._definitions.items():
                answer._definitions[name].update(definitions)
        return answer

    @classmethod
    def from_rustdoc(cls, crate: str, document: dict) -> RustExecutionSources:
        crate = crate.replace("-", "_")
        lister = Lister(document)
        lister.walk()
        if lister.index[str(document["root"])]["name"] != crate:
            raise ValueError(f"Rustdoc document is not for {crate}")
        answer = cls()

        def names(item_id: str) -> tuple[str, ...]:
            paths = lister.found.get(item_id, [])
            lexical = lister.paths.get(item_id, {}).get("path")
            if lexical:
                return tuple(dict.fromkeys([*sorted(paths), "::".join(lexical)]))
            return tuple(sorted(set(paths)))

        def add(item: dict, paths: tuple[str, ...], owner: str | None = None,
                impl_id: str | None = None) -> None:
            span = item.get("span") or {}
            if (not paths or item.get("crate_id") != 0
                    or not item["inner"].get("function", {}).get("has_body")
                    or not str(span.get("filename", "")).endswith(".rs")
                    or not _position(span.get("begin")) or not _position(span.get("end"))):
                return
            definition = Definition(crate, str(item["id"]), item["name"], paths[0], owner, impl_id,
                                    span["filename"], tuple(span["begin"]), tuple(span["end"]))
            for path in paths:
                answer._definitions[path].add(definition)

        for item_id, item in lister.index.items():
            if item.get("crate_id") != 0:
                continue
            if item_id in lister.found:
                paths = names(item_id)
                add(item, paths)
                for member_id in item["inner"].get("trait", {}).get("items", ()):
                    member = lister.index.get(str(member_id))
                    if member is not None:
                        add(member, tuple(f"{path}::{member['name']}" for path in paths), paths[0])
            imp = item["inner"].get("impl")
            if (imp is None or imp.get("blanket_impl") is not None or imp.get("is_synthetic")
                    or imp.get("is_negative")):
                continue
            owner = imp["for"].get("resolved_path", {})
            owner_id = str(owner.get("id"))
            if owner_id not in lister.found:
                continue
            owner_paths = names(owner_id)
            args = lister.rargs(owner.get("args"))
            specialized = tuple(f"{path}{args}" for path in owner_paths)
            trait = imp.get("trait")
            if trait is not None:
                trait_name = lister.path_name(trait["id"], trait["path"])
                prefixes = tuple(f"<{path} as {trait_name}>" for path in specialized)
            else:
                prefixes = specialized
            for member_id in imp["items"]:
                member = lister.index.get(str(member_id))
                if member is not None and (trait is not None or member.get("visibility") == "public"):
                    add(member, tuple(f"{path}::{member['name']}" for path in prefixes),
                        specialized[0], str(item_id))
        return answer

    def resolve(self, canonical_path: str, *, source: str | None = None) -> tuple[Definition, ...]:
        """Return exact candidates, optionally restricted to the supplied defining file."""
        candidates = self._definitions.get(canonical_path, ())
        return tuple(sorted((d for d in candidates if source is None or d.source == source),
                            key=lambda d: (d.source, d.begin, d.end, d.crate, d.item_id)))

    def render(self, root: Path) -> str:
        """Serialize a deterministic symbol index. Definitions are content-bound once."""
        definitions = sorted({d for rows in self._definitions.values() for d in rows},
                             key=lambda d: (d.canonical_path, d.source, d.begin, d.end, d.item_id))
        slots = {}
        rows = []
        sources: dict[str, tuple[str, str]] = {}
        for definition in definitions:
            if definition.source not in sources:
                data = definition._read_source(root)
                sources[definition.source] = data, _text_digest(data)
            data, source_digest = sources[definition.source]
            text = definition._extract(data)
            if re.search(r"\bfn\s+(?:r#)?" + re.escape(definition.name) + r"\b", text) is None:
                # Macro expansion can attribute a generated item to its invocation site.
                continue
            slots[definition] = len(rows)
            rows.append(asdict(replace(definition, item_sha256=_text_digest(text),
                                       source_sha256=source_digest)))
        aliases = {path: sorted(slots[d] for d in candidates if d in slots)
                   for path, candidates in self._definitions.items()}
        aliases = {path: row for path, row in aliases.items() if row}
        return json.dumps({"schema": 1, "definitions": rows, "paths": aliases},
                          sort_keys=True, separators=(",", ":")) + "\n"

    @classmethod
    def read(cls, path: Path) -> RustExecutionSources:
        """Read a generated index without rustdoc or Cargo on the consuming machine."""
        wire = json.loads(path.read_text(encoding="utf-8"))
        if wire.get("schema") != 1:
            raise ValueError(f"unsupported Rust source index: {path}")
        definitions = []
        for row in wire["definitions"]:
            if (not _position(row["begin"]) or not _position(row["end"])
                    or not all(re.fullmatch(r"[0-9a-f]{64}", row[key] or "")
                               for key in ("item_sha256", "source_sha256"))):
                raise ValueError(f"malformed Rust definition in {path}")
            definitions.append(Definition(**(row | {"begin": tuple(row["begin"]), "end": tuple(row["end"])})))
        answer = cls()
        for name, slots in wire["paths"].items():
            if not all(type(slot) is int and 0 <= slot < len(definitions) for slot in slots):
                raise ValueError(f"malformed Rust source reference for {name}")
            answer._definitions[name].update(definitions[slot] for slot in slots)
        return answer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--rustdoc-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crate", action="append", default=[])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = RustExecutionSources.from_directory(args.rustdoc_dir, tuple(args.crate)).render(args.root)
    if args.check:
        return int(not args.output.is_file() or args.output.read_text(encoding="utf-8") != data)
    args.output.write_text(data, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
