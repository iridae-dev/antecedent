"""One index of what a formal check reference can name, shared by every reader.

A check reference is `<kind>:<name>`:

* `adversarial:<case id>`: a case of assurance/adversarial/adversarial_campaign.toml;
* `assurance:<record id>`: a record of assurance/proof_records.toml;
* `kani:<harness>`: a function under `#[kani::proof]` in assurance/proofs/kani/src;
* `aeneas:<theorem>`: a theorem declared in assurance/proofs/rust/AntecedentRust;
* `unit:<file>::<test fn>`: a `#[test]` function in a Rust file.

The site inventories, the operation records and the adversarial campaign resolve references
and parse Rust items through this module, so a reference means the same thing everywhere.
"""

from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path
_assurance_here = _assurance_path(__file__).resolve()
_assurance_root = _assurance_here.parents[2] if _assurance_here.parent.name in {"measurement", "verification", "identity"} else _assurance_here.parents[1]
for _assurance_rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    _assurance_entry = str(_assurance_root / _assurance_rel)
    if _assurance_entry not in _assurance_sys.path:
        _assurance_sys.path.append(_assurance_entry)


import re
from pathlib import Path

import rust_items
from _repo import load_toml

CAMPAIGN = Path("assurance/adversarial/adversarial_campaign.toml")
RECORDS = Path("assurance/proof_records.toml")
KANI = Path("assurance/proofs/kani/src")
AENEAS = Path("assurance/proofs/rust/AntecedentRust")
KINDS = ("adversarial", "aeneas", "assurance", "kani", "unit")


def kani_harnesses(root: Path) -> set[str]:
    """Names of the functions declared under `#[kani::proof]`."""
    names: set[str] = set()
    for path in (root / KANI).glob("*.rs"):
        names |= set(re.findall(r"#\[kani::proof\][^{]*?fn\s+(\w+)", path.read_text(encoding="utf-8"), re.S))
    return names


def aeneas_theorems(root: Path) -> set[str]:
    """Fully qualified theorems of the hand-written proofs about the translated Rust."""
    names: set[str] = set()
    for path in (root / AENEAS).glob("*.lean"):
        text = re.sub(r"/-.*?-/|--[^\n]*", " ", path.read_text(encoding="utf-8"), flags=re.S)
        spaces = re.findall(r"^namespace\s+([\w.]+)", text, re.M)
        prefix = f"{spaces[0]}." if len(spaces) == 1 else ""
        for name in re.findall(r"^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+)?theorem\s+([\w.']+)", text, re.M):
            names.add(prefix + name)
    return names


def unit_test_exists(root: Path, rel: str, test: str) -> bool:
    unit = root / rel
    return unit.is_file() and re.search(
        rf"#\[test\][^{{]*?fn\s+{re.escape(test)}\b", unit.read_text(encoding="utf-8"), re.S
    ) is not None


class Index:
    """The names a check reference can resolve to, and the parsed Rust files, for one tree."""

    def __init__(self, root: Path, campaign: dict | None = None, records: dict | None = None):
        self.root = root
        self._campaign = campaign
        self._records = records
        self._known: dict[str, set[str]] = {}
        self._parsed: dict[str, rust_items.File | None] = {}

    @property
    def campaign(self) -> dict:
        if self._campaign is None:
            self._campaign = load_toml(self.root / CAMPAIGN)
        return self._campaign

    @property
    def records(self) -> dict:
        if self._records is None:
            self._records = load_toml(self.root / RECORDS)
        return self._records

    def names(self, kind: str) -> set[str]:
        """Every name a reference of `kind` (other than `unit`) can carry."""
        if kind not in self._known:
            self._known[kind] = {
                "adversarial": lambda: {case["id"] for case in self.campaign.get("cases", [])},
                "assurance": lambda: {record["id"] for record in self.records.get("records", [])},
                "kani": lambda: kani_harnesses(self.root),
                "aeneas": lambda: aeneas_theorems(self.root),
            }[kind]()
        return self._known[kind]

    def problem(self, reference: str, kinds: tuple[str, ...] = KINDS) -> str | None:
        """Why `reference` does not resolve, or None when it does. Kinds outside `kinds` are unknown."""
        kind, _, name = reference.partition(":")
        if kind not in kinds:
            return "has an unknown check kind"
        if kind == "unit":
            rel, _, test = name.rpartition("::")
            return None if unit_test_exists(self.root, rel, test) else "names no #[test] fn"
        return None if name in self.names(kind) else "does not exist"

    def parsed(self, rel: str) -> rust_items.File | None:
        """The parsed Rust file, or None when it is missing or does not parse."""
        if rel not in self._parsed:
            path = self.root / rel
            try:
                self._parsed[rel] = rust_items.File(path.read_text(encoding="utf-8")) if path.is_file() else None
            except rust_items.ParseError:
                self._parsed[rel] = None
        return self._parsed[rel]

    def item_problem(self, rel: str, locator: str) -> str | None:
        """Why the Rust item `locator` is not in `rel`, or None when it is."""
        if not (self.root / rel).is_file():
            return f"no file {rel}"
        source = self.parsed(rel)
        if source is None:
            return f"{rel} does not parse"
        if source.digest(locator, "full") is None:
            return f"no Rust item {locator} in {rel}"
        return None
