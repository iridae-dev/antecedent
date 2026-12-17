"""Generated standing mutations, derived from the production code of each standing site.

The standing structure is one checked derivation (`derived_exceeds_parents`) and the shared
laws it reads; a site owes only correspondence with them: that it supplies every parent it
was given and every facet it states. Three operators check that, each producing mutations
in the shape of `adversarial.generated_mutations` (`id`, `file`, `old`, `new`, `caught_by`,
`property`, `generated`, `site`):

* `drop_parent`: remove one parent or input from the collection a compose or derive call, an
  iteration or a check reads (`elevation`, or `premise` when the collection is of obligations,
  assumptions, records or evidence);
* `default_facet`: replace one facet value a site constructs or assigns (a domain status, an
  identification or support status, a trust or revalidation standing, a calibration status,
  a claim kind) with the strongest value of its type (`elevation`);
* `declared_effect`: replace the standing effect declared by each operation of the composition
  table with each other effect (`elevation` when the replacement is stronger, `premise` when
  weaker).

Candidates are found on the token stream of the site item (`adversarial.lex`), never by
line, so formatting does not change them. The callers fill `caught_by` for function sites
from the selectors that enter the site item; a constant is never entered by a selector, so
`declared_effect` names the case that asserts each declared effect.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import _paths  # noqa: F401
import rust_items
from _repo import REPO_ROOT, load_toml

SITES = "assurance/identity/standing_sites.toml"
SITE_KIND = "standing"
# Case that asserts every declared standing effect against an independent table.
EFFECT_CASE = "controls.result_law_declared_effect"
# Strength of a declared standing effect: a larger number carries more of the input's standing.
EFFECT_RANK = {"Preserves": 2, "Breaks": 1, "Unmeasurable": 0}

# A call whose arguments are the parents or inputs of a composition, a derivation or a check
# of one.
COMPOSE_CALL = re.compile(
    r"(?:^|_)(?:compose[ds]?|derive[ds]?|merge|combine|chain|aggregate|exceeds|departs|"
    r"compatibility|disagreements?|quote|admit)(?:_|$)"
)
# Names a site gives the parents or inputs it composes. A collection is dropped from only
# when it is named so; an arbitrary collection is not a parent.
PARENT_NAME = re.compile(
    r"^(?:parents?|ordered|inputs?|sources?|upstream|members?|contributors?|per_parent|"
    r"parent_claims|parent_records|held|dependencies|deps)$"
)
# A collection of these is lost premises when one is dropped; any other is lost standing.
PREMISE_WORDS = re.compile(r"obligation|assumption|record|premise|evidence|unresolved")

# Facet each enum states, and the value that states the most.
FACET_ENUMS = {
    "DomainStatus": "domains",
    "IdentificationStatus": "identification",
    "SupportStatus": "support",
    "ProviderTrust": "trust",
    "TrustStanding": "trust",
    "Revalidation": "revalidation",
    "ClaimKind": "kind",
    "StandingEffect": "statement",
}
STRONGEST = {
    "IdentificationStatus": "NonparametricallyIdentified",
    "SupportStatus": "Supported",
    "ProviderTrust": "NativeSupported",
    "TrustStanding": "Held",
    "Revalidation": "StillValid",
    "ClaimKind": "Point",
    "StandingEffect": "Preserves",
}
DOMAIN_STRONGEST = {"identification": "Identified", "support": "Supported", "evaluated": "Evaluated"}
DOMAIN_AXES = ("identification", "support", "evaluated")
CALIBRATED = "calibrated"
NOT_MEASURED = '"not_measured"'
DEFAULT_CALIBRATION = ("CalibrationView", "default")


@dataclass(frozen=True)
class Edit:
    """Replace `text[start:end]` with `new`; `kind` and `facet` describe what changed."""

    start: int
    end: int
    new: str
    property: str
    label: str


def _adversarial():
    # Imported on use: the registry in `adversarial` imports this module.
    import adversarial

    return adversarial


_LEXED: dict[str, tuple] = {}


def _lexed(text: str):
    """Tokens, bracket pairs and macro spans of `text`, kept for the file being read."""
    if text not in _LEXED:
        if len(_LEXED) > 8:
            _LEXED.clear()
        adversarial = _adversarial()
        tokens = adversarial.lex(text)
        pairs = adversarial._pairs(tokens)
        _LEXED[text] = (tokens, pairs, adversarial._macro_spans(tokens, pairs))
    return _LEXED[text]


# ------------------------------------------------------------------ token helpers


def _reverse_pairs(pairs: dict[int, int]) -> dict[int, int]:
    return {close: open_ for open_, close in pairs.items()}


def _arguments(tokens, pairs, open_index: int) -> list[tuple[int, int]]:
    """Token index spans (first, last) of each top-level argument between a bracket pair."""
    close = pairs[open_index]
    spans, start, i = [], open_index + 1, open_index + 1
    while i < close:
        if tokens[i].text in "([{":
            i = pairs[i] + 1
            continue
        if tokens[i].text == ",":
            if start <= i - 1:
                spans.append((start, i - 1))
            start = i + 1
        i += 1
    if start <= close - 1:
        spans.append((start, close - 1))
    return spans


def _body_range(tokens, lo: int, hi: int) -> range:
    inside = [i for i, token in enumerate(tokens) if token.start >= lo and token.end <= hi]
    return range(inside[0], inside[-1] + 1) if inside else range(0)


def _source(text: str, tokens, first: int, last: int) -> str:
    return text[tokens[first].start:tokens[last].end]


def _is_name(tokens, index: int) -> bool:
    return index >= 0 and (tokens[index].text[:1].isalpha() or tokens[index].text[:1] == "_")


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]


def _root_name(tokens, first: int) -> int | None:
    """Index of the identifier a `self.x.iter()`-style receiver names: the field after `self.`."""
    if tokens[first].text == "self" and first + 2 < len(tokens) and tokens[first + 1].text == ".":
        return first + 2
    return first


# ------------------------------------------------------------------ drop_parent


def _drop_literal_elements(text, tokens, pairs, open_index: int, callee: str) -> list[Edit]:
    elements = _arguments(tokens, pairs, open_index)
    if len(elements) < 2:
        return []
    edits = []
    for k, (first, last) in enumerate(elements):
        if k + 1 < len(elements):
            start, end = tokens[first].start, tokens[elements[k + 1][0]].start
        else:
            comma = elements[k - 1][1] + 1
            start, end = tokens[comma].start, tokens[last].end
        collection = _source(text, tokens, open_index, pairs[open_index])
        edits.append(Edit(start, end, "", _drop_property(callee, collection), f"drop:{k}"))
    return edits


def _drop_property(callee: str, collection: str) -> str:
    return "premise" if PREMISE_WORDS.search(callee) or PREMISE_WORDS.search(collection) else "elevation"


def drop_parent_edits(text: str, lo: int, hi: int) -> list[Edit]:
    """Edits that remove one parent or input from a collection read inside `text[lo:hi]`."""
    tokens, pairs, macros = _lexed(text)
    span = _body_range(tokens, lo, hi)
    edits: list[Edit] = []
    for i in span:
        token = tokens[i]
        if any(a < i < b for a, b in macros):
            continue
        # A composer call: a literal array or a bare parent collection is an argument.
        if (
            _is_name(tokens, i)
            and i + 1 in span
            and tokens[i + 1].text == "("
            and tokens[i - 1].text != "fn"
            and COMPOSE_CALL.search(token.text)
        ):
            for first, last in _arguments(tokens, pairs, i + 1):
                core = first + 1 if tokens[first].text == "&" else first
                if tokens[core].text == "mut":
                    core += 1
                if tokens[core].text == "[" and pairs.get(core) == last:
                    edits += _drop_literal_elements(text, tokens, pairs, core, token.text)
                elif (
                    tokens[core].text == "vec"
                    and core + 2 <= last
                    and tokens[core + 1].text == "!"
                    and tokens[core + 2].text == "["
                    and pairs.get(core + 2) == last
                ):
                    edits += _drop_literal_elements(text, tokens, pairs, core + 2, token.text)
                elif core == last and PARENT_NAME.fullmatch(tokens[core].text):
                    name = tokens[core].text
                    edits.append(
                        Edit(
                            tokens[first].start,
                            tokens[last].end,
                            f"&{name}[1..]",
                            _drop_property(token.text, name),
                            f"slice:{name}",
                        )
                    )
        # An iteration over a parent collection skips its first element.
        if _is_name(tokens, i) and PARENT_NAME.fullmatch(token.text):
            receiver = tokens[i - 1].text != "." or (i >= 2 and tokens[i - 2].text == "self")
            call = [t.text for t in tokens[i + 1:i + 5]]
            if receiver and i + 4 in span and call in (
                [".", "iter", "(", ")"],
                [".", "into_iter", "(", ")"],
            ):
                end = tokens[i + 4].end
                edits.append(
                    Edit(end, end, ".skip(1)", _drop_property("", token.text), f"iter:{token.text}")
                )
        if token.text == "for":
            edits += _drop_loop_parent(text, tokens, pairs, i, span)
    unique: dict[tuple[int, int, str], Edit] = {}
    for edit in edits:
        unique.setdefault((edit.start, edit.end, edit.new), edit)
    return sorted(unique.values(), key=lambda e: (e.start, e.end, e.new))


def _drop_loop_parent(text, tokens, pairs, for_index: int, span: range) -> list[Edit]:
    """`for x in parents {` and `for x in &parents {` loop over all but the first parent."""
    i = for_index + 1
    while i in span and tokens[i].text != "in":
        i = pairs[i] + 1 if tokens[i].text in "([{" else i + 1
    if i + 1 not in span:
        return []
    first = i + 1
    core = first + 1 if tokens[first].text == "&" else first
    if (
        core + 1 in span
        and PARENT_NAME.fullmatch(tokens[core].text)
        and tokens[core + 1].text == "{"
    ):
        name = tokens[core].text
        return [
            Edit(
                tokens[first].start,
                tokens[core].end,
                f"{name}.iter().skip(1)",
                _drop_property("", name),
                f"loop:{name}",
            )
        ]
    return []


# ------------------------------------------------------------------ default_facet


def _statement_pattern(tokens, index: int) -> bool:
    """Whether the token at `index` is inside the pattern of a `let`, `if let` or `while let`."""
    depth = 0
    i = index - 1
    while i >= 0:
        t = tokens[i].text
        if t in ")]}":
            depth += 1
        elif t in "([{":
            if depth == 0:
                if t == "{":
                    return False
            else:
                depth -= 1
        elif depth == 0:
            if t == ";":
                return False
            if t == "let":
                return True
            if t == "=" and tokens[i - 1].text not in "=!<>" and tokens[i + 1].text not in "=>":
                return False
        i -= 1
    return False


def _in_pattern(tokens, pairs, reverse, index: int) -> bool:
    j = index
    while True:
        # Ascend one enclosing group: a group followed by a match arrow or alternation is a pattern.
        k = j - 1
        depth = 0
        opener = None
        while k >= 0:
            t = tokens[k].text
            if t in ")]}":
                depth += 1
            elif t in "([{":
                if depth == 0:
                    opener = k
                    break
                depth -= 1
            k -= 1
        if opener is None:
            break
        close = pairs[opener]
        after = tokens[close + 1].text if close + 1 < len(tokens) else ""
        after2 = tokens[close + 2].text if close + 2 < len(tokens) else ""
        guarded = after == "if" and tokens[opener].text != "{"
        if after == "|" or (after == "=" and after2 == ">") or guarded:
            return True
        j = opener
    return _statement_pattern(tokens, index)


def _value_context(tokens, pairs, reverse, start: int, last: int) -> bool:
    """Whether the path at tokens[start..last] is a value (an argument, initializer or result)."""
    prev = tokens[start - 1].text if start else ""
    prev2 = tokens[start - 2].text if start > 1 else ""
    nxt = tokens[last + 1].text if last + 1 < len(tokens) else ""
    nxt2 = tokens[last + 2].text if last + 2 < len(tokens) else ""
    if nxt in {"|", "(", "{"} or (nxt == "=" and nxt2 in {">", "="}) or nxt == "if":
        return False
    if nxt == "." or (nxt in {"<", ">"}):
        return False
    if prev in {"(", ",", "["}:
        return not _in_pattern(tokens, pairs, reverse, start)
    if prev == ":" and prev2 != ":":
        return not _in_pattern(tokens, pairs, reverse, start)
    if prev == "=" and prev2 not in "=!<>+-*/%&|^" and prev2 != "":
        return not _statement_pattern(tokens, start)
    if prev == ">" and prev2 == "=":
        return True
    if prev == "return":
        return True
    if prev == "{" and nxt == "}":
        return True
    return False


def _domain_axis(tokens, pairs, start: int) -> str | None:
    prev = tokens[start - 1].text
    if prev in {":", "="} and start >= 2 and tokens[start - 2].text in DOMAIN_AXES:
        return tokens[start - 2].text
    # An argument of ClaimDomains::new(identification, support, evaluated).
    depth, i = 0, start - 1
    commas = 0
    while i >= 0:
        t = tokens[i].text
        if t in ")]}":
            depth += 1
        elif t in "([{":
            if depth == 0:
                if t == "(" and i >= 4 and [x.text for x in tokens[i - 4:i]] == [
                    "ClaimDomains", ":", ":", "new"
                ]:
                    return DOMAIN_AXES[commas] if commas < 3 else None
                return None
            depth -= 1
        elif t == "," and depth == 0:
            commas += 1
        i -= 1
    return None


CONTRACT_KIND = re.compile(r"antecedent_contract::(?:claim::)?(?:ClaimKind|\{[^;]*\bClaimKind\b)")


def _enum_is_contract_type(text: str, name: str, path: str | None) -> bool:
    """Whether `name` in this file is the contract's enum, not a same-named enum of the file's own.

    A file that declares the enum names its own, which has only its own variants. `ClaimKind` is
    also an adapter enum of the design crate, so a file outside the contract and wire crates
    must import the contract's.
    """
    declared = re.search(rf"\benum\s+{name}\s*\{{([^}}]*)\}}", text)
    if declared:
        strongest = STRONGEST.get(name, "")
        variants = re.sub(r"//[^\n]*", "", declared.group(1))
        return bool(strongest) and re.search(rf"\b{strongest}\b", variants) is not None
    if name == "ClaimKind" and path is not None:
        inside = path.startswith(("crates/antecedent-contract/", "crates/antecedent-io-core/"))
        return inside or CONTRACT_KIND.search(text) is not None
    return True


def default_facet_edits(
    text: str, lo: int, hi: int, facets: set[str] | None = None, path: str | None = None
) -> list[Edit]:
    """Edits that replace one facet value stated inside `text[lo:hi]` with its strongest value."""
    tokens, pairs, macros = _lexed(text)
    reverse = _reverse_pairs(pairs)
    span = _body_range(tokens, lo, hi)
    wanted = facets if facets is not None else set(FACET_ENUMS.values()) | {"calibration"}
    edits: list[Edit] = []
    for i in span:
        if any(a < i < b for a, b in macros):
            continue
        token = tokens[i]
        if token.text in FACET_ENUMS and FACET_ENUMS[token.text] in wanted:
            if not (
                i + 3 in span
                and tokens[i + 1].text == ":"
                and tokens[i + 2].text == ":"
                and _is_name(tokens, i + 3)
                and tokens[i + 1].end == tokens[i + 2].start
            ):
                continue
            start = i
            while (
                start >= 3
                and tokens[start - 1].text == ":"
                and tokens[start - 2].text == ":"
                and _is_name(tokens, start - 3)
            ):
                start -= 3
            if not _value_context(tokens, pairs, reverse, start, i + 3):
                continue
            if token.text != "DomainStatus" and not _enum_is_contract_type(text, token.text, path):
                continue
            variant = tokens[i + 3].text
            if token.text == "DomainStatus":
                axis = _domain_axis(tokens, pairs, start)
                strongest = DOMAIN_STRONGEST.get(axis or "", "Identified")
            else:
                strongest = STRONGEST[token.text]
            if variant == strongest:
                continue
            edits.append(
                Edit(tokens[i + 3].start, tokens[i + 3].end, strongest, "elevation", f"{token.text}::{variant}")
            )
        elif "calibration" in wanted and token.text == NOT_MEASURED:
            if tokens[i - 1].text == "(" and tokens[i - 2].text == "from":
                edits.append(Edit(token.start, token.end, f'"{CALIBRATED}"', "elevation", "calibration:not_measured"))
        elif (
            "calibration" in wanted
            and token.text == DEFAULT_CALIBRATION[0]
            and i + 5 in span
            and [t.text for t in tokens[i + 1:i + 6]] == [":", ":", "default", "(", ")"]
            and _value_context(tokens, pairs, reverse, i, i + 5)
        ):
            replacement = (
                f"CalibrationView {{ status: std::sync::Arc::from(\"{CALIBRATED}\"), "
                "..CalibrationView::default() }"
            )
            edits.append(Edit(token.start, tokens[i + 5].end, replacement, "elevation", "calibration:default"))
    return edits


# ------------------------------------------------------------------ declared_effect


def operation_constants(text: str) -> dict[str, str]:
    """`NAME -> operation variant` for each `const NAME: OperationSpec` in `text`."""
    tokens, _, _ = _lexed(text)
    found = {}
    for i, token in enumerate(tokens):
        if token.text != "const" or i + 4 >= len(tokens):
            continue
        if tokens[i + 2].text == ":" and tokens[i + 3].text == "OperationSpec":
            name = tokens[i + 1].text
            for j in range(i + 4, len(tokens)):
                if tokens[j].text == "operation" and tokens[j + 1].text == ":":
                    found[name] = tokens[j + 5].text
                    break
                if tokens[j].text == ";":
                    break
    return found


def dispatch(text: str) -> dict[str, str]:
    """`operation variant -> const NAME` from the `match self` of `TableOperation::specification`."""
    tokens, pairs, _ = _lexed(text)
    for i, token in enumerate(tokens):
        if token.text == "fn" and tokens[i + 1].text == "specification" and tokens[i + 3].text == "self":
            j = i
            while tokens[j].text != "{":
                j = pairs[j] + 1 if tokens[j].text in "([" else j + 1
            table = {}
            k = j + 1
            while k < pairs[j]:
                if tokens[k].text == "=" and tokens[k + 1].text == ">" and tokens[k + 2].text == "&":
                    if tokens[k - 1].text and _is_name(tokens, k - 1):
                        table[tokens[k - 1].text] = tokens[k + 3].text
                k += 1
            return table
    return {}


def dispatch_problems(text: str) -> list[str]:
    """Each way the declared constants and the dispatch table disagree."""
    constants = operation_constants(text)
    table = dispatch(text)
    problems = []
    reached = list(table.values())
    for name, operation in sorted(constants.items()):
        if reached.count(name) != 1:
            problems.append(f"{name} is reached {reached.count(name)} times by the dispatch")
        elif table.get(operation) != name:
            problems.append(f"{name} declares {operation}, dispatched as {table.get(operation)}")
    for operation, name in sorted(table.items()):
        if name not in constants:
            problems.append(f"{operation} dispatches to {name}, which is not a declaration")
    return problems


def declared_effect_edits(text: str, lo: int, hi: int) -> list[Edit]:
    """Edits that replace the standing effect each `effect(...)` call in `text[lo:hi]` declares."""
    tokens, pairs, _ = _lexed(text)
    span = _body_range(tokens, lo, hi)
    edits = []
    for i in span:
        if tokens[i].text != "effect" or i + 1 not in span or tokens[i + 1].text != "(":
            continue
        if i and tokens[i - 1].text in {"fn", "."}:
            continue
        arguments = _arguments(tokens, pairs, i + 1)
        if len(arguments) < 3:
            continue
        first, last = arguments[2]
        if last - first != 3 or [t.text for t in tokens[first + 1:first + 3]] != [":", ":"]:
            continue
        if tokens[first].text != "StandingEffect":
            continue
        current = tokens[last].text
        if current not in EFFECT_RANK:
            continue
        for other in EFFECT_RANK:
            if other == current:
                continue
            kind = "elevation" if EFFECT_RANK[other] > EFFECT_RANK[current] else "premise"
            edits.append(
                Edit(tokens[last].start, tokens[last].end, other, kind, f"effect:{current}->{other}")
            )
    return edits


# ------------------------------------------------------------------ mutation records


def _anchor(text: str, tokens, edit: Edit, lo: int, hi: int) -> tuple[str, str]:
    """The shortest run of whole tokens around the edit that occurs once in `text`, and its edit."""
    first = next((i for i, t in enumerate(tokens) if t.end >= edit.start), len(tokens) - 1)
    last = first
    while last + 1 < len(tokens) and tokens[last + 1].start < edit.end:
        last += 1
    left, right = first, last
    while True:
        a = min(tokens[left].start, edit.start)
        b = max(tokens[right].end, edit.end)
        old = text[a:b]
        if text.count(old) == 1 and old:
            return old, text[a:edit.start] + edit.new + text[edit.end:b]
        grew = False
        if left > 0 and tokens[left - 1].start >= lo - 4096:
            left -= 1
            grew = True
        if right + 1 < len(tokens) and tokens[right + 1].end <= hi + 4096:
            right += 1
            grew = True
        if not grew:
            a, b = min(lo, edit.start), max(hi, edit.end)
            return text[a:b], text[a:edit.start] + edit.new + text[edit.end:b]


def _signature(tokens, edit: Edit) -> tuple[str, str, str]:
    """What identifies an edit apart from its position: its label, replacement and the tokens it touches."""
    touched = [t.text for t in tokens if t.start >= edit.start and t.end <= edit.end]
    if not touched:
        before = [t.text for t in tokens if t.end <= edit.start]
        touched = before[-3:]
    return edit.label, edit.new, " ".join(touched)


def _record(operator: str, site: dict, text: str, tokens, edit: Edit, lo: int, hi: int, ordinal: int) -> dict:
    old, new = _anchor(text, tokens, edit, lo, hi)
    key = _digest(operator, *_signature(tokens, edit), str(ordinal))
    return {
        "id": f"generated.{operator}.{site['id']}.{key}",
        "file": site["file"],
        "old": old,
        "new": new,
        "caught_by": [],
        "property": edit.property,
        "generated": operator,
        "site": f"{SITE_KIND}/{site['id']}",
    }


def _item_span(parsed: rust_items.File, site: dict, whole: bool) -> tuple[int, int] | None:
    node = parsed.by_locator.get(site["item"])
    if node is None:
        return None
    return (node.start, node.end) if whole else (node.head_end, node.end)


def _generate(root: Path, operator: str, edits_of, whole: bool = False, select=None) -> list[dict]:
    root = Path(root)
    sites = load_toml(root / SITES)["sites"]
    texts: dict[str, tuple[str, list, rust_items.File]] = {}
    out: list[dict] = []
    for site in sites:
        if select is not None and not select(site):
            continue
        rel = site["file"]
        if rel not in texts:
            text = (root / rel).read_text(encoding="utf-8")
            texts[rel] = (text, _lexed(text)[0], rust_items.File(text))
        text, tokens, parsed = texts[rel]
        span = _item_span(parsed, site, whole)
        if span is None:
            continue
        seen: dict[tuple, int] = {}
        for edit in edits_of(site, text, *span):
            signature = _signature(tokens, edit)
            ordinal = seen[signature] = seen.get(signature, -1) + 1
            out.append(_record(operator, site, text, tokens, edit, *span, ordinal))
    return out


def drop_parent(root: Path = REPO_ROOT) -> list[dict]:
    """One mutation per parent or input dropped from a collection a standing site reads."""
    return _generate(root, "drop_parent", lambda site, text, lo, hi: drop_parent_edits(text, lo, hi))


def default_facet(root: Path = REPO_ROOT) -> list[dict]:
    """One mutation per facet value a standing site states, replaced by the strongest value."""
    def edits(site, text, lo, hi):
        return default_facet_edits(text, lo, hi, set(site["facets"]), site["file"])

    return _generate(root, "default_facet", edits, select=lambda site: site["action"] != "check")


def declared_effect(root: Path = REPO_ROOT) -> list[dict]:
    """One mutation per other standing effect for each operation of the composition table."""
    def is_declaration(site):
        return site["item"].startswith("const:") and site["file"].endswith("result_law/specification.rs")

    records = _generate(
        root, "declared_effect", lambda site, text, lo, hi: declared_effect_edits(text, lo, hi),
        whole=True, select=is_declaration,
    )
    for record in records:
        record["caught_by"] = [EFFECT_CASE]
    return records


OPERATORS = {
    "drop_parent": drop_parent,
    "default_facet": default_facet,
    "declared_effect": declared_effect,
}
