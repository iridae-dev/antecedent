#!/usr/bin/env python3
"""The carry span of an evidence record: one judgment over earn to target, never a chain.

A record is earned at one commit. Carrying it forward records one span: `from` is the earn,
`to` is the commit and fingerprint the record is claimed current at, `kind` says how the claim
is held (`output_equivalent`: a rerun reproduced the earned digest; `judgment`: a written
review of the inputs that changed). A new carry replaces the span's end; it never appends. A
judgment covers the whole of earn to target: the reviewed fingerprint is computed over the
record's own manifest, so it holds every input that changed since the earn, and the span lists
those inputs as `covers` so it can be reviewed.

A span is a table with these fields:

    kind          output_equivalent | judgment
    from_commit   commit of the earn (absent on a span migrated from fingerprints alone)
    from_fingerprint
    to_commit     commit the span ends at (absent on a span migrated from a ledger without one)
    to_fingerprint
    reason, author
    input_scope   "manifest" for a judgment over the projected inputs
    covers        the changed inputs the judgment covers, as the manifest checker names them
    owes          "span_judgment": a span that is its own earn and owes one judgment over earn
                  to the tip; it clears nothing until it is re-judged

Migration of the earlier chain shape:

    python3 scripts/carry_spans.py migrate --dry-run   report, over the real records, how many
                                                       collapse, owe a span judgment, or stay
    python3 scripts/carry_spans.py migrate --write     rewrite the records (verification and
                                                       measurement) to the span shape

A chain whose links are all `output_equivalent` collapses to one `output_equivalent` span: each
link proved the same earned digest. A single judgment is already a span from the earn: it keeps its
reason, and its end commit is recovered from git (the earliest commit that introduced its
fingerprint in the file); without one it owes. A longer chain containing a judgment is never
collapsed by joining its reasons; its span ends at its earn and owes a span judgment. No record is dropped.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys as _sys
from pathlib import Path as _Path

_root = _Path(__file__).resolve().parents[1]
for _rel in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity"):
    if str(_root / _rel) not in _sys.path:
        _sys.path.append(str(_root / _rel))

from pathlib import Path  # noqa: E402

KINDS = ("output_equivalent", "judgment")
OWES = "span_judgment"
REQUIRED = ("kind", "from_fingerprint", "to_fingerprint", "reason", "author")
ORDER = ("kind", "from_commit", "from_fingerprint", "to_commit", "to_fingerprint", "reason", "author",
         "input_scope", "covers", "owes")
FINGERPRINT = re.compile(r"[0-9a-f]{64}")
OWED_AUTHOR = "carry migration"
OWED_REASON = ("owes a span judgment: the earlier carries were a chain with a judgment in it, "
               "so the pass is judged once over earn to tip")


def make_span(kind: str, from_fingerprint: str, to_fingerprint: str, reason: str, author: str, *,
              from_commit: str | None = None, to_commit: str | None = None,
              input_scope: str | None = None, covers: list[str] | None = None,
              owes: str | None = None) -> dict:
    """A span with only the fields that are set."""
    values = {"kind": kind, "from_commit": from_commit, "from_fingerprint": from_fingerprint,
              "to_commit": to_commit, "to_fingerprint": to_fingerprint, "reason": reason,
              "author": author, "input_scope": input_scope,
              "covers": None if covers is None else sorted(set(covers)), "owes": owes}
    return {key: values[key] for key in ORDER if values[key] is not None}


def owing_span(fingerprint: str, commit: str | None) -> dict:
    """The span of a chain that holds a judgment: it ends at its earn and owes one judgment."""
    return make_span("judgment", fingerprint, fingerprint, OWED_REASON, OWED_AUTHOR,
                     from_commit=commit, to_commit=commit, owes=OWES)


def text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def valid_span(span: object) -> bool:
    """The shape of a span alone; what it must say about its record is the reader's check."""
    if not isinstance(span, dict) or set(span) - set(ORDER) or any(key not in span for key in REQUIRED):
        return False
    kind = span["kind"]
    if (kind not in KINDS
            or not all(text(span[key]) for key in ("reason", "author"))
            or not all(isinstance(span[key], str) and FINGERPRINT.fullmatch(span[key])
                       for key in ("from_fingerprint", "to_fingerprint"))
            or not all(text(span[key]) for key in ("from_commit", "to_commit") if key in span)):
        return False
    if kind == "output_equivalent":
        return not {"input_scope", "covers", "owes"} & set(span)
    if "input_scope" in span and span["input_scope"] != "manifest":
        return False
    if "covers" in span and not (isinstance(span["covers"], list) and all(text(item) for item in span["covers"])):
        return False
    if "owes" in span:
        return (span["owes"] == OWES and span["from_fingerprint"] == span["to_fingerprint"]
                and "covers" not in span)
    return True


def owes_judgment(span: object) -> bool:
    return isinstance(span, dict) and span.get("owes") == OWES


def render_span(span: dict) -> str:
    return "{ " + ", ".join(f"{key} = {json.dumps(span[key])}" for key in ORDER if key in span) + " }"


def head_commit(root: Path) -> str:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, text=True, capture_output=True)
    return done.stdout.strip() or "unknown"


# --------------------------------------------------------------------------
# Migration of the earlier chain shape
# --------------------------------------------------------------------------

LEGACY_FIELDS = ("kind", "from_fingerprint", "to_fingerprint", "reason", "author")
OUTPUT_DIGEST = re.compile(r"v2:[0-9a-f]{64}")


def legacy_chain_valid(chain: object, fingerprint: str | None) -> bool:
    """The earlier verification chain rules: connected links ending in the record's own earn."""
    if not isinstance(chain, list) or not chain:
        return False
    earned = current = None
    for entry in chain:
        if (not isinstance(entry, dict) or set(entry) - {"input_scope"} != set(LEGACY_FIELDS)
                or not all(isinstance(value, str) and value.strip() for value in entry.values())
                or entry["kind"] not in KINDS
                or not all(FINGERPRINT.fullmatch(entry[key]) for key in ("from_fingerprint", "to_fingerprint"))
                or (current is not None and entry["from_fingerprint"] != current)):
            return False
        earned = entry["from_fingerprint"] if earned is None else earned
        current = entry["to_fingerprint"]
        if entry["kind"] == "output_equivalent":
            earned = current
    return earned == fingerprint


def introduced_in(root: Path, path: str, text: str) -> str | None:
    """The earliest commit whose change to `path` introduced `text`, or None when git has none."""
    done = subprocess.run(["git", "log", "-S" + text, "--format=%H", "--", path], cwd=root,
                          text=True, capture_output=True)
    commits = done.stdout.split() if done.returncode == 0 else []
    return commits[-1] if commits else None


def single_judgment(chain: list, earn_fingerprint: str, earn_commit: str | None, resolve) -> dict | None:
    """A one-link judgment chain is already a span from the earn. Its end commit is recovered
    with `resolve(to_fingerprint)`; None when none can be, and the caller then owes a judgment."""
    link = chain[0]
    if len(chain) != 1 or link["kind"] != "judgment" or link["from_fingerprint"] != earn_fingerprint:
        return None
    commit = resolve(link["to_fingerprint"]) if resolve else None
    if not commit:
        return None
    return make_span("judgment", link["from_fingerprint"], link["to_fingerprint"], link["reason"],
                     link["author"], from_commit=earn_commit, to_commit=commit,
                     input_scope=link.get("input_scope"))


def migrate_verification(record: dict, resolve=None) -> tuple[str, dict | None]:
    """(outcome, span) for one verification record: outcome is `untouched`, `collapsed`, `kept`
    (a single judgment, already a span), `owing` or `invalid` (a chain the earlier rules do not
    accept: left as it is)."""
    chain = record.get("carry")
    if not chain or isinstance(chain, dict):
        return "untouched", None
    fingerprint = record.get("fingerprint")
    if not legacy_chain_valid(chain, fingerprint):
        return "invalid", None
    if all(entry["kind"] == "output_equivalent" for entry in chain):
        digest = record.get("output_digest")
        if isinstance(digest, str) and OUTPUT_DIGEST.fullmatch(digest):
            return "collapsed", make_span(
                "output_equivalent", chain[0]["from_fingerprint"], chain[-1]["to_fingerprint"],
                chain[-1]["reason"], chain[-1]["author"], to_commit=record.get("commit"))
    if span := single_judgment(chain, fingerprint, record.get("commit"), resolve):
        return "kept", span
    # A longer chain with a judgment in it, a single judgment whose end commit cannot be
    # recovered, or an equivalence with no digest to prove it against.
    return "owing", owing_span(fingerprint, record.get("commit"))


def migrate_measurement(row: dict, earn_commit: str | None, resolve=None) -> tuple[str, dict | None]:
    """(outcome, span) for one measurement ledger row. Every ledger link is a judgment: a single
    one is kept as a span, a longer chain owes."""
    chain = row.get("chain")
    if "carry" in row or not chain:
        return "untouched", None
    if span := single_judgment(chain, chain[0]["from_fingerprint"], earn_commit, resolve):
        return "kept", span
    return "owing", owing_span(chain[0]["from_fingerprint"], earn_commit)


def migrate_records(root: Path, *, write: bool) -> dict[str, dict[str, int]]:
    """Convert the verification records and the measurement judgment ledger; count each outcome."""
    import measurement_judgments as judgments
    import verification_records as ledger
    from _repo import load_toml

    counts = {"verification": {}, "measurement": {}}
    records = ledger.load_records(root)
    resolve = lambda fingerprint: introduced_in(root, ledger.RECORDS, fingerprint)  # noqa: E731
    for record in records.values():
        outcome, span = migrate_verification(record, resolve)
        counts["verification"][outcome] = counts["verification"].get(outcome, 0) + 1
        if span is not None:
            record["carry"] = span
    commits = {}
    path = root / "assurance/measurement/records.toml"
    if path.is_file():
        commits = {row["id"]: row.get("measurement_sha") for row in load_toml(path).get("record", [])}
    migrated = {}
    resolve = lambda fingerprint: introduced_in(root, judgments.LEDGER, fingerprint)  # noqa: E731
    for row in judgments.rows(root):
        outcome, span = migrate_measurement(row, commits.get(row["record_id"]), resolve)
        counts["measurement"][outcome] = counts["measurement"].get(outcome, 0) + 1
        migrated[judgments.key(row)] = ({**{k: v for k, v in row.items() if k != "chain"}, "carry": span}
                                         if span is not None else row)
    if write:
        ledger.write_records(root, records)
        (root / judgments.LEDGER).write_text(judgments.render(migrated), encoding="utf-8", newline="\n")
    return counts


def main(argv: list[str] | None = None) -> int:
    from _repo import REPO_ROOT

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    migrate = sub.add_parser("migrate", help="convert chain-shaped carries to spans")
    mode = migrate.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="count each outcome and write nothing")
    mode.add_argument("--write", action="store_true", help="rewrite the records")
    migrate.add_argument("--root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)
    counts = migrate_records(args.root, write=args.write)
    for name, outcomes in counts.items():
        total = sum(outcomes.values())
        print(f"{name}: {total} record(s); "
              + ", ".join(f"{count} {outcome}" for outcome, count in sorted(outcomes.items())))
    print("carry spans: " + ("nothing written (dry run)" if args.dry_run else "records rewritten"))
    return 0


if __name__ == "__main__":
    _sys.exit(main())
