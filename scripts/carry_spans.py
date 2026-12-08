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

Migration of the earlier chain shape:

    python3 scripts/carry_spans.py migrate --dry-run   report, over the real records, how many
                                                       collapse, owe a span judgment, or stay
    python3 scripts/carry_spans.py migrate --write     rewrite the records (verification and
                                                       measurement) to the span shape

Every chain collapses the same way: the record keeps its earn and its span runs from the earn to
the chain's last `to`, with the last link's kind and every link's reason joined, oldest first. The
end commit is recovered from git (the earliest commit that introduced the end fingerprint in the
file) and is left out when git has none. Nothing becomes owed by the conversion.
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
REQUIRED = ("kind", "from_fingerprint", "to_fingerprint", "reason", "author")
ORDER = ("kind", "from_commit", "from_fingerprint", "to_commit", "to_fingerprint", "reason", "author",
         "input_scope", "covers")
FINGERPRINT = re.compile(r"[0-9a-f]{64}")


def make_span(kind: str, from_fingerprint: str, to_fingerprint: str, reason: str, author: str, *,
              from_commit: str | None = None, to_commit: str | None = None,
              input_scope: str | None = None, covers: list[str] | None = None) -> dict:
    """A span with only the fields that are set."""
    values = {"kind": kind, "from_commit": from_commit, "from_fingerprint": from_fingerprint,
              "to_commit": to_commit, "to_fingerprint": to_fingerprint, "reason": reason,
              "author": author, "input_scope": input_scope,
              "covers": None if covers is None else sorted(set(covers))}
    return {key: values[key] for key in ORDER if values[key] is not None}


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
        return not {"input_scope", "covers"} & set(span)
    if "input_scope" in span and span["input_scope"] != "manifest":
        return False
    if "covers" in span and not (isinstance(span["covers"], list) and all(text(item) for item in span["covers"])):
        return False
    return True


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


def introduced_commits(root: Path, path: str, wanted: set[str]) -> dict[str, str]:
    """For each wanted fingerprint, the earliest commit whose change to `path` added it. One pass
    over the file's history; a fingerprint git never saw added is absent."""
    found: dict[str, str] = {}
    if not wanted:
        return found
    log = subprocess.Popen(["git", "log", "--reverse", "-p", "--no-color", "--format=commit %H", "--", path],
                           cwd=root, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    commit = None
    for line in log.stdout:
        if line.startswith("commit ") and len(line) == 48:
            commit = line[7:].strip()
        elif line.startswith("+") and commit:
            for fingerprint in FINGERPRINT.findall(line):
                if fingerprint in wanted and fingerprint not in found:
                    found[fingerprint] = commit
            if len(found) == len(wanted):
                break
    log.stdout.close()
    if log.poll() is None:
        log.kill()
    log.wait()
    return found


def collapse(chain: list, from_fingerprint: str, from_commit: str | None, to_commit: str | None) -> dict:
    """One span from the earn to the chain's last end: the last link's kind, every reason joined."""
    last = chain[-1]
    return make_span(last.get("kind", "judgment"), from_fingerprint, last["to_fingerprint"],
                     "\n".join(link["reason"] for link in chain), last["author"],
                     from_commit=from_commit, to_commit=to_commit, input_scope=last.get("input_scope"))


def migrate_verification(record: dict, commits: dict[str, str] | None = None) -> tuple[str, dict | None]:
    """(outcome, span) for one verification record: `untouched` (no chain), `collapsed`, or
    `invalid` (a chain the earlier rules do not accept: left as it is). `commits` maps an end
    fingerprint to the commit that introduced it."""
    chain = record.get("carry")
    if not chain or isinstance(chain, dict):
        return "untouched", None
    fingerprint = record.get("fingerprint")
    if not legacy_chain_valid(chain, fingerprint):
        return "invalid", None
    last = chain[-1]
    commits = commits or {}
    if last["kind"] == "output_equivalent":
        # The rerun that ended the chain is the record's own pass, so the span ends there; it
        # starts at the earn the first link left.
        return "collapsed", collapse(chain, chain[0]["from_fingerprint"], None, record.get("commit"))
    return "collapsed", collapse(chain, fingerprint, record.get("commit"), commits.get(last["to_fingerprint"]))


def migrate_measurement(row: dict, earn_commit: str | None,
                        commits: dict[str, str] | None = None) -> tuple[str, dict | None]:
    """(outcome, span) for one measurement ledger row. Every ledger link is a judgment."""
    chain = row.get("chain")
    if "carry" in row or not chain:
        return "untouched", None
    return "collapsed", collapse(chain, chain[0]["from_fingerprint"], earn_commit,
                                 (commits or {}).get(chain[-1]["to_fingerprint"]))


def migrate_records(root: Path, *, write: bool) -> dict[str, dict[str, int]]:
    """Convert the verification records and the measurement judgment ledger; count each outcome."""
    import measurement_judgments as judgments
    import verification_records as ledger
    from _repo import load_toml

    counts = {"verification": {}, "measurement": {}}
    records = ledger.load_records(root)
    ends = {record["carry"][-1]["to_fingerprint"] for record in records.values()
            if isinstance(record.get("carry"), list) and record["carry"]}
    commits = introduced_commits(root, ledger.RECORDS, ends)
    for record in records.values():
        outcome, span = migrate_verification(record, commits)
        counts["verification"][outcome] = counts["verification"].get(outcome, 0) + 1
        if span is not None:
            record["carry"] = span
    shas = {}
    path = root / "assurance/measurement/records.toml"
    if path.is_file():
        shas = {row["id"]: row.get("measurement_sha") for row in load_toml(path).get("record", [])}
    migrated = {}
    rows = judgments.rows(root)
    introduced = introduced_commits(root, judgments.LEDGER, {row["chain"][-1]["to_fingerprint"] for row in rows
                                                              if row.get("chain")})
    for row in rows:
        outcome, span = migrate_measurement(row, shas.get(row["record_id"]), introduced)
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
