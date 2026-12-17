#!/usr/bin/env python3
"""Run the campaign's mutations that no surface record has run yet, and report the survivors.

    python3 scripts/mutation_prerun.py list [--select never-run|all] [--ids FILE]
    python3 scripts/mutation_prerun.py run --checkout DIR [--shard I/N] [--out DIR]
                                           [--select never-run|all] [--ids FILE] [--retry]
    python3 scripts/mutation_prerun.py report [--out DIR]

The mutations and the cases that must catch each one are the adversarial campaign's
(`assurance/adversarial/adversarial_campaign.toml`); applying, running and restoring one is
`scripts/adversarial.py`'s `_mutate`, which runs only the cases the mutation names
(`caught_by`) and, for the adversarial workspace, only their integration binaries. A mutation is
"never run" while no adversarial record of `assurance/surfaces/records.toml` lists it among the
mutations it detected (`ran.detected_by`). Nothing here writes a record: a surface's record
is earned by `python3 scripts/surfaces.py earn`.

`run` works in `--checkout`, a separate clean checkout at the same commit as this one
(`git worktree add --detach DIR HEAD`), so the mutated files and the build caches stay out of
this tree (`adversarial.disposable_source` checks both trees). First the cases the shard's
mutations name run once on the unmutated source: a mutation whose case does not pass there is
`unexecuted`, never a survivor. Then each mutation is applied, its cases run, and the file is
restored; the verdict (detected, undetected or unexecuted) and its seconds are appended to
`shard-I-of-N/results.jsonl` as each finishes. A rerun resumes after the last finished
mutation. Before each mutation the original text is saved beside the results, so a run killed
mid-mutation is restored only if the checkout still contains the exact expected mutant. Mutations of one file run together, so the
build caches serve consecutive runs.

`report` merges the shards into `survivors.md` and `summary.json`: the undetected mutations
(survivors), the unexecuted ones with their reason, and the counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import _paths  # noqa: F401
from _repo import REPO_ROOT, load_toml

OUT = Path("target/mutation-prerun")
SURFACE_RECORDS = Path("assurance/surfaces/records.toml")
DETECTED, UNDETECTED, UNEXECUTED = "detected", "undetected", "unexecuted"


def parse_shard(text: str) -> tuple[int, int]:
    parts = text.split("/")
    if len(parts) != 2 or not all(p.isdigit() for p in parts) or not 1 <= int(parts[0]) <= int(parts[1]):
        raise argparse.ArgumentTypeError(f"--shard wants I/N with 1 <= I <= N, got {text!r}")
    return int(parts[0]), int(parts[1])


def in_shard(mutation_id: str, shard: tuple[int, int]) -> bool:
    digest = int(hashlib.sha256(mutation_id.encode("utf-8")).hexdigest()[:16], 16)
    return digest % shard[1] == shard[0] - 1


def recorded_mutations(records: dict, campaign: dict) -> set[str]:
    """Only reuse a recorded detection that includes all required marked catchers."""
    import adversarial

    mutations = {mutation["id"]: mutation for mutation in campaign.get("mutations", [])}
    out: set[str] = set()
    for record in records.get("record", []):
        if record.get("evidence") != "adversarial":
            continue
        ran = record.get("ran") or {}
        if isinstance(ran, str):
            try:
                ran = json.loads(ran)
            except json.JSONDecodeError:
                continue
        if not isinstance(ran, dict) or not isinstance(ran.get("detected_by"), dict):
            continue
        for mid, detected in ran["detected_by"].items():
            mutation = mutations.get(mid)
            if mutation is not None and adversarial.valid_detection(campaign, mutation, detected):
                out.add(mid)
    return out


def select(campaign: dict, records: dict, how: str, ids: set[str] | None = None) -> list[dict]:
    mutations = campaign.get("mutations", [])
    if ids is not None:
        unknown = ids - {m["id"] for m in mutations}
        if unknown:
            raise SystemExit(f"mutation-prerun: unknown mutation id(s): {sorted(unknown)}")
        mutations = [m for m in mutations if m["id"] in ids]
    if how == "never-run":
        done = recorded_mutations(records, campaign)
        mutations = [m for m in mutations if m["id"] not in done]
    return mutations


def order(mutations: list[dict]) -> list[dict]:
    """Mutations of one file together, so consecutive builds reuse the most."""
    return sorted(mutations, key=lambda m: (m["file"], m["id"]))


def verified_results(path: Path, head: str, campaign: dict) -> dict[str, dict]:
    """Reject stale, orphaned or malformed history, including superseded rows."""
    import adversarial

    mutations = {m["id"]: m for m in campaign["mutations"]}
    found = {}
    if not path.is_file():
        return found
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
            mutation = mutations[row["id"]]
            if (row.get("head") != head or row.get("file") != mutation["file"]
                    or row.get("caught_by") != mutation["caught_by"]
                    or row.get("verdict") not in {DETECTED, UNDETECTED, UNEXECUTED}
                    or not isinstance(row.get("detected_by"), list)
                    or row["detected_by"] != sorted(set(row["detected_by"]))
                    or not set(row["detected_by"]) <= set(mutation["caught_by"])
                    or (row["verdict"] == DETECTED) != bool(row["detected_by"])
                    or (row["verdict"] == DETECTED and not
                        adversarial.valid_detection(campaign, mutation, row["detected_by"]))):
                raise ValueError("stale or invalid result")
            found[row["id"]] = row
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{path}:{number}: stale, orphaned or malformed result") from error
    return found


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def baseline_problems(outcomes: dict[str, str], mutation: dict) -> list[str]:
    """The cases a mutation names that did not pass on the unmutated source."""
    return [f"{case} {outcomes.get(case, 'not run')} unmutated"
            for case in mutation["caught_by"] if outcomes.get(case) != "passed"]


def restore_in_flight(root: Path, checkout: Path, directory: Path, head: str, campaign: dict) -> None:
    """Restore only the exact expected interrupted mutation in its original checkout."""
    marker = directory / "in_flight.json"
    if not marker.is_file():
        return
    state = json.loads(marker.read_text(encoding="utf-8"))
    import adversarial
    matches = [m for m in campaign["mutations"] if m["id"] == state.get("id")]
    if (checkout.resolve() == root.resolve()
            or adversarial._git_text(root, "rev-parse", "HEAD") != head
            or adversarial._git_text(root, "status", "--porcelain", "--untracked-files=all")
            or len(matches) != 1 or state.get("head") != head
            or state.get("checkout") != str(checkout.resolve())
            or state.get("file") != matches[0]["file"]
            or adversarial._git_text(checkout, "rev-parse", "HEAD") != head):
        raise ValueError("in-flight recovery does not match this checkout and commit")
    mutation = matches[0]
    original = (directory / "in_flight.orig").read_text(encoding="utf-8")
    path = checkout / state["file"]
    if not path.resolve().is_relative_to(checkout.resolve()):
        raise ValueError("in-flight path escapes the checkout")
    committed = adversarial.formal_receipts.git(root, "show", f"{head}:{state['file']}").decode("utf-8")
    if original != committed or original.count(mutation["old"]) != 1:
        raise ValueError("in-flight original does not match the committed mutation source")
    changed = original.replace(mutation["old"], mutation["new"], 1)
    current = path.read_text(encoding="utf-8")
    status = adversarial.formal_receipts.git(checkout, "status", "--porcelain", "-z", "--untracked-files=all")
    allowed = f" M {state['file']}\0".encode()
    if current not in (original, changed) or status not in (b"", allowed):
        raise ValueError("in-flight checkout contains unexpected changes")
    if current == changed:
        import fcntl

        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        with os.fdopen(fd, "r+b") as stream:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ValueError("in-flight source is locked by another writer") from error
            opened = os.fstat(stream.fileno())
            live = os.stat(path, follow_symlinks=False)
            if ((opened.st_dev, opened.st_ino) != (live.st_dev, live.st_ino)
                    or stream.read() != changed.encode("utf-8")
                    or adversarial.formal_receipts.git(checkout, "status", "--porcelain", "-z",
                                                       "--untracked-files=all") != allowed):
                raise ValueError("in-flight checkout changed during recovery")
            stream.seek(0)
            stream.write(original.encode("utf-8"))
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
        if adversarial._git_text(checkout, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError("in-flight checkout changed during recovery")
        print(f"mutation-prerun: restored {state['file']} left mutated by {state['id']}")
    marker.unlink()


def load(root: Path) -> tuple[dict, dict]:
    import adversarial

    records = load_toml(root / SURFACE_RECORDS) if (root / SURFACE_RECORDS).is_file() else {}
    return adversarial.load(root), records


def chosen(root: Path, args: argparse.Namespace) -> list[dict]:
    campaign, records = load(root)
    ids = None
    if args.ids:
        ids = {line.strip() for line in Path(args.ids).read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")}
    return order(select(campaign, records, args.select, ids))


def cmd_list(root: Path, args: argparse.Namespace) -> int:
    import adversarial

    campaign, _ = load(root)
    runners = {case["id"]: case["runner"] for case in campaign["cases"]}
    mutations = chosen(root, args)
    by_runner = Counter("+".join(sorted({runners[c] for c in m["caught_by"]})) for m in mutations)
    for mutation in mutations:
        print(f"{mutation['id']}\t{mutation['file']}\t{','.join(mutation['caught_by'])}")
    print(f"mutation-prerun: {len(mutations)} of {len(campaign['mutations'])} mutation(s) selected "
          f"({args.select}); by runner: {dict(sorted(by_runner.items()))}", file=sys.stderr)
    problems = adversarial.validate(root, campaign)
    for problem in problems:
        print(f"mutation-prerun: campaign: {problem}", file=sys.stderr)
    return 1 if problems else 0


def cmd_run(root: Path, args: argparse.Namespace) -> int:
    import adversarial

    out = root / args.out
    directory = out / f"shard-{args.shard[0]}-of-{args.shard[1]}"
    directory.mkdir(parents=True, exist_ok=True)
    results = directory / "results.jsonl"
    checkout = Path(args.checkout).resolve()
    try:
        head = adversarial._git_text(root, "rev-parse", "HEAD")
        if adversarial._git_text(root, "status", "--porcelain", "--untracked-files=all"):
            raise ValueError("source checkout is not clean")
        campaign = adversarial.load(root)
        done = verified_results(results, head, campaign)
        restore_in_flight(root, checkout, directory, head, campaign)
        if (checkout == root.resolve() or adversarial._git_text(checkout, "rev-parse", "HEAD") != head
                or adversarial._git_text(checkout, "status", "--porcelain", "--untracked-files=all")):
            raise ValueError("disposable checkout is not clean at the source commit")
        mutations = [m for m in chosen(root, args) if in_shard(m["id"], args.shard)]
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"mutation-prerun: {error}", file=sys.stderr)
        return 1
    finished = {DETECTED, UNDETECTED} if args.retry else {DETECTED, UNDETECTED, UNEXECUTED}
    todo = [m for m in mutations if done.get(m["id"], {}).get("verdict") not in finished]
    print(f"mutation-prerun: shard {args.shard[0]}/{args.shard[1]}: {len(todo)} of {len(mutations)} "
          f"mutation(s) to run", flush=True)
    if not todo:
        return 0

    def stop(signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        with adversarial.disposable_source(root, checkout) as (snapshot, head):
            campaign = adversarial.load(snapshot)
            errors = adversarial.validate(snapshot, campaign)
            if errors:
                for error in errors:
                    print(f"mutation-prerun: campaign: {error}", file=sys.stderr)
                return 1
            baseline_path = directory / "baseline.json"
            baseline = json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.is_file() else {}
            if baseline.get("head") != head:
                baseline = {"head": head, "outcomes": {}}
            needed = {case for m in todo for case in m["caught_by"]} - set(baseline["outcomes"])
            if needed:
                print(f"mutation-prerun: baseline: {len(needed)} case(s) on the unmutated source", flush=True)
                baseline["outcomes"].update(adversarial.run_cases(snapshot, campaign, needed))
                baseline_path.write_text(json.dumps(baseline, indent=1, sort_keys=True), encoding="utf-8")
            started = time.monotonic()
            for number, mutation in enumerate(todo, start=1):
                problems = baseline_problems(baseline["outcomes"], mutation)
                begun = time.monotonic()
                if problems:
                    verdict, detected, reason = UNEXECUTED, [], "; ".join(problems)
                else:
                    path = snapshot / mutation["file"]
                    (directory / "in_flight.orig").write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
                    (directory / "in_flight.json").write_text(json.dumps(
                        {"id": mutation["id"], "file": mutation["file"], "head": head,
                         "checkout": str(checkout)}), encoding="utf-8")
                    verdict, detected = adversarial._mutate(snapshot, campaign, mutation)
                    (directory / "in_flight.json").unlink()
                    reason = ("the mutated text did not apply or a named case did not run"
                              if verdict == UNEXECUTED else "")
                row = {"id": mutation["id"], "file": mutation["file"], "caught_by": mutation["caught_by"],
                       "verdict": verdict, "detected_by": detected, "reason": reason, "head": head,
                       "seconds": round(time.monotonic() - begun, 1)}
                append(results, row)
                print(f"[{(time.monotonic() - started) / 60:.0f}m] {number}/{len(todo)} {verdict:10} "
                      f"{mutation['id']} ({row['seconds']:.0f}s)", flush=True)
    except KeyboardInterrupt:
        print("mutation-prerun: interrupted; the file was restored; rerun the same command to resume",
              file=sys.stderr)
        return 130
    except (OSError, ValueError) as error:
        print(f"mutation-prerun: {error}", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)
    return 0


def summarize(rows: list[dict]) -> tuple[dict, str]:
    counts = Counter(row["verdict"] for row in rows)
    survivors = sorted((r for r in rows if r["verdict"] == UNDETECTED), key=lambda r: r["id"])
    unexecuted = sorted((r for r in rows if r["verdict"] == UNEXECUTED), key=lambda r: r["id"])
    seconds = [r["seconds"] for r in rows if r.get("seconds") is not None]
    summary = {"mutations": len(rows), "verdicts": dict(counts),
               "survivors": [r["id"] for r in survivors],
               "unexecuted": {r["id"]: r["reason"] for r in unexecuted},
               "seconds_total": round(sum(seconds), 1),
               "seconds_mean": round(sum(seconds) / len(seconds), 1) if seconds else None}
    lines = ["# Mutation pre-run", "",
             f"{len(rows)} mutation(s): " + ", ".join(f"{n} {v}" for v, n in sorted(counts.items())), "",
             f"## Survivors ({len(survivors)})", "",
             "Undetected: every case named in `caught_by` passed with the mutation applied.", ""]
    lines += [f"- `{r['id']}` in `{r['file']}`; cases: {', '.join(r['caught_by'])}" for r in survivors]
    lines += ["", f"## Unexecuted ({len(unexecuted)})", ""]
    lines += [f"- `{r['id']}`: {r['reason']}" for r in unexecuted]
    return summary, "\n".join(lines) + "\n"


def cmd_report(root: Path, args: argparse.Namespace) -> int:
    import adversarial
    out = root / args.out
    head = adversarial._git_text(root, "rev-parse", "HEAD")
    if adversarial._git_text(root, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("source checkout is not clean")
    campaign = adversarial.load(root)
    merged: dict[str, dict] = {}
    for path in sorted(out.glob("shard-*-of-*/results.jsonl")):
        rows = verified_results(path, head, campaign)
        if merged.keys() & rows.keys():
            raise ValueError(f"{path}: duplicate mutation across shards")
        merged.update(rows)
    if not merged:
        raise SystemExit(f"mutation-prerun: no results under {out}")
    summary, text = summarize(list(merged.values()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True), encoding="utf-8")
    (out / "survivors.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"mutation-prerun: {out / 'survivors.md'}, {out / 'summary.json'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("list", "run"):
        p = sub.add_parser(name)
        p.add_argument("--select", choices=("never-run", "all"), default="never-run")
        p.add_argument("--ids", help="file of mutation ids, one per line (narrows the selection)")
        if name == "run":
            p.add_argument("--checkout", required=True, help="a separate clean checkout at HEAD")
            p.add_argument("--shard", type=parse_shard, default=(1, 1))
            p.add_argument("--out", type=Path, default=OUT)
            p.add_argument("--retry", action="store_true", help="rerun unexecuted mutations")
    p = sub.add_parser("report")
    p.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    try:
        return {"list": cmd_list, "run": cmd_run, "report": cmd_report}[args.command](REPO_ROOT, args)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"mutation-prerun: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
