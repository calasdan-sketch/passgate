"""passgate CLI: gate eval rounds, or compare a candidate against a baseline."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from typing import List

from . import __version__
from .gate import GateResult, PairedComparison, Round, compare, evaluate_rounds
from .stats import min_trials


def _as_count(v: object, field: str, i: int) -> int:
    """Strict whole-number count: an int (not bool) or a string of ASCII digits.

    ``int()`` would silently truncate 93.7, turn JSON ``true`` into 1 and accept
    "9_3"; a gate must not guess what a count meant.
    """
    if isinstance(v, int) and not isinstance(v, bool) and v >= 0:
        return v
    if isinstance(v, str) and re.fullmatch(r"[0-9]+", v):
        return int(v)
    raise ValueError(f"round {i}: {field} must be a whole number, got {v!r}")


def parse_ratio(text: str, i: int = 1) -> Round:
    """'93/100' -> Round(trials=100, passes=93). Raises ValueError on bad input."""
    if text.count("/") != 1:
        raise ValueError(f"bad round {text!r}, expected PASSES/TRIALS e.g. 93/100")
    passes_s, trials_s = text.split("/")
    return Round(trials=_as_count(trials_s, "trials", i), passes=_as_count(passes_s, "passes", i))


def load_junit(path: str) -> List[Round]:
    """JUnit XML (pytest --junitxml, promptfoo, most CI): one round per <testsuite>.

    passes = testcases without failure/error; skipped testcases are not trials.
    """
    import xml.etree.ElementTree as ET

    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except FileNotFoundError:
        raise SystemExit(f"passgate: rounds file not found: {path}")
    if "<!DOCTYPE" in text or "<!ENTITY" in text:
        raise SystemExit(f"passgate: {path}: DOCTYPE/entities are refused in XML input")
    try:
        root = ET.fromstring(text)
    except ET.ParseError as e:
        raise SystemExit(f"passgate: {path} is not valid XML: {e}")
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    rounds = []
    for i, suite in enumerate(suites, 1):
        cases = list(suite.findall("testcase"))
        ran = [c for c in cases if c.find("skipped") is None]
        if not ran:
            continue  # wrapper suite with nothing of its own, or all skipped
        passes = [c for c in ran if c.find("failure") is None and c.find("error") is None]
        rounds.append(Round(trials=len(ran), passes=len(passes),
                            label=suite.get("name") or f"suite {i}"))
    if not rounds:
        raise SystemExit(f"passgate: {path}: no testcases found in the JUnit XML")
    return rounds


def load_rounds(path: str) -> List[Round]:
    """JSON list of {trials, passes} (or [passes, trials] pairs), CSV, or JUnit XML."""
    if path.endswith(".xml"):
        return load_junit(path)
    try:
        if path.endswith(".csv"):
            rounds = []
            with open(path, newline="", encoding="utf-8") as fh:
                for i, row in enumerate(csv.DictReader(fh), 1):
                    rounds.append(
                        Round(
                            trials=_as_count(row.get("trials") or row.get("n"), "trials", i),
                            passes=_as_count(row.get("passes") or row.get("k"), "passes", i),
                            label=row.get("label", ""),
                        )
                    )
            return rounds
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except FileNotFoundError:
        raise SystemExit(f"passgate: rounds file not found: {path}")
    rounds = []
    for i, item in enumerate(data, 1):
        if isinstance(item, dict):
            rounds.append(
                Round(
                    trials=_as_count(item["trials"], "trials", i),
                    passes=_as_count(item["passes"], "passes", i),
                    label=str(item.get("label", "")),
                )
            )
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            rounds.append(
                Round(
                    passes=_as_count(item[0], "passes", i),
                    trials=_as_count(item[1], "trials", i),
                    label=f"round {i}",
                )
            )
        else:
            raise SystemExit(f"passgate: cannot read round {i} from {path}")
    return rounds


def load_pairs(path: str, alpha: float = 0.05) -> PairedComparison:
    """JSONL of {"id", "candidate": bool, "baseline": bool} -> discordant counts."""
    seen = set()
    b = c = 0
    try:
        fh = open(path, encoding="utf-8")
    except FileNotFoundError:
        raise ValueError(f"cases file not found: {path}")
    with fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError(f"line {line_no}: expected an object with an id")
            cand, base = row.get("candidate"), row.get("baseline")
            if not (isinstance(cand, bool) and isinstance(base, bool)):
                raise ValueError(f"line {line_no}: candidate and baseline must be true/false")
            key = json.dumps(row["id"])
            if key in seen:
                raise ValueError(f"line {line_no}: duplicate id {row['id']!r}")
            seen.add(key)
            b += cand and not base
            c += base and not cand
    return PairedComparison(b=b, c=c, alpha=alpha)


def _append_markdown(path: str, text: str) -> None:
    """Append, never overwrite: GitHub's $GITHUB_STEP_SUMMARY is shared by steps."""
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(text)


def _write_markdown(path: str, text: str) -> bool:
    try:
        _append_markdown(path, text)
    except OSError as e:
        print(f"passgate: cannot write {path}: {e}", file=sys.stderr)
        return False
    return True


def gate_markdown(result: GateResult) -> str:
    verdict = "PASS" if result.passed else "FAIL"
    lines = [
        f"### passgate gate: {verdict}",
        "",
        f"Bar: Wilson-lower >= {result.threshold:.3f} (lower bound of the two-sided "
        f"{result.confidence:.0%} Wilson interval, ~{(1 + result.confidence) / 2:.1%} one-sided); "
        f"min {result.min_rounds} rounds.",
        "",
        "| Round | Passes/Trials | Rate | Wilson lower | Result |",
        "|---|---|---|---|---|",
    ]
    for i, r in enumerate(result.rounds):
        lines.append(
            f"| {(r.round.label or 'round ' + str(i + 1)).replace('|', '/')} | {r.round.passes}/{r.round.trials} "
            f"| {r.round.rate:.3f} | {r.wilson_lower:.3f} | {'PASS' if r.meets else 'FAIL'} |"
        )
    return "\n".join(lines + ["", f"**Verdict: {verdict}**", "", ""])


def compare_markdown(data: dict) -> str:
    rows = "".join(f"| {k} | {v} |\n" for k, v in data.items())
    return f"### passgate compare: {data['verdict']}\n\n| Field | Value |\n|---|---|\n{rows}\n"


def _plan(args: argparse.Namespace) -> int:
    try:
        n = min_trials(args.threshold, args.confidence, args.expected_rate)
    except ValueError as e:
        print(f"passgate: {e}", file=sys.stderr)
        return 2
    k = math.floor(args.expected_rate * n)
    assumptions = [
        f"each round scores exactly floor(expected_rate * n) passes ({k}/{n}); real rounds vary",
        "planning estimate, not a power calculation: at that true rate a round "
        "of this size will still fail some of the time, so add margin",
        f"bar = lower bound of the two-sided {args.confidence:.0%} Wilson interval",
    ]
    if args.json:
        print(json.dumps({
            "trials": n, "passes": k, "threshold": args.threshold,
            "expected_rate": args.expected_rate, "confidence": args.confidence,
            "assumptions": assumptions,
        }, indent=2))
        return 0
    print(f"passgate plan: {n} trials per round to clear Wilson-lower >= {args.threshold:.3f}")
    print("assumptions:")
    for a in assumptions:
        print(f"  - {a}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="passgate",
        description="Require an eval candidate to clear a Wilson-bound pass bar on EVERY round.",
    )
    ap.add_argument("--version", action="version", version=f"passgate {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("gate", help="pass^N gate over eval rounds; exit 1 if any round is weak")
    g.add_argument("rounds", help="JSON or CSV rounds file")
    g.add_argument("--threshold", type=float, default=0.9, help="required Wilson lower bound (default 0.9)")
    g.add_argument("--confidence", type=float, default=0.95, help="interval confidence (default 0.95)")
    g.add_argument("--min-rounds", type=int, default=1, help="fail if fewer rounds than this")
    g.add_argument("--json", action="store_true")
    g.add_argument("--markdown", metavar="PATH", help="append a markdown summary (e.g. $GITHUB_STEP_SUMMARY)")

    c = sub.add_parser("compare", help="candidate vs baseline: is the candidate actually better?")
    c.add_argument("--candidate", action="append", help="PASSES/TRIALS (repeatable, one per round)")
    c.add_argument("--baseline", action="append", help="PASSES/TRIALS (repeatable)")
    c.add_argument("--paired", metavar="CASES.jsonl",
                   help="same cases run by both: exact McNemar instead of the pooled test")
    c.add_argument("--alpha", type=float, default=0.05)
    c.add_argument("--json", action="store_true")
    c.add_argument("--markdown", metavar="PATH", help="append a markdown summary (e.g. $GITHUB_STEP_SUMMARY)")

    pl = sub.add_parser("plan", help="how many trials per round can clear the bar?")
    pl.add_argument("--threshold", type=float, required=True, help="required Wilson lower bound")
    pl.add_argument("--expected-rate", type=float, default=1.0, help="pass rate you expect (default 1.0)")
    pl.add_argument("--confidence", type=float, default=0.95, help="interval confidence (default 0.95)")
    pl.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "compare" and not 0.0 < args.alpha < 1.0:  # also rejects nan
        print(f"passgate: invalid input: alpha must be between 0 and 1, got {args.alpha}",
              file=sys.stderr)
        return 2

    if args.cmd == "plan":
        return _plan(args)

    if args.cmd == "gate":
        try:
            rounds = load_rounds(args.rounds)
            result = evaluate_rounds(
                rounds, threshold=args.threshold, confidence=args.confidence, min_rounds=args.min_rounds
            )
        except SystemExit as e:
            # the loaders exit with a message; exit 1 would read as "gate failed"
            if isinstance(e.code, str):
                print(e.code, file=sys.stderr)
                return 2
            raise
        except KeyError as e:
            print(f"passgate: invalid input: missing field {e.args[0]!r}", file=sys.stderr)
            return 2
        except (ValueError, TypeError, OverflowError, OSError) as e:
            # bad numbers, an empty CSV cell, a count too big for a float, an unreadable path
            print(f"passgate: invalid input: {e}", file=sys.stderr)
            return 2
        print(json.dumps(result.as_dict(), indent=2) if args.json else result)
        if args.markdown and not _write_markdown(args.markdown, gate_markdown(result)):
            return 2
        return 0 if result.passed else 1

    if args.paired:
        if args.candidate or args.baseline:
            ap.error("--paired replaces --candidate/--baseline; give one or the other")
        try:
            paired = load_pairs(args.paired, args.alpha)
        except (ValueError, OSError) as e:  # includes json.JSONDecodeError
            print(f"passgate: invalid input: {e}", file=sys.stderr)
            return 2
        print(json.dumps(paired.as_dict(), indent=2) if args.json else paired)
        if args.markdown and not _write_markdown(args.markdown, compare_markdown(paired.as_dict())):
            return 2
        return 0 if paired.verdict == "candidate-better" else 1
    if not (args.candidate and args.baseline):
        ap.error("compare needs --candidate and --baseline, or --paired")
    try:
        cand = [parse_ratio(x, i) for i, x in enumerate(args.candidate, 1)]
        base = [parse_ratio(x, i) for i, x in enumerate(args.baseline, 1)]
    except ValueError as e:
        print(f"passgate: invalid input: {e}", file=sys.stderr)
        return 2
    cmp_ = compare(cand, base, alpha=args.alpha)
    print(json.dumps(cmp_.as_dict(), indent=2) if args.json else cmp_)
    if args.markdown and not _write_markdown(args.markdown, compare_markdown(cmp_.as_dict())):
        return 2
    return 0 if cmp_.verdict == "candidate-better" else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
