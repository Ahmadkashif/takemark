"""Tables from the saved rows. Nothing here runs an experiment."""
from __future__ import annotations

import json

import numpy as np

from p17_turntaking import RESULT_DIR
from p17_turntaking.marks import STAMPS
from p17_turntaking.net.relay import CONDITIONS
from p17_turntaking.script import load


def call_of(r: dict) -> tuple:
    """One planned call: a condition, a seed and a take."""
    return r["condition"], r["seed"], r["take"]


def try_of(r: dict) -> tuple:
    """One real try at a planned call. Its clock and packet counts tell it from a later try."""
    return (*call_of(r), json.dumps(r["call"], sort_keys=True))


def pick(rows: list[dict], steady_only: bool) -> list[dict]:
    """The first try of each planned call, or the first steady one. Rows are in the order they were run."""
    chosen: dict[tuple, tuple] = {}
    for r in rows:
        if r["call"]["steady"] or not steady_only:
            chosen.setdefault(call_of(r), try_of(r))
    return [r for r in rows if chosen.get(call_of(r)) == try_of(r)]


def spread(values: list[float]) -> str:
    return f"{np.median(values):.0f} / {np.percentile(values, 95):.0f} / {max(values):.0f}" if values else "-"


def cells(rows: list[dict]) -> dict:
    """The numbers for one condition, over the rows given."""
    landed = [r for r in rows if r["fate"] == "landed"]
    out = {"marks": len(rows), "lost": sum(r["fate"] == "mark lost" for r in rows), "unheard": sum(r["fate"] == "word not heard" for r in rows),
           "delivery_ms": [r["delivery_ms"] for r in landed]}
    for stamp in STAMPS:
        errors = np.array([r["error_ms"][stamp] for r in landed])
        out[stamp] = {"median": float(np.median(errors)), "p50": float(np.median(abs(errors))), "p95": float(np.percentile(abs(errors), 95)),
                      "worst": float(abs(errors).max()), "on_word": sum(r["inside"][stamp] for r in landed) / len(rows)}
    return out


def tied_to(key: str) -> str:
    """Which code the test run used. Empty for dev."""
    path = RESULT_DIR / "marks_test.run.json"
    if not path.exists() or key != load("test")[0]:
        return ""
    lines = [f"Test calls {run['calls']} ran on commit {run['commit']} ({run['branch']}). sha256: " + ", ".join(f"{name.split('/', 1)[1]} {short}" for name, short in run["sha256"].items())
             for run in json.loads(path.read_text())]
    return "\n".join(lines) + "\n\n"


def never_heard(rows: list[dict]) -> str:
    """Marks the scripted director missed in every first try: its own limit, not the network's."""
    from p17_turntaking.director import MATCH

    marks: dict[str, list[dict]] = {}
    for r in rows:
        marks.setdefault(r["mark"], []).append(r)
    lines = [f"  {name}: missed in all {len(tries)} calls, clean ones too. Best match {min(r['match'] for r in tries):.2f} to {max(r['match'] for r in tries):.2f}, and the director needs {MATCH}. Counted as a miss in every share."
             for name, tries in marks.items() if all(r["fate"] == "word not heard" for r in tries) and any(r["condition"] == "clean" for r in tries)]
    return "\n\nNever heard, which is the scripted director's limit and not the network's:\n" + "\n".join(lines) if lines else ""


# [S7] The headline is the first try of every planned call. The steady calls stand beside it.
def marks_table(everything: list[dict]) -> str:
    lines = [f"{'condition':<22}{'calls used':<16}{'stamp':<12}{'marks':>6}{'median':>9}{'|p50|':>8}{'|p95|':>8}{'worst':>8}{'on word':>9}{'lost':>6}{'unheard':>9}   delivery p50 / p95 / worst",
             f"{'':<56}" + "".join(f"{u:>{w}}" for u, w in (("ms", 9), ("ms", 8), ("ms", 8), ("ms", 8), ("of all", 9)))]
    names = [c for c in CONDITIONS if any(r["condition"] == c for r in everything)]
    for name in names:
        part = [r for r in everything if r["condition"] == name]
        for label, rows in (("first try", pick(part, False)), ("steady", pick(part, True))):
            if not any(r["fate"] == "landed" for r in rows):
                continue
            c, used = cells(rows), f"{label}, {len({call_of(r) for r in rows})}"
            for i, stamp in enumerate(STAMPS):
                e = c[stamp]
                head = f"{name if label == 'first try' else '':<22}{used:<16}" if i == 0 else " " * 38
                tail = f"{c['lost']:>6}{c['unheard']:>9}   {spread(c['delivery_ms'])} ms" if i == 0 else ""
                lines.append(f"{head}{stamp:<12}{c['marks'] if i == 0 else '':>6}{e['median']:>9.1f}{e['p50']:>8.1f}{e['p95']:>8.1f}{e['worst']:>8.1f}{100 * e['on_word']:>8.0f}%{tail}")
    lines.append("\nfirst try: every planned call once, stalled or not. steady: calls where this machine's own clocks never ran over 40 ms late.\nStalled calls, among first tries and among all calls made:")
    for name in names:
        part = [r for r in everything if r["condition"] == name]
        counts = []
        for rows in (pick(part, False), part):
            made = {try_of(r): r["call"]["steady"] for r in rows}
            counts.append(f"{sum(not ok for ok in made.values()):>3} of {len(made):<4}")
        lines.append(f"  {name:<22}{counts[0]}   {counts[1]}")
    return tied_to(everything[0].get("key", "")) + "\n".join(lines) + never_heard(pick(everything, False))
