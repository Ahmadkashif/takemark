"""Tables from the saved rows. Nothing here runs an experiment."""
from __future__ import annotations

import json

import numpy as np

from p17_turntaking.marks import STAMPS
from p17_turntaking.net.relay import CONDITIONS


def steady(rows: list[dict]) -> list[dict]:
    """The first call without a stall, for each take, seed and condition."""
    chosen: dict[tuple, dict] = {}
    for r in rows:
        if r["call"]["steady"]:
            chosen.setdefault((r["condition"], r["seed"], r["take"], r["mark"]), r)
    return list(chosen.values())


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


# [S7] The headline, twice: calls where our clocks were steady, and every call that was made.
def marks_table(everything: list[dict]) -> str:
    lines = [f"{'condition':<22}{'calls':<11}{'stamp':<12}{'marks':>6}{'median':>9}{'|p50|':>8}{'|p95|':>8}{'worst':>8}{'on word':>9}{'lost':>6}{'unheard':>9}   delivery p50 / p95 / worst",
             f"{'':<51}" + "".join(f"{u:>{w}}" for u, w in (("ms", 9), ("ms", 8), ("ms", 8), ("ms", 8), ("of all", 9)))]
    for name in [c for c in CONDITIONS if any(r["condition"] == c for r in everything)]:
        part = [r for r in everything if r["condition"] == name]
        for label, rows in (("steady", steady(part)), ("all made", part)):
            if not any(r["fate"] == "landed" for r in rows):
                continue
            c = cells(rows)
            for i, stamp in enumerate(STAMPS):
                e = c[stamp]
                head = f"{name if label == 'steady' else '':<22}{label:<11}" if i == 0 else " " * 33
                tail = f"{c['lost']:>6}{c['unheard']:>9}   {spread(c['delivery_ms'])} ms" if i == 0 else ""
                lines.append(f"{head}{stamp:<12}{c['marks'] if i == 0 else '':>6}{e['median']:>9.1f}{e['p50']:>8.1f}{e['p95']:>8.1f}{e['worst']:>8.1f}{100 * e['on_word']:>8.0f}%{tail}")
    lines.append("\nCalls set aside because this machine stalled for over 40 ms, whatever the marks did:")
    for name in [c for c in CONDITIONS if any(r["condition"] == c for r in everything)]:
        made = {(r["seed"], r["take"], json.dumps(r["call"], sort_keys=True)): r["call"]["steady"] for r in everything if r["condition"] == name}
        aside = sum(not ok for ok in made.values())
        lines.append(f"  {name:<22}{aside:>3} of {len(made):<4}{100 * aside / len(made):>4.0f}%")
    return "\n".join(lines)
