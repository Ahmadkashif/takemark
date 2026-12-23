"""Tables from the saved rows. Nothing here runs an experiment."""
from __future__ import annotations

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


def marks_table(everything: list[dict]) -> str:
    """One block per condition: three stamps, and what was lost."""
    rows, calls = steady(everything), {(r["condition"], r["seed"], r["take"], str(r["call"])) for r in everything}
    lines = [f"{'condition':<22}{'stamp':<12}{'marks':>6}{'median':>9}{'|p50|':>8}{'|p95|':>8}{'worst':>8}{'on word':>9}   lost  unheard  delivery p95",
             f"{'':<22}{'':<12}{'':>6}{'ms':>9}{'ms':>8}{'ms':>8}{'ms':>8}{'of all':>9}"]
    for name in [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]:
        part = [r for r in rows if r["condition"] == name]
        landed = [r for r in part if r["fate"] == "landed"]
        lost, unheard = (sum(r["fate"] == f for r in part) for f in ("mark lost", "word not heard"))
        for i, stamp in enumerate(STAMPS):
            errors = np.array([r["error_ms"][stamp] for r in landed])
            on_word = sum(r["inside"][stamp] for r in landed) / len(part)
            tail = f"{lost:>7}{unheard:>9}{np.percentile([r['delivery_ms'] for r in landed], 95):>11.0f} ms" if i == 0 else ""
            lines.append(f"{name if i == 0 else '':<22}{stamp:<12}{len(part) if i == 0 else '':>6}{np.median(errors):>9.1f}{np.median(abs(errors)):>8.1f}"
                         f"{np.percentile(abs(errors), 95):>8.1f}{abs(errors).max():>8.1f}{100 * on_word:>8.0f}%{tail}")
    used = {(r["condition"], r["seed"], r["take"]): r["call"] for r in rows}.values()
    lines.append(f"\n{len(used)} calls used. {len(calls) - len(used)} more were set aside because this machine stalled for over 40 ms, whatever the marks did."
                 f"\nRelay lost {sum(c['lost'] for c in used)} of {sum(c['carried'] for c in used)} sound-side packets.")
    return "\n".join(lines)
