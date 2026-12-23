"""The deck's figures, drawn from saved results only. Nothing is measured here."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from p17_turntaking import OUTPUT_DIR, RESULT_DIR

INK, MUTED, GRID = "#111827", "#667285", "#e3e8ef"
COLOURS = {"Smart Turn": "#1e4fa0", "ours, sound": "#c2573a", "ours, all three": "#1f6b3a"}
STAMP_COLOURS = {"audio time": "#1f6b3a", "wall clock": "#1e4fa0", "arrival": "#b3261e"}


def _axes(width: float = 8, height: float = 4.6):
    fig, ax = plt.subplots(figsize=(width, height))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, name: str) -> str:
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / name, dpi=140)
    plt.close(fig)
    return name


# [S25] A trade, not a race: every point pays for fewer cut-ins with a longer wait.
def trade_plot(judges: dict[str, np.ndarray], facts: list[dict]) -> str:
    """Timers and judges on the same half of the recordings; the judges were tuned on the other half."""
    from p17_turntaking.eot.evaluate import TIMERS_S, best_pair, trade

    fig, ax = _axes()
    test = None
    for name, logits in judges.items():
        points = []
        for t in TIMERS_S[1:]:
            r = best_pair(logits, facts, trade(None, facts, timer_s=t)[0])
            test = r["test"]
            points.append((100 * r["cut_in"], r["wait_s"]))
        ax.plot(*zip(*points), "o-", color=COLOURS[name], label=f"{name}, with its own fallback timer", markersize=8, linewidth=1.5)
    timers = [(100 * trade(None, test, timer_s=t)[0], t) for t in TIMERS_S[1:]]
    ax.plot(*zip(*timers), "s--", color=INK, label="plain silence timer", markersize=8, linewidth=1.2)
    for (x, y), t in zip(timers, TIMERS_S[1:]):
        ax.annotate(f"{t} s", (x, y), xytext=(8, 6), textcoords="offset points", color=INK)
    ax.set(xlabel="pauses it cut in on (%)", ylabel="mean wait after the end (s)", xlim=(0, None), ylim=(0, None))
    ax.set_title("Real people's pauses, half of the recordings. Down and left is better.", loc="left", fontsize=11, color=MUTED)
    ax.legend(frameon=False)
    return _save(fig, "trade.png")


def stamps_plot() -> str:
    """First tries only, every mark that landed."""
    from p17_turntaking.net.relay import CONDITIONS

    rows = [json.loads(line) for line in (RESULT_DIR / "marks_test.jsonl").read_text().splitlines()]
    fig, ax = _axes(9, 4.6)
    for k, name in enumerate(CONDITIONS):
        for j, (stamp, colour) in enumerate(STAMP_COLOURS.items()):
            y = [abs(r["error_ms"][stamp]) for r in rows if r["condition"] == name and "error_ms" in r]
            x = k + (j - 1) * 0.25 + np.random.default_rng(k).uniform(-0.08, 0.08, len(y))
            ax.scatter(x, np.maximum(y, 0.05), s=7, color=colour, alpha=0.35, label=stamp if k == 0 else None, linewidths=0)
    ax.axhline(40, color=INK, linewidth=1, linestyle="--")
    ax.text(len(CONDITIONS) - 0.5, 44, "40 ms, two frames", ha="right", color=INK, fontsize=9)
    ax.set_yscale("log")
    ax.set_xticks(range(len(CONDITIONS)), [name.replace(", ", ",\n") for name in CONDITIONS], fontsize=9)
    ax.set_ylabel("distance from the word's start (ms)")
    ax.legend(frameon=False, ncol=3, loc="lower right")
    return _save(fig, "stamps.png")


def run_plots(args) -> None:
    from p17_turntaking.eot.data import load

    print(stamps_plot())
    path = RESULT_DIR / "scores_smart-turn_pauses.npy"
    if path.exists():
        judges = {"Smart Turn": np.load(path)}
        for name, file in (("ours, sound", f"scores_audio-{args.name}-*_pauses.npy"), ("ours, all three", f"scores_fused-{args.name}_pauses.npy")):
            judges |= {name: np.load(p) for p in sorted(RESULT_DIR.glob(file))}
        print(trade_plot(judges, load("pauses").facts))
