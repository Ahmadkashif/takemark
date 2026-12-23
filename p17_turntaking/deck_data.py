"""`deck-data`: the numbers behind the deck's moving pictures, taken from saved results only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from p17_turntaking import MODEL_RATE_HZ, RESULT_DIR

PEAK_STEP_S = 0.02
STAMPS = ("audio time", "wall clock", "arrival")
DEMO_LINES = ("clean", "loss 5%", "RTT +150 ms", "loss 5%, jitter, RTT")


def lines(name: str) -> list[dict]:
    return [json.loads(line) for line in (RESULT_DIR / name).read_text().splitlines()]


def demo(take_id: str = "dev01") -> dict:
    from p17_turntaking.script import load, take_audio

    take = next(t for t in load("dev")[1] if t["id"] == take_id)
    audio, size = take_audio(tuple(take["files"])), round(PEAK_STEP_S * MODEL_RATE_HZ)
    peaks = np.abs(audio[:len(audio) // size * size]).reshape(-1, size).max(1)
    rows = [r for r in lines("marks_dev.jsonl") if r["take"] == take_id and "error_ms" in r]
    starts = {m["id"]: m["sample"] / MODEL_RATE_HZ for m in take["marks"]}
    marks = {name: [{s: round(starts[r["mark"]] + r["error_ms"][s] / 1000, 3) for s in STAMPS} for r in rows if r["condition"] == name and r["seed"] == 1][:5] for name in DEMO_LINES}
    return {"seconds": round(len(audio) / MODEL_RATE_HZ, 2), "step_s": PEAK_STEP_S, "peaks": [round(float(p), 2) for p in peaks / peaks.max()], "words": [[w["text"].lower(), w["start_s"]] for w in take["words"]], "marks": marks}


def errors() -> dict:
    rows = [r for r in lines("marks_test.jsonl") if "error_ms" in r]
    return {name: {s: [round(abs(r["error_ms"][s]), 1) for r in rows if r["condition"] == name] for s in STAMPS} for name in dict.fromkeys(r["condition"] for r in rows)}


def transport() -> dict:
    out: dict = {}
    for r in lines("transport.jsonl"):
        out.setdefault(r["condition"], {}).setdefault(r["kind"], []).append(r)
    return {c: {k: {"p50": round(float(np.median([r["reply_ms"] for r in rows]))), "p95": round(float(np.percentile([r["reply_ms"] for r in rows], 95))), "hole": max(r["longest_hole_ms"] for r in rows)}
                for k, rows in kinds.items()} for c, kinds in out.items()}


def channel() -> dict:
    out: dict = {}
    for r in json.loads((RESULT_DIR / "channel.json").read_text()):
        out.setdefault(r["condition"], []).append({"mode": r["mode"], "never": r["never_arrived"], "p50": r["p50_ms"], "p95": r["p95_ms"], "worst": r["worst_ms"]})
    return out


def trade() -> dict:
    """Cut-ins against waiting on real pauses. The judge's limit and fallback were chosen on the other half."""
    from p17_turntaking.eot.data import load
    from p17_turntaking.eot.evaluate import TIMERS_S, best_pair, trade as cost

    facts, out, half = load("pauses").facts, {}, []
    for path in sorted(RESULT_DIR.glob("scores_*_pauses.npy")):
        if path.stem.startswith(("scores_pitch", "scores_text")):       # facts, and a judge that is not in the plot
            continue
        points = [best_pair(np.load(path), facts, cost(None, facts, timer_s=t)[0]) for t in TIMERS_S[1:]]
        half = points[0]["test"]
        out[path.stem[7:-7]] = [[round(100 * p["cut_in"], 1), round(p["wait_s"], 2)] for p in points]
    return out | {"timer": [[round(100 * cost(None, half, timer_s=t)[0], 1), t] for t in TIMERS_S]}


def run_deck_data(args) -> None:
    Path(args.to).write_text(json.dumps({"demo": demo(), "errors": errors(), "transport": transport(), "channel": channel(), "trade": trade()}))
    print(f"{Path(args.to).stat().st_size / 1000:.0f} kB")
