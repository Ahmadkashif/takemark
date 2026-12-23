"""How good is a judge of "finished"? The same questions for every judge.

What it is: accuracy with an interval, and the trade between cutting people
off and making them wait, for our models, Smart Turn and plain timers.
Why it exists in a voice agent: one accuracy figure hides which mistake is
made. Cutting in is rude. Waiting is slow. The caller feels both.
"""
from __future__ import annotations

import json

import numpy as np

from p17_turntaking import RESULT_DIR, STORE_DIR
from p17_turntaking.eot.data import QUIET_S, load

SMART_TURN = STORE_DIR / "smart-turn-v3.2-cpu.onnx"
SMART_TURN_PUBLISHED = 0.9426           # English, from the makers' own table, on their whole test set
FALLBACK_S = 3.0                        # after this much silence every judge answers anyway
TIMERS_S = (0.3, 0.5, 0.8, 1.2)


def cached(name: str, make) -> np.ndarray:
    """Scores are worked out once and kept, so a table never needs the model again."""
    path = RESULT_DIR / f"scores_{name}.npy"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, make().astype(np.float32))
    return np.load(path)


def smart_turn(clips, batch: int = 8) -> np.ndarray:
    import onnxruntime

    from p17_turntaking.eot.audio_model import mel

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = onnxruntime.InferenceSession(str(SMART_TURN), options, providers=["CPUExecutionProvider"])
    out = [session.run(None, {"input_features": mel([clips.clip(k) for k in range(i, min(i + batch, len(clips)))]).numpy()})[0].reshape(-1) for i in range(0, len(clips), batch)]
    p = np.clip(np.concatenate(out), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))                          # its output is a probability; every judge here is compared as a logit


def right_share(logits: np.ndarray, facts: list[dict], limit: float = 0.0) -> dict:
    """Recordings are redrawn whole, because pauses in one recording are alike."""
    from p16_agent.measure import interval

    done = np.array([f["done"] for f in facts])
    said = logits > limit
    groups: dict[str, list[float]] = {}
    for f, ok in zip(facts, said == done):
        groups.setdefault(f["group"], []).append(float(ok))
    low, high = interval(list(groups.values()), np.mean)
    return {"clips": len(facts), "right": float((said == done).mean()), "low": low, "high": high,
            "cut_in": float(said[~done].mean()) if (~done).any() else float("nan"), "missed": float((~said[done]).mean()) if done.any() else float("nan")}


def score_table(scores: dict[str, tuple[np.ndarray, list[dict]]]) -> str:
    lines = [f"{'judge':<34}{'clips':>7}{'right':>8}{'95% interval':>18}{'cut in':>9}{'missed':>9}"]
    for name, (logits, facts) in scores.items():
        r = right_share(logits, facts)
        lines.append(f"{name:<34}{r['clips']:>7}{r['right']:>8.1%}{r['low']:>10.1%} to {r['high']:.1%}{r['cut_in']:>8.1%}{r['missed']:>9.1%}")
    return "\n".join(lines)


# [S25] The trade: how often it cuts in, against how long a finished caller waits.
def trade(logits: np.ndarray | None, facts: list[dict], limit: float = 0.0, timer_s: float | None = None) -> tuple[float, float]:
    """(share of pauses cut in on, mean wait in seconds). A judge decides 200 ms in, and says yes or waits for the fallback."""
    done = np.array([f["done"] for f in facts])
    pause = np.array([f["pause_s"] for f in facts])
    wait = np.full(len(facts), timer_s) if logits is None else np.where(logits > limit, QUIET_S, FALLBACK_S)
    return float((wait[~done] < pause[~done]).mean() if logits is None else ((wait[~done] <= pause[~done] + 1e-6)).mean()), float(wait[done].mean())


def curve(logits: np.ndarray, facts: list[dict], points: int = 60) -> list[tuple[float, float, float]]:
    limits = np.quantile(logits, np.linspace(0, 1, points))
    return [(float(limit), *trade(logits, facts, float(limit))) for limit in limits]


def run_anchor(args) -> None:
    """Smart Turn on its own test files, against its published figure."""
    import torch

    torch.set_num_threads(1)                            # slow and steady: this run shares the machine
    clips = load("test")
    logits = cached("smart-turn_test", lambda: smart_turn(clips))
    pick = lambda keep: (np.array([x for x, f in zip(logits, clips.facts) if keep(f)]), [f for f in clips.facts if keep(f)])
    print(score_table({"Smart Turn, English": pick(lambda f: f["language"] == "en"), "  English, synthetic": pick(lambda f: f["language"] == "en" and f["synthetic"]),
                       "  English, real people": pick(lambda f: f["language"] == "en" and not f["synthetic"]), "Smart Turn, Spanish": pick(lambda f: f["language"] == "es")}))
    print(f"published for English: {SMART_TURN_PUBLISHED:.2%}, on all 10 test files. This is 2 of them.")
    pauses = load("pauses")
    logits = cached("smart-turn_pauses", lambda: smart_turn(pauses))
    print("\n" + score_table({"Smart Turn, real pauses": (logits, pauses.facts)}))
    print(f"\n{'on real pauses':<34}{'cut in':>9}{'mean wait':>12}")
    print(f"{'Smart Turn':<34}{trade(logits, pauses.facts)[0]:>9.1%}{trade(logits, pauses.facts)[1]:>10.2f} s")
    for t in TIMERS_S:
        cut, wait = trade(None, pauses.facts, timer_s=t)
        print(f"{f'timer {t} s':<34}{cut:>9.1%}{wait:>10.2f} s")
    print(f"a judge that says no waits for {FALLBACK_S:.0f} s of silence, then answers. Its own thinking time is not in the wait.")
