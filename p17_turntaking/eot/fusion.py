"""Sound, words and pitch together, joined by a few numbers.

What it is: a logistic regression on the audio model's score, the text
model's score and how the pitch moved at the end.
Why it exists in a voice agent: the voice can say "done" while the words say
"not yet". The question is whether listening to both is worth the extra CPU.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from p17_turntaking import MODEL_RATE_HZ, RESULT_DIR
from p17_turntaking.eot.audio_model import WEIGHT_DIR, is_held_back
from p17_turntaking.eot.data import Clips, load
from p17_turntaking.eot.evaluate import cached, pair_table, score_table, smart_turn

HOP_S, TAIL_S = 0.01, 0.6               # pitch every 10 ms, over the last 600 ms that has a voice in it
FEWEST_VOICED = 8
QUIETEST_DB = 40                        # a voice this far under the loudest moment is not used
NAMES = ("audio", "words", "pitch slope", "pitch drop", "no pitch", "speech seconds")


def loud_enough(x: np.ndarray, hop: int, frames: int) -> np.ndarray:
    """Pure digital silence repeats perfectly, so YIN calls it voiced. Loudness says otherwise."""
    padded = np.pad(np.asarray(x, dtype=np.float64), (0, max(0, frames * hop - len(x))))[:frames * hop]
    level = np.sqrt((padded.reshape(frames, hop) ** 2).mean(1))
    return level > max(1e-4, level.max() * 10 ** (-QUIETEST_DB / 20))


# [S27] Did the voice fall? In semitones, so a low voice and a high voice count the same.
def pitch_facts(x: np.ndarray, rate: int = MODEL_RATE_HZ) -> tuple[float, float, float]:
    """(slope in semitones a second, last value against the median, 1 when there was too little voice)."""
    from p03_endpointer.pitch.yin import track

    f0, voiced = track(np.asarray(x, dtype=np.float64), rate, round(HOP_S * rate))
    good = np.flatnonzero(voiced & (f0 > 0) & loud_enough(x, round(HOP_S * rate), len(f0)))
    tail = good[good > good[-1] - round(TAIL_S / HOP_S)] if len(good) else good
    if len(tail) < FEWEST_VOICED:
        return 0.0, 0.0, 1.0
    notes = 12 * np.log2(f0[tail])
    slope = np.polyfit(tail * HOP_S, notes, 1)[0]
    return float(np.clip(slope, -60, 60)), float(np.clip(notes[-3:].mean() - np.median(12 * np.log2(f0[good])), -24, 24)), 0.0


def fit(x: np.ndarray, done: np.ndarray, use: tuple[int, ...], pull: float = 1.0, steps: int = 50) -> dict:
    """Newton's method. `pull` keeps the weights small; the base rate is left free."""
    middle, spread = x[:, use].mean(0), x[:, use].std(0) + 1e-6
    z = np.column_stack([(x[:, use] - middle) / spread, np.ones(len(x))])
    w, hold = np.zeros(z.shape[1]), np.diag([pull] * len(use) + [0.0])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        step = np.linalg.solve((z * (p * (1 - p))[:, None]).T @ z + hold + 1e-9 * np.eye(len(w)), z.T @ (p - done) + hold @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return {"use": list(use), "middle": middle.tolist(), "spread": spread.tolist(), "weights": w.tolist()}


def score(model: dict, x: np.ndarray) -> np.ndarray:
    z = (x[:, model["use"]] - np.array(model["middle"])) / np.array(model["spread"])
    return z @ np.array(model["weights"][:-1]) + model["weights"][-1]


def fingerprint(kind: str, name: str) -> str:
    return hashlib.sha256((WEIGHT_DIR / f"{kind}-{name}.pt").read_bytes()).hexdigest()[:8]


def audio_scores(clips: Clips, split: str, name: str, batch: int = 16) -> np.ndarray:
    from p17_turntaking.eot.audio_model import AudioModel, mel

    def make() -> np.ndarray:
        model = AudioModel().load(name)
        with torch.inference_mode():
            return np.concatenate([model(mel([clips.clip(k) for k in range(i, min(i + batch, len(clips)))])).numpy() for i in range(0, len(clips), batch)])

    return cached(f"audio-{name}-{fingerprint('audio', name)}_{split}", make)


def everything(split: str, args) -> tuple[Clips, np.ndarray]:
    """English clips with all six columns. For `train`, only the clips no model learned from."""
    from p17_turntaking.eot import train_text

    clips = train_text.chosen(split)
    if split == "train":
        clips, split = clips.keep(is_held_back), "held"
    pitch = cached(f"pitch_{split}", lambda: np.array([(*pitch_facts(clips.clip(i)), len(clips.clip(i)) / MODEL_RATE_HZ) for i in range(len(clips))]))
    words = train_text.saved_words("train" if split == "held" else split)
    texts = [words[f["id"]] for f in clips.facts]
    text = cached(f"text-{args.name}-{fingerprint('text', args.name)}_{split}", lambda: train_text.predict(train_text.TextModel().load(args.name), texts))
    return clips, np.column_stack([audio_scores(clips, split, args.name), text, pitch])


HEADLINE = "audio + words + pitch"        # named before any test clip was scored
SETTINGS = RESULT_DIR / "fusion.json"
MIXES = {"audio + words": (0, 1), "audio + pitch": (0, 2, 3, 4), "audio + words + pitch": (0, 1, 2, 3, 4, 5)}


def paired(a: np.ndarray, b: np.ndarray, facts: list[dict]) -> tuple[float, float, float]:
    """How much more often `a` is right than `b`, with whole recordings redrawn."""
    from p16_agent.measure import interval

    done = np.array([f["done"] for f in facts])
    gain = ((a > 0) == done).astype(float) - ((b > 0) == done)
    groups: dict[str, list[float]] = {}
    for f, g in zip(facts, gain):
        groups.setdefault(f["group"], []).append(float(g))
    return (float(gain.mean()), *interval(list(groups.values()), np.mean))


def save(models: dict[str, dict], name: str, clips: int) -> None:
    """The settings are committed before a test clip is scored, with the prints of the two models they belong to."""
    SETTINGS.write_text(json.dumps({"headline": HEADLINE, "limit": 0.0, "fitted_on": f"{clips} held-back English clips",
                                    "models": {kind: fingerprint(kind, name) for kind in ("audio", "text")}, "columns": NAMES, "mixes": models}, indent=1) + "\n")


def load_models(name: str) -> dict[str, dict]:
    """The frozen mixes. They are refused if a model under them has changed."""
    saved = json.loads(SETTINGS.read_text())
    if saved["models"] != {kind: fingerprint(kind, name) for kind in ("audio", "text")}:
        raise SystemExit("the settings in fusion.json belong to other weights: run `eot fuse --fit` first")
    return saved["mixes"]


def run_fuse(args) -> None:
    """With `--fit`, choose the weights on held-back clips. Without it, score every judge on clips it has never met."""
    torch.set_num_threads(args.threads)
    if args.fit:
        return fit_mixes(args)
    models = load_models(args.name)
    for split in args.splits:
        score_split(split, models, args)


def fit_mixes(args) -> None:
    held, x = everything("train", args)
    done = np.array([f["done"] for f in held.facts], dtype=float)
    models = {name: fit(x, done, use) for name, use in MIXES.items()}
    save(models, args.name, len(held))
    print(f"fitted on {len(held)} held-back clips. Weights, each for one standard deviation:")
    for name, m in models.items():
        print(f"  {name:<24}" + ", ".join(f"{NAMES[k]} {w:+.2f}" for k, w in zip(m["use"], m["weights"])))
    print("\nthe same held-back clips, so the mixes have seen the answers:")
    print(score_table({"audio": (x[:, 0], held.facts), "words": (x[:, 1], held.facts), **{name: (score(m, x), held.facts) for name, m in models.items()}}))


def score_split(split: str, models: dict[str, dict], args) -> None:
    clips, x = everything(split, args)
    smart = cached(f"smart-turn_{split}", lambda: smart_turn(load(split)))
    smart = smart[[f["language"] == "en" for f in load(split).facts]]
    judges = {"Smart Turn v3.2": smart, "audio": x[:, 0], "words": x[:, 1], **{name: score(m, x) for name, m in models.items()}}
    np.save(RESULT_DIR / f"scores_fused-{args.name}_{split}.npy", judges[HEADLINE].astype(np.float32))
    print(f"\n{split}, English\n" + score_table({name: (s, clips.facts) for name, s in judges.items()}))
    gain, low, high = paired(judges[HEADLINE], judges["audio"], clips.facts)
    print(f"all three against audio alone: {100 * gain:+.1f} points, 95% interval {100 * low:+.1f} to {100 * high:+.1f}")
    if split == "pauses":
        print("\nlimit and fallback timer chosen on half of the recordings, scored on the other half")
        print(pair_table(judges, clips.facts))
        for cohort in sorted({f["cohort"] for f in clips.facts}):
            mask = np.array([f["cohort"] == cohort for f in clips.facts])
            facts = [f for f, m in zip(clips.facts, mask) if m]
            gain, low, high = paired(judges[HEADLINE][mask], judges["audio"][mask], facts)
            print(f"\n{cohort}: all three against audio alone {100 * gain:+.1f} points, {100 * low:+.1f} to {100 * high:+.1f}")
            print(score_table({name: (s[mask], facts) for name, s in judges.items()}))
