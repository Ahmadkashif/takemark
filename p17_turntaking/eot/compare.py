"""What each part of the fused model adds, from the saved scores.

What it is: the mixes side by side, two at a time, with whole recordings
redrawn for the interval. It was written after the scores had been seen, so
it explains the result and chooses nothing.
Why it exists in a voice agent: words cost a transcript for every pause. That
is only worth it if they add something the sound didn't have.
"""
from __future__ import annotations

import numpy as np

from p17_turntaking import RESULT_DIR
from p17_turntaking.eot.data import load
from p17_turntaking.eot.fusion import fingerprint, load_models, paired, score

PAIRS = (("audio + words", "audio"), ("audio + pitch", "audio"), ("audio + words + pitch", "audio + words"), ("audio + words + pitch", "Smart Turn v3.2"))


def run_compare(args) -> None:
    models = load_models(args.name)
    print(f"{'':<8}{'judge':<24}{'against':<18}{'points':>7}      95% interval")
    for split in ("test", "pauses"):
        everyone = load(split).facts
        english = np.array([f["language"] == "en" for f in everyone])
        facts = [f for f in everyone if f["language"] == "en"]
        saved = lambda name: np.load(RESULT_DIR / f"scores_{name}_{split}.npy")
        parts = [saved(f"{kind}-{args.name}-{fingerprint(kind, args.name)}") for kind in ("audio", "text")]
        x = np.column_stack([*parts, saved("pitch")])
        judges = {"audio": x[:, 0], "Smart Turn v3.2": saved("smart-turn")[english], **{name: score(m, x) for name, m in models.items()}}
        for a, b in PAIRS:
            gain, low, high = (100 * v for v in paired(judges[a], judges[b], facts))
            print(f"{split:<8}{a:<24}{b:<18}{gain:>+7.1f}   {low:+.1f} to {high:+.1f}")
    print("worked out after the scores had been seen; nothing was chosen with it")
