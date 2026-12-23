"""`reproduce`: does the saved work still say what the deck says?

What it is: four checks. Package versions, file checksums, every saved table
built again from its saved results, and a small fresh sample of live runs.
`--plan` prints the commands that make everything from nothing.
Why it exists in a voice agent: a result nobody can run again is an opinion.
"""
from __future__ import annotations

import asyncio
import importlib.metadata as metadata
from types import SimpleNamespace

import numpy as np

from p17_turntaking import OUTPUT_DIR, REPO_DIR, RESULT_DIR, STORE_DIR

FEW_CLIPS = 24
CLOSE_LOGIT = 1e-3
CLOSE_MS = 40                           # two frames of sound
PLAN = ("fetch", "align --check", "marks --split dev", "marks --split test --seeds 1 2 3", "channel", "transport", "eot clips", "eot anchor", "eot train-audio", "eot words",
        "eot train-text", "eot fuse --fit", "eot fuse", "eot compare", "eot export", "turns --set pauses", "turns --set backchannel", "agent", "plots", "reproduce --check")


def version_problems() -> list[str]:
    lines = (line.split("#")[0].strip() for line in (REPO_DIR / "requirements-extra.txt").read_text().splitlines())
    pins = dict(line.split("==") for line in lines if line)
    return [f"{name} is {metadata.version(name)}, pinned {wanted}" for name, wanted in pins.items() if metadata.version(name) != wanted]


def checksum_problems() -> tuple[int, list[str]]:
    from p17_turntaking.fetch import known_sums, sha256

    here = {name: STORE_DIR / name for name in known_sums() if (STORE_DIR / name).exists()}
    return len(here), [name for name, path in here.items() if sha256(path) != known_sums()[name]]


def tables() -> dict[str, str]:
    """Each saved text that can be made from saved results alone."""
    from p17_turntaking import report, run_marks, run_transport

    made = {"marks_dev.txt": lambda: report.marks_table(run_marks.read(RESULT_DIR / "marks_dev.jsonl")), "marks_test.txt": lambda: report.marks_table(run_marks.read(RESULT_DIR / "marks_test.jsonl")),
            "transport.txt": lambda: run_transport.table(run_transport.read(RESULT_DIR / "transport.jsonl"))}
    return {name: make() for name, make in made.items() if (OUTPUT_DIR / name).exists()}


def same_scores(judge: str, stored: str, language: str | None) -> tuple[float, int]:
    """The largest difference between stored scores and fresh ones, on a few test clips."""
    from p17_turntaking.eot.data import bundle, load
    from p17_turntaking.eot.evaluate import smart_turn

    clips, old = load("test", language), np.load(RESULT_DIR / f"scores_{stored}_test.npy")
    chosen = np.random.default_rng(0).choice(len(clips), FEW_CLIPS, replace=False)
    few = bundle([((clips.clip(i) * 32768).astype(np.int16), clips.facts[i]) for i in chosen])
    if judge == "smart turn":
        new = np.concatenate([smart_turn(few, batch=1)])
    else:
        import torch

        from p17_turntaking.eot.audio_model import AudioModel, mel
        model = AudioModel().load(judge)
        with torch.inference_mode():
            new = np.concatenate([model(mel([few.clip(k)])).numpy() for k in range(len(few))])
    return float(np.abs(new - old[chosen]).max()), len(few)


def fresh_marks() -> tuple[int, int, float]:
    """One dev call on a clean line and one on the worst line: every mark within two frames of its word?"""
    from p17_turntaking.net.jitter import BUFFER_MS
    from p17_turntaking.net.relay import CONDITIONS
    from p17_turntaking.run_marks import one_call
    from p17_turntaking.marks import REPEATS
    from p17_turntaking.script import load

    args = SimpleNamespace(buffer_ms=BUFFER_MS, inject="none", repeats=REPEATS, reaction_ms=0.0)
    rows = [r for name in ("clean", "loss 5%, jitter, RTT") for r in asyncio.run(one_call(load("dev")[1][0], name, CONDITIONS[name], 9, args))]
    errors = [abs(r["error_ms"]["audio time"]) for r in rows if "error_ms" in r]
    return sum(e <= CLOSE_MS for e in errors), len(rows), max(errors, default=float("nan"))


# [S34] The check prints what it compared, so "OK" always means something.
def run_reproduce(args) -> int:
    if not args.check:
        print("\n".join(f"./vl -m p17_turntaking {step}" for step in PLAN))
        return 0
    bad = version_problems()
    print("\n".join(bad) or "package versions match the pins")
    count, wrong = checksum_problems()
    print(f"checksums: {count - len(wrong)} of {count} downloaded files match" + "".join(f"\n  differs: {name}" for name in wrong))
    bad += wrong
    for name, text in tables().items():
        same = text.strip() in (OUTPUT_DIR / name).read_text()
        print(f"table {name}: {'the same, built again from saved results' if same else 'DIFFERS'}")
        bad += [] if same else [name]
    ours = sorted(p.name[7:-9] for p in RESULT_DIR.glob(f"scores_audio-{args.name}-*_test.npy") if "int8" not in p.name)
    for judge, stored, language in (("smart turn", "smart-turn", None), *((args.name, name, "en") for name in ours)):
        gap, clips = same_scores(judge, stored, language)
        print(f"{stored}: {clips} test clips scored again, largest difference {gap:.1e}")
        bad += [stored] if gap > CLOSE_LOGIT else []
    close, marks, worst = fresh_marks()
    print(f"live marks: {close} of {marks} within {CLOSE_MS} ms of the word, worst {worst:.1f} ms")
    bad += [] if close >= marks - 1 else ["live marks"]
    print("OK" if not bad else f"NOT the same: {', '.join(bad)}")
    return 1 if bad else 0
