"""Does it cut people off, and does "mm-hmm" stop it? Two small sets, four judges.

What it is: 30 sentences with a pause for thought, and a set of hums, coughs,
typing and real interruptions, all played into the agent's ears.
Why it exists in a voice agent: these are the two ways to be rude on a call.
The speech is synthetic, so this checks behaviour. It does not show how often
real people will be cut off; `eot fuse` uses real people for that.
"""
from __future__ import annotations

import asyncio
import csv
import hashlib
import json
from functools import lru_cache

import numpy as np

from p17_turntaking import DATA_DIR, MODEL_RATE_HZ, RESULT_DIR, SEED, STORE_DIR
from p17_turntaking.turns.ears import HoldEars, Holdable

ARMS = ("vad300", "vad800", "smartturn", "ours")
SPOKEN_DIR = STORE_DIR / "turns"
FRAME = MODEL_RATE_HZ // 50
PAUSE_S = (0.5, 1.1)                    # drawn evenly, with a fixed seed
AFTER_S, BEFORE_S = 2.0, 0.5            # quiet around each clip
ROOM = 1e-3                             # a little noise, because a real line is never digital silence

# The bar marks where the speaker stops to think. Every name and number is invented.
PAUSE_SENTENCES = (
    "My number is, | five five five, zero one four seven.", "The address is, | twelve Alder Lane.", "I need to move it to, | Thursday morning.",
    "Could you make the second line, | a little slower?", "I think the name was, | Marlow Finch.", "We should try it again with, | more breath at the end.",
    "The code on the box is, | seven two nine.", "I was going to say that, | the pause feels too long.", "It starts at, | a quarter past nine.",
    "Please send the invoice to, | the studio on Birch Street.", "The part I don't like is, | the way it ends.", "Can we go back to, | the opening paragraph?",
    "I would rather read it, | without the music.", "Let me think, it was, | the third take.", "The room number is, | four eighteen.",
    "She said that we need, | two more versions.", "If you could just, | lift the last word.", "My appointment is on, | the ninth of March.",
    "What I really want is, | a softer voice.", "You can call me on, | five five five, zero one two two.", "There is a problem with, | the front door lock.",
    "He wants to know whether, | the price includes parts.", "I'd like to book, | a table for six.", "The title should be, | The Quiet Harbour.",
    "We finished chapter two, and, | chapter three is next.", "I'm looking for, | the blue folder.", "It was recorded in, | a very small room.",
    "Could I get, | the same thing as last time?", "The train leaves from, | platform eleven.", "I'm calling because, | my order never came.",
)
HUMS = ("Mm-hmm.", "Uh-huh.", "Okay.", "Yeah.", "Right.")
FLOOR = ("Wait.", "Stop there.", "Hold on, please.", "No, that's wrong.", "Can you say that again?")
NOISES = ("coughing", "keyboard_typing")            # ESC-50, CC BY-NC: numbers only, never saved, played or shown
NOISES_EACH = 10
TUNED_VOICE = "am_michael"              # one of its hums was heard while the rules were set, so none of its clips count in the headline


@lru_cache(maxsize=3)
def _voice(name: str):
    from p16_agent.voice import Kokoro

    return Kokoro(voice=name, threads=1)


def spoken(text: str, voice: str) -> np.ndarray:
    """16 kHz speech, cut to its first and last sound. Made once."""
    import soxr
    from p16_agent import VOICE_RATE_HZ
    from p16_agent.voice import first_sound, last_sound

    path = SPOKEN_DIR / f"{voice}-{hashlib.sha256(text.encode()).hexdigest()[:12]}.npy"
    if not path.exists():
        x = soxr.resample(_voice(voice).synthesize(text), VOICE_RATE_HZ, MODEL_RATE_HZ)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, x[first_sound(x):last_sound(x)].astype(np.float32))
    return np.load(path)


def split_flow(first: str, rest: str, voice: str) -> tuple[np.ndarray, np.ndarray]:
    """Said in one go, then cut where the second part begins. The voice before the cut does not know a pause is coming."""
    import re

    plain = lambda text: re.sub(r"[^a-z' ]", "", text.lower()).strip()
    sound = spoken(f"{first.strip().rstrip(',')} {rest.strip()}", voice)
    cut = round(_aligner().words(sound, f"{plain(first)} {plain(rest)}")[len(plain(first).split())].start_s * MODEL_RATE_HZ)
    return sound[:cut], sound[cut:]


@lru_cache(maxsize=1)
def _aligner():
    from p17_turntaking.align import Aligner

    return Aligner()


def pause_item(k: int, voices, made: str = "parts") -> dict:
    """`parts`: each half is spoken by itself, with a comma at the end of the first. `flow`: one sentence, cut in two. Then a gap between them."""
    first, rest = PAUSE_SENTENCES[k].split("|")
    voice, gap = voices[k % len(voices)], float(np.random.default_rng([SEED, k]).uniform(*PAUSE_S))
    a, b = split_flow(first, rest, voice) if made == "flow" else (spoken(first.strip(), voice), spoken(rest.strip(), voice))
    return {"id": f"pause-{k + 1:02d}", "sound": np.concatenate([a, np.zeros(round(gap * MODEL_RATE_HZ), dtype=np.float32), b]), "gap_s": gap, "end_s": len(a) / MODEL_RATE_HZ + gap + len(b) / MODEL_RATE_HZ}


def overlap_items(voices) -> list[dict]:
    import soundfile
    import soxr

    out = [{"kind": kind, "id": f"{kind}-{text}-{voice}", "voice": voice, "sound": spoken(text, voice)} for kind, texts in (("hum", HUMS), ("floor", FLOOR)) for text in texts for voice in voices]
    rows = list(csv.DictReader(open(DATA_DIR / "esc50/meta/esc50.csv")))
    for noise in NOISES:
        names = sorted(r["filename"] for r in rows if r["category"] == noise)
        for k in np.random.default_rng(SEED).permutation(len(names))[:NOISES_EACH]:
            x, rate = soundfile.read(DATA_DIR / "esc50/audio" / names[k], dtype="float32")
            out.append({"kind": noise, "id": f"{noise}-{k}", "sound": soxr.resample(x, rate, MODEL_RATE_HZ)})
    return out


def as_frames(sound: np.ndarray, seed: int, after_s: float = AFTER_S) -> list[bytes]:
    x = np.concatenate([np.zeros(round(BEFORE_S * MODEL_RATE_HZ)), sound, np.zeros(round(after_s * MODEL_RATE_HZ))])
    x = x + np.random.default_rng([SEED, seed]).normal(size=len(x)) * ROOM
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    return [pcm[i:i + FRAME].tobytes() for i in range(0, len(pcm) - FRAME + 1, FRAME)]


# [S30] Cut in: the ears said "finished" while the speaker still had words to say.
def pause_trial(ears, item: dict, seed: int) -> dict:
    ends = [e.sure_s - BEFORE_S for f in as_frames(item["sound"], seed, after_s=3.5) for e in ears.push(f) if e.kind == "end"]
    late = [t for t in ends if t >= item["end_s"] - 0.1]
    return {"id": item["id"], "gap_s": round(item["gap_s"], 3), "cut_in": any(t < item["end_s"] - 0.1 for t in ends), "wait_s": round(late[0] - item["end_s"], 3) if late else None,
            "judge_ms": [a["ms"] for a in getattr(ears, "asked", [])]}


class _Line(Holdable):
    """Only remembers whether it is held."""


async def overlap_trial(item: dict, seed: int, transcribe) -> dict:
    """In real time, because Whisper's thinking time is part of the answer."""
    from p16_agent.ears import TurnEars

    line, held_at, stopped_at = _Line(), None, None
    ears = HoldEars(TurnEars(), line, lambda: stopped_at is None, transcribe)
    loop = asyncio.get_running_loop()
    begin = loop.time()
    for n, frame in enumerate(as_frames(item["sound"], seed)):
        await asyncio.sleep(max(0.0, begin + (n + 1) * 0.02 - loop.time()))
        events = ears.push(frame)
        now = (n + 1) * 0.02 - BEFORE_S
        held_at = now if held_at is None and (line.held or events) else held_at
        if stopped_at is None and any(e.kind == "start" for e in events):
            stopped_at = now
    plain = TurnEars()
    vad_stops = any(e.kind == "start" for f in as_frames(item["sound"], seed) for e in plain.push(f))
    return {"id": item["id"], "kind": item["kind"], "voice": item.get("voice"), "vad_stops": vad_stops, "stops": stopped_at is not None, "quiet_after_s": held_at, "stopped_after_s": stopped_at,
            "holds": [entry["held_ms"] for entry in ears.log if entry["what"] == "went on"], "why": [entry["why"] if item["kind"] in ("hum", "floor") else entry["what"] for entry in ears.log]}


def pauses(args) -> None:
    from p16_agent import CALLER_VOICES
    from p17_turntaking.turns.mind import make_ears

    items = [pause_item(k, CALLER_VOICES, args.made) for k in range(len(PAUSE_SENTENCES))]
    out = {arm: [pause_trial(make_ears(arm, args.name, args.fallback_ms), item, k) for k, item in enumerate(items)] for arm in args.arm}
    (RESULT_DIR / f"turns_pauses{'_flow' if args.made == 'flow' else ''}.json").write_text(json.dumps(out, indent=1))
    print(f"{len(items)} sentences with a pause of {PAUSE_S[0]} to {PAUSE_S[1]} s inside. Kokoro voices, so this is synthetic speech. " + ("Each half was spoken by itself." if args.made == "parts" else "Each was spoken in one go, then cut."))
    print(f"{'ears':<12}{'cut in':>10}{'wait after the end, p50':>26}{'p95':>9}{'judge p50':>12}")
    for arm, rows in out.items():
        waits, thinks = [r["wait_s"] for r in rows if r["wait_s"] is not None], [ms for r in rows for ms in r["judge_ms"]]
        print(f"{arm:<12}{sum(r['cut_in'] for r in rows):>4} of {len(rows)}{np.median(waits):>24.2f} s{np.quantile(waits, 0.95):>7.2f} s" + (f"{np.median(thinks):>9.0f} ms" if thinks else f"{'-':>12}"))
    print(f"a judge that says no waits {args.fallback_ms} ms. The judge's own thinking time is on top of the wait.")


def backchannel(args) -> None:
    from p16_agent import CALLER_VOICES
    from p16_agent.stt import Whisper
    from p17_turntaking.turns.short_words import ShortWords

    stt = Whisper(threads=args.threads, hint=False)
    words = ShortWords(stt)
    words.recognize(bytes(MODEL_RATE_HZ * 2))       # the first call is slow
    items = overlap_items(CALLER_VOICES)

    async def run() -> list[dict]:
        return [await overlap_trial(item, k, words.transcribe) for k, item in enumerate(items)]
    rows = asyncio.run(run())
    stt.close()
    (RESULT_DIR / "turns_backchannel.json").write_text(json.dumps(rows, indent=1))
    print("Someone makes a sound while the agent speaks. Hums and interruptions are Kokoro voices. Coughs and typing are real recordings (ESC-50, numbers only).")
    print(overlap_table(rows))


def overlap_table(rows: list[dict]) -> str:
    """The voice that was heard while the rules were set has its own rows and is in no headline."""
    lines = [f"{'sound':<30}{'clips':>6}{'plain detector stops':>22}{'hold first stops':>18}{'gap when it goes on, p50':>26}{'worst':>9}"]
    fresh = [r for r in rows if r["voice"] != TUNED_VOICE]
    parts = [(kind, [r for r in fresh if r["kind"] == kind]) for kind in ("hum", *NOISES, "floor")]
    parts += [(f"{kind}, voice used in tuning", [r for r in rows if r["kind"] == kind and r["voice"] == TUNED_VOICE]) for kind in ("hum", "floor")]
    for name, some in parts:
        gaps = [ms for r in some for ms in r["holds"]]
        lines.append(f"{name:<30}{len(some):>6}{sum(r['vad_stops'] for r in some):>22}{sum(r['stops'] for r in some):>18}" + (f"{np.median(gaps):>23.0f} ms{max(gaps):>6.0f} ms" if gaps else f"{'-':>26}"))
    lines.append("hums that stopped it, by word: " + (", ".join(f"{text} {n} of {len(all_)}" for text in HUMS for all_ in [[r for r in fresh if r["id"].startswith(f"hum-{text}-")]] for n in [sum(r["stops"] for r in all_)] if n) or "none"))
    quiet = [1000 * r["quiet_after_s"] for r in fresh if r["kind"] == "floor" and r["quiet_after_s"] is not None]
    lines.append(f"real interruptions: the agent goes quiet {np.median(quiet):.0f} ms after the first sound (p50), worst {max(quiet):.0f} ms")
    return "\n".join(lines)


def run_turns(args) -> None:
    {"pauses": pauses, "backchannel": backchannel}[args.set](args)
