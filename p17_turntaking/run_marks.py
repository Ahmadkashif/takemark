"""`marks`: play the takes through a bad network and see where the director's marks land.

What it is: every take is one WebRTC call. The scripted director listens and
clicks. Each mark is judged against the frozen answer key, under all three
stamps at once. Runs are saved one call at a time, so they can stop and resume.
Why it exists in a voice agent: this is the number the customer asks for.
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace

import numpy as np

from p17_turntaking import MODEL_RATE_HZ, NET_RATE_HZ, RESULT_DIR
from p17_turntaking.director import Director
from p17_turntaking.marks import REPEAT_GAP_MS, REPEATS, SLATE_AT_S, TAKE_AT_S, Inbox, Mark, error_ms, inside_word, pack, positions, slate
from p17_turntaking.net.jitter import BUFFER_MS, Player
from p17_turntaking.net.relay import CONDITIONS, Relay, Weather
from p17_turntaking.script import load, take_audio

FAULTS = ("none", "count-from-first", "clock-drift", "drop-is-skip", "one-shot-marks")
DROPPED_FIRST = 5                       # packets lost at the very start, in `count-from-first`
DRIFT_PPM, INTO_SESSION_S = 50, 3600    # an ordinary clock error, one hour into a recording session
TAIL_S = 1.6                            # time for late marks to arrive
TOGETHER = 1                            # calls at the same time in one process; more is faster and less steady
WITHIN_MS = 40                          # two packets
# The stall rule, frozen before the first test call. It came after the first dev runs, which this machine had spoiled.
STALL_MS = 40                           # a call counts only if our own clocks never fell behind by more
MOST_REJECTED = 0.20                    # if more calls than this are set aside in any condition, stop and ask
TRIES = 6


def timeline(audio: np.ndarray) -> np.ndarray:
    """Slates, then the take, at 48 kHz."""
    from scipy.signal import resample_poly

    sound = np.zeros(int((TAKE_AT_S + len(audio) / MODEL_RATE_HZ + TAIL_S) * NET_RATE_HZ), dtype=np.float32)
    for n, at_s in enumerate(SLATE_AT_S):
        part = slate(n, NET_RATE_HZ)
        sound[int(at_s * NET_RATE_HZ):][:len(part)] = part
    up = resample_poly(audio, NET_RATE_HZ // MODEL_RATE_HZ, 1).astype(np.float32)
    sound[int(TAKE_AT_S * NET_RATE_HZ):][:len(up)] = up
    return sound


def warm_up() -> None:
    """Load every library and codec before the clock starts, not on the first packet."""
    from p17_turntaking.director import search
    from p17_turntaking.net.jitter import OpusEars

    from aiortc.codecs.opus import OpusEncoder
    from aiortc.codecs.base import EncoderConfig
    from av import AudioFrame

    OpusEars()
    frame = AudioFrame.from_ndarray(np.zeros((1, 960), dtype="<i2"), format="s16", layout="mono")
    frame.sample_rate, frame.pts = NET_RATE_HZ, 0
    OpusEncoder().encode(frame, config=EncoderConfig(content_hint="", max_payload_size=1200, target_bitrate=None))
    search(np.random.default_rng(0).normal(0, 0.1, NET_RATE_HZ).astype(np.float32), {0: slate(0, MODEL_RATE_HZ)})


# [S7] One take, one call, five marks.
async def one_call(take: dict, name: str, weather: Weather, seed: int, args) -> list[dict]:
    from p17_turntaking.net.rtc import Pair

    audio = take_audio(tuple(take["files"]))
    relay = await Relay(weather, seed).open()
    relay.drop_first_media = DROPPED_FIRST if args.inject == "count-from-first" else 0
    player, inbox, sent = Player(args.buffer_ms, skip_lost=args.inject == "drop-is-skip"), Inbox(), {}
    pair = Pair(timeline(audio), relay, player, lambda text: inbox.receive(text, time.monotonic()), reliable=args.repeats == 0)
    drift_s = DRIFT_PPM * 1e-6 * INTO_SESSION_S if args.inject == "clock-drift" else 0.0
    loop = asyncio.get_running_loop()
    copies = 1 if args.inject == "one-shot-marks" or args.repeats == 0 else args.repeats

    def send(mark: Mark) -> None:
        sent[mark.id] = time.monotonic()
        for n in range(copies):
            loop.call_later(n * REPEAT_GAP_MS / 1000, pair.channel.send, pack(mark))

    director = Director(player, take, audio, send, clock=lambda: time.time() + drift_s, reaction_ms=args.reaction_ms)
    warm_up()
    await pair.connect()
    relay.start_weather()
    tasks = [asyncio.create_task(player.run()), asyncio.create_task(director.run())]
    pair.microphone.go.set()
    await asyncio.sleep(len(pair.microphone.sound) / NET_RATE_HZ + weather.one_way_ms / 1000 + 0.5)
    for task in tasks:
        task.cancel()
    crashed = [t.exception() for t in tasks if t.done() and not t.cancelled() and t.exception()]
    if crashed:
        raise crashed[0]
    side = {"filled": player.counts["filled"], "played": player.counts["played"], "late_packets": player.counts["late"], "late_ticks": player.counts["late_ticks"],
            "slates": len(director.slates), "lost": relay.fates["a"].lost, "carried": relay.fates["a"].seen, "source_late_ms": round(pair.microphone.latest_ms, 1),
            "player_late_ms": round(player.worst_tick_ms, 1)}
    side["steady"] = max(side["source_late_ms"], side["player_late_ms"]) <= STALL_MS
    rows = [judge(m, inbox, director, sent, pair.microphone, args) for m in take["marks"]]
    await pair.close()
    return [{"condition": name, "seed": seed, "take": take["id"], **row, "call": side} for row in rows]


def judge(mark: dict, inbox: Inbox, director: Director, sent: dict, microphone, args) -> dict:
    """What became of one mark. A lost mark has no position and so no error."""
    if mark["id"] not in sent:
        return {"mark": mark["id"], "fate": "word not heard", "match": director.best.get(mark["id"], 0.0)}
    if mark["id"] not in inbox.marks:
        return {"mark": mark["id"], "fate": "mark lost", **director.log[mark["id"]]}
    got, arrived = inbox.marks[mark["id"]]
    hand_s = arrived - sent[mark["id"]]
    from p17_turntaking.director import HAND_S

    wall_zero = microphone.started_wall
    places = positions(got, arrived - HAND_S, microphone.started_mono, count_from_first=args.inject == "count-from-first")
    places["wall clock"] = got.wall_s - wall_zero
    return {"mark": mark["id"], "fate": "landed", "delivery_ms": round(hand_s * 1000, 1), **director.log[mark["id"]],
            "error_ms": {k: round(error_ms(v, mark), 2) for k, v in places.items()}, "inside": {k: bool(inside_word(v, mark)) for k, v in places.items()}}


def result_path(split: str, args):
    tag = "" if args.inject == "none" else f"_{args.inject}"
    tag += "" if args.repeats == REPEATS else f"_repeats{args.repeats}"
    tag += "" if args.buffer_ms == BUFFER_MS else f"_buffer{args.buffer_ms:g}"
    tag += "" if not args.reaction_ms else f"_reaction{args.reaction_ms:g}"
    return RESULT_DIR / f"marks_{split}{tag}.jsonl"


async def grid(split: str, args) -> None:
    key, takes = load(split)
    path, names = result_path(split, args), args.condition or list(CONDITIONS)
    rows = [r for r in read(path) if r["key"] == key]
    done = {(r["condition"], r["seed"], r["take"]) for r in rows if r["call"]["steady"]}
    start = time.monotonic()
    # [S7] A call where this busy machine stalled says nothing about the network. It is kept, counted and run again.
    for attempt in range(TRIES):
        planned = len(args.seeds) * len(takes)
        todo = [(name, seed, t) for seed in args.seeds for name in names for t in takes if (name, seed, t["id"]) not in done]
        for name in names if attempt or not todo else []:
            stop_if_unsteady(read(path), key, name, 0)
        for i in range(0, len(todo), args.together):
            if args.budget_s and time.monotonic() - start > args.budget_s:
                print(f"time budget reached with {len(todo) - i} calls to go; run it again to go on")
                return
            part = todo[i:i + args.together]
            # A call's own number goes into the seed, so no two calls meet the same weather, and a second try meets the same one.
            calls = await asyncio.gather(*(one_call(t, name, replace(CONDITIONS[name], burst=args.burst), seed * 1000 + int(t["id"][-2:]), args) for name, seed, t in part))
            with path.open("a") as out:
                for (name, seed, t), call in zip(part, calls):
                    out.writelines(json.dumps({**row, "seed": seed, "key": key}) + "\n" for row in call)
                    if call[0]["call"]["steady"]:
                        done.add((name, seed, t["id"]))
            for name in {name for name, _, _ in part}:
                stop_if_unsteady(read(path), key, name, planned)


def attempts(rows: list[dict], name: str) -> dict[tuple, bool]:
    """Every call made under one condition, and whether our clocks were steady."""
    return {(r["seed"], r["take"], json.dumps(r["call"], sort_keys=True)): r["call"]["steady"] for r in rows if r["condition"] == name}


def too_unsteady(calls: dict[tuple, bool], planned: int) -> bool:
    """`planned` keeps one early stall from ending a run: the share is taken of the calls made or planned, whichever is more."""
    return bool(calls) and sum(not ok for ok in calls.values()) > MOST_REJECTED * max(len(calls), planned)


def stop_if_unsteady(rows: list[dict], key: str, name: str, planned: int) -> None:
    calls = attempts([r for r in rows if r["key"] == key], name)
    if too_unsteady(calls, planned):
        raise SystemExit(f"stopped: {sum(not ok for ok in calls.values())} of {len(calls)} calls in '{name}' met a stall of this machine, over 1 in 5. Ask before running more.")


def read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def run_marks(args) -> None:
    from p17_turntaking.report import marks_table

    if not args.show:
        asyncio.run(grid(args.split, args))
    print(marks_table(read(result_path(args.split, args))))
