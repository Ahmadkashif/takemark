"""`transport`: how long does the network itself add to a reply, and how whole is the sound?

What it is: the caller's end plays a tone that ends in a higher tone. A
stand-in agent answers exactly 300 ms after it hears that end. We time from
the caller's last sample to the first sample of the answer in the caller's
ear, and count the holes in the answer.
Why it exists in a voice agent: a real agent's thinking time moves by seconds
on a busy computer and would hide the network. Here only the network moves.
"""
from __future__ import annotations

import asyncio
import json
import time

import numpy as np

from p17_turntaking import MODEL_RATE_HZ, RESULT_DIR, SEED
from p17_turntaking.net.links import FRAME, LINKS, RtcLink
from p17_turntaking.net.jitter import BUFFER_MS
from p17_turntaking.net.relay import CONDITIONS, Weather

ASK_HZ, END_HZ, REPLY_HZ = 400, 2000, 800
ASK_S, END_S, REPLY_S = 0.5, 0.2, 2.0
THINK_S = 0.300                         # the stand-in agent's whole mind
SURE_FRAMES = 10                        # 200 ms of quiet, inside the 300 ms, so a short hole is not taken for the end
LOUD = 0.05
GIVE_UP_S = 6.0
STALL_MS = 40
KINDS = ("WebRTC", "WebSocket", "WebRTC, library buffer")


def tone(hz: float, seconds: float) -> np.ndarray:
    return 0.3 * np.sin(2 * np.pi * hz * np.arange(int(seconds * MODEL_RATE_HZ)) / MODEL_RATE_HZ)


def pcm(x: np.ndarray) -> bytes:
    return (x * 32767).astype("<i2").tobytes()


def pitch_of(frame: bytes) -> int:
    """Which of our three tones a frame holds, or 0."""
    x = np.frombuffer(frame, dtype="<i2") / 32768
    if np.sqrt((x ** 2).mean()) < LOUD:
        return 0
    spectrum = np.abs(np.fft.rfft(x))
    return max((ASK_HZ, END_HZ, REPLY_HZ), key=lambda hz: spectrum[round(hz * FRAME / MODEL_RATE_HZ)])


class StandIn:
    """Hears the end tone stop, answers 300 ms after the first quiet frame."""

    def __init__(self, end) -> None:
        self.end, self.armed, self.quiet, self.quiet_at = end, False, 0, 0.0
        end.on_heard = self.hear

    def hear(self, at: float, frame: bytes, filled: bool) -> None:
        pitch = pitch_of(frame)
        if pitch:
            self.armed, self.quiet = pitch == END_HZ, 0
        elif self.armed:
            self.quiet_at = self.quiet_at if self.quiet else at
            self.quiet += 1
            if self.quiet == SURE_FRAMES:
                self.armed = False
                asyncio.get_running_loop().call_later(max(0.0, self.quiet_at + THINK_S - time.monotonic()), self.end.say, pcm(tone(REPLY_HZ, REPLY_S)))


class CallerEar:
    """Notes when the question ended, and every frame of the answer."""

    def __init__(self, end) -> None:
        self.end = end
        end.on_heard, end.on_sent = self.hear, self.sent
        self.reset()

    def reset(self) -> None:
        self.asked_at, self.frames = 0.0, []

    def sent(self, at: float, frame: bytes) -> None:
        if pitch_of(frame) == END_HZ:
            self.asked_at = at                          # a frame is sent when its last sample was recorded

    def hear(self, at: float, frame: bytes, filled: bool) -> None:
        pitch = pitch_of(frame)
        if self.frames or pitch == REPLY_HZ:
            self.frames.append((at, pitch == REPLY_HZ and not filled))


# [S9] One question, one answer.
async def one_round(caller: CallerEar) -> dict:
    caller.reset()
    caller.end.say(pcm(np.concatenate([tone(ASK_HZ, ASK_S), tone(END_HZ, END_S)])))
    begin, frames = time.monotonic(), round(REPLY_S * 50)
    while time.monotonic() - begin < GIVE_UP_S and sum(good for _, good in caller.frames) < frames * 0.98:
        await asyncio.sleep(0.05)
        if caller.frames and time.monotonic() - caller.frames[0][0] > REPLY_S + 1.0:
            break
    if not caller.frames or not caller.asked_at:
        return {"answered": False}
    if caller.frames[0][0] < caller.asked_at:           # a long hole in the question was taken for its end
        return {"answered": False, "too_early": True}
    last_good = max(i for i, (_, good) in enumerate(caller.frames) if good) if any(g for _, g in caller.frames) else 0
    part = [good for _, good in caller.frames[:last_good + 1]]
    runs, run = [], 0
    for good in [*part, True]:
        run = 0 if good and not runs.append(run) else run + 1
    return {"answered": True, "reply_ms": round((caller.frames[0][0] - caller.asked_at) * 1000, 1), "holes_ms": 20 * sum(not g for g in part), "longest_hole_ms": 20 * max(runs), "heard_ms": 20 * len(part)}


async def session(kind: str, name: str, rounds: int, seed: int, buffer_ms: float, weather: Weather | None = None) -> list[dict]:
    weather = weather or CONDITIONS[name]
    link = RtcLink(weather, seed, buffer_ms, stock_buffer=True) if kind == KINDS[2] else LINKS[kind](weather, seed, buffer_ms)
    await link.open()
    StandIn(link.b)
    caller, random, rows = CallerEar(link.a), np.random.default_rng([SEED, seed]), []
    link.start()
    await asyncio.sleep(1.0)
    for n in range(rounds):
        link.a.worst_ms = link.b.worst_ms = 0.0
        row = await one_round(caller)
        worst = max(link.a.worst_ms, link.b.worst_ms)
        rows.append({"kind": kind, "condition": name, "round": n, **row, "clock_late_ms": round(worst, 1), "steady": worst <= STALL_MS})
        await asyncio.sleep(float(random.uniform(0.3, 0.6)))
    await link.close()
    return rows


def path_for(args):
    return RESULT_DIR / f"transport{'' if args.buffer_ms == BUFFER_MS else f'_buffer{args.buffer_ms:g}'}{args.tag and '_' + args.tag}.jsonl"


async def grid(args) -> None:
    path = path_for(args)
    done = {(r["condition"], r["kind"]) for r in read(path)}
    for i, name in enumerate(args.condition or CONDITIONS):
        kinds = [k for k in args.kind or KINDS if (name, k) not in done]
        for rows in await asyncio.gather(*(session(k, name, args.rounds, args.seed * 100 + i, args.buffer_ms) for k in kinds)):
            with path.open("a") as out:
                out.writelines(json.dumps(r) + "\n" for r in rows)


def read(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def table(rows: list[dict]) -> str:
    lines = [f"Caller's last sample to the answer's first sound, with a stand-in agent that takes {THINK_S * 1000:.0f} ms. WebSocket loss is modelled, without congestion control.\n",
             f"{'condition':<22}{'transport':<25}{'answers':>9}{'p50':>7}{'p95':>7}{'worst':>7} ms{'p95 vs clean':>14}{'holes':>8}{'longest':>9}{'stalled':>9}"]
    clean = {}
    for name in [c for c in CONDITIONS if any(r["condition"] == c for r in rows)]:
        for kind in [k for k in KINDS if any(r["condition"] == name and r["kind"] == k for r in rows)]:
            part = [r for r in rows if r["condition"] == name and r["kind"] == kind]
            good = [r for r in part if r["answered"]]
            if not good:
                lines.append(f"{name:<22}{kind:<25}{f'0/{len(part)}':>9}")
                continue
            times = [r["reply_ms"] for r in good]
            p95 = float(np.percentile(times, 95))
            clean.setdefault(kind, p95)
            holes = sum(r["holes_ms"] for r in good) / sum(r["heard_ms"] for r in good)
            lines.append(f"{name:<22}{kind:<25}{f'{len(good)}/{len(part)}':>9}{np.median(times):>7.0f}{p95:>7.0f}{max(times):>7.0f}   {100 * (p95 / clean[kind] - 1):>+12.0f}%"
                         f"{100 * holes:>7.1f}%{max(r['longest_hole_ms'] for r in good):>6} ms{sum(not r['steady'] for r in part):>9}")
    lines.append("\nanswers: the rest never came, or came before the question was over. holes: share of the answer that was silent or filled in. stalled: rounds where this machine's own clock ran over 40 ms late. They are kept in the figures.")
    return "\n".join(lines)


def run_transport(args) -> None:
    if not args.show:
        asyncio.run(grid(args))
    print(table(read(path_for(args))))
